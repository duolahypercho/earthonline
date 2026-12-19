// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in ../LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See ../UPSTREAM.json for upstream files, changes and licence details.

//! Resolve an explicitly supplied measured directional response in UE axes
//! (Earth X,Z,Y) and SI units. No bake is created during runtime evaluation.
//! This offline check uses full precision, before shader half packing.
use anyhow::{Result, ensure};
use glam::DVec3 as V;
pub mod bake;
pub mod fit;
pub use bake::Exposure;
fn basis(d: V) -> [f64; 9] {
    let [x, y, z] = d.to_array();
    [
        0.2820947918,
        0.4886025119 * y,
        0.4886025119 * z,
        0.4886025119 * x,
        1.0925484306 * x * y,
        1.0925484306 * y * z,
        0.3153915653 * (3.0 * z * z - 1.0),
        1.0925484306 * x * z,
        0.5462742153 * (x * x - y * y),
    ]
}
#[derive(Debug, Clone, Copy)]
pub struct Provider {
    shape: [f64; 6],
    offsets_m: [[f64; 3]; 3],
    depth: [f64; 9],
    ratio: f64,
}
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    pub projected_m2: f64,
    pub transmittance: f64,
    pub offset_m: V,
}
impl Provider {
    /// Apply a valid fit where available. Otherwise normalize the measured
    /// directional tensor by its trace and use the physical surface area.
    pub fn from_bake(
        row: &Exposure,
        physical_m2: f64,
        reference_drag_m2: f64,
        fallback_cop_m: V,
    ) -> Result<Self> {
        ensure!(
            [physical_m2, reference_drag_m2]
                .into_iter()
                .all(|a| a.is_finite() && a >= 0.)
                && fallback_cop_m.is_finite()
                && row
                    .depth
                    .iter()
                    .chain(row.projected.iter())
                    .chain(row.offsets_m.iter().flatten())
                    .all(|x| x.is_finite()),
            "invalid aerodynamic calibration"
        );
        let trace = row.projected[..3].iter().sum::<f64>();
        let has_area = trace > 1.0e-8;
        let fit = row.fit.filter(|a| {
            a.scale_m2.is_finite() && a.scale_m2 >= 0. && a.shape.iter().all(|v| v.is_finite())
        });
        let (shape, area) = match fit {
            Some(f) => (f.shape.map(f64::from), f64::from(f.scale_m2)),
            None if has_area => (row.projected.map(|x| 3. * x / trace), physical_m2),
            None => ([1., 1., 1., 0., 0., 0.], physical_m2),
        };
        let offsets_m = if has_area {
            row.offsets_m
        } else {
            [fallback_cop_m.to_array(); 3]
        };
        let ratio = if reference_drag_m2 > 0. {
            area / reference_drag_m2
        } else {
            0.
        };
        let ratio = if ratio.is_finite() {
            ratio.clamp(0., 65504.)
        } else {
            0.
        };
        Ok(Self {
            shape,
            offsets_m,
            depth: row.depth,
            ratio,
        })
    }
    /// Caller supplies the apparent air direction in skeleton space and the
    /// same vector inverse-rotated into this joint. Calm samples stay upstream.
    pub fn evaluate(self, air: V, local: V, drag_area_m2: f64) -> Result<Sample> {
        ensure!(
            [air, local]
                .into_iter()
                .all(|v| v.is_finite() && (v.length_squared() - 1.).abs() < 1e-5)
                && drag_area_m2.is_finite()
                && drag_area_m2 >= 0.,
            "invalid wind sample"
        );
        let tau = basis(air)
            .into_iter()
            .zip(self.depth)
            .map(|(x, y)| x * y)
            .sum::<f64>()
            .max(0.);
        let transmittance = (-tau).exp();
        let [x, y, z] = local.to_array();
        let [a, b, c, d, e, f] = self.shape;
        let w = [a * x * x, b * y * y, c * z * z];
        let sum = w.into_iter().sum::<f64>();
        let gain = (sum + 2. * (x * y * d + x * z * e + y * z * f))
            .max(0.)
            .sqrt();
        let projected_m2 = drag_area_m2 * self.ratio * gain * transmittance;
        let offset_m = self
            .offsets_m
            .into_iter()
            .zip(w)
            .map(|(o, w)| V::from_array(o) * w)
            .sum::<V>()
            / sum.max(1e-6);
        ensure!(
            offset_m.is_finite() && projected_m2.is_finite(),
            "wind response overflow"
        );
        Ok(Sample {
            projected_m2,
            transmittance,
            offset_m,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_projection_and_fixed_shield_frame() -> Result<()> {
        let mut row = Exposure {
            fit: None,
            projected: [1., 2., 3., 0., 0., 0.],
            offsets_m: [V::X.to_array(), V::Y.to_array(), V::Z.to_array()],
            depth: [0.; 9],
            analytic: false,
        };
        row.depth[3] = 2.0_f64.ln() / 0.4886025119;
        let provider = Provider::from_bake(&row, 4., 2., V::ZERO)?;
        let a = provider.evaluate(V::X, V::Y, 2.)?;
        assert_eq!(a.offset_m, V::Y);
        assert!((a.transmittance - 0.5).abs() < 1e-13);
        assert!((a.projected_m2 - 2.).abs() < 1e-13);
        let b = provider.evaluate(-V::X, V::X, 2.)?;
        assert_eq!(b.offset_m, V::X);
        assert_eq!(b.transmittance, 1.);
        assert!((b.projected_m2 - 8.0_f64.sqrt()).abs() < 1e-13);
        assert!(provider.evaluate(V::ZERO, V::X, 1.).is_err());
        row.fit = Some(fit::AreaFit {
            shape: [1., 1., 1., 0.5, 0., 0.],
            scale_m2: 1.0,
            relative_rms: 0.,
            max_relative_error: 0.,
        });
        let fit = Provider::from_bake(&row, 4., 2., V::ZERO)?;
        let sample = fit.evaluate(V::Y, (V::X + V::Y).normalize(), 2.)?;
        assert!((sample.projected_m2 - 1.5_f64.sqrt()).abs() < 1e-14);
        assert!((sample.offset_m - V::new(0.5, 0.5, 0.)).length() < 1e-14);
        let no_drag = Provider::from_bake(&row, 4., 0., V::ZERO)?;
        assert_eq!(no_drag.evaluate(V::Y, V::Y, 2.)?.projected_m2, 0.);
        row.fit = None;
        row.projected = [0.; 6];
        let fallback = Provider::from_bake(&row, 4., 2., V::Z)?;
        assert_eq!(fallback.evaluate(V::Y, V::X, 2.)?.offset_m, V::Z);
        Ok(())
    }
}
