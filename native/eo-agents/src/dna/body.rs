// SPDX-License-Identifier: Apache-2.0
//! Offline body calibration for the pinned MetaHuman 5.9 identity model.
//! The identity basis is signed, with a separate control layout from the
//! performance rig. The cook retains the fitted rest surface and pivots.
//!
//! Body model interpretation and tape fitting informed by Humanoit (MIT),
//! Copyright (c) 2026 Avetis Zakharyan and Humanoit contributors.
//! See THIRD_PARTY_NOTICES.md.
mod measures;
pub use measures::BodyMeasurements;
mod model;
mod solve;
mod tape;

use super::{Definition, Mesh};
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use std::collections::BTreeMap;

const SHAPES: usize = 379;
const JOINT_MODES: usize = 50;
const RAW: usize = SHAPES + JOINT_MODES;
const GLOBAL: usize = 15;

/// The exact private identity template, verified before decoding its metadata.
pub const SHA256: &str = "a3e2041d6b3f283de63a81a0473788213cdf1074090c51e88dd7ba56c33e4803";

pub struct BodyModel {
    definition: Definition,
    mesh: Mesh,
    body_indices: Vec<Vec<usize>>,
    contours: Vec<tape::Contour>,
    topology: tape::Topology,
    geometry: measures::Geometry,
    stages: Vec<solve::Stage>,
    /// Each local mode is shared by its left and right counterparts.
    local: Vec<usize>,
    global: Vec<[f64; GLOBAL]>,
    joint_base: Vec<DVec3>,
    joint_modes: Vec<[DVec3; JOINT_MODES]>,
    helpers: model::Helpers,
    /// Sparse vertex derivatives, including the skin-weighted joint modes.
    basis: Vec<Vec<(usize, Vec3)>>,
}

/// Rest data in DNA space (centimetres, Y up). Positions use the combined
/// template order. Joints are global centres in definition order. The heel
/// landmark is at Y=0 and the root retains its original translation.
#[derive(Debug, PartialEq)]
pub struct BodyFit {
    pub positions: Vec<Vec3>,
    pub joints: Vec<Vec3>,
    pub raw: Vec<f64>,
    /// The 30 DNA contours and any requested derived targets. Glute
    /// Projection is in cm, Body Volume in litres. Other measured lengths
    /// are in cm. Fat, Masculine/Feminine and Muscularity
    /// are dimensionless scores. Positive Masculine/Feminine is feminine.
    pub values: BTreeMap<String, f64>,
}

impl BodyModel {
    pub fn definition(&self) -> &Definition {
        &self.definition
    }

    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// Body-to-combined vertex map for the requested LOD. Only LOD 0 maps
    /// into the original combined surface. Other levels index their own LOD.
    pub fn body_indices(&self, lod: usize) -> Option<&[usize]> {
        self.body_indices.get(lod).map(Vec::as_slice)
    }

    pub fn body_positions(&self, fit: &BodyFit, lod: usize) -> Result<Vec<Vec3>> {
        ensure!(lod == 0, "body positions require the full-resolution map");
        ensure!(
            fit.positions.len() == self.mesh.positions.len(),
            "wrong template topology"
        );
        Ok(self.body_indices[0]
            .iter()
            .map(|&i| fit.positions[i])
            .collect())
    }

    pub fn neutral(&self) -> Result<BodyFit> {
        self.evaluate(&[0.; RAW])
    }

    /// Evaluate signed identity controls. The raw order is definition().raw.
    pub fn evaluate(&self, raw: &[f64]) -> Result<BodyFit> {
        ensure!(
            raw.len() == RAW && raw.iter().all(|x| x.is_finite()),
            "invalid body controls"
        );
        let mut positions = self.mesh.positions.clone();
        for (p, terms) in positions.iter_mut().zip(&self.basis) {
            let mut delta = DVec3::ZERO;
            for &(i, d) in terms {
                delta += d.as_dvec3() * raw[i];
            }
            *p += delta.as_vec3();
        }
        let floor = positions[self.contours[0].vertices[0]].y;
        for p in &mut positions {
            p.y -= floor;
        }
        ensure!(
            positions.iter().all(|p| p.is_finite()),
            "invalid body surface"
        );
        let mut joints: Vec<_> = self
            .joint_base
            .iter()
            .zip(&self.joint_modes)
            .map(|(&rest, modes)| {
                let mut p = rest;
                for (&d, &x) in modes.iter().zip(&raw[SHAPES..]) {
                    p += d * x;
                }
                p.as_vec3()
            })
            .collect();
        for p in &mut joints[1..] {
            p.y -= floor;
        }
        self.helpers.update(&positions, &mut joints);
        ensure!(joints.iter().all(|p| p.is_finite()), "invalid body pivots");

        let values = self.topology.measure(&self.contours, &positions, raw)?;
        Ok(BodyFit {
            positions,
            joints,
            raw: raw.to_owned(),
            values,
        })
    }

    /// Fit a subset of named measurements from neutral. Chest is the public
    /// name for the DNA Bust contour. Inspect values for residuals.
    pub fn fit(&self, targets: &[(&str, f64)]) -> Result<BodyFit> {
        self.solve(&[0.; RAW], targets)
    }

    /// Fit relative to an existing projection, retaining its unpinned detail.
    /// To preserve authored residuals, add the difference of the two fitted
    /// surfaces and joint centres to the original scan at cook time.
    pub fn fit_from(&self, source: &BodyFit, targets: &[(&str, f64)]) -> Result<BodyFit> {
        self.solve(&source.raw, targets)
    }

    /// Template limits for a named target. Measured values can lie outside
    /// the limits when other constraints influence the same region.
    pub fn range(&self, name: &str) -> Result<(f64, f64)> {
        if matches!(name, measures::GLUTE | measures::VOLUME) {
            return self.measurements(&self.neutral()?)?.limits(name);
        }
        let c = &self.contours[self.contour(name)?];
        c.min.zip(c.max).context("missing body measurement bounds")
    }

    fn contour(&self, name: &str) -> Result<usize> {
        self.contours
            .iter()
            .position(|c| c.name == name)
            .with_context(|| format!("unknown body measurement {name}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_exact_template() {
        assert!(BodyModel::read(b"DNA").is_err());
    }

    #[test]
    fn measured_body_roundtrip() -> Result<()> {
        let Some(path) = std::env::var_os("EO_METAHUMAN_BODY_MODEL") else {
            eprintln!(
                "Skipping private DNA checks. Set EO_METAHUMAN_BODY_MODEL to body_model.dna."
            );
            return Ok(());
        };
        let template = BodyModel::read(&std::fs::read(path)?)?;
        let neutral = template.neutral()?;
        assert_eq!(neutral.values.len(), 30);
        let measurements = template.measurements(&neutral)?;
        assert!((measurements.volume_litres - 78.8277).abs() < 0.001);
        for projection in measurements.glute_projection_cm {
            assert!((projection - 14.1892).abs() < 0.001);
        }
        let projection = measurements.mean_projection_cm() + 0.75;
        let edited = template.fit_from(&neutral, &[("Glute Projection", projection)])?;
        // A surface-attached helper follows the deformed skin. The main
        // skeleton and all joint-mode controls remain fixed.
        for name in ["pelvis", "thigh_l", "thigh_r", "head"] {
            let j = template
                .definition
                .joints
                .iter()
                .position(|n| n == name)
                .unwrap();
            assert_eq!(edited.joints[j], neutral.joints[j]);
        }
        assert_eq!(edited.values["Waist"], neutral.values["Waist"]);
        assert!((edited.values["Glute Projection"] - projection).abs() < 0.005);
        assert!(
            edited
                .raw
                .iter()
                .zip(&template.definition.raw)
                .all(|(x, name)| *x == 0. || name.starts_with("local_gluteus_"))
        );
        let volume = measurements.volume_litres * 1.025;
        let edited = template.fit_from(&neutral, &[("Body Volume", volume)])?;
        let updated = template.measurements(&edited)?;
        assert!((updated.volume_litres - volume).abs() < 0.005);
        assert_eq!(
            updated.glute_projection_cm,
            measurements.glute_projection_cm
        );
        assert_eq!(edited.values["Height"], neutral.values["Height"]);
        assert!(template.fit(&[("Body Volume", f64::NAN)]).is_err());
        assert!(
            template
                .fit(&[
                    ("Glute Projection", projection),
                    ("Glute Projection", projection)
                ])
                .is_err()
        );
        assert!(
            template
                .fit(&[("Body Volume", measurements.volume_litres * 1.1)])
                .is_err()
        );
        assert_eq!(
            (
                neutral.positions.len(),
                neutral.joints.len(),
                neutral.raw.len()
            ),
            (54_412, 342, 429)
        );
        for (name, value) in [
            ("Height", 171.7474),
            ("Across Shoulder", 34.6376),
            ("Chest", 104.8417),
            ("Hip", 103.0906),
            ("Hand Circumference", 20.2578),
            ("Waist", 87.4780),
        ] {
            assert!((neutral.values[name] - value).abs() < 0.001, "{name}");
        }
        assert!((template.range("Fat")?.1 - 2.7530618).abs() < 1e-6);
        assert!((template.range("Muscularity")?.1 - 2.3231425).abs() < 1e-6);
        assert!(template.fit(&[("Waist", f64::NAN)]).is_err());
        assert!(template.fit(&[("Height", 0.)]).is_err());
        assert!(template.fit(&[("Hip", 99.), ("Hip", 101.)]).is_err());
        assert!(template.fit(&[("Unknown", 75.)]).is_err());
        assert!(template.evaluate(&[0.; RAW - 1]).is_err());
        assert!(template.project(&neutral.positions).is_err());

        let pins = [
            ("Height", 182.),
            ("Waist", 85.),
            ("Across Shoulder", 43.),
            ("Masculine/Feminine", -1.5),
            ("Fat", -0.62),
            ("Muscularity", 0.55),
        ];
        let fit = template.fit(&pins)?;
        assert_eq!(fit, template.fit(&pins)?);
        assert_eq!(fit, template.evaluate(&fit.raw)?);
        assert_eq!(fit, template.fit_from(&fit, &[])?);
        for (name, target) in pins {
            assert!((fit.values[name] - target).abs() < 0.01, "{name}");
        }
        assert!(fit.joints[1].distance(neutral.joints[1]) > 1.);
        assert!(fit.positions[template.contours[0].vertices[0]].y.abs() < f32::EPSILON);
        let body = template.body_positions(&fit, 0)?;
        let projected = template.project(&body)?;
        let restored = template.body_positions(&projected, 0)?;
        let max = restored
            .iter()
            .zip(body)
            .map(|(p, q)| p.distance(q))
            .fold(0., f32::max);
        assert!(max < 0.001, "roundtrip error {max} cm");
        let edit = template.fit_from(
            &projected,
            &[("Waist", 88.), ("Height", projected.values["Height"])],
        )?;
        assert!((edit.values["Waist"] - 88.).abs() < 0.05);
        assert!((edit.values["Height"] - projected.values["Height"]).abs() < 0.05);
        Ok(())
    }
}
