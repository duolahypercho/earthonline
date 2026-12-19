// Copyright Epic Games, Inc. All Rights Reserved.
// Use of this file is governed by the Unreal Engine End User License Agreement in LICENSE.md
// (https://www.unrealengine.com/eula), unless a custom license from Epic governs your use.
// Modified for Earth Online. See UPSTREAM.json for upstream files, changes and licence details.

//! Parent-frame wind response for a measured, articulated branch.
//!
//! Derived from DynamicWindEval.usf and the default physical settings in
//! DynamicWindProvider.cpp at 3eff67728f3af055923319b71972e86b39cc77bd.
//! All positions are in metres. Torque is N m, time is seconds, and local
//! bend is a signed axis vector in radians per metre. Inputs are already
//! in a common Earth frame. The driver supplies the relative air velocity,
//! rest measurements and the permitted joint excursion.

pub mod directional;

use anyhow::{Context, Result, ensure};
use glam::{Quat, Vec3};
use std::f32::consts::TAU;

/// Resolve wind speed in metres per second once per simulation frame.
/// Pass None after startup or a history reset. Direction changes are immediate.
pub fn field_speed(previous: Option<f32>, target: f32, dt: f32) -> Result<f32> {
    ensure!(
        nonnegative(target) && nonnegative(dt) && previous.is_none_or(nonnegative),
        "invalid wind speed sample"
    );
    let Some(speed) = previous else {
        return Ok(target);
    };
    let change = 10. * dt;
    ensure!(change.is_finite(), "wind speed step overflow");
    Ok(speed + (target - speed).clamp(-change, change))
}

/// Test the supplied air field before subtracting a bone's velocity.
/// Invalid inputs still reach the normal finite-value checks.
pub fn calm(air: Vec3) -> bool {
    air.length() <= 1e-3
}

/// Native geometric analysis supplies the measurements. The area fields
/// are effective aerodynamic areas including the caller's self-occlusion.
#[derive(Clone, Copy, Debug)]
pub struct Branch {
    pub trunk: bool,
    /// Clamped height fraction for trunks, chain index fraction otherwise.
    pub taper: f32,
    pub length_m: f32,
    /// Longest path through this joint within its simulation group.
    pub longest_m: f32,
    pub area_m2: f32,
    pub subtree_area_m2: f32,
    pub subtree_mass_kg: f32,
    /// About the subtree's centre of mass.
    pub subtree_inertia_kg_m2: f32,
    pub subtree_com_from_parent_m: Vec3,
    /// A valid measured modal frequency, if available.
    pub modal_hz: Option<f32>,
    pub subtree_leaf_fraction: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Resolved {
    pub parameters: Parameters,
    pub area_m2: f32,
    pub drag_coefficient: f32,
    pub shedding: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Parameters {
    pub frequency_hz: f32,
    /// Physical damping coefficient in kg m²/s.
    pub damping: f32,
    pub inverse_inertia: f32,
    pub inverse_rigidity: f32,
    pub max_per_m: f32,
    pub flutter_scale: f32,
    pub trunk: bool,
}

fn nonnegative(v: f32) -> bool {
    v.is_finite() && v >= 0.
}

impl Parameters {
    fn valid(self) -> bool {
        [
            self.frequency_hz,
            self.damping,
            self.inverse_inertia,
            self.inverse_rigidity,
            self.max_per_m,
            self.flutter_scale,
        ]
        .into_iter()
        .all(nonnegative)
    }
}

impl Branch {
    /// Resolve the unmodified trunk or branch defaults. Asset-specific
    /// group overrides and the mesh modal analysis belong upstream.
    pub fn resolve(self) -> Result<Resolved> {
        ensure!(
            [
                self.length_m,
                self.longest_m,
                self.area_m2,
                self.subtree_area_m2,
                self.subtree_mass_kg,
                self.subtree_inertia_kg_m2
            ]
            .into_iter()
            .all(nonnegative)
                && self.taper.is_finite()
                && self.subtree_com_from_parent_m.is_finite()
                && self.modal_hz.is_none_or(|f| f.is_finite() && f > 0.)
                && (0.0..=1.0).contains(&self.subtree_leaf_fraction),
            "invalid branch measurement"
        );
        // DynamicWindSkeletalData::ResolveBonePhysicsParameters. The default
        // tip falloff exponent, wind response and flutter scales are one.
        let (base_hz, tip_hz, tip_settle, base_deg, tip_deg, min_hz): (
            f32,
            f32,
            f32,
            f32,
            f32,
            f32,
        ) = if self.trunk {
            (4.5, 6., 0.6, 0., 90., 0.5)
        } else {
            (3., 4., 0.8, 60., 115., 1.5)
        };
        let t = self.taper.clamp(0., 1.);
        let rest_hz = base_hz + (tip_hz - base_hz) * t;
        let max_per_m =
            (base_deg + (tip_deg - base_deg) * t).to_radians() / self.longest_m.max(1e-3);

        // Driver uses the physically measured mode only when its analysis
        // succeeded. Preserve the endpoint range when bounding the multiplier.
        let (freq, gain) = if let Some(mode) = self.modal_hz {
            let f = mode.max(1e-4);
            let remapped = if self.trunk {
                f
            } else {
                let x = (f / 0.5).ln() / (128f32 / 0.5).ln();
                0.8 * (x.signum() * x.abs().powf(0.7) * (10f32 / 0.8).ln()).exp()
            };
            (
                remapped.clamp(0.05, 30.),
                (remapped / rest_hz).clamp(0.05 / base_hz, 30. / tip_hz),
            )
        } else {
            let power = if self.trunk {
                let k = ((self.longest_m - 6.) / 8.).clamp(0., 1.);
                0.2 + 0.8 * k * k * (3. - 2. * k)
            } else {
                0.3
            };
            let multiplier = self
                .longest_m
                .max(0.01)
                .recip()
                .powf(power)
                .clamp(min_hz / base_hz, 6. / tip_hz);
            (rest_hz * multiplier, multiplier)
        };
        let omega = TAU * freq;
        let settle =
            if self.modal_hz.is_some() && self.subtree_mass_kg > 0. && self.subtree_area_m2 > 0. {
                let physical_ratio = 0.5 * 0.04 + 0.10 * self.subtree_leaf_fraction;
                (3. / (omega * physical_ratio)).clamp(0.1, 6.)
            } else {
                let range = gain
                    .powf(1.7)
                    .max(1e-4)
                    .recip()
                    .clamp(0.1 / tip_settle, 6. / 1.2);
                (1.2 + (tip_settle - 1.2) * t) * range
            };
        let zeta = (3. / (omega * settle)).max(0.005);
        let inertia = (self.subtree_inertia_kg_m2
            + self.subtree_mass_kg * self.subtree_com_from_parent_m.length_squared())
        .max(1e-8);
        let stiffness = omega * omega * inertia;
        let ref_m = (0.243 * self.longest_m).max(self.length_m).max(0.15);
        let inverse_inertia = inertia.recip();
        let parameters = Parameters {
            frequency_hz: (stiffness * inverse_inertia).max(1e-8).sqrt() / TAU,
            damping: 2. * zeta * (stiffness * inertia).max(1e-8).sqrt(),
            inverse_inertia,
            // Default compensation exponent is 2 * 0.5.
            inverse_rigidity: gain / (stiffness * ref_m).max(1e-8),
            max_per_m,
            flutter_scale: 1.,
            trunk: self.trunk,
        };
        ensure!(
            parameters.valid()
                && self.subtree_com_from_parent_m.length_squared().is_finite()
                && (stiffness * ref_m).is_finite(),
            "branch parameter overflow"
        );
        Ok(Resolved {
            parameters,
            area_m2: self.subtree_area_m2,
            drag_coefficient: if self.trunk { 0.9 } else { 1.2 },
            shedding: if self.trunk {
                0.2
            } else if self.area_m2 / self.length_m.max(0.01).powi(2) > 1. {
                1.2
            } else {
                0.5
            },
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Mode {
    pub curvature: Vec3,
    pub rate: Vec3,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Response {
    pub sway: Mode,
    pub flutter: Mode,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Torque {
    pub drag: Vec3,
    pub lift: Vec3,
    pub lift_magnitude: f32,
    pub pressure: f32,
}

/// A common previous-parent frame. The lever joins the parent pivot to
/// the previous pose's centre of pressure. Apparent wind subtracts the
/// previous bone velocity from the caller's resolved air velocity.
#[derive(Clone, Copy, Debug)]
pub struct Element {
    pub axis: Vec3,
    pub lever_m: Vec3,
    pub apparent_m_s: Vec3,
    pub area_m2: f32,
    pub drag_coefficient: f32,
    pub shedding: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Drive {
    /// Bone direction and vertical in the previous parent frame.
    pub axis: Vec3,
    pub up: Vec3,
    /// Rest tip in Earth tree-local Y-up metres.
    pub anchor_m: Vec3,
    /// Unit-cycle phase from a stable skeleton and site orientation.
    pub phase: f32,
    /// Dimensionless torque gain from the weather driver.
    pub amplitude: f32,
}

impl Drive {
    /// The local +X axis in engine XZY order has a negative yaw.
    pub fn phase(skeleton_index: u32, yaw_rad: f32) -> Result<f32> {
        ensure!(yaw_rad.is_finite(), "invalid site orientation");
        let (s, c) = yaw_rad.sin_cos();
        let slice = ((-s).atan2(c).to_degrees() / 45. + 0.5)
            .floor()
            .rem_euclid(8.);
        Ok((skeleton_index as f32 * 12.9898 + slice * 78.233).fract())
    }
}

#[derive(Clone, Debug)]
pub struct FlutterBank {
    cycles: [f32; 64],
}

impl Default for FlutterBank {
    fn default() -> Self {
        Self { cycles: [0.; 64] }
    }
}

impl FlutterBank {
    /// Advance once per simulation step, shared across all joints.
    pub fn advance(&mut self, dt: f32) -> Result<()> {
        ensure!(
            nonnegative(dt) && (12. * dt).is_finite(),
            "invalid flutter step"
        );
        let mut next = self.cycles;
        for (i, p) in next.iter_mut().enumerate() {
            let hz = 0.5 * ((12f32 / 0.5).ln() * (i as f32 / 63.)).exp();
            *p = (*p + hz * dt).fract();
            ensure!(p.is_finite(), "flutter phase overflow");
        }
        self.cycles = next;
        Ok(())
    }

    fn sample(&self, hz: f32, seed: f32) -> f32 {
        let bin = (63. * (hz / 0.5).log2() / (12f32 / 0.5).log2()).clamp(0., 63.);
        let i = bin.floor() as usize;
        let sample = |j: usize| ((self.cycles[j] + seed) * TAU).sin();
        let a = sample(i);
        a + (sample((i + 1).min(63)) - a) * (bin - i as f32)
    }
}

fn perpendicular(axis: Vec3, up: Vec3) -> Vec3 {
    let reference = if axis.dot(up).abs() < 0.9 {
        up
    } else if axis.z.abs() < 0.9 {
        Vec3::Z
    } else {
        Vec3::X
    };
    reference.cross(axis).try_normalize().unwrap_or(Vec3::X)
}

impl Torque {
    fn valid(self) -> bool {
        self.drag.is_finite()
            && self.lift.is_finite()
            && nonnegative(self.lift_magnitude)
            && nonnegative(self.pressure)
    }

    /// Projected cylinder response. Directional fitted tensors, texture gusts,
    /// contacts and volume interactions are outside this CPU implementation.
    pub fn accumulate(&mut self, e: Element) -> Result<()> {
        self.accumulate_element(e, false)
    }

    /// A calibrated projection already includes area facing and shelter.
    pub fn accumulate_projected(&mut self, e: Element) -> Result<()> {
        self.accumulate_element(e, true)
    }

    fn accumulate_element(&mut self, e: Element, projected: bool) -> Result<()> {
        ensure!(
            self.valid()
                && e.axis.is_finite()
                && e.lever_m.is_finite()
                && e.apparent_m_s.is_finite()
                && nonnegative(e.area_m2)
                && nonnegative(e.drag_coefficient)
                && nonnegative(e.shedding),
            "invalid wind element"
        );
        let axis = e.axis.try_normalize().context("invalid wind axis")?;
        let speed = e.apparent_m_s.length();
        let pressure = 0.5 * 1.225 * speed * speed;
        ensure!(pressure.is_finite(), "invalid wind pressure");
        let mut next = *self;
        next.pressure += pressure;
        if speed > 1e-3 {
            let direction = e.apparent_m_s / speed;
            let alignment = axis.dot(direction);
            let projection = if projected {
                1.
            } else {
                (1. - alignment * alignment).clamp(0., 1.).sqrt()
            };
            let drag = direction * (pressure * e.area_m2 * e.drag_coefficient * projection);
            next.drag += e.lever_m.cross(drag);
            if e.shedding > 0. {
                let side = direction.cross(axis);
                let lateral = if side.length_squared() > 1e-8 {
                    side.normalize()
                } else {
                    perpendicular(direction, Vec3::Y)
                };
                let lift = lateral * (e.shedding * pressure * e.area_m2 * projection);
                let lift_torque = e.lever_m.cross(lift);
                next.lift += lift_torque;
                next.lift_magnitude += lift_torque.length();
            }
        }
        ensure!(next.valid(), "wind torque overflow");
        *self = next;
        Ok(())
    }

    /// Use the default flutter ramp. Directional forces can cancel, but
    /// opposing flows still contribute to the available shedding energy.
    pub fn resolve(self, p: Parameters, bank: &FlutterBank, drive: Drive) -> Result<(Vec3, Vec3)> {
        ensure!(
            self.valid()
                && p.valid()
                && drive.anchor_m.is_finite()
                && drive.phase.is_finite()
                && nonnegative(drive.amplitude),
            "invalid wind drive"
        );
        let axis = drive.axis.try_normalize().context("invalid wind axis")?;
        let up = drive.up.try_normalize().context("invalid vertical")?;
        let level = (2. * self.pressure / 1.225).sqrt();
        let ramp = ((level - 3.) / 17.).clamp(0., 1.);
        let frequency_scale = 0.25 * (ramp * 2.).exp2();
        let hz = (p.frequency_hz * p.flutter_scale * frequency_scale).clamp(0.5, 12.);
        // Hash the rest-position buckets in the source XZY convention.
        // Keep all physical vectors and signed torques in the Earth frame.
        let anchor = drive.anchor_m;
        let bucket = (Vec3::new(anchor.x, anchor.z, anchor.y) * 100. / 15.).floor();
        let clump = bucket
            .dot(Vec3::new(12.9898, 78.233, 37.719))
            .rem_euclid(1.);
        let phase = (anchor.length() + 0.15 * clump + drive.phase).rem_euclid(1.);
        let signal = bank.sample(hz, phase);
        let lateral = axis.cross(up);
        let direction = if self.lift.length() > 1e-4 {
            self.lift.normalize()
        } else if lateral.length_squared() > 1e-8 {
            lateral.normalize()
        } else {
            perpendicular(axis, up)
        };
        let sway = self.drag * drive.amplitude;
        let trunk_scale = if p.trunk { 0.1 * ramp } else { 1. };
        let flutter = signal * direction * self.lift_magnitude * drive.amplitude * trunk_scale;
        ensure!(
            level.is_finite()
                && self.lift.length().is_finite()
                && sway.is_finite()
                && flutter.is_finite(),
            "wind signal overflow"
        );
        Ok((sway, flutter))
    }
}

impl Mode {
    fn clamp(&mut self, cap: f32) {
        let n2 = self.curvature.length_squared();
        if n2 > cap * cap && n2 > 1e-8 {
            let direction = self.curvature / n2.sqrt();
            self.curvature = direction * cap;
            self.rate -= direction * self.rate.dot(direction).max(0.);
        }
    }

    fn finite(self) -> bool {
        self.curvature.is_finite()
            && self.rate.is_finite()
            && self.curvature.length_squared().is_finite()
            && self.rate.length_squared().is_finite()
    }

    fn bend(self, target: Vec3, omega: f32, zeta: f32, dt: f32) -> Self {
        if dt <= 0. || omega <= 1e-4 {
            return self;
        }
        let h = zeta * omega;
        let w = omega * (1. - zeta * zeta).max(1e-8).sqrt();
        let a = self.curvature - target;
        let b = (self.rate + h * a) / w;
        let decay = (-h * dt).exp();
        let (sin, cos) = (w * dt).sin_cos();
        let y = decay * (a * cos + b * sin);
        Self {
            curvature: target + y,
            rate: w * decay * (b * cos - a * sin) - h * y,
        }
    }

    fn critical(self, target: Vec3, omega: f32, dt: f32) -> Self {
        if dt <= 0. || omega <= 1e-4 {
            return self;
        }
        let a = self.curvature - target;
        let w = self.rate + omega * a;
        let decay = (-omega * dt).exp();
        let y = (a + w * dt) * decay;
        Self {
            curvature: target + y,
            rate: w * decay - omega * y,
        }
    }
}

impl Response {
    /// Integrate both torques at constant forcing for a single time step.
    /// Soft trunk limiting applies to equilibrium. The hard stop for a limb
    /// and the separate flutter stop apply only after integration.
    pub fn step(
        &mut self,
        p: Parameters,
        sway_torque: Vec3,
        flutter_torque: Vec3,
        dt: f32,
    ) -> Result<()> {
        ensure!(
            self.sway.finite()
                && self.flutter.finite()
                && sway_torque.is_finite()
                && flutter_torque.is_finite(),
            "invalid wind state"
        );
        ensure!(p.valid() && nonnegative(dt), "invalid wind parameters");
        if p.max_per_m == 0. {
            *self = Self::default();
            return Ok(());
        }
        let omega = TAU * p.frequency_hz;
        let zeta = (p.damping * p.inverse_inertia / (2. * omega.max(1e-6))).clamp(0., 1.);
        let scale = p.flutter_scale.max(1e-4);
        let hard = !p.trunk || p.max_per_m <= 0.01;
        let mut target = sway_torque * p.inverse_rigidity;
        let flutter_target = flutter_torque * (p.inverse_rigidity / (scale * scale));
        let flutter_cap = if p.trunk {
            p.max_per_m
        } else {
            p.max_per_m * 1.2
        };
        ensure!(
            (omega * scale).is_finite()
                && (scale * scale).is_finite()
                && (p.damping * p.inverse_inertia).is_finite()
                && target.length().is_finite()
                && flutter_target.length().is_finite()
                && flutter_cap.is_finite(),
            "wind target overflow"
        );
        if !hard {
            let n = target.length();
            let level = 0.9 * p.max_per_m;
            if n >= 1e-6 && level >= 1e-6 {
                target *= (n / level).tanh() * level / n;
            }
        }
        let mut next = Self {
            sway: self.sway.bend(target, omega, zeta, dt),
            flutter: self.flutter.critical(flutter_target, omega * scale, dt),
        };
        ensure!(
            next.sway.finite() && next.flutter.finite(),
            "wind integration overflow"
        );
        if hard {
            next.sway.clamp(p.max_per_m);
        }
        next.flutter.clamp(flutter_cap);
        *self = next;
        Ok(())
    }

    /// The source resolves the signed axis angle from the sum of the two
    /// curvature modes. Earth also enforces the surveyed joint envelope.
    pub fn rotation(self, length_m: f32, max_angle_rad: f32) -> Result<Quat> {
        ensure!(
            nonnegative(length_m) && nonnegative(max_angle_rad),
            "invalid joint envelope"
        );
        let angle = (self.sway.curvature + self.flutter.curvature) * length_m;
        let n = angle.length();
        ensure!(n.is_finite(), "invalid combined curvature");
        if n <= 1e-4 || max_angle_rad == 0. {
            return Ok(Quat::IDENTITY);
        }
        Ok(Quat::from_axis_angle(angle / n, n.min(max_angle_rad)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn weather_speed_snaps_on_restart_then_slews_once_per_frame() -> Result<()> {
        assert_eq!(field_speed(None, 9., 0.)?, 9.);
        assert_eq!(field_speed(Some(9.), 5., 0.)?, 9.);
        assert_eq!(field_speed(Some(9.), 2., 0.125)?, 7.75);
        assert_eq!(field_speed(Some(1.), 9., 0.125)?, 2.25);
        assert_eq!(field_speed(Some(1.), 1.125, 0.125)?, 1.125);
        assert!(calm(Vec3::ZERO));
        assert!(calm(Vec3::Y * 0.001));
        assert!(!calm(Vec3::Z * 0.00101));
        assert!(!calm(Vec3::NAN));
        for invalid in [-1., f32::INFINITY, f32::NAN] {
            assert!(field_speed(Some(invalid), 1., 1.).is_err());
            assert!(field_speed(None, invalid, 1.).is_err());
            assert!(field_speed(None, 1., invalid).is_err());
        }
        Ok(())
    }

    fn branch() -> Branch {
        Branch {
            trunk: false,
            taper: 0.,
            length_m: 1.,
            longest_m: 1.,
            area_m2: 0.2,
            subtree_area_m2: 0.2,
            subtree_mass_kg: 1.,
            subtree_inertia_kg_m2: 0.25,
            subtree_com_from_parent_m: 0.5 * Vec3::Y,
            modal_hz: None,
            subtree_leaf_fraction: 0.,
        }
    }

    fn element() -> Element {
        Element {
            axis: Vec3::Y,
            lever_m: 0.5 * Vec3::Y,
            apparent_m_s: 10. * Vec3::X,
            area_m2: 0.01,
            drag_coefficient: 1.,
            shedding: 0.2,
        }
    }

    fn near(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 2e-6, "{actual} vs {expected}");
    }

    #[test]
    fn provider_uses_subtree_inertia_and_group_divided_limits() -> Result<()> {
        let r = branch().resolve()?;
        let p = r.parameters;
        near(p.frequency_hz, 3.);
        near(p.damping, 2.5);
        near(p.inverse_inertia, 2.);
        near(p.inverse_rigidity, 0.00562895465);
        near(p.max_per_m, PI / 3.);
        assert_eq!((r.drag_coefficient, r.shedding, r.area_m2), (1.2, 0.5, 0.2));
        let t = Branch {
            trunk: true,
            taper: 1.,
            longest_m: 2.,
            ..branch()
        }
        .resolve()?;
        near(t.parameters.frequency_hz, 6. * 2f32.powf(-0.2));
        near(t.parameters.max_per_m, PI / 4.);
        assert_eq!((t.drag_coefficient, t.shedding), (0.9, 0.2));
        let short = Branch {
            area_m2: 1.2,
            subtree_area_m2: 1.2,
            longest_m: 0.1,
            length_m: 0.1,
            taper: 1.,
            ..branch()
        }
        .resolve()?;
        near(short.parameters.frequency_hz, 6.);
        near(short.shedding, 1.2);
        let modal = Branch {
            modal_hz: Some(0.5),
            subtree_leaf_fraction: 0.5,
            ..branch()
        }
        .resolve()?
        .parameters;
        near(modal.frequency_hz, 0.8);
        near(modal.damping, 0.5);
        assert!(
            Branch {
                modal_hz: Some(f32::NAN),
                ..branch()
            }
            .resolve()
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn signed_drag_and_lift_preserve_opposed_energy() -> Result<()> {
        let mut t = Torque::default();
        t.accumulate(element())?;
        near(t.pressure, 61.25);
        near(t.drag.z, -0.30625);
        near(t.lift.x, 0.06125);
        t.accumulate(Element {
            apparent_m_s: -10. * Vec3::X,
            ..element()
        })?;
        assert_eq!(t.drag, Vec3::ZERO);
        assert_eq!(t.lift, Vec3::ZERO);
        near(t.lift_magnitude, 0.1225);
        let mut axial = Torque::default();
        for wind in [Vec3::ZERO, Vec3::Y, -Vec3::Y] {
            axial.accumulate(Element {
                apparent_m_s: wind,
                ..element()
            })?;
            assert_eq!(axial.drag, Vec3::ZERO);
            assert_eq!(axial.lift, Vec3::ZERO);
        }
        assert!(
            t.accumulate(Element {
                axis: Vec3::ZERO,
                ..element()
            })
            .is_err()
        );
        near(t.pressure, 122.5);
        Ok(())
    }

    #[test]
    fn constant_load_matches_signed_closed_form_and_partitioned_steps() {
        let start = Mode {
            curvature: 0.01 * Vec3::X,
            rate: 0.02 * Vec3::X,
        };
        let target = 0.05 * Vec3::X;
        let bend = |m: Mode, dt| m.bend(target, 4.25, 0.35, dt);
        let critical = |m: Mode, dt| m.critical(target, 4.25, dt);
        for (full, half, x, v) in [
            (
                bend(start, 0.125),
                bend(bend(start, 0.0625), 0.0625),
                0.016882871,
                0.08356204,
            ),
            (
                critical(start, 0.125),
                critical(critical(start, 0.0625), 0.0625),
                0.015462657,
                0.05860326,
            ),
        ] {
            near(full.curvature.x, x);
            near(full.rate.x, v);
            near(full.curvature.x, half.curvature.x);
            near(full.rate.x, half.rate.x);
        }
        let stress = Mode {
            curvature: 0.15 * Vec3::X,
            rate: -0.1 * Vec3::X,
        }
        .bend(-0.04 * Vec3::X, 8., 0.45, 1. / 15.);
        near(stress.curvature.x, 0.12230655);
        near(stress.rate.x, -0.66559017);
    }

    #[test]
    fn branch_forcing_and_stop_follow_temporal_integration() -> Result<()> {
        let mut s = Response::default();
        let p = branch().resolve()?.parameters;
        s.step(p, -3.675 * Vec3::Z, 0.30625 * Vec3::X, 1. / 15.)?;
        near(s.sway.curvature.z, -0.012870504);
        near(s.sway.rate.z, -0.31554961);
        near(s.flutter.curvature.x, 0.000616696);
        near(s.flutter.rate.x, 0.011621556);
        // The free target is beyond the end stop, but the first short
        // integration is still inside it. Clipping the target fails this.
        let mut r = Response::default();
        let limited = Parameters {
            max_per_m: 0.002,
            ..p
        };
        r.step(limited, -3.675 * Vec3::Z, Vec3::ZERO, 1. / 60.)?;
        near(r.sway.curvature.z, -0.000984963);
        r.step(limited, -3.675 * Vec3::Z, Vec3::ZERO, 1. / 15.)?;
        near(r.sway.curvature.z, -0.002);
        near(r.sway.rate.z, 0.);
        let mut stop = Mode {
            curvature: 2. * Vec3::X,
            rate: Vec3::new(-1., 3., 0.),
        };
        stop.clamp(1.);
        assert_eq!(stop.rate, Vec3::new(-1., 3., 0.));
        stop.curvature = 2. * Vec3::X;
        stop.rate.x = 1.;
        stop.clamp(1.);
        assert_eq!(stop.rate, 3. * Vec3::Y);
        Ok(())
    }

    #[test]
    fn signed_flutter_bank_uses_cyclic_phase_and_pressure_ramp() -> Result<()> {
        let mut bank = FlutterBank::default();
        let p = branch().resolve()?.parameters;
        near(Drive::phase(0, 0.)?, 0.);
        near(Drive::phase(0, PI / 2.)?, (6f32 * 78.233).fract());
        let mut t = Torque::default();
        t.accumulate(element())?;
        let mut drive = Drive {
            axis: Vec3::Y,
            up: Vec3::Y,
            anchor_m: Vec3::ZERO,
            phase: 0.25,
            amplitude: 1.,
        };
        let (s, f) = t.resolve(p, &bank, drive)?;
        near(s.z, -0.30625);
        near(f.x, 0.06125);
        let (_, trunk) = t.resolve(Parameters { trunk: true, ..p }, &bank, drive)?;
        near(trunk.x, 0.06125 * 0.1 * 7. / 17.);
        drive.phase = 0.75;
        near(t.resolve(p, &bank, drive)?.1.x, -0.06125);
        bank.advance(0.125)?;
        near(bank.sample(0.5, 0.), (TAU / 16.).sin());
        near(bank.sample(12., 0.), 0.);
        let previous = bank.clone();
        assert!(bank.advance(f32::INFINITY).is_err());
        assert_eq!(bank.cycles, previous.cycles);
        Ok(())
    }

    #[test]
    fn root_pins_reset_state_and_rejected_input_never_publishes_a_partial_pose() -> Result<()> {
        let p = branch().resolve()?.parameters;
        let mut state = Response::default();
        assert_eq!(state.rotation(1., 0.1)?, Quat::IDENTITY);
        state.step(p, 20. * Vec3::X, 10. * Vec3::Y, 0.25)?;
        let saved = state;
        let q = state.rotation(3., 0.01)?;
        near(q.to_axis_angle().1, 0.01);
        assert!(state.step(p, Vec3::NAN, Vec3::Y, 1.).is_err());
        assert!(state.step(p, Vec3::X, Vec3::Y, -1.).is_err());
        assert_eq!(state.sway.curvature, saved.sway.curvature);
        assert_eq!(state.flutter.rate, saved.flutter.rate);
        state.step(Parameters { max_per_m: 0., ..p }, Vec3::X, Vec3::Y, 0.1)?;
        assert_eq!(state.sway.curvature, Vec3::ZERO);
        assert_eq!(state.flutter.rate, Vec3::ZERO);
        assert_eq!(state.rotation(1., 0.1)?, Quat::IDENTITY);
        Ok(())
    }
}
