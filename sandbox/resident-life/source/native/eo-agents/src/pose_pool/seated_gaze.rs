//! A seated actor's authored clip and chair solve can turn the head after
//! anticipation. Aim from the final eye pivots, ahead of facial saccades.
use super::{BipPose, J_HEAD, J_LEYE, J_NECK, J_REYE, J_SPINE2};
use crate::npc_live_motion::LiveMotionState;
use glam::{Quat, Vec2, Vec3};

#[derive(Clone, Debug, Default)]
pub(super) struct SeatedGaze {
    turn: Vec2,
    nod: f32,
    release_s: f32,
    acknowledgement: f32,
}

impl SeatedGaze {
    /// One frame of turn evidence. Feed the existing head correction
    /// before the globe solve, with no independent head rotation.
    pub(super) fn acknowledge(&mut self, pulse: f32) {
        self.acknowledgement = pulse;
    }

    pub(super) fn aim(
        &mut self, pose: &mut BipPose, motion: &mut LiveMotionState, partner: Option<Vec3>,
        origin: Vec3, rotation: Quat, scale: f32, dt: f32, listening_nod: Option<f32>,
    ) -> Option<[[f32; 2]; 2]> {
        // Respect the attention solver's winner. An alert, task or glance
        // must never be pulled back to a stale conversation partner.
        let acknowledgement = std::mem::take(&mut self.acknowledgement);
        let target = motion.gaze_world.filter(|p| {
            motion.gaze_weight > 0. && p.is_finite() && Some(*p) == partner
        });
        if target.is_none() && motion.gaze_world.is_some() {
            *self = Self::default();
            return None;
        }
        if target.is_some() {
            self.release_s = 0.6;
        } else {
            self.release_s = (self.release_s - dt).max(0.);
            if self.release_s == 0. {
                *self = Self::default();
                return None;
            }
        }

        // The live solver has already added a body-relative turn to the
        // authored head. Measure what remains after the chair and spine
        // settle, from the actual eye midpoint rather than the actor root.
        let head = pose.dq[J_HEAD];
        let mid = (pose.pos[J_LEYE] + pose.pos[J_REYE]) * 0.5;
        let nod = listening_nod.filter(|v| v.is_finite()).unwrap_or(0.).clamp(0., 1.);
        self.nod += (nod - self.nod) * (1. - (-dt / 0.18).exp());
        let goal = target.map_or(Vec2::ZERO, |point| {
            let ray = head.inverse() * (rotation.inverse() * (point - origin) / scale - mid);
            if ray.z <= 0. || !ray.is_finite() { return Vec2::ZERO; }
            let mut error = Vec2::new(ray.x.atan2(ray.z), ray.y.atan2(ray.x.hypot(ray.z)));
            if listening_nod.is_none() {
                return (error * (0.48 * motion.gaze_weight)).clamp_length_max(0.20);
            }
            // Preserve the director's downbeat in the head while the eyes
            // stay on the partner. This is a residual, not a second nod.
            error.y -= 0.145 * self.nod.max(acknowledgement);
            let correction = error * (0.92 * motion.gaze_weight);
            correction.clamp(Vec2::new(-0.46, -0.22), Vec2::new(0.46, 0.22))
        });
        self.turn += (goal - self.turn) * (1. - (-dt / 0.18).exp());
        let local = Quat::from_rotation_y(self.turn.x) * Quat::from_rotation_x(-self.turn.y);
        let chest = pose.dq[J_SPINE2];
        let forward = chest.inverse() * (head * local * Vec3::Z);
        if forward.x.atan2(forward.z).abs() <= 68_f32.to_radians() {
            // Share the corrective turn with the neck. The live solver
            // already owns the shoulder turn upstream of arm contact IK.
            let turn = (head * local * head.inverse()).normalize();
            let neck = Quat::IDENTITY.slerp(turn, 0.34);
            pose.rotate_subtree(J_NECK, neck);
            pose.rotate_subtree(J_HEAD, turn * neck.inverse());
        }
        // Reuse the live binocular solver's per-eye convergence, release,
        // rate and anatomical limits. Its result also drives the eyelids.
        Some(motion.follow_imported_eyes(pose, origin, rotation, scale, dt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npc_live_motion::{canonical_bip_bind, fit_eye_turns};

    #[test]
    fn seated_partner_gaze_converges_from_the_final_pivots() {
        let bind = canonical_bip_bind();
        for hz in [30, 60, 120] {
            let mut motion = LiveMotionState::new(8);
            let mut gaze = SeatedGaze::default();
            let origin = Vec3::new(102.92, 0., -3.8);
            let rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
            let scale = 0.946;
            let partner = Vec3::new(105.08, 1.215, -3.8);
            let dt = 1. / hz as f32;
            motion.gaze_world = Some(partner);
            motion.gaze_weight = 0.92;
            let mut previous = None::<[[f32; 2]; 2]>;
            for tick in 0..hz {
                let mut pose = BipPose::bind(&bind);
                for p in &mut pose.pos { p.y -= 0.38; }
                pose.rotate_subtree(J_HEAD, Quat::from_rotation_y(0.31) * Quat::from_rotation_x(0.32));
                let original = pose.clone();
                let angles = gaze.aim(&mut pose, &mut motion, Some(partner), origin, rotation, scale, dt, None).unwrap();
                fit_eye_turns(&mut pose, true);
                assert!(pose.dq[J_HEAD].angle_between(original.dq[J_HEAD]) <= 0.201);
                assert_eq!(pose.pos[super::super::J_R_HAND], original.pos[super::super::J_R_HAND]);
                for (side, joint) in [J_LEYE, J_REYE].into_iter().enumerate() {
                    let ray = pose.dq[joint] * Vec3::Z;
                    let relative = pose.dq[J_HEAD].inverse() * ray;
                    assert!(relative.x.atan2(relative.z).abs() <= 34_f32.to_radians() + 1e-5);
                    assert!(relative.y.atan2(relative.x.hypot(relative.z)).abs() <= 24_f32.to_radians() + 1e-5);
                    if let Some(before) = previous {
                        let change = Vec2::from(angles[side]) - Vec2::from(before[side]);
                        assert!(change.length() <= 10.8 * dt + 1e-5);
                    }
                    if tick == hz - 1 {
                        let pivot = origin + rotation * (pose.pos[joint] * scale);
                        assert!((rotation * ray).angle_between(partner - pivot) < 0.06);
                    }
                }
                previous = Some(angles);
            }
        }
    }

    #[test]
    fn dialogue_centres_a_turned_head_on_either_side_of_a_table() {
        let bind = canonical_bip_bind();
        for side in [-1., 1.] {
            let origin = Vec3::new(27., 0.32, -11.);
            let rotation = Quat::from_rotation_y(side * std::f32::consts::FRAC_PI_2);
            let scale = 0.94;
            let mut base = BipPose::bind(&bind);
            for p in &mut base.pos { p.y -= 0.38; }
            let mid = (base.pos[J_LEYE] + base.pos[J_REYE]) * 0.5;
            let partner = origin + rotation * (mid * scale + Vec3::new(0.08 * side, 0.02, 2.2));
            let mut motion = LiveMotionState::new(43);
            motion.gaze_world = Some(partner);
            motion.gaze_weight = 0.92;
            let mut gaze = SeatedGaze::default();
            let mut previous = None::<Vec3>;
            for tick in 0..90 {
                let mut pose = base.clone();
                pose.rotate_subtree(J_SPINE2, Quat::from_rotation_y(0.05 * side));
                pose.rotate_subtree(J_HEAD,
                    Quat::from_rotation_y(0.33 * side) * Quat::from_rotation_x(0.16));
                let before = pose.clone();
                gaze.aim(&mut pose, &mut motion, Some(partner), origin, rotation, scale, 1. / 60., Some(0.)).unwrap();
                fit_eye_turns(&mut pose, true);
                let direction = rotation * (pose.dq[J_HEAD] * Vec3::Z);
                if let Some(old) = previous {
                    assert!(direction.angle_between(old) < 0.045);
                }
                previous = Some(direction);
                for j in [J_SPINE2, super::super::J_L_HAND, super::super::J_R_HAND] {
                    assert_eq!(pose.pos[j], before.pos[j]);
                    assert_eq!(pose.dq[j], before.dq[j]);
                }
                if tick >= 60 {
                    let pivot = origin + rotation * ((pose.pos[J_LEYE] + pose.pos[J_REYE]) * (0.5 * scale));
                    let error = direction.angle_between(partner - pivot);
                    assert!(error < 0.09, "side {side}: head error {error}");
                    for eye in [J_LEYE, J_REYE] {
                        let point = origin + rotation * (pose.pos[eye] * scale);
                        let ray = rotation * (pose.dq[eye] * Vec3::Z);
                        assert!(ray.angle_between(partner - point) < 0.05);
                    }
                }
            }
        }
    }

    #[test]
    fn a_listener_nods_without_losing_the_speaker() {
        let bind = canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let mid = (base.pos[J_LEYE] + base.pos[J_REYE]) * 0.5;
        let partner = mid + Vec3::Z * 2.;
        let mut motion = LiveMotionState::new(28);
        motion.gaze_world = Some(partner);
        motion.gaze_weight = 0.92;
        let mut gaze = SeatedGaze::default();
        let mut pulse = 0.;
        let dt = 1. / 60.;
        for tick in 0..120 {
            // The upstream live pose already contains the filtered nod.
            let nod = if (40..70).contains(&tick) {
                ((tick - 40) as f32 * std::f32::consts::PI / 30.).sin()
            } else { 0. };
            pulse += (nod - pulse) * (1. - (-dt / 0.18_f32).exp());
            let mut pose = base.clone();
            pose.rotate_subtree(J_HEAD, Quat::from_rotation_x(0.145 * pulse));
            gaze.aim(&mut pose, &mut motion, Some(partner), Vec3::ZERO, Quat::IDENTITY,
                1., dt, Some(nod)).unwrap();
            let direction = pose.dq[J_HEAD] * Vec3::Z;
            assert!((direction.y + 0.145 * pulse).abs() < 0.018);
            if tick == 60 { assert!(direction.y < -0.065); }
            for eye in [J_LEYE, J_REYE] {
                let ray = pose.dq[eye] * Vec3::Z;
                assert!(ray.angle_between(partner - pose.pos[eye]) < 0.04);
            }
        }
    }

    #[test]
    fn seated_acknowledgement_uses_one_head_correction_and_keeps_the_eyes_on_target() {
        let bind = canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let partner = (base.pos[J_LEYE] + base.pos[J_REYE]) * 0.5 + Vec3::Z * 2.;
        let mut motion = LiveMotionState::new(8);
        motion.gaze_world = Some(partner);
        motion.gaze_weight = 0.92;
        let mut gaze = SeatedGaze::default();
        let mut peak = 0_f32;
        for tick in 0..120 {
            let mut pose = base.clone();
            if (30..65).contains(&tick) {
                let u = (tick - 30) as f32 / 35.;
                gaze.acknowledge(0.42 * (u * std::f32::consts::PI).sin().powi(2));
            }
            gaze.aim(&mut pose, &mut motion, Some(partner), Vec3::ZERO, Quat::IDENTITY,
                1., 1. / 60., Some(0.)).unwrap();
            let direction = pose.dq[J_HEAD] * Vec3::Z;
            peak = peak.max(-direction.y);
            for eye in [J_LEYE, J_REYE] {
                assert!((pose.dq[eye] * Vec3::Z).angle_between(partner - pose.pos[eye]) < 0.04);
            }
            assert_eq!(pose.pos[super::super::J_L_HAND], base.pos[super::super::J_L_HAND]);
            assert_eq!(pose.pos[super::super::J_R_HAND], base.pos[super::super::J_R_HAND]);
            if tick == 119 { assert!(direction.y.abs() < 0.002); }
        }
        assert!((0.015..0.065).contains(&peak));
    }

    #[test]
    fn seated_partner_gaze_preserves_a_brief_eye_break() {
        let bind = canonical_bip_bind();
        let target = Vec3::new(0., 1.62, 2.);
        let mut motion = LiveMotionState::new(8);
        motion.gaze_world = Some(target);
        motion.gaze_weight = 0.92;
        let mut gaze = SeatedGaze::default();
        for tick in 0..60 {
            let mut pose = BipPose::bind(&bind);
            gaze.aim(&mut pose, &mut motion, Some(target), Vec3::ZERO, Quat::IDENTITY, 1., 1. / 60., Some(0.)).unwrap();
            let before = pose.dq[J_LEYE] * Vec3::Z;
            let offset = if (30..40).contains(&tick) { [0.12, -0.02] } else { [0., 0.] };
            super::super::apply_gaze_offset(&mut pose, offset);
            fit_eye_turns(&mut pose, true);
            let after = pose.dq[J_LEYE] * Vec3::Z;
            if (30..40).contains(&tick) {
                assert!(before.angle_between(after) > 0.10);
            } else if tick >= 40 {
                assert!(after.angle_between(target - pose.pos[J_LEYE]) < 0.01);
            }
        }
    }

    #[test]
    fn seated_partner_gaze_releases_and_yields_to_an_alert() {
        let bind = canonical_bip_bind();
        let base = BipPose::bind(&bind);
        let mut motion = LiveMotionState::new(547);
        let mut gaze = SeatedGaze::default();
        let target = Vec3::new(0.4, 1.5, 2.);
        let mut step = |gaze: &mut SeatedGaze, target: Option<Vec3>, partner: Option<Vec3>| {
            motion.gaze_world = target;
            motion.gaze_weight = if target.is_some() { 0.92 } else { 0. };
            let mut pose = base.clone();
            let aim = gaze.aim(&mut pose, &mut motion, partner, Vec3::ZERO, Quat::IDENTITY, 1., 1. / 60., Some(0.));
            (aim, pose)
        };
        assert!(step(&mut gaze, None, None).0.is_none());
        for _ in 0..30 { step(&mut gaze, Some(target), Some(target)); }
        let before = gaze.turn.length();
        assert!(before > 0.);
        assert!(step(&mut gaze, None, None).0.is_some());
        assert!((0. ..before).contains(&gaze.turn.length()));
        for _ in 0..60 { step(&mut gaze, None, None); }
        assert!(step(&mut gaze, None, None).0.is_none());
        step(&mut gaze, Some(target), Some(target));
        let (aim, pose) = step(&mut gaze, Some(Vec3::new(-1., 1., 2.)), Some(target));
        assert!(aim.is_none());
        assert_eq!(pose.dq[J_HEAD], base.dq[J_HEAD]);
        assert_eq!(pose.dq[J_LEYE], base.dq[J_LEYE]);
    }
}
