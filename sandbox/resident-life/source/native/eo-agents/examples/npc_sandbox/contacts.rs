//! Measurements on successive published poses. No feedback into posing, IK, or the sim.
use eo_agents::pose_pool::{
    BipPose, J_HEAD, J_LEYE, J_L_FINGER0, J_L_FOOT, J_PELVIS, J_REYE, J_R_FINGER0, J_R_FOOT,
    J_SPINE2, JOINT_PARENT, LIVE_POSE_JOINTS,
};
use glam::{Quat, Vec3};
use serde::Serialize;

#[derive(Default, Clone, Copy, Debug, Serialize)]
pub struct ContactStats {
    pub max_trunk_yaw_deg: f32,
    pub max_head_yaw_deg: f32,
    pub max_head_pitch_deg: f32,
    pub max_eye_yaw_deg: f32,
    pub support_pairs: u32,
    pub planted_pairs: u32,
    pub max_sole_slip_m_s: f32,
    pub max_planted_slip_m_s: f32,
    pub max_contact_travel_m: f32,
    pub grip_pairs: u32,
    pub max_grip_drift_m_s: f32,
    pub finger_pairs: u32,
    pub max_finger_speed_rad_s: f32,
    pub max_finger_reversal_rad_s: f32,
    pub reversal_joint: Option<usize>,
    pub max_finger_accel_rad_s2: f32,
    pub max_finger_jerk_rad_s3: f32,
}

impl ContactStats {
    pub fn merge(&mut self, b: Self) {
        self.max_trunk_yaw_deg = self.max_trunk_yaw_deg.max(b.max_trunk_yaw_deg);
        self.max_head_yaw_deg = self.max_head_yaw_deg.max(b.max_head_yaw_deg);
        self.max_head_pitch_deg = self.max_head_pitch_deg.max(b.max_head_pitch_deg);
        self.max_eye_yaw_deg = self.max_eye_yaw_deg.max(b.max_eye_yaw_deg);
        self.support_pairs += b.support_pairs;
        self.planted_pairs += b.planted_pairs;
        self.grip_pairs += b.grip_pairs;
        self.finger_pairs += b.finger_pairs;
        self.max_sole_slip_m_s = self.max_sole_slip_m_s.max(b.max_sole_slip_m_s);
        self.max_planted_slip_m_s = self.max_planted_slip_m_s.max(b.max_planted_slip_m_s);
        self.max_contact_travel_m = self.max_contact_travel_m.max(b.max_contact_travel_m);
        self.max_grip_drift_m_s = self.max_grip_drift_m_s.max(b.max_grip_drift_m_s);
        self.max_finger_speed_rad_s = self.max_finger_speed_rad_s.max(b.max_finger_speed_rad_s);
        self.max_finger_accel_rad_s2 = self.max_finger_accel_rad_s2.max(b.max_finger_accel_rad_s2);
        self.max_finger_jerk_rad_s3 = self.max_finger_jerk_rad_s3.max(b.max_finger_jerk_rad_s3);
        if b.max_finger_reversal_rad_s > self.max_finger_reversal_rad_s {
            self.max_finger_reversal_rad_s = b.max_finger_reversal_rad_s;
            self.reversal_joint = b.reversal_joint;
        }
    }
}

/// Positions in the supporting surface's frame, heel then toe. Distances
/// are geometric proximity to the floor, not a measurement of pressure.
#[derive(Clone, Copy, Debug)]
pub struct Sole {
    pub marks: [Vec3; 2],
    pub clearance: [f32; 2],
    pub planted: bool,
}

impl Sole {
    fn weight(self) -> [f32; 2] {
        self.clearance
            .map(|d| (1.0 - d.abs() / 0.015).clamp(0., 1.))
    }

    fn compare(self, old: Self, dt: f32, out: &mut ContactStats) {
        let a = old.weight();
        let b = self.weight();
        let [heel, toe] = [a[0].min(b[0]), a[1].min(b[1])];
        if heel + toe <= 0. {
            // No common material point. A foot in flight or a missed
            // heel-to-toe transition supplies no evidence of grip or slip.
            return;
        }
        let contact = |w: [f32; 2]| w[1] / (w[0] + w[1]);
        let migration = (contact(a) - contact(b)).abs() * self.marks[0].distance(self.marks[1]);
        out.max_contact_travel_m = out.max_contact_travel_m.max(migration);
        // Follow the SAME material coordinate in both frames. In a
        // push-off only the toe can be common, even as the heel swings up.
        let u = toe / (heel + toe);
        let point = |foot: Self| foot.marks[0].lerp(foot.marks[1], u);
        let d = point(self) - point(old);
        let speed = d.x.hypot(d.z) / dt;
        out.support_pairs += 1;
        out.max_sole_slip_m_s = out.max_sole_slip_m_s.max(speed);
        if old.planted && self.planted {
            out.planted_pairs += 1;
            out.max_planted_slip_m_s = out.max_planted_slip_m_s.max(speed);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Grip {
    pub object: u64,
    pub left: bool,
    pub hand: Vec3,
    pub target: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    actor: u32,
    at: f64,
    feet: Option<[Sole; 2]>,
    grip: Option<Grip>,
    fingers: [Quat; 30],
}

#[derive(Clone, Default, Debug)]
pub struct ContactHistory {
    prev: Option<Sample>,
    velocity: Option<(f32, [Vec3; 30])>,
    acceleration: Option<(f32, [Vec3; 30])>,
}

fn finger(i: usize) -> usize {
    if i < 15 {
        J_L_FINGER0 + i
    } else {
        J_R_FINGER0 + i - 15
    }
}

impl ContactHistory {
    /// Recover the joint basis actually handed to skinning. Palette rows
    /// include inverse bind translations, which are not rotation data.
    pub fn published(
        &mut self,
        hero: &eo_agents::HeroFrameOutput,
        pose: &eo_agents::pose_pool::InteractionDiagnostics,
        at: f64,
        interval: f32,
        grip: Option<Grip>,
    ) -> Option<ContactStats> {
        let instance = hero
            .instances
            .iter()
            .find(|i| i.mesh_slice[3] == pose.agent_index)?;
        let base = instance.rig_info[0] as usize * eo_agents::HERO_MAX_JOINTS * 3;
        let rows = hero.live_bones.get(base..base + 3 * LIVE_POSE_JOINTS)?;
        let dq = std::array::from_fn(|j| {
            let r = &rows[3 * j..][..3];
            let m = glam::Mat3::from_cols(
                Vec3::from_slice(&r[0]),
                Vec3::from_slice(&r[1]),
                Vec3::from_slice(&r[2]),
            )
            .transpose();
            Quat::from_mat3(&m).normalize()
        });
        let feet = pose.walking_feet.map(|pair| {
            pair.map(|f| Sole {
                marks: [f.heel_world.into(), f.toe_world.into()],
                clearance: f.clearance_m,
                planted: f.planted,
            })
        });
        Some(self.sample(pose.citizen_id, at, interval, &dq, feet, grip))
    }

    /// Pass the actual timestamp and expected presentation interval. Never
    /// bridge a missing frame, playback seek, or a slot recycled for a new actor.
    pub fn sample(
        &mut self,
        actor: u32,
        at: f64,
        interval: f32,
        dq: &[Quat; LIVE_POSE_JOINTS],
        feet: Option<[Sole; 2]>,
        grip: Option<Grip>,
    ) -> ContactStats {
        let mut out = ContactStats::default();
        if !at.is_finite()
            || !interval.is_finite()
            || interval <= 0.
            || !dq
                .iter()
                .all(|q| q.is_finite() && q.length_squared() > 1e-8)
            || feet.is_some_and(|pair| {
                pair.iter().any(|f| {
                    !f.marks.iter().all(|p| p.is_finite())
                        || !f.clearance.iter().all(|d| d.is_finite())
                })
            })
            || grip.is_some_and(|g| !g.hand.is_finite() || !g.target.is_finite())
        {
            *self = Self::default();
            return out;
        }
        // Read the axes of the final skinning palette. Additive gaze
        // and turning in a source clip can each be modest on their own.
        let forward = |parent: usize, child: usize| {
            dq[parent].normalize().conjugate() * (dq[child].normalize() * Vec3::Z)
        };
        let yaw = |v: Vec3| v.x.atan2(v.z).abs().to_degrees();
        out.max_trunk_yaw_deg = yaw(forward(J_PELVIS, J_SPINE2));
        let head = forward(J_SPINE2, J_HEAD);
        out.max_head_yaw_deg = yaw(head);
        out.max_head_pitch_deg = head.y.atan2(head.x.hypot(head.z)).abs().to_degrees();
        out.max_eye_yaw_deg = yaw(forward(J_HEAD, J_LEYE)).max(yaw(forward(J_HEAD, J_REYE)));
        let fingers = std::array::from_fn(|i| {
            let j = finger(i);
            (dq[JOINT_PARENT[j].unwrap()].conjugate() * dq[j]).normalize()
        });
        let Some(old) = self.prev.replace(Sample {
            actor,
            at,
            feet,
            grip,
            fingers,
        }) else {
            return out;
        };
        let dt = (at - old.at) as f32;
        if old.actor != actor || dt <= 0. || dt > interval * 1.5 {
            self.velocity = None;
            self.acceleration = None;
            return out;
        }
        if let (Some(a), Some(b)) = (old.feet, feet) {
            for (now, before) in b.into_iter().zip(a) {
                now.compare(before, dt, &mut out);
            }
        }
        if let (Some(a), Some(b)) = (old.grip, grip)
            && a.object == b.object
            && a.left == b.left
        {
            out.grip_pairs = 1;
            out.max_grip_drift_m_s = (a.hand - a.target).distance(b.hand - b.target) / dt;
        }
        let velocity = std::array::from_fn(|i| {
            let delta = fingers[i] * old.fingers[i].conjugate();
            // q and -q represent exactly the same orientation.
            let w = (if delta.w < 0. { -delta } else { delta }).to_scaled_axis() / dt;
            out.max_finger_speed_rad_s = out.max_finger_speed_rad_s.max(w.length());
            w
        });
        out.finger_pairs = 1;
        if let Some((prior_dt, v)) = self.velocity.replace((dt, velocity)) {
            let span = 0.5 * (prior_dt + dt);
            let accel = std::array::from_fn(|i| {
                // Report the smaller speed projected onto the opposite
                // direction. A large deceleration to a stop is no reversal.
                let reverse =
                    -velocity[i].dot(v[i]) / v[i].length().max(velocity[i].length()).max(1e-8);
                if reverse > out.max_finger_reversal_rad_s {
                    out.max_finger_reversal_rad_s = reverse;
                    out.reversal_joint = Some(finger(i));
                }
                let a = (velocity[i] - v[i]) / span;
                out.max_finger_accel_rad_s2 = out.max_finger_accel_rad_s2.max(a.length());
                a
            });
            if let Some((prior_span, a)) = self.acceleration.replace((span, accel)) {
                for (before, now) in a.into_iter().zip(accel) {
                    let jerk = before.distance(now) / (0.5 * (span + prior_span));
                    out.max_finger_jerk_rad_s3 = out.max_finger_jerk_rad_s3.max(jerk);
                }
            }
        }
        out
    }
}

/// The original sandbox has only a bind skeleton. The café feed supplies
/// its own skinned sole marks when a fitted body is available.
pub fn bind_soles(
    pose: &BipPose,
    bind: &[[f32; 3]],
    origin: Vec3,
    turn: Quat,
    scale: f32,
    stance: [bool; 2],
    ground: &impl Fn(f64, f64) -> f64,
) -> [Sole; 2] {
    std::array::from_fn(|side| {
        let foot = [J_L_FOOT, J_R_FOOT][side];
        let marks = [foot, foot + 1]
            .map(|j| origin + turn * ((pose.pos[j] - pose.dq[j] * Vec3::Y * bind[j][1]) * scale));
        let clearance = marks.map(|p| p.y - ground(f64::from(p.x), f64::from(p.z)) as f32);
        Sole {
            marks,
            clearance,
            planted: stance[side],
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const REST: [Quat; LIVE_POSE_JOINTS] = [Quat::IDENTITY; LIVE_POSE_JOINTS];

    #[test]
    fn gaze_is_parent_relative_even_on_a_leaning_torso() {
        let mut posed = REST;
        posed[J_PELVIS] = Quat::from_rotation_y(1.2);
        posed[J_SPINE2] = posed[J_PELVIS] * Quat::from_rotation_z(-0.3);
        posed[J_HEAD] = posed[J_SPINE2] * Quat::from_rotation_y(1.) * Quat::from_rotation_x(-0.2);
        posed[J_LEYE] = posed[J_HEAD] * Quat::from_rotation_y(-0.4);
        posed[J_REYE] = posed[J_HEAD] * Quat::from_rotation_y(-0.35);
        let mut log = ContactHistory::default();
        let sample = log.sample(2, 0., 1. / 30., &posed, None, None);
        assert!(sample.max_trunk_yaw_deg < 0.001);
        assert!((sample.max_head_yaw_deg.to_radians() - 1.).abs() < 1e-4);
        assert!((sample.max_head_pitch_deg.to_radians() - 0.2).abs() < 1e-4);
        assert!((sample.max_eye_yaw_deg.to_radians() - 0.4).abs() < 1e-4);
    }

    #[test]
    fn sole_marks_use_the_rotated_foot_and_the_measured_floor() {
        let bind = eo_agents::npc_live_motion::canonical_bip_bind();
        let pose = BipPose {
            pos: bind.map(Vec3::from),
            ..Default::default()
        };
        let feet = bind_soles(
            &pose,
            &bind,
            Vec3::Y * 1.8,
            Quat::from_rotation_y(1.2),
            1.09,
            [true, false],
            &|_, _| 1.8,
        );
        assert!(feet[0].planted && !feet[1].planted);
        for foot in feet {
            assert!(foot.clearance.iter().all(|d| d.abs() < 1e-5));
            assert!(foot.marks[0].distance(foot.marks[1]) > 0.07);
        }
    }

    #[test]
    fn rolling_heel_has_contact_travel_while_a_fixed_toe_has_no_slide() {
        let mut sole = Sole {
            marks: [Vec3::ZERO, Vec3::Z * 0.2],
            clearance: [0.; 2],
            planted: true,
        };
        let flat = sole;
        sole.marks[0] = sole.marks[1] - Quat::from_rotation_x(0.4) * sole.marks[1];
        sole.clearance[0] = sole.marks[0].y;
        let mut a = ContactStats::default();
        sole.compare(flat, 1. / 60., &mut a);
        assert_eq!(a.support_pairs, 1);
        assert!(a.max_contact_travel_m > 0.09 && a.max_sole_slip_m_s < 1e-5);
        let toe = sole;
        sole.marks = sole.marks.map(|p| p + Vec3::X * 0.005);
        sole.compare(toe, 1. / 60., &mut a);
        assert!((a.max_planted_slip_m_s - 0.30).abs() < 1e-5);
        sole.clearance = [0.0, 0.1];
        sole.compare(toe, 1. / 60., &mut a);
        assert_eq!(a.support_pairs, 2, "no shared contact between heel and toe");
    }

    #[test]
    fn changing_support_location_does_not_count_as_losing_the_handle() {
        let mut h = ContactHistory::default();
        let mut g = Grip {
            object: 37,
            left: false,
            hand: Vec3::X,
            target: Vec3::X,
        };
        h.sample(8, 0., 0.02, &REST, None, Some(g));
        g.hand += Vec3::Z * 0.1;
        g.target += Vec3::Z * 0.1;
        let a = h.sample(8, 0.02, 0.02, &REST, None, Some(g));
        assert_eq!(a.grip_pairs, 1);
        assert_eq!(a.max_grip_drift_m_s, 0.);
        g.hand += Vec3::X * 0.01;
        assert!(
            (h.sample(8, 0.04, 0.02, &REST, None, Some(g))
                .max_grip_drift_m_s
                - 0.5)
                .abs()
                < 1e-5
        );
        g.left = true;
        assert_eq!(h.sample(8, 0.06, 0.02, &REST, None, Some(g)).grip_pairs, 0);
        g.object += 1;
        assert_eq!(h.sample(8, 0.08, 0.02, &REST, None, Some(g)).grip_pairs, 0);
    }

    #[test]
    fn fingers_ignore_wrist_motion_quaternion_sign_and_missing_frames() {
        let mut h = ContactHistory::default();
        h.sample(7, 0., 0.02, &REST, None, None);
        let mut moved = [Quat::from_rotation_y(0.7); LIVE_POSE_JOINTS];
        moved[J_L_FINGER0 + 1] = -moved[J_L_FINGER0 + 1];
        let a = h.sample(7, 0.02, 0.02, &moved, None, None);
        assert!(a.max_finger_speed_rad_s < 1e-5);
        moved[J_L_FINGER0] *= Quat::from_rotation_z(0.45);
        assert_eq!(h.sample(7, 0.06, 0.02, &moved, None, None).finger_pairs, 0);
        assert_eq!(h.sample(9, 0.08, 0.02, &REST, None, None).finger_pairs, 0);
        assert_eq!(h.sample(9, 0.07, 0.02, &moved, None, None).finger_pairs, 0);
    }

    #[test]
    fn time_normalized_reversal_identifies_the_distal_joint() {
        for hz in [30., 60., 120.] {
            let mut h = ContactHistory::default();
            let joint = J_R_FINGER0 + 2;
            for (i, progress) in [0., 1., 2., 3., 2.].into_iter().enumerate() {
                let mut pose = REST;
                pose[joint] = Quat::from_rotation_x(4. * progress / hz);
                let a = h.sample(2, i as f64 / f64::from(hz), 1. / hz, &pose, None, None);
                if i == 3 {
                    assert!(
                        a.max_finger_reversal_rad_s < 1e-5 && a.max_finger_accel_rad_s2 < 0.005
                    );
                } else if i == 4 {
                    assert_eq!(a.reversal_joint, Some(joint));
                    assert!((a.max_finger_reversal_rad_s - 4.).abs() < 0.001);
                    assert!((a.max_finger_accel_rad_s2 - 8. * hz).abs() < 0.02);
                    assert!((a.max_finger_jerk_rad_s3 - 8. * hz * hz).abs() < 2.);
                }
            }
        }
    }
}
