//! Local swimming on the live Bip01 skeleton. Distances are fractions of
//! the avatar's measured limbs. Phase comes from the fixed-step stroke.
use crate::pose_pool::*;
use glam::{Quat, Vec3};
#[cfg(test)]
use std::f32::consts::PI;

pub struct Stroke {
    pub phase: f32,
    pub effort: f32,
    /// Positive when descending.
    pub pitch: f32,
    pub surface: bool,
    /// Resting waterline relative to the controller's feet, in model units.
    pub waterline: f32,
}

pub fn pose(bind: &[[f32; 3]], s: &Stroke) -> BipPose {
    let mut p = BipPose::bind(bind);
    let drive = s.effort.clamp(0.0, 1.0);
    let (sin, cos) = s.phase.sin_cos();
    // Go from upright sculling to horizontal. Roll the shoulders farther
    // than the hips. Turn the head to breathe during one surface recovery.
    let pitch = drive * (1.37 + s.pitch);
    let roll = 0.52 * sin * drive;
    let length = (p.pos[J_HEAD] - p.pos[J_PELVIS]).length();
    let chest = Quat::from_rotation_x(pitch);
    let root = Vec3::new(
        0.0,
        s.waterline - length * (0.76 - 0.51 * drive),
        -0.24 * pitch.sin(),
    );
    p.pos[J_PELVIS] = root;
    p.solve_fk(bind);
    p.rotate_subtree(J_PELVIS, chest * Quat::from_rotation_y(0.5 * roll));
    p.rotate_subtree(
        J_SPINE1,
        chest * Quat::from_rotation_y(0.5 * roll) * chest.inverse(),
    );
    let breath = if s.surface {
        (-sin).max(0.0).powi(3) * drive
    } else {
        0.0
    };
    p.rotate_subtree(
        J_NECK,
        Quat::from_rotation_x(-0.31 * drive - 0.14 * breath)
            * chest
            * Quat::from_rotation_y(-0.84 * breath)
            * chest.inverse(),
    );

    for (side, upper, elbow, hand, thigh, knee, foot) in [
        (
            1.0, J_L_UARM, J_L_FARM, J_L_HAND, J_L_THIGH, J_L_CALF, J_L_FOOT,
        ),
        (
            -1.0, J_R_UARM, J_R_FARM, J_R_HAND, J_R_THIGH, J_R_CALF, J_R_FOOT,
        ),
    ] {
        let (pull, reach) = (sin * side, cos * side);
        let arm = p.pos[upper].distance(p.pos[elbow]) + p.pos[elbow].distance(p.pos[hand]);
        let leg = p.pos[thigh].distance(p.pos[knee]) + p.pos[knee].distance(p.pos[foot]);
        // Catch out front, sweep down and back, then lead recovery with
        // the elbow. Underwater recovery stays close to the rib cage.
        let recover = (-pull).max(0.0);
        let lift = if s.surface { 0.34 } else { -0.12 };
        let crawl = Vec3::new(
            side * (0.12 + 0.55 * recover),
            reach * (0.83 + 0.12 * reach),
            0.19 + 0.66 * pull.max(0.0) - (0.19 + lift) * recover,
        );
        let scull = Vec3::new(
            side * (0.48 + 0.29 * cos),
            -0.28 + 0.11 * sin,
            0.49 - 0.13 * cos,
        );
        let wrist = p.pos[upper] + chest * scull.lerp(crawl, drive) * arm;
        let pole = chest * Vec3::new(side, -0.42, -0.38 - recover);
        solve_two_bone_ik(&mut p, upper, elbow, hand, wrist, pole);
        let fingers = (p.pos[hand] - p.pos[elbow]).normalize_or(Vec3::Z);
        orient_hand_frame(
            &mut p,
            side < 0.0,
            fingers,
            chest * Vec3::new(-side * 0.12, -0.6, 0.9),
        );

        // Alternating circular kicks at rest, six hip-led beats per full crawl.
        let tread = Vec3::new(
            side * (0.23 + 0.16 * reach),
            -0.54 + 0.14 * pull,
            -0.05 - 0.18 * reach,
        );
        let flutter = Vec3::new(
            side * 0.065,
            -0.96,
            side * 0.20 * (3.0 * s.phase - 0.48).sin(),
        );
        let ankle = p.pos[thigh] + chest * tread.lerp(flutter, drive) * leg;
        solve_two_bone_ik(
            &mut p,
            thigh,
            knee,
            foot,
            ankle,
            chest * Vec3::new(side * 0.42 * (1.0 - drive), 0.2, 1.0),
        );
        p.rotate_subtree(foot, Quat::from_rotation_x(0.92 * drive));
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swim_cycle_alternates_the_catch_and_preserves_limb_lengths() {
        let mut b = [[0.0; 3]; LIVE_POSE_JOINTS];
        for k in 0..=J_HEAD {
            b[k][1] = 0.87 + 0.13 * k as f32;
        }
        for (side, a, h) in [(1.0, J_L_UARM, J_L_THIGH), (-1.0, J_R_UARM, J_R_THIGH)] {
            b[a - 1] = [0.08 * side, 1.35, 0.0];
            for i in 0..3 {
                b[a + i] = [side * (0.18 + 0.29 * i as f32), 1.35, 0.0];
                b[h + i] = [0.1 * side, 0.87 - 0.42 * i as f32, 0.0];
            }
            for i in 0..15 {
                b[a + 3 + i] = [side * 0.84, 1.35, 0.01 * i as f32];
            }
        }
        for frame in 0..=60 {
            let phase = frame as f32 * PI / 30.0;
            let p = pose(
                &b,
                &Stroke {
                    phase,
                    effort: 1.0,
                    pitch: 0.0,
                    surface: true,
                    waterline: 1.1,
                },
            );
            if frame == 0 {
                assert!(p.pos[J_L_HAND].z > p.pos[J_R_HAND].z + 0.6);
            }
            if frame == 30 {
                assert!(p.pos[J_R_HAND].z > p.pos[J_L_HAND].z + 0.6);
            }
            let mut fk = p.clone();
            fk.solve_fk(&b);
            for j in 0..LIVE_POSE_JOINTS {
                assert!(
                    p.dq[j].is_normalized() && fk.pos[j].distance(p.pos[j]) < 1e-4,
                    "{frame} {j}"
                );
            }
        }
    }
}
