use super::smooth;
use crate::pose_edit::{self, Side};
use crate::skeleton::{BipSkeleton, Pose};
use glam::{Quat, Vec3};

pub const BOARDING_GRIP_DEPTH: f32 = 0.40;

fn boarding_grip_height(t: f32) -> f32 { 1.43 - 1.07 * smooth(0.18, 0.65, t) }

/// Root height relative to the lip during the reach and push.
pub fn boarding_rise(t: f32) -> f32 {
    let held = -boarding_grip_height(t);
    held + (0.05 - held) * smooth(0.41, 0.65, t)
}

pub fn crossing(t: f32) -> f32 { smooth(0.54, 0.97, t) }
pub fn landing(t: f32) -> f32 { smooth(0.77, 1.0, t) }

pub(super) fn pose(sk: &BipSkeleton, standing: &Pose, t: f32) -> Pose {
    let mut pose = standing.clone();
    let tuck = smooth(0.22, 0.57, t) * (1.0 - smooth(0.72, 0.98, t));
    for point in &mut pose.0 { point.y -= 0.42 * tuck; }
    let hip = pose.0[0];
    let load = smooth(0.04, 0.30, t) * (1.0 - smooth(0.57, 0.94, t));
    let spine = pose_edit::joint("Bip01 Spine");
    pose_edit::rotate(sk, &mut pose.0, &mut pose.1, spine, hip, Quat::from_rotation_x(0.56 * load));
    let grip = smooth(0.0, 0.20, t) * (1.0 - smooth(0.61, 0.85, t));
    for (side, sign, delay) in [(Side::Left, 1.0, 0.0), (Side::Right, -1.0, 0.16)] {
        let hand = side.j("Hand");
        let palm = pose.0[hand].lerp(pose.0[side.j("Finger2")], 0.65);
        let target = pose.0[hand] - palm + Vec3::new(sign * 0.23, boarding_grip_height(t), BOARDING_GRIP_DEPTH);
        let reach = pose.0[hand].lerp(target, grip);
        pose_edit::reach(sk, &mut pose.0, &mut pose.1, side, reach, Vec3::new(sign * 0.5, -0.65, 0.0));
        let step = smooth(0.24 + delay, 0.54 + delay, t) * (1.0 - smooth(0.68 + delay, 0.99, t));
        if tuck > 0.0 || step > 0.0 {
            let forward = smooth(0.41 + delay, 0.60 + delay, t);
            let mut foot = pose_edit::sole(sk, standing, side) + Vec3::new(0.0, 0.43 * step, 0.19 * step * forward);
            // A foot bears weight before the hands let go. Use the measured yacht
            // coaming-to-cockpit offset as the reference for the shared clip.
            let across = -BOARDING_GRIP_DEPTH + (BOARDING_GRIP_DEPTH + 0.81) * crossing(t);
            let rise = boarding_rise(t);
            let height = rise + (-0.46 - rise) * landing(t);
            let (contact, weight) = if side == Side::Left {
                (Vec3::new(foot.x, 0.025 - height, 0.025 - across),
                    smooth(0.51, 0.64, t) * (1.0 - smooth(0.78, 0.94, t)))
            } else {
                (Vec3::new(foot.x, -0.44 - height, 0.64 - across),
                    smooth(0.72, 0.86, t) * (1.0 - smooth(0.92, 1.0, t)))
            };
            foot = foot.lerp(contact, weight);
            pose_edit::plant_shoe(sk, &mut pose, side, foot, sign);
        }
    }
    pose
}
