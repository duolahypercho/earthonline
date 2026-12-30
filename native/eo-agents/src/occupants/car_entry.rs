use super::{door_fraction, settling, smooth};
use crate::pose_edit::{self, Side};
use crate::skeleton::{BipSkeleton, Pose};
use glam::{Quat, Vec3};

/// Keep the pelvis behind the sill as the driver ducks under the roof.
pub fn sill_offset(sit: f32) -> Vec3 {
    let crossing = 4.0 * sit * (1.0 - sit);
    Vec3::new(0.0, -0.075 * crossing, -0.105 * crossing)
}

/// The low car and high van references come from the handles, door hinges and front seats of the
/// sedan and deliveryVan the game draws (vehicle_rig.rs reads the same nodes). The live root follows the marks of the actual car.
pub(super) fn pose(sk: &BipSkeleton, standing: &Pose, seated: &Pose, high: bool, t: f32) -> Pose {
    if t <= 0.0 { return standing.clone(); }
    if t >= 1.0 { return seated.clone(); }
    let (handle, hinge, seat, swing) = if high {
        (Vec3::new(0.959, 1.217, 0.646), Vec3::new(0.990, 0.979, 1.555), Vec3::new(0.46, 0.98, 0.64), 1.204)
    } else {
        (Vec3::new(0.880, 0.863, 0.041), Vec3::new(0.879, 0.843, 0.962), Vec3::new(0.37, 0.49, -0.10), 1.134)
    };
    let station = (handle + Vec3::new(super::HANDLE_STANDOFF, 0.0, -super::HANDLE_SETBACK)).with_y(0.0);
    let sit = settling(t);
    let (root, yaw) = super::entry_path(station, seat, 1.0, 1.0, t);
    let facing = Quat::from_rotation_y(yaw);
    let local = |world: Vec3| facing.inverse() * (world - root);
    let mut pose = pose_edit::blend(sk, standing, seated, sit);

    let latch_load = smooth(0.0, 0.065, t) * (1.0 - smooth(0.13, 0.22, t));
    let duck = smooth(0.20, 0.40, t) * (1.0 - smooth(0.60, 0.77, t));
    let close = smooth(0.64, 0.79, t) * (1.0 - smooth(0.87, 0.98, t));
    let hip = pose.0[0];
    for p in &mut pose.0 { p.y -= 0.105 * duck; }
    let spine = pose_edit::joint("Bip01 Spine");
    // past the pillar: head and near shoulder lead, bent low and away from it, the hip first on the seat
    let pillar = smooth(0.34, 0.44, t) * (1.0 - smooth(0.62, 0.74, t));
    let lean = Quat::from_rotation_z(-0.17 * close + 0.25 * pillar) * Quat::from_rotation_x(0.50 * duck + 0.46 * latch_load + 0.35 * pillar);
    pose_edit::rotate(sk, &mut pose.0, &mut pose.1, spine, hip, lean);

    // The legs come in last, the one toward the nose first, once the hips are on the cushion.
    // outside, the shoes go round under the body as it turns, then stay where they stood in the
    // doorway while the hips go in
    let (stood, stood_yaw) = super::entry_path(station, seat, 1.0, 1.0, t.min(0.40));
    let start_facing = Quat::from_rotation_y(stood_yaw);
    // Climb a high sill earlier. Leaving the trailing foot planted until
    // the pelvis reaches the high seat locks the knee at full extension.
    let lead = if high { smooth(0.46, 0.65, t) } else { smooth(0.52, 0.68, t) };
    let follow = if high { smooth(0.65, 0.88, t) } else { smooth(0.70, 0.86, t) };
    for (side, sign, step) in [(Side::Right, -1.0, lead), (Side::Left, 1.0, follow)] {
        let turning = smooth(if sign < 0.0 { 0.16 } else { 0.28 }, if sign < 0.0 { 0.28 } else { 0.40 }, t);
        let outside = stood.with_y(station.y) + start_facing * pose_edit::sole(sk, standing, side)
            + Vec3::Y * (0.24 * turning * (1.0 - turning));
        let inside = seat + pose_edit::sole(sk, seated, side);
        let lift = if high { 0.30 } else { 0.22 };
        let rise = 4.0 * step * (1.0 - step) * lift;
        let shoe = outside.lerp(inside, step) + Vec3::Y * rise;
        let weight = smooth(0.16, 0.25, t) * (1.0 - smooth(0.84, 0.90, t));
        if weight > 0.0 {
            let target = pose_edit::sole(sk, &pose, side).lerp(local(shoe), weight);
            pose_edit::plant_shoe_lifted(sk, &mut pose, side, target, sign, rise);
        }
    }

    let leaf = Quat::from_rotation_y(-swing * door_fraction(t));
    let open = smooth(0.0, 0.075, t) * (1.0 - smooth(0.20, 0.34, t));
    let arm = Side::Left;
    let wrist = arm.j("Hand");
    if open > 0.0 || close > 0.0 {
        let (mark, weight) = if open > 0.0 {
            (handle - hinge, open)
        } else {
            // The inside pull is nearer the hinge than the exterior latch.
            ((handle - hinge) * 0.55 + Vec3::new(-0.14, -0.04, 0.0), close)
        };
        let grip = local(hinge + leaf * mark);
        let knuckle = arm.j("Finger2");
        let palm = pose.0[wrist].lerp(pose.0[knuckle], 0.65);
        let desired = palm.lerp(grip, weight);
        // Rotating the elbow changes the wrist-to-palm offset. Correct it once in the bake.
        for _ in 0..2 {
            let palm = pose.0[wrist].lerp(pose.0[knuckle], 0.65);
            let target = pose.0[wrist] + desired - palm;
            pose_edit::reach(sk, &mut pose.0, &mut pose.1, arm, target, Vec3::new(0.45, -0.72, -0.12));
        }
    }
    pose
}
