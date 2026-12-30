//! A full-width café approach has a verified walking mark outside the chair.
//! The seated shoe can land slightly closer if the rig otherwise runs out
//! of leg length before the measured hip contact solver can finish.
use super::{AisleStance, J_PELVIS, LEGS, LIVE_POSE_JOINTS, hip_clearance};
use glam::{Quat, Vec3};

// Authored full-clear mark and the inner limit of the original supported
// side stance. Travel stays strictly between the two, never under the seat.
const CLEAR_SIDE: f32 = 0.548;
const INNER_SIDE: f32 = 0.445;
const MARK_TOLERANCE: f32 = 0.002;
const MIN_BEND: f32 = 0.32;
// Hip clearance is a nominal joint estimate. Reserve part of the same
// thigh length for the actual weighted hem and the articulated pan solve.
const LIFT_RESERVE: f32 = 0.16;

/// Candidate feet in the measured seat's frame. The original clear stance
/// supplies the limits for the independent, one-time skin calibration.
pub(in super::super) fn candidates(
    mark: Vec3, bind: &[[f32; 3]], scale: f32,
) -> Option<(Quat, [Vec3; 2], Vec3)> {
    if bind.len() != LIVE_POSE_JOINTS || !mark.is_finite() || !scale.is_finite() || scale <= 0.
        || (mark.x.abs() - CLEAR_SIDE).abs() > MARK_TOLERANCE
        || (mark.z - 0.14).abs() > MARK_TOLERANCE || (mark.y + 0.46).abs() > MARK_TOLERANCE
    {
        return None;
    }
    let stance = AisleStance::new(mark, Vec3::ZERO, 0., super::SeatSupport::Fixed)?;
    let facing = Quat::from_rotation_y(stance.angle);
    let feet = LEGS.map(|(thigh, _, foot, side)| {
        let mut ankle = stance.ankle(facing, side, bind[thigh][0].abs(), scale);
        ankle.y += bind[foot][1] * scale;
        ankle
    });
    let inward = -mark.x.signum() * Vec3::X * (CLEAR_SIDE - INNER_SIDE);
    Some((facing, feet, inward))
}

pub(in super::super) fn articulated_reach(upper: f32, lower: f32) -> f32 {
    (upper * upper + lower * lower + 2. * upper * lower * MIN_BEND.cos()).sqrt()
        * super::super::TWO_BONE_EXTENSION
}

/// Select a planted ankle once in the chair's frame. The full walking
/// mark, the seated root, floor height and shoe heading are independent.
/// Neither the current blend nor the live root participates, so the same
/// contact is available during the reverse step and a cold seated start.
pub(super) fn landing(
    stance: AisleStance, chair: Vec3, facing: Quat, bind: &[[f32; 3]],
    side: usize, scale: f32, ankle: Vec3,
) -> Vec3 {
    if !scale.is_finite() || scale <= 0. || !chair.is_finite() || !ankle.is_finite()
        || !facing.is_finite() || !stance.point.is_finite() || !stance.angle.is_finite()
    {
        return ankle;
    }
    let Some(&(thigh, calf, foot, _)) = LEGS.get(side) else { return ankle };
    if bind.len() != LIVE_POSE_JOINTS { return ankle; }
    let mark = facing.inverse() * (stance.point - chair);
    if (mark.x.abs() - CLEAR_SIDE).abs() > MARK_TOLERANCE
        || (mark.z - 0.14).abs() > MARK_TOLERANCE
        || (mark.y + 0.46).abs() > MARK_TOLERANCE
        || mark.x.signum() != stance.angle.signum()
    {
        return ankle;
    }
    let limb = |j: usize| Vec3::from(bind[j]) * scale;
    let upper = limb(thigh).distance(limb(calf));
    let lower = limb(calf).distance(limb(foot));
    if !upper.is_finite() || !lower.is_finite() || upper < 0.01 || lower < 0.01 {
        return ankle;
    }
    let reach = articulated_reach(upper, lower);
    let hip = Quat::from_rotation_y(stance.angle) * (limb(thigh) - limb(J_PELVIS))
        + Vec3::Y * (hip_clearance(bind, scale) + upper * LIFT_RESERVE);
    let shoe = facing.inverse() * (ankle - chair);
    let delta = shoe - hip;
    if !delta.is_finite() || delta.length_squared() <= reach * reach { return ankle; }
    let sign = mark.x.signum();
    let room = reach * reach - delta.y * delta.y - delta.z * delta.z;
    if room <= 0. || sign * delta.x <= 0. { return ankle; }
    // Preserve the original fore/aft shoe separation and ankle height.
    // For a short rig that cannot reach even at the inner limit, keep the
    // original safe plant and leave the normal extension cap in charge.
    let inset = sign * delta.x - room.sqrt();
    if !(0. ..=CLEAR_SIDE - INNER_SIDE).contains(&inset) { return ankle; }
    ankle - facing * Vec3::X * (sign * inset)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::SeatSupport;

    fn rig() -> [[f32; 3]; LIVE_POSE_JOINTS] {
        let mut bind = [[0.; 3]; LIVE_POSE_JOINTS];
        bind[J_PELVIS] = [0., 0.91, 0.];
        for (thigh, calf, foot, side) in LEGS {
            let x = side * 0.092;
            bind[thigh] = [x, 0.89, 0.];
            bind[calf] = [x, 0.49, 0.];
            bind[foot] = [x, 0.093, 0.];
        }
        bind
    }

    #[test]
    fn seat_reach_uses_both_live_leg_lengths_and_keeps_the_plant_clear() {
        let bind = rig();
        for sign in [-1., 1.] {
            for yaw in [0., 0.71, std::f32::consts::FRAC_PI_2, -2.34] {
                let chair = Vec3::new(21.05, 0.46, -1.06);
                let facing = Quat::from_rotation_y(yaw);
                let point = chair + facing * Vec3::new(sign * CLEAR_SIDE, -0.46, 0.14);
                let stance = AisleStance::new(point, chair, yaw, SeatSupport::Fixed).unwrap();
                let frame = facing * Quat::from_rotation_y(stance.angle);
                let scale = 0.909;
                for (i, (thigh, calf, foot, side)) in LEGS.into_iter().enumerate() {
                    let mut shoe = stance.ankle(frame, side, bind[thigh][0].abs(), scale);
                    shoe.y += bind[foot][1] * scale;
                    let ankle = landing(stance, chair, facing, &bind, i, scale, shoe);
                    let local = facing.inverse() * (ankle - chair);
                    let delta = facing.inverse() * (shoe - ankle);
                    assert!(delta.x * sign > 0. && delta.x.abs() < 0.103, "inset {delta:?}");
                    assert!(delta.y.abs() < 1e-6 && delta.z.abs() < 1e-6);
                    let upper = Vec3::from(bind[thigh]).distance(Vec3::from(bind[calf])) * scale;
                    let lower = Vec3::from(bind[calf]).distance(Vec3::from(bind[foot])) * scale;
                    let hip = Quat::from_rotation_y(stance.angle)
                        * ((Vec3::from(bind[thigh]) - Vec3::from(bind[J_PELVIS])) * scale)
                        + Vec3::Y * (hip_clearance(&bind, scale) + upper * LIFT_RESERVE);
                    let reach = (upper * upper + lower * lower + 2. * upper * lower * MIN_BEND.cos()).sqrt()
                        * super::super::super::TWO_BONE_EXTENSION;
                    assert!((local.distance(hip) - reach).abs() < 0.00001);
                    for tip in [-0.09, 0., 0.18] {
                        let p = facing.inverse() * (ankle + frame * Vec3::Z * (tip * scale) - chair);
                        assert!(p.x * sign > 0.205 + 0.06);
                        assert!((p - Vec3::new(-sign * 0.06, 0., 0.60)).with_y(0.).length() > 0.2575 + 0.06);
                    }
                }
            }
        }
    }

    #[test]
    fn seat_reach_leaves_ordinary_and_already_reachable_marks_alone() {
        let bind = rig();
        let chair = Vec3::Y * 0.46;
        for (mark, scale) in [(INNER_SIDE, 0.909), (CLEAR_SIDE, 1.12), (CLEAR_SIDE, 0.6)] {
            let stance = AisleStance::new(Vec3::new(mark, 0., 0.14), chair, 0.,
                SeatSupport::Chair(9)).unwrap();
            let frame = Quat::from_rotation_y(stance.angle);
            let mut ankle = stance.ankle(frame, 1., 0.092, scale);
            ankle.y = 0.093 * scale;
            assert_eq!(landing(stance, chair, Quat::IDENTITY, &bind, 0, scale, ankle), ankle);
        }
    }
}
