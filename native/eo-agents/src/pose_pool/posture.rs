//! Small additive motions in the fitted actor's own joint frame.
//! The rest solve owns both feet, including the heel-to-toe roll.
use super::{
    BipPose, J_HEAD, J_L_FOOT, J_L_HAND, J_L_TOE, J_L_UARM, J_NECK, J_PELVIS, J_R_FOOT, J_R_HAND,
    J_R_TOE, J_R_UARM, J_SPINE, J_SPINE2, hand_local_basis,
};
use glam::{Quat, Vec3};

pub(super) fn support(time: f64, citizen: u64) -> f32 {
    // Dwell longer on each supporting leg than on the transfer.
    let t = time * 0.29 + (citizen % 4093) as f64 * 0.72;
    (2.85 * (t + 0.18 * (1.63 * t).sin()).sin()).tanh() as f32
}

pub(super) fn upper(p: &mut BipPose, shift: f32) {
    let roll = shift * 0.058;
    p.rotate_subtree(J_SPINE, Quat::from_rotation_z(roll));
    p.rotate_subtree(J_SPINE2, Quat::from_rotation_y(0.094 * shift));
    // The shoulder on the loaded side drops, countering the
    // obliquity of the pelvis. Keep the gaze close to level.
    p.rotate_subtree(J_SPINE2, Quat::from_rotation_z(-2.18 * roll));
    p.rotate_subtree(J_NECK, Quat::from_rotation_z(0.72 * roll));
    p.rotate_subtree(J_HEAD, Quat::from_rotation_y(-0.076 * shift));
}

// A raised forearm may still have a vertical upper arm.
fn hanging(p: &BipPose, arm: usize, wrist: usize) -> f32 {
    let upper = (p.pos[arm + 1] - p.pos[arm]).normalize_or(Vec3::NEG_Y);
    let lower = (p.pos[wrist] - p.pos[arm + 1]).normalize_or(Vec3::NEG_Y);
    super::smoothstep(0.38, 0.88, (-upper.y).min(-lower.y))
}

/// Finish each free hand after gesture blending.
pub(crate) fn relax_hands(p: &mut BipPose, shift: f32, gesture: [f32; 2]) {
    for (arm, wrist, right, side) in [
        (J_L_UARM, J_L_HAND, false, 1.),
        (J_R_UARM, J_R_HAND, true, -1.),
    ] {
        let weight = hanging(p, arm, wrist) * (1. - gesture[right as usize]);
        if weight <= 0. {
            continue;
        }
        // Allow the arms to hang under gravity rather than following the
        // roll of the ribcage. The hand clearance solve runs afterwards.
        let down = (p.pos[wrist] - p.pos[arm]).normalize_or(Vec3::NEG_Y);
        // Let the elbow hang slightly outside the shoulder. The cuff and
        // the fingertips need space while the pelvis shifts underneath.
        let to_rest = Vec3::new(0.118 * side, -1., 0.105 - 0.112 * shift * side).normalize();
        let q = Quat::from_rotation_arc(down, to_rest);
        let a = q.to_axis_angle().1;
        p.rotate_subtree(
            arm,
            Quat::IDENTITY.slerp(q, (0.205 / a.max(0.001)).min(0.93) * weight),
        );
        p.rotate_subtree(
            arm + 1,
            Quat::from_rotation_x((-0.120 + 0.126 * side * shift) * weight),
        );

        // A hanging palm follows the forearm, with a small deflection
        // from gravity. Do this before the garment clearance solve.
        let lower = (p.pos[wrist] - p.pos[arm + 1]).normalize_or(Vec3::NEG_Y);
        let (along, _, _) = hand_local_basis(p, right);
        let aim = lower.lerp(Vec3::NEG_Y, 0.18).normalize_or(lower);
        let q = Quat::from_rotation_arc(along, aim);
        p.rotate_subtree(wrist, Quat::IDENTITY.slerp(q, 0.82 * weight));
        fingers(p, arm, wrist, right, side, (0.76 + 0.13 * side * shift) * weight);
    }
}

/// Keep heel timing and fore-aft arm swing from the clip. Rotate the
/// shoulder in the coronal plane only, then finish each hanging hand.
pub(super) fn swing(p: &mut BipPose, weight: f32) {
    let span = p.pos[J_L_UARM].distance(p.pos[J_R_UARM]);
    for (arm, wrist, right, side) in [
        (J_L_UARM, J_L_HAND, false, 1.),
        (J_R_UARM, J_R_HAND, true, -1.),
    ] {
        let weight = weight * hanging(p, arm, wrist);
        if weight <= 0. {
            continue;
        }
        let rel = p.pos[wrist] - p.pos[J_PELVIS];
        let lateral = side * rel.x;
        // Preserve the retargeted track where the palm passes the hip.
        // Pulling it inward here would make the separating plane change
        // abruptly as the hand approaches the shorts from front or back.
        let clear = super::smoothstep(0.30 * span, 0.80 * span, rel.z.abs());
        let target = span * 0.71 + 0.08 * rel.z.abs();
        let drop = (p.pos[arm].y - p.pos[wrist].y).max(0.1);
        let angle = (lateral - target).atan2(drop).clamp(0., 0.158);
        p.rotate_subtree(arm, Quat::from_rotation_z(-side * weight * clear * angle));
        // A relaxed hand opens as it trails the shoulder and gathers as
        // the forearm comes forward. Use the sampled arm direction, which
        // already includes the clip's lag and the actor's proportions.
        let swing = (p.pos[wrist] - p.pos[arm]).normalize_or(Vec3::NEG_Y);
        let ease = (0.75 + 0.75 * swing.z).clamp(0., 1.);
        fingers(p, arm, wrist, right, side, weight * ease);
    }
}

#[cfg(test)]
#[test]
fn collapsed_knuckle_spacing_keeps_the_hand_finite() {
    use crate::pose_pool::{J_L_HAND, J_L_UARM, LIVE_POSE_JOINTS};
    let mut p = BipPose::bind(&[[0.; 3]; LIVE_POSE_JOINTS]);
    fingers(&mut p, J_L_UARM, J_L_HAND, false, 1., 1.);
    assert!(p.pos.iter().all(|x| x.is_finite()));
    assert!(p.dq.iter().all(|q| q.is_normalized()));
}

fn fingers(p: &mut BipPose, arm: usize, wrist: usize, right: bool, side: f32, weight: f32) {
    // A loose wrist is slightly extended and the thumb follows the
    // outside of the index finger.
    let down = (p.pos[wrist] - p.pos[arm + 1]).normalize_or(Vec3::NEG_Y);
    p.rotate_subtree(wrist, Quat::from_axis_angle(down, -0.25 * side * weight));
    let thumb = wrist + 1;
    let thumb_ray = (p.pos[thumb + 2] - p.pos[thumb]).normalize_or(Vec3::NEG_Y);
    let toward_index = (p.pos[wrist + 5] - p.pos[thumb]).normalize_or(thumb_ray);
    let across = Quat::from_rotation_arc(thumb_ray, toward_index);
    // A fingerless gait starts at the open bind. Measure the remaining
    // gap in knuckle widths. A captured idle thumb already alongside
    // the index needs less help than the outstretched walk thumb.
    let width = p.pos[wrist + 4].distance(p.pos[wrist + 7]);
    let gap = p.pos[thumb + 2].distance(p.pos[wrist + 5]);
    let open = if width > 1e-6 {
        super::smoothstep(2.75 * width, 3.25 * width, gap)
    } else {
        0.
    };
    p.rotate_subtree(thumb, Quat::IDENTITY.slerp(across, (0.40 + 0.09 * open) * weight));
    // Incremental curl on top of the captured pose. A grip has to
    // retain its own axes, so the caller excludes all occupied hands.
    let (along, lateral, palm) = hand_local_basis(p, right);
    let axis = along.cross(palm).normalize_or_zero();
    if axis == Vec3::ZERO {
        return;
    }
    // Use the same load cue as the shoulder. A captured hand can
    // respond at the fingertips without closing its thumb gap.
    let gather = 0.18 * (weight - 0.58).max(0.);
    for digit in 0..4 {
        let first = wrist + 4 + digit * 3;
        let d = digit as f32;
        // Reduce the curl on a digit which is already flexed.
        let ray = (p.pos[first + 2] - p.pos[first]).normalize_or(along);
        let flex = ray.dot(palm).atan2(ray.dot(along));
        // Ease only the outer digits back toward the palm. Work in the
        // current hand frame so a turn of the wrist keeps the same fan.
        let spread = ray.dot(lateral).atan2(ray.dot(along));
        let outward = match digit {
            0 => spread.max(0.),
            3 => spread.min(0.),
            _ => 0.,
        };
        if outward != 0. {
            p.rotate_subtree(first, Quat::from_axis_angle(palm, -side * outward * 0.35 * weight));
        }
        let bend = ((0.49 + 0.097 * d - flex).max(0.) + gather * open).min(0.66);
        for (i, fraction) in [0.53, 0.80].into_iter().enumerate() {
            p.rotate_subtree(
                first + i,
                Quat::from_axis_angle(axis, bend * fraction * weight),
            );
        }

        // The last joint turns the pad but moves no child pivot. Couple
        // it to the actual middle joint, retaining any curl in the clip.
        let proximal = p.pos[first + 1] - p.pos[first];
        let middle = p.pos[first + 2] - p.pos[first + 1];
        let middle_flex = proximal.cross(middle).dot(axis).atan2(proximal.dot(middle));
        let end = first + 2;
        let delta = p.dq[end] * p.dq[end - 1].inverse();
        let twist = Vec3::new(delta.x, delta.y, delta.z).dot(axis) * delta.w.signum();
        let authored = 2. * twist.atan2(delta.w.abs());
        let missing = (0.55 * middle_flex - authored).clamp(0., 0.22);
        let pad = (missing.max(0.38 * bend) + gather * (1. - open)).min(0.26);
        p.rotate_subtree(end, Quat::from_axis_angle(axis, pad * weight));
    }

    // Follow the moving index in the palm plane. The thumb tip has no
    // child landmark either. Keep the authored flexion out of this turn.
    let end = thumb + 2;
    let ray = (p.pos[end] - p.pos[end - 1]).reject_from(palm);
    let index = p.pos[wrist + 4].lerp(p.pos[wrist + 5], 0.5);
    let goal = (index - p.pos[end]).reject_from(palm);
    if ray.length_squared().min(goal.length_squared()) < 1e-10 {
        return;
    }
    let turn = (-side * ray.cross(goal).dot(palm)).atan2(ray.dot(goal));
    let angle = -side * turn.clamp(0., 0.21) * weight;
    p.rotate_subtree(end, Quat::from_axis_angle(palm, angle));
}

/// Shift the centre of mass toward the supporting leg. Do this only on a
/// temporary pose, immediately before the leg IK, never on the clip history.
pub(super) fn transfer(p: &BipPose, shift: f32) -> BipPose {
    let mut shifted = p.clone();
    let span = (p.pos[J_L_FOOT].x - p.pos[J_R_FOOT].x).abs().min(0.27);
    // Roll about the pelvis, maintaining the lumbar offset and rigid
    // hip span. The free knee bends under its lower hip during leg IK.
    let hip = Quat::from_rotation_z(shift * 0.111);
    shifted.rotate_subtree(J_PELVIS, hip);
    shifted.rotate_subtree(J_SPINE, hip.inverse());
    for (i, point) in shifted.pos.iter_mut().enumerate() {
        if matches!(i, J_L_FOOT | J_L_TOE | J_R_FOOT | J_R_TOE) {
            *point = p.pos[i];
            shifted.dq[i] = p.dq[i];
        } else {
            point.x += 0.39 * span * shift;
            point.y -= 0.061 * span * shift * shift;
        }
    }
    // Preserve each knee's original bend direction across the lateral
    // translation. Moving the knee with the pelvis above a fixed foot
    // would otherwise turn the free knee inwards as the leg folds.
    for ankle in [J_L_FOOT, J_R_FOOT] {
        let hip = ankle - 2;
        let knee = ankle - 1;
        let axis = p.pos[ankle] - p.pos[hip];
        let thigh = p.pos[knee] - p.pos[hip];
        let t = thigh.dot(axis) / axis.length_squared().max(1e-6);
        let pole = thigh - t * axis;
        shifted.pos[knee] = shifted.pos[hip].lerp(shifted.pos[ankle], t)
            + pole + (p.dq[J_PELVIS] * Vec3::Z) * (0.12 * span * shift.abs());
    }
    shifted
}

/// Free gaze has stable fixation intervals. The ordinary facial controller
/// adds the fast saccades and convergence for the resulting target.
pub(crate) fn fixation(time: f64, citizen: u64) -> Vec3 {
    let t = time * 0.44 + (citizen % 227) as f64 * 0.54;
    let index = t.floor();
    let point = |k: f64| {
        Vec3::new(
            (k * 2.2).sin() as f32 * 0.46,
            (k * 1.7).cos() as f32 * 0.17 - 0.10,
            3.4 + (k * 0.94).cos() as f32 * 0.85,
        )
    };
    let u = ((t - index) * 16.).clamp(0., 1.) as f32;
    point(index).lerp(point(index + 1.), u * u * (3. - 2. * u))
}
