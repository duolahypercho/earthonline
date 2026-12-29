// SPDX-License-Identifier: Apache-2.0
//! Free-walker hand relaxation and gaze timing in the calibrated study.
use super::{BipPose, J_PELVIS, J_L_HAND, J_L_UARM, J_R_HAND, J_R_UARM, hand_local_basis};
use glam::{Quat, Vec3};

// A raised forearm may still have a vertical upper arm.
fn hanging(p: &BipPose, arm: usize, wrist: usize) -> f32 {
    let upper = (p.pos[arm + 1] - p.pos[arm]).normalize_or(Vec3::NEG_Y);
    let lower = (p.pos[wrist] - p.pos[arm + 1]).normalize_or(Vec3::NEG_Y);
    super::smoothstep(0.38, 0.88, (-upper.y).min(-lower.y))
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
    p.rotate_subtree(
        thumb,
        Quat::IDENTITY.slerp(across, (0.40 + 0.09 * open) * weight),
    );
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
            p.rotate_subtree(
                first,
                Quat::from_axis_angle(palm, -side * outward * 0.35 * weight),
            );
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
