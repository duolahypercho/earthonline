//! Level the measured palm and fingers together. An oblique thumb can
//! replace the lowest fingertip between two iterations. Keep a candidate
//! only after resampling every contact so a change of support cannot jump
//! to a worse wrist angle. Cache the settled frame in thigh space.
use super::*;

type Arm = [(Vec3, Quat); 18];

fn loss(g: Gaps, scale: f32, fingers: bool) -> f32 {
    if g.table < 0.005 || g.lowest() * scale < -0.003 || (fingers && g.fingers.is_none()) {
        return f32::INFINITY;
    }
    let floor = (g.lowest() * scale - 0.0015).abs();
    let tilt = g
        .fingers
        .map_or(0., |f| ((g.palm - f) * scale - 0.003).abs());
    2. * floor + tilt
}

#[allow(clippy::too_many_arguments)]
fn candidate(
    surface: &Surface,
    thigh: &Thigh,
    table: Table,
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    i: usize,
    pole: Vec3,
    tilt: Quat,
) -> Option<Gaps> {
    let (shoulder, elbow, wrist, _, _) = ARMS[i];
    pose.rotate_subtree(wrist, tilt);
    let mut g = gaps(surface, thigh, table, pose, bind, i)?;
    let orient = pose.dq[wrist];
    let arm =
        pose.pos[shoulder].distance(pose.pos[elbow]) + pose.pos[elbow].distance(pose.pos[wrist]);
    for _ in 0..2 {
        let offset = 0.0015 / table.scale - g.lowest();
        if offset.abs() < 0.0001 {
            break;
        }
        let mut target = pose.pos[wrist] + thigh.normal * offset.clamp(-0.075, 0.075);
        let line = target - pose.pos[shoulder];
        let vertical = line.dot(thigh.normal);
        let horizontal = line - thigh.normal * vertical;
        let available = ((0.995 * arm).powi(2) - vertical * vertical).max(0.).sqrt();
        target -=
            horizontal.normalize_or_zero() * (horizontal.length() - available).clamp(0., 0.045);
        solve_two_bone_ik(pose, shoulder, elbow, wrist, target, pole);
        pose.rotate_subtree(wrist, orient * pose.dq[wrist].inverse());
        g = gaps(surface, thigh, table, pose, bind, i)?;
    }
    Some(g)
}

fn level(
    surface: &Surface,
    thigh: &Thigh,
    table: Table,
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    i: usize,
) -> Option<Gaps> {
    let (shoulder, elbow, wrist, _, _) = ARMS[i];
    let initial = gaps(surface, thigh, table, pose, bind, i)?;
    if initial.table < 0.005 || initial.palm.abs() * table.scale > 0.115 {
        return None;
    }
    let old = arm_snapshot(pose, i);
    let pole = pose.pos[elbow] - pose.pos[shoulder];
    let fingers = surface.hand.iter().any(|(_, f)| *f);
    let mut best = old;
    let mut measured = initial;
    let mut score = loss(initial, table.scale, fingers);
    // A settled frame is the common case. The bounded search only runs
    // on acquisition or when the measured cloth has moved away.
    if score < 0.002 {
        return Some(initial);
    }
    for size in [0.67_f32, 0.38, 0.18, 0.08, 0.036] {
        let from = best;
        let gap = measured;
        let span = gap.separation.length();
        let error = gap
            .fingers
            .map_or(0., |f| gap.palm - f - 0.003 / table.scale);
        let axis = gap
            .separation
            .cross(thigh.normal)
            .normalize_or(thigh.lateral);
        let turn = error.atan2(span).clamp(-size, size);
        // A directional estimate is cheap. Only probe smaller angles and
        // the other axes when that estimate switched to a different pad.
        let mut trial = |angle: f32, dir: Vec3| {
            restore_arm(pose, i, from);
            let tilt = Quat::from_axis_angle(dir, angle);
            if let Some(g) = candidate(surface, thigh, table, pose, bind, i, pole, tilt) {
                let value = loss(g, table.scale, fingers);
                if value < score && pose.pos[wrist].distance(old[2].0) * table.scale < 0.16 {
                    measured = g;
                    score = value;
                    best = arm_snapshot(pose, i);
                }
            }
            score
        };
        if trial(turn, axis) < 0.0025 {
            break;
        }
        if !fingers {
            break;
        }
        if trial(turn * 0.5, axis) < 0.0025 {
            break;
        }
        let step = size.min(0.24);
        if trial(step, thigh.lateral) < 0.0025
            || trial(-step, thigh.lateral) < 0.0025
            || trial(step, thigh.along) < 0.0025
            || trial(-step, thigh.along) < 0.0025
        {
            break;
        }
    }
    restore_arm(pose, i, best);
    score.is_finite().then_some(measured)
}

// Move the wrist on a short arc between the chair animation and the
// support point. Blending shoulder and elbow in world space separately
// can swing the wrist off the edge of the lap during release.
fn blend(pose: &mut BipPose, bind: &[[f32; 3]], side: usize, from: Arm, weight: f32) {
    let (shoulder, elbow, wrist, _, _) = ARMS[side];
    let settled = arm_snapshot(pose, side);
    let target = from[2].0.lerp(settled[2].0, weight);
    let pole = from[1].0.lerp(settled[1].0, weight) - pose.pos[shoulder];
    solve_two_bone_ik(pose, shoulder, elbow, wrist, target, pole);
    for offset in 2..from.len() {
        let j = shoulder + offset;
        pose.dq[j] = from[offset].1.slerp(settled[offset].1, weight).normalize();
        if j > wrist {
            let parent = JOINT_PARENT[j].unwrap();
            let delta = Vec3::from(bind[j]) - Vec3::from(bind[parent]);
            pose.pos[j] = pose.pos[parent] + pose.dq[parent] * delta;
        }
    }
}

/// The wrist and fingers interpolate independently. The arc of a distal
/// pad can pass through the cloth even when both endpoints clear it.
/// First turn the pad toward the surface normal, then use only the
/// remaining clearance error for wrist travel. Resample the whole hand
/// after each correction because the lowest pad can change.
pub(super) fn clear_partial(
    surface: &Surface, thigh: &Thigh, table: Table, pose: &mut BipPose,
    bind: &[[f32; 3]], i: usize, mut gap: Gaps,
) -> Option<Gaps> {
    let (shoulder, elbow, wrist, _, _) = ARMS[i];
    let before = arm_snapshot(pose, i);
    let target = 0.0015 / table.scale;
    let sample = |p: &BipPose| {
        measure_clearance(surface, thigh, table, p, bind, i, true)
            .filter(|g| g.table >= 0.005)
    };
    for _ in 0..3 {
        let error = target - gap.lowest();
        if error <= 0.0001 { break; }
        let arm = gap.lowest_point - pose.pos[wrist];
        let axis = arm.cross(thigh.normal);
        if let Some(direction) = axis.try_normalize() {
            let turn = error.atan2(axis.length()).min(0.65);
            pose.rotate_subtree(wrist, Quat::from_axis_angle(direction, turn));
            let Some(next) = sample(pose) else {
                restore_arm(pose, i, before);
                return None;
            };
            gap = next;
        }
        let offset = target - gap.lowest();
        if offset <= 0.0001 { break; }
        let rotation = pose.dq[wrist];
        let pole = pose.pos[elbow] - pose.pos[shoulder];
        let goal = pose.pos[wrist] + thigh.normal * offset;
        solve_two_bone_ik(pose, shoulder, elbow, wrist, goal, pole);
        pose.rotate_subtree(wrist, rotation * pose.dq[wrist].inverse());
        let Some(next) = sample(pose) else {
            restore_arm(pose, i, before);
            return None;
        };
        gap = next;
    }
    if gap.table < 0.005 || gap.lowest() * table.scale < -0.003 {
        restore_arm(pose, i, before);
        return None;
    }
    Some(gap)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn place(
    surface: &Surface,
    table: Table,
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    i: usize,
    weight: f32,
    memory: &mut Option<Box<Rest>>,
    social: f32,
    speaking: bool,
) -> Option<(Gaps, f32)> {
    let thigh = Thigh::new(surface, pose, bind, i)?;
    let raw = arm_snapshot(pose, i);
    let prior = memory.is_some();
    if let Some(last) = memory {
        last.place(pose, bind, i);
    } else if speaking {
        neutral(pose, bind, i, social);
    }
    let mut g = level(surface, &thigh, table, pose, bind, i);
    // On first acquisition a crossed hand or an overhanging wrist may
    // have no pads over this thigh. Prepare an uncrossed resting target.
    if g.is_none_or(|x| {
        x.palm * table.scale > 0.014 || x.fingers.is_some_and(|v| v * table.scale > 0.009)
    }) && surface.hand.iter().any(|(_, f)| *f)
        && (!prior || g.is_none())
    {
        let saved = arm_snapshot(pose, i);
        restore_arm(pose, i, raw);
        neutral(pose, bind, i, social);
        let alt = level(surface, &thigh, table, pose, bind, i);
        let cost = |g: Option<Gaps>| g.map_or(f32::INFINITY, |v| loss(v, table.scale, true));
        if cost(alt) < cost(g) {
            g = alt;
        } else {
            restore_arm(pose, i, saved);
        }
    }
    let Some(mut measured) = g else {
        restore_arm(pose, i, raw);
        return None;
    };
    if !prior {
        *memory = Some(Box::new(Rest::capture(pose, i)));
    }
    if weight < 1. {
        blend(pose, bind, i, raw, weight);
        let partial = measure_clearance(surface, &thigh, table, pose, bind, i, true);
        let Some(actual) = partial.and_then(|x| {
            clear_partial(surface, &thigh, table, pose, bind, i, x)
        })
        else {
            restore_arm(pose, i, raw);
            return None;
        };
        measured = actual;
    }
    Some((
        measured,
        pose.pos[ARMS[i].2].distance(raw[2].0) * table.scale,
    ))
}

#[cfg(test)]
pub(super) fn solve(
    surface: &Surface,
    table: Table,
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    i: usize,
    weight: f32,
) -> Option<(Gaps, f32)> {
    place(surface, table, pose, bind, i, weight, &mut None, 0.5, false)
}
