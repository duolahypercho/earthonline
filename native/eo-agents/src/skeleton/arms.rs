// SPDX-License-Identifier: Apache-2.0
//! Keep a hanging arm close to the clothed flank on the shared bind.
//! The moving-body envelope is in shoulder spans, so the same closed cycle
//! can serve different statures and outfits without adding another palette.

use super::{BakeSrc, BipSkeleton, Pose, rotate_subtree, subtree};
use crate::motion::{Family, GaitKind, hands_occupied_style};
use crate::pose_pool::{BipPose, J_L_THIGH, J_L_UARM, J_PELVIS, J_R_THIGH, J_R_UARM, J_SPINE2, solve_two_bone_ik};
use glam::{Quat, Vec3};

/// A side-on cross section through the moving shirt, inflated by the
/// taper of the sleeve. Compare the whole forearm to the shirt instead
/// of deciding from the wrist alone. Positive angles make room for cloth.
fn shoulder_angle(p: &[Vec3], arm: usize, side: f32, span: f32) -> f32 {
    let shoulder = p[arm];
    let elbow = p[arm + 1];
    let wrist = p[arm + 2];
    let pelvis = p[J_PELVIS];
    let chest = p[J_SPINE2];
    let height = (chest.y - pelvis.y).max(0.1);
    let mut angle = -0.16_f32;
    for i in 0..=6 {
        let t = i as f32 / 6.;
        let sample = elbow.lerp(wrist, t);
        let drop = shoulder.y - sample.y;
        if drop < 0.06 {
            continue;
        }
        let h = ((sample.y - pelvis.y) / height).clamp(0., 1.);
        let d = sample - pelvis.lerp(chest, h);
        let sleeve = span * (0.202 - 0.108 * t * t);
        let depth = d.z / (span * 0.39 + sleeve);
        let width = (span * (0.526 - 0.025 * h) + sleeve) * (1. - depth * depth).max(0.).sqrt();
        angle = angle.max((width - side * d.x) / drop);
    }
    // A loose arm can settle inward. Fade that correction as the hand
    // swings forward or the elbow comes up, keeping the captured reach.
    let d = wrist - shoulder;
    let spread = side * (wrist - pelvis).x;
    let free = ((spread / span - 0.66) * 6.).clamp(0., 1.);
    let forward = ((d.z.abs() / span - 0.30) / 0.40).clamp(0., 1.);
    let hang = ((-d.y / span - 0.58) / 0.36).clamp(0., 1.);
    let drop = (((shoulder.y - elbow.y) / span - 0.32) / 0.4).clamp(0., 1.);
    let settle = -0.16 * free * hang * drop * (1. - forward);
    let blend = ((-d.y / span - 0.1) / 0.45).clamp(0., 1.);
    angle.clamp(settle, 0.25) * blend
}

fn standing_weight(p: &[Vec3], arm: usize, standing: bool) -> f32 {
    if !standing {
        return 1.;
    }
    // Keep a raised hand or a deliberate contact with the waist.
    ((p[J_PELVIS].y + 0.02 - p[arm + 2].y) / 0.10).clamp(0., 1.)
}

/// Settle a consistently wide elbow without moving the captured wrist,
/// even when the hand touches the hip. Classify each arm over the clip
/// so a single low gesture cannot switch the elbow plane between frames.
pub(super) fn resting_elbows(frames: &mut [Pose]) {
    let smooth = |lo: f32, hi: f32, x: f32| {
        let t = ((x - lo) / (hi - lo)).clamp(0., 1.);
        t * t * (3. - 2. * t)
    };
    for (arm, side) in [(J_L_UARM, 1.), (J_R_UARM, -1.)] {
        let hand = arm + 2;
        let mut tilt = Vec::new();
        for (p, _) in frames.iter() {
            let upper = p[arm + 1] - p[arm];
            let span = p[hand] - p[arm];
            let lateral = (p[J_L_THIGH] - p[J_R_THIGH]).normalize_or(Vec3::X) * side;
            if p[hand].y < p[J_PELVIS].y + 0.04
                && span.dot(lateral).abs() < 0.21 && span.z.abs() < 0.18
            {
                tilt.push(upper.dot(lateral).atan2(-upper.y));
            }
        }
        if tilt.is_empty() || tilt.len() < frames.len() / 2 {
            continue;
        }
        tilt.sort_by(f32::total_cmp);
        let weight = smooth(0.26, 0.42, tilt[tilt.len() / 2]);
        if weight == 0. {
            continue;
        }
        for (p, q) in frames.iter_mut() {
            let u = p[arm + 1] - p[arm];
            let span = p[hand] - p[arm];
            let lateral = (p[J_L_THIGH] - p[J_R_THIGH]).normalize_or(Vec3::X) * side;
            // The elbow lies on a circle about the shoulder-wrist line.
            // Intersect it with the limiting plane and use its rear branch.
            let plane = lateral + Vec3::Y * 0.305;
            let amount = weight * (1. - smooth(0.12, 0.24, p[hand].y - p[J_PELVIS].y))
                * smooth(0., 0.032, u.dot(plane));
            if amount == 0. {
                continue;
            }
            let axis = span.normalize_or_zero();
            let fixed = axis * axis.dot(u);
            let current = u - fixed;
            let normal = plane.reject_from(axis);
            let radius = current.length();
            let delta = normal.length() * radius;
            if delta < 1e-6 {
                continue;
            }
            let bound = (-fixed.dot(plane) / delta).clamp(-1., 1.);
            let normal = normal.normalize();
            let tangent = axis.cross(normal).normalize_or_zero() * -side;
            let target = normal * bound + tangent * (1. - bound * bound).sqrt();
            let pole = current.lerp(target * radius, amount);
            let mut pose = BipPose::default();
            pose.pos.copy_from_slice(p);
            solve_two_bone_ik(&mut pose, arm, arm + 1, hand, p[hand], pole);
            // Apply only the two world-space rotations. The hand and
            // its children already have the captured contact transform.
            for j in arm..=arm + 1 {
                p[j] = pose.pos[j];
                q[j] = (pose.dq[j] * q[j]).normalize();
            }
        }
    }
}

pub(super) fn settle(sk: &BipSkeleton, src: &BakeSrc<'_>, frames: &mut [Pose]) {
    let standing = match src {
        BakeSrc::Clip { role, .. } if matches!(role.family, Family::Idle | Family::Wait) => true,
        BakeSrc::HoldCycle { cycle } if cycle.kind == GaitKind::Walk => false,
        BakeSrc::Style { cycle } if !cycle.kind.is_run() && !hands_occupied_style(&cycle.name) => false,
        _ => return,
    };
    let measured_gait = matches!(src, BakeSrc::HoldCycle { .. });
    let n = frames.len().saturating_sub(1);
    if n < 2 {
        return;
    }
    let span = sk.pos[J_L_UARM].distance(sk.pos[J_R_UARM]);
    for (arm, side) in [(J_L_UARM, 1.), (J_R_UARM, -1.)] {
        let mut bag = false;
        if let BakeSrc::Style { cycle } = src {
            if cycle.phone && (cycle.name == "OnPhoneLeft") == (arm == J_L_UARM)
                || cycle.kind == GaitKind::CarryCoffee && arm == J_R_UARM
            {
                continue;
            }
            bag = cycle.kind == GaitKind::CarryBag && arm == J_R_UARM;
        }
        let upper = subtree(sk, arm);
        let lower = subtree(sk, arm + 1);
        let hand = subtree(sk, arm + 2);
        // The HOLD take already clears the upper sleeve. Preserve its
        // shoulder track and settle a wide wrist only at the elbow.
        let angles: Vec<_> = frames[..n].iter().map(|(p, _)| {
            if measured_gait {
                0.
            } else {
                shoulder_angle(p, arm, side, span) * standing_weight(p, arm, standing)
            }
        }).collect();
        for (i, (p, r)) in frames.iter_mut().enumerate() {
            // Filter around the seam, including the duplicate end sample.
            let angle = [1., 4., 6., 4., 1.].into_iter().enumerate()
                .map(|(k, w)| angles[(i + k + n - 2) % n] * w / 16.)
                .sum::<f32>();
            let turn = Quat::from_rotation_z(side * angle);
            if !measured_gait {
                rotate_subtree(&upper, p, r, turn);
            }

            // A shoulder adjustment alone can push the wrist twice as far
            // as the elbow. Let the lower arm follow the hip as it passes.
            let wrist = p[arm + 2];
            let rel = wrist - p[J_PELVIS];
            let width = span * 0.69 + 0.03 * rel.z.abs();
            let drop = p[arm + 1].y - wrist.y;
            let hang = ((p[arm].y - wrist.y) / span).clamp(0., 1.);
            let fade = (drop / (0.5 * span)).clamp(0., 1.);
            let bend = ((side * rel.x - width) / drop.max(0.1)).clamp(-0.09, 0.22)
                * fade * hang * standing_weight(p, arm, standing);
            let bend = if measured_gait {
                bend.clamp(0., 0.08)
            } else if bag {
                bend.min(0.)
            } else {
                bend
            };
            if bend == 0. && angle == 0. {
                continue;
            }
            let turn_lower = Quat::from_rotation_z(-side * bend);
            rotate_subtree(&lower, p, r, turn_lower);
            // Keep the captured palm, digits and prop socket orientation.
            rotate_subtree(&hand, p, r, (turn_lower * turn).inverse());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::test_bind;
    use crate::motion::StyleCycle;
    use crate::pose_pool::BipPose;

    #[test]
    fn hanging_arm_clears_the_flank_without_turning_the_phone() {
        let sk = test_bind();
        let bind = sk.pos.iter().map(|p| p.to_array()).collect::<Vec<_>>();
        let pose = BipPose::bind(&bind);
        let mut frames = Vec::new();
        for phase in [0., 0.2, 0., -0.2, 0.] {
            let mut frame = pose.clone();
            frame.rotate_subtree(J_L_UARM, Quat::from_rotation_z(-1.55));
            frame.rotate_subtree(J_L_UARM, Quat::from_rotation_x(phase));
            frame.rotate_subtree(J_R_UARM, Quat::from_rotation_z(1.1));
            frame.rotate_subtree(J_R_UARM + 1, Quat::from_rotation_x(-1.1));
            frames.push((frame.pos.to_vec(), frame.dq.to_vec()));
        }
        let cycle = StyleCycle {
            name: "OnPhoneRight".into(), phone: true, kind: GaitKind::Walk,
            nodes: vec![], frames: vec![], seconds: 1., stride: 1., speed: 1., from_s: 0.,
            cycles: 1, turn_deg: 0., stride_scale: 1., run_warp: 0.,
        };
        let before = frames.clone();
        settle(&sk, &BakeSrc::Style { cycle: &cycle }, &mut frames);
        assert_eq!(frames[0], frames[4]);
        for ((p, q), (old, r)) in frames.iter().zip(&before) {
            let wrist = J_L_UARM + 2;
            assert!(p[wrist].x > old[wrist].x);
            assert!(p[wrist].x < 0.30);
            assert!((p[wrist].z - old[wrist].z).abs() < 1e-6);
            assert!(q[wrist].dot(r[wrist]).abs() > 0.999999);
            for j in 0..p.len() {
                if !(J_L_UARM..J_R_UARM - 1).contains(&j) {
                    assert_eq!(p[j], old[j]);
                    assert_eq!(q[j], r[j]);
                }
                if let Some(parent) = sk.parent[j] {
                    assert!((p[j].distance(p[parent]) - old[j].distance(old[parent])).abs() < 1e-6);
                }
            }
        }
    }
}
