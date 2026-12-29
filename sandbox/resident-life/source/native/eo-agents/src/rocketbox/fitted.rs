// SPDX-License-Identifier: Apache-2.0
//! The fitted study keeps the source clip hierarchy separate from the generated bind.
//! The measured actor receives the same packed motion after this retarget.
use super::{BipSkeleton, JOINTS, Pose, steady_head, subtree};
use crate::pose_pool::{
    BipPose, J_L_THIGH, J_L_UARM, J_PELVIS, J_R_THIGH, J_R_UARM, JOINT_PARENT, solve_two_bone_ik,
};
use anyhow::{Context, Result, anyhow, ensure};
use glam::{Mat4, Quat, Vec3, Vec4};

/// Recover the source rig from a verified animation clip's local rest transforms.
pub(crate) fn motion_bind(bytes: &[u8]) -> Result<BipSkeleton> {
    let nodes = super::rest_nodes(&crate::packed_glb::Glb::parse(bytes)?);
    use crate::pose_pool::{J_HEAD, J_L_FOOT, J_L_THIGH, J_L_UARM, J_R_FOOT, J_R_THIGH, J_R_UARM};

    let order = crate::motion::topo_nodes(&nodes);
    ensure!(order.len() == nodes.len(), "cyclic motion node hierarchy");
    let mut world = vec![Mat4::IDENTITY; nodes.len()];
    for i in order {
        let node = &nodes[i];
        let local = Mat4::from_scale_rotation_translation(node.s, node.r, node.t);
        world[i] = match node.parent {
            Some(parent) => {
                *world
                    .get(parent)
                    .ok_or_else(|| anyhow!("invalid motion node parent"))?
                    * local
            }
            None => local,
        };
        ensure!(world[i].is_finite(), "invalid motion node transform");
    }

    let node_of: Vec<_> = JOINTS
        .iter()
        .map(|(name, _)| nodes.iter().position(|n| n.name == *name))
        .collect();
    for j in [
        0, J_HEAD, J_L_FOOT, J_R_FOOT, J_L_THIGH, J_R_THIGH, J_L_UARM, J_R_UARM,
    ] {
        ensure!(node_of[j].is_some(), "motion rig lacks {}", JOINTS[j].0);
    }
    // Use both hips so a splayed foot cannot turn the rig away from +Z.
    let hip = |j: usize| world[node_of[j].unwrap()].w_axis.truncate();
    let forward = (hip(J_L_THIGH) - hip(J_R_THIGH)).cross(Vec3::Y);
    ensure!(
        forward.length_squared() > 1e-8,
        "degenerate motion hip axis"
    );
    let face = Quat::from_rotation_arc(forward.normalize(), Vec3::Z);
    let mut pos = vec![Vec3::ZERO; JOINTS.len()];
    let mut rot = vec![Quat::IDENTITY; JOINTS.len()];
    for (j, &node) in node_of.iter().enumerate() {
        if let Some(i) = node {
            let (_, r, t) = world[i].to_scale_rotation_translation();
            pos[j] = face * t;
            rot[j] = (face * r).normalize();
            ensure!(
                rot[j].is_finite(),
                "invalid rest rotation for {}",
                JOINTS[j].0
            );
        } else {
            let parent = JOINT_PARENT[j].unwrap();
            pos[j] = pos[parent];
            rot[j] = rot[parent];
        }
    }
    ensure!(pos[0].y > 0., "expected a motion pelvis above ground");
    let present = node_of.iter().map(Option::is_some).collect();
    Ok(BipSkeleton {
        pos,
        rot,
        present,
        parent: JOINT_PARENT.to_vec(),
        nodes,
        node_of,
        face,
    })
}

pub(super) fn place_call(sk: &BipSkeleton, frames: &mut [Pose]) {
    use crate::pose_edit::{self, Side};
    use crate::pose_pool::{J_HEAD, J_L_HAND, J_LEYE, J_R_HAND, J_REYE};
    use crate::rig::PHONE_M;
    let Some((first, _)) = frames.first() else {
        return;
    };
    let (side, sign) = if first[J_L_HAND].y > first[J_R_HAND].y + 0.10 {
        (Side::Left, 1.0)
    } else {
        (Side::Right, -1.0)
    };
    let hand = side.j("Hand");
    let shoulder = side.j("UpperArm");
    let elbow = side.j("Forearm");
    if ![J_HEAD, J_LEYE, J_REYE, shoulder, elbow, hand]
        .iter()
        .all(|&j| sk.present[j])
    {
        return;
    }
    let arm_length =
        sk.pos[shoulder].distance(sk.pos[elbow]) + sk.pos[elbow].distance(sk.pos[hand]);
    let eyes = 0.5 * (sk.pos[J_LEYE] + sk.pos[J_REYE]);
    // The ear lies just below and behind the eyes. Leave room outside
    // the cranium for a tilted receiver and the fingers around it.
    let ear = eyes - sk.pos[J_HEAD] + Vec3::new(sign * 0.094, -0.020, -0.075);
    // The same arm motion must work with either head setting. Average the
    // receiver offset in head space over the cycle to retain hand gestures.
    let mut level = frames.to_vec();
    steady_head(sk, &mut level);
    let mut shift = Vec3::ZERO;
    let n = frames.len().saturating_sub(1).max(1);
    for ((p, q), (lp, lq)) in frames[..n].iter().zip(&level) {
        let (f, normal, _) = pose_edit::hand_frame(p, side);
        let head = q[J_HEAD] * sk.rot[J_HEAD].inverse();
        // Same socket as person_held_phone_instance for an upright call.
        let receiver = p[hand] + f * (0.076 + 0.055) + normal * (0.021 + PHONE_M[2] + 0.012);
        let level_head = lq[J_HEAD] * sk.rot[J_HEAD].inverse();
        let center = 0.5 * (p[J_HEAD] + head * ear + lp[J_HEAD] + level_head * ear);
        shift += head.inverse() * (center - receiver);
    }
    shift /= n as f32;
    for ((p, q), (lp, lq)) in frames.iter_mut().zip(&level) {
        let rotation = q[hand];
        let target = p[hand] + (q[J_HEAD] * sk.rot[J_HEAD].inverse()) * shift;
        let (f, normal, _) = pose_edit::hand_frame(p, side);
        let reach = target - p[shoulder];
        // Leave about 30 degrees of elbow opening at full flexion.
        let mut target =
            p[shoulder] + reach.normalize_or(Vec3::Y) * reach.length().max(0.26 * arm_length);
        // Keep the entire screen outside the head for both head poses.
        for (pos, rot) in [(p[J_HEAD], q[J_HEAD]), (lp[J_HEAD], lq[J_HEAD])] {
            let out = (rot * sk.rot[J_HEAD].inverse()) * (sign * Vec3::X);
            let center = target + f * 0.076 + normal * (0.021 + PHONE_M[2]);
            let support =
                0.5 * (PHONE_M[0] * out.dot(f.cross(normal)).abs() + PHONE_M[1] * out.dot(f).abs());
            target += out * (0.075 + support - out.dot(center - pos)).max(0.0);
        }
        let pole = -f - Vec3::Y;
        pose_edit::reach(sk, p, q, side, target, pole);
        // Reach rotates the whole chain. Restore the authored handset
        // orientation and carry all finger joints with the wrist.
        let wrist = p[hand];
        let restore = rotation * q[hand].inverse();
        pose_edit::rotate(sk, p, q, hand, wrist, restore);
    }
}

pub(super) fn retarget_standing(
    source: &BipSkeleton,
    target: &BipSkeleton,
    frames: &mut [Pose],
) -> Result<()> {
    let bind: Vec<_> = target.pos.iter().map(|p| p.to_array()).collect();
    let scale = target.pos[0].y / source.pos[0].y;
    let mut align = [Quat::IDENTITY; JOINTS.len()];
    // Keep the target spine and head's rest posture, as in the gait bake.
    // Align the limbs to their source axes, using the middle finger for
    // the palm. A jaw offset describes facial proportions, not gaze.
    for (joint, parent) in target.parent.iter().enumerate() {
        let Some(parent) = *parent else { continue };
        match parent {
            0..=5 => continue,
            12 | 31 if joint != parent + 7 => continue,
            _ => {}
        }
        let from = target.pos[joint] - target.pos[parent];
        let to = source.pos[joint] - source.pos[parent];
        if let (Some(a), Some(b)) = (from.try_normalize(), to.try_normalize()) {
            align[parent] = Quat::from_rotation_arc(a, b);
        }
    }
    for (p, q) in frames {
        let mut pose = crate::pose_pool::BipPose::bind(&bind);
        pose.pos[0] += (p[0] - source.pos[0]) * scale;
        for j in 0..JOINTS.len() {
            pose.dq[j] = (q[j] * source.rot[j].inverse() * align[j]).normalize();
        }
        pose.solve_fk(&bind);
        for hip in [47, 51] {
            let ankle = hip + 2;
            let foot = target.pos[ankle] + (p[ankle] - source.pos[ankle]) * scale;
            let pole = p[hip + 1] - p[hip];
            let rotation = pose.dq[ankle];
            crate::pose_pool::solve_two_bone_ik(&mut pose, hip, hip + 1, ankle, foot, pole);
            pose.dq[ankle] = rotation;
            pose.pos[ankle + 1] =
                pose.pos[ankle] + rotation * (target.pos[ankle + 1] - target.pos[ankle]);
        }
        for j in 0..JOINTS.len() {
            anyhow::ensure!(
                pose.pos[j].is_finite() && pose.dq[j].is_normalized(),
                "invalid retarget at joint {j}"
            );
            p[j] = pose.pos[j];
            q[j] = pose.dq[j] * target.rot[j];
        }
    }
    Ok(())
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
                && span.dot(lateral).abs() < 0.21
                && span.z.abs() < 0.18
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
            let amount = weight
                * (1. - smooth(0.12, 0.24, p[hand].y - p[J_PELVIS].y))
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

/// Insert each occupied arm on the faster gaits before the standing slots.
pub(crate) fn add_carry_gaits(
    sk: &BipSkeleton,
    motion: &mut crate::motion::MotionMeta,
    rows: &mut Vec<[f32; 4]>,
) -> Result<()> {
    use crate::pose_edit::Side;
    let jog = motion.jog_style.context("missing jog style")?;
    let run = motion.run_style.unwrap_or(jog);
    let sprint = motion.sprint_style.unwrap_or(run);
    let frames = motion.walk_frames as usize + 1;
    let frame_rows = JOINTS.len() * 3;
    let styles = motion.styles.len();
    let mut extra = Vec::new();
    for (walk, side) in [
        (motion.style_index("OnPhoneLeft"), Side::Left),
        (motion.style_index("OnPhoneRight"), Side::Right),
        (motion.carry_bag_style, Side::Right),
        (motion.carry_coffee_style, Side::Right),
    ] {
        let Some(walk) = walk else { continue };
        let shoulder = side.j("UpperArm");
        let arm = subtree(sk, shoulder);
        for (slot, fast) in [jog, run, sprint].into_iter().enumerate() {
            if slot > 0 && fast == [jog, run][slot - 1] {
                continue;
            }
            let mut style = motion.styles[fast].clone();
            style.phone = motion.styles[walk].phone;
            style.name = format!("{}+{}", motion.styles[walk].name, style.name);
            motion.styles.push(style);
            let stride = motion.group_walk[0][fast];
            motion.group_walk[0].push(stride);
            for f in 0..frames {
                let frame = |index: usize| {
                    let i = (index * frames + f) * frame_rows;
                    &rows[i..i + frame_rows]
                };
                let grip = frame(walk);
                let body = frame(fast);
                let start = extra.len();
                extra.extend_from_slice(body);
                let out = &mut extra[start..];
                let matrix = |rows: &[[f32; 4]], j: usize| {
                    Mat4::from_cols(
                        Vec4::from(rows[3 * j]),
                        Vec4::from(rows[3 * j + 1]),
                        Vec4::from(rows[3 * j + 2]),
                        Vec4::W,
                    )
                    .transpose()
                };
                let mut pose = crate::pose_pool::BipPose::default();
                for &j in &arm {
                    let m = matrix(grip, j);
                    pose.pos[j] = m.transform_point3(sk.pos[j]);
                    pose.dq[j] = Quat::from_mat4(&m).normalize();
                }
                let shift =
                    matrix(body, shoulder).transform_point3(sk.pos[shoulder]) - pose.pos[shoulder];
                for &j in &arm {
                    pose.pos[j] += shift;
                }
                // A call follows the ear as the runner leans forward. Solve
                // the elbow once at cook time, preserving the palm and fingers.
                if motion.styles[walk].phone {
                    let wrist = side.j("Hand");
                    let elbow = side.j("Forearm");
                    let head = matrix(body, 5) * matrix(grip, 5).inverse();
                    let target = head.transform_point3(pose.pos[wrist] - shift);
                    let pole = pose.pos[elbow] - pose.pos[shoulder];
                    let hand = Quat::from_mat4(&head) * pose.dq[wrist];
                    crate::pose_pool::solve_two_bone_ik(
                        &mut pose, shoulder, elbow, wrist, target, pole,
                    );
                    pose.rotate_subtree(wrist, hand * pose.dq[wrist].inverse());
                }
                for &j in &arm {
                    let m = Mat4::from_rotation_translation(
                        pose.dq[j],
                        pose.pos[j] - pose.dq[j] * sk.pos[j],
                    );
                    let transformed = m.transpose().to_cols_array_2d();
                    out[3 * j..3 * j + 3].copy_from_slice(&transformed[..3]);
                }
            }
        }
    }
    let insert = styles * frames * frame_rows;
    ensure!(insert <= rows.len(), "missing walk slot");
    rows.splice(insert..insert, extra);
    Ok(())
}

/// Keep the captured glance while removing its mean head roll on the upright rig.
pub(super) fn level_followed(sk: &BipSkeleton, out: &mut [Pose]) {
    if out.len() < 2 {
        return;
    }
    // A glance over the shoulder retains the captured heading. Its
    // deep head roll otherwise turns that glance into a look at the
    // ground on the upright target bind.
    let head = crate::pose_pool::J_HEAD;
    let subtree = subtree(sk, head);
    let local = |r: &[Quat]| {
        let rotation = r[head] * sk.rot[head].inverse();
        let forward = rotation * Vec3::Z;
        let heading = Quat::from_rotation_y(forward.x.atan2(forward.z));
        (heading, heading.inverse() * rotation)
    };
    let reference = local(&out[0].1).1;
    let mean = out[..out.len() - 1].iter().fold(Vec4::ZERO, |sum, (_, r)| {
        let (_, q) = local(r);
        sum + Vec4::from(if q.dot(reference) < 0. { -q } else { q })
    });
    let fix = Quat::from_vec4(mean).normalize().inverse();
    for (p, r) in out {
        let (heading, _) = local(r);
        super::rotate_subtree(&subtree, p, r, heading * fix * heading.inverse());
    }
}

/// Resolve contact travel from the lower end of each shoe. A heel-to-toe
/// switch must not add the entire length of the shoe to the stride.
pub(super) fn ground_stance_feet(
    sk: &BipSkeleton,
    frames: &mut [Pose],
    kind: crate::motion::GaitKind,
) {
    let n = frames.len().saturating_sub(1);
    if n < 8 {
        return;
    }
    let id = |b: &str| JOINTS.iter().position(|(x, _)| *x == b).unwrap();
    let legs = [
        [
            id("Bip01 L Thigh"),
            id("Bip01 L Calf"),
            id("Bip01 L Foot"),
            id("Bip01 L Toe0"),
        ],
        [
            id("Bip01 R Thigh"),
            id("Bip01 R Calf"),
            id("Bip01 R Foot"),
            id("Bip01 R Toe0"),
        ],
    ];
    let lens: Vec<(f32, f32)> = legs
        .iter()
        .map(|l| {
            (
                (sk.pos[l[1]] - sk.pos[l[0]]).length(),
                (sk.pos[l[2]] - sk.pos[l[1]]).length(),
            )
        })
        .collect();
    let lift0 = super::lift_of(sk, frames);
    let h_thresh = if kind.is_run() { 0.040 } else { 0.055 };
    let z_lim = if kind.is_run() { 0.085 } else { 0.055 };
    // Estimate travel before grounding from the lower contact. The strict
    // 25 mm validation band used by stride_of misses much of the raw stance.
    let mut speeds = Vec::new();
    let contacts = legs.map(|leg| {
        let (ankle, toe) = (leg[2], leg[3]);
        (0..n)
            .map(|k| {
                let p = &frames[k].0;
                let ha = p[ankle].y + lift0 - sk.pos[ankle].y;
                let ht = p[toe].y + lift0 - sk.pos[toe].y;
                let (joint, height) = if ha <= ht { (ankle, ha) } else { (toe, ht) };
                let travel = (p[joint].z - frames[k + 1].0[joint].z) * n as f32;
                if height < h_thresh && travel > 0.0 {
                    speeds.push(travel);
                }
                (joint, height.max(0.0))
            })
            .collect::<Vec<_>>()
    });
    speeds.sort_by(f32::total_cmp);
    let stride_est = speeds
        .get(speeds.len() / 2)
        .copied()
        .unwrap_or(1.2)
        .max(0.4);

    // Per leg, per frame: target ankle position.
    let mut leg_targets = [vec![Vec3::ZERO; n], vec![Vec3::ZERO; n]];
    for (li, l) in legs.iter().enumerate() {
        let ankle = l[2];
        let mut in_stance = vec![false; n];
        for k in 0..n {
            let (contact, height) = contacts[li][k];
            let prev = frames[(k + n - 1) % n].0[contact].z;
            let next = frames[k + 1].0[contact].z;
            let dz = (prev - next) * 0.5 * n as f32;
            in_stance[k] = height < h_thresh && dz > 0.25 * stride_est;
            leg_targets[li][k] = frames[k].0[ankle];
        }
        // Locate contiguous stance spans (wrapping around n) and equalize backward velocity.
        let mut visited = vec![false; n];
        for start in 0..n {
            if !in_stance[start] || visited[start] {
                continue;
            }
            // Walk back to the real start of this span.
            let mut s0 = start;
            while in_stance[(s0 + n - 1) % n] && (s0 + n - 1) % n != start {
                s0 = (s0 + n - 1) % n;
            }
            let mut span = vec![];
            let mut cur = s0;
            while in_stance[cur] && !visited[cur] {
                visited[cur] = true;
                span.push(cur);
                cur = (cur + 1) % n;
            }
            if span.len() < 3 {
                continue;
            }
            let dz_step = stride_est / n as f32;
            // Integrate travel on each contact, not the absolute positions
            // of two different points. A heel-to-toe change must not add
            // the length of the shoe to the correction.
            let mut offsets = vec![0.0; span.len()];
            for (i, pair) in span.windows(2).enumerate() {
                let (a, b) = (pair[0], pair[1]);
                let joint = contacts[li][a].0;
                offsets[i + 1] = offsets[i] + frames[a].0[joint].z - frames[b].0[joint].z - dz_step;
            }
            let mean = offsets.iter().sum::<f32>() / span.len() as f32;
            for (pos, &k) in span.iter().enumerate() {
                let a = frames[k].0[ankle];
                let height = contacts[li][k].1;
                let fade = ((h_thresh - height) / (0.25 * h_thresh)).clamp(0.0, 1.0);
                let correction = (offsets[pos] - mean).clamp(-z_lim, z_lim);
                leg_targets[li][k] =
                    Vec3::new(a.x, a.y - fade * height, a.z + 0.95 * fade * correction);
            }
        }
    }
    for k in 0..n {
        let targets = [leg_targets[0][k], leg_targets[1][k]];
        let (p, r) = &mut frames[k];
        super::solve_legs_ik(p, r, &legs, &lens, &targets, 0.045);
    }
    frames[n] = frames[0].clone();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::motion::{MotionMeta, StyleMeta, WALK_FRAMES};

    #[test]
    fn fitted_carry_cycles_keep_bodies_and_standing_rows_in_place() {
        let sk = crate::humans::refit::generated_bind(crate::humans::BodyStyle::Fitted);
        let mut motion = MotionMeta {
            walk_frames: WALK_FRAMES,
            styles: vec![StyleMeta::default(); 18],
            group_walk: vec![vec![[1.25, 1.1]; 18]],
            jog_style: Some(13),
            run_style: Some(15),
            sprint_style: Some(17),
            ..Default::default()
        };
        for (index, name) in [(11, "OnPhoneLeft"), (12, "OnPhoneRight")] {
            motion.styles[index].name = name.into();
            motion.styles[index].phone = true;
        }
        let cycle = (WALK_FRAMES as usize + 1) * JOINTS.len() * 3;
        let mut rows = Vec::new();
        for style in 0..18 {
            let mut unit = Mat4::IDENTITY;
            unit.w_axis.z = style as f32 * 0.01;
            let triplet = unit.transpose().to_cols_array_2d();
            for _ in 0..cycle / 3 {
                rows.extend_from_slice(&triplet[..3]);
            }
        }
        let standing = [[0., 1., 0., 0.7]; 3];
        rows.extend_from_slice(&standing);
        let before = rows.clone();
        add_carry_gaits(&sk, &mut motion, &mut rows).unwrap();
        assert_eq!(motion.styles.len(), 24);
        assert_eq!(motion.group_walk[0].len(), 24);
        assert_eq!(rows.len(), 24 * cycle + standing.len());
        assert_eq!(&rows[..18 * cycle], &before[..18 * cycle]);
        assert_eq!(&rows[24 * cycle..], &standing);
        for (i, speed) in [13, 15, 17, 13, 15, 17].into_iter().enumerate() {
            let start = (18 + i) * cycle;
            assert_eq!(
                &rows[start..start + 3],
                &before[speed * cycle..speed * cycle + 3]
            );
            assert!(motion.styles[18 + i].phone);
            assert!(
                rows[start..start + cycle]
                    .iter()
                    .flatten()
                    .all(|x| x.is_finite())
            );
        }
    }
}
