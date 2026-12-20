// SPDX-License-Identifier: Apache-2.0
//! Align upright items with the fitted hand during pickup and swaps.
//! Distances below are metres in the unscaled item frame at the wrist.
//! Only the short transition uses skinned contact. Steady holds use the
//! analytic finger and arm solve in carry.rs.

use super::{ActorRest, AgentVertex, BipPose};
use crate::pose_pool::carry::Correction;
use crate::pose_pool::{J_R_FINGER1, J_R_FINGER4, J_R_HAND};
use eo_sim::output::HeldPropKind;
use glam::{Quat, Vec3};

impl ActorRest {
    pub(in crate::pose_pool) fn carry_during_transition(
        &self,
        pose: &mut BipPose,
        mesh: &[AgentVertex],
        kind: HeldPropKind,
        rotation: Quat,
        scale: f32,
        local: Vec3,
        previous: Option<Correction>,
        time: f64,
        weight: f32,
    ) -> (Vec3, Correction, bool) {
        let wrist = pose.pos[J_R_HAND];
        let forward = rotation * Vec3::Z;
        let yaw = Quat::from_rotation_y(forward.x.atan2(forward.z));
        let bag = kind == HeldPropKind::GroceryBag;
        let item = if bag {
            yaw * Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)
        } else {
            yaw
        };
        let to_item = item.inverse() * rotation;
        let offset = |p: Vec3| to_item * ((p - wrist) * scale);
        let unpack = |pose: &mut BipPose, d: Vec3, shift: f32| {
            // Carry outward around the leg without stretching the arm or
            // changing the orientation of the wrist or the item.
            if shift > 0. {
                use crate::pose_pool::J_R_UARM;
                let axis = if bag { Vec3::Z } else { Vec3::X };
                let span = to_item * (pose.pos[J_R_HAND] - pose.pos[J_R_UARM]);
                let z = (span.dot(axis) - shift * weight / scale).max(-0.97 * span.length());
                let plane = (span - axis * span.dot(axis)).normalize_or(Vec3::NEG_Y);
                let target = plane * (span.length_squared() - z * z).max(0.).sqrt() + axis * z;
                if let (Some(a), Some(b)) = (span.try_normalize(), target.try_normalize()) {
                    let turn =
                        Quat::from_rotation_arc(to_item.inverse() * a, to_item.inverse() * b);
                    pose.rotate_subtree(J_R_UARM, turn);
                    pose.rotate_subtree(J_R_HAND, turn.inverse());
                }
            }
            pose.pos[J_R_HAND] + (to_item.inverse() * d) / scale
        };
        let target = offset(local);
        let prediction = previous.map(|p| target + p.offset);
        let point = self.skin_points(pose, mesh);
        let hand = self.hands.palms[1]
            .iter()
            .map(|i| offset(point(i)))
            .collect::<Vec<_>>();
        let middle = offset((pose.pos[J_R_FINGER1] + pose.pos[J_R_FINGER4]) * 0.5);
        let cloth = self
            .hands
            .lower
            .iter()
            .chain(&self.hands.carrier_leg)
            .map(|i| offset(point(i)))
            .filter(|p| p.x.abs() < 0.30 && p.z.abs() < 0.30 && (-0.58..0.13).contains(&p.y))
            .collect::<Vec<_>>();
        let contact = if bag {
            hang_bag(&hand, &cloth, target, middle, prediction)
        } else {
            meet_cup(&hand, &cloth, target, middle, prediction)
        };
        // Keep the authored rigid socket if the search is exhausted.
        // Record that outcome separately from selecting a candidate.
        let (grip, shift) = contact.unwrap_or((target, 0.));
        // The thigh can leave the item's footprint in one sample. Ease
        // the arm back at 0.62 m/s instead of undoing the shift at once.
        let shift = previous.map_or(shift, |p| {
            shift.max(p.shift - 0.62 * (time - p.time) as f32)
        });
        (
            unpack(pose, grip, shift),
            Correction {
                time,
                offset: grip - target,
                shift,
            },
            contact.is_some(),
        )
    }
}

fn cup_radius(y: f32) -> f32 {
    if !(-0.074..=0.083).contains(&y) {
        return 0.;
    }
    if y > 0.051 {
        return 0.046;
    }
    if (-0.028..0.030).contains(&y) {
        return 0.037 + (y + 0.026) * 0.111;
    }
    0.030 + (y + 0.072) * 0.11
}

fn meet_cup(
    hand: &[Vec3],
    cloth: &[Vec3],
    target: Vec3,
    middle: Vec3,
    predicted: Option<Vec3>,
) -> Option<(Vec3, f32)> {
    // A direction intersects each skin sample in an interval. Step out
    // of overlapping intervals until the tapered shell is free.
    let prior = predicted.unwrap_or(Vec3::new(
        target.x.max(0.097),
        target.y + 0.012,
        target.z + 0.023,
    ));
    let mut best = (f32::INFINITY, target, 0.);
    let mut constraints = Vec::with_capacity(hand.len());
    for y in [
        target.y,
        middle.y,
        target.y + 0.012,
        target.y + 0.024,
        target.y + 0.036,
    ] {
        constraints.clear();
        constraints.extend(hand.iter().filter_map(|p| {
            let r = cup_radius(p.y - y);
            (r > 0.).then_some((*p, r * r))
        }));
        for i in 0..25 {
            let a = (i as f32) * std::f32::consts::TAU / 24.;
            let dir = Vec3::new(a.sin(), 0., a.cos());
            let mut q = Vec3::new(target.x, y, target.z);
            if i == 0 {
                q.x = prior.x;
                q.z = prior.z;
            }
            let mut clear = false;
            for _ in 0..6 {
                let mut distance = 0.;
                for &(p, r2) in &constraints {
                    let dp = p - q;
                    if dp.x * dp.x + dp.z * dp.z >= r2 {
                        continue;
                    }
                    let side = dp.x * dir.z - dp.z * dir.x;
                    distance = f32::max(distance, dp.dot(dir) + (r2 - side * side).max(0.).sqrt());
                }
                if distance == 0. {
                    clear = true;
                    break;
                }
                q += dir * (distance + 0.0002);
                if i > 0 && q.distance_squared(target) > best.0 {
                    break;
                }
            }
            if !clear || q.length_squared() > 0.185 * 0.185 {
                continue;
            }
            let mut score = q.distance_squared(target)
                + 1.95 * q.distance_squared(prior)
                + 6. * (target.z - q.z).max(0.).powi(2);
            if score >= best.0 {
                continue;
            }
            let mut shift = 0.0f32;
            for p in cloth {
                let d = *p - q;
                let r = cup_radius(d.y);
                if d.z.abs() < r {
                    shift = shift.max((r * r - d.z * d.z).sqrt() - d.x + 0.001);
                }
            }
            score += 9. * shift * shift;
            if score >= best.0 {
                continue;
            }
            let mut gap_sq = f32::INFINITY;
            for &p in hand {
                let dp = p - q;
                if dp.y.abs() <= 0.026 {
                    gap_sq = gap_sq.min(dp.x * dp.x + dp.z * dp.z);
                }
            }
            score += 80. * (gap_sq.sqrt() - 0.039).max(0.).powi(2);
            if score < best.0 {
                best = (score, q, shift);
            }
            if q == target {
                break;
            }
        }
    }
    best.0.is_finite().then_some((best.1, best.2))
}

fn handle_clear(hand: &[Vec3], q: Vec3) -> bool {
    for &p in hand {
        let delta = (p - q).abs();
        if delta.x > 0.069 || delta.z > 0.082 {
            continue;
        }
        let p = Vec3::new(delta.x, p.y - q.y, delta.z);
        let mut a = Vec3::new(0., 0.006, 0.012);
        for b in [
            Vec3::new(0.025, 0.006, 0.012),
            Vec3::new(0.056, -0.015, 0.04125),
            Vec3::new(0.062, -0.068, 0.075),
        ] {
            let ab = b - a;
            let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0., 1.);
            if (p - a - ab * t).length_squared() < 0.0054 * 0.0054 {
                return false;
            }
            a = b;
        }
    }
    true
}

fn hang_bag(
    hand: &[Vec3],
    cloth: &[Vec3],
    target: Vec3,
    middle: Vec3,
    predicted: Option<Vec3>,
) -> Option<(Vec3, f32)> {
    // The 50 mm crown is centred 6 mm above the bag origin. The paper
    // loop has a 5.5 mm tube radius and tapers towards the grip.
    let mut best = (f32::INFINITY, target, 0.);
    let low = hand
        .iter()
        .min_by(|a, b| a.y.total_cmp(&b.y))
        .copied()
        .unwrap_or(middle);
    let prior = predicted.unwrap_or(target);
    let mut test = |q: Vec3, gap: f32| {
        let mut score = q.distance_squared(target)
            + 1.1 * q.distance_squared(prior)
            + 240. * (gap - 0.002).max(0.).powi(2);
        if score >= best.0 {
            return;
        }
        let mut shift = 0.0f32;
        for p in cloth {
            let d = *p - q;
            if (-0.372..-0.050).contains(&d.y) && d.x.abs() < 0.148 {
                shift = shift.max(0.097 - d.z);
            }
        }
        score += 12. * shift * shift;
        if score < best.0 && handle_clear(hand, q) {
            best = (score, q, shift);
        }
    };
    for x in [
        target.x,
        middle.x,
        low.x,
        low.x - 0.02,
        low.x + 0.02,
        target.x - 0.01,
        target.x - 0.02,
        target.x - 0.03,
    ] {
        let mut stops = [[f32::INFINITY; 2]; 19];
        let mut near = stops;
        // At 8 mm spacing a hook touches a skin sample in at most two
        // lanes. Include the wider approach band near grip height.
        for p in hand {
            let dx = ((p.x - x).abs() - 0.025).max(0.);
            if dx > 0.014 {
                continue;
            }
            let dy = p.y - 0.006 - target.y;
            let near_grip = dx * dx + dy * dy <= 0.014 * 0.014;
            if !near_grip && dx > 0.0065 {
                continue;
            }
            for (j, center) in [p.z + 0.012, p.z - 0.012].into_iter().enumerate() {
                let k = ((center - middle.z) / 0.008).round() as i32 + 10;
                let range = if near_grip { 2 } else { 1 };
                let mut sample = |n: usize, z: f32| {
                    let dz = center - z;
                    let dist = dx * dx + dz * dz;
                    let r2 = 0.0065 * 0.0065 - dist;
                    if r2 >= 0. {
                        stops[n][j] = stops[n][j].min(p.y - 0.006 - r2.sqrt());
                    }
                    near[n][j] = near[n][j].min(dist + dy * dy);
                };
                for n in (k - range).max(0)..=(k + range).min(17) {
                    sample(n as usize, middle.z + 0.008 * (n - 10) as f32);
                }
                sample(18, target.z);
            }
        }
        for (n, (near, stops)) in near.into_iter().zip(stops).enumerate() {
            let z = if n == 18 {
                target.z
            } else {
                middle.z + 0.008 * (n as i32 - 10) as f32
            };
            if near
                .iter()
                .all(|&v| (0.005 * 0.005..0.014 * 0.014).contains(&v))
                && target.y <= low.y + 0.041
            {
                test(
                    Vec3::new(x, target.y, z),
                    (near[0].max(near[1]).sqrt() - 0.0055).abs(),
                );
            }
            if !stops.iter().all(|v| v.is_finite()) {
                continue;
            }
            let y = stops[0].min(stops[1]).min(low.y + 0.026);
            test(Vec3::new(x, y, z), stops[0].max(stops[1]) - y);
        }
    }
    best.0.is_finite().then_some((best.1, best.2))
}
