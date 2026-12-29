//! Route a hand over the measured counter edge on approach and withdrawal.
//! The cup and the final grip target stay fixed.
use super::{
    BipPose, Body, J_L_FARM, J_L_HAND, J_L_UARM, J_R_FARM, J_R_HAND, J_R_UARM,
    LIVE_POSE_JOINTS, Quat, SweepFootprint, Vec3, limit_contact_rotation,
    move_wrist, surface_pads, sweep_clearance, turn_from_support,
};
use std::sync::Arc;

/// A released cup no longer drives the pose. The counter remains a solid
/// for either arm until this worker has moved out of reach.
#[derive(Clone, Debug)]
pub(super) struct Ledge {
    slab: SweepFootprint,
    top: f32,
    skin: Option<Arc<[Vec<crate::AgentVertex>; 2]>>,
    free: [Option<FreeHand>; 2],
}

/// The last published world wrist and its separating plane. A hand that
/// was outside the face cannot jump to the top just because the new clip
/// happens to have a shorter vertical escape.
#[derive(Clone, Copy, Debug)]
struct FreeHand {
    wrist: Vec3,
    plane: Option<Vec3>,
}

impl FreeHand {
    fn endpoint(self, wrist: Vec3, correction: Vec3, travel: f32) -> Vec3 {
        let goal = wrist + correction + correction.normalize_or_zero() * 0.0005;
        self.wrist + (goal - self.wrist).clamp_length_max(travel)
    }
}

#[derive(Clone, Copy, Default)]
struct Clearance {
    depth: f32,
    rise: f32,
    // Whole-hand extent, including points that are clear on the other axis.
    face: f32,
    top: f32,
}

impl Clearance {
    fn correction(self, outward: Vec3, plane: Option<Vec3>) -> Vec3 {
        if plane == Some(outward) {
            return outward * self.face;
        }
        if plane == Some(Vec3::Y) {
            return Vec3::Y * self.top;
        }
        if self.depth < self.rise { outward * self.depth } else { Vec3::Y * self.rise }
    }

    fn plane(self, outward: Vec3) -> Option<Vec3> {
        // At the corner both routes are open. Let a rising hand continue
        // over the deck once its lowest point actually clears the top.
        match (self.face <= 0., self.top <= 0.) {
            (true, false) => Some(outward),
            (false, true) => Some(Vec3::Y),
            _ => None,
        }
    }
}

impl Ledge {
    pub(super) fn new(slab: SweepFootprint, top: f32) -> Self {
        Self { slab, top, skin: None, free: [None; 2] }
    }

    pub(super) fn nearby(&self, body: Body) -> bool {
        edge(self.slab, body.origin).is_some_and(|(point, normal)| {
            (body.origin - point).dot(normal) <= body.scale
                && (body.origin.y + 1.1 * body.scale - self.top).abs() < 0.6 * body.scale
        })
    }

    /// Cache only indexed hand vertices for this live rig. During a turn
    /// there can be no active grip, so the drink fit alone is insufficient.
    pub(super) fn measure(&mut self, lib: &crate::library::Library, model: u32) {
        if self.skin.is_some() { return; }
        let mut sides = [Vec::new(), Vec::new()];
        if let Some(model) = lib.models.get(model as usize)
            && let Some(mesh) = lib.meshes.get(model.meshes[0] as usize)
            && let Some(vertices) = super::mesh_vertices(lib, mesh)
        {
            let index = mesh.first_index as usize;
            let mut seen = vec![false; vertices.len()];
            for &id in &lib.indices[index..index + mesh.index_count as usize] {
                let id = id as usize;
                if seen[id] { continue; }
                seen[id] = true;
                let v = vertices[id];
                if !matches!(crate::vertex_role(v.tag), crate::M_ROLE_FACE_SKIN | crate::M_ROLE_BODY_SKIN) {
                    continue;
                }
                let strongest = (0..4).max_by_key(|&i| v.weights[i]).unwrap();
                let joint = v.joints[strongest] as usize;
                for (side, wrist) in [J_L_HAND, J_R_HAND].into_iter().enumerate() {
                    if (wrist..wrist + 16).contains(&joint) {
                        sides[side].push(v);
                    }
                }
            }
        }
        self.skin = Some(Arc::new(sides));
    }

    fn clearance(
        &self, pose: &BipPose, bind: &[[f32; 3]], body: Body, right: bool,
        face: Vec3, outward: Vec3,
    ) -> Clearance {
        let wrist = if right { J_R_HAND } else { J_L_HAND };
        // Account for the lip beyond the support rectangle and the
        // skin outside the wrist joint. Leave a small top clearance.
        let margin = 0.018 * body.scale;
        let mut clearance = Clearance::default();
        let mut visit = |point: Vec3| {
            let inset = margin - (point - face).dot(outward);
            let below = self.top + 0.003 - point.y;
            clearance.face = clearance.face.max(inset);
            clearance.top = clearance.top.max(below);
            if inset > 0. && below > 0. {
                clearance.depth = clearance.depth.max(inset);
                clearance.rise = clearance.rise.max(below);
            }
        };
        visit(body.world(pose.pos[wrist]));
        if let Some(vertices) = self.skin.as_ref().map(|s| &s[usize::from(right)])
            && !vertices.is_empty()
        {
            for v in vertices {
                let mut p = Vec3::ZERO;
                for (joint, weight) in v.joints.into_iter().zip(v.weights) {
                    let j = joint as usize;
                    if weight == 0 || j >= bind.len() || j >= LIVE_POSE_JOINTS { continue; }
                    let local = Vec3::from(v.pos) - Vec3::from(bind[j]);
                    p += (pose.pos[j] + pose.dq[j] * local) * (f32::from(weight) / 255.);
                }
                visit(body.world(p));
            }
        } else {
            for pad in surface_pads(pose, body, right) { visit(pad); }
        }
        clearance
    }

    pub(super) fn occupied(&mut self, right: bool) {
        self.free[usize::from(right)] = None;
    }

    /// Correct only the free arm or the open wiping hand. Never drag the
    /// opposite hand, the torso, or an active grip across the worktop.
    pub(super) fn protect(
        &mut self, pose: &mut BipPose, bind: &[[f32; 3]], body: Body, right: bool,
        previous: Option<&[Quat; LIVE_POSE_JOINTS]>, dt: f32,
    ) {
        let Some((face, outward)) = edge(self.slab, body.origin) else { return };
        let wrist = if right { J_R_HAND } else { J_L_HAND };
        let shoulder = wrist - 2;
        let side = usize::from(right);
        let prior = self.free[side].filter(|_| previous.is_some() && dt > 0. && dt <= 0.1);
        let plane = prior.and_then(|p| p.plane);
        let mut clearance = self.clearance(pose, bind, body, right, face, outward);
        let mut residual = clearance.correction(outward, plane);
        let mut mask = [0.; LIVE_POSE_JOINTS];
        mask[shoulder..=wrist].fill(1.);
        // Use the same arm-length budget as the supported reach, measured
        // in world space so turning the body cannot carry the wrist through
        // the edge. The endpoint solve avoids a long tangent swing at the
        // shoulder when a small normal correction is all that is needed.
        let length = pose.pos[shoulder].distance(pose.pos[wrist - 1])
            + pose.pos[wrist - 1].distance(pose.pos[wrist]);
        let travel = length * body.scale * 3.8 * dt;
        if let Some(last) = prior {
            let now = body.world(pose.pos[wrist]);
            let next = last.endpoint(now, residual, travel);
            if next.distance_squared(now) > 1e-10 {
                move_wrist(pose, right, body.local(next));
                if let Some(prev) = previous {
                    limit_contact_rotation(pose, bind, prev, &mask, dt);
                }
                clearance = self.clearance(pose, bind, body, right, face, outward);
                residual = clearance.correction(outward, plane);
            }
        }
        // Keep the existing two-pass budget: after the endpoint solve
        // only one residual pivot is available.
        for pivot in [shoulder, wrist - 1].into_iter().take(if prior.is_some() { 1 } else { 2 }) {
            let Some(normal) = residual.try_normalize() else { break };
            let mut trial = pose.clone();
            turn_from_support(
                &mut trial, pivot, wrist, body.rotation.inverse() * normal,
                (residual.length() + 0.0005) / body.scale,
            );
            if let Some(prev) = previous {
                limit_contact_rotation(&mut trial, bind, prev, &mask, dt);
            }
            if let Some(last) = prior
                && body.world(trial.pos[wrist]).distance(last.wrist) > travel + 0.0001
            {
                break;
            }
            let corrected = self.clearance(&trial, bind, body, right, face, outward);
            let next = corrected.correction(outward, plane);
            if next.length_squared() < residual.length_squared() {
                *pose = trial;
                clearance = corrected;
                residual = next;
            }
        }
        self.free[side] = Some(FreeHand {
            wrist: body.world(pose.pos[wrist]),
            plane: clearance.plane(outward),
        });
    }
}

/// The separating face nearest the actor. Its signed distance is positive
/// on the approach side. Use the rotated slab, never the camera's axes.
fn edge(slab: SweepFootprint, actor: Vec3) -> Option<(Vec3, Vec3)> {
    let center = Vec3::new(slab.center[0], 0., slab.center[1]);
    let (sin, cos) = slab.yaw.sin_cos();
    let across = Vec3::new(cos, 0., -sin);
    let along = Vec3::new(sin, 0., cos);
    let offset = actor - center;
    let x = offset.dot(across);
    let z = offset.dot(along);
    let (axis, side, extent) = if x.abs() - slab.half_width_m > z.abs() - slab.half_depth_m {
        (across, x, slab.half_width_m)
    } else {
        (along, z, slab.half_depth_m)
    };
    if side.abs() <= extent || extent <= 0. || !side.is_finite() {
        return None;
    }
    let outward = axis * side.signum();
    Some((center + outward * extent, outward))
}

/// Use the remaining horizontal clearance to establish the climbing
/// slope needed to clear the ledge. Follow the original motion whenever
/// it already climbs fast enough. Spend residual travel along the edge.
fn over_edge(delta: Vec3, outward: Vec3, gap: f32, rise: f32, travel: f32) -> Vec3 {
    let inward = -delta.dot(outward);
    if rise <= 0. || (inward <= 0. && gap > 0.) {
        return delta;
    }
    let required = if gap > 0. { inward * rise / gap } else { rise };
    let lift = delta.y.max(required).min(rise).min(travel);
    if lift <= delta.y && inward <= gap.max(0.) {
        return delta;
    }
    let advance = inward.min(gap.max(0.) * lift / rise);
    let planar = delta.with_y(0.) + outward * (inward - advance);
    let remaining = (travel * travel - lift * lift).max(0.).sqrt();
    planar.clamp_length_max(remaining).with_y(lift)
}

/// Called after limit_arm_sweep and before the final joint rate check.
/// Previous is the published wrist in body space. The deck is in the
/// same world frame as Body, including the region offset.
pub(super) fn waypoint(
    pose: &mut BipPose,
    body: Body,
    right: bool,
    previous: Vec3,
    dt: f32,
    slab: SweepFootprint,
    top: f32,
) {
    if !top.is_finite() || !dt.is_finite() || dt <= 0. || !previous.is_finite()
        || !body.scale.is_finite() || body.scale <= 0.
    {
        return;
    }
    let Some((edge, outward)) = edge(slab, body.origin) else { return };
    let (shoulder, elbow, wrist) = if right {
        (J_R_UARM, J_R_FARM, J_R_HAND)
    } else {
        (J_L_UARM, J_L_FARM, J_L_HAND)
    };
    let length = pose.pos[shoulder].distance(pose.pos[elbow])
        + pose.pos[elbow].distance(pose.pos[wrist]);
    let travel = length * body.scale * 3.8 * dt;
    let before = body.world(previous);
    let now = body.world(pose.pos[wrist]);
    let delta = now - before;
    if !delta.is_finite() || !travel.is_finite() || travel <= 0. {
        return;
    }
    // Cover the wrist and the finger chain, including extrapolated tips.
    // The margin covers skin outside the skeleton and the change in hand
    // orientation during the next step. This is a waypoint, not mesh proof.
    let margin = 0.018 * body.scale;
    let mut gap = (before - edge).dot(outward) - margin;
    let mut rise = top + margin - before.y;
    for pad in surface_pads(pose, body, right) {
        let prior = pad - delta;
        gap = gap.min((prior - edge).dot(outward) - margin);
        rise = rise.max(top + margin - prior.y);
    }
    let next = over_edge(delta, outward, gap, rise, travel);
    if next.distance_squared(delta) > 1e-10 {
        move_wrist(pose, right, body.local(before + next));
    }
}

/// Leave the ledge before the resting arm drops. The pads can project
/// farther than the wrist, particularly while the fingers are opening.
fn retreat(delta: Vec3, outward: Vec3, gap: f32, rise: f32, travel: f32) -> Vec3 {
    let delta = delta.clamp_length_max(travel);
    if (gap >= 0. && gap + delta.dot(outward) >= 0.) || rise <= delta.y - travel {
        return delta;
    }
    // Budget vertical clearance first. If there is room, use the shortest
    // route directly away from the counter, preserving any lateral swing.
    let lift = delta.y.max(rise).min(travel);
    let remaining = (travel * travel - lift * lift).max(0.).sqrt();
    let planar = delta.with_y(0.);
    let away = planar.dot(outward);
    // An opening hand can still surround the released sleeve. Begin
    // the lateral exit only as its free vertical travel runs out.
    let urgency = (1. - (delta.y - rise) / travel).clamp(0., 1.);
    let escape = (-gap).clamp(0., remaining) * urgency;
    let horizontal = planar + outward * (escape - away).max(0.);
    horizontal.clamp_length_max(remaining).with_y(lift)
}

/// The support is in world space. A change of region, a turn or an
/// interruption must not move it with the arm. Keep the trajectory in
/// the same body-relative travel budget as a supported pickup.
#[allow(clippy::too_many_arguments)]
pub(super) fn withdraw(
    pose: &mut BipPose,
    bind: &[[f32; 3]],
    body: Body,
    right: bool,
    previous: Vec3,
    previous_dq: &[Quat; LIVE_POSE_JOINTS],
    dt: f32,
    slab: SweepFootprint,
    top: f32,
) {
    let Some((edge, outward)) = edge(slab, body.origin) else { return };
    let wrist = if right { J_R_HAND } else { J_L_HAND };
    let shoulder = wrist - 2;
    let elbow = wrist - 1;
    let reach = pose.pos[shoulder].distance(pose.pos[elbow])
        + pose.pos[elbow].distance(pose.pos[wrist]);
    let travel = reach * body.scale * 3.8 * dt;
    let before = body.world(previous);
    let delta = body.world(pose.pos[wrist]) - before;
    if !delta.is_finite() || !top.is_finite() || !travel.is_finite() || travel <= 0. {
        return;
    }
    let margin = 0.018 * body.scale;
    let mut gap = (before - edge).dot(outward) - margin;
    let mut rise = top + margin - before.y;
    for pad in surface_pads(pose, body, right) {
        let start = pad - delta;
        gap = gap.min((start - edge).dot(outward) - margin);
        rise = rise.max(top + margin - start.y);
    }
    let next = retreat(delta, outward, gap, rise, travel);
    if next.distance_squared(delta) <= 1e-10 {
        return;
    }
    let mut mask = [0.; LIVE_POSE_JOINTS];
    mask[shoulder..=wrist].fill(1.);
    move_wrist(pose, right, body.local(before + next));
    limit_contact_rotation(pose, bind, previous_dq, &mask, dt);
    // A saturated elbow can drop the pads after limiting. Use the
    // remaining shoulder arc without changing the wrist orientation.
    let (_, correction) = sweep_clearance(pose, body, right, slab, top, 0.);
    if let Some(direction) = correction.try_normalize() {
        turn_from_support(
            pose, shoulder, wrist, body.rotation.inverse() * direction,
            (correction.length() + 0.0005) / body.scale,
        );
        limit_contact_rotation(pose, bind, previous_dq, &mask, dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_counter_approach_lifts_before_crossing_inside_the_travel_budget() {
        let mut gap = 0.16;
        let mut rise = 0.48;
        let travel = 0.032;
        let delta = Vec3::new(-0.015, 0.022, -0.012);
        for _ in 0..24 {
            let step = over_edge(delta, Vec3::Z, gap, rise, travel);
            assert!(step.length() <= travel + 1e-6);
            gap += step.z;
            rise -= step.y;
            assert!(gap >= -1e-6 || rise <= 1e-6);
        }
        assert!(rise <= 0. && gap < 0.);
    }

    #[test]
    fn clear_hand_and_withdrawing_hand_do_not_route_around_the_counter() {
        let delta = Vec3::new(0.01, 0.004, -0.02);
        assert_eq!(over_edge(delta, Vec3::Z, 0.04, -0.01, 0.03), delta);
        assert_eq!(over_edge(-delta, Vec3::Z, 0.04, 0.12, 0.03), -delta);
    }

    #[test]
    fn withdrawal_clears_the_last_pad_before_lowering_the_wrist() {
        let outward = Vec3::NEG_Z;
        for hz in [30, 60, 120] {
            let travel = 2. / hz as f32;
            let mut gap = -0.16;
            let mut rise = -0.02;
            let mut lowered = false;
            for _ in 0..hz {
                let delta = Vec3::new(0.3, -1.5, -0.5) / hz as f32;
                let step = retreat(delta, outward, gap, rise, travel);
                assert!(step.length() <= travel + 1e-6);
                gap += step.dot(outward);
                rise -= step.y;
                assert!(gap >= -1e-6 || rise <= 1e-6, "{hz} Hz: {gap} {rise}");
                lowered |= gap >= -1e-6 && rise > 0.;
            }
            assert!(lowered);
        }
    }

    #[test]
    fn opening_over_a_clear_deck_does_not_pull_the_hand_through_the_cup() {
        let delta = Vec3::new(0.003, -0.001, -0.004);
        assert_eq!(retreat(delta, Vec3::NEG_Z, -0.14, -0.045, 0.033), delta);
    }

    #[test]
    fn free_hand_uses_the_skin_edge_without_moving_the_other_arm() {
        use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};
        let bind = canonical_bip_bind();
        let body = Body { origin: Vec3::ZERO, rotation: Quat::IDENTITY, scale: 1. };
        let slab = SweepFootprint {
            center: [0., 0.745], yaw: 0., half_width_m: 1.8, half_depth_m: 0.365,
        };
        let mut ledge = Ledge::new(slab, 1.06);
        let mut pose = BipPose::bind(&bind);
        pose.rotate_subtree(J_L_FARM, Quat::from_rotation_x(-1.15));
        let wrist = J_L_HAND;
        let exposed = Vec3::new(0.23, 0.98, 0.405);
        let offset = pose.dq[wrist].inverse() * (exposed - pose.pos[wrist]);
        let sample = crate::AgentVertex {
            pos: (Vec3::from(bind[wrist]) + offset).to_array(),
            joints: [wrist as u8, 0, 0, 0],
            weights: [255, 0, 0, 0],
            ..Default::default()
        };
        ledge.skin = Some(Arc::new([vec![sample], Vec::new()]));
        assert!(ledge.nearby(body));
        let (face, outward) = edge(slab, body.origin).unwrap();
        assert!(ledge.clearance(&pose, &bind, body, false, face, outward)
            .correction(outward, None).z < -0.04);
        let previous = pose.clone();
        ledge.protect(&mut pose, &bind, body, false, Some(&previous.dq), 1. / 60.);
        let after = pose.pos[wrist] + pose.dq[wrist] * offset;
        assert!(after.z < 0.38, "{after:?}");
        assert_eq!(pose.pos[J_R_HAND], previous.pos[J_R_HAND]);
        assert_eq!(pose.dq[J_R_HAND], previous.dq[J_R_HAND]);
        assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
    }

    #[test]
    fn free_hand_keeps_its_clear_side_through_a_turn_at_the_lip() {
        // A skin sample and wrist can finish above the worktop yet
        // have crossed its corner during this one frame. The measured
        // free arm was 0.93 scale with a 0.55 m bind-length chain.
        let outward = Vec3::NEG_Z;
        let before = Vec3::new(23.423414, 0.962764, -5.311416);
        let after = Vec3::new(23.411139, 1.074370, -5.239898);
        let old_wrist = Vec3::new(23.381971, 1.001231, -5.341919);
        let new_wrist = Vec3::new(23.368254, 1.102577, -5.278537);
        let face = -5.25;
        let top = 1.06;
        let entry = (face - before.z) / (after.z - before.z);
        assert!(before.lerp(after, entry).y < top && after.y > top);
        let reach = 0.55 * 0.93;
        for hz in [30., 60., 120.] {
            let dt = 1. / hz;
            let travel = reach * 3.8 * dt;
            let mut last = FreeHand { wrist: old_wrist, plane: Some(outward) };
            let mut skin = before;
            let mut peak = 0.0f32;
            for _ in 0..hz as usize {
                let predicted = new_wrist + (after - new_wrist);
                let profile = Clearance {
                    face: (predicted.z - face + 0.018 * 0.93).max(0.),
                    top: (top + 0.003 - predicted.y).max(0.),
                    ..Default::default()
                };
                let correction = profile.correction(outward, last.plane);
                let next = last.endpoint(new_wrist, correction, travel);
                let sample = next + (after - new_wrist);
                peak = peak.max(next.distance(last.wrist) / dt);
                assert!(sample.z < face && skin.z < face, "{hz} Hz: {skin:?} to {sample:?}");
                last.wrist = next;
                skin = sample;
            }
            assert!(peak <= 3.8 * reach + 0.001, "{hz} Hz: {peak} m/s");
            assert!(skin.y > top && skin.z < face);
        }
    }

    #[test]
    fn guarded_free_arm_follows_a_bounded_trajectory_without_flipping_the_pole() {
        use crate::npc_live_motion::{canonical_bip_bind, max_bone_length_drift_mm};
        let bind = canonical_bip_bind();
        let body = Body { origin: Vec3::ZERO, rotation: Quat::IDENTITY, scale: 1. };
        let slab = SweepFootprint {
            center: [0., 0.745], yaw: 0., half_width_m: 1.8, half_depth_m: 0.365,
        };
        let wrist = J_R_HAND;
        let offset = Vec3::new(0.04, -0.035, 0.07);
        let sample = crate::AgentVertex {
            pos: (Vec3::from(bind[wrist]) + offset).to_array(),
            joints: [wrist as u8, 0, 0, 0],
            weights: [255, 0, 0, 0],
            ..Default::default()
        };
        let mut start = BipPose::bind(&bind);
        move_wrist(&mut start, true, Vec3::new(-0.19, 1., 0.24));
        let mut clip = start.clone();
        move_wrist(&mut clip, true, Vec3::new(-0.20, 1.11, 0.32));
        for hz in [30., 60., 120.] {
            let dt = 1. / hz;
            let mut ledge = Ledge::new(slab, 1.06);
            ledge.skin = Some(Arc::new([Vec::new(), vec![sample]]));
            let mut pose = start.clone();
            ledge.protect(&mut pose, &bind, body, true, None, dt);
            let reach = pose.pos[J_R_UARM].distance(pose.pos[J_R_FARM])
                + pose.pos[J_R_FARM].distance(pose.pos[wrist]);
            let mut peak = 0.0f32;
            let mut prior_skin = pose.pos[wrist] + pose.dq[wrist] * offset;
            for _ in 0..hz as usize {
                let previous = pose;
                pose = clip.clone();
                ledge.protect(&mut pose, &bind, body, true, Some(&previous.dq), dt);
                let skin = pose.pos[wrist] + pose.dq[wrist] * offset;
                assert!(skin.z.max(prior_skin.z) < 0.38 || skin.y.min(prior_skin.y) > 1.06,
                    "{hz} Hz: {prior_skin:?} to {skin:?}");
                prior_skin = skin;
                peak = peak.max(pose.pos[wrist].distance(previous.pos[wrist]) / dt);
                assert!(max_bone_length_drift_mm(&pose, &bind) < 0.1);
                assert_eq!(pose.pos[J_L_HAND], previous.pos[J_L_HAND]);
            }
            assert!(peak <= 3.8 * reach + 0.001, "{hz} Hz: {peak} m/s");
            assert!(pose.pos[wrist].y > 1.09);
        }
    }

    #[test]
    fn approach_uses_the_rotated_near_edge_on_either_side() {
        let slab = SweepFootprint {
            center: [3., -2.], yaw: 0.7, half_width_m: 1.8, half_depth_m: 0.37,
        };
        let center = Vec3::new(3., 0., -2.);
        for sign in [-1., 1.] {
            let facing = Vec3::new(slab.yaw.sin(), 0., slab.yaw.cos()) * sign;
            let (point, normal) = edge(slab, center + facing * 0.8).unwrap();
            assert!(normal.distance(facing) < 1e-6);
            assert!(point.distance(center + facing * 0.37) < 1e-6);
        }
        assert!(edge(slab, center).is_none());
    }
}
