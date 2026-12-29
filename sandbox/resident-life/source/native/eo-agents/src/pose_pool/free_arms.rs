//! Free arms of fitted walkers. Preserve the fitted hand and elbow frames
//! through a standing turn, and yield to a measured nearby solid before
//! contact. Neither a held object nor a targeted hand enters this pass.
use super::{BipPose, LiveHeroRequest, LivePosePool, J_L_HAND, J_R_HAND};
use glam::{Quat, Vec3};

const WRISTS: [usize; 2] = [J_L_HAND, J_R_HAND];

#[derive(Clone, Copy)]
pub(super) struct Solid {
    center: Vec3,
    half: Vec3,
    rotation: Quat,
}

impl LivePosePool {
    /// Frame-local solid boxes in agent coordinates, in metres, yaw in
    /// radians. Registration expires after one evaluation, including on
    /// skipped or evicted slots. Invalid or oversized batches fail closed.
    pub fn set_nearby_obstacles(&mut self, key: u64, boxes: &[([f32; 3], [f32; 3], f32)]) {
        self.nearby_obstacles.remove(&key);
        if boxes.is_empty() || boxes.len() > 64 || self.nearby_obstacles.len() >= self.max_slots {
            return;
        }
        let mut solids = Vec::with_capacity(boxes.len());
        for &(center, half, yaw) in boxes {
            let center = Vec3::from(center);
            let half = Vec3::from(half);
            if !center.is_finite() || !half.is_finite() || half.min_element() <= 0.
                || half.max_element() > 64. || !yaw.is_finite()
            {
                return;
            }
            solids.push(Solid { center, half, rotation: Quat::from_rotation_y(yaw) });
        }
        self.nearby_obstacles.insert(key, solids);
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct Arms {
    actor: Option<(u32, u32)>,
    previous: [[Quat; 3]; 2],
    turn_s: f32,
    avoidance: [Quat; 2],
}

impl Arms {
    /// Blend segment orientations, not world endpoints. A change of
    /// camera origin or of pelvis height cannot drag the hands behind it.
    pub(super) fn begin(
        &mut self, req: &LiveHeroRequest<'_>, pose: &mut BipPose,
        elapsed: f64, yaw_delta: f32,
    ) -> bool {
        let actor = (req.rich.unwrap().citizen_id, req.agent.model);
        let dt = elapsed as f32;
        if self.actor != Some(actor) || !(0.0..=0.1).contains(&dt) || dt == 0.
            || !yaw_delta.is_finite() || yaw_delta.abs() > 0.35
        {
            *self = Self::default();
        }
        let turning = req.agent.speed < 0.35
            && (req.agent.steer > 1. || yaw_delta.abs() > 0.5 * dt);
        self.turn_s = if turning { 0.22 } else { (self.turn_s - dt.max(0.)).max(0.) };
        if self.actor.is_some() && self.turn_s > 0. {
            let weight = (1. - (-dt / 0.045).exp()) * (self.turn_s / 0.12).min(1.);
            for (side, wrist) in WRISTS.into_iter().enumerate() {
                for i in 0..3 {
                    let j = wrist - 2 + i;
                    let current = pose.dq[j];
                    let next = current.slerp(self.previous[side][i], weight);
                    pose.rotate_subtree(j, next * current.inverse());
                }
            }
        }
        self.actor = Some(actor);
        self.turn_s > 0.
    }

    pub(super) fn finish(
        &mut self, req: &LiveHeroRequest<'_>, pose: &mut BipPose,
        solids: &[Solid], dt: f32,
    ) {
        let origin = Vec3::from(req.agent.pos);
        let rotation = Quat::from_array(req.agent.rot).normalize();
        let scale = req.agent.scale;
        for (side, wrist) in WRISTS.into_iter().enumerate() {
            self.previous[side] = std::array::from_fn(|i| pose.dq[wrist - 2 + i]);
            let mut target = Quat::IDENTITY;
            if origin.is_finite() && rotation.is_finite() && scale.is_finite() && scale > 0. {
                let shoulder = pose.pos[wrist - 2];
                let arm = pose.pos[wrist] - shoulder;
                let mut away = Vec3::ZERO;
                for solid in solids {
                    let local = |p: Vec3| solid.rotation.inverse() * (origin + rotation * (p * scale) - solid.center);
                    if (local(shoulder).abs() - solid.half).max_element() > 1.2 * scale {
                        continue;
                    }
                    let mut push = Vec3::ZERO;
                    let mut point = |p: Vec3, radius: f32| {
                        let delta = solid.push(local(p), radius * scale);
                        if delta.length_squared() > push.length_squared() {
                            push = delta;
                        }
                    };
                    for i in 0..=5 {
                        point(pose.pos[wrist - 1].lerp(pose.pos[wrist], i as f32 / 5.), 0.055);
                    }
                    for p in &pose.pos[wrist + 1..=wrist + 15] {
                        point(*p, 0.025);
                    }
                    away += rotation.inverse() * (solid.rotation * push) / scale;
                }
                if let (Some(a), Some(b)) = (arm.try_normalize(), (arm + away).try_normalize())
                    && a.dot(b) > 0.5
                {
                    let turn = Quat::from_rotation_arc(a, b);
                    target = Quat::IDENTITY.slerp(turn, (0.42 / turn.angle_between(Quat::IDENTITY)).min(1.));
                }
            }
            // Release through the same shoulder instead of snapping the
            // wrist back to the clip as the obstacle leaves the survey.
            let amount = 1. - (-dt / 0.045).exp();
            let turn = self.avoidance[side].slerp(target, amount).normalize();
            self.avoidance[side] = turn;
            if turn.angle_between(Quat::IDENTITY) > 0.0001 {
                pose.rotate_subtree(wrist - 2, turn);
                pose.rotate_subtree(wrist, turn.inverse());
            }
        }
    }
}

impl Solid {
    /// Smoothly anticipate a nearby face over a palm length. For a
    /// penetrated point the nearest exit face supplies the normal.
    fn push(&self, p: Vec3, radius: f32) -> Vec3 {
        let outside = p - p.clamp(-self.half, self.half);
        let distance = outside.length();
        let (normal, gap) = if distance > 1e-6 {
            (outside / distance, distance - radius)
        } else {
            let margins = self.half - p.abs();
            let axis = if margins.x <= margins.y && margins.x <= margins.z { 0 }
                else if margins.y <= margins.z { 1 } else { 2 };
            let mut normal = Vec3::ZERO;
            normal[axis] = if p[axis] < 0. { -1. } else { 1. };
            (normal, -margins[axis] - radius)
        };
        let amount = (0.12 - gap).max(0.);
        normal * (amount * amount / (amount + 0.12))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oriented_box_pushes_only_nearby_points_toward_the_free_side() {
        let solid = Solid { center: Vec3::ZERO, half: Vec3::new(0.2, 0.4, 0.3),
            rotation: Quat::from_rotation_y(0.7) };
        assert_eq!(solid.push(Vec3::X, 0.05), Vec3::ZERO);
        assert!(solid.push(Vec3::new(-0.22, 0., 0.), 0.05).x < -0.05);
        assert!(solid.push(Vec3::new(0.18, 0., 0.), 0.05).x > 0.05);
    }

    #[test]
    fn invalid_solids_replace_instead_of_reusing_previous_frame_geometry() {
        let mut pool = LivePosePool::new(2);
        pool.set_nearby_obstacles(1, &[([0.;3], [0.3;3], 0.)]);
        assert!(pool.nearby_obstacles.contains_key(&1));
        pool.set_nearby_obstacles(1, &[([0.;3], [0.3;3], 0.), ([0.;3], [0.;3], 0.)]);
        assert!(!pool.nearby_obstacles.contains_key(&1));
    }
}
