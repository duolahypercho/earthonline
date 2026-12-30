// SPDX-License-Identifier: Apache-2.0
//! Planted and rolling contact for measured shoes. The toe has
//! its own skin rows, so ankle height alone does not locate the tread.

use super::{ActorRest, AgentVertex, BipPose, M_ROLE_CLOTH};
use crate::M_ROLE_GEAR;
use crate::pose_pool::{J_L_FOOT, J_R_FOOT};
use anyhow::{Result, ensure};
use glam::{Quat, Vec3};

const ANKLES: [usize; 2] = [J_L_FOOT, J_R_FOOT];
const TURN_THRESHOLD: f32 = 0.18;

#[derive(Clone, Debug, Default)]
pub(super) struct Shoe {
    // Rest point and toe weight. The remainder belongs to the ankle.
    points: Vec<(Vec3, f32)>,
    min: Vec3,
    max: Vec3,
}

// Keep the last supporting point on the outsole. At push-off the ankle
// is already in swing while the ball of the shoe still bears weight.
#[derive(Clone, Copy, Debug)]
struct Tread {
    heading: f32,
    twist: f32,
    point: Vec3,
    toe_weight: f32,
    origin: Vec3,
    pivot: [Vec3; 2],
    rotation: [Quat; 2],
    error: f32,
    // The contact moves along the sole as the shoe rolls. Report the
    // displacement of the planted material, independent of this transfer.
    planted: Option<Vec3>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::pose_pool) struct Footing {
    feet: [Option<Tread>; 2],
    turn: Option<(usize, f32)>,
    standing: bool,
    last_phase: Option<f32>,
    phase_bias: f32,
    cadence: Option<(f32, f32)>,
    stride_limit: Option<f32>,
    sampled_z: Option<[f32; 2]>,
    sampled_lift: [f32; 2],
    length: f32,
    turn_per_cycle: f32,
    step: [Option<(f32, f32)>; 2],
    previous: Option<[[Quat; 2]; 2]>,
    dt: f32,
    speed: f32,
    flight: bool,
}

fn yaw_delta(a: f32, b: f32) -> f32 {
    let d = a - b;
    d.sin().atan2(d.cos())
}

impl Footing {
    // A queue stop may leave the last stride offset from the idle pose.
    // Only start a shared-bind turn on heading error, then finish its swing.
    pub(in crate::pose_pool) fn turning(&self, yaw: f32) -> bool {
        self.turn.is_some() || self.feet.iter().flatten()
            .any(|foot| yaw_delta(yaw, foot.heading).abs() > TURN_THRESHOLD)
    }

    pub(in crate::pose_pool) fn shared_bind_turn(&mut self, yaw: f32, dt: f32, standing: bool) {
        self.turn(yaw, dt, standing && self.turning(yaw));
        self.standing = standing;
    }

    pub(in crate::pose_pool) fn sampled_run(&mut self, speed: f32) {
        self.speed = speed;
        self.flight = true;
        self.sampled_z = None;
    }

    // A shoe can skim the floor in a captured walk. Toe height alone
    // cannot tell a low swing from a plant. Use the measured motion in
    // the pelvis frame so the forward shoe cannot tow the hips backwards.
    pub(in crate::pose_pool) fn sampled_walk(&mut self, pose: &BipPose, speed: f32) {
        if self.standing || self.turn.is_some() || speed <= 0.15 {
            self.sampled_z = None;
            return;
        }
        self.speed = speed;
        let z = ANKLES.map(|foot| pose.pos[foot].z - pose.pos[0].z);
        let Some(previous) = self.sampled_z.replace(z) else { return };
        if !(1e-4..=0.1).contains(&self.dt) {
            return;
        }
        let travel = self.dt * speed.max(0.6);
        for i in 0..2 {
            let forward = (z[i] - previous[i]) / travel;
            let separation = ((z[i] - z[1 - i]) - (previous[i] - previous[1 - i])) / travel;
            let swing = crate::pose_pool::smoothstep(-0.2, 0.9, forward)
                * crate::pose_pool::smoothstep(0.15, 1.45, separation);
            self.sampled_lift[i] = 0.032 * swing;
        }
    }

    // Turning without a walking clip needs a step. Replant the foot
    // furthest from the new heading while the other carries the weight.
    pub(in crate::pose_pool) fn turn(&mut self, yaw: f32, dt: f32, standing: bool) {
        self.standing = false;
        self.step = [None; 2];
        self.sampled_lift = [0.; 2];
        self.dt = dt;
        self.speed = 0.;
        self.flight = false;
        if !standing {
            self.turn = None;
            return;
        }
        if let Some((_, phase)) = &mut self.turn {
            *phase += dt / 0.28;
            if *phase >= 1. {
                self.turn = None;
            }
        } else if let [Some(a), Some(b)] = self.feet {
            let left = yaw_delta(yaw, a.heading);
            let right = yaw_delta(yaw, b.heading);
            let score = |angle: f32, foot: Tread| angle.abs().max(foot.error * 3.);
            let (l, r) = (score(left, a), score(right, b));
            if l.max(r) > TURN_THRESHOLD {
                let lead_right = r > l || (r == l && left < 0.);
                self.turn = Some((usize::from(lead_right), 0.));
            }
        }
    }

    // Retarget the baked step to the distance travelled in this
    // walker's cycle. On a bend the planted foot describes an arc in
    // character space. Use the heading at mid-stance as the step axis.
    pub(in crate::pose_pool) fn stride(
        &mut self,
        pose: &mut BipPose,
        agent: &crate::GpuAgent,
        yaw: f32,
        last: f32,
        travel: Vec3,
        dt: f32,
    ) {
        // Clip blending can switch from walking to idle in a single update.
        // Limit the ankle and toe rotation together, keeping the toe lever
        // rigid. Allow up to one quarter turn over a fast 0.21 s swing.
        let limit = dt * 7.5;
        if let Some(previous) = self.previous {
            for (i, j) in ANKLES.into_iter().enumerate() {
                let toe = pose.dq[j].inverse() * (pose.pos[j + 1] - pose.pos[j]);
                for k in 0..2 {
                    let old = previous[i][k];
                    let new = pose.dq[j + k];
                    let angle = old.angle_between(new);
                    if angle > limit {
                        pose.dq[j + k] = old.slerp(new, limit / angle).normalize();
                    }
                }
                pose.pos[j + 1] = pose.pos[j] + pose.dq[j] * toe;
            }
        }
        self.previous = Some(ANKLES.map(|j| [pose.dq[j], pose.dq[j + 1]]));
        let speed = agent.speed;
        self.speed = speed;
        let weight = if agent.clip < 4 && agent.steer >= 1. {
            (agent.steer - 1.).clamp(0., 1.)
        } else {
            crate::gait::walk_weight(f64::from(speed)) as f32
        };
        // The standing blend shortens a slow step, but the simulation still
        // covers the whole distance. A shuffling foot must also clear the
        // previous plant before landing again.
        if speed < 0.05 {
            // Once the cycle stops, the loaded leg is the support, even
            // when the idle blend still carries residual toe lift.
            self.step = [0, 1].map(|i| Some((self.lift(i), 0.)));
            self.last_phase = None;
            self.length = 0.;
            self.turn_per_cycle = 0.;
            return;
        }
        let shuffle = super::super::smoothstep(0.04, 0.15, speed);
        // A walker slows the phase in a queue. The distance per step
        // stays the same, even as the time per step changes.
        let scale = agent.scale.max(0.1);
        let phase = agent.anim.rem_euclid(1.);
        let stride = crate::gait::stride(f64::from(speed), crate::gait::REFERENCE_HEIGHT_M) as f32 / scale;
        let advance = self.last_phase.replace(phase).map(|p| (phase - p).rem_euclid(1.));
        if let Some(step) = advance.filter(|f| (1.0e-6..0.20).contains(f)) {
            // A queue can almost stop the walk cycle during a fast turn.
            // Take an extra step before the legs would cross. Ease back to
            // the simulation's phase once there is room to straighten up.
            let angle = yaw_delta(yaw, last);
            let correction = (-self.phase_bias).clamp(-0.24 * step, 0.24 * step);
            let walked = travel.x.hypot(travel.z) / scale;
            // A slow shuffle cannot cover a full street stride before
            // lifting its heel. Limit reach even while advancing in a line.
            let by_distance = walked / (1.2 * stride).max(0.24);
            let adjusted = (step + correction).max(angle.abs() / 2.5).max(by_distance);
            self.phase_bias = (self.phase_bias + (adjusted - step) + 0.5).rem_euclid(1.) - 0.5;
            let weight = 1. - (-dt / 0.08).exp();
            let length = walked / adjusted;
            let curve = angle / adjusted;
            self.length += weight * (length.clamp(0., 2.05) - self.length);
            self.turn_per_cycle += weight * (curve - self.turn_per_cycle);
        } else if advance.is_none() {
            self.length = stride.min(self.stride_limit.unwrap_or(f32::INFINITY));
            if self.cadence.is_none() && self.feet.iter().any(Option::is_some) {
                let next = if phase < 0.35 || phase >= 0.85 {
                    0.105
                } else {
                    0.605
                };
                self.phase_bias = (next - phase + 0.5).rem_euclid(1.) - 0.5;
            }
        }
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let phase = (agent.anim + 0.5 * i as f32).rem_euclid(1.);
            let (distance, baked, _) = crate::humans::step_path(phase);
            let (path, _, clearance) = crate::humans::step_path((phase + self.phase_bias).rem_euclid(1.));
            let time = (0.30 + path) * shuffle;
            let theta = (time * self.turn_per_cycle).clamp(-0.94, 0.94);
            let (sin, cos) = theta.sin_cos();
            let axis = Quat::from_rotation_y(theta);
            let centre = if theta.abs() < 0.0005 {
                Vec3::Z
            } else {
                Vec3::new(1. - cos, 0., sin) / theta
            };
            let curve = self.turn_per_cycle.abs().min(1.5);
            let side = if i == 0 { 1. } else { -1. };
            let delta = centre * (time * self.length) + Vec3::X * (side * curve * 0.031 * shuffle);
            for j in [foot, foot + 1] {
                pose.pos[j] = axis * (pose.pos[j] - Vec3::Z * ((0.30 + distance) * baked * weight)) + delta;
                pose.dq[j] = axis * pose.dq[j];
            }
            self.step[i] = Some((clearance.max(0.) * weight.max(0.55 * shuffle), theta));
        }
    }

    // A short walker cannot follow an arbitrarily long stride. The planted
    // foot stays down for 60% of the cycle. Reserve reach for the trailing
    // leg during push-off, especially when the hip climbs above that foot.
    pub(in crate::pose_pool) fn cadence(
        &mut self, agent: &crate::GpuAgent, bind: &[[f32; 3]], travel: Vec3,
    ) -> f32 {
        let leg = |j| Vec3::from(bind[j]).distance(Vec3::from(bind[j - 1]));
        let limit = 1.56 * (leg(J_L_FOOT) + leg(J_L_FOOT - 1));
        self.stride_limit = Some(limit);
        let phase = agent.anim.rem_euclid(1.);
        let mut result = phase;
        // Start the trailing foot's swing while the forward foot still bears weight.
        // Choose this phase before sampling so toe roll and clearance agree.
        if self.last_phase.is_none() && agent.speed >= 0.05
            && let [Some(left), Some(right)] = self.feet
        {
            self.phase_bias = 0.;
            let forward = Quat::from_array(agent.rot) * Vec3::Z;
            let left_ahead = (left.pivot[0] - right.pivot[0]).dot(forward) >= 0.;
            result = if left_ahead { 0.105 } else { 0.605 };
        } else if let Some((previous, adjusted)) = self.cadence {
            let step = (phase - previous).rem_euclid(1.);
            if step < 0.20 {
                let distance = travel.x.hypot(travel.z) / agent.scale.max(0.5);
                let correction = (previous - adjusted + 0.5).rem_euclid(1.) - 0.5;
                // Ease back to the simulation phase without lengthening the first
                // support interval enough to overextend the trailing leg.
                let sync = step + correction.clamp(-0.06 * step, 0.06 * step);
                result = (adjusted + sync.max(distance / limit)).rem_euclid(1.);
            }
        }
        self.cadence = Some((phase, result));
        result
    }

    // An ankle and a toe can rotate around different points in the baked
    // rows. Keep the bend direction while restoring their fixed separation.
    pub(in crate::pose_pool) fn preserve_levers(pose: &mut BipPose, bind: &[[f32; 3]]) {
        for foot in ANKLES {
            let toe = foot + 1;
            let length = Vec3::from(bind[foot]).distance(Vec3::from(bind[toe]));
            let lever = pose.pos[toe] - pose.pos[foot];
            let fallback = pose.dq[foot] * (Vec3::from(bind[toe]) - Vec3::from(bind[foot]));
            pose.pos[toe] = pose.pos[foot] + lever.normalize_or(fallback.normalize_or_zero()) * length;
        }
    }

    pub(in crate::pose_pool) fn planted(
        &self, bind: &[[f32; 3]], scale: f32,
    ) -> [Option<(Vec3, Vec3)>; 2] {
        std::array::from_fn(|i| {
            let tread = self.feet[i]?;
            let actual = tread.origin + tread.previous(bind, ANKLES[i], scale);
            Some((tread.planted?, actual))
        })
    }

    fn lift(&self, i: usize) -> f32 {
        self.turn
            .filter(|(leg, _)| *leg == i)
            .map_or(0., |(_, t)| 0.034 * (std::f32::consts::PI * t).sin().powi(2))
    }
}

impl Tread {
    fn previous(&self, bind: &[[f32; 3]], foot: usize, scale: f32) -> Vec3 {
        let at =
            |i: usize| self.pivot[i] + self.rotation[i] * (self.point - Vec3::from(bind[foot + i])) * scale;
        at(0).lerp(at(1), self.toe_weight)
    }

    fn local(&self, pose: &BipPose, bind: &[[f32; 3]], foot: usize) -> Vec3 {
        let sample = |j: usize| pose.pos[j] + pose.dq[j] * (self.point - Vec3::from(bind[j]));
        sample(foot).lerp(sample(foot + 1), self.toe_weight)
    }
}

impl Shoe {
    fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
            ..Default::default()
        }
    }

    fn add(&mut self, vertex: &AgentVertex, ankle: usize, bind: Vec3) {
        let mut weights = [0u16; 2];
        for (joint, weight) in vertex.joints.into_iter().zip(vertex.weights) {
            if usize::from(joint) == ankle {
                weights[0] += u16::from(weight);
            } else if usize::from(joint) == ankle + 1 {
                weights[1] += u16::from(weight);
            }
        }
        if weights[0] + weights[1] == 255 {
            let p = Vec3::from(vertex.pos);
            self.points.push((p, f32::from(weights[1]) / 255.));
            self.min = self.min.min(p - bind);
            self.max = self.max.max(p - bind);
        }
    }

    fn checked(self, ankle: usize) -> Result<Self> {
        let size = self.max - self.min;
        ensure!(size.x > 0. && size.z > 0., "missing shoe at joint {ankle}");
        Ok(self)
    }

    pub(super) fn measured(mesh: &[AgentVertex], ankle: usize, bind: Vec3) -> Result<Self> {
        let mut shoe = Self::empty();
        for v in mesh {
            if matches!(crate::vertex_role(v.tag), M_ROLE_CLOTH | M_ROLE_GEAR) {
                shoe.add(v, ankle, bind);
            }
        }
        shoe.checked(ankle)
    }

    // Project the actual skin onto local up. A toe flexes around the ball,
    // and a blend can lower the sole below either of its bracketing frames.
    fn lowest(&self, pose: &BipPose, bind: &[[f32; 3]], ankle: usize) -> (f32, usize) {
        let [foot, toe] = [ankle, ankle + 1].map(|j| {
            let up = pose.dq[j].inverse() * Vec3::Y;
            let offset = pose.pos[j].y - up.dot(Vec3::from(bind[j]));
            move |p| up.dot(p) + offset
        });
        self.points
            .iter()
            .enumerate()
            .fold((f32::INFINITY, 0), |low, (i, &(p, w))| {
                let height = foot(p) * (1. - w) + toe(p) * w;
                if height < low.0 { (height, i) } else { low }
            })
    }

    /// Height at the ankle in actor units relative to the walker's floor,
    /// and world-space normal. Four samples share the walker's support query.
    fn surface(
        &self,
        origin: Vec3,
        ankle: Vec3,
        rotation: Quat,
        scale: f32,
        ground: &impl Fn(f64, f64) -> f64,
    ) -> (f32, Vec3) {
        let x = rotation * Vec3::X;
        let right = Vec3::new(x.x, 0., x.z).normalize_or(Vec3::X);
        let forward = right.cross(Vec3::Y);
        let height = |x: f32, z: f32| {
            let offset = (ankle + right * x + forward * z) * scale;
            let y = ground(
                f64::from(origin.x) + f64::from(offset.x),
                f64::from(origin.z) + f64::from(offset.z),
            );
            ((y - f64::from(origin.y)) / f64::from(scale)) as f32
        };
        let a = height(self.min.x, self.min.z);
        let b = height(self.max.x, self.min.z);
        let c = height(self.min.x, self.max.z);
        let d = height(self.max.x, self.max.z);
        // A surface farther away than the ordinary live leg can reach may
        // be on a different storey. Keep the floor supplied by the feeder.
        if [a, b, c, d].iter().any(|h| !h.is_finite() || h.abs() > 0.42) {
            return (0., Vec3::Y);
        }
        let size = self.max - self.min;
        let dx = (b + d - a - c) / (2. * size.x);
        let dz = (c + d - a - b) / (2. * size.z);
        // If the corners disagree on a plane by over a centimetre or
        // demand over 27 degrees of ankle bend, stand on the higher tread.
        if (a + d - b - c).abs() > 0.04 || dx * dx + dz * dz > 0.25 {
            return (a.max(b).max(c).max(d), Vec3::Y);
        }
        let center = (self.min + self.max) * 0.5;
        let y = (a + b + c + d) * 0.25 - dx * center.x - dz * center.z;
        (y, (Vec3::Y - dx * right - dz * forward).normalize())
    }
}

impl ActorRest {
    // Imported footwear may have gear-tagged rubber and cloth uppers.
    // Keep the reference palette and measure only the contacting mesh.
    pub(in crate::pose_pool) fn with_footwear(bind: &[[f32; 3]], vertices: &[AgentVertex]) -> Option<Self> {
        let bind = bind.try_into().ok()?;
        let mut rest = Self::from_metres(bind, bind).ok()?;
        let [mut left, mut right] = [Shoe::empty(), Shoe::empty()];
        // Visit the mesh once. Most vertices have no foot influences.
        // Inspect all four lanes so sparse and repeated weights work too.
        for v in vertices {
            if !v.joints.iter().any(|&j| usize::from(j) >= J_L_FOOT) {
                continue;
            }
            let role = crate::vertex_role(v.tag);
            if matches!(role, M_ROLE_CLOTH | M_ROLE_GEAR) {
                left.add(v, J_L_FOOT, bind[J_L_FOOT].into());
                right.add(v, J_R_FOOT, bind[J_R_FOOT].into());
            }
        }
        rest.shoes = [left.checked(J_L_FOOT).ok()?, right.checked(J_R_FOOT).ok()?];
        Some(rest)
    }

    /// A low toe pivot does not locate the front of a fitted shoe. Keep
    /// a little of the source's relative clearance when the other sole
    /// already bears weight. A heel-to-toe roll still has a low pivot.
    pub(super) fn preserve_swing(&self, pose: &mut BipPose, source: &BipPose, reference: &[[f32; 3]]) {
        let lift = ANKLES.map(|j| {
            let heel = source.pos[j].y - reference[j][1];
            let toe = source.pos[j + 1].y - reference[j + 1][1];
            heel.min(toe)
        });
        let side = usize::from(lift[1] > lift[0]);
        let clearance = 0.025 * crate::pose_pool::smoothstep(0.003, 0.028, lift[side] - lift[1 - side]);
        if clearance == 0. {
            return;
        }
        let low = |i: usize| self.shoes[i].lowest(pose, &self.bind, ANKLES[i]).0;
        let support = low(1 - side);
        let swing = low(side);
        if support > 0. {
            return;
        }
        let raise = (clearance - swing).max(0.);
        let heel = ANKLES[side];
        pose.pos[heel].y += raise;
        pose.pos[heel + 1].y += raise;
    }

    /// Solve once after pose interpolation. Keep the two source rotations
    /// relative to each other, including push-off, while tilting the shoe
    /// onto its support. Never write terrain correction into blend history.
    pub(in crate::pose_pool) fn grounded(
        &self,
        pose: &BipPose,
        origin: Vec3,
        rotation: Quat,
        scale: f32,
        ground: impl Fn(f64, f64) -> f64,
        tracks: Option<&mut Footing>,
    ) -> Result<BipPose> {
        let support: [_; 2] = std::array::from_fn(|i| self.shoes[i].lowest(pose, &self.bind, ANKLES[i]));
        // These are walking and standing clips. Keep the swing lift and
        // remove only the penetration or common gap introduced by blending.
        let low = support.map(|p| p.0);
        let swing = tracks.as_ref().map_or([0.; 2], |t| t.sampled_lift);
        let flight = tracks.as_ref().is_some_and(|t| t.flight);
        let gap = if flight {
            0.
        } else {
            (low[0] + swing[0]).min(low[1] + swing[1]).max(0.)
        };
        let forward = rotation * Vec3::Z;
        let yaw = forward.x.atan2(forward.z);
        let mut heading = [yaw; 2];
        let mut twist = [0.; 2];
        let mut lifts = [0.; 2];
        let inv = rotation.inverse();
        let mut targets = [Vec3::ZERO; 2];
        let mut tilt = [Quat::IDENTITY; 2];
        let mut drop = 0.0f32;
        let mut errors = [0.; 2];
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let ankle = pose.pos[foot];
            let world = rotation * ankle;
            let prev = tracks.as_ref().and_then(|t| t.feet[i]);
            let gait = tracks.as_ref().and_then(|t| t.step[i]);
            let lift = if flight {
                // Seat only the approaching sole. Above 25 mm use the full
                // sampled clearance, even when both shoes are in flight.
                low[i].max(0.) * crate::pose_pool::smoothstep(0.0055, 0.025, low[i])
            } else if let Some((lift, _)) = gait {
                lift
            } else if let Some(track) = tracks.as_ref().filter(|t| t.turn.is_some()) {
                // A turn step replaces the sampled swing. The other shoe
                // carries the body even if a fading walk still lifts it.
                track.lift(i)
            } else if tracks.as_ref().is_some_and(|t| t.standing) {
                // Retain relative height on a captured standing pose.
                low[i] - low[0].min(low[1])
            } else {
                (low[i] - gap).max(swing[i])
            };
            // A touchdown inside the existing contact tolerance
            // settles on the support plane before the tread reports a plant.
            let lift = if lift < 0.00015 && tracks.as_ref().is_some_and(|t| t.standing) {
                0.
            } else {
                lift
            };
            lifts[i] = lift;
            let free = ((lift - 0.00015) / 0.025).clamp(0., 1.).sqrt();
            let release = tracks.as_ref().map_or(0., |t| t.dt * free);
            let planned = yaw + gait.map_or(0., |s| s.1);
            let lateral = pose.dq[foot] * Vec3::X;
            twist[i] = (-lateral.z).atan2(lateral.x) - gait.map_or(0., |s| s.1);
            let turn = prev.map_or(0., |t| {
                let a = yaw_delta(t.heading + t.twist, planned + twist[i]);
                a - a.clamp(-release * 7., release * 7.)
            });
            heading[i] = planned + turn;
            let pivot = Quat::from_rotation_y(turn);
            let orientation = rotation * pivot * pose.dq[foot];
            let (floor, normal) = self.shoes[i].surface(origin, world, orientation, scale, &ground);
            tilt[i] = Quat::from_rotation_arc(Vec3::Y, inv * normal) * pivot;
            // After the tilt, the old vertical distances are distances
            // along the surface normal. Move vertically to avoid skating.
            let height = if tracks.is_some() {
                ankle.y - low[i] + lift
            } else {
                ankle.y - low[i].min(gap)
            };
            let shift = floor + height / normal.y - world.y;
            targets[i] = ankle + (inv * Vec3::Y) * shift;
            if let Some(prev) = prev {
                let shoe = &self.shoes[i];
                let (point, toe_weight) = shoe.points[support[i].1];
                let now = Tread {
                    point,
                    toe_weight,
                    ..prev
                };
                let old_at = prev.previous(&self.bind, foot, scale);
                let new_at = now.previous(&self.bind, foot, scale);
                // On a flat sole many points carry weight. When one lifts,
                // roll around the edge still touching in both frames.
                let shared = (new_at - old_at).dot(normal).abs() < 0.00005;
                let (anchor, at) = if shared { (now, new_at) } else { (prev, old_at) };
                let offset = anchor.local(pose, &self.bind, foot) - ankle;
                let predicted = rotation * (targets[i] + tilt[i] * offset);
                let delta = ((prev.origin - origin) + at) / scale - predicted;
                // Preserve roll by moving the target in the support plane.
                // A curb or a different plane gets a fresh touchdown.
                let correction = delta - normal * normal.dot(delta);
                // An untracked, airborne shoe has already left its anchor.
                // For procedural steps ease back into the source arc over the swing.
                let untracked =
                    gait.is_none() && tracks.as_ref().is_none_or(|t| t.turn.is_none()) && lift >= 0.024;
                let maximum = release * (2.7 + tracks.as_ref().map_or(0., |t| t.speed) * 3.);
                let tangent = correction - correction.clamp_length_max(maximum);
                if !untracked && tangent.length_squared() > 1.0e-12 {
                    // A discontinuity in position must not pull a foot past
                    // the combined reach of thigh and shin. Reserve one shoe
                    // length of vertical clearance for the lowered hip.
                    let reach = self.offset[foot - 1].length() + self.offset[foot].length();
                    let clearance = shoe.max.z - shoe.min.z;
                    let radial = pose.pos[foot - 2] - targets[i];
                    let room =
                        (reach * reach - clearance * clearance).max(0.).sqrt() - radial.x.hypot(radial.z);
                    let slide = tangent.clamp_length_max(room.max(0.));
                    let (next, up) = shoe.surface(origin, world + slide, orientation, scale, &ground);
                    if (next - floor - slide.y).abs() < 0.001 && normal.dot(up) > 0.99999 {
                        errors[i] = slide.length();
                        targets[i] += inv * slide;
                    }
                }
            }
            let hip = foot - 2;
            let limit = self.vertical_limit(hip, pose.pos[hip] - targets[i])?;
            // A straight leg amplifies a tiny change in reach into a jump at the knee.
            // Round the transition between supporting legs, without stretching either.
            let blend = if tracks.is_some() {
                (0.032 - (drop - limit).abs()).max(0.)
            } else {
                0.
            };
            drop = drop.min(limit) - blend * blend / (4. * 0.032);
        }
        let mut result = pose.clone();
        for p in &mut result.pos {
            p.y += drop;
        }
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let hip = foot - 2;
            let pole = if tracks.is_some() {
                pose.dq[foot] * Vec3::X * if i == 0 { 0.11 } else { -0.11 } + Vec3::Z
            } else {
                Self::knee_pole(pose, hip)?
            };
            self.solve(&mut result, hip, targets[i], pole)?;
            let toe = foot + 1;
            result.pos[toe] = targets[i] + tilt[i] * (pose.pos[toe] - pose.pos[foot]);
            for joint in [foot, toe] {
                result.dq[joint] = (tilt[i] * pose.dq[joint]).normalize();
            }
        }
        if let Some(tracks) = tracks {
            for (i, foot) in ANKLES.into_iter().enumerate() {
                let lift = lifts[i];
                tracks.feet[i] =
                    (lift < 0.024 || tracks.step[i].is_some() || tracks.turn.is_some()).then(|| {
                        let (point, toe_weight) = self.shoes[i].points[support[i].1];
                        let mut next = Tread {
                            heading: heading[i],
                            twist: twist[i],
                            point,
                            toe_weight,
                            origin,
                            pivot: [foot, foot + 1].map(|j| rotation * result.pos[j] * scale),
                            rotation: [foot, foot + 1].map(|j| rotation * result.dq[j]),
                            error: errors[i],
                            planted: None,
                        };
                        if lift < 0.00015 {
                            let mut at = origin + next.previous(&self.bind, foot, scale);
                            if let Some(prev) = tracks.feet[i] && let Some(start) = prev.planted {
                                // Follow the same point before and after the roll. Moving
                                // pressure from heel to toe is distinct from sole slip.
                                let old = prev.previous(&self.bind, foot, scale);
                                let new = Tread { point: prev.point, toe_weight: prev.toe_weight, ..next }
                                    .previous(&self.bind, foot, scale);
                                let delta = (origin - prev.origin) + (new - old);
                                at.x = start.x + delta.x;
                                at.z = start.z + delta.z;
                            }
                            next.planted = Some(at);
                        }
                        next
                    });
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
pub(in crate::pose_pool) fn shoe_fixture(bind: &[[f32; 3]]) -> Vec<AgentVertex> {
    let mut vertices = Vec::new();
    for ankle in ANKLES {
        for x in [-0.05, 0.05] {
            // Heel, ball and toe on the reference shoe's contact plane.
            for (z, toe) in [(-0.073, 0), (bind[ankle + 1][2], 128), (0.205, 255)] {
                vertices.push(AgentVertex {
                    pos: [bind[ankle][0] + x, 0., z],
                    joints: [ankle as u8, ankle as u8 + 1, 0, 0],
                    weights: [255 - toe, toe, 0, 0],
                    tag: crate::tag_with_role(0, 0, crate::M_ROLE_GEAR),
                    ..Default::default()
                });
            }
        }
    }
    vertices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_swinging_tip_clears_the_measured_floor_without_lifting_its_support() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let rest = ActorRest::with_footwear(&bind, &shoe_fixture(&bind)).unwrap();
        let mut source = BipPose::bind(&bind);
        let mut mapped = source.clone();
        for joint in [J_L_FOOT, J_L_FOOT + 1] {
            source.pos[joint].y += 0.020;
            mapped.pos[joint].y -= 0.008;
        }
        rest.preserve_swing(&mut mapped, &source, &bind);
        let pose = rest.grounded(
            &mapped, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., None,
        ).unwrap();
        assert!(rest.shoes[0].lowest(&pose, &bind, J_L_FOOT).0 > 0.015);
        assert!(rest.shoes[1].lowest(&pose, &bind, J_R_FOOT).0.abs() < 0.00001);
        // The raised heel still has a planted toe during a roll.
        source.pos[J_L_FOOT + 1].y = bind[J_L_FOOT + 1][1];
        let mut rolling = BipPose::bind(&bind);
        let old = rolling.pos;
        rest.preserve_swing(&mut rolling, &source, &bind);
        assert_eq!(rolling.pos, old);
    }

    #[test]
    fn a_running_tread_keeps_flight_and_anchors_only_the_landing_shoe() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let rest = ActorRest::with_footwear(&bind, &shoe_fixture(&bind)).unwrap();
        let mut track = Footing::default();
        let mut previous = None;
        for (i, lift) in [0.075, 0.031, 0.004, -0.003, 0.002, 0.034].into_iter().enumerate() {
            let mut pose = BipPose::bind(&bind);
            let origin = Vec3::Z * (i as f32 * 0.060);
            for (j, y) in [(J_L_FOOT, lift), (J_R_FOOT, 0.081)] {
                pose.pos[j].y += y;
                pose.pos[j + 1].y += y;
            }
            track.turn(0., 1. / 60., false);
            track.sampled_run(3.6);
            let result = rest.grounded(
                &pose, origin, Quat::IDENTITY, 1., |_, _| 0., Some(&mut track),
            ).unwrap();
            let gap = |side: usize| rest.shoes[side].lowest(&result, &bind, ANKLES[side]).0;
            assert!((gap(1) - 0.081).abs() < 0.00001);
            assert!((gap(0) - if lift < 0.0055 { 0. } else { lift }).abs() < 0.00001);
            let [left, right] = track.planted(&bind, 1.);
            assert!(right.is_none());
            assert_eq!(left.is_some(), lift < 0.0055);
            let point = left.map(|_| {
                let heel = rest.shoes[0].points[0].0;
                origin + result.pos[J_L_FOOT]
                    + result.dq[J_L_FOOT] * (heel - Vec3::from(bind[J_L_FOOT]))
            });
            if let (Some(a), Some(b)) = (previous, point) {
                assert!(b.distance(a) < 0.00001);
            }
            previous = point;
            for j in 9..J_L_FOOT - 2 {
                assert_eq!(result.dq[j], pose.dq[j]);
            }
        }
    }

    #[test]
    fn a_low_swing_releases_the_moving_shoe_without_lifting_its_support() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut pose = BipPose::bind(&bind);
        let mut track = Footing::default();
        let dt = 1. / 60.;
        track.turn(0., dt, false);
        track.sampled_walk(&pose, 1.28);
        assert_eq!(track.sampled_lift, [0.; 2]);
        // Seen in a fitted captured walk. The swinging sole grazed the
        // floor for 10 frames even as the ankle travelled forward.
        for _ in 0..10 {
            pose.pos[ANKLES[0]].z += 0.034;
            pose.pos[ANKLES[1]].z -= 0.021;
            track.turn(0., dt, false);
            track.sampled_walk(&pose, 1.28);
            assert!(track.sampled_lift[0] >= 0.024);
            assert_eq!(track.sampled_lift[1], 0.);
        }
        track.turn(0., dt, false);
        track.sampled_walk(&pose, 0.);
        assert_eq!(track.sampled_lift, [0.; 2]);
        pose.pos[ANKLES[1]].z += 0.3;
        track.turn(0., dt, false);
        track.sampled_walk(&pose, 1.28);
        assert_eq!(track.sampled_lift, [0.; 2], "resumed on a stale step");
    }

    #[test]
    fn measured_shoes_retain_mixed_and_repeated_toe_lanes() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut vertices = Vec::new();
        for ankle in ANKLES {
            let foot = ankle as u8;
            for (pos, role, joints, weights) in [
                ([0., 0., -0.08], M_ROLE_CLOTH, [foot, 0, 0, 0], [255, 0, 0, 0]),
                ([0.1, 0., 0.18], crate::M_ROLE_GEAR, [0, foot + 1, foot, foot + 1], [0, 85, 100, 70]),
                ([0., -1., 0.], crate::M_ROLE_GEAR, [foot, 2, 0, 0], [254, 1, 0, 0]),
                ([0., -1., 0.], crate::M_ROLE_HAIR, [foot, 0, 0, 0], [255, 0, 0, 0]),
            ] {
                vertices.push(AgentVertex { pos, joints, weights, tag: crate::tag_with_role(0, 0, role), ..Default::default() });
            }
        }
        let rest = ActorRest::with_footwear(&bind, &vertices).unwrap();
        for (ankle, shoe) in ANKLES.into_iter().zip(rest.shoes) {
            let expected = [(Vec3::new(0., 0., -0.08), 0.), (Vec3::new(0.1, 0., 0.18), 155. / 255.)];
            assert_eq!(shoe.points, expected);
            assert_eq!(Shoe::measured(&vertices, ankle, bind[ankle].into()).unwrap().points, expected);
        }
    }

    #[test]
    fn live_walk_keeps_the_rubber_sole_on_the_floor() {
        use crate::npc_live_motion::{LiveMotionInput, LiveMotionState, MotionProfile, step_profiled_pose};
        use crate::pose_pool::sample_agent_base_pose;
        let mut lib = crate::library::Library::default();
        crate::humans::bake(&mut lib, false);
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        lib.meshes.push(crate::GpuMesh { pad: [0, 55, 0], ..Default::default() });
        let bind = &lib.meta.motion.group_bind[0];
        let vertices = shoe_fixture(bind);
        let rest = ActorRest::with_footwear(bind, &vertices).unwrap();
        let outsole: Vec<_> = vertices.iter()
            .filter(|v| v.pos[1] < 0.15 && v.joints[0] >= 49)
            .collect();
        assert!(outsole.iter().any(|v| crate::vertex_role(v.tag) == crate::M_ROLE_GEAR));
        let scale = 0.94;
        for (speed, grade) in [(1.32, 0.), (1.32, 0.13), (1.95, 0.)] {
            let floor = |_: f64, z: f64| grade * z;
            let mut track = Footing::default();
            let mut motion = LiveMotionState::new(42);
            let mut previous = Vec3::ZERO;
            let mut eye = (f32::INFINITY, f32::NEG_INFINITY);
            let mut lifted = [false; 2];
            for frame in 0..120 {
                let time = frame as f32 / 60.;
                let origin = Vec3::new(0., speed * time * grade as f32, speed * time);
                let mut agent = crate::GpuAgent {
                    rot: Quat::IDENTITY.to_array(), scale, speed, clip: crate::CLIP_IDLE,
                    anim: (time * crate::gait::cadence(speed.into(), 1.75) as f32 * 0.5).fract(),
                    ..Default::default()
                };
                agent.anim = track.cadence(&agent, bind, origin - previous);
                let base = sample_agent_base_pose(&lib, &agent, bind).unwrap();
                let input = LiveMotionInput {
                    citizen_key: 42, speed, scale, time: time.into(), world_pos: origin, gait_phase: agent.anim,
                    ..Default::default()
                };
                let (mut pose, _, _) = step_profiled_pose(
                    &mut motion, &base, bind, &input, floor, MotionProfile::Standard, true,
                );
                for joint in [49, 50, 53, 54] {
                    pose.pos[joint] = base.pos[joint];
                    pose.dq[joint] = base.dq[joint];
                }
                track.turn(0., input.dt, false);
                track.stride(&mut pose, &agent, 0., 0., origin - previous, input.dt);
                previous = origin;
                Footing::preserve_levers(&mut pose, bind);
                let solved = rest.grounded(&pose, origin, Quat::IDENTITY, scale, floor, Some(&mut track)).unwrap();
                assert!(crate::npc_live_motion::max_bone_length_drift_mm(&solved, bind) < 1.);
                motion.finish_tread(&solved, bind, track.planted(bind, scale), floor, frame == 0);
                let telemetry = motion.last_telemetry();
                assert!(telemetry.l_contact || telemetry.r_contact);
                assert!(telemetry.ground_err_cm < 0.1);
                assert!(telemetry.max_joint_vel_deg_s < crate::npc_live_motion::MAX_JOINT_VEL_DEG_S_GATE);
                let mut rows = Vec::new();
                solved.write_skin_rows(bind, &mut rows);
                let mut gaps = [f32::INFINITY; 2];
                for v in &outsole {
                    let mut p = Vec3::ZERO;
                    for (joint, weight) in v.joints.into_iter().zip(v.weights) {
                        if weight == 0 { continue; }
                        let row = &rows[3 * usize::from(joint)..];
                        let q = Vec3::from_array(std::array::from_fn(|i| {
                            glam::Vec4::from(row[i]).dot(Vec3::from(v.pos).extend(1.))
                        }));
                        p += q * (f32::from(weight) / 255.);
                    }
                    let side = usize::from(v.joints[0] >= 53);
                    let world = origin + scale * p;
                    gaps[side] = gaps[side].min(world.y - floor(world.x.into(), world.z.into()) as f32);
                }
                assert!(gaps[0].min(gaps[1]).abs() < 0.001, "frame {frame}: {gaps:?}");
                for i in 0..2 {
                    lifted[i] |= gaps[i] > 0.035;
                }
                let y = solved.pos[crate::pose_pool::J_HEAD].y;
                eye = (eye.0.min(y), eye.1.max(y));
            }
            assert!(lifted[0] && lifted[1]);
            if grade == 0. {
                let limit = if speed == 1.32 { 0.06 } else { 0.08 };
                assert!(eye.1 - eye.0 < limit);
            }
        }
    }


    fn step_fixture() -> (ActorRest, BipPose) {
        let mut library = crate::library::Library::default();
        crate::humans::bake(&mut library, false);
        let bind: [[f32; 3]; 55] = library.meta.motion.group_bind[0].as_slice().try_into().unwrap();
        let mut rest = ActorRest::from_metres(bind, bind).unwrap();
        let pose = BipPose::bind(&bind);
        for (shoe, foot) in rest.shoes.iter_mut().zip(ANKLES) {
            shoe.min = Vec3::new(-0.06, -bind[foot][1], -0.09);
            shoe.max = Vec3::new(0.06, 0.02, 0.18);
            shoe.points = vec![(Vec3::new(bind[foot][0], 0., 0.15), 0.90)];
        }
        (rest, pose)
    }

    #[test]
    fn starting_on_a_grade_keeps_the_first_step_within_reach() {
        use crate::npc_live_motion::MAX_JOINT_VEL_DEG_S_GATE;
        use crate::pose_pool::{J_PELVIS, JOINT_PARENT, sample_agent_base_pose};
        let mut lib = crate::library::Library::default();
        crate::humans::bake(&mut lib, false);
        lib.models.push(crate::GpuModel { class: crate::CLASS_PERSON, ..Default::default() });
        lib.meshes.push(crate::GpuMesh { pad: [0, 55, 0], ..Default::default() });
        let bind = &lib.meta.motion.group_bind[0];
        let vertices = shoe_fixture(bind);
        let rest = ActorRest::with_footwear(bind, &vertices).unwrap();
        for hz in [24, 60, 120] {
            let dt = 1. / hz as f32;
            for grade in [-0.13, 0., 0.13] {
                let floor = |_: f64, z: f64| grade * z;
                for mut phase in [0., 0.25, 0.5, 0.75] {
                    let mut feet = Footing::default();
                    let mut root = Vec3::ZERO;
                    let mut prev: Option<BipPose> = None;
                    for frame in 0..2 * hz {
                        let time = frame as f32 * dt;
                        let speed = 1.28 * crate::pose_pool::smoothstep(0.2, 0.78, time);
                        let travel = Vec3::new(0., grade as f32, 1.) * (speed * dt);
                        root += travel;
                        if speed > 0. {
                            phase += crate::gait::cadence(speed.into(), 1.75) as f32 * 0.5 * dt;
                        }
                        let mut agent = crate::GpuAgent {
                            rot: Quat::IDENTITY.to_array(), scale: 1., speed, clip: crate::CLIP_IDLE,
                            anim: phase.fract(), clip_phase: time / 3.8, ..Default::default()
                        };
                        agent.anim = feet.cadence(&agent, bind, travel);
                        let mut pose = sample_agent_base_pose(&lib, &agent, bind).unwrap();
                        feet.turn(0., dt, speed < 0.05);
                        feet.stride(&mut pose, &agent, 0., 0., travel, dt);
                        Footing::preserve_levers(&mut pose, bind);
                        let solved = rest.grounded(&pose, root, Quat::IDENTITY, 1., floor, Some(&mut feet)).unwrap();
                        let planted = feet.planted(bind, 1.);
                        assert!(planted.iter().any(Option::is_some));
                        for (_, point) in planted.into_iter().flatten() {
                            assert!((point.y - floor(point.x.into(), point.z.into()) as f32).abs() < 0.001);
                        }
                        if let Some(old) = prev {
                            let rise = (solved.pos[J_PELVIS].y - old.pos[J_PELVIS].y).abs();
                            assert!(rise < 1.25 * dt, "{hz} Hz, grade {grade}, frame {frame}: {rise} m");
                            for j in J_L_FOOT - 2..=J_R_FOOT + 1 {
                                let local = |p: &BipPose| p.dq[JOINT_PARENT[j].unwrap()].inverse() * p.dq[j];
                                let rate = local(&old).angle_between(local(&solved)).to_degrees() / dt;
                                assert!(rate < MAX_JOINT_VEL_DEG_S_GATE, "{hz} Hz, grade {grade}, frame {frame}: {rate} deg/s");
                            }
                        }
                        prev = Some(solved);
                    }
                }
            }
        }
    }

    #[test]
    fn standing_weight_transfer_does_not_accumulate_pelvis_roll() {
        use crate::npc_live_motion::{LiveMotionInput, LiveMotionState, MotionProfile, step_profiled_pose};
        use crate::pose_pool::{J_PELVIS, posture};
        let (rest, base) = step_fixture();
        let bind = &rest.bind;
        let floor = |_: f64, _: f64| 0.;
        for hz in [30, 60, 120, 240] {
            let mut state = LiveMotionState::new(7);
            let mut feet = Footing::default();
            let mut input = LiveMotionInput { citizen_key: 7, dt: 1. / hz as f32, ..Default::default() };
            for frame in 0..hz {
                input.time = f64::from(frame) / f64::from(hz);
                let shift = posture::support(input.time, input.citizen_key);
                let (pose, _, _) = step_profiled_pose(
                    &mut state, &base, bind, &input, floor, MotionProfile::RestingPortrait(shift), true,
                );
                let loaded = posture::transfer(&pose, shift);
                let solved = rest.grounded(&loaded, Vec3::ZERO, Quat::IDENTITY, 1., floor, Some(&mut feet)).unwrap();
                let roll = solved.dq[J_PELVIS].angle_between(base.dq[J_PELVIS]);
                assert!(roll < 0.12, "{hz} Hz frame {frame}: pelvis roll {roll} rad");
                state.finish_tread(&solved, bind, feet.planted(bind, 1.), floor, frame == 0);
            }
        }
    }

    #[test]
    fn shared_bind_turn_releases_a_foot_only_for_a_heading_change() {
        let (rest, pose) = step_fixture();
        let floor = |_: f64, z: f64| z * 0.13;
        for hz in [30., 120.] {
            let mut track = Footing::default();
            let mut lifted = [false; 2];
            let mut last = [None; 2];
            for frame in 0..(3. * hz) as usize {
                let time = frame as f32 / hz;
                let rot = Quat::from_rotation_y(2.7 + 2.6 * (time - 0.5).clamp(0., 1.2));
                let forward = rot * Vec3::Z;
                let yaw = forward.x.atan2(forward.z);
                // A queue stop can leave the planted tread behind the idle target.
                if frame == 1 {
                    track.feet[0].as_mut().unwrap().error = 0.1;
                    assert!(!track.turning(yaw));
                }
                track.shared_bind_turn(yaw, 1. / hz, true);
                rest.grounded(&pose, Vec3::ZERO, rot, 1., floor, Some(&mut track)).unwrap();
                let contacts = track.planted(&rest.bind, 1.);
                assert!(contacts.iter().any(Option::is_some));
                for (i, contact) in contacts.into_iter().enumerate() {
                    if let Some((_, point)) = contact {
                        assert!((point.y - 0.13 * point.z).abs() < 0.0001);
                        if let Some(old) = last[i] {
                            assert!(point.distance(old) < 0.0001);
                        }
                        last[i] = Some(point);
                    } else {
                        last[i] = None;
                        lifted[i] = true;
                    }
                }
                if time < 0.5 || time > 2.8 {
                    assert!(contacts.iter().all(Option::is_some));
                }
            }
            assert_eq!(lifted, [true, true]);
        }
    }

    #[test]
    fn portrait_turn_in_place_steps_across_wrap_without_sliding_either_sole() {
        let (rest, pose) = step_fixture();
        let bind = rest.bind;
        for hz in [30., 120.] {
            let mut track = Footing::default();
            let mut lifted = [false; 2];
            let mut last = [None; 2];
            for frame in 0..(3. * hz) as usize {
                let t = frame as f32 / hz;
                let rot = Quat::from_rotation_y(2.7 + 1.8 * t.min(2.));
                let fwd = rot * Vec3::Z;
                track.turn(fwd.x.atan2(fwd.z), 1. / hz, true);
                let solved = rest
                    .grounded(&pose, Vec3::ZERO, rot, 1., |_, _| 0., Some(&mut track))
                    .unwrap();
                for (i, foot) in ANKLES.into_iter().enumerate() {
                    let (point, toe_weight) = rest.shoes[i].points[0];
                    let p = |j: usize| solved.pos[j] + solved.dq[j] * (point - Vec3::from(bind[j]));
                    let at = rot * p(foot).lerp(p(foot + 1), toe_weight);
                    assert!(at.y >= -1.0e-5);
                    lifted[i] |= at.y > 0.02;
                    if at.y <= 1.0e-5 {
                        if let Some(prev) = last[i] {
                            assert!(at.distance(prev) < 0.0001);
                        }
                        last[i] = Some(at);
                    } else {
                        last[i] = None;
                    }
                }
                assert!(last.iter().any(Option::is_some));
            }
            assert_eq!(lifted, [true, true]);
            assert!(last.iter().all(Option::is_some));
        }
    }

    #[test]
    fn portrait_tread_follows_the_bank_and_releases_in_swing_or_at_a_step() {
        let (rest, pose) = step_fixture();
        let bind = rest.bind;
        let mut feet = Footing::default();
        let slope = |x: f64, _: f64| x * 0.15;
        let first = rest
            .grounded(&pose, Vec3::ZERO, Quat::IDENTITY, 1., slope, Some(&mut feet))
            .unwrap();
        let prev = feet.feet[0].unwrap();
        let foot = J_L_FOOT;
        let mut roll = pose.clone();
        roll.rotate_subtree(foot, Quat::from_rotation_x(0.12));
        let origin = Vec3::new(0.012, 0.0018, 0.025);
        let next = rest
            .grounded(&roll, origin, Quat::IDENTITY, 1., slope, Some(&mut feet))
            .unwrap();
        let point = |pose: &BipPose| prev.local(pose, &bind, foot);
        assert!(point(&first).distance(point(&next) + origin) < 0.0001);
        assert!(first.dq[foot].angle_between(next.dq[foot]) > 0.1);
        let mut swing = pose.clone();
        for j in [foot, foot + 1] {
            swing.pos[j].y += 0.065;
        }
        let mut planted = feet;
        let raised = rest
            .grounded(&swing, origin, Quat::IDENTITY, 1., slope, Some(&mut feet))
            .unwrap();
        assert!(feet.feet[0].is_none());
        assert!((raised.pos[foot].z - swing.pos[foot].z).abs() < 1e-5);
        // The unpinned front corners move onto the step. The old contact
        // would move them off it, so the measured step must take priority.
        let edge = f64::from(pose.pos[foot].z + rest.shoes[0].max.z + 0.012);
        let curb = |_: f64, z: f64| if z > edge { 0.14 } else { 0. };
        let step = rest
            .grounded(&pose, origin, Quat::IDENTITY, 1., curb, Some(&mut planted))
            .unwrap();
        assert!((step.pos[foot].z - pose.pos[foot].z).abs() < 1e-5);
        assert!(point(&step).y + origin.y > 0.13);
    }

    #[test]
    fn metahuman_fit_keeps_both_soles_on_a_bank_without_moving_the_swing_foot_sideways() {
        let mut library = crate::library::Library::default();
        crate::humans::bake(&mut library, false);
        let bind: [[f32; 3]; 55] = library.meta.motion.group_bind[0].as_slice().try_into().unwrap();
        let mut rest = ActorRest::from_metres(bind, bind).unwrap();
        let mut pose = BipPose::bind(&bind);
        let mut mesh = Vec::new();
        for (i, foot) in ANKLES.into_iter().enumerate() {
            for x in [-0.05, 0.05] {
                for (z, w) in [(-0.07, 0), (0.13, 128), (0.23, 255)] {
                    mesh.push(AgentVertex {
                        pos: [bind[foot][0] + x, 0., z],
                        joints: [foot as u8, foot as u8 + 1, 0, 0],
                        weights: [255 - w, w, 0, 0],
                        tag: crate::tag_with_role(0, 0, M_ROLE_CLOTH),
                        ..Default::default()
                    });
                }
            }
            rest.shoes[i] = Shoe::measured(&mesh, foot, pose.pos[foot]).unwrap();
        }
        let rot = Quat::from_rotation_y(0.8) * Quat::from_rotation_z(0.04);
        let origin = Vec3::new(-2300., 5., 3400.);
        let scale = 1.12;
        let surface = |x, z| 5. + 0.17 * (x + 2300.) - 0.09 * (z - 3400.);
        for swing in [0., 0.04] {
            for joint in [J_R_FOOT, J_R_FOOT + 1] {
                pose.pos[joint].y = bind[joint][1] + swing;
            }
            let result = rest.grounded(&pose, origin, rot, scale, surface, None).unwrap();
            let up = Vec3::new(-0.17, 1., 0.09).normalize();
            for foot in ANKLES {
                let shift = rot * (result.pos[foot] - pose.pos[foot]);
                assert!(shift.x.hypot(shift.z) < 1.0e-5);
                let expected = if foot == J_R_FOOT { swing } else { 0. };
                for joint in [foot, foot + 1] {
                    let ground = result.pos[joint] - result.dq[joint] * Vec3::Y * bind[joint][1];
                    assert!(((rot * ground).dot(up) - expected).abs() < 1.0e-5);
                }
            }
        }
        let stepped = rest
            .grounded(
                &pose,
                Vec3::ZERO,
                Quat::IDENTITY,
                1.,
                |_, z| {
                    if z > 0.1 { 0.16 } else { 0. }
                },
                None,
            )
            .unwrap();
        let left = J_L_FOOT;
        assert!((stepped.pos[left].y - bind[left][1] - 0.16).abs() < 1.0e-5);
        assert!((stepped.dq[left] * Vec3::Y).distance(Vec3::Y) < 1.0e-5);
    }
}
