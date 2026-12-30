// SPDX-License-Identifier: Apache-2.0
//! Planted and rolling contact for measured shoes. The toe has
//! its own skin rows, so ankle height alone does not locate the tread.
//!
//! Measured walking path from the frozen f905eb36ac7a contact solver.
//! Preserve the order of the source vertices and the scalar projections:
//! the first minimum identifies the material point held during a roll.
//! The ordinary sole cache is still used by the other motion paths.

use super::{ActorRest, AgentVertex, BipPose, M_ROLE_CLOTH};
use crate::M_ROLE_GEAR;
use crate::pose_pool::{J_L_FOOT, J_R_FOOT};
use anyhow::{Context, Result, ensure};
use glam::{Quat, Vec3};

const ANKLES: [usize; 2] = [J_L_FOOT, J_R_FOOT];
const TURN_THRESHOLD: f32 = 0.18;
// Finish blending out of the planted stance before the first full step.
const RESTART_S: f32 = 0.15;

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
    // Carry the slope patch through the first push-off, even if the
    // root has already accelerated out of the walking blend.
    patch: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::pose_pool) struct Footing {
    feet: [Option<Tread>; 2],
    // In flight this is a record of the moving shoe, never a ground lock.
    released: [Option<Tread>; 2],
    restart: f32,
    turn: Option<(usize, f32)>,
    sampled_z: Option<[f32; 2]>,
    sampled_lift: [f32; 2],
    last_lift: [f32; 2],
    // Untilted foot and toe rotations from the previous sampled clip.
    sole_pose: Option<[[Quat; 2]; 2]>,
    standing: bool,
    dt: f32,
    speed: f32,
    previous_speed: f32,
    knee_flex: [Option<f32>; 2],
    pose_speed: f32,
    braking: bool,
}

fn yaw_delta(a: f32, b: f32) -> f32 {
    let d = a - b;
    d.sin().atan2(d.cos())
}

// Use the same ten-micrometre contact band as the measured tread
// audit. A heel that is already clear cannot carry the next pivot.
fn patch_contact(winner: usize, correction: f32, previous: Option<(usize, f32)>, scale: f32) -> usize {
    previous.filter(|&(_, old)| (correction - old) * scale <= 0.00001)
        .map_or(winner, |(index, _)| index)
}

fn pivot_residual(heading: f32, desired: f32, free_s: f32) -> f32 {
    let a = yaw_delta(heading, desired);
    a - a.clamp(-free_s * 7., free_s * 7.)
}

impl Footing {
    // A collision arrests the root immediately. Let only the sampled pose
    // finish its stride through the low-speed blend, using the controller's
    // own timing for an ordinary stop. Explicit idle or a new clip cancels it.
    pub(in crate::pose_pool) fn gait_sample(&mut self, mut gait: crate::GpuAgent, dt: f32) -> crate::GpuAgent {
        if gait.clip != crate::CLIP_IDLE || gait.steer <= 1. {
            self.pose_speed = 0.;
            self.braking = false;
            return gait;
        }
        let interrupted = self.pose_speed > 0.15 && self.pose_speed - gait.speed > 4. * dt;
        let speed = if self.braking || interrupted {
            gait.speed.max(self.pose_speed - 2.35 * dt)
        } else {
            gait.speed
        };
        self.braking = speed > gait.speed;
        self.pose_speed = speed.min(0.55);
        gait.speed = speed;
        // The controller already eases into the first stride. Capping its
        // blend during braking avoids damping that acceleration a second
        // time and then forcing the knee to catch up at toe-off.
        let limit = crate::pose_pool::smoothstep(0.04, 0.55, speed);
        gait.steer = gait.steer.min(1. + limit);
        gait
    }

    // A shoe can skim the floor in a captured walk. Toe height alone
    // cannot tell a low swing from a plant. Use the measured motion in
    // the pelvis frame so the forward shoe cannot tow the hips backwards.
    pub(in crate::pose_pool) fn sampled_walk(&mut self, pose: &BipPose, speed: f32, measured: bool) {
        let last_lift = std::mem::take(&mut self.sampled_lift);
        if self.turn.is_some() || speed <= 0.15 {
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
            // This is an extra floor for a skimming sole, not the captured
            // arc. Avoid asking a nearly straight knee to take up all 32 mm
            // in one sample. Allow the 24 mm anchor release in a 60 Hz tick.
            // The measured swing can still rise faster and land immediately.
            let rise = 0.024 * 60. * self.dt;
            self.sampled_lift[i] = if measured {
                (0.032 * swing).min(last_lift[i] + rise)
            } else {
                0.032 * swing
            };
        }
    }

    // Turning without a walking clip needs a step. Replant the foot
    // furthest from the new heading while the other carries the weight.
    pub(in crate::pose_pool) fn turn(&mut self, yaw: f32, dt: f32, standing: bool) {
        self.dt = dt;
        self.previous_speed = std::mem::take(&mut self.speed);
        let braking = standing && !self.standing;
        self.standing = standing;
        self.restart = if standing && self.sole_pose.is_some() {
            RESTART_S
        } else {
            (self.restart - dt).max(0.)
        };
        if !standing {
            self.turn = None;
            return;
        }
        if let Some((_, phase)) = &mut self.turn {
            *phase += dt / 0.28;
            if *phase >= 1. {
                self.turn = None;
            }
        }
        if braking && let Some(side) = self.released.iter().position(Option::is_some) {
            // An abrupt stop may arrive mid-swing. Finish that step from
            // its last airborne position before the other leg can turn.
            self.feet[side] = self.released[side].take();
            let lift = (self.last_lift[side] / 0.034).clamp(0., 1.);
            self.turn = Some((side, lift.sqrt().asin() / std::f32::consts::PI));
        }
        if self.turn.is_none() && let [Some(a), Some(b)] = self.feet {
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

    /// A fading walk cycle can keep rolling the ankle through a full
    /// toe-off while the controller turns on the spot. Let both feet
    /// approach their calibrated resting orientation at a bounded rate.
    /// The measured contact solve alone decides which sole can move.
    pub(in crate::pose_pool) fn settle_pose(&mut self, pose: &mut BipPose, bind: &[[f32; 3]]) {
        let mut next = ANKLES.map(|j| [pose.dq[j], pose.dq[j + 1]]);
        if self.standing {
            for (i, j) in ANKLES.into_iter().enumerate() {
                let last = self.sole_pose.map_or(next[i], |last| last[i]);
                for k in 0..2 {
                    let angle = last[k].angle_between(Quat::IDENTITY);
                    let blend = (self.dt * 4. / angle.max(1e-5)).min(1.);
                    next[i][k] = last[k].slerp(Quat::IDENTITY, blend).normalize();
                    pose.dq[j + k] = next[i][k];
                }
                // The planted foot keeps its world-space pivot. Only a
                // raised shoe can make progress towards this stance.
                pose.pos[j] = Vec3::from(bind[j]);
                pose.pos[j+1] = pose.pos[j] + pose.dq[j] * (Vec3::from(bind[j+1]) - pose.pos[j]);
            }
        }
        if !self.standing && self.restart > 0. {
            let t = crate::pose_pool::smoothstep(0., RESTART_S, RESTART_S - self.restart);
            for (i, j) in ANKLES.into_iter().enumerate() {
                pose.pos[j] = Vec3::from(bind[j]).lerp(pose.pos[j], t);
                for k in 0..2 {
                    next[i][k] = Quat::IDENTITY.slerp(next[i][k], t).normalize();
                    pose.dq[j + k] = next[i][k];
                }
                pose.pos[j + 1] = pose.pos[j] + pose.dq[j] * (Vec3::from(bind[j + 1]) - Vec3::from(bind[j]));
            }
        }
        // At low speed the first step may join a clip near toe-off.
        // Limit the initial roll while the toe is still bearing weight,
        // then ease the limit out as the shoe leaves the ground.
        if !self.standing && self.speed < 1.1 && let Some(last) = self.sole_pose {
            for (i, j) in ANKLES.into_iter().enumerate() {
                if self.feet[i].is_none() { continue; }
                let roll = 5.1 + 10. * crate::pose_pool::smoothstep(0.001, 0.018, self.last_lift[i]);
                for k in 0..2 {
                    let angle = last[i][k].angle_between(next[i][k]);
                    if angle > self.dt * roll && self.dt > 0. {
                        next[i][k] = last[i][k].slerp(next[i][k], self.dt * roll / angle).normalize();
                        pose.dq[j+k] = next[i][k];
                        if k == 0 {
                            pose.pos[j+1] = pose.pos[j] + next[i][0] * (Vec3::from(bind[j+1]) - Vec3::from(bind[j]));
                        }
                    }
                }
            }
        }
        self.sole_pose = Some(next);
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
    /// Cache both measured shoes together. Never install a partial pair.
    pub(super) fn measure_contact(&mut self, mesh: &[AgentVertex]) -> Result<()> {
        let measure = |foot: usize| Shoe::measured(mesh, foot, Vec3::from(self.bind[foot]));
        let pair = [measure(J_L_FOOT)?, measure(J_R_FOOT)?];
        self.measured_shoes = Some(Box::new(pair));
        Ok(())
    }

    fn measured_pair(&self) -> Result<&[Shoe; 2]> {
        self.measured_shoes.as_deref().context("missing measured walking shoes")
    }

    /// The rich walker normally projects the full sole onto a single
    /// support plane. At a riser the shoe can span two heights. Probe the
    /// footprint interior before falling back to the actual skinned tread.
    /// This runs after leg slew and uses the same root as the render palette.
    pub(crate) fn resident_tread_gaps(
        &self,
        pose: &BipPose,
        origin: Vec3,
        rotation: Quat,
        scale: f32,
        ground: impl Fn(f64, f64) -> f64,
    ) -> [f32; 2] {
        let mut gaps = self.walking_gaps(pose, origin, rotation, scale, &ground);
        for (i, foot) in ANKLES.into_iter().enumerate() {
            // The ordinary fitted resident stores four-lane shoe blocks.
            // Its optional free-walker study cache is deliberately absent.
            let shoe = &self.shoes[i];
            let (min, max) = shoe.bounds();
            let ankle = rotation * pose.pos[foot];
            let orientation = rotation * pose.dq[foot];
            let (floor, normal) = shoe.surface(origin, ankle, orientation, scale, &ground);
            let right = (orientation * Vec3::X).with_y(0.).normalize_or(Vec3::X);
            let forward = right.cross(Vec3::Y);
            let center = (max + min) * 0.5;
            let height = |p: Vec3| {
                ground(
                    f64::from(origin.x) + f64::from(p.x * scale),
                    f64::from(origin.z) + f64::from(p.z * scale),
                ) - f64::from(origin.y)
            };
            let mixed = [min.x, center.x, max.x].into_iter().any(|x| {
                [min.z, center.z, max.z].into_iter().any(|z| {
                    let offset = right * x + forward * z;
                    let expected = (floor - normal.dot(offset) / normal.y) * scale;
                    (height(ankle + offset) - f64::from(expected)).abs() > 0.001
                })
            });
            if !mixed { continue; }
            let toe = foot + 1;
            let ankle_bind = Vec3::from(self.bind[foot]);
            let toe_bind = Vec3::from(self.bind[toe]);
            let mut lowest = f32::INFINITY;
            for (point, weight) in shoe.tread() {
                let heel = pose.pos[foot] + pose.dq[foot] * (point - ankle_bind);
                let tip = pose.pos[toe] + pose.dq[toe] * (point - toe_bind);
                let p = rotation * heel.lerp(tip, weight);
                let floor = height(p);
                if floor.is_finite() && floor.abs() <= 0.42 * f64::from(scale) {
                    lowest = lowest.min(p.y * scale - floor as f32);
                }
            }
            if lowest.is_finite() { gaps[i] = lowest; }
        }
        gaps
    }

    /// A low toe pivot does not locate the front of a fitted shoe. Keep
    /// a little of the source's relative clearance when the other sole
    /// already bears weight. A heel-to-toe roll still has a low pivot.
    pub(super) fn measured_preserve_swing(
        &self, pose: &mut BipPose, source: &BipPose, reference: &[[f32; 3]],
    ) -> Result<()> {
        let shoes = self.measured_pair()?;
        let lift = ANKLES.map(|j| {
            let heel = source.pos[j].y - reference[j][1];
            let toe = source.pos[j + 1].y - reference[j + 1][1];
            heel.min(toe)
        });
        let side = usize::from(lift[1] > lift[0]);
        let clearance = 0.025 * crate::pose_pool::smoothstep(0.003, 0.028, lift[side] - lift[1 - side]);
        if clearance == 0. {
            return Ok(());
        }
        let low = |i: usize| shoes[i].lowest(pose, &self.bind, ANKLES[i]).0;
        let support = low(1 - side);
        let swing = low(side);
        if support > 0. {
            return Ok(());
        }
        let raise = (clearance - swing).max(0.);
        let heel = ANKLES[side];
        pose.pos[heel].y += raise;
        pose.pos[heel + 1].y += raise;
        Ok(())
    }

    /// Solve once after pose interpolation. Keep the two source rotations
    /// relative to each other, including push-off, while tilting the shoe
    /// onto its support. Never write terrain correction into blend history.
    pub(in crate::pose_pool) fn measured_grounded(
        &self,
        pose: &BipPose,
        origin: Vec3,
        rotation: Quat,
        scale: f32,
        ground: impl Fn(f64, f64) -> f64,
        tracks: Option<&mut Footing>,
    ) -> Result<BipPose> {
        let shoes = self.measured_pair()?;
        let support: [_; 2] = std::array::from_fn(|i| shoes[i].lowest(pose, &self.bind, ANKLES[i]));
        // These are walking and standing clips. Keep the swing lift and
        // remove only the penetration or common gap introduced by blending.
        let low = support.map(|p| p.0);
        let swing = tracks.as_ref().map_or([0.; 2], |t| t.sampled_lift);
        let gap = (low[0] + swing[0]).min(low[1] + swing[1]).max(0.);
        let mut clearance = [(low[0] - gap).max(swing[0]), (low[1] - gap).max(swing[1])];
        if self.authored && tracks.as_ref().is_some_and(|t| t.sampled_z.is_some()) {
            // During handoff the departing toe may start its inferred lift
            // just before the other heel arrives. A walk has no flight phase.
            // Settle the nearer sole only at touchdown. Ease out of this
            // millimetre adjustment by the existing 5.5 mm landing band.
            let support = usize::from(clearance[1] < clearance[0]);
            let h = clearance[support];
            // While shuffling or braking the inferred swing may lift
            // the departing toe *before* the other heel is low enough
            // to bear weight. Delay that lift if it is still the lower
            // foot, then transfer to the heel when it comes down.
            if tracks.as_ref().is_some_and(|t| t.speed <= 0.55) {
                clearance[support] = 0.;
            } else {
                clearance[support] *= crate::pose_pool::smoothstep(0.001, 0.0055, h);
            }
            // During a slow restart the blended turn can briefly reverse
            // which ankle is leading. Do not swap feet in midair. Finish
            // lowering the airborne shoe at the standing landing rate
            // before picking up the planted one.
            // Do not postpone an intentional plant during deceleration.
            if let Some(t) = tracks.as_ref().filter(|t|
                t.speed > t.previous_speed && t.speed < 1. && !t.standing && t.turn.is_none()
            ) {
                let departing = 1 - support;
                let landing = t.last_lift[support] - 0.8 * t.dt;
                if t.last_lift[support] >= 0.024 && t.last_lift[departing] <= 0.001
                    && landing > clearance[support] && clearance[departing] > 0.010
                {
                    clearance[support] = landing;
                    clearance[departing] = 0.;
                }
            }
        }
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
        let mut contacts = support.map(|p| p.1);
        let mut patches = [false; 2];
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let ankle = pose.pos[foot];
            let world = rotation * ankle;
            // A shoe may reach release height before the ankle has caught
            // up with the clip. Keep its last airborne sample only until
            // this position error is exhausted. It has no planted point.
            let prev = tracks.as_ref().and_then(|t| {
                t.feet[i].or_else(|| t.released[i].filter(|foot| foot.error > 0.))
            });
            let settling = tracks.as_ref().is_some_and(|t| t.standing || t.sampled_z.is_none() || t.speed <= 0.55)
                || prev.is_some_and(|p| p.patch);
            let lift = if let Some(track) = tracks.as_ref().filter(|t| t.turn.is_some()) {
                // A turn step replaces the sampled swing. The other shoe
                // carries the body even if a fading walk still lifts it.
                track.lift(i)
            } else if let Some(track) = tracks.as_ref().filter(|t| t.standing) {
                // During the idle blend, turn input can leave the authored
                // swing near full height. Once the turn step has planted,
                // let the sole settle instead of replaying that swing.
                (track.last_lift[i] - 0.8 * track.dt).max(0.)
            } else if let Some(track) = tracks.as_ref().filter(|t| t.sampled_z.is_none()) {
                // When resuming halfway through a pivot, let its raised
                // shoe descend at the same rate over the first short steps.
                let landing = track.last_lift.map(|height| (height - 0.8 * track.dt).max(0.));
                if landing[1 - i] > 0. { 0. } else { clearance[i].max(landing[i]) }
            } else {
                clearance[i]
            };
            // Close to full extension even modest lift can demand a
            // large knee rotation. Spread the remaining toe-off height
            // over the next samples, keeping the support foot untouched.
            let lift = if let Some(t) = tracks.as_ref()
                && t.turn.is_none() && !t.standing && t.last_lift[i] > 0.005
                && let Some(flex) = t.knee_flex[i]
            {
                let rise = 0.48 + 1.44 * crate::pose_pool::smoothstep(20., 27., flex);
                lift.min(t.last_lift[i] + rise * t.dt)
            } else { lift };
            lifts[i] = lift;
            let free = ((lift - 0.00015) / 0.025).clamp(0., 1.).sqrt();
            let release = tracks.as_ref().map_or(0., |t| t.dt * free);
            let planned = yaw;
            let lateral = pose.dq[foot] * Vec3::X;
            twist[i] = (-lateral.z).atan2(lateral.x);
            // Releasing a translation need not finish a pivot. Respect
            // outstanding yaw without re-attaching an airborne ankle.
            let angular = prev.or_else(|| tracks.as_ref()?.released[i].filter(|t| {
                yaw_delta(t.heading, planned).abs() > release * 7.
            }));
            let turn = angular.map_or(0., |t| {
                pivot_residual(t.heading + t.twist, planned + twist[i], release)
            });
            heading[i] = planned + turn;
            let pivot = Quat::from_rotation_y(turn);
            let orientation = rotation * pivot * pose.dq[foot];
            // While pivoting, the free animation may sweep the ankle onto
            // an adjacent triangle. Estimate support under the last planted
            // shoe, then express that plane at the proposed ankle. Still
            // recheck the corrected location for a curb or a broken floor.
            let planted = prev.filter(|t| {
                // Detect a teleport from locomotion, never from the blended
                // ankle. A pivoting clip can sweep that ankle a full stride
                // while the toe is still supporting a stationary body.
                t.origin.distance_squared(origin) <= 0.45 * 0.45
                    && tracks.as_ref().is_some_and(|t| t.standing)
            }).map(|t| (t.origin - origin + t.pivot[0]) / scale)
                .unwrap_or(world);
            let (at_plant, normal) = shoes[i].surface(origin, planted, orientation, scale, &ground);
            let floor = at_plant
                - (normal.x * (world.x - planted.x) + normal.z * (world.z - planted.z)) / normal.y;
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
                let shoe = &shoes[i];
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
                let settled = prev.planted.is_some() && settling;
                let shared = !settled && (new_at - old_at).dot(normal).abs() < 0.00005;
                let (anchor, at) = if shared { (now, new_at) } else { (prev, old_at) };
                let offset = anchor.local(pose, &self.bind, foot) - ankle;
                let predicted = rotation * (targets[i] + tilt[i] * offset);
                let delta = ((prev.origin - origin) + at) / scale - predicted;
                // Preserve roll by moving the target in the support plane.
                // A curb or a different plane gets a fresh touchdown.
                let correction = if settling && lift < 0.00015 {
                    // Solve Y on the same ground plane without projecting a
                    // vertical skinning residual into horizontal shoe motion.
                    delta - Vec3::Y * (normal.dot(delta) / normal.y)
                } else {
                    delta - normal * normal.dot(delta)
                };
                // At toe-off the sampled leg can still be behind the
                // supporting toe. Ease back more slowly than the forward
                // swing. Never discard an outstanding correction just
                // because the sole has passed the release height.
                let budget = if lift >= 0.024 && correction.dot(forward) > 0. && tracks.as_ref().is_some_and(|t| t.turn.is_none()) {
                    2.7
                } else {
                    2.7 + tracks.as_ref().map_or(0., |t| t.speed) * 3.
                };
                let tangent = correction - correction.clamp_length_max(release * budget);
                if tangent.length_squared() > 1.0e-12 {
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
                    let residual = next - floor - slide.y;
                    if residual.abs() < 0.001 && normal.dot(up) > 0.99999 {
                        errors[i] = slide.length();
                        targets[i] += inv * slide;
                    } else if residual.abs() < 0.006 && normal.dot(up) > 0.999 {
                        // Adjacent pavement facets may have slightly
                        // different slopes. Respect the new height while
                        // keeping the same point on the supporting shoe.
                        errors[i] = slide.length();
                        targets[i] += inv * (slide + Vec3::Y * residual);
                    }
                }
            }
            // A stopped shoe can straddle two shallow paving planes.
            // Check the actual skin near the contact patch after rotating
            // around the planted foot. Sample six bins and the old pivot.
            // Keep the plane solve on steps and during the normal stride.
            if normal.y < 0.999999 && lift < 0.004 && settling
            {
                let shoe = &shoes[i];
                // Neighbours in one bin can lie on different triangles.
                // Also probe the old pivot until it genuinely lifts clear.
                let mut patch = [(f32::INFINITY, Vec3::ZERO, 0usize); 7];
                let planted = prev.filter(|t| t.planted.is_some());
                let ankle_bind = Vec3::from(self.bind[foot]);
                let toe_bind = Vec3::from(self.bind[foot + 1]);
                let span = shoe.max - shoe.min;
                for (index, &(p, weight)) in shoe.points.iter().enumerate() {
                    let a = pose.dq[foot] * (p - ankle_bind);
                    let b = pose.pos[foot + 1] - ankle + pose.dq[foot + 1] * (p - toe_bind);
                    let offset = a.lerp(b, weight);
                    let above = ankle.y + offset.y - low[i];
                    if above > 0.003 { continue; }
                    let q = p - ankle_bind - shoe.min;
                    let bin = (q.z * 3. / span.z).min(2.) as usize * 2
                        + usize::from(q.x > 0.5 * span.x);
                    if above < patch[bin].0 { patch[bin] = (above, offset, index); }
                    if planted.is_some_and(|t| t.point == p && t.toe_weight == weight) {
                        patch[6] = (above, offset, index);
                    }
                }
                let mut adjust = f32::NEG_INFINITY;
                let mut contact = contacts[i];
                let mut old_support = None;
                for (above, offset, index) in patch {
                    if !above.is_finite() { continue; }
                    let at = rotation * (targets[i] + tilt[i] * offset) * scale;
                    let y = ground(f64::from(origin.x) + f64::from(at.x),
                        f64::from(origin.z) + f64::from(at.z));
                    let delta = ((y - f64::from(origin.y)) as f32 - at.y) / scale
                        + lift / normal.y;
                    if !delta.is_finite() || delta.abs() > 0.006 {
                        adjust = f32::NEG_INFINITY;
                        break;
                    }
                    if index == patch[6].2 && patch[6].0.is_finite() {
                        old_support = Some((index, delta));
                    }
                    if delta > adjust {
                        adjust = delta;
                        contact = index;
                    }
                }
                if adjust.abs() <= 0.003 {
                    // A sloping patch can carry the shoe at a different
                    // material point from the local-space minimum. Keep
                    // the point that actually set the world-space height.
                    if lift < 0.00015 {
                        patches[i] = true;
                        contacts[i] = patch_contact(contact, adjust, old_support, scale);
                    }
                    targets[i] += inv * Vec3::Y * adjust;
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
            tracks.last_lift = lifts;
            for (i, foot) in ANKLES.into_iter().enumerate() {
                let thigh = result.pos[foot - 1] - result.pos[foot - 2];
                let shin = result.pos[foot] - result.pos[foot - 1];
                tracks.knee_flex[i] = Some(thigh.angle_between(shin).to_degrees());
                let lift = lifts[i];
                let (point, toe_weight) = shoes[i].points[contacts[i]];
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
                    patch: patches[i],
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
                tracks.released[i] = (lift >= 0.024 && tracks.turn.is_none()).then_some(next);
                tracks.feet[i] = (lift < 0.024 || tracks.turn.is_some()).then_some(next);
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
fn shoe_fixture(bind: &[[f32; 3]]) -> Vec<AgentVertex> {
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
    fn patch_transfers_only_after_the_old_pivot_leaves_support() {
        assert_eq!(patch_contact(90, 0., Some((81, -0.0001304)), 1.), 90);
        assert_eq!(patch_contact(90, 0., Some((81, -0.000009)), 1.), 81);
        assert_eq!(patch_contact(90, 0., Some((81, -0.000009)), 1.2), 90);
        assert_eq!(patch_contact(90, 0., None, 1.), 90);
    }

    #[test]
    fn resident_tread_samples_the_upper_step_between_heel_and_toe() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut rest = ActorRest::from_authored_metres(bind, bind).unwrap();
        let mut mesh = shoe_fixture(&bind);
        for v in &mut mesh {
            v.tag = crate::tag_with_role(0, 0, M_ROLE_CLOTH);
        }
        for (i, foot) in ANKLES.into_iter().enumerate() {
            rest.shoes[i] = super::super::contact::Shoe::measured(
                &mesh, foot, Vec3::from(bind[foot]),
            ).unwrap();
        }
        assert!(!rest.tracks_tread());
        let mut pose = BipPose::bind(&bind);
        let ground = |x: f64, z: f64| {
            if x > 0. && z > 0.05 && z < 0.18 { 0.045 } else { 0. }
        };
        let origin = Vec3::ZERO;
        let rotation = Quat::IDENTITY;
        let gaps = rest.resident_tread_gaps(&pose, origin, rotation, 1., ground);
        assert!((gaps[0] + 0.045).abs() < 1e-6 && gaps[1].abs() < 1e-6);
        pose.pos[0].y -= gaps[0];
        pose.solve_fk(&bind);
        let raised = rest.resident_tread_gaps(&pose, origin, rotation, 1., ground);
        assert!(raised[0].abs() < 1e-6);
        let flat = |_: f64, _: f64| 0.;
        assert_eq!(
            rest.resident_tread_gaps(&pose, origin, rotation, 1., flat),
            rest.walking_gaps(&pose, origin, rotation, 1., flat),
        );
    }

    #[test]
    fn swing_spends_remaining_pivot_across_frames_and_wraps() {
        let mut yaw = 0.685624;
        for _ in 0..6 {
            let next = pivot_residual(yaw, 0., 1. / 60.);
            assert!((yaw-next).abs() <= 7. / 60. + 1e-6);
            yaw = next;
        }
        assert!(yaw.abs() < 1e-6);
        assert_eq!(pivot_residual(3.13, -3.13, 1. / 60.), 0.);
    }

    #[test]
    fn measured_gait_turn_has_no_straight_walk_at_rest() {
        let mut track = Footing::default();
        let dt = 1. / 60.;
        let walk = crate::GpuAgent { clip: crate::CLIP_IDLE, steer: 2., speed: 1.30, ..Default::default() };
        assert_eq!(track.gait_sample(walk, dt), walk);
        for n in (0..=11).rev() {
            let input = crate::GpuAgent { speed: n as f32 * 0.05, ..walk };
            assert_eq!(track.gait_sample(input, dt).speed, input.speed);
        }
        for steer in [1.41, 1.90] {
            let turn = crate::GpuAgent { steer, speed: 0., ..walk };
            assert_eq!(track.gait_sample(turn, dt).steer, 1.);
        }
    }

    #[test]
    fn measured_gait_preserves_a_partial_restart() {
        let mut track = Footing::default();
        let gait = crate::GpuAgent {
            clip: crate::CLIP_IDLE, speed: 0.35, steer: 1.06, ..Default::default()
        };
        assert_eq!(track.gait_sample(gait, 1. / 60.), gait);
    }

    #[test]
    fn measured_gait_collision_brakes_only_until_idle_or_clip_change() {
        let mut track = Footing::default();
        let dt = 1. / 60.;
        let walk = crate::GpuAgent { clip: crate::CLIP_IDLE, steer: 2., speed: 1.30, ..Default::default() };
        let stop = crate::GpuAgent { speed: 0., ..walk };
        track.gait_sample(walk, dt);
        let mut last = 0.55;
        for _ in 0..18 {
            let sample = track.gait_sample(stop, dt);
            assert!(sample.speed <= last && last - sample.speed <= 2.36 * dt);
            last = sample.speed;
        }
        assert_eq!(last, 0.);
        for next in [
            crate::GpuAgent { steer: 1., ..stop },
            crate::GpuAgent { clip: crate::CLIP_TALK, ..stop },
        ] {
            track.gait_sample(walk, dt);
            assert!(track.gait_sample(stop, dt).speed > 0.);
            assert_eq!(track.gait_sample(next, dt), next);
            assert_eq!(track.gait_sample(stop, dt).speed, 0.);
        }
    }

    #[test]
    fn a_swinging_tip_clears_the_measured_floor_without_lifting_its_support() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut rest = ActorRest::from_authored_metres(bind, bind).unwrap();
        rest.measure_contact(&shoe_fixture(&bind)).unwrap();
        let mut source = BipPose::bind(&bind);
        let mut mapped = source.clone();
        for joint in [J_L_FOOT, J_L_FOOT + 1] {
            source.pos[joint].y += 0.020;
            mapped.pos[joint].y -= 0.008;
        }
        rest.measured_preserve_swing(&mut mapped, &source, &bind).unwrap();
        let pose = rest.measured_grounded(
            &mapped, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., None,
        ).unwrap();
        assert!(rest.measured_pair().unwrap()[0].lowest(&pose, &bind, J_L_FOOT).0 > 0.015);
        assert!(rest.measured_pair().unwrap()[1].lowest(&pose, &bind, J_R_FOOT).0.abs() < 0.00001);
        // The raised heel still has a planted toe during a roll.
        source.pos[J_L_FOOT + 1].y = bind[J_L_FOOT + 1][1];
        let mut rolling = BipPose::bind(&bind);
        let old = rolling.pos;
        rest.measured_preserve_swing(&mut rolling, &source, &bind).unwrap();
        assert_eq!(rolling.pos, old);
    }

    #[test]
    fn measured_stop_preserves_the_airborne_foot_before_restarting() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut rest = ActorRest::from_authored_metres(bind, bind).unwrap();
        rest.measure_contact(&shoe_fixture(&bind)).unwrap();
        let mut track = Footing::default();
        let dt = 1. / 60.;
        let mut pose = BipPose::bind(&bind);
        for j in [J_L_FOOT, J_L_FOOT + 1] {
            pose.pos[j] += Vec3::new(0., 0.032, -0.18);
        }
        track.turn(0., dt, false);
        track.settle_pose(&mut pose, &bind);
        track.sampled_walk(&pose, 1.3, true);
        let moving = rest.measured_grounded(
            &pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., Some(&mut track),
        ).unwrap();
        assert!(track.feet[0].is_none() && track.released[0].is_some());
        track.turn(0., dt, true);
        track.settle_pose(&mut pose, &bind);
        track.sampled_walk(&pose, 0., true);
        let stopped = rest.measured_grounded(
            &pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., Some(&mut track),
        ).unwrap();
        assert_eq!(track.turn.unwrap().0, 0);
        assert!(moving.pos[J_L_FOOT].distance(stopped.pos[J_L_FOOT]) < 0.06);
        assert!(moving.pos[J_R_FOOT].distance(stopped.pos[J_R_FOOT]) < 0.0001);
        track.turn(0., dt, false);
        assert!(track.restart > 0. && track.turn.is_none());
    }

    #[test]
    fn measured_turn_does_not_replay_the_fading_stride_when_the_step_finishes() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut rest = ActorRest::from_authored_metres(bind, bind).unwrap();
        rest.measure_contact(&shoe_fixture(&bind)).unwrap();
        let mut tracks = Footing::default();
        let dt = 1. / 60.;
        let mut pose = BipPose::bind(&bind);
        tracks.turn(0., dt, true);
        rest.measured_grounded(&pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., Some(&mut tracks)).unwrap();
        // A fading locomotion sample still raises the right sole at the
        // instant the other foot finishes planting after a turn.
        for j in [J_R_FOOT, J_R_FOOT + 1] { pose.pos[j].y += 0.05; }
        tracks.turn = Some((0, 0.98));
        tracks.turn(0., dt, true);
        tracks.sampled_walk(&pose, 0., true);
        let end = rest.measured_grounded(
            &pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., Some(&mut tracks),
        ).unwrap();
        assert!(tracks.last_lift.iter().all(|x| *x == 0.));
        for (i, foot) in ANKLES.into_iter().enumerate() {
            assert!(rest.measured_pair().unwrap()[i].lowest(&end, &bind, foot).0.abs() < 1e-5);
        }
        // Restarting does not drop an airborne shoe over a full step in
        // one frame. The other leg still supports the body.
        tracks.last_lift = [0., 0.034];
        tracks.turn(0., dt, false);
        let pose = BipPose::bind(&bind);
        tracks.sampled_walk(&pose, 0.06, true);
        let end = rest.measured_grounded(
            &pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., Some(&mut tracks),
        ).unwrap();
        assert!((tracks.last_lift[1] - (0.034 - 0.8 * dt)).abs() < 1e-6);
        assert!(rest.measured_pair().unwrap()[0].lowest(&end, &bind, J_L_FOOT).0.abs() < 1e-5);
    }

    #[test]
    fn a_turn_blend_cannot_swap_both_feet_mid_swing_on_restart() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut rest = ActorRest::from_authored_metres(bind, bind).unwrap();
        rest.measure_contact(&shoe_fixture(&bind)).unwrap();
        for i in 0..2 {
            let mut track = Footing::default();
            track.turn(0., 1. / 60., false);
            track.sampled_walk(&BipPose::bind(&bind), 0.58, true);
            track.sampled_lift[1 - i] = 0.024;
            track.last_lift[i] = 0.040;
            let pose = rest.measured_grounded(
                &BipPose::bind(&bind), Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., Some(&mut track),
            ).unwrap();
            let gap = |s: usize| rest.measured_pair().unwrap()[s].lowest(&pose, &bind, ANKLES[s]).0;
            assert!(gap(1 - i).abs() < 0.00001);
            assert!((gap(i) - (0.040 - 0.8 / 60.)).abs() < 0.00001);
        }
    }

    #[test]
    fn slow_transfer_keeps_the_lower_toe_down_until_the_heel_arrives() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut rest = ActorRest::from_authored_metres(bind, bind).unwrap();
        rest.measure_contact(&shoe_fixture(&bind)).unwrap();
        let mut track = Footing::default();
        for (heel, support) in [(0.034, 0), (0.022, 0), (0.008, 1), (0., 1)] {
            let mut pose = BipPose::bind(&bind);
            for j in [J_R_FOOT, J_R_FOOT + 1] { pose.pos[j].y += heel; }
            track.turn(0., 1. / 60., false);
            track.sampled_walk(&pose, 0.39, true);
            track.sampled_lift = [0.010, 0.];
            let result = rest.measured_grounded(
                &pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., Some(&mut track),
            ).unwrap();
            let gap = |i: usize| rest.measured_pair().unwrap()[i].lowest(&result, &bind, ANKLES[i]).0;
            assert!(gap(support).abs() < 0.00001);
            assert!(gap(1 - support) > 0.001);
        }
    }

    #[test]
    fn sampled_walk_keeps_support_during_the_heel_to_toe_handoff() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut rest = ActorRest::from_authored_metres(bind, bind).unwrap();
        rest.measure_contact(&shoe_fixture(&bind)).unwrap();
        let mut track = Footing::default();
        let mut previous = None;
        for (i, (heel, support)) in [(0.006, 0), (0.005, 0), (0.0016, 1), (0.001, 1)]
            .into_iter().enumerate()
        {
            let origin = Vec3::Z * (i as f32 * 1.3 / 60.);
            let mut pose = BipPose::bind(&bind);
            for j in [J_L_FOOT, J_L_FOOT + 1, J_R_FOOT, J_R_FOOT + 1] {
                pose.pos[j].z -= origin.z;
            }
            for j in [J_R_FOOT, J_R_FOOT + 1] {
                pose.pos[j].y += heel;
            }
            track.turn(0., 1. / 60., false);
            track.sampled_walk(&pose, 1.3, true);
            track.sampled_lift = [0.001, 0.];
            let result = rest.measured_grounded(
                &pose, origin, Quat::IDENTITY, 1., |_, _| 0., Some(&mut track),
            ).unwrap();
            let gap = |i: usize| rest.measured_pair().unwrap()[i].lowest(&result, &bind, ANKLES[i]).0;
            assert!(gap(support).abs() < 0.00001);
            assert!(gap(1 - support) > 0.0009);
            assert!(track.planted(&bind, 1.)[support].is_some());
            let point = origin + result.pos[ANKLES[support]];
            let knees = ANKLES.map(|j| result.dq[j - 2].inverse() * result.dq[j - 1]);
            if let Some((old_side, old_point, old_knees)) = previous {
                if old_side == support {
                    assert!(point.distance(old_point) < 0.00001);
                }
                for (a, b) in knees.into_iter().zip(old_knees) {
                    assert!(a.angle_between(b).to_degrees() * 60. < 900.);
                }
            }
            previous = Some((support, point, knees));
        }
        // An actual swing is not a touchdown, even if it is the lower foot.
        let mut pose = BipPose::bind(&bind);
        for j in [J_R_FOOT, J_R_FOOT + 1] {
            pose.pos[j].y += 0.050;
        }
        track.sampled_lift = [0.024, 0.];
        let result = rest.measured_grounded(
            &pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., Some(&mut track),
        ).unwrap();
        assert!(rest.measured_pair().unwrap()[0].lowest(&result, &bind, J_L_FOOT).0 >= 0.02399);
        assert!(track.planted(&bind, 1.)[0].is_none());
    }

    #[test]
    fn a_low_swing_releases_the_moving_shoe_without_lifting_its_support() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut pose = BipPose::bind(&bind);
        let mut track = Footing::default();
        let dt = 1. / 60.;
        track.turn(0., dt, false);
        track.sampled_walk(&pose, 1.28, true);
        assert_eq!(track.sampled_lift, [0.; 2]);
        // Seen in a fitted captured walk. The swinging sole grazed the
        // floor for 10 frames even as the ankle travelled forward.
        for _ in 0..10 {
            pose.pos[ANKLES[0]].z += 0.034;
            pose.pos[ANKLES[1]].z -= 0.021;
            track.turn(0., dt, false);
            track.sampled_walk(&pose, 1.28, true);
            assert!(track.sampled_lift[0] >= 0.024);
            assert_eq!(track.sampled_lift[1], 0.);
        }
        track.turn(0., dt, false);
        track.sampled_walk(&pose, 0., true);
        assert_eq!(track.sampled_lift, [0.; 2]);
        pose.pos[ANKLES[1]].z += 0.3;
        track.turn(0., dt, false);
        track.sampled_walk(&pose, 1.28, true);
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
        let mut rest = ActorRest::from_authored_metres(bind, bind).unwrap();
        rest.measure_contact(&vertices).unwrap();
        for (ankle, shoe) in ANKLES.into_iter().zip(rest.measured_pair().unwrap()) {
            let expected = [(Vec3::new(0., 0., -0.08), 0.), (Vec3::new(0.1, 0., 0.18), 155. / 255.)];
            assert_eq!(shoe.points, expected);
            let pose = BipPose::bind(&bind);
            assert_eq!(shoe.lowest(&pose, &bind, ankle).1, 0);
            assert_eq!(Shoe::measured(&vertices, ankle, bind[ankle].into()).unwrap().points, expected);
        }
    }

    #[test]
    fn missing_shoes_cannot_install_a_partial_contact_pair() {
        let bind = crate::npc_live_motion::canonical_bip_bind();
        let mut rest = ActorRest::from_authored_metres(bind, bind).unwrap();
        let vertices = shoe_fixture(&bind);
        assert!(rest.measure_contact(&vertices[..6]).is_err());
        assert!(rest.measured_pair().is_err());
        let pose = BipPose::bind(&bind);
        assert!(rest.measured_grounded(&pose, Vec3::ZERO, Quat::IDENTITY, 1., |_, _| 0., None).is_err());
        rest.measure_contact(&vertices).unwrap();
        let mut stretched = pose.clone();
        for foot in ANKLES {
            stretched.pos[foot + 1] += Vec3::Z * 0.02;
        }
        Footing::preserve_levers(&mut stretched, &bind);
        for foot in ANKLES {
            let actual = stretched.pos[foot].distance(stretched.pos[foot + 1]);
            let authored = Vec3::from(bind[foot]).distance(Vec3::from(bind[foot + 1]));
            assert!((actual - authored).abs() < 1e-6);
        }
    }
}
