//! Swimming (`--play` at the dive sites, native/README.md "Swim the Pacific
//! and San Francisco Bay"): the body in the water, at the surface and under
//! it, and the water's push on it.
//!
//! Without any `--swim-*` switch the swim is as before (`Player::swim_step`):
//! a neutrally buoyant body swept at a stroke speed, its feet held between the
//! sea bed and 1.10 m under the still sea (`SEA_LEVEL_Y`), swimming wherever
//! the still water is deeper than 1.22 m and the feet are under 1.09 m of it.
//!
//! The switches, each its own (`SwimOptions`):
//!
//! - `--swim-waves`: the body floats on the drawn sea (eo-player `harbour::Sea`,
//!   the same deterministic CPU twin of the water's FFT cascades the moored
//!   boats float on, on the water's clock). At the surface its feet follow the
//!   drawn height at its place less the float's draft as a damped spring
//!   (heave), it rides the drawn surface's horizontal displacement (the
//!   orbital motion: an idle swimmer stays with the water it floats in), and
//!   its head pitches and rolls a share of the surface's slope.
//! - `--swim-current`: the Golden Gate's tidal current carries the body where
//!   the water draws it (eo-water `current`: NOAA SFB1203's harmonic
//!   prediction on the game's clock, the drawn jet's mask, Soulsby's 1/7 power
//!   law over the depth), on top of its stroke.
//! - `--swim-surge`: in a beach's breaking surf a surface swimmer is carried
//!   shoreward by each broken wave's bore (`Surge`, the app's surf model).
//! - `--swim-entry`: the entry and exit fixes: whether the body swims is kept
//!   from step to step with hysteresis (in at 1.22 m of still water, out at
//!   1.05 m, so a wader at the threshold does not flip between swimming and
//!   walking every step), a body that starts swimming floats up to the
//!   surface instead of hanging at the bed, the on-foot camera is re-seeded
//!   when the body walks out, and the camera blends between the walk's and
//!   the swimmer's over `CAMERA_BLEND_S` instead of cutting.
//!
//! Everything here is deterministic for a given input sequence, sea plan,
//! water clock and tide (plain f64, a fixed step), as the rest of the player.

use crate::harbour::Sea;
use crate::momentum;
use crate::player::{CameraView, Player, StepInput};
use crate::world::CollisionWorld;
use glam::DVec3;
use std::sync::Arc;

/// The swimmer's eye over its feet (m): as before.
pub const EYE_M: f64 = 1.49;
/// The float's draft: the feet under the water's surface at rest (m), as
/// before (the eye 0.39 m over the water).
pub const DRAFT_M: f64 = 1.10;
/// A walker starts swimming in still water deeper than this (m), as before.
pub const ENTER_DEPTH_M: f64 = 1.22;
/// (`--swim-entry`) A swimmer stands up where the still water is shallower
/// than this (m): its feet at the float's draft reach the bed.
pub const LEAVE_DEPTH_M: f64 = 1.05;
/// Stroke speeds (m/s), as before: an ordinary stroke and Shift's faster one.
pub const STROKE_MPS: f64 = 1.35;
pub const SPRINT_MPS: f64 = 2.3;
/// (`--swim-waves`) The floating body's heave: natural period (s) and damping
/// ratio. INFERRED: a body's heave period is 2 pi sqrt(m / (rho g A)) for its
/// waterplane area A; with 75 kg and the water's added mass that is about
/// 1.1 s lying prone, as a swimmer at the surface does (A about 0.3 m2), and
/// about 4 s treading water upright (A about 0.025 m2, the neck and head).
/// The prone swimmer's, a little longer; the damping (the limbs' drag and
/// the radiated waves) a little under critical. With it the eye keeps within
/// a quarter metre of its height over a bay chop of Hs 0.6 m (swim_physics.rs).
pub const HEAVE_PERIOD_S: f64 = 1.2;
pub const HEAVE_DAMPING: f64 = 0.7;
/// A swimmer at the surface leaves it when its stroke points down more than
/// this share of its speed (sin 10 degrees): looking a little down while
/// swimming on keeps it on the surface.
pub const DIVE_FROM_SURFACE: f64 = 0.17;
/// (`--swim-waves`) The head pitches and rolls this share of the surface's
/// slope angle, at most `TILT_MAX_RAD`, following it with `TILT_TAU_S`.
/// INFERRED: a swimmer's head rides the slope but the neck keeps the eyes
/// nearer level; the camera must not swing with every ripple.
pub const TILT_SHARE: f64 = 0.5;
pub const TILT_MAX_RAD: f64 = 0.14;
pub const TILT_TAU_S: f64 = 0.3;
/// (`--swim-entry`) The camera's blend between the walk's and the swimmer's (s).
pub const CAMERA_BLEND_S: f64 = 0.6;
/// (`--swim-entry`) A body that starts swimming with its feet within this under
/// the float's level floats up to it (m): a wader's last steps.
pub const FLOAT_REACH_M: f64 = 0.5;
/// A swimmer whose feet come within this of the water's top is out of the water (m).
pub const OUT_OF_WATER_M: f64 = 0.2;
/// Over the bed, where the current is read: the body's middle over its feet (m).
pub const BODY_MID_M: f64 = 0.9;

/// The swimming switches (eo-app's `--swim-*`). All off: the swim as before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SwimOptions {
    pub waves: bool,
    pub current: bool,
    pub surge: bool,
    pub entry: bool,
    /// `--swim-rocks`: the habitat's drawn stones are solid (`SwimRocks`).
    #[serde(default)]
    pub rocks: bool,
    /// Stroke propulsion, wading drag and the local avatar's swimming pose.
    #[serde(default)]
    pub motion: bool,
    /// Share the wave and current feed with cars and boats, independently of swim toggles.
    #[serde(default)]
    pub rigid_bodies: bool,
}

impl SwimOptions {
    /// The local game's defaults. A bare controller (including network play)
    /// still works without any ocean data.
    pub fn local_play() -> Self {
        Self { waves: true, current: true, surge: true, entry: true, rocks: true, motion: true, rigid_bodies: true }
    }

    /// Whether the body's swimming is kept as state (a body switch on) rather
    /// than read from its place each time (as before). (`rocks` only adds colliders.)
    pub fn stateful(&self) -> bool {
        self.waves || self.current || self.surge || self.entry || self.motion
    }
}

/// The drawn sea the swimmer floats on and its clock (s): the water's.
#[derive(Clone)]
pub struct SwimWater {
    pub sea: Arc<Sea>,
    pub time: f64,
}

/// A beach's breaking surf where a body floats (`--swim-surge`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfAt {
    /// The surf's height over the still sea (m): the float rides it with the sea's.
    pub height: f64,
    /// The water's velocity at the surface (m/s, x east and z south): a broken wave's bore toward the beach.
    pub push: [f64; 2],
}

/// The drawn surf at a point and a water clock (s), None outside it; `storm`
/// the weather's share of a storm (the surf's height grows with it).
pub trait Surge: Send + Sync {
    fn at(&self, x: f64, z: f64, t: f64, storm: f64) -> Option<SurfAt>;
    fn over_bed(&self, x: f64, z: f64, t: f64, storm: f64, _depth: f64) -> Option<SurfAt> {
        self.at(x, z, t, storm)
    }
}

/// The swimmer's state between steps (part of `PlayerState`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SwimState {
    /// Swimming (with a switch on; without one, `Player::is_swimming` reads the place).
    pub active: bool,
    /// At the surface, floating.
    pub floating: bool,
    /// The float's vertical speed (m/s).
    pub heave_vel: f64,
    /// Stroke velocity relative to the water. Drifting alone never starts a crawl.
    pub stroke: DVec3,
    /// One cycle per pair of arm pulls, shared by propulsion, wake and pose.
    pub phase: f64,
    pub effort: f64,
    /// The drawn surface's horizontal displacement where the float was last step (m).
    pub shift: Option<[f64; 2]>,
    /// The head's pitch up and roll (camera convention: right side down) (rad).
    pub tilt: [f64; 2],
}

/// What the last step read of the water (diagnostics: the swim bench's log).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize)]
pub struct Reading {
    /// The drawn sea's height over the still sea at the body (m; 0 without `--swim-waves`).
    pub wave_m: f64,
    /// The drawn surf's height there (m; 0 without `--swim-surge`).
    pub surf_m: f64,
    /// The float's feet level (m): the water there less the draft.
    pub level_y: f64,
    /// The sea bed under the body (m), if in a water column.
    pub floor_y: Option<f64>,
    /// The current's velocity on the body (m/s).
    pub drift: [f64; 2],
    /// The surf's push on the body (m/s).
    pub surge: [f64; 2],
}

fn sample(p: &Player, x: f64, z: f64) -> Option<eo_water::sea::Sample> {
    if !p.swim_options.waves {
        return None;
    }
    p.swim_water.as_ref().map(|w| w.sea.sample(x, z, w.time))
}

/// (`--swim-surge`) The drawn surf at the body.
fn surf(p: &Player, x: f64, z: f64, depth: f64) -> Option<SurfAt> {
    if !p.swim_options.surge {
        return None;
    }
    let (sg, w) = (p.swim_surge.as_ref()?, p.swim_water.as_ref()?);
    sg.over_bed(x, z, w.time, p.swim_storm, depth)
}

/// (any switch) Start or stop swimming at the start of a fixed step.
pub(crate) fn update_active(p: &mut Player, world: &CollisionWorld) {
    let feet = p.character.feet();
    let was = p.swim.active;
    let mut near_surface = false;
    let active = match world.ground.water_column(feet.x, feet.z) {
        None => false,
        Some((floor, still)) => {
            let depth = still - floor;
            let top = if world.ground.inland_water(feet.x, feet.z) || feet.y > still + 1.0 {
                still
            } else {
                still + sample(p, feet.x, feet.z).map_or(0.0, |s| s.height)
                    + surf(p, feet.x, feet.z, depth).map_or(0.0, |s| s.height)
            };
            near_surface = feet.y >= top.min(still) - DRAFT_M - FLOAT_REACH_M;
            if was {
                // out where the still water is too shallow to float in, or the body is out of the water
                let leave = if p.swim_options.entry { LEAVE_DEPTH_M } else { ENTER_DEPTH_M };
                // (the float's feet are its draft under the water; a lagging float in a falling
                // trough comes nearer, so only feet within OUT_OF_WATER_M of the top are out of it)
                depth > leave && feet.y >= floor - 0.35 && (feet.y <= top - OUT_OF_WATER_M || (p.swim.floating && feet.y <= still + 1.0))
            } else {
                // in as before
                depth > ENTER_DEPTH_M && feet.y <= still - 1.09 && feet.y >= floor - 0.35
            }
        }
    } && p.aboard_boat(world).is_none();
    if active != was {
        // (--swim-entry) a body that starts swimming near the surface (a wader) floats up to it;
        // one that starts deeper (a dive site's start) hangs where it is, as before
        p.swim = SwimState { active, floating: active && p.swim_options.entry && near_surface, ..Default::default() };
        p.swim_reading = Reading::default();
    }
}

/// Submerged legs slow a wader and intercept the passing bore before the
/// water is deep enough to swim. Dry ground and decks keep normal locomotion.
pub(crate) fn wade(p: &Player, world: &CollisionWorld, feet: DVec3, speed: f64) -> (f64, DVec3) {
    let Some((floor, still)) = world.ground.water_column(feet.x, feet.z) else { return (speed, DVec3::ZERO) };
    let wet = ((still - feet.y) / ENTER_DEPTH_M).clamp(0.0, 1.0);
    if wet == 0.0 { return (speed, DVec3::ZERO); }
    let mut drift = DVec3::ZERO;
    if !world.ground.inland_water(feet.x, feet.z) {
        let depth = still - floor;
        if let Some(env) = &world.water_motion {
            let local = env.local(feet, still);
            drift += DVec3::new(local.velocity[0], 0., local.velocity[1]);
        }
        if let Some(s) = surf(p, feet.x, feet.z, depth) {
            drift += DVec3::new(s.push[0], 0.0, s.push[1]);
        }
        if p.swim_options.current {
            let [x, z] = eo_water::current::velocity(feet.x, feet.z, p.tide_mps, depth, feet.y - floor + BODY_MID_M);
            drift += DVec3::new(x, 0.0, z);
        }
    }
    // Inferred stance resistance, easing toward free drift at chest depth.
    (speed / (1.0 + 2.5 * wet * wet), drift * wet * wet)
}

/// Thrust opposed by linear and quadratic drag. The existing stroke speeds
/// are the steady speeds in still water. Gains and cadence are inferred.
/// Two pulls per cycle, with a short glide between them.
fn propel(s: &mut SwimState, target: DVec3, dt: f64) -> DVec3 {
    let speed = target.length();
    let effort = (speed / STROKE_MPS).min(1.0);
    s.effort += (effort - s.effort) * (1.0 - (-dt / 0.24).exp());
    s.phase = (s.phase + dt * (0.46 + 0.29 * speed) * std::f64::consts::TAU).rem_euclid(std::f64::consts::TAU);
    let drag = |v: f64| 1.7 + 0.8 * v;
    let pulse = 1.0 - 0.18 * (2.0 * s.phase).cos();
    s.stroke = (s.stroke + target * (dt * drag(speed) * pulse)) / (1.0 + dt * drag(s.stroke.length()));
    s.stroke
}

/// (any switch) One fixed step of the swimmer.
pub(crate) fn step(p: &mut Player, world: &CollisionWorld, input: &StepInput, dt: f64) {
    let o = p.swim_options;
    let feet = p.character.feet();
    let (x, z) = momentum::stick_world(input.move_x, input.move_y * p.pitch.cos(), p.yaw);
    let vertical = f64::from(input.jump as u8) - f64::from(input.crouch as u8) - input.move_y * p.pitch.sin();
    let speed = if input.sprint { SPRINT_MPS } else { STROKE_MPS };
    let stroke = DVec3::new(x, vertical, z).clamp_length_max(1.) * speed;
    let column = world.ground.water_column(feet.x, feet.z);
    let still = column.map_or(eo_water::SEA_LEVEL_Y, |c| c.1);
    let marine = !world.ground.inland_water(feet.x, feet.z);
    let at = feet + DVec3::Y * BODY_MID_M;
    let env = world.water_motion.as_ref().filter(|e| marine && o.motion && e.flags != 0);
    let local = env.map_or_else(Default::default, |e| e.local(at, still));
    let mut orbital = DVec3::ZERO;
    let mut stokes = DVec3::ZERO;
    let sea = if let Some(e) = env {
        p.swim_water.as_ref().filter(|_| o.waves).map(|w| {
            let depth = column.map_or(100., |(bed, top)| top - bed);
            let (s, v, u) = w.sea.at(w.time).particles(at, depth, still, p.tide_mps, &local, e.flags);
            orbital = v;
            stokes = u;
            s
        })
    } else { marine.then(|| sample(p, feet.x, feet.z)).flatten() };
    let surf_here = column.filter(|_| marine).and_then(|(bed, top)| surf(p, feet.x, feet.z, top - bed));
    let level = still + local.height + sea.map_or(0.0, |s| s.height) + surf_here.map_or(0.0, |s| s.height) - DRAFT_M;
    let mut s = p.swim;
    let dive = -DIVE_FROM_SURFACE * speed;
    if s.floating && stroke.y < dive {
        s.floating = false;
    }
    if !s.floating && stroke.y >= dive && feet.y + stroke.y * dt >= level {
        // rose to the surface (or a trough came down to it)
        s.floating = true;
        s.heave_vel = stroke.y;
    }
    let stroke = if o.motion {
        let target = if s.floating { stroke.with_y(0.0) } else { stroke };
        propel(&mut s, target, dt)
    } else { stroke };
    let mut delta = DVec3::new(stroke.x * dt, 0.0, stroke.z * dt);
    if s.floating {
        let w = std::f64::consts::TAU / HEAVE_PERIOD_S;
        let a = w * w * (level - feet.y) - 2.0 * HEAVE_DAMPING * w * s.heave_vel;
        s.heave_vel += a * dt;
        delta.y = s.heave_vel * dt;
    } else {
        s.heave_vel = stroke.y;
        // never above the water: a dive under a falling trough keeps the surface over it
        delta += orbital.with_y(0.) * dt;
        delta.y = ((stroke.y + orbital.y) * dt).min((level - feet.y).max(-STROKE_MPS * dt));
    }
    // (--swim-waves) the orbital motion: the floating body rides the drawn surface's displacement
    match sea.filter(|_| s.floating) {
        Some(sm) => {
            if let Some(last) = s.shift {
                delta.x += sm.shift[0] - last[0];
                delta.z += sm.shift[1] - last[1];
            }
            s.shift = Some(sm.shift);
        }
        None => s.shift = None,
    }
    // The floating swimmer already follows the horizontal FFT shift above.
    // Only add the wake and mean flow to avoid counting that motion twice.
    delta += DVec3::new(local.velocity[0], 0., local.velocity[1]) * dt;
    // (--swim-current) the tidal current carries the body
    let mut drift = [0.0; 2];
    if o.current && marine && let Some((floor, still)) = column {
        drift = eo_water::current::velocity(feet.x, feet.z, p.tide_mps, still - floor, feet.y + BODY_MID_M - floor);
        drift[0] += stokes.x;
        drift[1] += stokes.z;
        delta.x += drift[0] * dt;
        delta.z += drift[1] * dt;
    }
    // (--swim-surge) a broken wave's bore carries a body at the surface toward the beach
    let mut surge = [0.0; 2];
    if s.floating && let Some(sf) = surf_here {
        surge = sf.push;
        delta.x += surge[0] * dt;
        delta.z += surge[1] * dt;
    }
    // the bed under where the body goes
    let floor_to = world.ground.water_column(feet.x + delta.x, feet.z + delta.z).map(|c| c.0);
    if let Some(f) = floor_to
        && feet.y + delta.y < f + 0.03
    {
        delta.y = f + 0.03 - feet.y;
        s.heave_vel = s.heave_vel.max(0.0);
    }
    // (--swim-waves) the head rides a share of the surface's slope
    let target = match sea.filter(|_| s.floating) {
        Some(sm) => {
            let (sy, cy) = p.yaw.sin_cos();
            let ahead = sm.slope[0] * sy + sm.slope[1] * cy;
            let right = -sm.slope[0] * cy + sm.slope[1] * sy;
            let cap = |a: f64| (a.atan() * TILT_SHARE).clamp(-TILT_MAX_RAD, TILT_MAX_RAD);
            // a face rising ahead lifts the eyes; water higher to the right rolls the right side up
            [cap(ahead), -cap(right)]
        }
        None => [0.0; 2],
    };
    let k = 1.0 - (-dt / TILT_TAU_S).exp();
    s.tilt = [s.tilt[0] + (target[0] - s.tilt[0]) * k, s.tilt[1] + (target[1] - s.tilt[1]) * k];
    p.character.swim(world, delta, dt);
    p.swim = s;
    p.swim_reading = Reading { wave_m: sea.map_or(0.0, |s| s.height), surf_m: surf_here.map_or(0.0, |s| s.height), level_y: level, floor_y: column.map(|c| c.0), drift, surge };
}

/// The swimmer's first-person view: the eye over the feet, the head's tilt (0 without `--swim-waves`).
pub fn view(p: &Player) -> CameraView {
    let pitch = p.pitch - p.swim.tilt[0];
    CameraView {
        eye: p.character.feet() + DVec3::Y * EYE_M,
        forward: DVec3::new(p.yaw.sin() * pitch.cos(), -pitch.sin(), p.yaw.cos() * pitch.cos()),
        fov_deg: 64.,
        body_visible: false,
        roll: p.swim.tilt[1],
    }
}

/// (`--swim-entry`) The camera across the change between walking and
/// swimming: from the last view drawn to the new rig's over `CAMERA_BLEND_S`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SwimCamera {
    was: Option<bool>,
    from: Option<CameraView>,
    t: f64,
    last: Option<CameraView>,
}

impl SwimCamera {
    pub fn blending(&self) -> bool {
        self.from.is_some()
    }

    /// Whether the last view was a swimmer's.
    pub fn was_swimming(&self) -> bool {
        self.was == Some(true)
    }

    pub fn apply(&mut self, swimming: bool, target: CameraView, frame_dt: f64) -> CameraView {
        if let (Some(was), Some(last)) = (self.was, self.last)
            && was != swimming
        {
            self.from = Some(last);
            self.t = 0.0;
        }
        self.was = Some(swimming);
        let out = match self.from {
            Some(from) => {
                self.t += frame_dt.max(0.0);
                let u = (self.t / CAMERA_BLEND_S).clamp(0.0, 1.0);
                let k = u * u * (3.0 - 2.0 * u);
                if u >= 1.0 {
                    self.from = None;
                    target
                } else {
                    CameraView {
                        eye: from.eye.lerp(target.eye, k),
                        forward: from.forward.lerp(target.forward, k).normalize_or(target.forward),
                        fov_deg: from.fov_deg + (target.fov_deg - from.fov_deg) * k,
                        body_visible: if k < 0.5 { from.body_visible } else { target.body_visible },
                        roll: from.roll + (target.roll - from.roll) * k,
                    }
                }
            }
            None => target,
        };
        self.last = Some(out);
        out
    }
}

/// A drawn stone as a body meets it: an ellipsoid round the stone's mesh
/// bounds (its place, half axes and the drawn yaw), INFERRED as the hull of an
/// irregular boulder or ledge (the meshes are rounded blocks: a box round one
/// would stop a body a hand's breadth off its corners).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rock {
    pub centre: DVec3,
    pub half: DVec3,
    /// The habitat's yaw (`rotate_xz`: local (x, z) to (c x - s z, s x + c z)).
    pub yaw: f64,
}

/// The habitat's stones by tile (`--swim-rocks`; eo-app over eo-render's `ocean_life::stones`).
pub trait RockField: Send + Sync {
    /// The tiles' side (m).
    fn tile_m(&self) -> f64;
    fn tile(&self, x: i32, z: i32) -> Vec<Rock>;
}

/// (`--swim-rocks`) Stones under `ROCK_MIN_M` across are left out (cobbles, shells' stones).
pub const ROCK_MIN_M: f64 = 0.25;
/// The stones of the tiles within this of the body are colliders (m): a step's
/// sweep reads the colliders the last physics step indexed, so they are made
/// seconds of swimming ahead of it.
pub const ROCK_RADIUS_M: f64 = 14.0;
/// At most this many tiles' stones are made a step, the nearest first (a
/// reef's start makes some fifty tiles: at once they cost a frame).
pub const ROCK_TILES_PER_STEP: usize = 2;

/// (`--swim-rocks`) The habitat's stones near the body as static colliders
/// (the `WORLD` layer: the swimmer's and the walker's sweeps meet them).
pub struct SwimRocks {
    field: Arc<dyn RockField>,
    tiles: std::collections::BTreeMap<(i32, i32), Vec<rapier3d::prelude::ColliderHandle>>,
}

/// Unit directions over a sphere (the poles and three rings of eight, the
/// middle one turned half a step) for an ellipsoid's hull: inside it by about a
/// tenth at most (a 45 degree polygon), at under half a finer hull's cost.
fn sphere_dirs() -> Vec<DVec3> {
    let mut out = vec![DVec3::Y, DVec3::NEG_Y];
    for ring in [-45.0f64, 0.0, 45.0] {
        let (sl, cl) = ring.to_radians().sin_cos();
        for k in 0..8 {
            let (sa, ca) = (k as f64 * 45.0 + if ring == 0.0 { 22.5 } else { 0.0 }).to_radians().sin_cos();
            out.push(DVec3::new(cl * ca, sl, cl * sa));
        }
    }
    out
}

impl Rock {
    /// The hull's points about the centre (world axes).
    pub fn hull_points(&self) -> Vec<DVec3> {
        let (s, c) = self.yaw.sin_cos();
        sphere_dirs()
            .into_iter()
            .map(|d| {
                let l = d * self.half;
                DVec3::new(c * l.x - s * l.z, l.y, s * l.x + c * l.z)
            })
            .collect()
    }

    /// Whether a world point is inside the ellipsoid, and its scaled distance (1 on the surface).
    pub fn radius_of(&self, p: DVec3) -> f64 {
        let (s, c) = self.yaw.sin_cos();
        let d = p - self.centre;
        // the inverse of the yaw (rotate_xz by -yaw)
        let l = DVec3::new(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
        (l / self.half.max(DVec3::splat(1e-3))).length()
    }
}

impl SwimRocks {
    pub fn new(field: Arc<dyn RockField>) -> Self {
        Self { field, tiles: Default::default() }
    }

    /// The stones' colliders held now.
    pub fn colliders(&self) -> usize {
        self.tiles.values().map(Vec::len).sum()
    }

    /// Colliders for the stones of the tiles near `centre`, none for those past
    /// the radius (`near` false: none at all). In tile order, the same on every run.
    pub fn stream(&mut self, physics: &mut rapier3d::prelude::PhysicsWorld, centre: DVec3, near: bool) {
        use rapier3d::prelude::*;
        let t = self.field.tile_m();
        let reach = |k: (i32, i32)| {
            let (x0, z0) = (k.0 as f64 * t, k.1 as f64 * t);
            let dx = (x0 - centre.x).max(0.0).max(centre.x - (x0 + t));
            let dz = (z0 - centre.z).max(0.0).max(centre.z - (z0 + t));
            dx.hypot(dz)
        };
        let gone: Vec<(i32, i32)> = self.tiles.keys().copied().filter(|k| !near || reach(*k) > ROCK_RADIUS_M + t).collect();
        for k in gone {
            for h in self.tiles.remove(&k).unwrap_or_default() {
                physics.remove_collider(h);
            }
        }
        if !near {
            return;
        }
        let r = (ROCK_RADIUS_M / t).ceil() as i32 + 1;
        let (cx, cz) = ((centre.x / t).floor() as i32, (centre.z / t).floor() as i32);
        let mut wanted: Vec<(f64, (i32, i32))> = vec![];
        for z in cz - r..=cz + r {
            for x in cx - r..=cx + r {
                let d = reach((x, z));
                if !self.tiles.contains_key(&(x, z)) && d <= ROCK_RADIUS_M {
                    wanted.push((d, (x, z)));
                }
            }
        }
        // the nearest first (ties in tile order): the same on every run
        wanted.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for &(_, (x, z)) in wanted.iter().take(ROCK_TILES_PER_STEP) {
            {
                let mut handles = vec![];
                for rock in self.field.tile(x, z) {
                    if 2.0 * rock.half.max_element() < ROCK_MIN_M {
                        continue;
                    }
                    let pts: Vec<Vector> = rock.hull_points().iter().map(|p| Vector::new(p.x as f32, p.y as f32, p.z as f32)).collect();
                    let Some(builder) = ColliderBuilder::convex_hull(&pts) else { continue };
                    let collider = builder
                        .translation(Vector::new(rock.centre.x as f32, rock.centre.y as f32, rock.centre.z as f32))
                        .friction(0.6)
                        .collision_groups(InteractionGroups::new(crate::world::layer::WORLD, Group::ALL, InteractionTestMode::And))
                        .build();
                    handles.push(physics.insert_collider(collider, None));
                }
                self.tiles.insert((x, z), handles);
            }
        }
    }
}
