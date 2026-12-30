//! (`--walk-in-vehicles`) The player walks into a stopped vehicle that carries walk shapes
//! (eo-agents `data/vehicle-walk.json`, by body name), walks inside while it drives, and gets
//! off when it stands. Local play only.
//!
//! Aboard, the player is kept in the body's own frame: each fixed step walks there, against
//! the record's boxes (upright in that frame), and the world position is set from the body's
//! new pose after the physics. So braking, turns and hills cannot slide, shake or push the
//! rider through a wall. Outside the doorway the normal capsule walks, as before.

use std::sync::OnceLock;

use glam::{DQuat, DVec2, DVec3};
use rapier3d::prelude::RigidBodyHandle;
use serde::Deserialize;

use crate::traffic_contact::TrafficModel;
use crate::tuning::{self, capsule};
use crate::world::{CollisionWorld, layer};
use crate::{Mode, Player, StepInput};

/// The walker's radius aboard. Estimate: half an adult's shoulder breadth. The street capsule
/// (0.35 m) does not pass the city bus's 0.69 m between a barrier and the far wall.
pub const ABOARD_RADIUS_M: f64 = 0.25;
/// The room a standing walker takes, above its feet.
const HEIGHT_M: f64 = 1.75;
/// The doorway's ramp from the road or kerb up to the sill (the city bus's folding ramp lies
/// in that sill; its drawn panel is about this wide).
const RAMP_M: f64 = 0.45;
/// How fast the feet rise onto a step, m/s. Estimate.
const STEP_UP_MPS: f64 = 1.6;
/// A vehicle slower than this stands, and its doors may open.
pub const STANDING_MPS: f64 = 0.3;
/// How near a doorway the enter key is answered from outside, m.
const ASK_REACH_M: f64 = 2.5;
/// Open enough to walk through.
const PASSABLE: f64 = 0.9;
/// Doors opened and not used close after this, s; used and left, after `LEFT_S`. Estimates.
const UNUSED_S: f64 = 8.0;
const LEFT_S: f64 = 1.5;
/// Walking speed aboard is the street walk's.
const SPEED_MPS: f64 = tuning::speed::WALK_MPS;
/// Doors a body may have: one drawn channel each.
pub const MAX_OPENINGS: usize = 4;

#[derive(Clone, Debug, Deserialize)]
pub struct WalkBox {
    #[serde(default)]
    pub name: String,
    pub min: [f64; 3],
    pub max: [f64; 3],
}

impl WalkBox {
    fn over(&self, x: f64, z: f64) -> bool {
        x >= self.min[0] && x <= self.max[0] && z >= self.min[2] && z <= self.max[2]
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Opening {
    pub name: String,
    /// The sill, x; the doors are at -x.
    pub x: f64,
    pub z: [f64; 2],
    pub sill_y: f64,
    pub closed: WalkBox,
}

impl Opening {
    fn spans(&self, z: f64) -> bool {
        z >= self.z[0] && z <= self.z[1]
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct WalkShapes {
    #[serde(skip)]
    pub body: String,
    pub door_seconds: f64,
    pub post_radius_m: f64,
    pub openings: Vec<Opening>,
    /// Surfaces walked on: a box's top. Its sides block when the top is more than a step up.
    pub floors: Vec<WalkBox>,
    pub solids: Vec<WalkBox>,
    pub posts: Vec<[f64; 2]>,
}

/// The record's vehicles.
pub fn records() -> &'static [WalkShapes] {
    static RECORDS: OnceLock<Vec<WalkShapes>> = OnceLock::new();
    RECORDS.get_or_init(|| {
        #[derive(Deserialize)]
        struct File {
            vehicles: std::collections::BTreeMap<String, WalkShapes>,
        }
        let file: File = serde_json::from_str(include_str!("../../eo-agents/data/vehicle-walk.json")).expect("vehicle-walk.json");
        file.vehicles
            .into_iter()
            .map(|(body, mut shapes)| {
                assert!(shapes.openings.len() <= MAX_OPENINGS, "vehicle-walk.json {body}: at most {MAX_OPENINGS} doorways");
                shapes.body = body;
                shapes
            })
            .collect()
    })
}

fn shapes_of(model: TrafficModel) -> Option<&'static WalkShapes> {
    records().iter().find(|s| TrafficModel::from_body(&s.body) == model)
}

impl WalkShapes {
    /// The highest walked surface at (x, z) no higher than `reach`: a floor, or the ground
    /// outside (`ground`), ramped up to the sill in a doorway.
    fn floor(&self, x: f64, z: f64, reach: f64, ground: f64) -> f64 {
        let mut y = self.floors.iter().filter(|b| b.over(x, z) && b.max[1] <= reach).map(|b| b.max[1]).fold(f64::NEG_INFINITY, f64::max);
        if !y.is_finite() {
            y = ground;
            for o in &self.openings {
                if o.spans(z) && x > o.x - RAMP_M {
                    let t = ((x - (o.x - RAMP_M)) / RAMP_M).clamp(0.0, 1.0);
                    y = y.max(ground + (o.sill_y - ground) * t);
                }
            }
        }
        y
    }

    fn blockers<'a>(&'a self, open: &'a [f64; MAX_OPENINGS]) -> impl Iterator<Item = &'a WalkBox> {
        let doors = self.openings.iter().enumerate().filter(|(i, _)| open[*i] < PASSABLE).map(|(_, o)| &o.closed);
        self.solids.iter().chain(&self.floors).chain(doors)
    }

    /// How deep a walker at (x, z) with its feet at `feet` is inside anything, m.
    pub fn overlap(&self, at: DVec2, feet: f64, radius: f64, open: &[f64; MAX_OPENINGS]) -> f64 {
        let mut deepest = 0.0f64;
        for b in self.blockers(open) {
            if b.max[1] <= feet + capsule::MAX_STEP_HEIGHT_M || b.min[1] >= feet + HEIGHT_M {
                continue;
            }
            let (inside, _) = push_out(b, at, radius);
            deepest = deepest.max(inside);
        }
        for p in &self.posts {
            deepest = deepest.max(radius + self.post_radius_m - at.distance(DVec2::from(*p)));
        }
        deepest
    }

    /// Walk from `from` by `d` (x, z) with the feet at `feet`, sliding along what blocks.
    pub fn slide(&self, from: DVec2, d: DVec2, feet: f64, radius: f64, open: &[f64; MAX_OPENINGS]) -> DVec2 {
        // short enough pieces that no wall (6 cm) is stepped over
        let pieces = (d.length() / 0.04).ceil().max(1.0);
        let mut at = from;
        for _ in 0..pieces as usize {
            let clear = at;
            at += d / pieces;
            for _ in 0..4 {
                let mut moved = false;
                for b in self.blockers(open) {
                    if b.max[1] <= feet + capsule::MAX_STEP_HEIGHT_M || b.min[1] >= feet + HEIGHT_M {
                        continue;
                    }
                    let (inside, out) = push_out(b, at, radius);
                    if inside > 1e-9 {
                        at += out * inside;
                        moved = true;
                    }
                }
                for p in &self.posts {
                    let off = at - DVec2::from(*p);
                    let inside = radius + self.post_radius_m - off.length();
                    if inside > 1e-9 {
                        at += off.normalize_or_zero() * inside;
                        moved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
            // wedged between two things: stay where there was room
            if self.overlap(at, feet, radius, open) > 1e-4 {
                at = clear;
            }
        }
        at
    }
}

/// How deep the circle is in the box's footprint, and the way out.
fn push_out(b: &WalkBox, at: DVec2, radius: f64) -> (f64, DVec2) {
    let near = at.clamp(DVec2::new(b.min[0], b.min[2]), DVec2::new(b.max[0], b.max[2]));
    let off = at - near;
    let gap = off.length();
    if gap > 1e-12 {
        return ((radius - gap).max(0.0), off / gap);
    }
    // the centre is in the footprint: out by the nearest face
    let faces = [
        (at.x - b.min[0], DVec2::NEG_X),
        (b.max[0] - at.x, DVec2::X),
        (at.y - b.min[2], DVec2::NEG_Y),
        (b.max[2] - at.y, DVec2::Y),
    ];
    let (depth, out) = faces.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)).expect("four faces");
    (depth + radius, out)
}

#[derive(Clone, Copy, Debug)]
struct Rider {
    /// Feet in the body's frame.
    at: DVec3,
    fall_mps: f64,
    /// The body's yaw at the last step: the view turns with the body.
    yaw: f64,
    /// Where the last step left the world feet: a jump from there is a teleport.
    world: DVec3,
    /// The key was pressed while driving: open when it next stands.
    stop_wanted: bool,
}

/// The vehicle whose doors the player holds or rides.
#[derive(Clone, Copy, Debug)]
struct Held {
    id: u64,
    shapes: &'static WalkShapes,
    open: [f64; MAX_OPENINGS],
    want: [bool; MAX_OPENINGS],
    quiet_s: f64,
    /// Someone went through an opening since the doors were asked for.
    used: bool,
    rider: Option<Rider>,
}

/// The player's walk-in state (`Player::walk_in`).
#[derive(Default)]
pub struct WalkIn {
    /// The switch.
    pub on: bool,
    held: Option<Held>,
}

/// A body near the player: its road datum (the drawn model's origin) and turn.
#[derive(Clone, Copy)]
struct Body {
    handle: RigidBodyHandle,
    datum: DVec3,
    turn: DQuat,
    speed: f64,
    half_width: f64,
    shapes: &'static WalkShapes,
    parked: bool,
    id: u64,
}

impl Body {
    fn local(&self, p: DVec3) -> DVec3 {
        self.turn.inverse() * (p - self.datum)
    }

    fn world(&self, p: DVec3) -> DVec3 {
        self.datum + self.turn * p
    }

    fn yaw(&self) -> f64 {
        let f = self.turn * DVec3::Z;
        f.x.atan2(f.z)
    }

    /// The x (at the door side) where the street capsule is clear of the chassis.
    fn clear_x(&self) -> f64 {
        -(self.half_width + capsule::RADIUS_M + 0.03)
    }

    /// The ground under a point of the body's frame, in that frame (the road where none).
    fn ground(&self, world: &CollisionWorld, at: DVec3) -> f64 {
        let from = self.world(DVec3::new(at.x, at.y + 0.6, at.z));
        world
            .raycast(from, DVec3::NEG_Y, 2.5, layer::WORLD | layer::STREET, Some(self.handle))
            .map_or(0.0, |hit| self.local(hit.point).y)
    }
}

fn bodies(world: &CollisionWorld) -> impl Iterator<Item = Body> + '_ {
    world.contact_traffic.bodies().filter_map(|(id, car, model, parked)| {
        let shapes = shapes_of(model)?;
        let (p, turn) = car.pose(world);
        Some(Body {
            handle: car.body,
            datum: p - turn * DVec3::new(0.0, car.spec.height / 2.0, 0.0),
            turn,
            speed: car.forward_speed(world),
            half_width: car.spec.width / 2.0,
            shapes,
            parked,
            id,
        })
    })
}

/// The doorway of `body` nearest a point of its frame, and how far.
fn nearest_opening(body: &Body, at: DVec3) -> Option<(usize, f64)> {
    body.shapes
        .openings
        .iter()
        .enumerate()
        .map(|(i, o)| (i, DVec2::new(at.x - o.x, at.z - at.z.clamp(o.z[0], o.z[1])).length()))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

impl Player {
    /// Aboard a vehicle (feet inside its frame).
    pub fn riding(&self) -> bool {
        self.walk_in.held.is_some_and(|h| h.rider.is_some())
    }

    /// The vehicle whose doors are not shut and each doorway's opening, 0..1, for the draw.
    pub fn walk_doors(&self) -> Option<(u64, [f32; MAX_OPENINGS])> {
        let h = self.walk_in.held?;
        h.open.iter().any(|&o| o > 0.0).then(|| (h.id, h.open.map(|o| o as f32)))
    }

    /// Where the rider is in the body's frame (tests, logs).
    pub fn rider_local(&self) -> Option<DVec3> {
        Some(self.walk_in.held?.rider?.at)
    }

    /// The standing vehicle and doorway the enter key would open from the street.
    fn offered(&self, world: &CollisionWorld) -> Option<(Body, usize)> {
        if self.mode != Mode::OnFoot {
            return None;
        }
        let feet = self.character.feet();
        bodies(world)
            .filter(|b| b.speed.abs() < STANDING_MPS && b.datum.distance_squared(feet) < 15.0 * 15.0)
            .filter_map(|b| {
                let at = b.local(feet);
                let (i, far) = nearest_opening(&b, at)?;
                (far <= ASK_REACH_M && at.x < b.shapes.openings[i].x && at.y.abs() < 1.0).then_some((b, i, far))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(b, i, _)| (b, i))
    }

    /// The enter key. True when a walk-in vehicle answered it (the car keys do not get it).
    pub fn walk_in_toggle(&mut self, world: &CollisionWorld) -> bool {
        if !self.walk_in.on {
            return false;
        }
        if let Some(mut h) = self.walk_in.held
            && let Some(mut rider) = h.rider
        {
            let Some(body) = bodies(world).find(|b| b.id == h.id) else { return true };
            if body.speed.abs() < STANDING_MPS {
                if let Some((i, _)) = nearest_opening(&body, rider.at) {
                    h.want[i] = true;
                    h.quiet_s = 0.0;
                    h.used = false;
                }
            } else {
                rider.stop_wanted = true;
            }
            h.rider = Some(rider);
            self.walk_in.held = Some(h);
            return true;
        }
        let Some((body, i)) = self.offered(world) else { return false };
        let mut h = self.walk_in.held.filter(|h| h.id == body.id).unwrap_or(Held {
            id: body.id,
            shapes: body.shapes,
            open: [0.0; MAX_OPENINGS],
            want: [false; MAX_OPENINGS],
            quiet_s: 0.0,
            used: false,
            rider: None,
        });
        h.want[i] = true;
        h.quiet_s = 0.0;
        h.used = false;
        self.walk_in.held = Some(h);
        true
    }

    pub fn walk_in_anchor(&self, world: &CollisionWorld) -> Option<(u64, usize, DVec3)> {
        if !self.walk_in.on || self.riding() { return None; }
        let (body, i) = self.offered(world)?;
        let o = &body.shapes.openings[i];
        Some((body.id, i, body.world(DVec3::new(o.x, o.sill_y + 1.0, (o.z[0] + o.z[1]) * 0.5))))
    }

    /// What the enter key would do here, for the HUD.
    pub fn walk_in_prompt(&self, world: &CollisionWorld) -> Option<&'static str> {
        if !self.walk_in.on {
            return None;
        }
        if let Some(h) = self.walk_in.held
            && let Some(rider) = h.rider
        {
            if h.want.iter().any(|&w| w) {
                return None;
            }
            let standing = bodies(world).find(|b| b.id == h.id).is_some_and(|b| b.speed.abs() < STANDING_MPS);
            return Some(match (standing, rider.stop_wanted) {
                (true, _) => "Open the door",
                (false, false) => "Get off when it next stands",
                (false, true) => "Door opens when it stands",
            });
        }
        let (body, i) = self.offered(world)?;
        let asked = self.walk_in.held.is_some_and(|h| h.id == body.id && h.want[i]);
        (!asked).then_some("Open the door")
    }

    /// Once a fixed step, after the physics: the doors, the hold on the vehicle, and the
    /// walk aboard.
    pub(crate) fn walk_in_step(&mut self, world: &mut CollisionWorld, input: &StepInput, dt: f64) {
        let Some(mut h) = self.walk_in.held else {
            world.contact_traffic.held = None;
            return;
        };
        let body = bodies(world).find(|b| b.id == h.id);
        let moved_away = h.rider.is_some_and(|r| self.character.feet().distance(r.world) > 0.5);
        let Some(body) = body.filter(|_| self.walk_in.on && self.mode == Mode::OnFoot && !moved_away) else {
            // the vehicle is gone, or the player was placed elsewhere: on foot where the feet are
            self.walk_in.held = None;
            world.contact_traffic.held = None;
            return;
        };
        let standing = body.speed.abs() < STANDING_MPS;
        // stop asked for while driving: the nearest door opens as it stands
        if let Some(r) = &mut h.rider
            && r.stop_wanted
            && standing
            && let Some((i, _)) = nearest_opening(&body, r.at)
        {
            h.want[i] = true;
            h.quiet_s = 0.0;
            h.used = false;
            r.stop_wanted = false;
        }
        let feet = h.rider.map_or_else(|| body.local(self.character.feet()), |r| r.at);
        let radius = if h.rider.is_some() { ABOARD_RADIUS_M } else { capsule::RADIUS_M };
        let mut in_doorway = [false; MAX_OPENINGS];
        for (i, o) in h.shapes.openings.iter().enumerate() {
            let outer = if h.rider.is_some() { o.x - 0.8 } else { body.clear_x() - 0.1 };
            in_doorway[i] = feet.x > outer && feet.x < o.x + radius + 0.2 && feet.z > o.z[0] - radius && feet.z < o.z[1] + radius;
        }
        let busy = in_doorway.iter().zip(&h.open).any(|(&d, &o)| d && o > 0.0);
        h.used |= busy;
        // left the vehicle behind: let it go
        let far = h.rider.is_none() && nearest_opening(&body, feet).is_none_or(|(_, far)| far > 2.0 * ASK_REACH_M);
        if busy {
            h.quiet_s = 0.0;
        } else if h.want.iter().any(|&w| w) {
            h.quiet_s += dt;
            if far || h.quiet_s >= if h.used { LEFT_S } else { UNUSED_S } {
                h.want = [false; MAX_OPENINGS];
            }
        }
        let rate = dt / h.shapes.door_seconds;
        for i in 0..h.shapes.openings.len() {
            // a doorway with someone in it does not close on them
            let want = h.want[i] || (in_doorway[i] && h.open[i] > 0.0);
            if want && (standing || body.parked) {
                h.open[i] = (h.open[i] + rate).min(1.0);
            } else if !want {
                h.open[i] = (h.open[i] - rate).max(0.0);
            }
        }
        let shut = h.open.iter().all(|&o| o == 0.0) && !h.want.iter().any(|&w| w);
        // the vehicle waits until the doors are shut and the doorways clear
        world.contact_traffic.held = (!shut).then_some(h.id);
        match h.rider {
            Some(_) => self.walk_aboard(world, &body, &mut h, input, dt),
            None => self.step_in(world, &body, &mut h, input),
        }
        self.walk_in.held = (h.rider.is_some() || !shut).then_some(h);
    }

    /// From the street into an open doorway.
    fn step_in(&mut self, world: &CollisionWorld, body: &Body, h: &mut Held, input: &StepInput) {
        let feet = self.character.feet();
        let at = body.local(feet);
        let (x, z) = crate::momentum::stick_world(input.move_x, input.move_y, self.yaw);
        let wish = body.turn.inverse() * DVec3::new(x, 0.0, z);
        let inward = wish.x > 0.3 && at.y > -0.5 && at.y < 0.8;
        let through = h.shapes.openings.iter().enumerate().any(|(i, o)| {
            h.open[i] >= PASSABLE && o.spans(at.z) && at.x > body.clear_x() - 0.45 && at.x < o.x
        });
        if !(inward && through && self.character.grounded) {
            return;
        }
        let at = DVec3::new(at.x, body.ground(world, at), at.z);
        h.rider = Some(Rider { at, fall_mps: 0.0, yaw: body.yaw(), world: feet, stop_wanted: false });
        h.used = true;
        self.character.stand_at(feet);
        self.character.grounded = true;
    }

    fn walk_aboard(&mut self, world: &CollisionWorld, body: &Body, h: &mut Held, input: &StepInput, dt: f64) {
        let Some(mut r) = h.rider else { return };
        // the body turned: the view, the facing and the stride turn with it
        let turned = {
            let d = body.yaw() - r.yaw;
            d.sin().atan2(d.cos())
        };
        r.yaw = body.yaw();
        self.yaw += turned;
        self.facing_yaw += turned;
        let (s, c) = turned.sin_cos();
        (self.momentum.vx, self.momentum.vz) = (c * self.momentum.vx + s * self.momentum.vz, c * self.momentum.vz - s * self.momentum.vx);

        let (mut x, mut z) = crate::momentum::stick_world(input.move_x, input.move_y, self.yaw);
        let m = x.hypot(z);
        if m > 1.0 {
            (x, z) = (x / m, z / m);
        }
        let here = body.world(r.at);
        let (dx, dz) = self.momentum.step(x * SPEED_MPS, z * SPEED_MPS, dt, false, here.x, here.z);
        let d = body.turn.inverse() * DVec3::new(dx, 0.0, dz);
        let from = DVec2::new(r.at.x, r.at.z);
        let to = h.shapes.slide(from, DVec2::new(d.x, d.z), r.at.y, ABOARD_RADIUS_M, &h.open);
        let outside = to.x < -h.shapes.openings.iter().map(|o| -o.x).fold(0.0, f64::max);
        let ground = if outside { body.ground(world, DVec3::new(to.x, r.at.y, to.y)) } else { 0.0 };
        let floor = h.shapes.floor(to.x, to.y, r.at.y + capsule::MAX_STEP_HEIGHT_M, ground);
        let y = if floor >= r.at.y {
            r.fall_mps = 0.0;
            floor.min(r.at.y + STEP_UP_MPS * dt)
        } else {
            r.fall_mps += tuning::GRAVITY_MPS2 * dt;
            (r.at.y - r.fall_mps * dt).max(floor)
        };
        r.at = DVec3::new(to.x, y, to.y);

        let walked = body.turn * DVec3::new(to.x - from.x, 0.0, to.y - from.y);
        self.momentum.settle(walked.x, walked.z, dt, here.x, here.z);
        self.ground_speed = walked.x.hypot(walked.z) / dt;
        self.sprint = 0.0;
        self.sprint_held_s = 0.0;
        if walked.x.hypot(walked.z) > 1e-4 {
            self.facing_yaw = walked.x.atan2(walked.z);
        }

        // past the chassis: the street's walk again, where there is room to stand
        if r.at.x < body.clear_x() {
            let feet = body.world(DVec3::new(r.at.x, body.ground(world, r.at), r.at.z));
            self.character.stand_at(feet);
            self.character.grounded = true;
            h.rider = None;
            h.used = true;
            return;
        }
        let at = body.world(r.at);
        self.character.stand_at(at);
        self.character.grounded = true;
        r.world = self.character.feet();
        h.rider = Some(r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traffic::{TrafficBodies, TrafficChassis, TrafficPose};
    use crate::traffic_contact::{ContactTraffic, TrafficTarget};
    use crate::{BuildingSet, GroundProvider};
    use std::sync::Arc;

    struct Flat;

    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }

    /// A walked city bus on flat ground, its route's target driven by the test.
    struct Ride {
        world: CollisionWorld,
        scripted: TrafficBodies,
        player: Player,
        at: DVec3,
        yaw: f64,
        speed: f64,
        deepest: f64,
    }

    impl Ride {
        fn new(feet: DVec3) -> Self {
            let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
            world.prepare_support(DVec3::ZERO, DVec3::ZERO, 20.0);
            let mut player = Player::new(feet, 0.0);
            player.walk_in.on = true;
            let mut ride = Self { world, scripted: Default::default(), player, at: DVec3::ZERO, yaw: 0.0, speed: 0.0, deepest: 0.0 };
            for _ in 0..180 {
                ride.step(StepInput::default(), 0.0, 0.0);
            }
            ride
        }

        fn bus(&self) -> Body {
            bodies(&self.world).next().expect("the bus is a body")
        }

        /// One fixed step with the route accelerating by `accel` and turning at `turn` rad/s.
        fn step(&mut self, input: StepInput, accel: f64, turn: f64) {
            let dt = tuning::FIXED_STEP_S;
            self.speed = (self.speed + accel * dt).max(0.0);
            self.yaw += turn * dt * f64::from(self.speed > 0.5);
            // as the simulation does (eo-sim `physical_advance`): the route never runs more
            // than half a body ahead of the chassis
            let ahead = bodies(&self.world).next().map_or(0.0, |b| (self.at - b.datum).dot(DQuat::from_rotation_y(self.yaw) * DVec3::Z));
            if ahead < 6.35 {
                self.at += DQuat::from_rotation_y(self.yaw) * DVec3::Z * self.speed * dt;
            }
            let target = TrafficTarget {
                model: TrafficModel::CityBus,
                speed: self.speed as f32,
                parked: false,
                pose: TrafficPose {
                    id: 7,
                    datum: self.at.as_vec3().to_array(),
                    yaw: self.yaw as f32,
                    pitch: 0.0,
                    chassis: TrafficChassis::Class { length: 12.7, width: 2.6 },
                },
            };
            let near = self.player.character.feet();
            ContactTraffic::sync(&mut self.world, &mut self.scripted, near, 0.0, Default::default(), [target]);
            self.player.fixed_step(&mut self.world, &input);
            if let Some(h) = self.player.walk_in.held
                && let Some(r) = h.rider
            {
                self.deepest = self.deepest.max(h.shapes.overlap(DVec2::new(r.at.x, r.at.z), r.at.y, ABOARD_RADIUS_M, &h.open));
            }
        }

        fn local(&self) -> DVec3 {
            self.player.rider_local().unwrap_or_else(|| self.bus().local(self.player.character.feet()))
        }

        /// Walk forward toward the body's (x, z); true on arrival.
        fn walk_to(&mut self, x: f64, z: f64) -> bool {
            for _ in 0..900 {
                let at = self.local();
                let to = DVec2::new(x - at.x, z - at.z);
                if to.length() < 0.12 {
                    return true;
                }
                self.player.yaw = self.bus().yaw() + to.x.atan2(to.y);
                self.step(StepInput { move_y: (to.length() * 2.0).min(1.0), ..Default::default() }, 0.0, 0.0);
            }
            eprintln!("stopped at {:?} on the way to ({x}, {z})", self.local());
            false
        }

        fn wait(&mut self, seconds: f64) {
            for _ in 0..(seconds / tuning::FIXED_STEP_S) as usize {
                self.step(StepInput::default(), 0.0, 0.0);
            }
        }
    }

    fn board() -> Ride {
        let mut r = Ride::new(DVec3::new(-3.0, 0.0, 5.25));
        assert_eq!(r.player.walk_in_prompt(&r.world), Some("Open the door"));
        assert!(r.player.walk_in_toggle(&r.world));
        r.wait(3.0);
        assert!(r.player.walk_doors().is_some_and(|(id, d)| id == 7 && d[0] == 1.0 && d[1] == 0.0), "{:?}", r.player.walk_doors());
        assert!(r.walk_to(-0.6, 5.25), "in through the front door");
        assert!(r.player.riding());
        r
    }

    #[test]
    fn walks_in_along_the_aisle_rides_and_gets_out() {
        let mut r = board();
        assert!((r.local().y - 0.4).abs() < 0.01, "on the low floor: {}", r.local().y);
        for (x, z) in [(-0.55, 4.9), (-0.35, 4.2), (0.0, 3.8), (0.0, 0.0), (0.0, -1.5)] {
            assert!(r.walk_to(x, z), "aisle to ({x}, {z})");
        }
        assert!((r.local().y - 0.63).abs() < 0.01, "on the step: {}", r.local().y);
        assert!(r.walk_to(0.0, -3.5), "the rear aisle");
        assert!((r.local().y - 0.86).abs() < 0.01, "on the rear floor: {}", r.local().y);
        r.wait(2.0);
        assert_eq!(r.player.walk_doors(), None, "the doors shut behind");

        // drive: away, a turn, hard braking. No key held: the rider stays put.
        let stood = r.local();
        let (view, bus_yaw) = (r.player.yaw, r.bus().yaw());
        let (mut slide, mut off_view, mut top) = (0.0f64, 0.0f64, 0.0f64);
        for (seconds, accel, turn) in [(8.0, 1.2, 0.0), (6.0, 0.0, 0.22), (4.0, -3.0, 0.0), (4.0, 0.0, 0.0)] {
            for _ in 0..(seconds / tuning::FIXED_STEP_S) as usize {
                r.step(StepInput::default(), accel, turn);
                let bus = r.bus();
                let drawn = bus.local(r.player.character.feet());
                slide = slide.max(drawn.distance(stood));
                off_view = off_view.max(((r.player.yaw - view) - (bus.yaw() - bus_yaw)).sin().abs());
                top = top.max(bus.speed);
            }
        }
        let turned = (r.bus().yaw() - bus_yaw).to_degrees();
        eprintln!("ride: top {top:.1} m/s, turned {turned:.0} deg, slide {:.2} mm, view off {:.5} rad", slide * 1e3, off_view);
        assert!(top > 7.0 && turned.abs() > 45.0, "the bus drove: {top} m/s, {turned} deg");
        assert!(slide < 0.002, "{slide}");
        assert!(off_view < 1e-6, "{off_view}");

        // driving again, pushing at every wall: never inside one, never left behind
        for i in 0..2400u32 {
            r.player.yaw = f64::from(i / 90) * 2.4;
            r.step(StepInput { move_y: 1.0, ..Default::default() }, if i < 600 { 1.2 } else if i < 1800 { 0.0 } else { -2.0 }, 0.15);
            let at = r.local();
            assert!(at.x.abs() < 1.2 && at.z > -5.6 && at.z < 6.1 && r.player.riding(), "pushed out at {at:?}");
        }
        r.wait(30.0);
        assert!(r.bus().speed.abs() < STANDING_MPS, "standing: {}", r.bus().speed);
        eprintln!("deepest overlap aboard {:.3} mm", r.deepest * 1e3);
        assert!(r.deepest < 0.002, "{}", r.deepest);

        // back to the aisle and out of the rear door
        r.walk_to(0.0, r.local().z);
        assert!(r.walk_to(0.0, -0.9), "back down the step");
        assert!(r.player.walk_in_toggle(&r.world));
        r.wait(3.0);
        assert!(r.player.walk_doors().is_some_and(|(_, d)| d[1] == 1.0 && d[0] == 0.0));
        r.walk_to(-2.4, -0.9);
        assert!(!r.player.riding(), "on the street: {:?}", r.local());
        assert!(r.player.character.grounded && r.player.character.feet().y.abs() < 0.05, "{}", r.player.character.feet().y);
        r.walk_to(-4.0, -0.9);
        r.wait(8.0);
        assert_eq!(r.player.walk_doors(), None);
        assert_eq!(r.world.contact_traffic.held, None, "the bus may go");
    }

    #[test]
    fn the_bus_waits_while_the_player_is_in_the_doorway() {
        let mut r = board();
        assert!(r.walk_to(-1.1, 5.25), "stand in the doorway");
        let from = r.bus().datum;
        for _ in 0..600 {
            r.step(StepInput::default(), 1.0, 0.0);
        }
        assert!(r.bus().datum.distance(from) < 0.1, "moved {}", r.bus().datum.distance(from));
        assert!(r.player.walk_doors().is_some_and(|(_, d)| d[0] == 1.0), "the door stays open");
        assert!(r.walk_to(0.0, 3.8));
        for _ in 0..900 {
            r.step(StepInput::default(), 0.0, 0.0);
        }
        assert!(r.player.riding() && r.bus().datum.distance(from) > 3.0, "it drives off with the rider");
        // asked while driving: the door opens when it next stands
        assert!(r.player.walk_in_toggle(&r.world));
        assert_eq!(r.player.walk_in_prompt(&r.world), Some("Door opens when it stands"));
        assert_eq!(r.player.walk_doors(), None);
        let mut opened = false;
        for _ in 0..2400 {
            r.step(StepInput::default(), -2.0, 0.0);
            let open = r.player.walk_doors().is_some_and(|(_, d)| d.iter().any(|&o| o == 1.0));
            assert!(!open || r.bus().speed.abs() < STANDING_MPS + 0.05, "open at {} m/s", r.bus().speed);
            opened |= open;
        }
        assert!(opened, "the door opened as the bus stood");
    }

    #[test]
    fn closed_doors_are_solid_and_the_switch_off_changes_nothing() {
        let mut r = Ride::new(DVec3::new(-3.0, 0.0, 5.25));
        r.walk_to(-0.6, 5.25);
        assert!(!r.player.riding() && r.local().x < -1.6, "the shut door: {:?}", r.local());
        r.player.walk_in.on = false;
        assert!(!r.player.walk_in_toggle(&r.world));
        assert_eq!(r.player.walk_in_prompt(&r.world), None);
        let shapes = &records()[0];
        let open = [0.0; MAX_OPENINGS];
        let stopped = shapes.slide(DVec2::new(-0.6, 5.25), DVec2::new(-1.0, 0.0), 0.4, ABOARD_RADIUS_M, &open);
        assert!(stopped.x > -0.96, "{stopped}");
    }

    #[test]
    fn cost_of_a_step_aboard() {
        let shapes = &records()[0];
        let open = [0.0; MAX_OPENINGS];
        let start = std::time::Instant::now();
        let mut at = DVec2::new(0.0, 1.0);
        for i in 0..100_000 {
            let a = f64::from(i) * 0.01;
            at = shapes.slide(at, DVec2::new(a.sin(), a.cos()) * (SPEED_MPS / 60.0), 0.4, ABOARD_RADIUS_M, &open);
        }
        eprintln!("walk step: {:.2} us (at {at})", start.elapsed().as_secs_f64() * 10.0);
    }
}
