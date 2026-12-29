//! Crash marks, the damage record (Docs/CAR-MATERIALS-PLAN.md, CM11, section 11.4). With
//! `--car-damage` (off by default) the authoritative side measures every contact the solver
//! resolves between two cars, or between a car's body and the fixed world (`is_fixed_world`),
//! and keeps per car a bounded record that travels with the car (by its id, beside the drawn
//! instance: `GpuAgent` has no room) to the renderer and to every other player. Off, nothing
//! is measured, kept or sent.
//!
//! - **Energy lost.** Read after Rapier's step, without touching the solver: each contact's
//!   normal impulse `P` (`ContactData::impulse`, the step's total over its substeps) and the
//!   two bodies' state from before the step. With `u` the closing speed along the normal at
//!   the contact before the step and `k` the pair's inverse effective mass there (both bodies'
//!   mass and world inertia), the impulse takes `P u - k P^2 / 2` out of the pair's kinetic
//!   energy: for one impulse `P = (1 + e) u / k` that is `(1 - e^2) u^2 / 2k`, the textbook
//!   loss. The rebound stops at the surfaces' restitution. The solver can push overlapping
//!   bodies apart faster, but that correction returns no energy from the bumper.
//!   Friction's work is not counted (the record is the crush along the normal), nor a
//!   step closing slower than `PRESS_SPEED_MPS` (two cars pressing, not striking). Between
//!   authoritative worlds (the server's peer contact, `vehicle::resolve_peer_contact_hit`) the
//!   same quantity comes straight from the impulse it applies.
//! - **The bumper threshold** (49 CFR 581.5(a), 581.6(b)(3)). The standard's pendulum hits the
//!   car at 2.5 mph front and rear (1.5 mph at the corners) with an impacting mass equal to the
//!   car's own: a hit between two equal masses at that closing speed. A pair of masses `m1, m2`
//!   at closing speed `v` loses `mu v^2 (1 - e^2) / 2` (`mu = m1 m2 / (m1 + m2)`), so each car's
//!   threshold is that energy at its own zone's speed (`threshold_j`). A hit over it for a car
//!   writes one entry in that car's record; under it, nothing. Off-centre hits lose less than a
//!   central one at the same speed and so need more speed. Sides are outside part 581 and take
//!   the corner speed (estimate, measured in CM11).
//! - **The fixed world** (walls, building faces, poles, props, kerb faces, the ground) is the
//!   barrier the crush table was measured on: infinite mass, so `mu` is the car's own mass and
//!   the car takes the whole loss (and every dent). Only a push across the car counts: a
//!   contact pushing within 45 degrees of straight up or down is the ground or a deck carrying
//!   the body, not a hit (estimate, measured in CM11). Wheels are rays, not colliders, so a
//!   tyre on a kerb is no contact at all.
//! - **One hit per window.** A pair's contacts within `crash_marks::SETTLE_S` of its first are
//!   one hit, judged once on its total, as the dent maths gathers them; a long push is a run of
//!   windows, each judged alone, so kerb strikes, nudges and pushes never add up.
//! - **Dents** are `crash_marks::CrashMarks`' (fed every step with each car's share of the
//!   loss, `crash_marks::energy_shares`, over the width the contact spans). Their gate
//!   (`Crush::no_crush_energy_j`) uses the same 2.5 mph, as the barrier speed of the energy
//!   one car absorbs over the engaged width; the record's threshold uses it as the pair's
//!   closing speed. So in a full-width hit between two equal cars, which split the loss, a
//!   dent needs twice the closing speed an entry does (about 8.0 km/h against 4.0); a narrow
//!   hit dents sooner. Every entry over the threshold is a mark (a scuff), every dent a crush.
//! - **Bounded**: `MAX_HITS_PER_CAR` hits and `MAX_DENTS_PER_CAR` dents per car (a hit past
//!   the cap merges into the nearest), `MAX_CARS` cars (the stalest record goes).
//!
//! A car's own frame here is the drawn model's: the datum on the road under the car's centre,
//! +x left, +y up, +z forward, metres (the chassis' rigid-body frame raised by half the car's
//! height, as `Vehicle::datum` and the drawn pose are; `model_point`).

use crate::crash_marks::{self, Contact, CrashMarks, Crush, Dent};
use crate::crumple::Crumple;
use crate::traffic_contact::TrafficModel;
use crate::tuning::FIXED_STEP_S;
use crate::vehicle::Vehicle;
use glam::{DQuat, DVec3};
use rapier3d::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(test)]
mod tests;

static CAR_DAMAGE: AtomicBool = AtomicBool::new(false);

/// `--car-damage` / `--no-car-damage` (off by default): the authoritative side keeps the record.
pub fn set_car_damage(on: bool) {
    CAR_DAMAGE.store(on, Ordering::Relaxed);
}

/// Whether `--car-damage` was given (the worlds that own cars read it when they are built).
pub fn car_damage() -> bool {
    CAR_DAMAGE.load(Ordering::Relaxed)
}

/// One mile per hour, m/s (exact: 1 mile = 1609.344 m, NIST SP 811).
pub const MPH_MPS: f64 = 0.447_04;
/// 49 CFR 581.5(a), 581.7(a): the longitudinal pendulum and barrier speed, front and rear.
pub const FACE_SPEED_MPS: f64 = 2.5 * MPH_MPS;
/// 49 CFR 581.5(a), 581.7(b): the corner pendulum speed.
pub const CORNER_SPEED_MPS: f64 = 1.5 * MPH_MPS;
/// The sides are outside part 581: the corner speed. Estimate, measured in CM11. (49 CFR
/// 571.214, the side standard, sets no speed without damage: its tests are occupant crash
/// tests, a moving barrier at 53 km/h and a rigid pole at up to 32 km/h.)
pub const SIDE_SPEED_MPS: f64 = CORNER_SPEED_MPS;
/// A face hit centred this close to the car's side, m, is a corner hit: a hit overlapping the
/// face by up to about twice this. Estimate, measured in CM11 (581.7(b) places the corner
/// pendulum by angle, not by a distance; the chassis' rounded edges, 0.16 m, move a 0.5 m
/// overlap's centre to about 0.33 m from the side).
pub const CORNER_BAND_M: f64 = 0.4;
/// The chassis' restitution (`Vehicle::spawn_chassis`), in the threshold's loss.
pub const CHASSIS_RESTITUTION: f64 = 0.05;
/// Entries per car before hits merge. Estimate, measured in CM11.
pub const MAX_HITS_PER_CAR: usize = 8;
/// Dents per car before dents merge. Estimate, measured in CM11 (8 hits and 6 dents fit one
/// reliable network message, `eo_net::car_damage`).
pub const MAX_DENTS_PER_CAR: usize = 6;
/// A hit this close to an earlier one, m, merges into it. Estimate, measured in CM11.
pub const MERGE_RADIUS_M: f64 = 0.3;
/// Cars the city keeps a record for; past it the stalest goes. Estimate, measured in CM11.
pub const MAX_CARS: usize = 1024;
/// A step whose closing speed is under this, m/s, is two cars pressing, not striking: about
/// what the tyres' grip (1 g on each car) builds between them in one 60 Hz step, so it is
/// not counted. The vehicle controller's tyre impulses land before the solver's step, and
/// a push would otherwise lose `k P^2 / 2` every step and add up across a window. The most a
/// pair of sedans loses at this speed is about 40 J, under every bumper threshold, so no
/// strike is lost. Estimate, measured in CM11.
pub const PRESS_SPEED_MPS: f64 = 2.0 * crate::tuning::GRAVITY_MPS2 * FIXED_STEP_S;
/// A window of contact (`crash_marks::SETTLE_S`) in 60 Hz steps.
pub const SETTLE_STEPS: u32 = (crash_marks::SETTLE_S / FIXED_STEP_S + 0.5) as u32;
/// The keys of the player's own cars in a world's record: this bit and the car's index
/// (`Player::vehicles`). Traffic keeps its id (`TrafficPose::id`), which never sets it.
pub const PLAYER_KEY: u64 = 1 << 61;
/// The fixed world's key in a pair. It keeps no record.
pub const WORLD_KEY: u64 = u64::MAX;
/// A contact with the fixed world whose push on the car is nearer vertical than this (the
/// cosine of 45 degrees) is the ground or a deck carrying the body, not a hit. Estimate,
/// measured in CM11.
pub const CARRY_COS: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Where on the car a hit lands, for the bumper threshold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Zone {
    Front,
    Rear,
    Corner,
    Side,
}

impl Zone {
    /// The zone of a hit at `point` pushing the car along `inward` (its own frame), for a car
    /// whose chassis box is `min..max` in that frame. A push mostly along the car is a face
    /// hit (front or rear by the face it lands on), a corner one within `CORNER_BAND_M` of a
    /// side; any other push (from the side, above or below) is a side hit.
    pub fn of(point: DVec3, inward: DVec3, min: DVec3, max: DVec3) -> Self {
        if inward.z.abs() < inward.x.abs() || inward.z.abs() < inward.y.abs() {
            return Self::Side;
        }
        if point.x < min.x + CORNER_BAND_M || point.x > max.x - CORNER_BAND_M {
            return Self::Corner;
        }
        if inward.z < 0.0 { Self::Front } else { Self::Rear }
    }

    /// The closing speed part 581 asks the zone to take with no damage, m/s.
    pub fn bumper_speed_mps(self) -> f64 {
        match self {
            Self::Front | Self::Rear => FACE_SPEED_MPS,
            Self::Corner => CORNER_SPEED_MPS,
            Self::Side => SIDE_SPEED_MPS,
        }
    }
}

/// The bumper threshold for a car of `mass_kg` hit in `zone` by one of `other_kg`, J: the
/// energy a central hit between the two at the zone's part 581 speed loses,
/// `mu v^2 (1 - e^2) / 2` with `mu` the pair's reduced mass (a body of no finite mass, 0 kg
/// here, counts as immovable).
pub fn threshold_j(zone: Zone, mass_kg: f64, other_kg: f64) -> f64 {
    let mu = if other_kg > 0.0 { mass_kg * other_kg / (mass_kg + other_kg) } else { mass_kg };
    let v = zone.bumper_speed_mps();
    0.5 * mu * v * v * (1.0 - CHASSIS_RESTITUTION * CHASSIS_RESTITUTION)
}

/// The crush stiffness of a body for the dent maths: its class's row of the fitted table
/// (`Crush::for_model`, data/crush-stiffness.json) at the model's mass. Every model has a row
/// (the mid-engine coupe, box truck and bus rows are estimates). The player's own cars are
/// `TrafficModel::Road` of their `VehicleModel`, as are peers' cars on a server.
pub fn crush_for(model: TrafficModel) -> Option<Crush> {
    Some(Crush::for_model(model))
}

/// A point in a car's rigid-body frame, in its own (the drawn model's) frame: raised by half
/// the car's height, the offset `Vehicle::datum` and the drawn pose take.
pub fn model_point(body_local: DVec3, half_height: f64) -> DVec3 {
    body_local + DVec3::Y * half_height
}

/// One entry of a car's record: a hit over the bumper threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DamageHit {
    /// Where it landed in the car's own frame (its contacts' energy-weighted mean), m.
    pub point: [f32; 3],
    /// The unit direction it pushed the car, same frame.
    pub dir: [f32; 3],
    /// The kinetic energy the pair lost to the contact over the hit, J (both cars' shares).
    pub energy_j: f32,
    /// The highest closing speed along the contact normal during the hit, m/s.
    pub closing_mps: f32,
    /// The other car's mass, kg.
    pub other_kg: f32,
    /// The authoritative step of the hit's first contact (60 Hz).
    pub tick: u32,
    /// How many hits this entry holds (1 until one merges into it).
    pub hits: u16,
    /// (CM11's marks) How far the other surface slid across this car at the contact over the
    /// hit, in this car's own frame, m: the sum over the hit's steps of the other surface's
    /// velocity there relative to this car, its part along the push taken out, times the step.
    /// A scuff's scratches run along it (zero: a straight push, no slide).
    pub slide: [f32; 3],
    /// (CM11's marks) Whom it was with: the other car's key in this book (`WORLD_KEY`: the
    /// fixed world), for the paint it leaves; None where it is not known (a record off the
    /// wire). Of a merged entry, the bigger hit's.
    pub other: Option<u64>,
}

/// One car's record.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DamageRecord {
    /// The car's mass, kg.
    pub mass_kg: f32,
    /// Hits over the bumper threshold, oldest first, at most `MAX_HITS_PER_CAR`.
    pub hits: Vec<DamageHit>,
    /// Settled dents (`crash_marks`), oldest first, at most `MAX_DENTS_PER_CAR`.
    pub dents: Vec<Dent>,
    /// Counts every change, so a copy elsewhere knows it is stale (wraps).
    pub rev: u16,
    /// The step of the newest change.
    pub touched: u32,
}

impl DamageRecord {
    /// Drop references to car IDs that will identify different cars after a world replacement.
    /// The recorded impacts, scuffs and dents themselves stay with this car.
    pub fn retire_peers(&mut self, retired: impl Fn(u64) -> bool) {
        self.map_peers(|key| (!retired(key)).then_some(key));
    }

    fn map_peers(&mut self, map: impl Fn(u64) -> Option<u64>) {
        let mut changed = false;
        for hit in &mut self.hits {
            let mapped = hit.other.and_then(&map);
            if mapped != hit.other {
                hit.other = mapped;
                changed = true;
            }
        }
        if changed {
            self.rev = self.rev.wrapping_add(1);
        }
    }

    fn add_hit(&mut self, hit: DamageHit) {
        let at = DVec3::from(hit.point.map(f64::from));
        let nearest = self
            .hits
            .iter()
            .enumerate()
            .map(|(i, h)| (i, DVec3::from(h.point.map(f64::from)).distance(at)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        match nearest {
            Some((i, d)) if d <= MERGE_RADIUS_M || self.hits.len() >= MAX_HITS_PER_CAR => {
                let h = &mut self.hits[i];
                let (ea, eb) = (f64::from(h.energy_j), f64::from(hit.energy_j));
                let e = (ea + eb).max(f64::MIN_POSITIVE);
                let mix = |a: [f32; 3], b: [f32; 3]| {
                    DVec3::from(a.map(f64::from)) * (ea / e) + DVec3::from(b.map(f64::from)) * (eb / e)
                };
                h.point = mix(h.point, hit.point).as_vec3().to_array();
                h.dir = mix(h.dir, hit.dir).normalize_or_zero().as_vec3().to_array();
                h.energy_j += hit.energy_j;
                h.closing_mps = h.closing_mps.max(hit.closing_mps);
                if eb > ea {
                    h.other_kg = hit.other_kg;
                    h.slide = hit.slide;
                    h.other = hit.other;
                }
                h.tick = h.tick.max(hit.tick);
                h.hits = h.hits.saturating_add(hit.hits);
            }
            _ => self.hits.push(hit),
        }
    }

    fn add_dent(&mut self, dent: Dent, crush: &Crush) {
        if self.dents.len() < MAX_DENTS_PER_CAR {
            self.dents.push(dent);
            return;
        }
        let Some(d) = self
            .dents
            .iter_mut()
            .min_by(|a, b| a.point.distance_squared(dent.point).total_cmp(&b.point.distance_squared(dent.point)))
        else {
            return;
        };
        let e = d.energy_j + dent.energy_j;
        let (wa, wb) = (d.energy_j / e, dent.energy_j / e);
        d.point = d.point * wa + dent.point * wb;
        d.inward = (d.inward * wa + dent.inward * wb).normalize_or_zero();
        d.time_s = d.time_s.min(dent.time_s);
        d.energy_j = e;
        d.width_m = d.width_m.max(dent.width_m);
        // Never shallower than either: a merged dent is still as deep as its deepest hit.
        d.depth_m = crush.depth_m(e, d.width_m).max(d.depth_m).max(dent.depth_m);
        d.radius_m = crush.radius_m(d.width_m).max(d.radius_m).max(dent.radius_m);
        d.zone_m = d.zone_m.max(dent.zone_m);
    }
}

/// A car as the record sees it in one contact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarRef {
    /// The car's id in the record (a world's own key; the server's network id).
    pub key: u64,
    pub mass_kg: f64,
    /// The chassis box in the car's own frame, m.
    pub min: DVec3,
    pub max: DVec3,
    /// Its crush stiffness, if fitted (`crush_for`).
    pub crush: Option<Crush>,
}

impl CarRef {
    /// `car` in `physics` under `key`. None if its body or chassis is gone.
    pub fn of(physics: &PhysicsWorld, key: u64, car: &Vehicle, crush: Option<Crush>) -> Option<Self> {
        let body = physics.bodies.get(car.body)?;
        let collider = physics.colliders.get(car.collider)?;
        let (at, half) = crate::vehicle::outer_box(collider.shape())?;
        let offset = collider.position_wrt_parent().map_or(Vector::ZERO, |p| p.translation) + at;
        let centre = model_point(DVec3::from(offset.to_array().map(f64::from)), car.spec.height / 2.0);
        let half = DVec3::from(half.to_array().map(f64::from));
        Some(Self { key, mass_kg: f64::from(body.mass()), min: centre - half, max: centre + half, crush })
    }

    /// The fixed world: no finite mass, no box, no crush.
    pub fn world() -> Self {
        Self { key: WORLD_KEY, mass_kg: 0.0, min: DVec3::ZERO, max: DVec3::ZERO, crush: None }
    }
}

/// Whether `collider` is the fixed world a car's body can hit: on no body or a fixed one, and
/// in the world's or the street's layers (the ground and street tiles, their kerb and wall
/// faces, building prisms, the drawn solids: landmark meshes, kit parts, street props and
/// poles, `MovableBox`es; and the landmark decks), not a car, a person, a dog or a boat (those
/// are bodies: car against car is measured as a pair, the rest is left out).
pub fn is_fixed_world(physics: &PhysicsWorld, collider: &Collider) -> bool {
    is_fixed(&physics.bodies, collider)
}

pub(crate) fn is_fixed(bodies: &RigidBodySet, collider: &Collider) -> bool {
    use crate::world::layer;
    let groups = collider.collision_groups().memberships;
    let fixed = collider.parent().is_none_or(|b| bodies.get(b).is_none_or(|b| b.is_fixed()));
    fixed
        && groups.intersects(layer::WORLD | layer::STREET)
        && !groups.intersects(layer::VEHICLE | layer::CHARACTER | layer::PEDESTRIAN | layer::BOAT | layer::BOAT_HULL)
}

/// One step of contact between two cars: what the record and the dent maths are fed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairStep {
    pub cars: [CarRef; 2],
    /// Where the contact is, in each car's own frame, m.
    pub point: [DVec3; 2],
    /// The unit direction the contact pushes each car, in its own frame.
    pub inward: [DVec3; 2],
    /// The width the contact spans across the push, m (0 for a single point).
    pub width_m: f64,
    /// The normal impulse, N s.
    pub impulse_ns: f64,
    /// The closing speed along the normal before it, m/s.
    pub closing_mps: f64,
    /// The kinetic energy the pair lost to the normal impulse in this step, J.
    pub energy_j: f64,
    /// (CM11's marks) How far the other surface slid across each car at the contact this
    /// step, in that car's own frame (its relative velocity there, the part along the push
    /// taken out, times the step), m.
    pub slide: [DVec3; 2],
}

impl PairStep {
    /// The same step with the cars' keys mapped (a world's own keys to a server's).
    pub fn rekeyed(mut self, map: impl Fn(u64) -> u64) -> Self {
        for car in &mut self.cars {
            car.key = map(car.key);
        }
        self
    }
}

#[derive(Clone, Copy, Debug)]
struct Episode {
    first: u32,
    cars: [CarRef; 2],
    energy_j: f64,
    closing_mps: f64,
    weighted_point: [DVec3; 2],
    weighted_inward: [DVec3; 2],
    /// Each car's slide summed over the window's steps (`PairStep::slide`).
    slide: [DVec3; 2],
}

/// The record of every car the authoritative side has seen hit: the open windows of contact,
/// the dents being gathered and each car's record.
#[derive(Clone, Debug, Default)]
pub struct DamageBook {
    cars: BTreeMap<u64, DamageRecord>,
    /// The dents gathering, and each car's mass.
    marks: BTreeMap<u64, (CrashMarks, f64)>,
    open: BTreeMap<(u64, u64), Episode>,
    /// (`--crash-crumple`) Show a dent while the metal folds, not when its hit has settled.
    pub(crate) as_it_folds: bool,
    /// How many of a car's newest dents are still folding.
    folding: BTreeMap<u64, usize>,
    /// Elastic cover for this step's overlap. Only the renderer combines it with the crash record.
    skinned: BTreeMap<u64, Vec<Dent>>,
}

impl DamageBook {
    pub fn get(&self, key: u64) -> Option<&DamageRecord> {
        self.cars.get(&key)
    }

    pub fn iter(&self) -> impl Iterator<Item = (u64, &DamageRecord)> {
        self.cars.iter().map(|(&k, r)| (k, r))
    }

    pub fn len(&self) -> usize {
        self.cars.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cars.is_empty()
    }

    /// Whether a window of contact or a dent is still open.
    pub fn gathering(&self) -> bool {
        !self.open.is_empty() || !self.marks.is_empty()
    }

    /// A copy of a record from the authoritative side (a client's book).
    pub fn put(&mut self, key: u64, record: DamageRecord) {
        self.skinned.remove(&key);
        self.cars.insert(key, record);
        self.evict(key);
    }

    /// The record of `from` is now `to`'s (a traffic car the player takes over): its entries,
    /// its dents, the dents still gathering and its open windows of contact.
    pub fn rekey(&mut self, from: u64, to: u64) {
        if from == to || from == WORLD_KEY || to == WORLD_KEY {
            return;
        }
        if let Some(r) = self.cars.remove(&from) {
            self.skinned.remove(&to);
            if let Some(skin) = self.skinned.remove(&from) {
                self.skinned.insert(to, skin);
            }
            self.cars.insert(to, r);
            self.evict(to);
        }
        // Hits on other cars name the adopted vehicle too. Its old traffic ID
        // may be reused on the next cut even if no new contact is made.
        for record in self.cars.values_mut() {
            record.map_peers(|key| Some(if key == from { to } else { key }));
        }
        if let Some(m) = self.marks.remove(&from) {
            self.marks.insert(to, m);
        }
        match self.folding.remove(&from) {
            Some(n) => self.folding.insert(to, n),
            None => self.folding.remove(&to),
        };
        let moved: Vec<(u64, u64)> = self.open.keys().copied().filter(|&(a, b)| a == from || b == from).collect();
        for pair in moved {
            let mut e = self.open.remove(&pair).unwrap();
            for car in &mut e.cars {
                if car.key == from {
                    car.key = to;
                }
            }
            let [a, b] = e.cars;
            if a.key > b.key {
                e.cars = [b, a];
                e.weighted_point.swap(0, 1);
                e.weighted_inward.swap(0, 1);
                e.slide.swap(0, 1);
            }
            self.open.insert((e.cars[0].key, e.cars[1].key), e);
        }
    }

    /// Retire cars whose IDs are about to be reused. Keep the surviving cars' damage, including
    /// impacts they received in still-open contact windows and any dents they are gathering.
    pub fn retire_vehicles(&mut self, retired: impl Fn(u64) -> bool) {
        self.cars.retain(|&key, _| !retired(key));
        self.marks.retain(|&key, _| !retired(key));
        self.folding.retain(|&key, _| !retired(key));
        self.skinned.retain(|&key, _| !retired(key));
        let pairs: Vec<_> = self.open.keys().copied()
            .filter(|&(a, b)| retired(a) || retired(b))
            .collect();
        for pair in pairs {
            let episode = self.open.remove(&pair).unwrap();
            self.close(&episode, |key| !retired(key));
        }
        for record in self.cars.values_mut() {
            record.retire_peers(&retired);
        }
    }

    /// `key`'s car is whole again: its record goes, the dents it was gathering and its half of
    /// every open window of contact. What the record held, None for nothing.
    pub fn repair(&mut self, key: u64) -> Option<DamageRecord> {
        let pairs: Vec<_> = self.open.keys().copied().filter(|&(a, b)| a == key || b == key).collect();
        for pair in pairs {
            let episode = self.open.remove(&pair).unwrap();
            self.close(&episode, |k| k != key);
        }
        self.marks.remove(&key);
        self.folding.remove(&key);
        self.skinned.remove(&key);
        self.cars.remove(&key)
    }

    /// (`--crash-crumple`) Show a dent while the metal folds, not when its hit has settled.
    pub fn show_as_it_folds(&mut self, on: bool) {
        self.as_it_folds = on;
    }

    /// The dents `key`'s front stands at: those still folding are the crash's own.
    pub fn settled(&self, key: u64) -> &[Dent] {
        let folding = self.folding.get(&key).copied().unwrap_or(0);
        self.get(key).map_or(&[], |r| &r.dents[..r.dents.len().saturating_sub(folding)])
    }

    /// Everything kept, emptied (a server takes a world's book).
    pub fn take(&mut self) -> BTreeMap<u64, DamageRecord> {
        self.folding.clear();
        self.skinned.clear();
        std::mem::take(&mut self.cars)
    }

    /// One step's contact between two cars at step `tick`.
    pub fn feed(&mut self, tick: u32, step: &PairStep) {
        let [a, b] = step.cars;
        if a.key == b.key || !(step.energy_j >= 0.0) {
            return;
        }
        let flip = a.key > b.key;
        let pair = if flip { (b.key, a.key) } else { (a.key, b.key) };
        let (i, j) = if flip { (1, 0) } else { (0, 1) };
        if self.open.get(&pair).is_some_and(|e| tick.wrapping_sub(e.first) >= SETTLE_STEPS) {
            let e = self.open.remove(&pair).unwrap();
            self.close(&e, |_| true);
        }
        // Resting contact (cars parked touching) loses nothing and opens no window.
        if !(step.energy_j > 0.0) && !self.open.contains_key(&pair) {
            return;
        }
        let e = self.open.entry(pair).or_insert(Episode {
            first: tick,
            cars: [step.cars[i], step.cars[j]],
            energy_j: 0.0,
            closing_mps: 0.0,
            weighted_point: [DVec3::ZERO; 2],
            weighted_inward: [DVec3::ZERO; 2],
            slide: [DVec3::ZERO; 2],
        });
        e.cars = [step.cars[i], step.cars[j]];
        e.energy_j += step.energy_j;
        e.closing_mps = e.closing_mps.max(step.closing_mps);
        for (slot, k) in [(0, i), (1, j)] {
            e.weighted_point[slot] += step.point[k] * step.energy_j;
            e.weighted_inward[slot] += step.inward[k] * step.energy_j;
            e.slide[slot] += step.slide[k];
        }
        if !(step.energy_j > 0.0) {
            return;
        }
        for k in 0..2 {
            let (me, other) = (step.cars[k], step.cars[1 - k]);
            let Some(crush) = me.crush else { continue };
            let share = if other.key == WORLD_KEY {
                // The fixed world takes none of it.
                step.energy_j
            } else {
                // A body with no fitted stiffness meets the other as its twin (estimate).
                let other_crush = other.crush.unwrap_or(crush);
                crash_marks::energy_shares(step.energy_j, &crush, step.width_m, &other_crush, step.width_m)[0]
            };
            // A dent folds by its time (`crash_marks::Folds`): one of two cars notes its own a step
            // later, so that they do not come out as twins.
            let later = self.as_it_folds && other.key != WORLD_KEY && me.key > other.key;
            self.marks.entry(me.key).or_insert_with(|| (CrashMarks::new(crush), me.mass_kg)).0.contact(&Contact {
                time_s: f64::from(tick + u32::from(later)) * FIXED_STEP_S,
                point: step.point[k],
                inward: step.inward[k],
                energy_j: share,
                width_m: step.width_m,
            });
        }
    }

    /// Temporary deformation to draw alongside a car's permanent and growing dents.
    pub fn elastic_skin(&self, key: u64) -> &[Dent] {
        self.skinned.get(&key).map(Vec::as_slice).unwrap_or_default()
    }

    /// The draw copy includes elastic contact for this step. Repairs, saves
    /// and network snapshots keep the original crash record.
    pub fn draw_record(&self, key: u64) -> Option<DamageRecord> {
        let mut drawn = self.get(key)?.clone();
        drawn.dents.extend_from_slice(self.elastic_skin(key));
        Some(drawn)
    }

    /// Lay this step's skins on, each springing back no faster than `SKIN_BACK_M` a step.
    fn skin(&mut self, skins: BTreeMap<u64, Vec<Dent>>, tick: u32) {
        let mut was = std::mem::take(&mut self.skinned);
        for (key, mut dents) in skins {
            let before = was.remove(&key).unwrap_or_default();
            let r = self.record(key, 0.0, tick);
            dents.truncate(MAX_DENTS_PER_CAR.saturating_sub(r.dents.len()));
            for (dent, old) in dents.iter_mut().zip(&before) {
                dent.depth_m = dent.depth_m.max(old.depth_m - SKIN_BACK_M);
            }
            if dents != before {
                r.rev = r.rev.wrapping_add(1);
                r.touched = tick;
            }
            if !dents.is_empty() {
                self.skinned.insert(key, dents);
            }
        }
        // A skin that has sprung back shows. Invalidate the car's draw block once more.
        for key in was.keys() {
            if let Some(r) = self.cars.get_mut(key) {
                r.rev = r.rev.wrapping_add(1);
            }
        }
    }

    /// Close the windows of contact that have passed by step `tick`, and settle the dents.
    pub fn settle(&mut self, tick: u32) {
        if self.open.is_empty() && self.marks.is_empty() {
            return;
        }
        let done: Vec<_> = self
            .open
            .iter()
            .filter(|(_, e)| tick.wrapping_sub(e.first) >= SETTLE_STEPS)
            .map(|(&k, _)| k)
            .collect();
        for k in done {
            let e = self.open.remove(&k).unwrap();
            self.close(&e, |_| true);
        }
        let now_s = f64::from(tick) * FIXED_STEP_S;
        let keys: Vec<u64> = self.marks.keys().copied().collect();
        for key in keys {
            let was: Vec<Dent> = match (self.folding.remove(&key), self.cars.get_mut(&key)) {
                (Some(n), Some(r)) => r.dents.split_off(r.dents.len().saturating_sub(n)),
                _ => vec![],
            };
            let (marks, mass) = self.marks.get_mut(&key).unwrap();
            let (crush, mass) = (*marks.crush(), *mass);
            let new = marks.settle(now_s).to_vec();
            let growing: Vec<Dent> = if self.as_it_folds { marks.growing().collect() } else { vec![] };
            if !marks.gathering() {
                // Its dents are copied out below: nothing is left to keep.
                self.marks.remove(&key);
            }
            if new.is_empty() && growing.is_empty() && was.is_empty() {
                continue;
            }
            let r = self.record(key, mass, tick);
            let settled = !new.is_empty();
            for d in new {
                r.add_dent(d, &crush);
            }
            // A car with no room for another dent shows this one when it has settled.
            let room = growing.len().min(MAX_DENTS_PER_CAR.saturating_sub(r.dents.len()));
            r.dents.extend(&growing[..room]);
            let same = !settled && r.dents[r.dents.len() - room..] == was[..];
            if room > 0 {
                self.folding.insert(key, room);
            }
            if same {
                continue;
            }
            let r = self.record(key, mass, tick);
            r.rev = r.rev.wrapping_add(1);
            r.touched = tick;
        }
    }

    /// Judge a closed window: each car whose threshold it passed gets one entry.
    fn close(&mut self, e: &Episode, keep: impl Fn(u64) -> bool) {
        if !(e.energy_j > 0.0) {
            return;
        }
        for k in 0..2 {
            let (me, other) = (e.cars[k], e.cars[1 - k]);
            if me.key == WORLD_KEY || !keep(me.key) {
                continue;
            }
            let point = e.weighted_point[k] / e.energy_j;
            let dir = e.weighted_inward[k].normalize_or_zero();
            let zone = Zone::of(point, dir, me.min, me.max);
            if e.energy_j <= threshold_j(zone, me.mass_kg, other.mass_kg) {
                continue;
            }
            let hit = DamageHit {
                point: point.as_vec3().to_array(),
                dir: dir.as_vec3().to_array(),
                energy_j: e.energy_j as f32,
                closing_mps: e.closing_mps as f32,
                other_kg: other.mass_kg as f32,
                tick: e.first,
                hits: 1,
                slide: e.slide[k].as_vec3().to_array(),
                other: Some(other.key),
            };
            let r = self.record(me.key, me.mass_kg, e.first);
            r.add_hit(hit);
            r.rev = r.rev.wrapping_add(1);
            r.touched = r.touched.max(e.first);
        }
    }

    fn record(&mut self, key: u64, mass_kg: f64, tick: u32) -> &mut DamageRecord {
        if !self.cars.contains_key(&key) {
            self.cars.insert(key, DamageRecord { touched: tick, ..Default::default() });
            self.evict(key);
        }
        let r = self.cars.get_mut(&key).unwrap();
        if mass_kg > 0.0 {
            r.mass_kg = mass_kg as f32;
        }
        r
    }

    /// Past `MAX_CARS`, the record least recently changed goes (never `keep`'s, nor one whose
    /// dent is still gathering while another can go).
    fn evict(&mut self, keep: u64) {
        while self.cars.len() > MAX_CARS {
            let pick = |busy: bool| {
                self.cars
                    .iter()
                    .filter(|(k, _)| **k != keep && (busy || !self.marks.contains_key(k)))
                    .min_by_key(|(k, r)| (r.touched, **k))
                    .map(|(k, _)| *k)
            };
            let Some(k) = pick(false).or_else(|| pick(true)) else { return };
            self.cars.remove(&k);
            self.marks.remove(&k);
            self.folding.remove(&k);
            self.skinned.remove(&k);
        }
    }
}

/// What a world does with its cars' contacts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DamageMode {
    /// Nothing measured or kept (`--no-car-damage`, and every world that is not authoritative).
    #[default]
    Off,
    /// Measure and keep the record here (the authoritative world of a game played alone).
    Record,
    /// Measure only: the owner takes each step's contacts (`take_steps`) into its own book
    /// (a server's player and traffic worlds).
    Measure,
    /// Measure nothing: the cars only fold (`crumple`), as in the world that decides (a client
    /// that predicts its own car).
    Fold,
}

#[derive(Clone, Debug)]
struct Named {
    car: CarRef,
    collider: ColliderHandle,
    body: RigidBodyHandle,
    half_height: f64,
    before: Option<Before>,
}

#[derive(Clone, Debug)]
struct Before {
    linvel: Vector,
    angvel: AngVector,
    mprops: RigidBodyMassProps,
}

fn inverse_mass_at(m: &RigidBodyMassProps, com: Vector, at: Vector, axis: Vector) -> f32 {
    let arm = (at - com).cross(axis);
    axis.dot(m.effective_inv_mass * axis) + arm.dot(m.effective_world_inv_inertia * arm)
}

/// A world's crash marks: the cars named for the next step, the contacts measured in it and,
/// when the world is authoritative on its own (`DamageMode::Record`), the record.
#[derive(Debug)]
pub struct CarDamage {
    mode: DamageMode,
    /// Steps measured (`DamageMode::Record`'s clock; a server sets its tick).
    pub clock: u32,
    named: BTreeMap<u64, Named>,
    by_collider: HashMap<ColliderHandle, u64>,
    steps: Vec<PairStep>,
    pub book: DamageBook,
    /// The crush stiffness of a body (`crush_for`; tests give their own).
    pub crush_of: fn(TrafficModel) -> Option<Crush>,
    /// The traffic model of each of the player's cars that was a traffic car (`adopt`), by key.
    adopted: BTreeMap<u64, TrafficModel>,
    /// The player's key of each traffic car it took (`adopt`), by the car's id in traffic.
    pub taken: BTreeMap<u64, u64>,
    /// (`--crash-crumple`) How the cars fold.
    pub crumple: Crumple,
    /// The settled dents of the cars of a world that keeps no record itself (`tell`), by key.
    told: BTreeMap<u64, Vec<Dent>>,
}

impl Default for CarDamage {
    fn default() -> Self {
        Self {
            mode: DamageMode::Off,
            clock: 0,
            named: BTreeMap::new(),
            by_collider: HashMap::new(),
            steps: Vec::new(),
            book: DamageBook::default(),
            crush_of: crush_for,
            adopted: BTreeMap::new(),
            taken: BTreeMap::new(),
            crumple: Crumple::default(),
            told: BTreeMap::new(),
        }
    }
}

/// The fastest a skin springs back, m a step (a third of a metre in half a second).
const SKIN_BACK_M: f64 = 0.012;

impl CarDamage {
    pub fn mode(&self) -> DamageMode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: DamageMode) {
        self.mode = mode;
        if mode == DamageMode::Off {
            self.named.clear();
            self.by_collider.clear();
            self.steps.clear();
        }
    }

    pub fn measuring(&self) -> bool {
        self.mode != DamageMode::Off
    }

    /// The dents of car `key` where the record is kept elsewhere: its front folds on past them.
    pub fn tell(&mut self, key: u64, dents: Vec<Dent>) {
        if dents.is_empty() {
            self.told.remove(&key);
        } else {
            self.told.insert(key, dents);
        }
    }

    pub fn told(&self, key: u64) -> &[Dent] {
        self.told.get(&key).map_or(&[], Vec::as_slice)
    }

    /// Fold the same cars as `old`, whose world this one's takes the place of.
    pub fn take_over(&mut self, old: Self) {
        self.set_mode(old.mode);
        (self.crumple.force, self.crumple.late, self.told) = (old.crumple.force, old.crumple.late, old.told);
    }

    /// Name `car` for the next step under `key`. Nothing when off.
    pub fn name(&mut self, physics: &PhysicsWorld, key: u64, car: &Vehicle, model: TrafficModel) {
        if !self.measuring() {
            return;
        }
        let Some(r) = CarRef::of(physics, key, car, (self.crush_of)(model)) else { return };
        if let Some(old) = self.named.insert(key, Named { car: r, collider: car.collider, body: car.body, half_height: car.spec.height / 2.0, before: None }) {
            self.by_collider.remove(&old.collider);
        }
        self.by_collider.insert(car.collider, key);
    }

    /// The player's own cars (`PLAYER_KEY` and the index). Nothing when off.
    pub fn name_player_cars(&mut self, physics: &PhysicsWorld, cars: &[Vehicle]) {
        if !self.measuring() {
            return;
        }
        for (k, car) in cars.iter().enumerate() {
            let key = PLAYER_KEY | k as u64;
            self.name(physics, key, car, self.model_of(key, car));
        }
    }

    /// The traffic model of the player's car `key`: what it was in traffic, or its own.
    fn model_of(&self, key: u64, car: &Vehicle) -> TrafficModel {
        self.adopted.get(&key).copied().unwrap_or(TrafficModel::Road(car.spec.config.model))
    }

    /// (`--crash-drive`) Have the player's cars drive by their records (vehicle/wreck.rs).
    pub(crate) fn follow_crashes(&self, cars: &mut [Vehicle]) {
        for (k, car) in cars.iter_mut().enumerate() {
            let key = PLAYER_KEY | k as u64;
            let model = self.model_of(key, car);
            car.follow_crash(self.book.get(key), model);
        }
    }

    /// The player took over traffic car `id` (`TrafficBodies::handoff`) as its car `index`: the
    /// car's record moves with it, and the car keeps its traffic class's crush (`model`, when
    /// it was a contact-traffic body). Kept on or off, so a record made before stays the car's.
    pub fn adopt(&mut self, id: u64, index: usize, model: Option<TrafficModel>) {
        let key = PLAYER_KEY | index as u64;
        self.book.rekey(id, key);
        self.taken.insert(id, key);
        match model {
            Some(m) => self.adopted.insert(key, m),
            None => self.adopted.remove(&key),
        };
    }

    /// The player's car `index` is gone: the next one with that index starts without its marks.
    pub(crate) fn forget_player_car(&mut self, index: usize) {
        let key = PLAYER_KEY | index as u64;
        self.book.repair(key);
        self.adopted.remove(&key);
        self.taken.retain(|_, k| *k != key);
    }

    /// Forget the player's cars `0..len` but `index`, whose record and names become car 0's.
    pub(crate) fn keep_only_player_car(&mut self, index: usize, len: usize) {
        (0..len).filter(|&k| k != index).for_each(|k| self.forget_player_car(k));
        if index == 0 {
            return;
        }
        let (from, to) = (PLAYER_KEY | index as u64, PLAYER_KEY);
        if let Some(record) = self.book.repair(from) {
            self.book.put(to, record);
        }
        if let Some(model) = self.adopted.remove(&from) {
            self.adopted.insert(to, model);
        }
        self.taken.values_mut().filter(|k| **k == from).for_each(|k| *k = to);
    }

    /// Take each named car's state before the step.
    pub(crate) fn before_step(&mut self, physics: &mut PhysicsWorld) {
        let (records, book, told) = (self.mode == DamageMode::Record, &self.book, &self.told);
        let dents = |key| if records { book.settled(key).to_vec() } else { told.get(&key).cloned().unwrap_or_default() };
        self.crumple.begin(physics, self.named.iter().filter_map(|(key, n)| Some((n.collider, n.car.crush?, n.half_height, dents(*key)))));
        self.book.as_it_folds = self.crumple.on();
        for n in self.named.values_mut() {
            n.before = physics.bodies.get(n.body).filter(|b| b.is_enabled()).map(|b| Before {
                linvel: b.linvel(),
                angvel: b.angvel(),
                mprops: b.mass_properties().clone(),
            });
        }
    }

    /// Measure the step's contacts between named cars, keep or hold them, forget the names.
    pub(crate) fn after_step(&mut self, physics: &PhysicsWorld) {
        for (&key, n) in self.named.iter().filter(|_| self.mode != DamageMode::Fold) {
            let Some(b1) = &n.before else { continue };
            for pair in physics.narrow_phase.contact_pairs_with(n.collider) {
                if !pair.has_any_active_contact() {
                    continue;
                }
                let first = pair.collider1 == n.collider;
                let other = if first { pair.collider2 } else { pair.collider1 };
                let Some(&other_key) = self.by_collider.get(&other) else {
                    // Not a named car: the fixed world, or a body the record leaves out.
                    if physics.colliders.get(other).is_some_and(|c| is_fixed_world(physics, c))
                        && let Some(step) = measure_world(physics, pair, (n, b1), first, self.crumple.met(pair.collider1, pair.collider2))
                    {
                        self.steps.push(step);
                    }
                    continue;
                };
                // Each pair once, from its lower key.
                if other_key <= key {
                    continue;
                }
                let m = &self.named[&other_key];
                let Some(b2) = &m.before else { continue };
                // Rapier's first collider pushes along -normal: order the pair as it does.
                let (n1, s1, n2, s2) = if pair.collider1 == n.collider { (n, b1, m, b2) } else { (m, b2, n, b1) };
                if let Some(step) = measure(physics, pair, (n1, s1), (n2, s2), self.crumple.met(pair.collider1, pair.collider2)) {
                    self.steps.push(step);
                }
            }
        }
        let mut skins: BTreeMap<u64, Vec<Dent>> = BTreeMap::new();
        if self.mode == DamageMode::Record {
            for (collider, dent) in self.crumple.skins(physics) {
                if let Some(&key) = self.by_collider.get(&collider) {
                    skins.entry(key).or_default().push(dent);
                }
            }
        }
        self.named.clear();
        self.by_collider.clear();
        if self.mode == DamageMode::Record {
            for s in std::mem::take(&mut self.steps) {
                self.book.feed(self.clock, &s);
            }
            self.book.settle(self.clock);
            self.book.skin(skins, self.clock);
        }
        self.clock = self.clock.wrapping_add(1);
    }

    /// The contacts measured since the last call (`DamageMode::Measure`).
    pub fn take_steps(&mut self) -> Vec<PairStep> {
        std::mem::take(&mut self.steps)
    }
}

/// Points outside this step's solver set may still carry the last step's
/// impulse. Counting one twice makes a parting pair sound like another blow.
pub(crate) fn solved_points(manifold: &ContactManifold) -> impl Iterator<Item = &rapier3d::parry::query::TrackedContact<ContactData>> {
    manifold.data.solver_contacts.iter().filter_map(|c| manifold.points.get(c.contact_indices()[0] as usize))
}

/// Separate the work of restitution from the solver's positional correction.
/// Keep the measured impulse itself for force and momentum reports.
fn lost_energy(p: f64, u: f64, k: f64, a: &Collider, b: &Collider) -> f64 {
    if u <= PRESS_SPEED_MPS || k <= 0.0 {
        return 0.0;
    }
    let e = CoefficientCombineRule::combine(a.restitution(), b.restitution(), a.restitution_combine_rule(), b.restitution_combine_rule());
    let physical = p.min((1.0 + f64::from(e)) * u / k);
    (physical * u - 0.5 * k * physical * physical).max(0.0)
}

/// One contact pair's step, from Rapier's impulses after it and the bodies before it. `met`:
/// where and how wide, when a crumple zone knows (crumple.rs). The solver may load one of four
/// even points for all, and a wide flat hit would then dent off to a side.
fn measure(physics: &PhysicsWorld, pair: &ContactPair, (n1, s1): (&Named, &Before), (n2, s2): (&Named, &Before), met: Option<(DVec3, f64)>) -> Option<PairStep> {
    let c1 = physics.colliders.get(pair.collider1)?;
    let mut impulse = 0.0_f32;
    let mut at = Vector::ZERO;
    let mut normal = Vector::ZERO;
    let mut points: Vec<Vector> = Vec::new();
    for manifold in pair.solver_manifolds() {
        for p in solved_points(manifold) {
            let j = p.data.impulse;
            if !(j > 0.0) {
                continue;
            }
            let world = *c1.position() * manifold.subshape_pos1().map_or(p.local_p1, |part| *part * p.local_p1);
            impulse += j;
            at += world * j;
            normal += manifold.data.normal * j;
            points.push(world);
        }
    }
    if !(impulse > 0.0) {
        return None;
    }
    let at = at / impulse;
    let normal = normal.normalize_or_zero();
    if normal == Vector::ZERO {
        return None;
    }
    let (com1, com2) = (s1.mprops.world_com, s2.mprops.world_com);
    let v1 = s1.linvel + s1.angvel.cross(at - com1);
    let v2 = s2.linvel + s2.angvel.cross(at - com2);
    let closing = (v1 - v2).dot(normal);
    let k = inverse_mass_at(&s1.mprops, com1, at, normal) + inverse_mass_at(&s2.mprops, com2, at, normal);
    let (p, u, k) = (f64::from(impulse), f64::from(closing), f64::from(k));
    let energy = lost_energy(p, u, k, c1, physics.colliders.get(pair.collider2)?);
    // The width across the push: the contact points' spread along the level line across it.
    let up = Vector::Y;
    let across = normal.cross(up).try_normalize().unwrap_or(Vector::X);
    let (lo, hi) = points.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), q| {
        let s = q.dot(across);
        (lo.min(s), hi.max(s))
    });
    let (at, width) = met.unwrap_or((DVec3::from(at.to_array().map(f64::from)), f64::from((hi - lo).max(0.0))));
    let normal = DVec3::from(normal.to_array().map(f64::from));
    // the other surface's slide across each car this step (world frame): their relative
    // velocity at the contact, the part along the push taken out
    let rel = DVec3::from((v2 - v1).to_array().map(f64::from));
    let slid = (rel - normal * rel.dot(normal)) * FIXED_STEP_S;
    let local = |named: &Named, inward: DVec3, slide: DVec3| -> Option<(DVec3, DVec3, DVec3)> {
        let b = physics.bodies.get(named.body)?;
        let t = DVec3::from(b.translation().to_array().map(f64::from));
        let r = DQuat::from_array(b.rotation().to_array().map(f64::from)).inverse();
        Some((model_point(r * (at - t), named.half_height), r * inward, r * slide))
    };
    // The first body is pushed along -normal, the second along +normal.
    let (p1, d1, s1) = local(n1, -normal, slid)?;
    let (p2, d2, s2) = local(n2, normal, -slid)?;
    Some(PairStep {
        cars: [n1.car, n2.car],
        point: [p1, p2],
        inward: [d1, d2],
        width_m: width,
        impulse_ns: p,
        closing_mps: u,
        energy_j: energy,
        slide: [s1, s2],
    })
}

/// One step of a car's body against the fixed world (`first`: the car is Rapier's first
/// collider), from Rapier's impulses after it and the car before it. Only the manifolds that
/// push the car across, not up (`CARRY_COS`), count. The world is immovable: the pair's
/// inverse mass is the car's alone.
fn measure_world(physics: &PhysicsWorld, pair: &ContactPair, (n, s): (&Named, &Before), first: bool, met: Option<(DVec3, f64)>) -> Option<PairStep> {
    let c1 = physics.colliders.get(pair.collider1)?;
    let (mut impulse, mut at, mut push) = (0.0_f32, Vector::ZERO, Vector::ZERO);
    let mut points: Vec<Vector> = Vec::new();
    for manifold in pair.solver_manifolds() {
        // The first collider is pushed along -normal.
        let on_car = if first { -manifold.data.normal } else { manifold.data.normal };
        if f64::from(on_car.y.abs()) > CARRY_COS {
            continue;
        }
        for p in solved_points(manifold) {
            let j = p.data.impulse;
            if !(j > 0.0) {
                continue;
            }
            let world = *c1.position() * manifold.subshape_pos1().map_or(p.local_p1, |part| *part * p.local_p1);
            impulse += j;
            at += world * j;
            push += on_car * j;
            points.push(world);
        }
    }
    if !(impulse > 0.0) {
        return None;
    }
    let at = at / impulse;
    let push = push.normalize_or_zero();
    if push == Vector::ZERO {
        return None;
    }
    let com = s.mprops.world_com;
    // Closing: the car's velocity into the push (the world does not move).
    let v = s.linvel + s.angvel.cross(at - com);
    let closing = -v.dot(push);
    // the world's slide across the car: the car's velocity there, reversed, off the push
    let slid = DVec3::from((-(v + push * closing)).to_array().map(f64::from)) * FIXED_STEP_S;
    let k = inverse_mass_at(&s.mprops, com, at, push);
    let (p, u, k) = (f64::from(impulse), f64::from(closing), f64::from(k));
    let energy = lost_energy(p, u, k, c1, physics.colliders.get(pair.collider2)?);
    let across = push.cross(Vector::Y).try_normalize().unwrap_or(Vector::X);
    let (lo, hi) = points.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), q| (lo.min(q.dot(across)), hi.max(q.dot(across))));
    let b = physics.bodies.get(n.body)?;
    let t = DVec3::from(b.translation().to_array().map(f64::from));
    let r = DQuat::from_array(b.rotation().to_array().map(f64::from)).inverse();
    let (at, width) = met.unwrap_or((DVec3::from(at.to_array().map(f64::from)), f64::from((hi - lo).max(0.0))));
    let push = DVec3::from(push.to_array().map(f64::from));
    Some(PairStep {
        cars: [n.car, CarRef::world()],
        point: [model_point(r * (at - t), n.half_height), DVec3::ZERO],
        inward: [r * push, DVec3::ZERO],
        width_m: width,
        impulse_ns: p,
        closing_mps: u,
        energy_j: energy,
        slide: [r * slid, DVec3::ZERO],
    })
}

/// A contact the server applied between two authoritative worlds
/// (`vehicle::resolve_peer_contact_hit`), as a step of the record. `a` is pushed along
/// -`normal`, `b` along +`normal`.
pub fn peer_step(
    (a, wa, ra): (&Vehicle, &PhysicsWorld, CarRef),
    (b, wb, rb): (&Vehicle, &PhysicsWorld, CarRef),
    hit: &crate::vehicle::PeerHit,
) -> Option<PairStep> {
    let at = DVec3::from(hit.at.to_array().map(f64::from));
    let normal = DVec3::from(hit.normal.to_array().map(f64::from));
    let local = |car: &Vehicle, physics: &PhysicsWorld, inward: DVec3| -> Option<(DVec3, DVec3)> {
        let body = physics.bodies.get(car.body)?;
        let t = DVec3::from(body.translation().to_array().map(f64::from));
        let r = DQuat::from_array(body.rotation().to_array().map(f64::from)).inverse();
        Some((model_point(r * (at - t), car.spec.height / 2.0), r * inward))
    };
    let (pa, da) = local(a, wa, -normal)?;
    let (pb, db) = local(b, wb, normal)?;
    Some(PairStep {
        cars: [ra, rb],
        point: [pa, pb],
        inward: [da, db],
        width_m: f64::from(hit.width_m),
        impulse_ns: f64::from(hit.magnitude),
        closing_mps: f64::from(hit.closing),
        energy_j: if f64::from(hit.closing) > PRESS_SPEED_MPS { hit.energy_j() } else { 0.0 },
        // (the server's contact carries no slide: its scuffs are drawn without one)
        slide: [DVec3::ZERO; 2],
    })
}
