//! (`--car-openings`) Every door, trunk and bonnet of a vehicle as one thing that opens: a state
//! with weight, a stop and a latch, fed by the rig's `openings` (`vehicle_rig`). No body is named
//! here; a new car needs its model and its profile.
//!
//! The cook tags each opening's node with a part ([`part_of`]); `agents_openings.wgsl` moves those
//! vertices by the rows [`Store::rows`] writes, so the glass, mirror, card and handle under the
//! node go with it, and every pass that runs the agents' pose (colour, shadows) sees it open.

use crate::vehicle_rig::{Opening, Rig, Side};
use eo_data::vehicle_profile::OpeningKind;
use glam::{DQuat, DVec3, Mat4, Vec3};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

/// The node names that open. The place in this list is the opening's slot in the shader's rows.
pub const NODES: [&str; SLOTS] = ["Door_FL", "Door_FR", "Door_RL", "Door_RR", "Door_RearL", "Door_RearR", "Door_Slide", "Trunk", "Hood"];
pub const SLOTS: usize = 9;
/// The first vertex part of slot 1. Slot 0 (the driver's door) keeps its own part, 9.
pub const PART_FIRST: u32 = 200;
/// Cars that can hold an open part at once: each takes [`SLOTS`] matrices of the joint palette.
pub const CARS: usize = 4;
/// Rows of the palette all the cars take together.
pub const ROWS: usize = CARS * SLOTS * 3;
/// Where a car's place (1..=CARS) sits in its instance's `clip`.
pub const CLIP_SHIFT: u32 = 28;

/// The time a hand takes from the side to the handle, s. No part moves before it has passed.
pub const HAND_S: f32 = 0.45;
/// How near the standing mark the player must be for the part to take F, m.
const REACH_M: f32 = 0.8;
/// The standing mark in front of the hand's point, m (the standing reach's wrists).
pub const STAND_M: f32 = 0.52;
/// A push slower than this at the seal does not catch the latch, travel a second.
const LATCH_SPEED: f32 = 0.35;
/// The share of a lid's travel where its struts carry its weight.
const BALANCE: f32 = 0.35;
const STEP_S: f32 = 1.0 / 120.0;

static ON: AtomicBool = AtomicBool::new(false);
/// Where [`reserve`] put the openings' rows in the palette; 0: nowhere.
static FIRST: AtomicUsize = AtomicUsize::new(0);

/// The palette row the live rows are written at.
pub fn first_row() -> Option<usize> {
    Some(FIRST.load(Ordering::Relaxed)).filter(|&r| r > 0)
}

pub fn set_on(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The slot of the node `name`. A tailgate is the trunk.
pub fn slot_of(name: &str) -> Option<usize> {
    let name = if name == "Tailgate" { "Trunk" } else { name };
    NODES.iter().position(|n| *n == name)
}

/// The vertex part the cook gives the node `name` and all under it. None for the driver's door,
/// which the cook tags already.
pub fn part_of(name: &str) -> Option<u32> {
    slot_of(name).filter(|&s| s > 0).map(|s| PART_FIRST + s as u32 - 1)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    /// Shut and caught.
    #[default]
    Latched,
    /// Against the seal but not caught.
    Closed,
    Opening,
    Open,
    Closing,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// The catch let go.
    Unlatched,
    /// The end of the travel, at this speed (travel a second).
    Stopped(f32),
    /// The catch caught, at this speed.
    Latched(f32),
}

/// How one part moves under its own weight and a hand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Motion {
    /// A door on a hinge: swung, stopped by its check strap.
    Swing { mass_kg: f32 },
    /// A sliding door: pushed along its rail, heavier to start.
    Slide { mass_kg: f32 },
    /// A lid on gas struts: lifted to the balance, then carried; pulled down to it, then falls.
    Strut,
}

impl Motion {
    pub fn of(kind: OpeningKind, leaf_m2: f32) -> Self {
        // a leaf's weight from its size: a saloon's front door near 25 kg, a van's slider near 45
        match kind {
            OpeningKind::Door => Self::Swing { mass_kg: (leaf_m2 * 20.0).clamp(14.0, 60.0) },
            OpeningKind::Slide => Self::Slide { mass_kg: (leaf_m2 * 22.0).clamp(20.0, 70.0) },
            OpeningKind::Trunk | OpeningKind::Bonnet => Self::Strut,
        }
    }
}

/// How far a crash has taken a part, by the energy of the hit beside it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Damage {
    #[default]
    Sound,
    /// Will not latch: it swings with the car.
    Loose,
    /// A hinge gone: it droops from the other.
    Hanging,
    /// Off the car: it lies where it fell.
    Off,
}

/// The energies of a hit that loosen a part, break a hinge and take it off, J (FEEL's crash record).
pub const LOOSE_J: f32 = 25_000.0;
pub const HANGING_J: f32 = 55_000.0;
pub const OFF_J: f32 = 90_000.0;
/// The droop of a part on one hinge, rad.
const DROOP_RAD: f32 = 0.14;

#[derive(Clone, Copy, Debug, Default)]
pub struct State {
    pub damage: Damage,
    /// The push of the car's own motion on a loose part, travel a second squared.
    push: f32,
    /// A part that is off: its place in the car's body frame now.
    pub lying: Option<Mat4>,
    /// 0 shut, 1 at the stop.
    pub t: f32,
    /// Travel a second.
    pub v: f32,
    pub phase: Phase,
    /// Time left before the hand has the handle.
    wait: f32,
}

impl State {
    /// A hand sets off for the part: it moves toward `open` once `hand_s` has passed.
    pub fn command(&mut self, open: bool, hand_s: f32) {
        self.wait = hand_s.max(0.0);
        self.phase = match (open, self.phase) {
            (true, Phase::Open) if self.t >= 1.0 => Phase::Open,
            (true, _) => Phase::Opening,
            (false, Phase::Latched) => Phase::Latched,
            (false, _) => Phase::Closing,
        };
    }

    /// Open or on the way there: the next F shuts it.
    pub fn opened(&self) -> bool {
        matches!(self.phase, Phase::Opening | Phase::Open)
    }

    pub fn step(&mut self, motion: Motion, dt: f32, events: &mut Vec<Event>) {
        let mut left = dt.clamp(0.0, 0.25);
        if self.damage >= Damage::Hanging {
            return;
        }
        while self.damage == Damage::Loose && left > 1e-6 {
            // nothing holds it: it swings between its seal and its stop
            let h = left.min(STEP_S);
            left -= h;
            self.v += (self.push - 1.2 * self.v) * h;
            self.t += self.v * h;
            if !(0.0..=1.0).contains(&self.t) {
                self.t = self.t.clamp(0.0, 1.0);
                if self.v.abs() > 0.3 {
                    events.push(Event::Stopped(self.v.abs()));
                }
                self.v *= -0.3;
            }
            self.phase = Phase::Open;
        }
        while left > 1e-6 {
            let h = left.min(STEP_S);
            left -= h;
            if !matches!(self.phase, Phase::Opening | Phase::Closing) {
                return;
            }
            if self.wait > 0.0 {
                self.wait -= h;
                continue;
            }
            self.substep(motion, h, events);
        }
    }

    fn substep(&mut self, motion: Motion, h: f32, events: &mut Vec<Event>) {
        let opening = self.phase == Phase::Opening;
        if opening && self.t <= 0.0 && self.v == 0.0 {
            events.push(Event::Unlatched);
        }
        // the hand as a damped spring toward a point past the end, so the part arrives moving
        let spring = |to: f32, omega: f32, zeta: f32, s: &Self| omega * omega * (to - s.t) - 2.0 * zeta * omega * s.v;
        let accel = match motion {
            Motion::Swing { mass_kg } => {
                let omega = 6.5 * (25.0 / mass_kg).sqrt();
                spring(if opening { 1.08 } else { -0.35 }, omega, 0.8, self)
            }
            Motion::Slide { mass_kg } => {
                let omega = 6.0 * (30.0 / mass_kg).sqrt();
                spring(if opening { 1.08 } else { -0.3 }, omega, 0.95, self)
            }
            Motion::Strut if opening && self.t < BALANCE => spring(BALANCE + 0.2, 5.0, 0.8, self),
            Motion::Strut if opening => 2.6 - 3.0 * self.v,
            Motion::Strut if self.t > BALANCE => spring(BALANCE - 0.2, 5.0, 0.8, self),
            Motion::Strut => -4.0 - 0.6 * self.v,
        };
        self.v += accel * h;
        self.t += self.v * h;
        if opening && self.t >= 1.0 {
            let hit = self.v;
            self.t = 1.0;
            if hit > 0.15 {
                events.push(Event::Stopped(hit));
                // the stop gives a little back
                self.v = -0.12 * hit;
            } else {
                self.v = 0.0;
                self.phase = Phase::Open;
            }
        } else if opening && self.t > 0.985 && self.v.abs() < 0.03 {
            self.t = 1.0;
            self.v = 0.0;
            self.phase = Phase::Open;
        } else if !opening && self.t <= 0.0 {
            let hit = -self.v;
            self.t = 0.0;
            self.v = 0.0;
            if hit >= LATCH_SPEED {
                self.phase = Phase::Latched;
                events.push(Event::Latched(hit));
            } else {
                self.phase = Phase::Closed;
            }
        }
    }
}

/// One thing that opens on one car, with the points a player and a solid need.
#[derive(Clone, Debug)]
pub struct Part {
    pub slot: usize,
    pub opening: Opening,
    pub motion: Motion,
    /// Where the hand takes it, shut, body space.
    pub hand: Vec3,
    /// Unit, level: the way out of the body from the hand's point.
    pub out: Vec3,
    /// The leaf's corners shut, body space (a box, for solids).
    pub shut: (Vec3, Vec3),
}

impl Part {
    /// `size`: the drawn body's bounds.
    pub fn new(opening: &Opening, size: (Vec3, Vec3)) -> Option<Self> {
        let slot = slot_of(&opening.node)?;
        if opening.hinge.is_none() && opening.slide.len() < 2 {
            return None;
        }
        let (lo, hi) = size;
        let pivot = opening.pivot;
        let lid = matches!(opening.kind, OpeningKind::Trunk | OpeningKind::Bonnet);
        // a leaf of a rear pair swings about an upright hinge at the back of the car
        let rear = !lid && pivot.z < lo.z * 0.6 && opening.slide.is_empty();
        let sign = match opening.side {
            Side::Right => -1.0,
            _ => 1.0,
        };
        let (out, hand, shut) = if lid {
            let back = opening.kind == OpeningKind::Trunk;
            let edge = if back { lo.z } else { hi.z };
            let half = (hi.x.min(-lo.x) * 0.8).max(0.3);
            // the catch and the lip: the middle of the lid's free edge, a little above its lowest
            let (y, edge) = match opening.bounds {
                Some((a, b)) => (a.y + 0.03, if back { a.z } else { b.z }),
                None => (if back { pivot.y - 0.1 } else { pivot.y - 0.15 }, edge),
            };
            (
                Vec3::new(0.0, 0.0, if back { -1.0 } else { 1.0 }),
                Vec3::new(0.0, y, edge),
                (Vec3::new(-half, pivot.y - 0.08, edge.min(pivot.z)), Vec3::new(half, pivot.y + 0.04, edge.max(pivot.z))),
            )
        } else if rear {
            let free = opening.handle.unwrap_or(Vec3::new(sign * 0.12, pivot.y - 0.25, lo.z));
            let x = (pivot.x, free.x);
            (
                Vec3::NEG_Z,
                free,
                (Vec3::new(x.0.min(x.1), pivot.y - 0.8, lo.z - 0.02), Vec3::new(x.0.max(x.1), pivot.y + 0.6, lo.z + 0.1)),
            )
        } else {
            let side = if pivot.x.abs() > 0.3 { pivot.x } else { sign * hi.x.min(-lo.x) };
            let hand = opening.handle.unwrap_or_else(|| {
                let at = opening.window.map_or(pivot - Vec3::Z * 0.8, |(a, b)| (a + b) * 0.5 - Vec3::Z * 0.35);
                Vec3::new(side, pivot.y + 0.35, at.z)
            });
            // from the hinge (a slider: from a metre ahead of the hand) back past the handle
            let front = if opening.slide.is_empty() { pivot.z } else { hand.z + 1.0 };
            (
                Vec3::X * sign,
                hand,
                (
                    Vec3::new(side.abs() * sign - 0.08, lo.y.max(0.0) + 0.25, hand.z.min(front) - 0.1),
                    Vec3::new(side.abs() * sign + 0.08, opening.window.map_or(hand.y + 0.4, |w| w.1.y), hand.z.max(front)),
                ),
            )
        };
        let extent = shut.1 - shut.0;
        let area = extent.y.max(extent.x.min(extent.z)) * extent.x.max(extent.z);
        Some(Self { slot, motion: Motion::of(opening.kind, area), opening: opening.clone(), hand, out, shut })
    }

    /// Where the leaf's vertices are, body space, as `state` has it.
    pub fn matrix(&self, state: &State) -> Mat4 {
        if let Some(lying) = state.lying {
            return lying;
        }
        let m = self.opening.transform(state.t);
        if state.damage != Damage::Hanging {
            return m;
        }
        // one hinge holds: the free edge drops, about the car's length (a lid: its width)
        let axis = if matches!(self.opening.kind, OpeningKind::Trunk | OpeningKind::Bonnet) { Vec3::Z } else { Vec3::X };
        let pivot = self.opening.pivot;
        let way = if axis == Vec3::X { (self.hand.z - pivot.z).signum() } else { 1.0 };
        Mat4::from_translation(pivot) * Mat4::from_quat(glam::Quat::from_axis_angle(axis, way * DROOP_RAD)) * Mat4::from_translation(-pivot) * m
    }

    /// The box round the leaf as `state` has it, body space.
    pub fn box_of(&self, state: &State) -> (Vec3, Vec3) {
        self.box_under(self.matrix(state))
    }

    fn box_under(&self, m: Mat4) -> (Vec3, Vec3) {
        let (lo, hi) = self.shut;
        (0..8)
            .map(|i| m.transform_point3(Vec3::new(if i & 1 == 0 { lo.x } else { hi.x }, if i & 2 == 0 { lo.y } else { hi.y }, if i & 4 == 0 { lo.z } else { hi.z })))
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(a, b), p| (a.min(p), b.max(p)))
    }

    /// The box round the leaf at `t`, body space.
    pub fn open_box(&self, t: f32) -> (Vec3, Vec3) {
        self.box_under(self.opening.transform(t))
    }

    /// The hand's point at `t`.
    pub fn hand_at(&self, t: f32) -> Vec3 {
        self.opening.transform(t).transform_point3(self.hand)
    }

    pub fn label(&self, open: bool) -> &'static str {
        let shut = !open;
        match self.opening.kind {
            OpeningKind::Trunk if shut => "Close trunk",
            OpeningKind::Trunk => "Open trunk",
            OpeningKind::Bonnet if shut => "Close bonnet",
            OpeningKind::Bonnet => "Open bonnet",
            _ if shut => "Close door",
            _ => "Open door",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Car {
    pub parts: Vec<(Part, State)>,
}

impl Car {
    pub fn of(rig: &Rig) -> Self {
        Self { parts: rig.openings.values().filter_map(|o| Some((Part::new(o, rig.size)?, State::default()))).collect() }
    }

    /// The part in `slot`, scripted to `t` (a get-in or get-out works the door): its catch is
    /// heard as it leaves and as it meets the seal.
    pub fn set(&mut self, slot: usize, t: f32) -> Option<Event> {
        let (_, s) = self.parts.iter_mut().find(|(p, _)| p.slot == slot)?;
        let t = t.clamp(0.0, 1.0);
        let event = match (s.t > 0.0, t > 0.0) {
            (false, true) => Some(Event::Unlatched),
            (true, false) => Some(Event::Latched(1.0)),
            _ => None,
        };
        s.t = t;
        s.v = 0.0;
        s.wait = 0.0;
        s.phase = if t > 0.0 { Phase::Open } else { Phase::Latched };
        event
    }

    /// Something (a car, a wall) strikes the open leaf in `slot`, pushing its hand's point along
    /// `push` (body space, m/s): pushed toward the seal it shuts, the other way it is thrown to
    /// its stop. A shut part is the body's own and takes no hit.
    pub fn hit(&mut self, slot: usize, push: Vec3) -> bool {
        let Some((part, s)) = self.parts.iter_mut().find(|(p, s)| p.slot == slot && s.t > 0.02) else { return false };
        let closing = part.hand_at(s.t - 0.02) - part.hand_at(s.t);
        let along = push.dot(closing.normalize_or_zero());
        if along.abs() < 0.3 {
            return false;
        }
        let open = along < 0.0;
        s.command(open, 0.0);
        s.v = (if open { along.abs() } else { -along.abs() }).clamp(-3.0, 3.0);
        true
    }

    /// A crash's hit of `energy_j` centred at `at` (body space) within `radius`: the nearest part
    /// there is loosened, hung or taken off; never made better. Its slot and what it is now.
    pub fn strike(&mut self, at: Vec3, radius: f32, energy_j: f32) -> Option<(usize, Damage)> {
        let to = if energy_j >= OFF_J { Damage::Off } else if energy_j >= HANGING_J { Damage::Hanging } else if energy_j >= LOOSE_J { Damage::Loose } else { return None };
        let near = |p: &Part, s: &State| {
            let (lo, hi) = p.box_of(s);
            at.clamp(lo, hi).distance(at)
        };
        let (d, part, state) = self.parts.iter_mut().map(|(p, s)| (near(p, s), p, s)).min_by(|a, b| a.0.total_cmp(&b.0))?;
        if d > radius || to <= state.damage {
            return None;
        }
        state.damage = to;
        // sprung off its catch
        state.t = state.t.max(if to == Damage::Loose { 0.08 } else { 0.25 });
        state.phase = Phase::Open;
        Some((part.slot, to))
    }

    /// The car moves off: whoever drives, its doors swing shut. Lids stay as left.
    pub fn drive_off(&mut self) {
        for (p, s) in &mut self.parts {
            if s.t > 0.0 && s.damage == Damage::Sound && matches!(p.opening.kind, OpeningKind::Door | OpeningKind::Slide) && s.phase != Phase::Closing {
                s.command(false, 0.0);
            }
        }
    }

    /// The car's own acceleration (body space, m/s²) on what hangs loose.
    pub fn sway(&mut self, accel: Vec3) {
        for (p, s) in self.parts.iter_mut().filter(|(_, s)| s.damage == Damage::Loose) {
            let way = (p.hand_at((s.t + 0.02).min(1.0)) - p.hand_at((s.t - 0.02).max(0.0))).normalize_or_zero();
            s.push = (-accel.dot(way) * 1.2).clamp(-12.0, 12.0);
        }
    }

    /// Something is off its seal or on its way.
    pub fn open(&self) -> bool {
        self.parts.iter().any(|(_, s)| s.t > 0.0 || s.damage != Damage::Sound || matches!(s.phase, Phase::Opening | Phase::Closing))
    }

    /// The part F works for feet at `feet` (body space), and whether it opens. The driver's door
    /// is left to getting in; passenger doors answer only close to their handle.
    pub fn pick(&self, feet: Vec3) -> Option<(usize, bool)> {
        self.parts
            .iter()
            .enumerate()
            .filter(|(_, (p, s))| p.slot != 0 && (p.slot != 1 || s.opened()))
            .filter_map(|(i, (p, s))| {
                let open = !s.opened();
                // an open leaf is taken where it now is
                let at = p.hand_at(s.t);
                let flat = |v: Vec3| Vec3::new(v.x, 0.0, v.z);
                // the mark it was opened from shuts it too, not only the one by the open leaf
                let mut d = flat(feet - (p.hand + p.out * STAND_M)).length();
                if s.t > 0.5 {
                    d = d.min(flat(feet - Self::outside(p, at)).length());
                }
                // a shut rear door leaves the walker who is nearer a front handle to get in by it
                let front = !s.opened() && p.slot > 1 && self.parts.iter()
                    .filter(|(f, _)| f.slot <= 1 && f.out.dot(p.out) > 0.9)
                    .any(|(f, _)| flat(feet - f.hand).length() < flat(feet - p.hand).length());
                (!front && d < REACH_M && flat(feet - p.hand).dot(p.out) > 0.1).then_some((i, open, d))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(i, open, _)| (i, open))
    }

    /// The standing mark for a part whose hand point is now at `at`.
    pub fn outside(part: &Part, at: Vec3) -> Vec3 {
        // a lid's lip rises over the head: the hand takes it from the shut mark
        match part.opening.kind {
            OpeningKind::Trunk | OpeningKind::Bonnet => part.hand + part.out * STAND_M,
            _ => at + part.out * STAND_M,
        }
    }
}

/// Every car the player has worked a part of, by the player's vehicle index.
#[derive(Default)]
pub struct Store {
    pub cars: BTreeMap<usize, Car>,
    /// What F would do now, or why it does nothing (the HUD's line).
    pub prompt: Option<&'static str>,
    /// Time left on a line that outlasts the frame it was said in, s.
    pub said: f32,
    /// Parts that are off their cars, in the world.
    pub fallen: Vec<Fallen>,
    /// Latches, stops and unlatchings since SOUND last took them: vehicle, slot, event.
    events: Vec<(usize, usize, Event)>,
}

/// A part that is off: its box's middle in the world, how it moves and how it lies.
#[derive(Clone, Copy, Debug)]
pub struct Fallen {
    pub index: usize,
    pub slot: usize,
    pub at: DVec3,
    pub vel: DVec3,
    pub turn: DQuat,
    /// rad/s
    pub spin: DVec3,
    /// Half its box, world metres.
    pub half: DVec3,
    /// The box's middle in the body, unscaled.
    pub middle: Vec3,
    pub ground: f64,
    pub resting: bool,
}

impl Fallen {
    pub fn step(&mut self, dt: f64) {
        let mut left = dt.clamp(0.0, 0.25);
        while !self.resting && left > 1e-6 {
            let h = left.min(1.0 / 120.0);
            left -= h;
            self.vel.y -= 9.81 * h;
            self.at += self.vel * h;
            self.turn = (DQuat::from_scaled_axis(self.spin * h) * self.turn).normalize();
            // the thinnest side ends up down
            let thin = if self.half.x <= self.half.y && self.half.x <= self.half.z { DVec3::X } else if self.half.y <= self.half.z { DVec3::Y } else { DVec3::Z };
            let floor = self.ground + self.half.min_element();
            if self.at.y <= floor {
                self.at.y = floor;
                self.vel = DVec3::new(self.vel.x * 0.9, -0.2 * self.vel.y, self.vel.z * 0.9);
                self.spin *= 0.7;
                let normal = self.turn * thin;
                let up = if normal.y < 0.0 { -DVec3::Y } else { DVec3::Y };
                self.turn = (DQuat::IDENTITY.slerp(DQuat::from_rotation_arc(normal.normalize(), up), (8.0 * h).min(1.0)) * self.turn).normalize();
                if self.vel.length() < 0.25 && (self.turn * thin).y.abs() > 0.995 {
                    self.resting = true;
                    self.vel = DVec3::ZERO;
                }
            }
        }
    }

    /// The leaf's vertices in the body frame of a car now at `datum`, turned `car`.
    pub fn in_body(&self, datum: DVec3, car: DQuat, scale: f64) -> Mat4 {
        let back = car.inverse();
        let at = (back * (self.at - datum)) / scale;
        Mat4::from_translation(at.as_vec3()) * Mat4::from_quat((back * self.turn).as_quat()) * Mat4::from_translation(-self.middle)
    }
}

impl Store {
    /// Parts newly off leave their cars, and all that are off move and are placed against their
    /// car's frame now. `car`: a vehicle's datum, turn and velocity in the world.
    pub fn fall(&mut self, dt: f64, scale: f64, car: impl Fn(usize) -> Option<(DVec3, DQuat, DVec3)>) {
        for (&index, c) in &mut self.cars {
            let Some((datum, turn, vel)) = car(index) else { continue };
            for (p, s) in c.parts.iter_mut().filter(|(_, s)| s.damage == Damage::Off) {
                if !self.fallen.iter().any(|f| f.index == index && f.slot == p.slot) {
                    // the leaf's own box and turn: it lies down on its broad side
                    let (lo, hi) = p.shut;
                    let middle = (lo + hi) * 0.5;
                    let posed = p.opening.transform(s.t);
                    let leaf = posed.to_scale_rotation_translation().1.as_dquat();
                    self.fallen.push(Fallen {
                        index, slot: p.slot, at: datum + turn * (posed.transform_point3(middle).as_dvec3() * scale), vel: vel + turn * p.out.as_dvec3() * 1.6 + DVec3::Y * 1.5,
                        turn: (turn * leaf).normalize(), spin: turn * DVec3::new(p.out.z as f64 * 2.5, 0.8, -p.out.x as f64 * 2.5),
                        half: (hi - lo).as_dvec3() * 0.5 * scale, middle, ground: datum.y, resting: false,
                    });
                }
                if let Some(f) = self.fallen.iter_mut().find(|f| f.index == index && f.slot == p.slot) {
                    f.step(dt);
                    s.lying = Some(f.in_body(datum, turn, scale));
                }
            }
        }
    }

    /// A vehicle that is gone, or another one in its place.
    pub fn forget(&mut self, index: usize) {
        self.cars.remove(&index);
        self.fallen.retain(|f| f.index != index);
    }

    pub fn step(&mut self, dt: f32) {
        let mut happened = Vec::new();
        for (&index, car) in &mut self.cars {
            for (part, state) in &mut car.parts {
                state.step(part.motion, dt, &mut happened);
                self.events.extend(happened.drain(..).map(|e| (index, part.slot, e)));
            }
        }
        // unread events never pile up
        let extra = self.events.len().saturating_sub(64);
        self.events.drain(..extra);
    }

    pub fn take_events(&mut self) -> Vec<(usize, usize, Event)> {
        std::mem::take(&mut self.events)
    }

    /// [`Car::set`] on vehicle `index`.
    pub fn set(&mut self, index: usize, slot: usize, t: f32) {
        if let Some(e) = self.cars.get_mut(&index).and_then(|c| c.set(slot, t)) {
            self.events.push((index, slot, e));
        }
    }

    /// The open leaves of vehicle `index` as boxes in its body frame (unscaled), for solids.
    pub fn boxes(&self, index: usize) -> Vec<(Vec3, Vec3)> {
        self.cars.get(&index).map_or_else(Vec::new, |c| c.parts.iter().filter(|(_, s)| s.damage != Damage::Off && s.t > 0.02).map(|(p, s)| p.box_of(s)).collect())
    }

    /// The palette's rows for the open cars among `drawn` (vehicle index, instance), and each
    /// one's place (1..=CARS) for its instance's `clip`. `driver_door`: the transfer's own swing
    /// of a driver's door, which the hand's state never moves.
    pub fn rows(&self, drawn: &[(usize, usize)], driver_door: Option<(usize, f32)>) -> (Vec<[f32; 4]>, Vec<(usize, u32)>) {
        let mut rows = vec![[0.0; 4]; ROWS];
        let mut places = Vec::new();
        for &(index, instance) in drawn {
            let Some(car) = self.cars.get(&index).filter(|c| c.open()) else { continue };
            if places.len() == CARS {
                break;
            }
            let base = places.len() * SLOTS * 3;
            for slot in 0..SLOTS {
                let t = car.parts.iter().find(|(p, _)| p.slot == slot);
                let mut m = t.map_or(Mat4::IDENTITY, |(p, s)| p.matrix(s));
                if slot == 0
                    && let Some((_, open)) = driver_door.filter(|d| d.0 == index)
                    && let Some((p, _)) = t
                {
                    m = p.opening.transform(open);
                }
                for r in 0..3 {
                    rows[base + slot * 3 + r] = m.row(r).to_array();
                }
            }
            places.push((instance, places.len() as u32 + 1));
        }
        (rows, places)
    }
}

/// The running game's store.
pub fn live() -> MutexGuard<'static, Store> {
    static LIVE: Mutex<Store> = Mutex::new(Store { cars: BTreeMap::new(), prompt: None, said: 0.0, fallen: Vec::new(), events: Vec::new() });
    LIVE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The palette with the openings' rows after it and their first row in the closing row's last
/// place (cockpit.rs `bones_with_table` writes that row), and that first row. Off: unchanged.
pub fn reserve(mut bones: Vec<[f32; 4]>) -> Vec<[f32; 4]> {
    FIRST.store(0, Ordering::Relaxed);
    if !on() {
        return bones;
    }
    let mut closing = match bones.last() {
        Some(row) if row[2] == crate::cockpit::MAGIC => bones.pop().unwrap_or_default(),
        // no cockpit table: an empty one
        _ => [bones.len() as f32, 0.0, crate::cockpit::MAGIC, 0.0],
    };
    let first = bones.len();
    bones.resize(first + ROWS, [0.0; 4]);
    closing[3] = first as f32;
    bones.push(closing);
    FIRST.store(first, Ordering::Relaxed);
    bones
}

#[cfg(test)]
#[path = "openings_tests.rs"]
mod tests;
