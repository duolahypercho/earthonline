//! What the moving bodies struck in this frame, for a sound (`--crash-sound`).
//!
//! After each physics step the solver's contacts of the watched bodies (the player's own cars,
//! the traffic promoted to driven bodies, `traffic_contact.rs`, and any other body named with
//! [`Impacts::watch`]: a boat, a train, a bicycle) are read the way `damage.rs` reads them: the
//! normal impulse from Rapier, the closing and slide speeds from the two bodies' velocities
//! before the step. Two short lists come out:
//!
//! - `hits`: a strike, once. Its impulse is gathered over the few steps the blow takes, so a
//!   listener hears one bang and not one per step.
//! - `scrapes`: a contact that goes on sliding, with its press and its speed, every frame it
//!   lasts.
//!
//! A body pressing on something or standing on the ground gives neither. Nothing here changes
//! the world: with the switch off `advance` only runs the caller's own step once.
//!
//! The speeds a strike and a scrape need are the live settings `crash/contacts` (eo-data
//! `scoped`); [`Contacts`] is them as they are now.

use crate::damage::{CARRY_COS, is_fixed_world};
use crate::moving_solids::CYCLIST_USER_DATA;
use crate::tuning::FIXED_STEP_S;
use crate::vehicle::Vehicle;
use crate::world::layer;
use crate::{CollisionWorld, Player, StepInput};
use anyhow::Result;
use eo_data::material_live::LiveRecords;
use eo_data::scoped::Here;
use glam::DVec3;
use rapier3d::prelude::*;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering};

static CRASH_SOUND: AtomicBool = AtomicBool::new(false);

/// (`--crash-sound`) Set before play starts. Off by default.
pub fn set_crash_sound(on: bool) {
    CRASH_SOUND.store(on, Ordering::Relaxed);
}

pub fn crash_sound() -> bool {
    CRASH_SOUND.load(Ordering::Relaxed)
}

/// The settings' record.
pub const RECORD: &str = "crash/contacts";

/// The numbers of the record [`RECORD`], which says what each is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contacts {
    pub hit_mps: f64,
    pub rehit_mps: f64,
    pub slide_mps: f64,
}

impl Contacts {
    /// As `s` has them now, everywhere in the world.
    pub fn of(s: &LiveRecords) -> Result<Self> {
        let get = |name| s.resolve_number(&format!("{RECORD}.{name}"), &Here::default(), f64::NAN);
        Ok(Self { hit_mps: get("hit_mps")?, rehit_mps: get("rehit_mps")?, slide_mps: get("slide_mps")? })
    }
}

/// The table's own.
impl Default for Contacts {
    fn default() -> Self {
        let mut s = LiveRecords::default();
        // As with the cars' numbers, a broken table is an edit to fix.
        s.add_settings().and_then(|()| Self::of(&s)).unwrap_or_else(|e| panic!("{RECORD}: {e:#}"))
    }
}

/// None: the table's own, read at the first frame with the switch on.
static CONTACTS: RwLock<Option<Contacts>> = RwLock::new(None);

/// Judge by these from the next [`Impacts::advance`] on.
pub fn set_contacts(contacts: Contacts) {
    *CONTACTS.write().unwrap_or_else(|e| e.into_inner()) = Some(contacts);
}

fn contacts() -> Contacts {
    let set = *CONTACTS.read().unwrap_or_else(|e| e.into_inner());
    set.unwrap_or_else(|| *CONTACTS.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Contacts::default))
}

/// A pair apart for this long has parted, and strikes closer together than this are one blow
/// unless the later one is much harder. Estimate: a quarter of a second, longer than the
/// chatter of a settling body and shorter than a car takes to come back.
const PART_STEPS: u64 = (0.25 / FIXED_STEP_S) as u64;
/// Inside that time a strike this much faster than the last is heard on its own (a glancing
/// pole, then the wall behind it). Estimate.
const HARDER: f64 = 1.5;
/// A blow's impulse is gathered for at most this many steps (50 ms), or until a step adds under
/// a tenth of it. ITU-R BT.1359 puts the point where late sound is noticed at 125 ms.
const GATHER_STEPS: u32 = 3;
/// A scrape outlives a gap in its contact of this many steps: a rigid body skips along a flat
/// wall, touching on some steps and not on others. Estimate.
const SKIP_STEPS: u64 = 6;

/// What a watched body struck.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Struck {
    /// Another car, a train or a boat's hull.
    Car,
    /// The fixed world: a wall, a building, a kerb's face, the ground's edge.
    Building,
    /// A fixed drawn thing in the street: a pole, a sign, a hydrant, a fence.
    Pole,
    /// Someone on foot or on a bicycle, or a dog.
    Person,
    /// Anything loose.
    Prop,
}

/// One strike.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    /// The pair's number: the scrape that follows carries the same one.
    pub id: u32,
    /// The watched body.
    pub body: RigidBodyHandle,
    pub struck: Struck,
    pub pos: DVec3,
    /// Out of what was struck, into the body.
    pub normal: DVec3,
    /// The contact's own speed over the ground, for the listener's Doppler.
    pub vel: DVec3,
    /// The push along `normal`, N s: the momentum the body lost to it.
    pub impulse_ns: f64,
    pub closing_mps: f64,
    pub slide_mps: f64,
}

/// A contact still sliding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scrape {
    pub id: u32,
    /// The watched body.
    pub body: RigidBodyHandle,
    pub struck: Struck,
    pub pos: DVec3,
    pub vel: DVec3,
    /// The press on the surface over the last step, N.
    pub force_n: f64,
    pub slide_mps: f64,
}

#[derive(Clone, Copy)]
struct Watched {
    body: RigidBodyHandle,
    linvel: Vector,
    angvel: Vector,
    com: Vector,
}

impl Watched {
    fn velocity_at(&self, at: Vector) -> Vector {
        self.linvel + self.angvel.cross(at - self.com)
    }
}

/// The other side of a pair. The fixed world is one thing: a facade is many colliders.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Other {
    World,
    Body(RigidBodyHandle),
}

/// One pair's contact in one step.
#[derive(Clone, Copy)]
struct Contact {
    body: RigidBodyHandle,
    other: Other,
    struck: Struck,
    at: Vector,
    vel: Vector,
    /// Summed pushes on the body, N s.
    push: Vector,
    /// Of a loose body nobody watched, 1/kg: `closing` is first taken with its speed after the
    /// step, and the blow's share is put back once all its colliders are read.
    inv_mass: f32,
    closing: f64,
    slide: f64,
}

struct Touch {
    id: u32,
    body: RigidBodyHandle,
    other: Other,
    seen: u64,
    hit: Option<(u64, f64)>,
    gather: Option<(Impact, Vector, u32)>,
    scrape: Option<Scrape>,
}

#[derive(Default)]
pub struct Impacts {
    step: u64,
    next: u32,
    also: Vec<RigidBodyHandle>,
    before: Vec<Watched>,
    contacts: Vec<Contact>,
    touches: Vec<Touch>,
    hits: Vec<Impact>,
    scrapes: Vec<Scrape>,
}

impl Impacts {
    /// The strikes of the last `advance`.
    pub fn hits(&self) -> &[Impact] {
        &self.hits
    }

    /// The contacts sliding now.
    pub fn scrapes(&self) -> &[Scrape] {
        &self.scrapes
    }

    /// Watch this body too in the next `advance`, beside the cars.
    pub fn watch(&mut self, body: RigidBodyHandle) {
        self.also.push(body);
    }

    /// Run a frame's physics through `run` (the play loop's own call to `Player::advance`),
    /// reading the contacts after every fixed step of it. With `--crash-sound` off, or
    /// nothing to watch, `run` gets the whole frame at once, as without this.
    ///
    /// On, the frame goes in pieces of one fixed step, since Rapier keeps only the last step's
    /// contacts. A tap goes with the first piece: when a frame has a step at all, that is
    /// where it falls (`Player::advance`).
    pub fn advance(
        &mut self,
        player: &mut Player,
        world: &mut CollisionWorld,
        input: StepInput,
        dt: f64,
        mut run: impl FnMut(&mut Player, &mut CollisionWorld, StepInput, f64),
    ) {
        self.hits.clear();
        if !(crash_sound() || crate::car_fx::wants_hits()) || (player.vehicles.is_empty() && world.contact_traffic.is_empty() && self.also.is_empty()) {
            self.also.clear();
            self.scrapes.clear();
            self.touches.clear();
            return run(player, world, input, dt);
        }
        let limits = contacts();
        // the frame's cap (`Player::advance`)
        let mut left = dt.clamp(0.0, 0.25);
        let mut piece = input;
        loop {
            let now = left.min(FIXED_STEP_S);
            left -= now;
            let ticks = player.ticks;
            self.before(world, &player.vehicles);
            run(player, world, piece, now);
            if player.ticks != ticks {
                self.after(world, &limits);
            }
            if left <= 0.0 {
                break;
            }
            piece.vehicle_toggle = false;
            piece.shift_direction = false;
            piece.interact = false;
            piece.lift_floor = 0;
            // held, not tapped, while swimming
            piece.jump = input.jump && player.is_swimming(world);
        }
        self.also.clear();
    }

    /// The watched bodies as a step finds them.
    fn before(&mut self, world: &CollisionWorld, vehicles: &[Vehicle]) {
        self.before.clear();
        let cars = vehicles.iter().chain(world.contact_traffic.cars().map(|(_, car, _)| car)).map(|car| car.body);
        for body in cars.chain(self.also.iter().copied()) {
            let Some(b) = world.physics.bodies.get(body).filter(|b| b.is_enabled()) else { continue };
            if self.before.iter().all(|w| w.body != body) {
                self.before.push(Watched { body, linvel: b.linvel(), angvel: b.angvel(), com: b.center_of_mass() });
            }
        }
    }

    fn after(&mut self, world: &CollisionWorld, limits: &Contacts) {
        self.step += 1;
        self.read(&world.physics);
        let mut contacts = std::mem::take(&mut self.contacts);
        for c in contacts.drain(..) {
            self.touch(c, limits);
        }
        self.contacts = contacts; // its room is kept for the next step
        let step = self.step;
        let hits = &mut self.hits;
        self.scrapes.clear();
        for t in &mut self.touches {
            // the blow is over once the pair has parted
            if t.seen != step && let Some((hit, push, _)) = t.gather.take() {
                hits.push(finish(hit, push));
            }
            if t.gather.is_none() && step - t.seen <= SKIP_STEPS && let Some(s) = t.scrape {
                self.scrapes.push(s);
            }
        }
        self.touches.retain(|t| step - t.seen <= PART_STEPS);
    }

    /// The step's contacts of every watched body, one entry per pair.
    fn read(&mut self, physics: &PhysicsWorld) {
        for (i, body) in self.before.iter().enumerate() {
            let own = physics.bodies.get(body.body).map_or(&[][..], |b| b.colliders());
            for (part, pair) in own.iter().flat_map(|&c| physics.narrow_phase.contact_pairs_with(c).map(move |pair| (c, pair))) {
                if !pair.has_any_active_contact() {
                    continue;
                }
                let first = pair.collider1 == part;
                let handle = if first { pair.collider2 } else { pair.collider1 };
                // a collider removed since the step keeps its pair until the next one
                let (Some(c1), Some(other)) = (physics.colliders.get(pair.collider1), physics.colliders.get(handle)) else { continue };
                let fixed = is_fixed_world(physics, other);
                let mate = other.parent().and_then(|h| self.before.iter().position(|w| w.body == h));
                // two watched bodies are one pair
                if mate.is_some_and(|m| m <= i) {
                    continue;
                }
                let (mut push, mut at, mut weight) = (Vector::ZERO, Vector::ZERO, 0.0_f32);
                for manifold in pair.solver_manifolds() {
                    // Rapier pushes the first collider along -normal
                    let on_body = if first { -manifold.data.normal } else { manifold.data.normal };
                    // the ground carrying the body is not a strike
                    if fixed && f64::from(on_body.y.abs()) > CARRY_COS {
                        continue;
                    }
                    for p in crate::damage::solved_points(manifold) {
                        let j = p.data.impulse;
                        if j > 0.0 {
                            at += (*c1.position() * manifold.subshape_pos1().map_or(p.local_p1, |part| *part * p.local_p1)) * j;
                            push += on_body * j;
                            weight += j;
                        }
                    }
                }
                let Some(normal) = push.try_normalize() else { continue };
                at /= weight;
                let (theirs, inv_mass) = match (mate, other.parent().and_then(|h| physics.bodies.get(h))) {
                    (Some(m), _) => (self.before[m].velocity_at(at), 0.0),
                    (None, Some(b)) => (b.velocity_at_point(at), if b.is_dynamic() { b.mass_properties().local_mprops.inv_mass } else { 0.0 }),
                    (None, None) => (Vector::ZERO, 0.0),
                };
                let ours = body.velocity_at(at);
                let relative = ours - theirs;
                let closing = -relative.dot(normal);
                let contact = Contact {
                    body: body.body,
                    other: match other.parent() {
                        Some(h) if !fixed => Other::Body(h),
                        _ => Other::World,
                    },
                    struck: struck(other, fixed),
                    at,
                    vel: (ours + theirs) * 0.5,
                    push,
                    inv_mass,
                    closing: closing.into(),
                    slide: (relative + normal * closing).length().into(),
                };
                match self.contacts.iter_mut().find(|c| c.body == contact.body && c.other == contact.other) {
                    // several colliders of one thing at once: the hardest speaks for them
                    Some(c) => {
                        let push = c.push + contact.push;
                        if contact.push.length_squared() > c.push.length_squared() {
                            *c = contact;
                        }
                        c.push = push;
                    }
                    None => self.contacts.push(contact),
                }
            }
        }
        for c in &mut self.contacts {
            c.closing += f64::from(c.push.length() * c.inv_mass);
        }
    }

    fn touch(&mut self, c: Contact, limits: &Contacts) {
        let step = self.step;
        let i = match self.touches.iter().position(|t| t.body == c.body && t.other == c.other) {
            Some(i) => i,
            None => {
                self.next = self.next.wrapping_add(1);
                self.touches.push(Touch { id: self.next, body: c.body, other: c.other, seen: step, hit: None, gather: None, scrape: None });
                self.touches.len() - 1
            }
        };
        let t = &mut self.touches[i];
        t.seen = step;
        let strikes = c.closing >= limits.hit_mps
            && t.hit.is_none_or(|(when, closing)| if step - when > PART_STEPS { c.closing >= limits.rehit_mps } else { c.closing > HARDER * closing });
        let pos = DVec3::from(c.at.to_array().map(f64::from));
        let vel = DVec3::from(c.vel.to_array().map(f64::from));
        if let Some((hit, push, steps)) = &mut t.gather {
            *push += c.push;
            *steps += 1;
            if *steps >= GATHER_STEPS || c.push.length() < 0.1 * push.length() {
                self.hits.push(finish(*hit, *push));
                t.gather = None;
            }
        } else if strikes {
            t.hit = Some((step, c.closing));
            let hit = Impact { id: t.id, body: c.body, struck: c.struck, pos, normal: DVec3::ZERO, vel, impulse_ns: 0.0, closing_mps: c.closing, slide_mps: c.slide };
            t.gather = Some((hit, c.push, 1));
        }
        t.scrape = (c.slide >= limits.slide_mps).then(|| Scrape {
            id: t.id,
            body: c.body,
            struck: c.struck,
            pos,
            vel,
            force_n: f64::from(c.push.length()) / FIXED_STEP_S,
            slide_mps: c.slide,
        });
    }
}

fn finish(mut hit: Impact, push: Vector) -> Impact {
    hit.impulse_ns = push.length().into();
    hit.normal = DVec3::from(push.normalize_or_zero().to_array().map(f64::from));
    hit
}

fn struck(other: &Collider, fixed: bool) -> Struck {
    let groups = other.collision_groups().memberships;
    if fixed {
        // the street's drawn solids are boxes in a compound (`solids::box_colliders`)
        if other.shape().as_compound().is_some() { Struck::Pole } else { Struck::Building }
    } else if groups.intersects(layer::PEDESTRIAN | layer::CHARACTER) || other.user_data == CYCLIST_USER_DATA {
        Struck::Person
    } else if groups.intersects(layer::VEHICLE | layer::BOAT_HULL) {
        Struck::Car
    } else {
        Struck::Prop
    }
}
