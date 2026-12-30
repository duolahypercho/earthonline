//! Street furniture that gives way (`--breakaway-props`).
//!
//! A hydrant, a bin or a sign post is a fixed box in its tile's compound (solids.rs), and a car
//! stops dead at it. With this on, a car that meets one with enough speed breaks it loose:
//!
//! * Before each physics step every moving car is swept ahead by one step against the props that
//!   stand near it (`first_hit`). The car has not touched the prop yet, so it still has all of its
//!   speed. Reading Rapier's contacts after the step is too late: by then the solver has already
//!   stopped the car (`tests/breakaway.rs` measures both).
//! * A prop of strength F breaks if the car's energy along the blow covers what the car's own
//!   front takes to press with F (F^2 / 2K, K its crush stiffness) and the energy of breaking
//!   (`breaking_impulse`). That energy leaves the car as an impulse from the ground. Under it the
//!   prop holds, as today. A loose prop in flight strikes the next one the same way, and one a car
//!   is pushing along passes on the car's blow.
//! * Its boxes leave the tile's compound, and a body with its mass stands in the same place, at
//!   rest. The step that follows makes it and the car collide, so the two share the momentum the
//!   way Rapier's solver shares it between any two bodies.
//!
//! What gives way, and how much it takes, is `data/breakaway.json`, by the name its source gives
//! the object. A name with no record holds. Any source of solids can name its objects
//! (`TileSolids::add_object`): one in a room or a station breaks as one on a street does. The
//! table can be edited while the game runs ([`replace`]); the next break uses the edit.
//!
//! What strikes is any body Rapier moves by its mass that meets fixed solids and weighs
//! `least_mass_kg`: a car, a boat adrift. A body that follows a path (a train) is not one.
//!
//! At most [`MAX_LIVE`] bodies are loose at once: past that the one that has slept longest is
//! held where it lies. One far from the player is held too, before its ground is dropped, and
//! once it and the place it stood are both past [`RESTORE_M`] it is gone and the prop stands
//! again. Until then a tile that streams back in leaves the prop out.
//!
//! Only a world that says so ([`Breakaway::set_on`]) and is neither fed nor in lockstep breaks
//! anything: a server's world does not, and nothing here is on the wire.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use anyhow::{Context, Result, ensure};
use eo_data::material_live::{Fields, LiveRecords, Saved};
use eo_data::material_record::{Record, RecordSet};
use glam::{DQuat, DVec3};
use rapier3d::parry::query::{ShapeCastOptions, cast_shapes};
use rapier3d::prelude::*;

use crate::CollisionWorld;
use crate::solids::{MIN_HALF_M, SolidBox, TileSolids, solid_user_data};
use crate::tuning::FIXED_STEP_S;
use crate::world::{LOAD_RADIUS_M, TileKey, layer};

static BREAKAWAY: AtomicBool = AtomicBool::new(false);

/// (`--breakaway-props`) Set before the world is made. Off by default.
pub fn set_breakaway_props(on: bool) {
    BREAKAWAY.store(on, Ordering::Relaxed);
}

pub fn breakaway_props() -> bool {
    BREAKAWAY.load(Ordering::Relaxed)
}

/// The table, under `native/`.
pub const PATH: &str = "eo-player/data/breakaway.json";

/// Loose bodies that Rapier moves at once. Past this the longest asleep is held in place.
pub const MAX_LIVE: usize = 64;
/// A loose body this far from the streaming centre is held in place: inside the radius tiles
/// load at, so the ground under a moving one is always there.
pub const HOLD_M: f64 = LOAD_RADIUS_M - 10.0;
/// A broken prop stands again once it and its place are both this far away: past the collision
/// tiles' drop radius (260 m) and the drawn props' (360 m).
pub const RESTORE_M: f64 = 400.0;
/// A body that has fallen this far below its place has left the map.
const FALLEN_M: f32 = 100.0;
/// How many props one car can go through in one step.
const PASSES: usize = 8;
/// Break events kept for a reader that has not come yet.
const EVENTS_KEPT: usize = 64;
/// The sweep looks this much past one step, for the speed the step itself adds, and counts this
/// gap (m) as touching: Rapier's own contacts begin at a gap of 2 mm.
const SWEEP: f32 = 1.25 * FIXED_STEP_S as f32;
const TOUCH_M: f32 = 0.005;
/// A tile that streams back in gives its props the same places to this (m).
const SAME_PLACE_M: f64 = 0.01;
/// A loose body starts this far over the ground it stood in (m), so the two do not overlap.
const CLEAR_M: f64 = 0.01;

/// A loose body's edges are rounded by this (m), so one that slides does not catch on the seams
/// between the ground's triangles.
const ROUND_M: f32 = 0.03;

/// How a kind gives way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gives {
    pub mass_kg: f64,
    /// The force that breaks it loose, N. 0: it stands free.
    pub force_n: f64,
    /// What breaking takes besides the car's own crush, J.
    pub energy_j: f64,
    /// Its centre of mass, as a share of its height.
    pub com_share: f64,
    /// A wider one holds (a tree's trunk), m.
    pub max_width_m: Option<f64>,
    /// Loose, it slides and stays upright until it is hit hard.
    pub stands: bool,
}

/// One kind of prop, by the name its catalogue gives it.
#[derive(Clone, Debug, PartialEq)]
pub struct Kind {
    pub name: String,
    /// None: it never gives way.
    pub gives: Option<Gives>,
}

/// `data/breakaway.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    /// A car's front as a spring, N/m per kg of the car.
    pub crush_stiffness_per_kg: f64,
    pub least_speed_mps: f64,
    pub least_mass_kg: f64,
    pub friction: f64,
    pub restitution: f64,
    pub kinds: Vec<Kind>,
    by_name: HashMap<String, u16>,
}

impl Table {
    pub fn read(set: &RecordSet) -> Result<Self> {
        let number = |r: &Record, name: &str| r.param(name)?.number().with_context(|| format!("{}.{name}", r.id));
        let all = set.get("breakaway/all").context("no record breakaway/all")?;
        let mut kinds = vec![];
        for r in &set.records {
            let Some(name) = r.id.strip_prefix("prop/") else {
                ensure!(r.id == all.id, "{}: a kind is prop/<name>", r.id);
                continue;
            };
            let gives = match r.master.as_str() {
                "holds" => {
                    ensure!(r.source.is_some() && r.params.is_empty(), "{}: a kind that holds says why, and nothing else", r.id);
                    None
                }
                "tumbles" | "stands" => {
                    let known = ["mass_kg", "force_n", "energy_j", "com_share", "max_width_m"];
                    let extra: Vec<_> = r.params.keys().filter(|k| !known.contains(&k.as_str())).collect();
                    ensure!(extra.is_empty(), "{}: nothing reads {extra:?}", r.id);
                    Some(Gives {
                        mass_kg: number(r, "mass_kg")?,
                        force_n: number(r, "force_n")?,
                        energy_j: number(r, "energy_j")?,
                        com_share: number(r, "com_share")?,
                        max_width_m: r.params.contains_key("max_width_m").then(|| number(r, "max_width_m")).transpose()?,
                        stands: r.master == "stands",
                    })
                }
                other => anyhow::bail!("{}: {other:?} is not tumbles, stands or holds", r.id),
            };
            kinds.push(Kind { name: name.to_owned(), gives });
        }
        let by_name = kinds.iter().enumerate().map(|(i, k)| (k.name.clone(), i as u16)).collect();
        Ok(Self {
            crush_stiffness_per_kg: number(all, "crush_stiffness_per_kg")?,
            least_speed_mps: number(all, "least_speed_mps")?,
            least_mass_kg: number(all, "least_mass_kg")?,
            friction: number(all, "loose_friction")?,
            restitution: number(all, "loose_restitution")?,
            kinds,
            by_name,
        })
    }

    /// The kind of this name, if the table has it and it gives way.
    pub fn breakable(&self, name: &str) -> Option<u16> {
        self.by_name.get(name).copied().filter(|&k| self.kinds[usize::from(k)].gives.is_some())
    }

    fn gives(&self, kind: u16) -> Option<Gives> {
        self.kinds.get(usize::from(kind))?.gives
    }

}

/// The table and its edits, held as the cars' settings are (`vehicle/settings.rs`).
struct Live {
    records: Mutex<LiveRecords>,
    now: RwLock<Arc<Table>>,
    /// The kinds' names by row. An edit changes values, never the rows.
    names: Vec<String>,
    revision: AtomicU64,
}

fn live() -> &'static Live {
    static LIVE: OnceLock<Live> = OnceLock::new();
    LIVE.get_or_init(|| {
        let read = |text: &str| -> Result<Live> {
            let set = RecordSet::parse(text)?;
            let table = Table::read(&set)?;
            let mut records = LiveRecords::default();
            records.add(PATH, set, |s| Table::read(s).map(|_| ()))?;
            let names = table.kinds.iter().map(|k| k.name.clone()).collect();
            Ok(Live { records: Mutex::new(records), now: RwLock::new(Arc::new(table)), names, revision: AtomicU64::new(0) })
        };
        // A broken file leaves the program's own copy, as the cars' does.
        eo_data::tables::parsed("eo-player/data/breakaway.json", read).unwrap_or_else(|e| panic!("native/{PATH}: {e:#}"))
    })
}

/// The table now.
pub fn table() -> Arc<Table> {
    live().now.read().unwrap_or_else(|e| e.into_inner()).clone()
}

fn name_of(kind: u16) -> &'static str {
    live().names.get(usize::from(kind)).map_or("", |n| n)
}

/// Counts up at every edit of the table.
pub fn table_revision() -> u64 {
    live().revision.load(Ordering::Acquire)
}

/// The records themselves, to list and describe. Hold it briefly.
pub fn records() -> MutexGuard<'static, LiveRecords> {
    live().records.lock().unwrap_or_else(|e| e.into_inner())
}

/// Make `id` (`prop/<name>`, `breakaway/all`) the table's record with exactly `edits` over it
/// (empty: as the table has it). The next break uses it; what is already loose keeps the mass it
/// broke with, and `max_width_m` is read when a tile loads. Returns whether anything changed.
pub fn replace(id: &str, edits: &Fields) -> Result<bool> {
    let mut records = records();
    let changed = records.replace(id, edits)?;
    if changed {
        let (_, set) = records.sets().next().expect("one set");
        let table = Arc::new(Table::read(set)?);
        *live().now.write().unwrap_or_else(|e| e.into_inner()) = table;
        live().revision.fetch_add(1, Ordering::Release);
    }
    Ok(changed)
}

/// Write the edits into the table of the checkout whose `native/` folder this is.
pub fn save(native: &Path) -> Result<Vec<Saved>> {
    records().save(native)
}

/// What the ground takes off a car of mass `mass_kg` that closes on a standing prop at
/// `closing_mps`, as an impulse (N s), if it breaks the prop. None: the prop holds.
/// `inverse_mass` is the car's at the blow, along it.
pub fn breaking_impulse(gives: &Gives, crush_stiffness_per_kg: f64, mass_kg: f64, inverse_mass: f64, closing_mps: f64) -> Option<f64> {
    let crush = gives.force_n * gives.force_n / (2.0 * crush_stiffness_per_kg * mass_kg);
    let left = closing_mps * closing_mps - 2.0 * inverse_mass * (crush + gives.energy_j);
    (left > 0.0).then(|| (closing_mps - left.sqrt()) / inverse_mass)
}

/// A prop its source says can give way: what it is, and which boxes of its tile are its.
#[derive(Clone, Debug, PartialEq)]
pub struct Breakable {
    /// Its row in [`Table::kinds`].
    pub kind: u16,
    /// The source's own number for it in its tile, handed back with its pose.
    pub index: u32,
    /// Its origin and yaw, as the source placed it.
    pub pos: [f64; 3],
    pub yaw: f64,
    /// Its boxes in `TileSolids::boxes`.
    pub boxes: Range<u32>,
    /// All of it, in its own frame (origin at `pos`, yaw 0): a standing box ends at a walker's
    /// height, a loose one does not.
    pub whole: Vec<SolidBox>,
}

/// A tile's breakable props as cooked, and where their boxes went.
#[derive(Clone, Debug, Default)]
pub struct Cooked {
    props: Vec<CookedProp>,
    /// The tile's colliders that hold them (index in `BuiltTile::colliders`).
    colliders: Vec<usize>,
}

#[derive(Clone, Debug)]
struct CookedProp {
    it: Breakable,
    /// (index in `Cooked::colliders`, part of that compound).
    parts: Vec<(u32, u32)>,
    lo: Vector,
    hi: Vector,
}

/// The breakable props of a tile whose boxes went to `placed` (box: collider, part; colliders
/// counted from `first`).
pub(crate) fn cook(solids: &TileSolids, placed: &[Option<(u32, u32)>], first: usize) -> Arc<Cooked> {
    let mut out = Cooked::default();
    if solids.breakables.is_empty() {
        return Arc::new(out);
    }
    let rule = table();
    for it in &solids.breakables {
        let Some(gives) = rule.gives(it.kind) else { continue };
        let mut prop = CookedProp { it: it.clone(), parts: vec![], lo: Vector::splat(f32::INFINITY), hi: Vector::splat(f32::NEG_INFINITY) };
        let mut foot: Option<&SolidBox> = None;
        for i in it.boxes.clone() {
            let (Some(b), Some(&Some((collider, part)))) = (solids.boxes.get(i as usize), placed.get(i as usize)) else { continue };
            let at = first + collider as usize;
            let slot = out.colliders.iter().position(|c| *c == at).unwrap_or_else(|| {
                out.colliders.push(at);
                out.colliders.len() - 1
            });
            prop.parts.push((slot as u32, part));
            let (sin, cos) = (b.yaw.sin().abs(), b.yaw.cos().abs());
            let half = b.half.map(|h| h.max(MIN_HALF_M));
            let half = [half[0] * cos + half[2] * sin, half[1], half[0] * sin + half[2] * cos];
            for k in 0..3 {
                prop.lo[k] = prop.lo[k].min((b.center[k] - half[k]) as f32);
                prop.hi[k] = prop.hi[k].max((b.center[k] + half[k]) as f32);
            }
            if foot.is_none_or(|f| b.center[1] < f.center[1]) {
                foot = Some(b);
            }
        }
        let too_wide = |w: f64| foot.is_some_and(|f| 2.0 * f.half[0].max(f.half[2]) > w);
        if !prop.parts.is_empty() && !gives.max_width_m.is_some_and(too_wide) {
            out.props.push(prop);
        }
    }
    Arc::new(out)
}

/// A tile's props where they stand now.
struct Tile {
    cooked: Arc<Cooked>,
    /// Each of `Cooked::colliders`: its handle, and its shape with every prop standing.
    compounds: Vec<(ColliderHandle, SharedShape)>,
    broken: Vec<bool>,
    lo: Vector,
    hi: Vector,
}

impl Tile {
    /// Give the compounds that hold prop `i` the parts that still stand.
    fn rebuild(&self, physics: &mut PhysicsWorld, i: usize) {
        let mut slots: Vec<u32> = self.cooked.props[i].parts.iter().map(|p| p.0).collect();
        slots.sort_unstable();
        slots.dedup();
        for slot in slots {
            let (handle, whole) = &self.compounds[slot as usize];
            let (Some(collider), Some(compound)) = (physics.colliders.get_mut(*handle), whole.as_compound()) else { continue };
            let mut stands = vec![true; compound.shapes().len()];
            for (p, _) in self.cooked.props.iter().zip(&self.broken).filter(|(_, b)| **b) {
                for (_, part) in p.parts.iter().filter(|(s, _)| *s == slot) {
                    stands[*part as usize] = false;
                }
            }
            let left: Vec<_> = compound.shapes().iter().zip(&stands).filter(|(_, s)| **s).map(|(p, _)| p.clone()).collect();
            collider.set_enabled(!left.is_empty());
            if left.len() == stands.len() {
                collider.set_shape(whole.clone());
            } else if !left.is_empty() {
                collider.set_shape(SharedShape::compound(left));
            }
        }
    }
}

/// A prop that has come loose.
#[derive(Clone, Debug)]
pub struct Loose {
    pub id: u32,
    pub kind: u16,
    /// The tile it stood in, its source's number for it there, and its place.
    pub tile: TileKey,
    pub index: u32,
    pub home: [f64; 3],
    pub home_yaw: f64,
    body: RigidBodyHandle,
    /// Held in place: Rapier does not move it.
    held: bool,
    /// Steps it has slept.
    asleep: u32,
    before: Pose,
    now: Pose,
}

impl Loose {
    /// Whether the last step moved it.
    pub fn is_moving(&self) -> bool {
        self.before != self.now
    }

    pub fn is_held(&self) -> bool {
        self.held
    }

    pub fn body(&self) -> RigidBodyHandle {
        self.body
    }

    fn stood_as(&self, p: &CookedProp) -> bool {
        p.it.kind == self.kind && (0..3).all(|k| (p.it.pos[k] - self.home[k]).abs() <= SAME_PLACE_M)
    }

    /// Its origin and turn after the newest step, or `alpha` of the way there from the step
    /// before (`Player::step_alpha`).
    pub fn pose(&self, alpha: Option<f64>) -> (DVec3, DQuat) {
        let wide = |p: &Pose| (DVec3::from(p.translation.to_array().map(f64::from)), DQuat::from_array(p.rotation.to_array().map(f64::from)).normalize());
        let (at, turn) = wide(&self.now);
        match alpha {
            Some(a) if self.is_moving() => {
                let (at0, turn0) = wide(&self.before);
                (at0.lerp(at, a), turn0.slerp(turn, a))
            }
            _ => (at, turn),
        }
    }
}

/// One prop breaking loose, for a sound or for debris.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BreakEvent {
    /// The loose body's number ([`Loose::id`]).
    pub id: u32,
    /// The kind's name in the table.
    pub kind: &'static str,
    /// Where the car struck it.
    pub pos: DVec3,
    /// All the car gives up along the blow, to the ground and to the prop, N s.
    pub impulse_ns: f64,
    /// The part of it that went into the ground while the prop broke, N s.
    pub ground_ns: f64,
    pub closing_mps: f64,
    pub mass_kg: f64,
    pub car: RigidBodyHandle,
}

enum Target {
    Standing(TileKey, usize),
    Held(usize),
}

struct Hit {
    at_time: f32,
    target: Target,
    /// On the car, where it is now.
    at: Vector,
    /// Out of the car, into the prop.
    normal: Vector,
}

/// The breakable props of a world. Empty, and free, unless it is on.
#[derive(Default)]
pub struct Breakaway {
    on: bool,
    tiles: BTreeMap<TileKey, Tile>,
    loose: Vec<Loose>,
    next: u32,
    revision: u64,
    events: Vec<BreakEvent>,
    /// The cars held at full throttle this step: their body, which way they push and how hard, N.
    shoves: Vec<(RigidBodyHandle, Vector, f64)>,
}

fn inverse_mass_at(body: &RigidBody, at: Vector, axis: Vector) -> f32 {
    let m = body.mass_properties();
    let arm = (at - body.center_of_mass()).cross(axis);
    axis.dot(m.effective_inv_mass * axis) + arm.dot(m.effective_world_inv_inertia * arm)
}

fn apart(lo: Vector, hi: Vector, lo2: Vector, hi2: Vector) -> bool {
    (0..3).any(|k| lo[k] > hi2[k] || lo2[k] > hi[k])
}

impl Breakaway {
    /// Let this world's props give way. Before its tiles load: one that is already in keeps its
    /// props fixed.
    pub fn set_on(&mut self, on: bool) {
        self.on = on;
    }

    pub fn is_on(&self) -> bool {
        self.on
    }

    /// The props that have come loose and are not back in their places.
    pub fn loose(&self) -> &[Loose] {
        &self.loose
    }

    /// Those Rapier moves now.
    pub fn live(&self) -> usize {
        self.loose.iter().filter(|l| !l.held).count()
    }

    /// Counts up whenever a loose prop appears, moves or goes back.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The breaks since the last call.
    pub fn take_events(&mut self) -> Vec<BreakEvent> {
        std::mem::take(&mut self.events)
    }

    pub(crate) fn is_idle(&self) -> bool {
        self.tiles.is_empty() && self.loose.is_empty()
    }

    /// A tile's colliders are in the world. What broke there earlier stays broken.
    pub(crate) fn tile_in(&mut self, physics: &mut PhysicsWorld, key: TileKey, cooked: &Arc<Cooked>, handles: &[ColliderHandle]) {
        if cooked.props.is_empty() {
            return;
        }
        let compounds = cooked.colliders.iter().map(|&i| (handles[i], physics.colliders[handles[i]].shared_shape().clone())).collect();
        let lo = cooked.props.iter().fold(Vector::splat(f32::INFINITY), |a, p| a.min(p.lo));
        let hi = cooked.props.iter().fold(Vector::splat(f32::NEG_INFINITY), |a, p| a.max(p.hi));
        let mut tile = Tile { cooked: cooked.clone(), compounds, broken: vec![false; cooked.props.len()], lo, hi };
        for l in self.loose.iter_mut().filter(|l| l.tile == key) {
            if let Some(i) = cooked.props.iter().position(|p| l.stood_as(p)) {
                l.index = cooked.props[i].it.index;
                tile.broken[i] = true;
                tile.rebuild(physics, i);
            }
        }
        self.tiles.insert(key, tile);
    }

    pub(crate) fn tile_out(&mut self, key: TileKey) {
        self.tiles.remove(&key);
    }

    /// A car at full throttle that is getting nowhere pushes what it touches with `force_n`
    /// along `way`: a prop anchored less strongly than that gives, however slowly.
    pub(crate) fn shove(&mut self, body: RigidBodyHandle, way: Vector, force_n: f64) {
        if self.on {
            self.shoves.push((body, way, force_n));
        }
    }

    /// Break what the cars reach in the step to come.
    pub(crate) fn before_step(&mut self, world: &mut CollisionWorld) {
        let rule = table();
        // the cars, and what they have already sent flying
        let strikers: Vec<(RigidBodyHandle, ColliderHandle, bool)> = world
            .physics
            .active_bodies()
            .filter(|(h, b)| b.is_dynamic() && b.is_enabled() && (f64::from(b.linvel().length()) >= rule.least_speed_mps || self.shoves.iter().any(|s| s.0 == *h)))
            .filter_map(|(h, b)| {
                // the part of it that meets fixed solids
                let meets = |c: &&ColliderHandle| world.physics.colliders.get(**c).is_some_and(|c| c.collision_groups().test(loose_groups()));
                let heavy = (f64::from(b.mass()) >= rule.least_mass_kg).then(|| b.colliders().iter().find(meets).copied()).flatten();
                Some((h, heavy.or_else(|| self.loose.iter().any(|l| l.body == h).then(|| b.colliders()[0]))?, heavy.is_some()))
            })
            .collect();
        for (body, collider, heavy) in strikers {
            for _ in 0..PASSES {
                let Some(hit) = self.first_hit(&world.physics, body, collider, heavy) else { break };
                let gave = match hit.target {
                    Target::Held(i) => {
                        self.release(&mut world.physics, i);
                        true
                    }
                    Target::Standing(key, i) => self.strike(world, body, &hit, key, i),
                };
                if !gave {
                    break;
                }
            }
        }
        self.shoves.clear();
        while self.live() > MAX_LIVE {
            let longest = (0..self.loose.len()).filter(|&i| !self.loose[i].held).max_by_key(|&i| (self.loose[i].asleep, std::cmp::Reverse(self.loose[i].id)));
            let Some(i) = longest else { break };
            self.hold(&mut world.physics, i);
        }
    }

    /// The prop a body reaches first in the step to come, standing or held where it fell. A loose
    /// one in the way of a `heavy` body goes ahead of it: what that is pushed against, it is.
    fn first_hit(&self, physics: &PhysicsWorld, body: RigidBodyHandle, collider: ColliderHandle, heavy: bool) -> Option<Hit> {
        let mut b = physics.bodies.get(body)?;
        // a car that is only pushing has no speed to sweep: feel a little way ahead of it
        let pushed;
        if let Some(&(_, way, _)) = self.shoves.iter().find(|s| s.0 == body) {
            let mut ahead = b.clone();
            ahead.set_linvel(way * 0.5, false);
            pushed = ahead;
            b = &pushed;
        }
        let mut first: Option<Hit> = None;
        let mut pushing = vec![(collider, 0.0)];
        let mut n = 0;
        while let Some(&(front, since)) = pushing.get(n) {
            n += 1;
            let hit = self.first_hit_by(physics, b, front, since, heavy.then_some(&mut pushing));
            if let Some(hit) = hit
                && first.as_ref().is_none_or(|f| hit.at_time < f.at_time)
            {
                first = Some(hit);
            }
        }
        first
    }

    /// `first_hit` for one collider that moves with body `b`: itself, or a loose prop ahead of it
    /// that it reaches `since` seconds into the step. Adds the loose ones it reaches to `pushing`.
    fn first_hit_by(&self, physics: &PhysicsWorld, b: &RigidBody, collider: ColliderHandle, since: f32, pushing: Option<&mut Vec<(ColliderHandle, f32)>>) -> Option<Hit> {
        let c = physics.colliders.get(collider)?;
        let bounds = c.compute_aabb();
        let speed = b.linvel().length() + b.angvel().length() * (bounds.half_extents().length() + (bounds.center() - b.center_of_mass()).length());
        let grow = Vector::splat(speed * (SWEEP - since) + TOUCH_M);
        let (lo, hi) = (bounds.mins - grow, bounds.maxs + grow);
        let options = ShapeCastOptions { max_time_of_impact: SWEEP - since, target_distance: TOUCH_M, stop_at_penetration: true, compute_impact_geometry_on_penetration: true };
        // the speed of the part of the car that is nearest to it, so a swinging tail counts
        let cast = |pose: &Pose, shape: &dyn Shape, centre: Vector| cast_shapes(c.position(), b.velocity_at_point(centre), c.shape(), pose, Vector::ZERO, shape, options).ok().flatten();
        if let Some(pushing) = pushing {
            for l in self.loose.iter().filter(|l| !l.held) {
                let Some(&other) = physics.bodies.get(l.body).and_then(|b| b.colliders().first()) else { continue };
                let Some(part) = physics.colliders.get(other).filter(|_| pushing.len() < PASSES && !pushing.iter().any(|p| p.0 == other)) else { continue };
                let around = part.compute_aabb();
                if !apart(lo, hi, around.mins, around.maxs)
                    && let Some(hit) = cast(part.position(), part.shape(), around.center())
                {
                    pushing.push((other, since + hit.time_of_impact));
                }
            }
        }
        let mut first: Option<Hit> = None;
        let mut sweep = |target: Target, pose: &Pose, shape: &dyn Shape, centre: Vector| {
            let Some(hit) = cast(pose, shape, centre) else { return };
            let at_time = since + hit.time_of_impact;
            if first.as_ref().is_none_or(|f| at_time < f.at_time) {
                first = Some(Hit { at_time, target, at: *c.position() * hit.witness1, normal: c.position().rotation * hit.normal1 });
            }
        };
        for (key, tile) in &self.tiles {
            if apart(lo, hi, tile.lo, tile.hi) {
                continue;
            }
            for (i, p) in tile.cooked.props.iter().enumerate() {
                if tile.broken[i] || apart(lo, hi, p.lo, p.hi) {
                    continue;
                }
                for &(slot, part) in &p.parts {
                    let (handle, whole) = &tile.compounds[slot as usize];
                    let Some((at, shape)) = whole.as_compound().and_then(|c| c.shapes().get(part as usize)) else { continue };
                    let Some(standing) = physics.colliders.get(*handle) else { continue };
                    sweep(Target::Standing(*key, i), &(*standing.position() * *at), &**shape, (p.lo + p.hi) * 0.5);
                }
            }
        }
        for (i, l) in self.loose.iter().enumerate().filter(|(_, l)| l.held) {
            for part in physics.bodies.get(l.body).map_or(&[][..], |b| b.colliders()) {
                let Some(part) = physics.colliders.get(*part) else { continue };
                let around = part.compute_aabb();
                if !apart(lo, hi, around.mins, around.maxs) {
                    sweep(Target::Held(i), part.position(), part.shape(), around.center());
                }
            }
        }
        first
    }

    /// Break prop `i` of tile `key` loose if the car's blow is enough. Whether it was.
    fn strike(&mut self, world: &mut CollisionWorld, body: RigidBodyHandle, hit: &Hit, key: TileKey, i: usize) -> bool {
        let rule = table();
        let Some(tile) = self.tiles.get(&key) else { return false };
        let it = &tile.cooked.props[i].it;
        let (Some(gives), Some(car)) = (rule.gives(it.kind), world.physics.bodies.get(body)) else { return false };
        let closing = f64::from(car.velocity_at_point(hit.at).dot(hit.normal));
        let inverse_mass = f64::from(inverse_mass_at(car, hit.at, hit.normal));
        if inverse_mass <= 0.0 {
            return false;
        }
        let shoved = self.shoves.iter().any(|s| s.0 == body && gives.force_n <= s.2);
        let ground_ns = if closing >= rule.least_speed_mps {
            let Some(ns) = breaking_impulse(&gives, rule.crush_stiffness_per_kg, f64::from(car.mass()), inverse_mass, closing) else { return false };
            ns
        } else if shoved {
            0.0
        } else {
            return false;
        };
        let Some((body_of_it, collider)) = loose_body(world, it, &gives, &rule) else { return false };
        let (kind, index, home, home_yaw) = (it.kind, it.index, it.pos, it.yaw);

        let tile = self.tiles.get_mut(&key).expect("the tile just read");
        tile.broken[i] = true;
        tile.rebuild(&mut world.physics, i);
        let pose = *body_of_it.position();
        let loose = world.physics.insert_body(body_of_it);
        world.physics.insert_collider(collider, Some(loose));
        let id = self.next;
        self.next = self.next.wrapping_add(1);
        self.loose.push(Loose { id, kind, tile: key, index, home, home_yaw, body: loose, held: false, asleep: 0, before: pose, now: pose });
        self.revision += 1;

        if let Some(car) = world.physics.bodies.get_mut(body) {
            car.apply_impulse_at_point(-hit.normal * ground_ns as f32, hit.at, true);
        }
        let left = (closing - ground_ns * inverse_mass).max(0.0);
        let to_prop = (1.0 + rule.restitution) * left / (inverse_mass + 1.0 / gives.mass_kg);
        if self.events.len() == EVENTS_KEPT {
            self.events.remove(0);
        }
        self.events.push(BreakEvent {
            id,
            kind: name_of(kind),
            pos: DVec3::from(hit.at.to_array().map(f64::from)),
            impulse_ns: ground_ns + to_prop,
            ground_ns,
            closing_mps: closing,
            mass_kg: gives.mass_kg,
            car: body,
        });
        true
    }

    /// Read where the step took the loose bodies.
    pub(crate) fn after_step(&mut self, physics: &mut PhysicsWorld) {
        let mut moved = false;
        for i in 0..self.loose.len() {
            let l = &mut self.loose[i];
            let Some(b) = physics.bodies.get(l.body) else { continue };
            moved |= l.is_moving();
            l.before = l.now;
            if l.held {
                continue;
            }
            l.now = *b.position();
            l.asleep = if b.is_sleeping() { l.asleep.saturating_add(1) } else { 0 };
            moved |= l.is_moving();
            if l.now.translation.y < l.home[1] as f32 - FALLEN_M {
                self.hold(physics, i);
            }
        }
        self.revision += u64::from(moved);
    }

    /// Hold what is far from `center`, and put back what is farther still.
    pub(crate) fn stream(&mut self, physics: &mut PhysicsWorld, center: DVec3) {
        let far = |x: f64, z: f64| (x - center.x).hypot(z - center.z);
        for i in (0..self.loose.len()).rev() {
            let l = &self.loose[i];
            let away = far(f64::from(l.now.translation.x), f64::from(l.now.translation.z));
            if away > RESTORE_M && far(l.home[0], l.home[2]) > RESTORE_M {
                self.restore(physics, i);
            } else if away > HOLD_M && !l.held {
                self.hold(physics, i);
            }
        }
    }

    /// Rapier stops moving loose body `i`.
    fn hold(&mut self, physics: &mut PhysicsWorld, i: usize) {
        self.loose[i].held = true;
        if let Some(b) = physics.bodies.get_mut(self.loose[i].body) {
            b.set_body_type(RigidBodyType::Fixed, false);
        }
    }

    fn release(&mut self, physics: &mut PhysicsWorld, i: usize) {
        self.loose[i].held = false;
        self.loose[i].asleep = 0;
        if let Some(b) = physics.bodies.get_mut(self.loose[i].body) {
            b.set_body_type(RigidBodyType::Dynamic, true);
        }
    }

    /// The prop stands again as it was placed.
    fn restore(&mut self, physics: &mut PhysicsWorld, i: usize) {
        let l = self.loose.remove(i);
        physics.remove_body(l.body);
        self.revision += 1;
        let Some(tile) = self.tiles.get_mut(&l.tile) else { return };
        if let Some(p) = tile.cooked.props.iter().position(|p| l.stood_as(p)) {
            tile.broken[p] = false;
            tile.rebuild(physics, p);
        }
    }
}

/// The groups a prop's boxes are in, standing or loose.
fn loose_groups() -> InteractionGroups {
    InteractionGroups::new(layer::WORLD | layer::VERTICAL_FACE, Group::ALL, InteractionTestMode::And)
}

/// A prop as a free body where it stands: its whole boxes down to the ground, its mass, and its
/// centre of mass at the height the table gives. None when nothing of it is over the ground.
fn loose_body(world: &CollisionWorld, it: &Breakable, gives: &Gives, rule: &Table) -> Option<(RigidBody, Collider)> {
    let finite = |b: &&SolidBox| b.half.iter().chain(&b.center).all(|v| v.is_finite()) && b.half.iter().all(|h| *h > 0.0);
    let bounds = |boxes: &[SolidBox]| {
        let fold = |k: usize, s: f64| boxes.iter().map(|b| b.center[k] + s * b.half[k]).fold(-s * f64::INFINITY, |a, v| if s > 0.0 { a.max(v) } else { a.min(v) });
        ([fold(0, -1.0), fold(1, -1.0), fold(2, -1.0)], [fold(0, 1.0), fold(1, 1.0), fold(2, 1.0)])
    };
    let mut boxes: Vec<SolidBox> = it.whole.iter().filter(finite).copied().collect();
    // The highest ground under its foot: the box that reaches lowest.
    let foot = boxes.iter().min_by(|a, b| (a.center[1] - a.half[1]).total_cmp(&(b.center[1] - b.half[1])))?;
    let (sin, cos) = it.yaw.sin_cos();
    let ground = [(0.0, 0.0), (-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].map(|(x, z)| {
        let (x, z) = (foot.center[0] + x * foot.half[0], foot.center[2] + z * foot.half[2]);
        world.surface_below(it.pos[0] + x * cos + z * sin, it.pos[2] - x * sin + z * cos, it.pos[1] + 1.0)
    });
    let floor = ground.into_iter().filter(|y| y.is_finite()).fold(f64::NEG_INFINITY, f64::max) + CLEAR_M - it.pos[1];
    boxes.retain_mut(|b| {
        let (bottom, top) = ((b.center[1] - b.half[1]).max(floor), b.center[1] + b.half[1]);
        b.center[1] = 0.5 * (bottom + top);
        b.half[1] = 0.5 * (top - bottom);
        b.half[1] > 0.0
    });
    if boxes.is_empty() {
        return None;
    }
    let (lo, hi) = bounds(&boxes);
    let size = [0, 1, 2].map(|k| (hi[k] - lo[k]).max(2.0 * MIN_HALF_M));
    let com = Vector::new((0.5 * (lo[0] + hi[0])) as f32, (lo[1] + gives.com_share * size[1]) as f32, (0.5 * (lo[2] + hi[2])) as f32);
    // a solid block of its outer size
    let inertia = |a: usize, b: usize| (gives.mass_kg * (size[a] * size[a] + size[b] * size[b]) / 12.0) as f32;
    let mass = MassProperties::new(com, gives.mass_kg as f32, Vector::new(inertia(1, 2), inertia(0, 2), inertia(0, 1)));
    let parts = boxes
        .iter()
        .map(|b| {
            let h = b.half.map(|h| h.max(MIN_HALF_M) as f32);
            let r = (0.4 * h[0].min(h[1]).min(h[2])).min(ROUND_M);
            (Pose::from_parts(Vector::from(b.center.map(|c| c as f32)), Rotation::from_rotation_y(b.yaw as f32)), SharedShape::round_cuboid(h[0] - r, h[1] - r, h[2] - r, r))
        })
        .collect();
    let body = RigidBodyBuilder::dynamic()
        .pose(Pose::from_parts(Vector::from(it.pos.map(|c| c as f32)), Rotation::from_rotation_y(it.yaw as f32)))
        .ccd_enabled(true)
        .additional_mass_properties(mass)
        .build();
    let collider = ColliderBuilder::compound(parts)
        .density(0.0)
        .friction(rule.friction as f32)
        .restitution(rule.restitution as f32)
        .restitution_combine_rule(CoefficientCombineRule::Max)
        .collision_groups(loose_groups())
        .user_data(solid_user_data(None))
        .build();
    Some((body, collider))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_reads_and_names_what_never_gives_way() {
        let t = table();
        for name in ["bollard", "signalPole", "pedSignalPost", "lampHistoric", "lampBanner", "lampCobra", "transitShelter", "wallMeter", "standpipe"] {
            assert!(t.by_name.contains_key(name) && t.breakable(name).is_none(), "{name} holds");
        }
        for name in ["hydrant", "wasteBin", "signPole", "parkingMeter", "bench", "mailbox", "newsBox", "busStopFlag"] {
            assert!(t.breakable(name).is_some(), "{name} gives way");
        }
        assert!(t.breakable("a new kind").is_none(), "an unknown kind holds, as before");
        // a stop's flag is on a sign's post
        assert_eq!(t.gives(t.breakable("busStopFlag").unwrap()), t.gives(t.breakable("signPole").unwrap()));
    }

    #[test]
    fn breaking_takes_its_energy_off_the_car() {
        let g = Gives { mass_kg: 57.0, force_n: 60_000.0, energy_j: 1_200.0, com_share: 0.5, max_width_m: None, stands: false };
        let (mass, stiffness, u) = (1600.0, 290.0, 14.0);
        let p = breaking_impulse(&g, stiffness, mass, 1.0 / mass, u).unwrap();
        let after = u - p / mass;
        let spent = 0.5 * mass * (u * u - after * after);
        let owed = 60_000.0_f64.powi(2) / (2.0 * stiffness * mass) + 1_200.0;
        assert!((spent - owed).abs() < 1e-6 * owed, "{spent} J against {owed} J");
        // under that energy it holds, just over it the car is left with almost nothing
        let least = (2.0 * owed / mass).sqrt();
        assert!(breaking_impulse(&g, stiffness, mass, 1.0 / mass, 0.999 * least).is_none());
        assert!(breaking_impulse(&g, stiffness, mass, 1.0 / mass, 1.001 * least).is_some_and(|p| p / mass > 0.9 * least));
        // what stands free takes nothing
        let free = Gives { force_n: 0.0, energy_j: 0.0, ..g };
        assert_eq!(breaking_impulse(&free, stiffness, mass, 1.0 / mass, u), Some(0.0));
    }
}
