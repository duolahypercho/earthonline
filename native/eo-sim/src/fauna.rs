//! Rock-pigeon flocks (`--pigeons`, opt-in): a World-level layer
//! (`World::fauna`, None by default) stepped by `World::advance` on its own
//! count of fixed steps, beside the corridor layer, so it keeps every posted
//! second and replays however the time is posted. It draws nothing from the
//! regions' sequences: every random choice is a keyed hash (`rng::Key`) of
//! the layer's seed, a bird's or a site's id and a counter, so turning it on
//! changes no region's result (`tests/off_fingerprint.rs`).
//!
//! WHERE. Flocks live only where rock pigeons live. The caller (eo-app
//! `fauna::build_habitat`) grids the city into `Habitat` cells (world metres,
//! x east, z south, on the scaled ground plan) with a score 0..255 and the
//! kinds of place that made it (`KIND_*`), the ground spots in each scored
//! cell where a flock may forage (footway, plaza, lawn or pier ground: a
//! capsule the birds stay inside) and the perches near it (eave edges 4-25 m
//! up, the girders under a freeway deck). Sites are hashed per 2 x 2 block of
//! cells from the block's best cell, at a share that grows with its score,
//! never in a woodland cell. A site's flock exists while the player (or, with
//! no player, the first region's focus) is within `MATERIALIZE_RADIUS_M` and
//! goes beyond `DEMATERIALIZE_RADIUS_M` (the residents' bubble, `life.rs`),
//! 4-30 birds by score, at most `MAX_BIRDS` in range.
//!
//! WHAT. Each bird runs Ground (walk 0.3-0.6 m/s to a point 3-6 m round a
//! slowly drifting anchor on its spot, peck or stand, step aside from a
//! walker within 1.2 m) -> Wary (walk away from the player within 6 m) ->
//! Flushed (the player within 4.5 m, less in busy places down to 2.5 m: the
//! flock goes up, each bird after a short delay) -> TakeOff -> Flying (a
//! smooth cubic to a perch at 8-10 m/s, or, with no perch near, to new ground
//! away from the player) -> Land -> Perched (20-90 s) -> a return flight to
//! the anchor once the player has left it. How many birds are on the ground
//! follows the hour and the rain with the city sound's bird curves
//! (eo-audio `city.rs`: `day = smooth(5.5, 7.5, h) * (1 - smooth(19, 21, h))`,
//! `dry = 1 - smooth(0.3, 3, rain)`): none at night (they roost on their
//! perches, `FLAG_ROOSTING`), fewer in the rain (the rest shelter on perches).
//!
//! OUT. `Pigeons::out`: one `BirdInstance` per bird in range, absolute world
//! metres; `pos[1]` is NaN on the ground (the feed puts the feet on the drawn
//! ground) and explicit in the air or on a perch. `Pigeons::events`: the
//! flushes of the last `EVENT_KEEP_S`, each with the fauna step it happened
//! at, so a reader that skips frames plays each one once (newer steps only).
//!
//! Research behind the numbers (2026-12-01, the plan's W3): 1,026 recent
//! research-grade iNaturalist rock-pigeon sightings in San Francisco, 83 %
//! near piers, stations, plazas, food streets or in parks, none in woodland,
//! all between 07:00 and 19:00; urban rock pigeons walk away first and flush
//! at about 4.6 m in parks, less where people are many; a flock's home range
//! is under a square mile. Values marked INFERRED are chosen to look right
//! within those observations.

use std::f64::consts::{PI, TAU};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};

use crate::life::{DEMATERIALIZE_RADIUS_M, MATERIALIZE_RADIUS_M};
use crate::rng::Key;

// ---------------------------------------------------------------- habitat

/// Kind bits of a habitat cell (what lifted its score, or vetoes it).
pub const KIND_PIER: u8 = 1 << 0;
pub const KIND_TRANSIT: u8 = 1 << 1;
pub const KIND_PLAZA: u8 = 1 << 2;
pub const KIND_FOOD: u8 = 1 << 3;
pub const KIND_LAWN: u8 = 1 << 4;
/// Woodland: no flock site, no ground spot.
pub const KIND_WOOD: u8 = 1 << 5;
/// Under a freeway deck: a roost (perches), no ground lift.
pub const KIND_DECK: u8 = 1 << 6;

/// What a perch stands on.
pub const PERCH_EAVE: u8 = 0;
pub const PERCH_DECK: u8 = 1;
/// Upper canopy of a tall park, street, or woodland-edge tree (American crow homes/roosts).
pub const PERCH_TREE: u8 = 2;

/// Ground a flock forages on: a capsule (the segment `a`-`b` grown by
/// `half`), world metres, with the ground's height at its middle (`y`, the
/// sim's estimate for flights; the feed grounds walking birds itself) and the
/// `KIND_*` bit of the place it stands for.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GroundSpot {
    pub a: [f32; 2],
    pub b: [f32; 2],
    pub half: f32,
    pub y: f32,
    pub kind: u8,
}

impl GroundSpot {
    pub fn new(a: [f64; 2], b: [f64; 2], half: f64, y: f64, kind: u8) -> Self {
        GroundSpot { a: [a[0] as f32, a[1] as f32], b: [b[0] as f32, b[1] as f32], half: half as f32, y: y as f32, kind }
    }

    /// A disc of radius `r` about `c`.
    pub fn disc(c: [f64; 2], r: f64, y: f64, kind: u8) -> Self {
        Self::new(c, c, r, y, kind)
    }

    fn a64(&self) -> [f64; 2] {
        [self.a[0] as f64, self.a[1] as f64]
    }

    fn b64(&self) -> [f64; 2] {
        [self.b[0] as f64, self.b[1] as f64]
    }

    pub fn length(&self) -> f64 {
        let (a, b) = (self.a64(), self.b64());
        (b[0] - a[0]).hypot(b[1] - a[1])
    }

    pub fn centre(&self) -> [f64; 2] {
        self.at(0.5)
    }

    /// The axis point at `t` (0 at `a`, 1 at `b`).
    pub fn at(&self, t: f64) -> [f64; 2] {
        let (a, b) = (self.a64(), self.b64());
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    }

    /// The nearest axis point to `p` and the offset from it.
    fn project(&self, p: [f64; 2]) -> ([f64; 2], [f64; 2]) {
        let (a, b) = (self.a64(), self.b64());
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dz * dz;
        let t = if l2 > 1e-12 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let q = [a[0] + dx * t, a[1] + dz * t];
        (q, [p[0] - q[0], p[1] - q[1]])
    }

    /// How far `p` is outside the capsule (negative inside).
    pub fn distance(&self, p: [f64; 2]) -> f64 {
        let (_, v) = self.project(p);
        v[0].hypot(v[1]) - self.half as f64
    }

    /// `p` moved into the capsule grown by `grow` (negative: shrunk; never
    /// below a 0.05 m core).
    pub fn clamp(&self, p: [f64; 2], grow: f64) -> [f64; 2] {
        let (q, v) = self.project(p);
        let r = (self.half as f64 + grow).max(0.05);
        let d = v[0].hypot(v[1]);
        if d <= r {
            p
        } else {
            [q[0] + v[0] / d * r, q[1] + v[1] / d * r]
        }
    }
}

/// A place a bird can stand above the ground: an eave edge's middle (the
/// roof's edge, `yaw` its outward heading, `half_len` how far along the edge
/// the birds may spread) or a girder under a deck. World metres.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Perch {
    pub pos: [f32; 3],
    pub yaw: f32,
    pub half_len: f32,
    pub kind: u8,
}

impl Perch {
    /// The standing point `off` metres along the edge.
    fn slot(&self, off: f64) -> [f64; 3] {
        let yaw = self.yaw as f64;
        let along = [yaw.cos(), -yaw.sin()];
        [self.pos[0] as f64 + along[0] * off, self.pos[1] as f64, self.pos[2] as f64 + along[1] * off]
    }

    fn out(&self) -> [f64; 2] {
        let yaw = self.yaw as f64;
        [yaw.sin(), yaw.cos()]
    }
}

/// The gridded habitat (built by eo-app `fauna::build_habitat`): per cell a
/// score (0..255 = 0..1) and kind bits, and the ground spots and perches of
/// the scored cells, packed by cell.
#[derive(Clone, Debug, Default)]
pub struct Habitat {
    /// The grid's corner (x, z), world metres.
    pub origin: [f64; 2],
    /// The cell edge, world metres.
    pub cell: f64,
    pub w: usize,
    pub h: usize,
    pub score: Vec<u8>,
    pub kinds: Vec<u8>,
    spot_start: Vec<u32>,
    pub spots: Vec<GroundSpot>,
    perch_start: Vec<u32>,
    pub perches: Vec<Perch>,
}

impl Habitat {
    /// Pack a grid: `score` and `kinds` row-major (z then x), the spots and
    /// perches tagged with their cell index (any order; kept stable per cell).
    pub fn pack(origin: [f64; 2], cell: f64, w: usize, h: usize, score: Vec<u8>, kinds: Vec<u8>, mut spots: Vec<(u32, GroundSpot)>, mut perches: Vec<(u32, Perch)>) -> Self {
        assert_eq!(score.len(), w * h, "one score per cell");
        assert_eq!(kinds.len(), w * h, "one kind byte per cell");
        let n = w * h;
        spots.retain(|(c, _)| (*c as usize) < n);
        perches.retain(|(c, _)| (*c as usize) < n);
        spots.sort_by_key(|(c, _)| *c);
        perches.sort_by_key(|(c, _)| *c);
        let starts = |cells: &mut dyn Iterator<Item = u32>| {
            let mut start = vec![0u32; n + 1];
            for c in cells {
                start[c as usize + 1] += 1;
            }
            for i in 0..n {
                start[i + 1] += start[i];
            }
            start
        };
        let spot_start = starts(&mut spots.iter().map(|(c, _)| *c));
        let perch_start = starts(&mut perches.iter().map(|(c, _)| *c));
        let mut spots: Vec<GroundSpot> = spots.into_iter().map(|(_, s)| s).collect();
        let mut perches: Vec<Perch> = perches.into_iter().map(|(_, p)| p).collect();
        spots.shrink_to_fit();
        perches.shrink_to_fit();
        Habitat { origin, cell, w, h, score, kinds, spot_start, spots, perch_start, perches }
    }

    pub fn cells(&self) -> usize {
        self.w * self.h
    }

    pub fn cell_at(&self, x: f64, z: f64) -> Option<usize> {
        let (fx, fz) = ((x - self.origin[0]) / self.cell, (z - self.origin[1]) / self.cell);
        if !(fx >= 0.0 && fz >= 0.0) {
            return None;
        }
        let (i, j) = (fx as usize, fz as usize);
        (i < self.w && j < self.h).then_some(j * self.w + i)
    }

    pub fn cell_centre(&self, c: usize) -> [f64; 2] {
        let (i, j) = (c % self.w, c / self.w);
        [self.origin[0] + (i as f64 + 0.5) * self.cell, self.origin[1] + (j as f64 + 0.5) * self.cell]
    }

    /// The cell's score, 0..1.
    pub fn score(&self, c: usize) -> f64 {
        self.score.get(c).map_or(0.0, |&s| s as f64 / 255.0)
    }

    pub fn score_at(&self, x: f64, z: f64) -> f64 {
        self.cell_at(x, z).map_or(0.0, |c| self.score(c))
    }

    pub fn kinds_at(&self, x: f64, z: f64) -> u8 {
        self.cell_at(x, z).map_or(0, |c| self.kinds[c])
    }

    pub fn spot_range(&self, c: usize) -> std::ops::Range<usize> {
        if self.spot_start.len() <= c + 1 {
            return 0..0;
        }
        self.spot_start[c] as usize..self.spot_start[c + 1] as usize
    }

    pub fn perch_range(&self, c: usize) -> std::ops::Range<usize> {
        if self.perch_start.len() <= c + 1 {
            return 0..0;
        }
        self.perch_start[c] as usize..self.perch_start[c + 1] as usize
    }

    pub fn spots_of(&self, c: usize) -> &[GroundSpot] {
        &self.spots[self.spot_range(c)]
    }

    pub fn perches_of(&self, c: usize) -> &[Perch] {
        &self.perches[self.perch_range(c)]
    }

    /// The cells within one step of `c` (itself first, then row-major).
    fn neighbourhood(&self, c: usize) -> impl Iterator<Item = usize> + '_ {
        let (i, j) = ((c % self.w) as i64, (c / self.w) as i64);
        std::iter::once(c).chain((-1i64..=1).flat_map(move |dj| (-1i64..=1).map(move |di| (di, dj))).filter_map(move |(di, dj)| {
            let (ii, jj) = (i + di, j + dj);
            ((di, dj) != (0, 0) && ii >= 0 && jj >= 0 && (ii as usize) < self.w && (jj as usize) < self.h).then(|| jj as usize * self.w + ii as usize)
        }))
    }

    /// Heap bytes held by the grid.
    pub fn heap_bytes(&self) -> usize {
        self.score.capacity()
            + self.kinds.capacity()
            + 4 * (self.spot_start.capacity() + self.perch_start.capacity())
            + std::mem::size_of::<GroundSpot>() * self.spots.capacity()
            + std::mem::size_of::<Perch>() * self.perches.capacity()
    }
}

// ---------------------------------------------------------------- behaviour constants

/// The most birds materialised at once (the creature draw's budget).
pub const MAX_BIRDS: usize = 200;
/// Flock size at the lowest and the highest score.
pub const FLOCK_MIN: usize = 4;
pub const FLOCK_MAX: usize = 30;
/// Sites: one candidate per block of `SITE_BLOCK` x `SITE_BLOCK` cells, from
/// its best cell, if that scores at least `SITE_MIN_SCORE`; it holds a flock
/// at a share of `SITE_SHARE * smooth(SITE_MIN_SCORE, 1, score)`. INFERRED
/// (several flocks round a busy plaza, one now and then by a cafe).
pub const SITE_BLOCK: usize = 2;
pub const SITE_MIN_SCORE: f64 = 0.2;
pub const SITE_SHARE: f64 = 0.5;
/// How often the flocks in range are checked, fixed steps (0.5 s).
pub const MANAGE_EVERY: u64 = 30;
/// The player within this walks a bird away (research: walk first).
pub const WARY_M: f64 = 6.0;
/// The player within this flushes a bird in a quiet place (research: ~4.6 m
/// in parks), and in the busiest (transit, plazas, crowds).
pub const FLUSH_M: f64 = 4.5;
pub const FLUSH_BUSY_M: f64 = 2.5;
/// Birds of the flock within this of the first to go go too.
pub const FLUSH_SPREAD_M: f64 = 10.0;
/// A walker within this makes a bird step aside.
pub const STEP_ASIDE_M: f64 = 1.2;
/// Walking speeds, m/s: foraging, walking away from the player, stepping aside.
pub const WALK_MIN: f64 = 0.3;
pub const WALK_MAX: f64 = 0.6;
pub const WARY_WALK: f64 = 0.9;
pub const ASIDE_WALK: f64 = 0.8;
/// How far round the anchor a bird forages, m (one reach per bird).
pub const REACH_MIN: f64 = 3.0;
pub const REACH_MAX: f64 = 6.0;
/// How far a wary bird may walk out of its spot, m.
pub const WARY_SLACK_M: f64 = 1.0;
/// The anchor's drift along its spot, m/s at most. INFERRED.
pub const DRIFT_MAX: f64 = 0.08;
/// Cruise speed in flight, m/s.
pub const CRUISE_MIN: f64 = 8.0;
pub const CRUISE_MAX: f64 = 10.0;
/// Time on a perch before the return flight, s.
pub const PERCH_MIN_S: f64 = 20.0;
pub const PERCH_MAX_S: f64 = 90.0;
/// A perched bird waits while the player is this near its anchor, m.
pub const RETURN_CLEAR_M: f64 = 10.0;
/// The take-off clip's length, s, and the distance to go that starts the
/// landing clip, m. INFERRED from the rig's clips (TakeOff ~0.45 s).
pub const TAKEOFF_S: f64 = 0.45;
pub const LAND_M: f64 = 2.2;
/// Braking in the last metres of a flight, m/s^2. INFERRED.
const LAND_DECEL: f64 = 5.0;
/// Clip cycles: a walk cycle's length, m; a peck's and a stand's period, s;
/// wing beats in flight, Hz. INFERRED (a rock pigeon's wing beat is ~5-6 Hz).
pub const WALK_CYCLE_M: f64 = 0.14;
pub const EAT_CYCLE_S: f64 = 0.8;
pub const IDLE_CYCLE_S: f64 = 3.0;
pub const FLAP_HZ: f64 = 5.5;
/// The share of a flock still on the ground in heavy rain (the rest shelter on perches).
pub const RAIN_FLOOR: f64 = 0.3;
/// Where birds leave to (or come from) when no perch is near: this far and
/// this high, m.
const AWAY_M: f64 = 45.0;
const AWAY_UP_M: f64 = 14.0;
/// Two ground birds keep this far apart, m.
const SPACING_M: f64 = 0.28;
/// Flush events are kept this long, s.
pub const EVENT_KEEP_S: f64 = 5.0;
/// Bird ids: `BIRD_ID_BASE + (site cell << 5) + k` (the residents' ids end below it).
pub const BIRD_ID_BASE: u32 = 0x7000_0000;

/// American crow (`--crows`) behaviour constants. Research (Cornell Lab All
/// About Birds, NPS Presidio, Golden Gate Bird Alliance): crows forage in small
/// family groups on open park lawns, fields, golf courses and woodland edges
/// beside tall trees; nest and roost high in tree crowns (`PERCH_TREE`); patrol
/// between canopy perches and foraging turf by day; flush earlier and fly
/// higher/faster with deeper wingbeats (~3.8 Hz) than rock pigeons.
pub const CROW_FLOCK_MIN: usize = 2;
pub const CROW_FLOCK_MAX: usize = 7;
pub const CROW_SITE_MIN_SCORE: f64 = 0.25;
pub const CROW_SITE_SHARE: f64 = 0.55;
pub const CROW_WARY_M: f64 = 8.5;
pub const CROW_FLUSH_M: f64 = 6.5;
pub const CROW_FLUSH_BUSY_M: f64 = 4.2;
pub const CROW_FLUSH_SPREAD_M: f64 = 16.0;
pub const CROW_WALK_MIN: f64 = 0.45;
pub const CROW_WALK_MAX: f64 = 0.80;
pub const CROW_WARY_WALK: f64 = 1.15;
pub const CROW_REACH_MIN: f64 = 5.0;
pub const CROW_REACH_MAX: f64 = 10.0;
pub const CROW_CRUISE_MIN: f64 = 10.0;
pub const CROW_CRUISE_MAX: f64 = 12.8;
pub const CROW_PERCH_MIN_S: f64 = 18.0;
pub const CROW_PERCH_MAX_S: f64 = 55.0;
pub const CROW_RETURN_CLEAR_M: f64 = 14.0;
pub const CROW_WALK_CYCLE_M: f64 = 0.22;
pub const CROW_FLAP_HZ: f64 = 3.8;
const CROW_SPACING_M: f64 = 0.50;
/// Daytime ground foraging duration before a crow naturally lifts to a home tree perch, s.
const CROW_PATROL_MIN_S: f64 = 25.0;
const CROW_PATROL_MAX_S: f64 = 75.0;
/// Crow bird ids (`CROW_ID_BASE + (site cell << 5) + k`) and flock id namespace
/// (`CROW_FLOCK_OFFSET | cell`) so they never collide with pigeons.
pub const CROW_ID_BASE: u32 = 0x7400_0000;
pub const CROW_FLOCK_OFFSET: u32 = 0x4000_0000;
/// Cap on simultaneous crows when both `--pigeons` and `--crows` are enabled,
/// leaving room for pigeons within `MAX_BIRDS`.
const CROW_SHARED_CAP: usize = 64;

fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The city sound's daylight curve for birds (eo-audio `city.rs`).
pub fn day_factor(hour: f64) -> f64 {
    let h = hour.rem_euclid(24.0);
    smooth(5.5, 7.5, h) * (1.0 - smooth(19.0, 21.0, h))
}

/// The city sound's dry-weather curve (eo-audio `city.rs`).
pub fn dry_factor(rain_mm_h: f64) -> f64 {
    1.0 - smooth(0.3, 3.0, rain_mm_h.max(0.0))
}

/// The share of a pigeon flock on the ground at `hour` in `rain_mm_h`.
pub fn ground_share(hour: f64, rain_mm_h: f64) -> f64 {
    day_factor(hour) * (RAIN_FLOOR + (1.0 - RAIN_FLOOR) * dry_factor(rain_mm_h))
}

/// The share of an American crow family foraging on the ground at `hour` in
/// `rain_mm_h` (the rest stay as canopy sentinels in their home trees by day,
/// and all roost in their home trees at night).
pub fn crow_ground_share(hour: f64, rain_mm_h: f64) -> f64 {
    day_factor(hour) * (0.20 + 0.45 * dry_factor(rain_mm_h))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Species {
    Pigeon,
    Crow,
}

#[inline]
fn draw(seed: u32, id: u32, salt: &str, n: u32) -> f64 {
    Key::new().str("pigeon").int(seed as u64).str(":").int(id as u64).sep().str(salt).int(n as u64).draw()
}

#[inline]
fn draw_sp(sp: Species, seed: u32, id: u32, salt: &str, n: u32) -> f64 {
    match sp {
        Species::Pigeon => draw(seed, id, salt, n),
        Species::Crow => Key::new().str("crow").int(seed as u64).str(":").int(id as u64).sep().str(salt).int(n as u64).draw(),
    }
}

fn wrap(a: f64) -> f64 {
    (a + PI).rem_euclid(TAU) - PI
}

fn turn_toward(h: f64, target: f64, max: f64) -> f64 {
    wrap(h + wrap(target - h).clamp(-max, max))
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn unit(v: [f64; 2]) -> Option<[f64; 2]> {
    let l = v[0].hypot(v[1]);
    (l > 1e-9).then(|| [v[0] / l, v[1] / l])
}

fn bez(p: &[[f64; 3]; 4], t: f64) -> [f64; 3] {
    let u = 1.0 - t;
    let (a, b, c, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    std::array::from_fn(|k| a * p[0][k] + b * p[1][k] + c * p[2][k] + d * p[3][k])
}

fn bez_d(p: &[[f64; 3]; 4], t: f64) -> [f64; 3] {
    let u = 1.0 - t;
    std::array::from_fn(|k| 3.0 * u * u * (p[1][k] - p[0][k]) + 6.0 * u * t * (p[2][k] - p[1][k]) + 3.0 * t * t * (p[3][k] - p[2][k]))
}

// ---------------------------------------------------------------- output

/// What a bird is doing (`BirdInstance::state`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BirdState {
    Ground = 0,
    Wary = 1,
    Flushed = 2,
    TakeOff = 3,
    Flying = 4,
    Land = 5,
    Perched = 6,
    /// Out of sight (left with no perch near, or not yet arrived); not drawn.
    Away = 7,
}

/// The clip the drawn bird plays (`BirdInstance::clip`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BirdClip {
    Walk = 0,
    Idle = 1,
    Eat = 2,
    TakeOff = 3,
    Fly = 4,
    Land = 5,
}

impl BirdClip {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Walk,
            1 => Self::Idle,
            2 => Self::Eat,
            3 => Self::TakeOff,
            4 => Self::Fly,
            5 => Self::Land,
            _ => return None,
        })
    }
}

/// `BirdInstance::flags`: the open-wing model (take-off, flight, landing).
pub const FLAG_WINGS_OPEN: u16 = 1;
/// Asleep on its perch for the night.
pub const FLAG_ROOSTING: u16 = 2;
/// On its way back from a perch.
pub const FLAG_RETURNING: u16 = 4;
/// American crow (`--crows`); unset for rock pigeon (`--pigeons`).
pub const FLAG_CROW: u16 = 8;

/// One drawn bird, 52 bytes, `Pod`. Absolute world metres (x east, y up,
/// z south). `pos[1]` is NaN on the ground (Ground, Wary, Flushed): the feed
/// stands the bird on the drawn ground; in the air or on a perch it is the
/// height. `ground_y` is the sim's estimate of the ground under the bird's
/// spot, for blending a take-off or a landing onto the drawn ground.
/// `heading` as `AgentInstance` (`atan2(dx, dz)`); `pitch` nose up +, `bank`
/// right wing down +, radians. `phase` is 0..1 through a one-shot clip
/// (TakeOff, Land) or through the current cycle of a looping one (a walk
/// cycle per `WALK_CYCLE_M`, a peck per `EAT_CYCLE_S`, a stand per
/// `IDLE_CYCLE_S`, a wing beat at `FLAP_HZ`); `elapsed` the seconds in the
/// clip. Compare records by bits (`to_bits`): ground birds hold a NaN.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BirdInstance {
    pub pos: [f32; 3],
    pub ground_y: f32,
    pub heading: f32,
    pub pitch: f32,
    pub bank: f32,
    pub speed: f32,
    pub phase: f32,
    pub elapsed: f32,
    /// `BirdClip`.
    pub clip: u8,
    /// `BirdState`.
    pub state: u8,
    /// `FLAG_*`.
    pub flags: u16,
    /// Stable per bird (`BIRD_ID_BASE + (site << 5) + k`).
    pub id: u32,
    /// The flock's id: its site cell.
    pub flock: u32,
}

const _: () = assert!(std::mem::size_of::<BirdInstance>() == 52);

impl BirdInstance {
    pub fn on_ground(&self) -> bool {
        self.pos[1].is_nan()
    }

    pub fn wings_open(&self) -> bool {
        self.flags & FLAG_WINGS_OPEN != 0
    }

    pub fn is_crow(&self) -> bool {
        self.flags & FLAG_CROW != 0
    }

    pub fn clip(&self) -> Option<BirdClip> {
        BirdClip::from_u8(self.clip)
    }

    /// The record's bits (for hashing and comparing: NaN-safe).
    pub fn bits(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

/// Something the flocks did that a listener cares about.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FaunaEvent {
    /// A flock went up: where (the first bird's ground point, `ground_y` as
    /// its height), which flock, how many birds, and the fauna step.
    Flush { step: u64, pos: [f32; 3], flock: u32, birds: u32 },
}

impl FaunaEvent {
    pub fn step(&self) -> u64 {
        match self {
            FaunaEvent::Flush { step, .. } => *step,
        }
    }
}

// ---------------------------------------------------------------- inputs

/// What the caller tells the layer (`FaunaHandle`), read once per advance.
#[derive(Clone, Debug, PartialEq)]
pub struct FaunaInput {
    /// Local time, hours.
    pub hour: f64,
    pub rain_mm_h: f64,
    /// The player's feet (x, y, z), world metres; None in a car or with no player.
    pub player: Option<[f64; 3]>,
    /// Walkers beside the regions' own (other players, say), (x, z).
    pub walkers: Vec<[f64; 2]>,
    /// (a clip's `flock`) One pigeon flock put down where the caller says, its
    /// feet (x, y, z) and how many birds, on top of the city's own.
    pub staged: Option<([f64; 3], u8)>,
}

impl Default for FaunaInput {
    fn default() -> Self {
        FaunaInput { hour: 12.0, rain_mm_h: 0.0, player: None, walkers: vec![], staged: None }
    }
}

/// The handle the caller writes the layer's inputs through, from any thread
/// (as the corridor layer's hour handle).
#[derive(Clone, Default)]
pub struct FaunaHandle {
    inner: Arc<Mutex<FaunaInput>>,
}

impl FaunaHandle {
    pub fn set_hour(&self, hour: f64) {
        self.inner.lock().unwrap().hour = hour;
    }

    pub fn set_rain(&self, rain_mm_h: f64) {
        self.inner.lock().unwrap().rain_mm_h = rain_mm_h;
    }

    pub fn set_player(&self, feet: Option<[f64; 3]>) {
        self.inner.lock().unwrap().player = feet;
    }

    pub fn set_staged(&self, staged: Option<([f64; 3], u8)>) {
        self.inner.lock().unwrap().staged = staged;
    }

    pub fn set_walkers(&self, walkers: &[[f64; 2]]) {
        let mut m = self.inner.lock().unwrap();
        m.walkers.clear();
        m.walkers.extend_from_slice(walkers);
    }

    pub fn get(&self) -> FaunaInput {
        self.inner.lock().unwrap().clone()
    }
}

// ---------------------------------------------------------------- the layer

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dest {
    Perch,
    Ground,
    Away,
}

#[derive(Clone, Copy, Debug)]
struct Flight {
    p: [[f64; 3]; 4],
    t: f64,
    time: f64,
    cruise: f64,
    dest: Dest,
    land_rem: f64,
}

#[derive(Clone, Debug)]
struct Bird {
    id: u32,
    state: BirdState,
    x: f64,
    z: f64,
    /// Height in the air or on a perch.
    y: f64,
    heading: f64,
    pitch: f64,
    bank: f64,
    speed: f64,
    clip: BirdClip,
    clip_t: f64,
    walked: f64,
    target: [f64; 2],
    timer: f64,
    /// The bird's draw counter.
    n: u32,
    walk_v: f64,
    reach: f64,
    u_active: f64,
    active: bool,
    flight: Option<Flight>,
    /// (perch index into the habitat, offset along its edge).
    perch: Option<(usize, f64)>,
    returning: bool,
    ground_y: f64,
    /// Seconds of daytime ground foraging before a crow spontaneously flies to a home tree perch.
    patrol_timer: f64,
}

impl Bird {
    fn set_clip(&mut self, c: BirdClip) {
        if self.clip != c {
            self.clip = c;
            self.clip_t = 0.0;
        }
    }

    fn xz(&self) -> [f64; 2] {
        [self.x, self.z]
    }

    fn on_ground(&self) -> bool {
        matches!(self.state, BirdState::Ground | BirdState::Wary | BirdState::Flushed)
    }

    fn next(&mut self) -> u32 {
        self.n = self.n.wrapping_add(1);
        self.n
    }
}

#[derive(Clone, Debug)]
struct Flock {
    id: u32,
    species: Species,
    site: [f64; 2],
    /// How used to people the birds are (0 quiet .. 1 busy), from the kinds.
    kind_busy: f64,
    /// The spot the anchor is on (index into the habitat's spots).
    spot: usize,
    anchor_t: f64,
    drift_v: f64,
    drift_timer: f64,
    drift_n: u32,
    /// The spots and perches of the site's 3 x 3 cells.
    spots: Vec<usize>,
    perches: Vec<usize>,
    birds: Vec<Bird>,
    flushes: u32,
    /// Walkers near the anchor this advance, (x, z).
    walkers: Vec<[f64; 2]>,
}

/// What every bird of a step reads.
struct Ctx<'a> {
    hab: &'a Habitat,
    species: Species,
    seed: u32,
    dt: f64,
    player: Option<[f64; 2]>,
    /// Activity thresholds: a bird becomes active below `lo`, stays below `hi`.
    lo: f64,
    hi: f64,
    /// Daytime factor (0 night .. 1 day), for crow sentinel tree-to-tree flights.
    day: f64,
}

/// The urban bird layer (rock pigeons `--pigeons`, American crows `--crows`).
pub struct Pigeons {
    habitat: Arc<Habitat>,
    pigeons_on: bool,
    staged: Option<([f64; 3], u8)>,
    crow_habitat: Option<Arc<Habitat>>,
    seed: u32,
    handle: FaunaHandle,
    input: FaunaInput,
    centre: Option<[f64; 2]>,
    flocks: Vec<Flock>,
    steps: u64,
    time: f64,
    region_walkers: Vec<[f64; 2]>,
    /// The birds in range (`BirdInstance`), written after each advance.
    pub out: Vec<BirdInstance>,
    /// The flushes of the last `EVENT_KEEP_S`, oldest first.
    pub events: Vec<FaunaEvent>,
    /// The last advance's stepping time, ns.
    pub last_ns: u64,
}

impl Pigeons {
    pub fn new(habitat: Arc<Habitat>, seed: u32) -> Self {
        Self::new_with_species(Some(habitat), None, seed)
    }

    /// Create the fauna layer with independent pigeon and/or American crow habitats.
    /// When `crow_habitat` is `None` and `pigeon_habitat` is `Some`, output is
    /// bit-identical to [`Pigeons::new`].
    pub fn new_with_species(pigeon_habitat: Option<Arc<Habitat>>, crow_habitat: Option<Arc<Habitat>>, seed: u32) -> Self {
        let handle = FaunaHandle::default();
        let pigeons_on = pigeon_habitat.is_some();
        let habitat = pigeon_habitat.unwrap_or_else(|| Arc::new(Habitat::default()));
        Pigeons { habitat, pigeons_on, crow_habitat, seed, input: handle.get(), handle, staged: None, centre: None, flocks: vec![], steps: 0, time: 0.0, region_walkers: vec![], out: vec![], events: vec![], last_ns: 0 }
    }

    /// The handle the caller writes the hour, rain, player and walkers through.
    pub fn handle(&self) -> FaunaHandle {
        self.handle.clone()
    }

    pub fn habitat(&self) -> &Arc<Habitat> {
        &self.habitat
    }

    pub fn crow_habitat(&self) -> Option<&Arc<Habitat>> {
        self.crow_habitat.as_ref()
    }

    pub fn flocks(&self) -> usize {
        self.flocks.len()
    }

    pub fn birds(&self) -> usize {
        self.flocks.iter().map(|f| f.birds.len()).sum()
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    /// The flocks in range: (id, site, birds).
    pub fn flock_sites(&self) -> Vec<(u32, [f64; 2], usize)> {
        self.flocks.iter().map(|f| (f.id, f.site, f.birds.len())).collect()
    }

    /// Read the caller's inputs and the walkers near the flocks (once per
    /// advance, before its steps). `focus` stands in for the player when the
    /// caller gives none.
    pub fn begin(&mut self, focus: Option<[f64; 2]>, walkers: impl Iterator<Item = [f64; 2]>) {
        self.input = self.handle.get();
        if self.input.staged != self.staged {
            self.stage();
        }
        self.centre = self.input.player.map(|p| [p[0], p[2]]).or(focus);
        self.region_walkers.clear();
        if let Some(c) = self.centre {
            let r = DEMATERIALIZE_RADIUS_M + 20.0;
            self.region_walkers.extend(walkers.filter(|w| dist2(*w, c) <= r));
        }
        let hab_pigeon = &self.habitat;
        let hab_crow = self.crow_habitat.as_deref();
        for f in &mut self.flocks {
            let (hab, reach_max) = match f.species {
                Species::Pigeon => (hab_pigeon.as_ref(), REACH_MAX),
                Species::Crow => (hab_crow.unwrap_or(hab_pigeon.as_ref()), CROW_REACH_MAX),
            };
            let reach = reach_max + WARY_SLACK_M + STEP_ASIDE_M + 6.0;
            let spot = hab.spots[f.spot];
            f.walkers.clear();
            for w in self.region_walkers.iter().chain(&self.input.walkers) {
                if spot.distance(*w) <= reach {
                    f.walkers.push(*w);
                }
            }
        }
    }

    /// Put the asked flock down (or take the last one away): its own round spot
    /// of ground where the caller says, the city's perches around it, and every
    /// bird on the ground.
    fn stage(&mut self) {
        self.staged = self.input.staged;
        self.flocks.retain(|f| f.id != STAGED_FLOCK);
        let Some((at, birds)) = self.staged else { return };
        let hab = &self.habitat;
        let Some(like) = (0..hab.cells()).find(|&c| !hab.spot_range(c).is_empty()) else { return };
        let n = usize::from(birds).clamp(1, 32);
        let spot = hab.spots.len();
        let near: Vec<usize> = hab.cell_at(at[0], at[2]).map_or_else(Vec::new, |c| hab.neighbourhood(c).flat_map(|c| hab.perch_range(c)).collect());
        Arc::make_mut(&mut self.habitat).spots.push(GroundSpot::disc([at[0], at[2]], STAGED_SPOT_M, at[1], KIND_PLAZA));
        let mut f = materialise(Species::Pigeon, self.seed, &self.habitat, like, n, 1.0);
        let top = BIRD_ID_BASE + ((self.habitat.cells() as u32) << 5);
        (f.id, f.site, f.spot, f.spots, f.perches, f.anchor_t, f.kind_busy) = (STAGED_FLOCK, [at[0], at[2]], spot, vec![spot], near, 0.0, 1.0);
        for (k, b) in f.birds.iter_mut().enumerate() {
            let a = k as f64 * 2.4;
            let r = STAGED_SPOT_M * ((k as f64 + 0.5) / n as f64).sqrt();
            (b.id, b.x, b.z, b.y, b.ground_y) = (top + k as u32, at[0] + r * a.cos(), at[2] + r * a.sin(), at[1], at[1]);
            (b.target, b.u_active, b.active) = ([b.x, b.z], 0.0, true);
        }
        self.flocks.push(f);
    }

    /// One fixed step of `dt` seconds.
    pub fn step(&mut self, dt: f64) {
        if self.steps % MANAGE_EVERY == 0 {
            self.manage();
        }
        let day = day_factor(self.input.hour);
        let share_p = ground_share(self.input.hour, self.input.rain_mm_h);
        let lo_p = share_p * 1.06 - 0.04;
        let share_c = crow_ground_share(self.input.hour, self.input.rain_mm_h);
        let lo_c = share_c * 1.06 - 0.04;
        let player = self.input.player.map(|p| [p[0], p[2]]);
        let cx_p = Ctx { hab: &self.habitat, species: Species::Pigeon, seed: self.seed, dt, player, lo: lo_p, hi: lo_p + 0.03, day };
        let cx_c = self.crow_habitat.as_deref().map(|hab| Ctx { hab, species: Species::Crow, seed: self.seed, dt, player, lo: lo_c, hi: lo_c + 0.03, day });
        for f in &mut self.flocks {
            let cx = match f.species {
                Species::Pigeon => &cx_p,
                Species::Crow => cx_c.as_ref().unwrap_or(&cx_p),
            };
            step_flock(f, cx, &mut self.events, self.steps);
        }
        self.steps += 1;
        self.time += dt;
        let keep = (EVENT_KEEP_S / dt.max(1e-6)).ceil() as u64;
        let now = self.steps;
        self.events.retain(|e| e.step() + keep >= now);
    }

    /// Write `out` from the birds' state (after an advance's steps).
    pub fn write_output(&mut self) {
        self.out.clear();
        let roost = day_factor(self.input.hour) < 0.5;
        for f in &self.flocks {
            let crow = f.species == Species::Crow;
            let walk_cycle = if crow { CROW_WALK_CYCLE_M } else { WALK_CYCLE_M };
            let flap_hz = if crow { CROW_FLAP_HZ } else { FLAP_HZ };
            for b in &f.birds {
                if b.state == BirdState::Away {
                    continue;
                }
                let mut flags = if crow { FLAG_CROW } else { 0 };
                let phase = match b.clip {
                    BirdClip::Walk => (b.walked / walk_cycle).fract(),
                    BirdClip::Eat => (b.clip_t / EAT_CYCLE_S).fract(),
                    BirdClip::Idle => (b.clip_t / IDLE_CYCLE_S).fract(),
                    BirdClip::Fly => (b.clip_t * flap_hz).fract(),
                    BirdClip::TakeOff => b.flight.map_or(1.0, |fl| (fl.time / TAKEOFF_S).min(1.0)),
                    BirdClip::Land => b.flight.map_or(1.0, |fl| {
                        let rem = dist3(bez(&fl.p, fl.t), fl.p[3]);
                        (1.0 - rem / fl.land_rem.max(1e-3)).clamp(0.0, 1.0)
                    }),
                };
                if matches!(b.state, BirdState::TakeOff | BirdState::Flying | BirdState::Land) {
                    flags |= FLAG_WINGS_OPEN;
                }
                if b.state == BirdState::Perched && !b.active && roost {
                    flags |= FLAG_ROOSTING;
                }
                if b.returning {
                    flags |= FLAG_RETURNING;
                }
                let y = if b.on_ground() { f32::NAN } else { b.y as f32 };
                self.out.push(BirdInstance {
                    pos: [b.x as f32, y, b.z as f32],
                    ground_y: b.ground_y as f32,
                    heading: b.heading as f32,
                    pitch: b.pitch as f32,
                    bank: b.bank as f32,
                    speed: b.speed as f32,
                    phase: phase as f32,
                    elapsed: b.clip_t as f32,
                    clip: b.clip as u8,
                    state: b.state as u8,
                    flags,
                    id: b.id,
                    flock: f.id,
                });
            }
        }
    }

    /// A NaN-safe hash of `out` and `events` (tests, determinism).
    pub fn fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.steps.hash(&mut h);
        for b in &self.out {
            b.bits().hash(&mut h);
        }
        for e in &self.events {
            let FaunaEvent::Flush { step, pos, flock, birds } = *e;
            (step, pos.map(f32::to_bits), flock, birds).hash(&mut h);
        }
        h.finish()
    }

    /// Drop the flocks out of range and materialise the sites coming into it.
    fn manage(&mut self) {
        let Some(c) = self.centre else { return };
        self.flocks.retain(|f| dist2(f.site, c) <= DEMATERIALIZE_RADIUS_M);
        let mut total: usize = self.flocks.iter().map(|f| f.birds.len()).sum();
        // When both species are active, run crows first up to `CROW_SHARED_CAP`
        // so dense pigeon plazas never starve bordering parks of crows; when
        // only pigeons are active, this block is skipped completely.
        if let Some(hab) = self.crow_habitat.clone() {
            let cap = if self.pigeons_on { CROW_SHARED_CAP } else { MAX_BIRDS };
            let mut crow_total: usize = self.flocks.iter().filter(|f| f.species == Species::Crow).map(|f| f.birds.len()).sum();
            self.manage_species(c, &hab, Species::Crow, &mut total, &mut crow_total, cap);
        }
        if self.pigeons_on {
            let hab = self.habitat.clone();
            let mut pigeon_total: usize = self.flocks.iter().filter(|f| f.species == Species::Pigeon).map(|f| f.birds.len()).sum();
            self.manage_species(c, &hab, Species::Pigeon, &mut total, &mut pigeon_total, MAX_BIRDS);
        }
    }

    fn manage_species(&mut self, c: [f64; 2], hab: &Habitat, species: Species, total: &mut usize, sp_total: &mut usize, sp_cap: usize) {
        if hab.w == 0 || hab.h == 0 {
            return;
        }
        let r = MATERIALIZE_RADIUS_M;
        let to_cell = |v: f64, o: f64, n: usize| (((v - o) / hab.cell).floor().max(0.0) as usize).min(n - 1);
        let (i0, i1) = (to_cell(c[0] - r, hab.origin[0], hab.w), to_cell(c[0] + r, hab.origin[0], hab.w));
        let (j0, j1) = (to_cell(c[1] - r, hab.origin[1], hab.h), to_cell(c[1] + r, hab.origin[1], hab.h));
        let bw = hab.w.div_ceil(SITE_BLOCK);
        let (min_score, site_share, id_offset) = match species {
            Species::Pigeon => (SITE_MIN_SCORE, SITE_SHARE, 0u32),
            Species::Crow => (CROW_SITE_MIN_SCORE, CROW_SITE_SHARE, CROW_FLOCK_OFFSET),
        };
        let mut cands: Vec<(f64, usize)> = vec![];
        for bj in j0 / SITE_BLOCK..=j1 / SITE_BLOCK {
            for bi in i0 / SITE_BLOCK..=i1 / SITE_BLOCK {
                let mut best: Option<(u8, usize)> = None;
                for dj in 0..SITE_BLOCK {
                    for di in 0..SITE_BLOCK {
                        let (i, j) = (bi * SITE_BLOCK + di, bj * SITE_BLOCK + dj);
                        if i >= hab.w || j >= hab.h {
                            continue;
                        }
                        let cell = j * hab.w + i;
                        if hab.kinds[cell] & KIND_WOOD != 0 || hab.spot_range(cell).is_empty() {
                            continue;
                        }
                        if best.is_none_or(|(s, _)| hab.score[cell] > s) {
                            best = Some((hab.score[cell], cell));
                        }
                    }
                }
                let Some((_, cell)) = best else { continue };
                let score = hab.score(cell);
                if score < min_score {
                    continue;
                }
                let site = hab.cell_centre(cell);
                let d = dist2(site, c);
                let fid = id_offset | cell as u32;
                if d > r || self.flocks.iter().any(|f| f.id == fid) {
                    continue;
                }
                let block = (bj * bw + bi) as u32;
                if draw_sp(species, self.seed, block, "site", 0) >= site_share * smooth(min_score, 1.0, score) {
                    continue;
                }
                cands.push((d, cell));
            }
        }
        cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let share = match species {
            Species::Pigeon => ground_share(self.input.hour, self.input.rain_mm_h),
            Species::Crow => crow_ground_share(self.input.hour, self.input.rain_mm_h),
        };
        let lo = share * 1.06 - 0.04;
        for (_, cell) in cands {
            let n = flock_size(species, self.seed, hab, cell);
            if *total + n > MAX_BIRDS || *sp_total + n > sp_cap {
                continue;
            }
            *total += n;
            *sp_total += n;
            self.flocks.push(materialise(species, self.seed, hab, cell, n, lo));
        }
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// A staged flock's id and the radius of its ground, m.
pub const STAGED_FLOCK: u32 = u32::MAX - 1;
const STAGED_SPOT_M: f64 = 2.2;

/// 4-30 birds for rock pigeons, 2-7 birds for American crow family groups.
fn flock_size(species: Species, seed: u32, hab: &Habitat, cell: usize) -> usize {
    let s = hab.score(cell);
    let (fmin, fmax) = match species {
        Species::Pigeon => (FLOCK_MIN, FLOCK_MAX),
        Species::Crow => (CROW_FLOCK_MIN, CROW_FLOCK_MAX),
    };
    let n = fmin as f64 + (fmax - fmin) as f64 * s.powf(1.5) * (0.55 + 0.45 * draw_sp(species, seed, cell as u32, "size", 0));
    (n.round() as usize).clamp(fmin, fmax)
}

/// How used to people a flock is, from its cell's kinds (INFERRED: transit
/// and plazas busiest, food streets and piers busy, lawns quiet).
fn kind_busy(kinds: u8) -> f64 {
    let mut b: f64 = 0.0;
    for (bit, v) in [(KIND_TRANSIT, 1.0), (KIND_PLAZA, 0.8), (KIND_FOOD, 0.6), (KIND_PIER, 0.4)] {
        if kinds & bit != 0 {
            b = b.max(v);
        }
    }
    b
}

/// Perch indices preferred by `species`: crows strongly favour their tall tree
/// homes (`PERCH_TREE`), falling back to any available perch only when no tree
/// crown exists in the neighbourhood.
fn preferred_perches<'a>(species: Species, hab: &Habitat, perches: &'a [usize]) -> Vec<usize> {
    if species == Species::Crow {
        let trees: Vec<usize> = perches.iter().copied().filter(|&pi| hab.perches[pi].kind == PERCH_TREE).collect();
        if !trees.is_empty() {
            return trees;
        }
    }
    perches.to_vec()
}

fn materialise(species: Species, seed: u32, hab: &Habitat, cell: usize, n: usize, lo: f64) -> Flock {
    let cell_u32 = cell as u32;
    let id = match species {
        Species::Pigeon => cell_u32,
        Species::Crow => CROW_FLOCK_OFFSET | cell_u32,
    };
    let own = hab.spot_range(cell);
    let spot = own.start + ((draw_sp(species, seed, id, "spot", 0) * own.len() as f64) as usize).min(own.len() - 1);
    let mut spots = vec![];
    let mut perches = vec![];
    for c in hab.neighbourhood(cell) {
        if hab.kinds[c] & KIND_WOOD == 0 && hab.score[c] > 0 {
            spots.extend(hab.spot_range(c));
        }
        perches.extend(hab.perch_range(c));
    }
    let mut f = Flock {
        id,
        species,
        site: hab.cell_centre(cell),
        kind_busy: kind_busy(hab.kinds[cell]),
        spot,
        anchor_t: draw_sp(species, seed, id, "anchor", 0),
        drift_v: 0.0,
        drift_timer: 0.0,
        drift_n: 0,
        spots,
        perches,
        birds: Vec::with_capacity(n),
        flushes: 0,
        walkers: vec![],
    };
    let sp = hab.spots[f.spot];
    let anchor = sp.at(f.anchor_t);
    let roost_pool = preferred_perches(species, hab, &f.perches);
    let (id_base, wmin, wmax, rmin, rmax, pmin, pmax) = match species {
        Species::Pigeon => (BIRD_ID_BASE, WALK_MIN, WALK_MAX, REACH_MIN, REACH_MAX, PERCH_MIN_S, PERCH_MAX_S),
        Species::Crow => (CROW_ID_BASE, CROW_WALK_MIN, CROW_WALK_MAX, CROW_REACH_MIN, CROW_REACH_MAX, CROW_PERCH_MIN_S, CROW_PERCH_MAX_S),
    };
    for k in 0..n {
        let bid = id_base + (cell_u32 << 5) + k as u32;
        let u_active = draw_sp(species, seed, bid, "active", 0);
        let patrol_timer = if species == Species::Crow {
            CROW_PATROL_MIN_S + (CROW_PATROL_MAX_S - CROW_PATROL_MIN_S) * draw_sp(species, seed, bid, "patrol", 0)
        } else {
            0.0
        };
        let mut b = Bird {
            id: bid,
            state: BirdState::Ground,
            x: anchor[0],
            z: anchor[1],
            y: sp.y as f64,
            heading: TAU * draw_sp(species, seed, bid, "heading", 0) - PI,
            pitch: 0.0,
            bank: 0.0,
            speed: 0.0,
            clip: BirdClip::Idle,
            clip_t: 0.0,
            walked: 0.0,
            target: anchor,
            timer: 0.0,
            n: 0,
            walk_v: wmin + (wmax - wmin) * draw_sp(species, seed, bid, "walk", 0),
            reach: rmin + (rmax - rmin) * draw_sp(species, seed, bid, "reach", 0),
            u_active,
            active: u_active < lo,
            flight: None,
            perch: None,
            returning: false,
            ground_y: sp.y as f64,
            patrol_timer,
        };
        if b.active {
            let t = forage_target(species, seed, &mut b, &sp, anchor);
            (b.x, b.z) = (t[0], t[1]);
            b.target = t;
            b.clip = if draw_sp(species, seed, bid, "start", 0) < 0.65 { BirdClip::Eat } else { BirdClip::Idle };
            b.timer = 3.0 * draw_sp(species, seed, bid, "start-t", 0);
            b.clip_t = (b.timer * 0.37).fract();
        } else if !roost_pool.is_empty() {
            let pi = roost_pool[((draw_sp(species, seed, bid, "roost", 0) * roost_pool.len() as f64) as usize).min(roost_pool.len() - 1)];
            let p = hab.perches[pi];
            let off = (draw_sp(species, seed, bid, "slot", 0) - 0.5) * 2.0 * p.half_len as f64;
            let at = p.slot(off);
            (b.x, b.y, b.z) = (at[0], at[1], at[2]);
            b.state = BirdState::Perched;
            b.perch = Some((pi, off));
            b.heading = p.yaw as f64;
            b.timer = pmin + (pmax - pmin) * draw_sp(species, seed, bid, "perch", 0);
        } else {
            b.state = BirdState::Away;
        }
        f.birds.push(b);
    }
    f
}

/// A new foraging point within the bird's reach of the anchor, inside the spot.
fn forage_target(species: Species, seed: u32, b: &mut Bird, spot: &GroundSpot, anchor: [f64; 2]) -> [f64; 2] {
    let n = b.next();
    let r = b.reach * draw_sp(species, seed, b.id, "r", n).sqrt();
    let a = TAU * draw_sp(species, seed, b.id, "a", n);
    spot.clamp([anchor[0] + r * a.cos(), anchor[1] + r * a.sin()], -0.15)
}

/// The flight from `from` to `to`, leaving along `leave` (horizontal unit) and
/// arriving along `arrive` (the horizontal direction it is heading at the end).
fn plan_flight(species: Species, seed: u32, b: &mut Bird, from: [f64; 3], to: [f64; 3], leave: Option<[f64; 2]>, arrive: Option<[f64; 2]>, climb: f64, dest: Dest) -> Flight {
    let h = [to[0] - from[0], to[2] - from[2]];
    let l = h[0].hypot(h[1]);
    let hd = unit(h).or(leave).unwrap_or([b.heading.sin(), b.heading.cos()]);
    let d0 = leave.map_or(hd, |a| unit([a[0] * 0.7 + hd[0] * 0.3, a[1] * 0.7 + hd[1] * 0.3]).unwrap_or(hd));
    let d3 = arrive.unwrap_or(hd);
    let (reach0, reach3, lift, cmin, cmax) = match species {
        Species::Pigeon => ((0.25 * l).clamp(1.5, 8.0), (0.25 * l).clamp(1.5, 6.0), (1.2 + 0.2 * l).min(5.0), CRUISE_MIN, CRUISE_MAX),
        Species::Crow => ((0.28 * l).clamp(2.5, 11.0), (0.28 * l).clamp(2.0, 8.0), (2.2 + 0.25 * l).min(10.0), CROW_CRUISE_MIN, CROW_CRUISE_MAX),
    };
    let p1 = [from[0] + d0[0] * reach0, from[1] + climb * lift, from[2] + d0[1] * reach0];
    let top = to[1] + (0.4 * lift).max(0.6);
    let p2 = [to[0] - d3[0] * reach3, top, to[2] - d3[1] * reach3];
    let n = b.next();
    Flight { p: [from, p1, p2, to], t: 0.0, time: 0.0, cruise: cmin + (cmax - cmin) * draw_sp(species, seed, b.id, "cruise", n), dest, land_rem: LAND_M }
}

/// Where a bird leaving the ground goes: a perch away from the player (crows
/// prefer their home trees `PERCH_TREE`), or new ground (`ground`: the flock's
/// re-anchored spot and anchor), or away.
fn depart(cx: &Ctx, b: &mut Bird, perches: &[usize], ground: Option<(&GroundSpot, [f64; 2])>) {
    let from = [b.x, b.ground_y, b.z];
    let away = cx.player.and_then(|p| unit([b.x - p[0], b.z - p[1]]));
    let pool = preferred_perches(cx.species, cx.hab, perches);
    if !pool.is_empty() {
        // a perch whose bearing is not toward the player, else any
        let toward = |pi: usize| {
            let p = cx.hab.perches[pi];
            match (away, unit([p.pos[0] as f64 - b.x, p.pos[2] as f64 - b.z])) {
                (Some(a), Some(d)) => a[0] * d[0] + a[1] * d[1] < -0.2,
                _ => false,
            }
        };
        let ok: Vec<usize> = pool.iter().copied().filter(|&pi| !toward(pi)).collect();
        let list = if ok.is_empty() { pool } else { ok };
        let n = b.next();
        let pi = list[((draw_sp(cx.species, cx.seed, b.id, "perch-pick", n) * list.len() as f64) as usize).min(list.len() - 1)];
        let p = cx.hab.perches[pi];
        let off = (draw_sp(cx.species, cx.seed, b.id, "slot", n) - 0.5) * 2.0 * p.half_len as f64;
        let to = p.slot(off);
        let out = p.out();
        let arrive = if p.kind == PERCH_TREE { None } else { Some([-out[0], -out[1]]) };
        let fl = plan_flight(cx.species, cx.seed, b, from, to, away, arrive, 1.0, Dest::Perch);
        b.perch = Some((pi, off));
        b.flight = Some(fl);
    } else if let (Some((spot, anchor)), true) = (ground, b.active) {
        let t = forage_target(cx.species, cx.seed, b, spot, anchor);
        b.ground_y = spot.y as f64;
        let to = [t[0], spot.y as f64, t[1]];
        b.target = t;
        b.flight = Some(plan_flight(cx.species, cx.seed, b, from, to, away, None, 1.0, Dest::Ground));
    } else {
        let n = b.next();
        let dir = away.unwrap_or_else(|| {
            let a = TAU * draw_sp(cx.species, cx.seed, b.id, "away", n);
            [a.sin(), a.cos()]
        });
        let to = [b.x + dir[0] * AWAY_M, b.ground_y + AWAY_UP_M, b.z + dir[1] * AWAY_M];
        b.flight = Some(plan_flight(cx.species, cx.seed, b, from, to, Some(dir), Some(dir), 1.0, Dest::Away));
    }
    b.state = BirdState::TakeOff;
    b.returning = false;
    b.set_clip(BirdClip::TakeOff);
}

fn step_flock(f: &mut Flock, cx: &Ctx, events: &mut Vec<FaunaEvent>, step: u64) {
    let hab = cx.hab;
    // the anchor drifts along its spot, turning at the ends and now and then
    let len = hab.spots[f.spot].length();
    if len > 0.5 {
        f.drift_timer -= cx.dt;
        if f.drift_timer <= 0.0 {
            f.drift_n += 1;
            f.drift_v = (2.0 * draw_sp(cx.species, cx.seed, f.id, "drift", f.drift_n) - 1.0) * DRIFT_MAX;
            f.drift_timer = 20.0 + 40.0 * draw_sp(cx.species, cx.seed, f.id, "drift-t", f.drift_n);
        }
        f.anchor_t += f.drift_v * cx.dt / len;
        if !(0.0..=1.0).contains(&f.anchor_t) {
            f.anchor_t = f.anchor_t.clamp(0.0, 1.0);
            f.drift_v = -f.drift_v;
        }
    }
    let busy = f.kind_busy.max((f.walkers.len() as f64 / 8.0).min(1.0));
    let (flush_quiet, flush_busy, spacing) = match cx.species {
        Species::Pigeon => (FLUSH_M, FLUSH_BUSY_M, SPACING_M),
        Species::Crow => (CROW_FLUSH_M, CROW_FLUSH_BUSY_M, CROW_SPACING_M),
    };
    let flush_m = flush_quiet - (flush_quiet - flush_busy) * busy;
    // the nearest bird on the ground within the flush distance sets the flock off
    if let Some(p) = cx.player {
        let mut trigger: Option<(f64, usize)> = None;
        for (i, b) in f.birds.iter().enumerate() {
            if matches!(b.state, BirdState::Ground | BirdState::Wary) {
                let d = dist2(b.xz(), p);
                if d < flush_m && trigger.is_none_or(|(bd, _)| d < bd) {
                    trigger = Some((d, i));
                }
            }
        }
        if let Some((_, i)) = trigger {
            flush(f, i, cx, events, step);
        }
    }
    let spot = hab.spots[f.spot];
    let anchor = spot.at(f.anchor_t);
    let Flock { birds, perches, walkers, .. } = f;
    for b in birds.iter_mut() {
        step_bird(b, cx, &spot, anchor, perches, walkers);
    }
    // ground birds keep a little apart
    for i in 1..birds.len() {
        let (head, tail) = birds.split_at_mut(i);
        let b = &mut tail[0];
        if b.state != BirdState::Ground {
            continue;
        }
        for o in head.iter() {
            if o.state != BirdState::Ground {
                continue;
            }
            let (dx, dz) = (b.x - o.x, b.z - o.z);
            let d = dx.hypot(dz);
            if d < spacing {
                let u = if d > 1e-6 { [dx / d, dz / d] } else { [b.heading.sin(), b.heading.cos()] };
                let push = spacing - d;
                let p = spot.clamp([b.x + u[0] * push, b.z + u[1] * push], 0.0);
                (b.x, b.z) = (p[0], p[1]);
            }
        }
    }
}

/// The flock goes up from bird `i`: every bird on the ground within
/// `FLUSH_SPREAD_M` (or `CROW_FLUSH_SPREAD_M`) of it, each after a short delay;
/// with no perch near, the flock takes new ground away from the player.
fn flush(f: &mut Flock, i: usize, cx: &Ctx, events: &mut Vec<FaunaEvent>, step: u64) {
    f.flushes += 1;
    let p0 = f.birds[i].xz();
    let gy = f.birds[i].ground_y;
    let spread = match cx.species {
        Species::Pigeon => FLUSH_SPREAD_M,
        Species::Crow => CROW_FLUSH_SPREAD_M,
    };
    let mut n = 0u32;
    for (j, b) in f.birds.iter_mut().enumerate() {
        if !matches!(b.state, BirdState::Ground | BirdState::Wary) {
            continue;
        }
        let d = dist2(b.xz(), p0);
        if d > spread {
            continue;
        }
        b.state = BirdState::Flushed;
        b.timer = if j == i { 0.0 } else { 0.03 + 0.012 * d + 0.25 * draw_sp(cx.species, cx.seed, b.id, "flush-delay", f.flushes) };
        b.set_clip(BirdClip::Idle);
        b.speed = 0.0;
        n += 1;
    }
    if f.perches.is_empty() {
        // new ground: the spot of the site's 3 x 3 cells farthest from the
        // player (its far end when it is the only one)
        if let Some(p) = cx.player {
            let mut best = (f.spot, -1.0f64);
            for &s in &f.spots {
                let d = dist2(cx.hab.spots[s].centre(), p);
                if d > best.1 || (d == best.1 && s < best.0) {
                    best = (s, d);
                }
            }
            f.spot = best.0;
            let sp = cx.hab.spots[f.spot];
            f.anchor_t = if dist2(sp.at(0.0), p) >= dist2(sp.at(1.0), p) { 0.0 } else { 1.0 };
        }
    }
    events.push(FaunaEvent::Flush { step, pos: [p0[0] as f32, gy as f32, p0[1] as f32], flock: f.id, birds: n });
}

fn step_bird(b: &mut Bird, cx: &Ctx, spot: &GroundSpot, anchor: [f64; 2], perches: &[usize], walkers: &[[f64; 2]]) {
    let dt = cx.dt;
    b.clip_t += dt;
    b.active = if b.active { b.u_active < cx.hi } else { b.u_active < cx.lo };
    match b.state {
        BirdState::Ground | BirdState::Wary => {
            if !b.active {
                // dusk or rain: leave calmly for a perch (or out of sight)
                b.ground_y = spot.y as f64;
                depart(cx, b, perches, None);
                return;
            }
            let p = b.xz();
            if let Some(pl) = cx.player {
                let d = dist2(p, pl);
                let (wary_m, wary_v) = match cx.species {
                    Species::Pigeon => (WARY_M, WARY_WALK),
                    Species::Crow => (CROW_WARY_M, CROW_WARY_WALK),
                };
                let wary_r = if b.state == BirdState::Wary { wary_m + 0.5 } else { wary_m };
                if d < wary_r {
                    b.state = BirdState::Wary;
                    let away = unit([p[0] - pl[0], p[1] - pl[1]]).unwrap_or([b.heading.sin(), b.heading.cos()]);
                    walk_dir(b, away, wary_v, spot, WARY_SLACK_M, dt);
                    b.timer = 0.0;
                    b.target = b.xz();
                    return;
                }
            }
            b.state = BirdState::Ground;
            // American crows periodically lift off from lawns back to their home trees by day.
            if cx.species == Species::Crow && !perches.is_empty() {
                b.patrol_timer -= dt;
                if b.patrol_timer <= 0.0 {
                    b.ground_y = spot.y as f64;
                    depart(cx, b, perches, None);
                    return;
                }
            }
            // step aside from a walker
            let mut near: Option<(f64, [f64; 2])> = None;
            for w in walkers {
                let d = dist2(p, *w);
                if d < STEP_ASIDE_M && near.is_none_or(|(nd, _)| d < nd) {
                    near = Some((d, *w));
                }
            }
            if let Some((_, w)) = near {
                let away = unit([p[0] - w[0], p[1] - w[1]]).unwrap_or([b.heading.sin(), b.heading.cos()]);
                walk_dir(b, away, ASIDE_WALK, spot, 0.3, dt);
                b.timer = 0.0;
                b.target = b.xz();
                return;
            }
            forage(b, cx, spot, anchor, dt);
        }
        BirdState::Flushed => {
            b.timer -= dt;
            if b.timer <= 0.0 {
                b.ground_y = spot.y as f64;
                depart(cx, b, perches, Some((spot, anchor)));
            }
        }
        BirdState::TakeOff | BirdState::Flying | BirdState::Land => fly(b, cx, spot, dt),
        BirdState::Perched => {
            b.speed = 0.0;
            b.pitch = 0.0;
            b.bank = 0.0;
            b.set_clip(BirdClip::Idle);
            if let Some((pi, _)) = b.perch {
                b.heading = turn_toward(b.heading, cx.hab.perches[pi].yaw as f64, 3.0 * dt);
            }
            b.timer -= dt;
            let clear_m = if cx.species == Species::Crow { CROW_RETURN_CLEAR_M } else { RETURN_CLEAR_M };
            if b.timer <= 0.0 && (b.active || (cx.species == Species::Crow && cx.day >= 0.5)) {
                // Crows in daytime either patrol tree-to-tree between home perches
                // (always for canopy sentinels, or 35% of the time for foraging crows)
                // or swoop down onto the foraging lawn when clear of the player.
                if cx.species == Species::Crow {
                    let tree_hop = !b.active || draw_sp(cx.species, cx.seed, b.id, "tree-hop", b.next()) < 0.35;
                    if tree_hop {
                        let pool = preferred_perches(cx.species, cx.hab, perches);
                        let cur = b.perch.map(|(pi, _)| pi);
                        let others: Vec<usize> = pool.into_iter().filter(|&pi| Some(pi) != cur).collect();
                        if !others.is_empty() {
                            let n = b.next();
                            let pi = others[((draw_sp(cx.species, cx.seed, b.id, "patrol-perch", n) * others.len() as f64) as usize).min(others.len() - 1)];
                            let p = cx.hab.perches[pi];
                            let off = (draw_sp(cx.species, cx.seed, b.id, "slot", n) - 0.5) * 2.0 * p.half_len as f64;
                            let to = p.slot(off);
                            let from = [b.x, b.y, b.z];
                            let out = b.perch.map(|(old, _)| cx.hab.perches[old].out());
                            let arrive = if p.kind == PERCH_TREE { None } else { Some([-p.out()[0], -p.out()[1]]) };
                            b.flight = Some(plan_flight(cx.species, cx.seed, b, from, to, out, arrive, 0.85, Dest::Perch));
                            b.perch = Some((pi, off));
                            b.state = BirdState::TakeOff;
                            b.returning = false;
                            b.set_clip(BirdClip::TakeOff);
                            return;
                        }
                        if !b.active {
                            let n = b.next();
                            b.timer = CROW_PERCH_MIN_S + (CROW_PERCH_MAX_S - CROW_PERCH_MIN_S) * draw_sp(cx.species, cx.seed, b.id, "perch", n);
                            return;
                        }
                    }
                }
                if cx.player.is_some_and(|p| dist2(p, anchor) < clear_m) {
                    let n = b.next();
                    b.timer = 4.0 + 4.0 * draw_sp(cx.species, cx.seed, b.id, "wait", n);
                    return;
                }
                let t = forage_target(cx.species, cx.seed, b, spot, anchor);
                let from = [b.x, b.y, b.z];
                let out = b.perch.map(|(pi, _)| cx.hab.perches[pi].out());
                b.ground_y = spot.y as f64;
                b.target = t;
                b.flight = Some(plan_flight(cx.species, cx.seed, b, from, [t[0], spot.y as f64, t[1]], out, None, -0.2, Dest::Ground));
                b.perch = None;
                b.state = BirdState::TakeOff;
                b.returning = true;
                b.set_clip(BirdClip::TakeOff);
            }
        }
        BirdState::Away => {
            if b.active {
                // arrive from out of sight
                let n = b.next();
                let a = TAU * draw_sp(cx.species, cx.seed, b.id, "arrive", n);
                let dir = [a.sin(), a.cos()];
                let from = [anchor[0] - dir[0] * AWAY_M, spot.y as f64 + AWAY_UP_M, anchor[1] - dir[1] * AWAY_M];
                let t = forage_target(cx.species, cx.seed, b, spot, anchor);
                (b.x, b.y, b.z) = (from[0], from[1], from[2]);
                b.ground_y = spot.y as f64;
                b.target = t;
                b.flight = Some(plan_flight(cx.species, cx.seed, b, from, [t[0], spot.y as f64, t[1]], Some(dir), None, 0.0, Dest::Ground));
                b.state = BirdState::Flying;
                b.returning = true;
                b.set_clip(BirdClip::Fly);
            }
        }
    }
}

/// Walk along `dir` at `v`, kept inside the spot grown by `slack`.
fn walk_dir(b: &mut Bird, dir: [f64; 2], v: f64, spot: &GroundSpot, slack: f64, dt: f64) {
    let want = dir[0].atan2(dir[1]);
    b.heading = turn_toward(b.heading, want, 6.0 * dt);
    let to = spot.clamp([b.x + dir[0] * v * dt, b.z + dir[1] * v * dt], slack);
    let moved = dist2(to, b.xz());
    (b.x, b.z) = (to[0], to[1]);
    b.walked += moved;
    b.speed = moved / dt;
    // cornered (the spot's edge): stand alert
    b.set_clip(if moved < 0.2 * v * dt { BirdClip::Idle } else { BirdClip::Walk });
}

/// Walk to a point round the anchor, then peck or stand a while.
fn forage(b: &mut Bird, cx: &Ctx, spot: &GroundSpot, anchor: [f64; 2], dt: f64) {
    if b.clip != BirdClip::Walk {
        b.speed = 0.0;
        b.timer -= dt;
        if b.timer > 0.0 {
            return;
        }
        b.target = forage_target(cx.species, cx.seed, b, spot, anchor);
        b.set_clip(BirdClip::Walk);
    }
    let to = [b.target[0] - b.x, b.target[1] - b.z];
    let d = to[0].hypot(to[1]);
    if d < 0.05 {
        let n = b.next();
        if draw_sp(cx.species, cx.seed, b.id, "act", n) < 0.65 {
            b.set_clip(BirdClip::Eat);
            b.timer = 1.5 + 3.5 * draw_sp(cx.species, cx.seed, b.id, "act-t", n);
        } else {
            b.set_clip(BirdClip::Idle);
            b.timer = 1.0 + 2.0 * draw_sp(cx.species, cx.seed, b.id, "act-t", n);
        }
        b.speed = 0.0;
        return;
    }
    let want = to[0].atan2(to[1]);
    let err = wrap(want - b.heading).abs();
    b.heading = turn_toward(b.heading, want, 5.0 * dt);
    if err > 1.2 {
        // turn on the spot first
        b.speed = 0.0;
        return;
    }
    let step = (b.walk_v * dt).min(d);
    let p = spot.clamp([b.x + to[0] / d * step, b.z + to[1] / d * step], 0.0);
    let moved = dist2(p, b.xz());
    (b.x, b.z) = (p[0], p[1]);
    b.walked += moved;
    b.speed = moved / dt;
}

/// Along the flight's curve: speeding up off the ground, braking into the landing.
fn fly(b: &mut Bird, cx: &Ctx, spot: &GroundSpot, dt: f64) {
    let Some(mut fl) = b.flight else {
        b.state = BirdState::Ground;
        return;
    };
    fl.time += dt;
    let pos = bez(&fl.p, fl.t);
    let rem = dist3(pos, fl.p[3]);
    let v = (1.8 + (fl.cruise - 1.8) * smooth(0.0, 0.6, fl.time)).min((2.0 * LAND_DECEL * rem).sqrt().max(0.7));
    let d = bez_d(&fl.p, fl.t);
    let dl = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(0.5);
    fl.t = (fl.t + v * dt / dl).min(1.0);
    let at = bez(&fl.p, fl.t);
    let dir = bez_d(&fl.p, fl.t.min(0.999));
    let horiz = dir[0].hypot(dir[2]);
    let prev = b.heading;
    if horiz > 1e-6 {
        b.heading = dir[0].atan2(dir[2]);
    }
    b.pitch = dir[1].atan2(horiz.max(1e-6)).clamp(-0.8, 0.8);
    let omega = wrap(b.heading - prev) / dt;
    let bank = (v * omega / 9.81).atan().clamp(-0.7, 0.7);
    b.bank += (bank - b.bank) * 0.2;
    b.speed = v;
    (b.x, b.y, b.z) = (at[0], at[1], at[2]);
    let rem = dist3(at, fl.p[3]);
    if fl.t >= 1.0 {
        b.flight = None;
        b.pitch = 0.0;
        b.bank = 0.0;
        b.speed = 0.0;
        match fl.dest {
            Dest::Perch => {
                b.state = BirdState::Perched;
                let n = b.next();
                let (pmin, pmax) = match cx.species {
                    Species::Pigeon => (PERCH_MIN_S, PERCH_MAX_S),
                    Species::Crow => (CROW_PERCH_MIN_S, CROW_PERCH_MAX_S),
                };
                b.timer = pmin + (pmax - pmin) * draw_sp(cx.species, cx.seed, b.id, "perch", n);
                b.set_clip(BirdClip::Idle);
            }
            Dest::Ground => {
                b.state = BirdState::Ground;
                b.returning = false;
                b.ground_y = spot.y as f64;
                let n = b.next();
                b.set_clip(BirdClip::Idle);
                b.timer = 0.5 + draw_sp(cx.species, cx.seed, b.id, "landed", n);
                if cx.species == Species::Crow {
                    b.patrol_timer = CROW_PATROL_MIN_S + (CROW_PATROL_MAX_S - CROW_PATROL_MIN_S) * draw_sp(cx.species, cx.seed, b.id, "patrol", n);
                }
            }
            Dest::Away => {
                b.state = BirdState::Away;
                b.returning = false;
            }
        }
        return;
    }
    if fl.time < TAKEOFF_S {
        b.state = BirdState::TakeOff;
        b.set_clip(BirdClip::TakeOff);
    } else if rem < LAND_M && fl.dest != Dest::Away {
        if b.state != BirdState::Land {
            fl.land_rem = rem.max(0.1);
        }
        b.state = BirdState::Land;
        b.set_clip(BirdClip::Land);
    } else {
        b.state = BirdState::Flying;
        b.set_clip(BirdClip::Fly);
    }
    b.flight = Some(fl);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_capsule_clamps_and_measures() {
        let s = GroundSpot::new([0.0, 0.0], [10.0, 0.0], 1.0, 0.0, KIND_FOOD);
        assert!((s.distance([5.0, 3.0]) - 2.0).abs() < 1e-6);
        assert!(s.distance([5.0, 0.5]) < 0.0);
        let p = s.clamp([5.0, 3.0], 0.0);
        assert!((p[1] - 1.0).abs() < 1e-6 && (p[0] - 5.0).abs() < 1e-6);
        let p = s.clamp([-4.0, 0.0], 0.0);
        assert!((p[0] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn the_day_and_rain_curves_follow_the_city_sound() {
        assert_eq!(ground_share(2.0, 0.0), 0.0);
        assert_eq!(ground_share(23.0, 0.0), 0.0);
        assert!((ground_share(12.0, 0.0) - 1.0).abs() < 1e-12);
        assert!((ground_share(12.0, 10.0) - RAIN_FLOOR).abs() < 1e-12);
    }

    #[test]
    fn pack_keeps_each_cells_spots_together() {
        let spots = vec![(3, GroundSpot::disc([1.0, 1.0], 2.0, 0.0, KIND_LAWN)), (1, GroundSpot::disc([0.0, 0.0], 2.0, 0.0, KIND_LAWN)), (3, GroundSpot::disc([2.0, 2.0], 2.0, 0.0, KIND_LAWN))];
        let h = Habitat::pack([0.0, 0.0], 32.0, 2, 2, vec![0, 200, 0, 255], vec![0; 4], spots, vec![]);
        assert_eq!(h.spot_range(0), 0..0);
        assert_eq!(h.spots_of(1).len(), 1);
        assert_eq!(h.spots_of(3).len(), 2);
        assert_eq!(h.spots_of(3)[0].a, [1.0, 1.0]);
        assert_eq!(h.cell_at(40.0, 40.0), Some(3));
        assert_eq!(h.cell_at(-1.0, 4.0), None);
    }
}
