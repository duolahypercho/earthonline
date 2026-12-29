//! The street-furniture walk of street-furniture.js, ported (CPU only).
//!
//! What it places, and by which JS rule:
//!
//! * corners (`furnishCornerApproach`): every junction corner's forced sign
//!   pole, and a hydrant / bollard by `streetHash32(<seed>:corner:<node>:<segment>:<side>)`;
//! * per ribbon side, in the JS job order: surveyed transit stops and their
//!   shelters (`placeSurveyedTransit`, the bench fallback
//!   `placeSurveyedShelterFallback`), the DataSF street trees
//!   (`placeSurveyedTrees`, with the alley fit `surveyedAlleyTreeFit` and the
//!   overlay's added trees), SFMTA meters and pay stations
//!   (`placeSurveyedMeters`), surveyed hydrants (`placeSurveyedHydrants`), the
//!   block overlays' observed kit (`placeObservedKit`), surveyed kerb dressing
//!   (`placeSurveyedDressing`: benches, bins, post boxes, SFMTA bike racks),
//!   the district street lights (`placeStreetLights`, lamps on: the game loads
//!   the lamp GLB), then the hashed walk (`createFurnitureSideCursor` /
//!   `advanceFurnitureSideCursor` with `chooseKind`);
//! * every placement through `placeItem`: kerb ramp windows, `lateralFor`,
//!   the facade snap for wall kinds (`wallStandOff`), the occupancy grid
//!   (2.5 m cells, `exclusive`), `itemOnRoadway` on the drawn spin, the
//!   inside-building test, and the spin / scale / variant / tree size draws of
//!   `streetRandom(<seed>:item:<segment>:<side>:<round(station*100)>:<kind>)`.
//!
//! The candidate population is the one the JS generates with
//! `generatingCandidates` (every slot is a near-ring slot), which is what the
//! oracle records; the camera rings and their caps are not applied.
//!
//! DIFFERENCES FROM THE JS, STATED. The JS walk is window-global and order
//! dependent: one occupancy grid over the window, all corners first in node
//! order, then every segment in plan order, and a surveyed point is taken by
//! the first segment that places it. Here a 128 m tile must not depend on
//! which tiles were planned before, so:
//!   - a ribbon is planned on its own (cached per ribbon), its occupancy seeded
//!     with the forced corner items of its two end nodes (every approach of
//!     each, planned per node with the node's own occupancy); the walk of a
//!     neighbouring ribbon is not seen (the JS sees whatever ribbon came first);
//!   - a surveyed point (stop, tree, meter, hydrant, dressing) is offered only to
//!     the ribbon that is nearest among those whose own candidate filter takes
//!     it (station in the run, lateral reach, side); the JS offers it to every
//!     segment in order until one places it;
//!   - the legacy scene occupancy (`seedOccupancyFromScene`) is empty, as it is
//!     in the headless oracle; in the browser it holds the renderer's own props;
//!   - the camera rings, ring caps and LOD trims, the fixture dressing
//!     (`furnishFixtures`: off whenever the district lights are on) and the
//!     drawn-paving grounding (the item stands on `PropsWorld::ground`) are not
//!     ported.
//! Segment and node ids seed the streams: the runtime uses the stable key (a
//! JS boot window numbers its ids), tests substitute the JS ids (`SeedIds`).

pub mod data;
pub mod observed;

use crate::{Band, Live, Model, Prop, PropsWorld, StreetRandom, project, station_at};
use data::{FurnitureJs, KindSpec, Overlay, Zone};
use eo_street::hash32;
use eo_street::plan::{Entry, RampWin, segment_kerb_ramps};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

pub type P2 = [f64; 2];

/// One placed item (the JS `item`, the fields the port keeps).
#[derive(Clone, Debug)]
pub struct Item {
    /// Index into `Furniture::kinds` (catalogue order).
    pub kind: u16,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    /// three.js `rotation.y`.
    pub rotation: f64,
    pub scale: f64,
    pub height_scale: f64,
    pub variant: u32,
    pub surveyed: bool,
    /// A listed tree accepted only after checking the pavement beyond the band.
    pub used_walk_room: bool,
    pub forced: bool,
    pub entry: u32,
    pub side: i8,
    pub station: f64,
    pub node: Option<u32>,
    /// Which placement phase seated it (PR1 inventory: where the position comes from).
    pub phase: Phase,
}

/// The furniture walk's placement phases, in the order a side runs them (`furnish_side`), and
/// the corner kit (`corner_approach`). With `Item::surveyed` it says where a position comes
/// from: a record (a phase that read a survey and marked the item surveyed), or a rule.
/// Bookkeeping only: nothing reads it to place or draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Phase {
    /// The weighted walk (`choose_kind`): the kind table's weights and gaps from the lost JS
    /// exporter (`furniture-js.json.gz` `kinds`), no recorded source.
    #[default]
    Walk,
    /// The corner kit (`corner_approach`): a sign pole, and a hashed hydrant (1 in 5) and bollard (1 in 3).
    Corner,
    /// `placeSurveyedTransit`: Muni stops (shelters and flags).
    Transit,
    /// `placeSurveyedTrees`: the DataSF street tree list.
    Trees,
    /// `placeSurveyedMeters`: SFMTA parking meters and pay stations.
    Meters,
    /// `placeSurveyedHydrants`: the hydrant points.
    Hydrants,
    /// `placeObservedKit`: the observed-block overlays (furniture-js `overlays`).
    Observed,
    /// `placeSurveyedDressing`: OSM street points and SFMTA bike racks.
    Dressing,
    /// `placeStreetLights`: the district lights, by the surveyed way's spacing.
    StreetLights,
}

impl Phase {
    pub const ALL: [Phase; 9] = [Phase::Walk, Phase::Corner, Phase::Transit, Phase::Trees, Phase::Meters, Phase::Hydrants, Phase::Observed, Phase::Dressing, Phase::StreetLights];

    pub fn name(self) -> &'static str {
        match self {
            Phase::Walk => "walk",
            Phase::Corner => "corner",
            Phase::Transit => "transit",
            Phase::Trees => "trees",
            Phase::Meters => "meters",
            Phase::Hydrants => "hydrants",
            Phase::Observed => "observed",
            Phase::Dressing => "dressing",
            Phase::StreetLights => "street-lights",
        }
    }
}

/// A street light's luminaire (the JS lamp practical seated on it, at full `lampsOn`).
#[derive(Clone, Copy, Debug)]
pub struct LampLight {
    /// The luminaire (`streetLampHead`): the spot light sits `source_lift_m` above it.
    pub pos: [f64; 3],
    /// The post's foot (the lamp item).
    pub base: [f64; 3],
    /// `LAMP_PRACTICALS.color` (sRGB hex) in linear RGB.
    pub colour_linear: [f32; 3],
    /// Candela at full `lampsOn`: `LAMP_PRACTICALS.intensity` x the pool's nadir gain (`lampPoolOptics`).
    pub intensity: f32,
    /// three.js `SpotLight.distance` (windowed cutoff, metres from the lifted source): `distance` + lift.
    pub range_m: f32,
    /// `decay` (2: inverse square).
    pub decay: f32,
    /// Cone half-angle (rad) and penumbra fraction, aimed straight down.
    pub angle: f32,
    pub penumbra: f32,
    /// The virtual source's lift over the luminaire (`sourceLiftMH` x head height).
    pub source_lift_m: f32,
    pub kind: Model,
}

/// What one ribbon places.
#[derive(Default)]
pub struct EntryFurniture {
    pub items: Vec<Item>,
    pub props: Vec<Prop>,
    pub lights: Vec<LampLight>,
    /// What became of each list tree this ribbon owns (census).
    pub tree_fates: Vec<TreeFate>,
    /// (x, z) of the items a switch held back from drawing (`--ped-posts-from-signals`,
    /// `--standpipes-from-facades`): their
    /// slots stay planned, and placements that keep clear of the drawn props keep clear of
    /// these too, so the switch removes only the held items.
    pub held: Vec<[f64; 2]>,
}

/// What became of one list tree a walk was offered (census, `examples/tree_fates.rs`).
#[derive(Clone, Copy, Debug)]
pub struct TreeFate {
    pub id: u32,
    /// "placed", or the refusal (`placeItem`'s, or "overlay-absent").
    pub why: &'static str,
    /// Where it was placed (the item's foot), else NaN.
    pub at: [f64; 2],
    /// The placed item's street variant (`eztree::street_tree_species`), scale and height scale; 0 when not placed.
    pub variant: u32,
    pub scale: [f32; 2],
}

/// Seed ids substituted for the runtime's stable keys (tests: a JS boot window's ids).
#[derive(Clone, Debug, Default)]
pub struct SeedIds {
    pub entries: HashMap<u32, String>,
    pub nodes: HashMap<u32, String>,
}

// ---------------------------------------------------------------------------
// indexes
// ---------------------------------------------------------------------------

struct BRec {
    min: P2,
    max: P2,
    poly: Vec<P2>,
    year: Option<f64>,
    use_: Option<u16>,
    retail: bool,
    usage: Option<u16>,
    shop: bool,
}

/// `buildBuildingIndex` (cell 24 m).
struct Buildings {
    recs: Vec<BRec>,
    cells: HashMap<(i32, i32), Vec<u32>>,
    uses: Vec<String>,
    usages: Vec<String>,
}

const B_CELL: f64 = 24.0;

fn point_in_polygon(poly: &[P2], x: f64, z: f64) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n.wrapping_sub(1);
    for i in 0..n {
        let (a, b) = (poly[i], poly[j]);
        let dz = b[1] - a[1];
        if (a[1] > z) != (b[1] > z) && x < ((b[0] - a[0]) * (z - a[1])) / (if dz == 0.0 { 1e-12 } else { dz }) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn distance_to_polygon(poly: &[P2], x: f64, z: f64) -> f64 {
    let mut best = f64::INFINITY;
    let n = poly.len();
    let mut j = n.wrapping_sub(1);
    for i in 0..n {
        let (a, b) = (poly[i], poly[j]);
        let d = crate::roadway::seg_distance(x, z, a, b);
        if d < best {
            best = d;
        }
        j = i;
    }
    best
}

impl Buildings {
    /// The footprints of the 3 x 3 cells round (x, z), each once, in the JS scan order.
    fn scan(&self, x: f64, z: f64, mut f: impl FnMut(u32, &BRec) -> bool) {
        let (gx, gz) = ((x / B_CELL).floor() as i32, (z / B_CELL).floor() as i32);
        let mut seen: Vec<u32> = vec![];
        for i in -1..=1 {
            for j in -1..=1 {
                let Some(b) = self.cells.get(&(gx + i, gz + j)) else { continue };
                for &id in b {
                    if seen.contains(&id) {
                        continue;
                    }
                    seen.push(id);
                    if !f(id, &self.recs[id as usize]) {
                        return;
                    }
                }
            }
        }
    }

    /// `buildingDistanceWithin(index, x, z, cap)`.
    fn distance_within(&self, x: f64, z: f64, cap: f64) -> f64 {
        let limit = (cap + 1e-6) * (cap + 1e-6);
        let mut best = f64::INFINITY;
        let mut inside = false;
        self.scan(x, z, |_, b| {
            let dx = (b.min[0] - x).max(0.0).max(x - b.max[0]);
            let dz = (b.min[1] - z).max(0.0).max(z - b.max[1]);
            let box2 = dx * dx + dz * dz;
            if box2 > limit {
                return true;
            }
            if box2 == 0.0 && point_in_polygon(&b.poly, x, z) {
                inside = true;
                return false;
            }
            if dx.hypot(dz) >= best {
                return true;
            }
            let d = distance_to_polygon(&b.poly, x, z);
            if d < best {
                best = d;
            }
            true
        });
        if inside {
            return 0.0;
        }
        if best <= cap { best } else { f64::INFINITY }
    }

    /// `frontageAt(index, x, z, reach)`: the nearest footprint within reach.
    fn frontage_at(&self, x: f64, z: f64, reach: f64) -> Option<u32> {
        let mut best = reach;
        let mut found = None;
        self.scan(x, z, |id, b| {
            let dx = (b.min[0] - x).max(0.0).max(x - b.max[0]);
            let dz = (b.min[1] - z).max(0.0).max(z - b.max[1]);
            if dx.hypot(dz) >= best {
                return true;
            }
            let d = distance_to_polygon(&b.poly, x, z);
            if d < best {
                best = d;
                found = Some(id);
            }
            true
        });
        found
    }

    /// `frontageYearAt(index, x, z, reach)`.
    fn frontage_year_at(&self, x: f64, z: f64, reach: f64) -> Option<f64> {
        self.frontage_at(x, z, reach).and_then(|id| self.recs[id as usize].year)
    }
}

/// `buildRoadwayIndex(plan)` of street-furniture.js (its own: whole ribbons and the corner pads).
struct Roadway {
    cells: HashMap<(i32, i32), Vec<u32>>,
    pieces: Vec<(P2, P2, f64, i32, u32)>,
    pads: HashMap<(i32, i32), Vec<u32>>,
    rings: Vec<(Vec<P2>, P2, P2)>,
}

const R_CELL: f64 = 24.0;

impl Roadway {
    fn new(w: &PropsWorld) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let mut pieces = vec![];
        for (ei, e) in w.street.plan.entries.iter().enumerate() {
            for i in 0..e.points.len().saturating_sub(1) {
                let (a, b) = (e.points[i], e.points[i + 1]);
                let id = pieces.len() as u32;
                pieces.push((a, b, e.half, e.class_rank, ei as u32));
                let reach = e.half + 3.0;
                for gx in ((a[0].min(b[0]) - reach) / R_CELL).floor() as i32..=((a[0].max(b[0]) + reach) / R_CELL).floor() as i32 {
                    for gz in ((a[1].min(b[1]) - reach) / R_CELL).floor() as i32..=((a[1].max(b[1]) + reach) / R_CELL).floor() as i32 {
                        cells.entry((gx, gz)).or_default().push(id);
                    }
                }
            }
        }
        let mut pads: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let mut rings = vec![];
        for n in &w.street.plan.nodes {
            let ring: Vec<P2> = n.paths.iter().flat_map(|p| p.stations.iter().map(|s| [s.x, s.z])).collect();
            if ring.len() < 3 {
                continue;
            }
            let mut mn = [f64::INFINITY; 2];
            let mut mx = [f64::NEG_INFINITY; 2];
            for p in &ring {
                mn = [mn[0].min(p[0]), mn[1].min(p[1])];
                mx = [mx[0].max(p[0]), mx[1].max(p[1])];
            }
            let id = rings.len() as u32;
            for gx in (mn[0] / R_CELL).floor() as i32..=(mx[0] / R_CELL).floor() as i32 {
                for gz in (mn[1] / R_CELL).floor() as i32..=(mx[1] / R_CELL).floor() as i32 {
                    pads.entry((gx, gz)).or_default().push(id);
                }
            }
            rings.push((ring, mn, mx));
        }
        Roadway { cells, pieces, pads, rings }
    }

    /// `onPavedRoadway(index, x, z, radius)`.
    fn hit(&self, x: f64, z: f64, radius: f64) -> bool {
        self.hit_ranked(x, z, radius, i32::MIN, None)
    }

    /// Whether `(x, z)` lies within `radius` of any public street roadway (`class_rank >= 2`)
    /// or junction pad (used to keep alley utility meters clear of public street sidewalks/corners).
    fn hit_public_street(&self, x: f64, z: f64, radius: f64) -> bool {
        self.hit_ranked(x, z, radius, 2, None)
    }

    /// Whether `(x, z)` lies within `radius` of any public street other than `exclude_ei`,
    /// or any junction pad (used to keep side-wall meters off corner-lot cross-streets).
    fn hit_other_public_street(&self, exclude_ei: usize, x: f64, z: f64, radius: f64) -> bool {
        self.hit_ranked(x, z, radius, 2, Some(exclude_ei as u32))
    }

    fn hit_ranked(&self, x: f64, z: f64, radius: f64, min_rank: i32, exclude_ei: Option<u32>) -> bool {
        let (gx, gz) = ((x / R_CELL).floor() as i32, (z / R_CELL).floor() as i32);
        let span = ((radius + 12.0) / R_CELL).ceil().max(1.0) as i32;
        for i in -span..=span {
            for j in -span..=span {
                let key = (gx + i, gz + j);
                if let Some(v) = self.cells.get(&key) {
                    for &id in v {
                        let (a, b, half, rank, ei) = self.pieces[id as usize];
                        if Some(ei) == exclude_ei {
                            continue;
                        }
                        if rank >= min_rank && crate::roadway::seg_distance(x, z, a, b) < half + radius {
                            return true;
                        }
                    }
                }
                if let Some(v) = self.pads.get(&key) {
                    for &id in v {
                        let (ring, mn, mx) = &self.rings[id as usize];
                        if x < mn[0] - radius || x > mx[0] + radius || z < mn[1] - radius || z > mx[1] + radius {
                            continue;
                        }
                        if point_in_polygon(ring, x, z) {
                            return true;
                        }
                        let n = ring.len();
                        let mut l = n - 1;
                        for k in 0..n {
                            if crate::roadway::seg_distance(x, z, ring[l], ring[k]) < radius {
                                return true;
                            }
                            l = k;
                        }
                    }
                }
            }
        }
        false
    }
}

/// `makeOccupancy(2.5)`: plan circles.
#[derive(Clone, Default)]
struct Occupancy {
    map: HashMap<(i32, i32), Vec<u32>>,
    circles: Vec<(f64, f64, f64)>,
}

const OCC_CELL: f64 = 2.5;

impl Occupancy {
    fn hit(&self, x: f64, z: f64, r: f64) -> bool {
        let (gx, gz) = ((x / OCC_CELL).floor() as i32, (z / OCC_CELL).floor() as i32);
        let reach = ((r + OCC_CELL) / OCC_CELL).ceil() as i32;
        for i in -reach..=reach {
            for j in -reach..=reach {
                if let Some(b) = self.map.get(&(gx + i, gz + j)) {
                    for &c in b {
                        let (cx, cz, cr) = self.circles[c as usize];
                        let (dx, dz, rr) = (cx - x, cz - z, cr + r);
                        if dx * dx + dz * dz < rr * rr {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn add(&mut self, x: f64, z: f64, r: f64) {
        let id = self.circles.len() as u32;
        self.circles.push((x, z, r));
        let (gx, gz) = ((x / OCC_CELL).floor() as i32, (z / OCC_CELL).floor() as i32);
        self.map.entry((gx, gz)).or_default().push(id);
        let reach = (r / OCC_CELL).ceil() as i32;
        for i in -reach..=reach {
            for j in -reach..=reach {
                if i == 0 && j == 0 {
                    continue;
                }
                self.map.entry((gx + i, gz + j)).or_default().push(id);
            }
        }
    }
}

/// A surveyed point (`city.streetPoints`, the meter list, the bike-rack list).
#[derive(Clone, Copy, Debug)]
struct SPoint {
    x: f64,
    z: f64,
    /// The survey's attribute character (stops), the rack count (SFMTA racks), or the meter kind.
    attr: u32,
    /// The feature kind (dressing: index into `DRESSING`), else 0.
    kind: u8,
}

/// `buildSurveyedIndex` / `meterSurvey`: points filed by 32 m cell, in the JS fill order.
#[derive(Default)]
struct Survey {
    points: Vec<SPoint>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

impl Survey {
    fn push(&mut self, cell: f64, p: SPoint) {
        let id = self.points.len() as u32;
        self.points.push(p);
        self.cells.entry(((p.x / cell).floor() as i32, (p.z / cell).floor() as i32)).or_default().push(id);
    }
}

const DRESSING: [&str; 4] = ["bench", "wasteBasket", "postBox", "bicycleParking"];

/// Survey layers (for the ownership rule).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Layer {
    Stop,
    Tree,
    Meter,
    Hydrant,
    Dressing,
}

/// The street trees as `surveyedTreeRecord` makes them (with the overlays' reshaping).
struct TreeRec {
    id: u32,
    x: f64,
    z: f64,
    form: String,
    crown_m: Option<f64>,
    height_m: Option<f64>,
    leaf: Option<String>,
    /// The list's genus class.
    genus: String,
    /// (`--tree-sizes`) the crown and height are the DBH allometry's.
    sized: bool,
}

// ---------------------------------------------------------------------------
// the furniture world
// ---------------------------------------------------------------------------

/// The surveyed-first walk (`--surveyed-furniture`; off: the JS walk as ported).
///
/// The JS fills the gaps between surveyed items with a hashed walk that picks
/// kinds by weight, the same on a residential block as on a shopping street:
/// over a citywide sample of 265 tiles it stands 4,486 bollards, 1,588
/// planters, 1,717 bins, 1,305 benches and 1,045 post boxes, and on the
/// citywide audit (eo-app `EO_CAPTURE_STREETS`) a bollard is on 13 of 24
/// streets. The surveys of what stands on SF's kerbs (stops, trees, meters,
/// hydrants, benches, bins, post boxes, bike racks) cover only part of the
/// city, so the walk must still fill in; with this on it fills in what a
/// San Francisco footway has: a slot the walk gives to a kind rare on SF
/// footways (`RARE_KINDS`: bollards, planters, barricades, scaffolding,
/// newsracks) stays empty, and one it gives to a street-commerce kind
/// (`COMMERCE_KINDS`: benches, bins, post boxes, bike racks, café sets,
/// sandwich boards) stays empty unless the frontage there trades (retail, a
/// shop, a ground-floor use, a trade usage). An emptied slot is stepped over
/// as a placed item would be, with the same one draw, so the walk's later
/// draws line up with the JS walk's; where the JS stepped only 1.6 m past a
/// placement that failed, the other hashed kinds thin a little (hydrants by
/// about a sixth on that sample, to about one every 170 m of footway). A
/// corner keeps its forced sign pole and its hashed hydrant but not its
/// hashed bollard. Surveyed and observed items are placed as before.
static SURVEYED_FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Kinds rare on San Francisco footways: a walk slot given to one stays empty under `--surveyed-furniture`.
/// `wallMeter` is included so street furniture does not place standalone utility meters on public sidewalks.
pub const RARE_KINDS: [&str; 6] = ["bollard", "planter", "barricade", "scaffold", "newsBox", "wallMeter"];
/// Street-commerce kinds: a walk slot given to one stays empty away from a trading frontage under `--surveyed-furniture`.
pub const COMMERCE_KINDS: [&str; 6] = ["bench", "wasteBin", "mailbox", "bikeRack", "cafeSet", "sandwichBoard"];

/// Set before the furniture world is built (eo-app, from `--surveyed-furniture`).
pub fn set_surveyed_first(on: bool) {
    SURVEYED_FIRST.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn surveyed_first() -> bool {
    SURVEYED_FIRST.load(std::sync::atomic::Ordering::Relaxed)
}

static PED_POSTS_FROM_SIGNALS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static PED_POSTS_HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// (eo-app `--ped-posts-from-signals`, off by default) Set before the furniture world is built.
/// On: the walk still plans every `pedSignalPost` (its slot and its draws stay, so every other
/// item stands where it did) but none is drawn. The walk seats them by weight at any signalised
/// corner (`corner: 4`, no recorded source) and draws them as boxes (`props_lib2`); the
/// pedestrian heads of a signalised junction are planned by `signals.rs`, one per crossing end
/// (CA MUTCD 4I.05/4I.06), on the Blender pedestrian posts and mast poles of `signal_poles.rs`
/// (Caltrans RSP ES-7), so the walk's post is a second, boxed head with no crossing.
pub fn set_ped_posts_from_signals(on: bool) {
    PED_POSTS_FROM_SIGNALS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn ped_posts_from_signals() -> bool {
    PED_POSTS_FROM_SIGNALS.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many walk `pedSignalPost` items `--ped-posts-from-signals` has held back from drawing in
/// this process (counted as each ribbon's props are finished; the shot record's counter).
pub fn ped_posts_held() -> usize {
    PED_POSTS_HELD.load(std::sync::atomic::Ordering::Relaxed)
}

static STANDPIPES_FROM_FACADES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static STANDPIPES_HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// (eo-app `--standpipes-from-facades`, off by default) Set before the furniture world is built.
/// On: the walk still plans every `standpipe` (its slot stays, so every other item stands where
/// it did, and placements that keep clear of drawn props keep clear of it) but none is drawn.
/// The walk seats a free-standing fire department connection at the building line every 30 m
/// or more by street class alone (`weight [0, 2, 3, 4]`, no recorded source), in front of
/// houses as much as towers. A standpipe system, and so its connection, is required where the
/// highest floor stands more than 30 ft above fire department access (California Fire Code
/// 2022 905.3.1), and the connection sits on the street side of that building (912.2); the
/// facade kit already places it there, on the wall of street fronts of 4+ storeys
/// (eo-kit `clutter.rs`, `fit_fdc`).
pub fn set_standpipes_from_facades(on: bool) {
    STANDPIPES_FROM_FACADES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn standpipes_from_facades() -> bool {
    STANDPIPES_FROM_FACADES.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many walk `standpipe` items `--standpipes-from-facades` has held back from drawing in
/// this process (the shot record's counter).
pub fn standpipes_held() -> usize {
    STANDPIPES_HELD.load(std::sync::atomic::Ordering::Relaxed)
}

static POSTER_HOARDINGS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set before the furniture world is built (eo-app, from `--poster-hoardings`). Off (the
/// default): the walk still plans every `posterHoarding` (its slot and its draws stay, so
/// every other item stands where it did) but none is drawn; the flat-toned board stood
/// free of the walls and the slope and read as stray debris along the shopfronts.
pub fn set_poster_hoardings(on: bool) {
    POSTER_HOARDINGS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn poster_hoardings() -> bool {
    POSTER_HOARDINGS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--tree-keep` (off by default: the walk as before). A DataSF list tree the walk
/// drops for a reason of the port's own making is kept:
///   - a tree at a joint between two pieces of a street (an end with no junction
///     trim) may stand up to the joint: the walk's 1.2 m end pad applies only where
///     the end is trimmed for a junction (`tree_span`), so a tree is not lost in the
///     2.4 m between two pieces;
///   - a tree two ribbons take goes to the nearest whose own seat tests pass for it
///     (`Furniture::tree_seats`: kerb ramps, driveways, the footway's room and
///     through route, carriageway, buildings), not to the nearest outright, whose
///     refusal lost it;
///   - a tree whose station falls in a kerb ramp's span or a driveway slides along
///     the kerb by `SURVEYED_KERB_SHIFTS` (at most 2.4 m) as one in an occupied slot
///     does, instead of being dropped;
///   - a trunk is kept off driveways and alley mouths (`parking::kerb_mouths`
///     without the no-parking margin, and the vehicle crossovers): not tested before;
///   - the survey wins over an observed overlay's `treesAbsent` window (the
///     Folsom 4th-5th reference observation is of unknown date; DataSF lists the
///     trees as of 2026-09-30).
/// Every other test stands: no tree in a kerb ramp, a driveway, on carriageway,
/// in a building, or where the footway has no room beside its through route.
static TREE_KEEP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set before the furniture world is built (eo-app, from `--tree-keep`).
pub fn set_tree_keep(on: bool) {
    TREE_KEEP.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn tree_keep() -> bool {
    TREE_KEEP.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--tree-sizes` (off by default: the list's crowns and heights as exported). A list
/// tree joined to a current DataSF record with a trunk diameter (`tree_survey`) takes
/// the crown diameter and height the Urban Tree Database allometry gives for that DBH
/// (eo-data `tree_sizes`), in real metres as before; its model's scale may then run
/// from `TREE_SIZED_SCALE` (a young tree's narrow crown) and its height from the leaf
/// clearance over the walk alone, the crown divided by its form's drawn leaf width
/// (`eztree::street_crown_widths`) so it draws that wide. The rest keep their sizes.
static TREE_SIZES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--tree-species` (off by default: the model by the survey's form). A list tree draws
/// as the street form of its species or genus (`eztree::species_model`), a palm as a palm.
static TREE_SPECIES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set before the furniture world is built (eo-app, from `--tree-sizes`).
pub fn set_tree_sizes(on: bool) {
    TREE_SIZES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn tree_sizes() -> bool {
    TREE_SIZES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set before the furniture world is built (eo-app, from `--tree-species`).
pub fn set_tree_species(on: bool) {
    TREE_SPECIES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn tree_species() -> bool {
    TREE_SPECIES.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--species-table` (off by default: `--tree-species`'s `eztree::GENUS_MODELS` and
/// `SPECIES_MODELS`, or the survey's form). A list tree joined to a current DataSF record draws
/// as the street form of its species' row in the species table (`arbor::species`: every raw list
/// name mapped, cultivars and synonyms merged), with or without `--tree-species`; a palm row, or a
/// tree with no record, keeps the survey's form, a palm a palm, an alley's fitted tree its oak.
static SPECIES_TABLE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--allometry-fix` (off by default; with `--tree-sizes`, else nothing): a DBH-sized tree takes
/// eo-data's cited overrides (water gum and red flowering gum not as a paperbark, Monterey cypress
/// and silver dollar gum held to their published size and form, Kwanzan's crown no wider than
/// 1.2 x its height), and every other DBH-sized tree's crown over its height is held to its
/// archetype's range (`tree_survey::JoinOptions`).
static ALLOMETRY_FIX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--young-trees` (off by default; with `--tree-sizes`, else nothing): a tree whose DBH is the
/// list's 3.0 in placeholder is sized from its planting date, its block's measured trees of its
/// species, or a young prior drawn from its id (eo-data `tree_sizes::SizeSource`).
static YOUNG_TREES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set before the furniture world is built (eo-app, from `--species-table`).
pub fn set_species_table(on: bool) {
    SPECIES_TABLE.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn species_table() -> bool {
    SPECIES_TABLE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set before the furniture world is built (eo-app, from `--allometry-fix`).
pub fn set_allometry_fix(on: bool) {
    ALLOMETRY_FIX.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn allometry_fix() -> bool {
    ALLOMETRY_FIX.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set before the furniture world is built (eo-app, from `--young-trees`).
pub fn set_young_trees(on: bool) {
    YOUNG_TREES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn young_trees() -> bool {
    YOUNG_TREES.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--tree-walk-room` (off by default: every seat's through route ends at the band's outer
/// edge). A list tree (the surveyed list, not the walk's hashed trees) whose seat leaves the
/// tree kind's through route short of the band's outer edge, on a walk narrower than SF's
/// minimum sidewalk for a street tree (`street-tree-basin-sf.minSidewalkForTrees`, 2.286 m,
/// `Standards::tree_basin`), takes its through route on the footway the street draws behind
/// that edge (`Furniture::drawn_walk_behind`: the street's paving, `Layer::Sidewalk` / `Ramp`,
/// out to the first building footprint, the least across the trunk's span), at most out to
/// that minimum. The survey puts the tree on a walk at least that wide (INFERRED from the
/// standard, which a planting permit meets; older trees may predate it), and the drawn
/// paving is the walk a pedestrian sees. Where the street draws no such paving the tree is
/// still refused (`blocks-through-route`); every other seat test stands. As that room changes
/// along the kerb, the owner test (`Furniture::tree_seats`) tries the kerb shifts as the walk
/// does. It holds for every list tree and palm, whatever its species. Off, the seat tests and
/// the owner test are as before.
static TREE_WALK_ROOM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set before the furniture world is built (eo-app, from `--tree-walk-room`).
pub fn set_tree_walk_room(on: bool) {
    TREE_WALK_ROOM.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn tree_walk_room() -> bool {
    TREE_WALK_ROOM.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--steady-far-trees` (off by default): a list tree's drawn look (street form, scale, height
/// scale, yaw) comes from the tree alone, not from where the walk seats it, so the distant
/// estimate (`Furniture::tree_estimate`) and the planned tree are one and nothing swaps as its
/// tile loads. Off, both as before.
static STEADY_FAR_TREES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set before the furniture world is built (eo-app, from `--steady-far-trees`).
pub fn set_steady_far_trees(on: bool) {
    STEADY_FAR_TREES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn steady_far_trees() -> bool {
    STEADY_FAR_TREES.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--tree-walk-room`) The step `Furniture::drawn_walk_behind` reads the drawn paving in, m
/// (INFERRED: a third of the street options' `frontageStep`, 0.15 m, the step the frontage
/// paving itself is laid out to a footprint in, so its end is found to within 5 cm).
pub const WALK_ROOM_STEP_M: f64 = 0.05;

/// (`--tree-sizes`) The model scale a DBH-sized tree's crown may take: the list's own
/// sizes keep the walk's 0.82..1.35; a young tree's crown is far narrower than a street
/// form's, an old plane's wider.
pub const TREE_SIZED_SCALE: (f64, f64) = (0.25, 1.6);
pub struct Furniture {
    pub js: FurnitureJs,
    pub kinds: Vec<KindSpec>,
    kind_index: HashMap<String, u16>,
    models: Vec<Option<Model>>,
    seed: String,
    roadway: Roadway,
    buildings: Buildings,
    stops: Survey,
    hydrants: Survey,
    dressing: Survey,
    meters: Survey,
    tree_over: HashMap<u32, data::TreeOverride>,
    light_ways: HashMap<i64, i64>,
    dist_ways: HashSet<i64>,
    /// `caMetric('sidewalk-throughway-zone-sf', 'alleyOrAdaMin')`: the lamps' `through`.
    pub lamp_through_m: f64,
    /// Refuse a seat inside a drawn footprint the JS index lacks (on; `EO_FURNITURE_PACK_GUARD=0` turns it off).
    pub guard_pack: bool,
    /// `--surveyed-furniture` (`surveyed_first()` when the world was built): the hashed walk
    /// invents nothing the city surveys and none of the rare kinds (`SURVEYED_FIRST_DROP`).
    pub surveyed_first: bool,
    /// `--tree-keep` (`tree_keep()` when the world was built): see `set_tree_keep`.
    pub tree_keep: bool,
    /// `--tree-sizes`, `--tree-species` (`tree_sizes()`, `tree_species()` when the world was built).
    pub tree_sizes: bool,
    pub tree_species: bool,
    /// `--species-table`, `--allometry-fix`, `--young-trees` (when the world was built).
    pub species_table: bool,
    pub allometry_fix: bool,
    pub young_trees: bool,
    /// `--tree-walk-room` (`tree_walk_room()` when the world was built): see `set_tree_walk_room`.
    pub tree_walk_room: bool,
    /// `--steady-far-trees` (`steady_far_trees()` when the world was built): see `set_steady_far_trees`.
    pub steady_far_trees: bool,
    /// The list trees joined to the current DataSF records (with `--tree-sizes`, `--tree-species`
    /// or `--species-table`).
    pub tree_join: Option<crate::tree_survey::TreeJoin>,
    /// `--arbor` (`arbor::enabled()` when the world was built): a hero species' tree is tagged
    /// for its arbor model (`arbor::tag_variant`). Off, no variant changes.
    pub arbor: bool,
    /// (`--arbor`) every list tree's arbor variant (`arbor::assign_variants` over the list: no
    /// two of a species within `arbor::NEIGHBOUR_M` alike); empty without the switch.
    pub arbor_variants: Vec<u8>,
    /// (`--wall-meter-model`) San Francisco realistic wall-meter placement (alleys, tucked side walls,
    /// and flush recessed rowhouse cabinet doors).
    pub wall_meter_model: bool,
    /// Whether `eo-kit` facade clutter (`--facade-clutter >= 1`, High/Hyper) is already placing
    /// building-attached side-wall meters (when true, `eo-props` skips side-wall surface meters).
    pub wall_meter_facade_clutter: bool,
    /// Resolved building heights (m), indexed 1-to-1 with `w.street.buildings.rings` (used to keep
    /// single-family flush recessed rowhouse doors on 1-2 storey homes rather than 3+ storey apartments).
    building_heights: Vec<f32>,
    lamp_colour: [f32; 3],
    node_cache: Mutex<HashMap<u32, Arc<Vec<Item>>>>,
    entry_cache: Mutex<HashMap<u32, Arc<EntryFurniture>>>,
    owners: Mutex<HashMap<(Layer, u32), u32>>,
    pub build_ms: f64,
}

fn srgb_to_linear(c: f64) -> f64 {
    if c < 0.04045 { c * 0.0773993808 } else { (c * 0.9478672986 + 0.0521327014).powf(2.4) }
}

/// `Math.round`.
fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

/// A JS number as `${n}` writes an integer-valued one.
fn int_str(x: f64) -> String {
    format!("{}", x as i64)
}

impl Furniture {
    pub fn new(w: &PropsWorld) -> anyhow::Result<Self> {
        let paths = eo_data::DataPaths::discover()?;
        let city = eo_data::City::load(&paths)?;
        Self::with_buildings(w, FurnitureJs::load()?, &city.buildings)
    }

    pub fn with_buildings(w: &PropsWorld, js: FurnitureJs, buildings: &[eo_data::Building]) -> anyhow::Result<Self> {
        let t0 = std::time::Instant::now();
        let kinds = js.kinds.clone();
        let kind_index: HashMap<String, u16> = kinds.iter().enumerate().map(|(i, k)| (k.id.clone(), i as u16)).collect();
        let models = kinds.iter().map(|k| Model::from_furniture_kind(&k.id)).collect();
        let cell = js.consts.surveyed_cell_m;
        // Stops and hydrants (`buildSurveyedIndex(city, [kind])`).
        let packed = |kind: &str| js.street_points.features.get(kind);
        let mut stops = Survey::default();
        let mut hydrants = Survey::default();
        for (kind, idx) in [("busStop", &mut stops), ("hydrant", &mut hydrants)] {
            if let Some(p) = packed(kind) {
                let attr: Vec<char> = p.attr.chars().collect();
                for i in 0..p.xz.len() / 2 {
                    idx.push(cell, SPoint { x: p.xz[2 * i], z: p.xz[2 * i + 1], attr: *attr.get(i).unwrap_or(&'-') as u32, kind: 0 });
                }
            }
        }
        // Dressing (`surveyedDressingIndex`): OSM benches, bins, post boxes (not
        // OSM bike parking: the SFMTA list replaces it), then the SFMTA racks.
        let mut dressing = Survey::default();
        let sfmta = !js.bike_racks.data.is_empty();
        for (k, kind) in DRESSING.iter().enumerate() {
            if sfmta && *kind == "bicycleParking" {
                continue;
            }
            if !js.consts.surveyed_dressing_kinds.contains_key(*kind) {
                continue;
            }
            if let Some(p) = packed(kind) {
                for i in 0..p.xz.len() / 2 {
                    dressing.push(cell, SPoint { x: p.xz[2 * i], z: p.xz[2 * i + 1], attr: 0, kind: k as u8 });
                }
            }
        }
        if sfmta {
            let d = &js.bike_racks.data;
            for i in 0..d.len() / 3 {
                dressing.push(cell, SPoint { x: d[3 * i] / 10.0, z: d[3 * i + 1] / 10.0, attr: d[3 * i + 2] as u32, kind: 3 });
            }
        }
        let mut meters = Survey::default();
        {
            let d = &js.meters.data;
            for i in 0..d.len() / 3 {
                meters.push(cell, SPoint { x: d[3 * i] / 10.0, z: d[3 * i + 1] / 10.0, attr: d[3 * i + 2] as u32, kind: 0 });
            }
        }
        // Buildings with the frontage attributes, joined by id.
        let mut attrs: HashMap<&str, usize> = HashMap::new();
        for (i, id) in js.buildings.ids.iter().enumerate() {
            attrs.insert(id.as_str(), i);
        }
        let mut recs = vec![];
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let mut joined = 0usize;
        for b in buildings {
            let poly: Vec<P2> = b.record_polygon().iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
            if poly.len() < 3 {
                continue;
            }
            let mut mn = [f64::INFINITY; 2];
            let mut mx = [f64::NEG_INFINITY; 2];
            for p in &poly {
                mn = [mn[0].min(p[0]), mn[1].min(p[1])];
                mx = [mx[0].max(p[0]), mx[1].max(p[1])];
            }
            let a = attrs.get(b.id.as_str()).or_else(|| attrs.get(format!("sf-building-{}", b.id).as_str())).map(|&i| &js.buildings.attrs[5 * i..5 * i + 5]);
            // The JS loader's buildings only (its window's `city.buildings`: the extract
            // records the export carries); the footprint pack is not in the JS walk's index.
            let Some(a) = a else { continue };
            joined += 1;
            let id = recs.len() as u32;
            recs.push(BRec {
                min: mn,
                max: mx,
                poly,
                year: (a[0] > 1800).then_some(a[0] as f64),
                use_: (a[1] >= 0).then_some(a[1] as u16),
                retail: a[2] != 0,
                usage: (a[3] >= 0).then_some(a[3] as u16),
                shop: a[4] != 0,
            });
            for gx in (mn[0] / B_CELL).floor() as i32..=(mx[0] / B_CELL).floor() as i32 {
                for gz in (mn[1] / B_CELL).floor() as i32..=(mx[1] / B_CELL).floor() as i32 {
                    cells.entry((gx, gz)).or_default().push(id);
                }
            }
        }
        if joined * 2 < js.buildings.ids.len() {
            eprintln!("furniture: only {joined} of the {} JS buildings found in the city", js.buildings.ids.len());
        }
        let bld = Buildings { recs, cells, uses: js.buildings.uses.clone(), usages: js.buildings.usages.clone() };
        let mut light_ways = HashMap::new();
        for c in js.street_lights.ways.chunks_exact(2) {
            light_ways.insert(c[0] as i64, c[1] as i64);
        }
        let dist_ways = js.distribution_ways.iter().map(|v| *v as i64).collect();
        let tree_over = js.tree_overrides.iter().map(|t| (t.i, t.clone())).collect();
        let c = js.consts.lamp_practicals.color;
        let lamp_colour = [((c >> 16) & 255) as f64, ((c >> 8) & 255) as f64, (c & 255) as f64].map(|v| srgb_to_linear(v / 255.0) as f32);
        let building_heights: Vec<f32> = buildings.iter().map(|b| b.height).collect();
        let mut f = Furniture {
            seed: w.seed.clone(),
            kinds,
            kind_index,
            models,
            roadway: Roadway::new(w),
            buildings: bld,
            stops,
            hydrants,
            dressing,
            meters,
            tree_over,
            light_ways,
            dist_ways,
            lamp_through_m: w.std.throughway_min,
            guard_pack: true,
            surveyed_first: surveyed_first(),
            tree_keep: tree_keep(),
            tree_sizes: tree_sizes(),
            tree_species: tree_species(),
            species_table: species_table(),
            allometry_fix: allometry_fix(),
            young_trees: young_trees(),
            tree_walk_room: tree_walk_room(),
            steady_far_trees: steady_far_trees(),
            tree_join: None,
            arbor: crate::arbor::enabled(),
            arbor_variants: vec![],
            wall_meter_model: crate::wall_meter::enabled(),
            wall_meter_facade_clutter: crate::wall_meter::facade_clutter_active(),
            building_heights,
            lamp_colour,
            node_cache: Mutex::new(HashMap::new()),
            entry_cache: Mutex::new(HashMap::new()),
            owners: Mutex::new(HashMap::new()),
            build_ms: 0.0,
            js,
        };
        // (`--tree-sizes`, `--tree-species`, `--species-table`) the list trees joined to the current
        // records, with `--allometry-fix` and `--young-trees`' corrections to their sizes.
        if f.tree_sizes || f.tree_species || f.species_table || crate::survey_models::survey_required() {
            match eo_data::DataPaths::discover().and_then(|p| eo_data::tree_sizes::TreeSizes::load(&p)) {
                Ok(table) => {
                    let t1 = std::time::Instant::now();
                    let opts = crate::tree_survey::JoinOptions { allometry_fix: f.allometry_fix, young_trees: f.young_trees };
                    let j = crate::tree_survey::TreeJoin::new_with(w, table, opts);
                    let n = j.record.len();
                    eprintln!("street trees: {} of {n} list trees joined to a DataSF record within {} m, {} sized from their DBH", j.joined, crate::tree_survey::JOIN_M, j.sized);
                    if opts != crate::tree_survey::JoinOptions::default() || f.species_table {
                        let mut by = std::collections::BTreeMap::new();
                        for s in j.source.iter().flatten() {
                            *by.entry(format!("{s:?}")).or_insert(0usize) += 1;
                        }
                        eprintln!(
                            "street trees: --allometry-fix {} --young-trees {} --species-table {}: {} sizes changed, sized from {by:?}; join {:.0} ms",
                            f.allometry_fix,
                            f.young_trees,
                            f.species_table,
                            j.changed,
                            t1.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    f.tree_join = Some(j);
                }
                Err(e) => eprintln!("street trees: sf-tree-sizes not loaded ({e:#}); --tree-sizes, --tree-species and --species-table do nothing"),
            }
        }
        // (`--arbor`) every list tree's variant, its neighbours of its species unlike it.
        if f.arbor {
            let t = &w.js.trees;
            let n = (t.data.len() / t.stride.max(1)) as u32;
            // (with the DataSF join) a tree's trunk slenderness: its recorded diameter (not the
            // list's 3.0 in placeholder) over its height
            let slender = |i: u32, h: Option<f64>| -> Option<f64> {
                let j = f.tree_join.as_ref()?;
                let k = (*j.record.get(i as usize)?)?;
                let dbh_in = j.table.trees.get(k as usize)?.dbh_in.filter(|d| *d > 3.0)?;
                h.filter(|h| *h > 1.0).map(|h| dbh_in * 0.0254 / h)
            };
            let arbor2 = crate::arbor::flags().arbor2;
            let pts: Vec<crate::arbor::TreePoint> = (0..n)
                .map(|i| {
                    let r = f.tree(w, i);
                    let taxon = if r.form == "palm" { None } else { crate::arbor::taxon_for_genus(&r.genus) };
                    // (the grown trees match by their size class, not the old pool's trunk)
                    ([r.x, r.z], taxon, if arbor2 { None } else { taxon.and_then(|_| slender(i, r.height_m)) })
                })
                .collect();
            f.arbor_variants = if arbor2 && crate::arbor::flags().arbor_fit {
                // (`--arbor-fit`) a tree's sizing diameter picks its variants' size class (a
                // placeholder's from `--young-trees`), the height it draws at the variants of that
                // class planned for about it
                let dbh: Vec<Option<f64>> = (0..n).map(|i| if pts[i as usize].1.is_some() { f.arbor_sizing_dbh(i) } else { None }).collect();
                let drawn: Vec<Option<f64>> = (0..n).map(|i| if pts[i as usize].1.is_some() { f.drawn_size_estimate(w, i).map(|s| s[1]) } else { None }).collect();
                crate::arbor::assign_variants_fit(&pts, &dbh, &drawn, crate::arbor::fit::planned_heights(), crate::arbor::NEIGHBOUR_M)
            } else if arbor2 {
                // (`--arbor2`) a tree's recorded diameter picks its variants' size class
                let dbh = |i: u32| -> Option<f64> {
                    let j = f.tree_join.as_ref()?;
                    let k = (*j.record.get(i as usize)?)?;
                    j.table.trees.get(k as usize)?.dbh_in.filter(|d| *d > 3.0)
                };
                let d: Vec<Option<f64>> = (0..n).map(dbh).collect();
                crate::arbor::assign_variants_sized(&pts, &d, crate::arbor::NEIGHBOUR_M)
            } else {
                crate::arbor::assign_variants(&pts, crate::arbor::NEIGHBOUR_M)
            };
        }
        // The lamps' `through` is the CA throughway minimum (`STREET_LIGHT_THROUGH_M`).
        for k in f.kinds.iter_mut() {
            if matches!(k.id.as_str(), "lampHistoric" | "lampBanner" | "lampCobra") {
                k.through = Some(f.lamp_through_m);
            }
        }
        f.build_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(f)
    }

    pub fn kind_id(&self, k: u16) -> &str {
        &self.kinds[k as usize].id
    }

    pub fn kind_of(&self, id: &str) -> Option<u16> {
        self.kind_index.get(id).copied()
    }

    fn k(&self, id: &str) -> usize {
        self.kind_index[id] as usize
    }

    pub fn model_of(&self, k: u16) -> Option<Model> {
        self.models[k as usize]
    }

    /// `furnitureVariantCount(kind, 0)` (the near ring).
    fn variant_count(&self, k: usize) -> usize {
        let kind = &self.kinds[k];
        if kind.id == "tree" {
            return self.js.consts.street_tree_variant_count_near;
        }
        match kind.variants {
            Some(v) if v > 1.0 => v as usize,
            _ => 1,
        }
    }

    fn tree(&self, w: &PropsWorld, i: u32) -> TreeRec {
        let r = crate::trees::record(w, i);
        let mut t = match self.tree_over.get(&i) {
            Some(o) => TreeRec { id: i, x: r.x, z: r.z, form: o.form.clone(), crown_m: o.crown_m, height_m: o.height_m, leaf: o.leaf.clone(), genus: r.genus, sized: false },
            None => TreeRec { id: i, x: r.x, z: r.z, form: r.form, crown_m: r.crown_m, height_m: r.height_m, leaf: None, genus: r.genus, sized: false },
        };
        // (`--tree-sizes`) the size from the trunk (an overlay's reshaped tree keeps its form).
        if self.tree_sizes && t.form != "palm" {
            if let Some([c, h]) = self.tree_join.as_ref().and_then(|j| j.size.get(i as usize).copied().flatten()) {
                (t.crown_m, t.height_m, t.sized) = (Some(c as f64), Some(h as f64), true);
            }
        }
        t
    }

    /// (eo-render `--tree-impostors`) List tree `id` as the walk most likely places it, for
    /// the distant impostors before any ribbon near it has been walked: at its surveyed point on
    /// the terrain and the footway's lift, its street form as `tree_spec` picks it (its survey form's at station 0
    /// where the species is not drawn), its scale and height scale by `seat`'s rules at the middle
    /// of their random spans, its arbor tag (`--arbor`), a yaw from its place. None for a palm.
    /// (`--steady-far-trees`) instead `listed_look`, which the walk's tree wears too.
    /// The walk's own placement replaces it once a tile holding it is planned
    /// (`TilePlacement::trees`).
    pub fn tree_estimate(&self, w: &PropsWorld, id: u32) -> Option<crate::Prop> {
        if crate::survey_models::survey_required() && self.tree_join.as_ref().is_some_and(|j| j.vacant(id)) {
            return None;
        }
        let t = self.tree(w, id);
        if t.form == "palm" {
            return None;
        }
        let (variant, scale, height_scale, yaw) = if self.steady_far_trees {
            self.listed_look(&t, None)
        } else {
            let variants = self.variant_count(self.k("tree"));
            let species_variant = if self.tree_species {
                let species = self.tree_join.as_ref().and_then(|j| j.species(t.id));
                crate::eztree::species_tree_variant(&t.genus, species, variants, t.leaf.as_deref())
            } else {
                None
            };
            let variant = species_variant.or_else(|| crate::eztree::surveyed_tree_variant(&t.form, variants, 0.0, t.leaf.as_deref()).ok()).unwrap_or(0);
            let (scale, height_scale) = self.middle_scales(&t, variant);
            (variant, scale, height_scale, (crate::arbor::instance_hash(t.x, t.z) & 0xffff) as f64 / 65536.0 * std::f64::consts::TAU)
        };
        let mut tagged = variant as u16;
        if self.arbor
            && let Some(taxon) = crate::arbor::taxon_for_genus(&t.genus)
        {
            tagged = crate::arbor::tag_variant(tagged, taxon, self.arbor_variants.get(id as usize).copied().unwrap_or(0) as usize);
        }
        // on the terrain plus the footway's lift, as the far list stands it (`PropsWorld::ground`, the
        // drawn street surface, takes tens of milliseconds a point: the walk's own place replaces this)
        let y = w.street.ground(t.x, t.z) + w.street.o.footway_lift;
        Some(crate::Prop { model: crate::Model::Tree, pos: [t.x, y, t.z], yaw, scale: [scale as f32, height_scale as f32, scale as f32], variant: tagged, live: crate::Live::None })
    }

    /// (`--steady-far-trees`) List tree `t`'s street form, scale, height scale and yaw, from what
    /// the estimate and the walk both know: `alley` (the walk's alley fit, a fact of its ribbon),
    /// else the species table's form, else its species', else its survey form's; `seat`'s random
    /// spans and the yaw drawn from its survey position.
    fn listed_look(&self, t: &TreeRec, alley: Option<usize>) -> (usize, f64, f64, f64) {
        let variants = self.variant_count(self.k("tree"));
        let species = self.tree_join.as_ref().and_then(|j| j.species(t.id));
        let chosen = alley.or_else(|| {
            if self.species_table {
                species.and_then(|s| crate::arbor::species::table_tree_variant(s, variants, t.leaf.as_deref()))
            } else if self.tree_species {
                crate::eztree::species_tree_variant(&t.genus, species, variants, t.leaf.as_deref())
            } else {
                None
            }
        });
        // a "tall" tree alternates ash and oak by `round(station * 7)`: by its list index here
        let variant = chosen.or_else(|| crate::eztree::surveyed_tree_variant(&t.form, variants, t.id as f64 / 7.0, t.leaf.as_deref()).ok()).unwrap_or(0);
        let h = crate::arbor::instance_hash(t.x, t.z);
        let unit = |shift: u32| ((h >> shift) & 0xffff) as f64 / 65536.0;
        let (scale, height_scale) = self.scales_at(t, variant, Some([unit(16), unit(32)]));
        (variant, scale, height_scale, unit(0) * std::f64::consts::TAU)
    }

    /// (`--steady-far-trees`) The walk's placed list tree dressed in `listed_look`, once its seat
    /// has passed (`Walk::trees`). A leaning form keeps the walk's turn toward the road.
    fn steady_item(&self, t: &TreeRec, alley: Option<usize>, item: &mut Item) {
        if !self.steady_far_trees || t.form == "palm" {
            return;
        }
        let (variant, scale, height_scale, yaw) = self.listed_look(t, alley);
        let species = crate::eztree::street_tree_species().ok().and_then(|s| s.get(variant)).and_then(|id| crate::eztree::ez_species(id).ok());
        if !species.and_then(|s| s.street_lean_m).is_some_and(|l| l > 0.0) {
            item.rotation = yaw;
        }
        (item.variant, item.scale, item.height_scale) = (variant as u32, scale, height_scale);
    }

    /// A list tree's scale and height scale as street form `variant` by `seat`'s rules, their
    /// random parts at the middle of their spans.
    fn middle_scales(&self, t: &TreeRec, variant: usize) -> (f64, f64) {
        self.scales_at(t, variant, None)
    }

    /// `seat`'s scale and height scale for list tree `t` as `variant`, its two random draws
    /// (0..1) `jitter`, or the middle of their spans.
    fn scales_at(&self, t: &TreeRec, variant: usize, jitter: Option<[f64; 2]>) -> (f64, f64) {
        let species = crate::eztree::street_tree_species().ok().and_then(|s| s.get(variant)).and_then(|id| crate::eztree::ez_species(id).ok());
        // `seat`'s scale and its random part
        let mut scale = jitter.map_or(0.82 + 0.25, |r| 0.82 + r[0] * 0.5);
        if let Some(c) = t.crown_m.filter(|c| *c > 0.0) {
            let half = species.map(|s| s.max_half_crown_m).filter(|v| *v != 0.0 && v.is_finite()).unwrap_or(self.js.consts.street_tree_max_half_crown);
            let factor = species.and_then(|s| s.crown_factor).filter(|v| *v != 0.0).unwrap_or(1.0);
            let drawn = if t.sized { crate::eztree::street_crown_widths().get(variant).copied().filter(|w| w.is_finite() && *w > 0.5) } else { None };
            let width = drawn.unwrap_or(2.0 * half);
            let (lo, hi) = if t.sized { TREE_SIZED_SCALE } else { (0.82, 1.35) };
            scale = clamp(c * factor / width, lo, hi);
        }
        let mut height_scale = scale * jitter.map_or(1.02, |r| 0.92 + r[1] * 0.2);
        if let (Some(h), Some(sp)) = (t.height_m.filter(|h| *h > 0.0), species)
            && sp.height_m > 0.0
        {
            let clear = sp.clearance_m.filter(|v| *v != 0.0).unwrap_or(2.8);
            let clearance = self.js.consts.street_tree_min_leaf_clearance_m / clear;
            let floor = if t.sized { clearance } else { (0.82f64).max(clearance) };
            let max_h = sp.max_height_m.filter(|v| *v != 0.0).unwrap_or(f64::INFINITY);
            let ceiling = floor.max((1.4f64).min(max_h / sp.height_m));
            let hf = sp.height_factor.filter(|v| *v != 0.0).unwrap_or(1.0);
            height_scale = clamp(h * hf / sp.height_m * jitter.map_or(1.0, |r| 0.95 + r[1] * 0.1), floor, ceiling);
        }
        (scale, height_scale)
    }

    /// (`--arbor-fit`) The diameter (inches at breast height) list tree `i` is sized from, which
    /// picks its arbor variants' size class: a recorded diameter over the list's 3.0 in
    /// placeholder, or one `--young-trees` gave a placeholder's tree (from its planting date, its
    /// block or the young prior). None without the DataSF join, or for a placeholder left as it is.
    pub fn arbor_sizing_dbh(&self, i: u32) -> Option<f64> {
        use eo_data::tree_sizes::SizeSource as S;
        let j = self.tree_join.as_ref()?;
        let from_young = !matches!(j.source.get(i as usize).copied().flatten(), Some(S::Dbh | S::None) | None);
        j.dbh_in.get(i as usize).copied().flatten().filter(|d| *d > 3.0 || (from_young && *d > 0.0))
    }

    /// (`--arbor-fit`) The crown width and height (m) list tree `id` most likely draws at: its
    /// street form as `tree_spec` picks it (the species table's form, else its species', else its
    /// survey form's at station 0), its scale and height scale by `seat`'s rules at the middle of
    /// their random spans, times the form's drawn crown and height (`eztree::street_crown_widths`,
    /// `street_form_heights`; the crown NaN where the form has no leaves). None for a palm or a
    /// form not built.
    pub fn drawn_size_estimate(&self, w: &PropsWorld, id: u32) -> Option<[f64; 2]> {
        let t = self.tree(w, id);
        if t.form == "palm" {
            return None;
        }
        let variants = self.variant_count(self.k("tree"));
        let species = self.tree_join.as_ref().and_then(|j| j.species(t.id));
        let chosen = if self.species_table {
            species.and_then(|s| crate::arbor::species::table_tree_variant(s, variants, t.leaf.as_deref()))
        } else if self.tree_species {
            crate::eztree::species_tree_variant(&t.genus, species, variants, t.leaf.as_deref())
        } else {
            None
        };
        let variant = chosen.or_else(|| crate::eztree::surveyed_tree_variant(&t.form, variants, 0.0, t.leaf.as_deref()).ok()).unwrap_or(0);
        let (scale, height_scale) = self.middle_scales(&t, variant);
        let h = crate::eztree::street_form_heights().get(variant).copied().filter(|h| h.is_finite() && *h > 0.0)?;
        let c = crate::eztree::street_crown_widths().get(variant).copied().filter(|c| c.is_finite() && *c > 0.0).unwrap_or(f64::NAN);
        Some([scale * c, height_scale * h])
    }

    /// (`--arbor-fit`) Every list tree of an arbor taxon as `arbor::fit::FitTable` reads it: its
    /// taxon, sizing diameter, drawn height and crown (`arbor_sizing_dbh`, `drawn_size_estimate`)
    /// and position hash, in list order, those missing any left out.
    pub fn arbor_fit_samples(&self, w: &PropsWorld) -> Vec<crate::arbor::fit::FitSample> {
        let t = &w.js.trees;
        let n = (t.data.len() / t.stride.max(1)) as u32;
        (0..n)
            .filter_map(|i| {
                let r = self.tree(w, i);
                let taxon = if r.form == "palm" { None } else { crate::arbor::taxon_for_genus(&r.genus) }?;
                let d = self.arbor_sizing_dbh(i)?;
                let [c, h] = self.drawn_size_estimate(w, i)?;
                Some((taxon, d, h, c, crate::arbor::instance_hash(r.x, r.z)))
            })
            .collect()
    }

    /// The runtime's seed id of a ribbon: its first piece's stable key.
    fn entry_seed(&self, w: &PropsWorld, ei: usize, ids: Option<&SeedIds>) -> String {
        if let Some(s) = ids.and_then(|m| m.entries.get(&(ei as u32))) {
            return s.clone();
        }
        let e = &w.street.plan.entries[ei];
        e.pieces.first().and_then(|&p| w.street.city.segments.get(p)).and_then(|s| s.key.clone()).unwrap_or_else(|| e.id.clone())
    }

    fn node_seed(&self, w: &PropsWorld, ni: usize, ids: Option<&SeedIds>) -> String {
        if let Some(s) = ids.and_then(|m| m.nodes.get(&(ni as u32))) {
            return s.clone();
        }
        let n = &w.street.plan.nodes[ni];
        n.key.clone().unwrap_or_else(|| n.id.clone())
    }

    /// Is (lat, lon) of (x, z) inside the stop survey's box (`transitSurveyCovers`)?
    fn transit_covers(&self, e: &Entry) -> bool {
        let Some(b) = self.js.street_points.bbox else { return false };
        let f = &self.js.consts.frame;
        !e.points.is_empty()
            && e.points.iter().all(|q| {
                let lat = f.lat + f.z_sign * q[1] / f.meters_per_degree_lat;
                let lon = f.lon + q[0] / f.meters_per_degree_lon;
                lat >= b.min_lat && lat <= b.max_lat && lon >= b.min_lon && lon <= b.max_lon
            })
    }

    /// `distributionWayId(segment)`.
    fn way_id(street_id: Option<&str>) -> Option<i64> {
        street_id?.strip_prefix("sf-street-")?.parse::<i64>().ok()
    }

    /// The surveyed point's owner ribbon: the nearest whose own candidate filter takes it.
    fn owner(&self, w: &PropsWorld, layer: Layer, id: u32, p: P2) -> Option<u32> {
        if let Some(&o) = self.owners.lock().unwrap().get(&(layer, id)) {
            return (o != u32::MAX).then_some(o);
        }
        let cells = crate::signs::entry_cells(w);
        let key = ((p[0] / 32.0).floor() as i32, (p[1] / 32.0).floor() as i32);
        let mut takers: Vec<(f64, u32)> = vec![];
        for &ei in cells.get(&key).map(|v| v.as_slice()).unwrap_or(&[]) {
            if let Some(d) = self.takes(w, layer, ei as usize, p) {
                takers.push((d, ei));
            }
        }
        // the nearest (the first of equals, in the cell's order: a stable sort).
        takers.sort_by(|a, b| a.0.total_cmp(&b.0));
        // (`--tree-keep`) the nearest whose seat tests pass for the tree, else the nearest.
        let o = if layer == Layer::Tree && self.tree_keep && takers.len() > 1 {
            takers.iter().find(|t| self.tree_seats(w, t.1 as usize, id)).or(takers.first()).map(|t| t.1)
        } else {
            takers.first().map(|t| t.1)
        };
        let mut c = self.owners.lock().unwrap();
        if c.len() > 1 << 21 {
            c.clear();
        }
        c.insert((layer, id), o.unwrap_or(u32::MAX));
        o
    }

    /// Whether a ribbon's candidate filter for `layer` takes the point; its distance.
    fn takes(&self, w: &PropsWorld, layer: Layer, ei: usize, p: P2) -> Option<f64> {
        self.takes_why(w, layer, ei, p).ok()
    }

    /// `takes`, with the filter that refuses the point when it does not.
    fn takes_why(&self, w: &PropsWorld, layer: Layer, ei: usize, p: P2) -> Result<f64, &'static str> {
        let e = &w.street.plan.entries[ei];
        let keep = layer == Layer::Tree && self.tree_keep;
        let (s0, s1) = if layer == Layer::Tree { tree_span(e, keep) } else { (e.trim_start + 1.2, e.length - e.trim_end - 1.2) };
        if s1 - s0 < if keep { 0.0 } else { 2.0 } {
            return Err("ribbon-too-short");
        }
        let (station, distance, lateral) = project(e, p[0], p[1]).ok_or("no-projection")?;
        if keep && past_end(distance, lateral) {
            return Err("outside-trimmed-span");
        }
        let side = if lateral >= 0.0 { 1.0 } else { -1.0 };
        let band = w.band(e, side, self.js.options.through_route).ok_or("no-footway")?;
        let seg = w.segment_of(e);
        match layer {
            Layer::Stop => {
                let reach = band.outer + 4.0;
                if station < s0 - 3.0 || station > s1 + 3.0 || lateral.abs() > reach || distance > reach.hypot(3.0) {
                    return Err("out-of-reach");
                }
            }
            Layer::Tree | Layer::Meter | Layer::Hydrant | Layer::Dressing => {
                let reach = band.outer + if matches!(layer, Layer::Tree | Layer::Meter) { 1.5 } else { 2.0 };
                if layer == Layer::Tree && !tree_covers(w, e) {
                    return Err("survey-does-not-cover");
                }
                if layer == Layer::Meter && !survey_covers(seg.street_id.as_deref(), e, self.js.meters.bounds) {
                    return Err("survey-does-not-cover");
                }
                if station < s0 || station > s1 {
                    return Err("outside-trimmed-span");
                }
                if lateral.abs() > reach {
                    return Err("beyond-footway");
                }
                if lateral.abs() < e.half - 3.0 {
                    return Err("in-carriageway");
                }
            }
        }
        Ok(distance)
    }

    /// (`--tree-keep`) Whether ribbon `ei`'s walk could seat list tree `id` on its side
    /// at the tree's station or one of the kerb shifts, by every test but the walk's
    /// own occupancy (`Walk::seat`).
    fn tree_seats(&self, w: &PropsWorld, ei: usize, id: u32) -> bool {
        let e = &w.street.plan.entries[ei];
        let t = self.tree(w, id);
        let Some((station, _, lateral)) = project(e, t.x, t.z) else { return false };
        let walk = Walk::new(w, self, None, ei as u32);
        let Some(sc) = walk.side_ctx(ei, if lateral >= 0.0 { 1.0 } else { -1.0 }) else { return false };
        let fit = walk.tree_fit(&sc, &t);
        if self.tree_walk_room {
            // (`--tree-walk-room`) the shifts as the walk tries them (`Walk::trees`): past the
            // tree's own station only after a refusal the walk slides out of, since the drawn
            // footway's room changes along the kerb; else a nearer ribbon whose walk refuses
            // the tree at its station would take it from one that seats it.
            for &shift in &self.js.consts.kerb_shifts {
                let at = station + shift;
                if at < sc.tree_s0 || at > sc.tree_s1 {
                    continue;
                }
                match walk.seat(&sc, walk.tree_spec(&t, at, fit.as_ref()), false) {
                    Ok(_) => return true,
                    Err(why) => {
                        let slides = why == "overlap" || (self.tree_keep && matches!(why, "in-kerb-ramp" | "in-driveway"));
                        if shift == 0.0 && !slides {
                            return false;
                        }
                    }
                }
            }
            return false;
        }
        self.js.consts.kerb_shifts.iter().any(|&shift| {
            let at = station + shift;
            at >= sc.tree_s0 && at <= sc.tree_s1 && walk.seat(&sc, walk.tree_spec(&t, at, fit.as_ref()), false).is_ok()
        })
    }

    /// (`--tree-walk-room`) The footway the street draws behind `outer` (m from run `ei`'s
    /// centreline) on `side`, across a trunk of radius `r` at `station`: from `outer` out in
    /// `WALK_ROOM_STEP_M` steps while the drawn top surface is the street's walk paving
    /// (`Layer::Sidewalk` or `Ramp`: not a carriageway, kerb, bank, planted yard or bare
    /// ground) and no building footprint (the street's drawn ones or the furniture's index)
    /// stands there; the least of the trunk's middle and two ends, read at most `need` out (m).
    pub fn drawn_walk_behind(&self, w: &PropsWorld, ei: usize, side: f64, station: f64, r: f64, outer: f64, need: f64) -> f64 {
        let e = &w.street.plan.entries[ei];
        let steps = (need / WALK_ROOM_STEP_M).ceil().max(0.0) as usize;
        let mut room = need.max(0.0);
        for s in [station, station - r, station + r] {
            let st = station_at(e, s, false);
            let (nx, nz) = (st.nx * st.miter, st.nz * st.miter);
            let mut here = 0.0;
            for i in 1..=steps {
                let d = (i as f64 * WALK_ROOM_STEP_M).min(need);
                let l = outer + d;
                let (x, z) = (st.x + nx * side * l, st.z + nz * side * l);
                let walk = matches!(w.street.paved_layer_at(x, z), Some(eo_street::Layer::Sidewalk | eo_street::Layer::Ramp));
                if !walk || w.street.buildings.contains(x, z) || self.buildings.distance_within(x, z, 0.0) <= 0.0 {
                    break;
                }
                here = d;
            }
            room = room.min(here);
            if room <= 0.0 {
                break;
            }
        }
        room
    }

    /// (`--tree-keep`) Whether a trunk of radius `r` at `station` on side `side` of ribbon
    /// `ei` stands in a driveway or alley mouth (`parking::kerb_mouths`, without their
    /// no-parking margin) or a vehicle crossover (`KerbRules::crossovers`).
    fn in_driveway(&self, w: &PropsWorld, ei: usize, side: f64, station: f64, r: f64) -> bool {
        let key = (ei as u32, if side > 0.0 { 1i8 } else { -1 });
        let clear = w.std.no_parking_driveway;
        crate::parking::kerb_mouths(w).get(&key).is_some_and(|v| v.iter().any(|m| station + r > m[0] + clear && station - r < m[1] - clear))
            || crate::parking::rules(w).on_crossover(ei, key.1, station, r)
    }

    /// The ribbon that owns list tree `id` (diagnostics, census).
    pub fn tree_owner(&self, w: &PropsWorld, id: u32) -> Option<u32> {
        let t = self.tree(w, id);
        self.owner(w, Layer::Tree, id, [t.x, t.z])
    }

    /// Whether ribbon `ei` takes list tree `id` (its distance), or the filter that refuses it (diagnostics).
    pub fn tree_take_why(&self, w: &PropsWorld, ei: usize, id: u32) -> Result<f64, &'static str> {
        let t = self.tree(w, id);
        self.takes_why(w, Layer::Tree, ei, [t.x, t.z])
    }

    /// Why no ribbon owns list tree `id`: the refusal of the ribbon whose
    /// centreline is nearest among those indexed at its cell (diagnostics, census).
    pub fn tree_unowned_reason(&self, w: &PropsWorld, id: u32) -> (&'static str, Option<u32>) {
        let t = self.tree(w, id);
        let cells = crate::signs::entry_cells(w);
        let key = ((t.x / 32.0).floor() as i32, (t.z / 32.0).floor() as i32);
        let mut best: Option<(f64, u32, &'static str)> = None;
        for &ei in cells.get(&key).map(|v| v.as_slice()).unwrap_or(&[]) {
            let e = &w.street.plan.entries[ei as usize];
            let Some((_, d, _)) = project(e, t.x, t.z) else { continue };
            let why = match self.takes_why(w, Layer::Tree, ei as usize, [t.x, t.z]) {
                Ok(_) => "taken",
                Err(r) => r,
            };
            if best.is_none_or(|b| d < b.0) {
                best = Some((d, ei, why));
            }
        }
        match best {
            Some((_, ei, why)) => (why, Some(ei)),
            None => ("no-ribbon-near", None),
        }
    }

    // -----------------------------------------------------------------------
    // caches and the public surface
    // -----------------------------------------------------------------------

    /// What one ribbon places (cached).
    pub fn entry(&self, w: &PropsWorld, ei: usize) -> Arc<EntryFurniture> {
        if let Some(e) = self.entry_cache.lock().unwrap().get(&(ei as u32)) {
            return e.clone();
        }
        let ef = Arc::new(self.plan_entry(w, ei, None));
        let mut c = self.entry_cache.lock().unwrap();
        if c.len() > 8192 {
            c.clear();
        }
        c.insert(ei as u32, ef.clone());
        ef
    }

    /// The forced corner items of one node (cached for the runtime ids).
    fn node_items(&self, w: &PropsWorld, ni: usize, ids: Option<&SeedIds>) -> Arc<Vec<Item>> {
        if ids.is_none() {
            if let Some(v) = self.node_cache.lock().unwrap().get(&(ni as u32)) {
                return v.clone();
            }
        }
        let mut walk = Walk::new(w, self, ids, ni as u32);
        let node = &w.street.plan.nodes[ni];
        for ai in 0..node.approaches.len() {
            walk.corner_approach(ni, ai);
        }
        let v = Arc::new(walk.items);
        if ids.is_none() {
            let mut c = self.node_cache.lock().unwrap();
            if c.len() > 8192 {
                c.clear();
            }
            c.insert(ni as u32, v.clone());
        }
        v
    }

    /// Plan one ribbon: its end nodes' corners, then each side in the JS job order.
    pub fn plan_entry(&self, w: &PropsWorld, ei: usize, ids: Option<&SeedIds>) -> EntryFurniture {
        let e = &w.street.plan.entries[ei];
        let mut walk = Walk::new(w, self, ids, ei as u32);
        let mut ends: Vec<usize> = [e.approach_start, e.approach_end].iter().flatten().map(|a| a.0).collect();
        ends.dedup();
        let mut own: Vec<Item> = vec![];
        for &ni in &ends {
            for it in self.node_items(w, ni, ids).iter() {
                walk.occ.add(it.x, it.z, self.occ_radius(it.kind as usize));
                if it.entry == ei as u32 && !own.iter().any(|o| o.node == it.node && o.kind == it.kind && o.station == it.station && o.side == it.side) {
                    own.push(it.clone());
                }
            }
        }
        for side in [1.0, -1.0] {
            walk.furnish_side(ei, side);
        }
        let mut items = own;
        items.append(&mut walk.items);
        let mut out = self.finish(w, ei, ids, items);
        out.tree_fates = walk.tree_fates;
        out
    }

    fn occ_radius(&self, k: usize) -> f64 {
        let kind = &self.kinds[k];
        kind.exclusive.unwrap_or(kind.radius)
    }

    fn finish(&self, w: &PropsWorld, ei: usize, ids: Option<&SeedIds>, items: Vec<Item>) -> EntryFurniture {
        let mut props = vec![];
        let mut lights = vec![];
        let mut held = vec![];
        let hoardings = poster_hoardings();
        let ped_posts_held = ped_posts_from_signals();
        let standpipes_held = standpipes_from_facades();
        let wall_meter_on = self.wall_meter_model;
        for it in &items {
            let Some(model) = self.model_of(it.kind) else { continue };
            if model == Model::PosterHoarding && !hoardings {
                continue;
            }
            // (`--ped-posts-from-signals`) the junction's pedestrian heads are the signal plan's.
            if model == Model::PedSignalPost && ped_posts_held {
                PED_POSTS_HELD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                held.push([it.x, it.z]);
                continue;
            }
            // (`--standpipes-from-facades`) the connections are the facade kit's, on the walls.
            if model == Model::Standpipe && standpipes_held {
                STANDPIPES_HELD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                held.push([it.x, it.z]);
                continue;
            }
            // (`--wall-meter-model`) Real SF buildings keep surface-mounted utility meters off
            // public sidewalks; drop legacy street-walk wallMeters and place our surface &
            // recessed PG&E models in realistic San Francisco positions below.
            if model == Model::WallMeter && wall_meter_on {
                continue;
            }
            // Under `--streetscape`, keep furniture `Model::SignPole` posts strictly off
            // `eo-streetscape` yellow tactile curb ramps and crosswalk aprons (`embarcadero_mission` Pin ⑥).
            if w.street.o.streetscape
                && model == Model::SignPole
                && w.street.streetscape_on_curb_ramp_or_crosswalk_apron_at(
                    it.x,
                    it.z,
                    (w.std.detectable_warning_depth * 0.5).max(0.30),
                )
            {
                continue;
            }
            props.push(Prop {
                model,
                pos: [it.x, it.y, it.z],
                yaw: it.rotation,
                scale: [it.scale as f32, it.height_scale as f32, it.scale as f32],
                variant: it.variant as u16,
                live: Live::None,
            });
            if let Some(l) = self.lamp_light(it, model) {
                lights.push(l);
            }
        }
        if wall_meter_on {
            self.alley_wall_meters(w, ei, ids, &items, &mut props);
            self.residential_wall_meters(w, ei, ids, &items, &mut props);
        }
        crate::embarcadero_props::apply_entry_promenade(self, w, ei, &mut props, &mut lights);
        crate::market_street_props::apply_entry_corridor(self, w, ei, &mut props, &mut lights);
        crate::stockton_tunnel_props::apply_entry_corridor(self, w, ei, &mut props, &mut lights);
        if w.street.o.streetscape {
            self.apply_streetscape_corridor_furniture(w, ei, &mut props, &mut lights);
        }
        EntryFurniture { items, props, lights, tree_fates: vec![], held }
    }

    /// (`--streetscape`) SF corridor street-furniture identity:
    /// - Market Street: Path of Gold triple-globe cast-iron lamp standards (`Model::LampHistoric`,
    ///   never modern grey cobra/banner poles, `market_vanness` Pin ⑤).
    /// - Octavia Boulevard: black cast-iron double-globe (twin-acorn) lamp standards
    ///   (`Model::LampEmbarcadero`) + black domed cast-iron corner bollards (`Model::Bollard`,
    ///   variant 0) along pedestrian corners (`octavia_fell` Pins ④, ⑤).
    fn apply_streetscape_corridor_furniture(
        &self,
        w: &PropsWorld,
        ei: usize,
        props: &mut Vec<Prop>,
        lights: &mut Vec<LampLight>,
    ) {
        let e = &w.street.plan.entries[ei];
        let seg = w.segment_of(e);
        let name = seg.street_name.as_str();
        if name == "Market Street" {
            let h_col = self.js.consts.lamp_head["column"].height_m;
            for p in props.iter_mut() {
                if matches!(p.model, Model::LampCobra | Model::LampBanner) {
                    p.model = Model::LampHistoric;
                    p.scale = [1.0, 1.0, 1.0];
                    if let Some(l) = lights.iter_mut().find(|l| l.base == p.pos) {
                        *l = self.luminaire([p.pos[0], p.pos[1] + h_col, p.pos[2]], p.pos, h_col, Model::LampHistoric);
                    }
                }
            }
        } else if name == "Octavia Boulevard" || name == "Octavia Street" {
            // Upgrade Octavia Boulevard street lamps to double-globe (twin-acorn) cast-iron standards.
            let offset_back = w.std.kerb_vertical_offset.max(w.street.o.curb_top_width + 0.25);
            let ramp_r = (w.std.detectable_warning_depth * 0.5).max(0.30);
            if name == "Octavia Boulevard" {
                let lamp_h = crate::embarcadero_props::LAMP_LIGHT_HEIGHT_M;
                let mut extra_lights = Vec::new();
                let mut twin_count = 0usize;
                for p in props.iter_mut() {
                    if matches!(p.model, Model::LampCobra | Model::LampBanner | Model::LampHistoric) {
                        p.model = Model::LampEmbarcadero;
                        p.scale = [1.0, 1.0, 1.0];
                        p.variant = 0;
                        // Align twin globe cross-arm perpendicular to the corridor curb.
                        if let Some((s, _, _)) = project(e, p.pos[0], p.pos[2]) {
                            let f = station_at(e, s, false);
                            p.yaw = f.tx.atan2(f.tz);
                        }
                        lights.retain(|l| l.base != p.pos);
                        let (sy, cy) = p.yaw.sin_cos();
                        for arm_x in [-0.68_f64, 0.68_f64] {
                            let head = [p.pos[0] + cy * arm_x, p.pos[1] + lamp_h, p.pos[2] - sy * arm_x];
                            extra_lights.push(self.luminaire(head, p.pos, lamp_h, Model::LampEmbarcadero));
                        }
                        twin_count += 1;
                    }
                }
                // If an Octavia Boulevard entry has narrow medians or no district-light survey hits,
                // stand rhythmic double-globe twin-acorn lamp standards along both flanking median/curb
                // strips (`octavia_fell` Pin ④), spaced from `lamp_spacing` / `CaStandards`.
                if twin_count == 0 && e.s1() - e.s0() >= 14.0 {
                    let spacing = self.lamp_spacing(w, ei).unwrap_or(w.std.signal_view_min * 1.8);
                    let mut st = e.s0() + w.street.o.ramp_width.max(w.std.throughway_min) + 3.0;
                    while st <= e.s1() - 3.0 {
                        let f = station_at(e, st, false);
                        let yaw = f.tx.atan2(f.tz);
                        for &side in &[1.0_f64, -1.0_f64] {
                            let lat = e.half + offset_back;
                            let x = f.x + f.nx * side * lat;
                            let z = f.z + f.nz * side * lat;
                            if self.roadway.hit(x, z, 0.25)
                                || w.roadway.ramp_hit(x, z, ramp_r)
                                || w.street.streetscape_on_curb_ramp_or_crosswalk_apron_at(x, z, ramp_r)
                                || w.street.buildings.contains(x, z)
                            {
                                continue;
                            }
                            if props.iter().any(|p| (p.pos[0] - x).hypot(p.pos[2] - z) < 8.0 && p.model == Model::LampEmbarcadero) {
                                continue;
                            }
                            let pos = [x, w.ground(x, z), z];
                            props.push(Prop {
                                model: Model::LampEmbarcadero,
                                pos,
                                yaw,
                                scale: [1.0, 1.0, 1.0],
                                variant: 0,
                                live: Live::None,
                            });
                            let (sy, cy) = yaw.sin_cos();
                            for arm_x in [-0.68_f64, 0.68_f64] {
                                let head = [pos[0] + cy * arm_x, pos[1] + lamp_h, pos[2] - sy * arm_x];
                                extra_lights.push(self.luminaire(head, pos, lamp_h, Model::LampEmbarcadero));
                            }
                        }
                        st += spacing;
                    }
                }
                lights.extend(extra_lights);
            }
            // Place neat black domed cast-iron bollards (`Model::Bollard`, variant 0) at
            // pedestrian corners along Octavia Boulevard & Patricia's Green frontage.
            let bollard_gap = w.std.throughway_min.max(1.22);
            for (si, &side) in [1.0_f64, -1.0_f64].iter().enumerate() {
                let walk = e.walks[si];
                if walk < offset_back + 0.4 {
                    continue;
                }
                let s0 = e.s0();
                let s1 = e.s1();
                if s1 - s0 < bollard_gap * 2.5 {
                    continue;
                }
                // Corner bollard cluster near each end of the block (3 bollards behind the curb).
                let ramp_setback = w.street.o.ramp_width.max(w.std.throughway_min);
                let mut stations = Vec::new();
                for k in 0..3 {
                    let a = s0 + ramp_setback + k as f64 * bollard_gap;
                    if a < s0 + (s1 - s0) * 0.45 {
                        stations.push(a);
                    }
                    let b = s1 - ramp_setback - k as f64 * bollard_gap;
                    if b > s0 + (s1 - s0) * 0.55 {
                        stations.push(b);
                    }
                }
                for st in stations {
                    let f = station_at(e, st, false);
                    let lat = e.half + offset_back;
                    let x = f.x + f.nx * side * lat;
                    let z = f.z + f.nz * side * lat;
                    if self.roadway.hit(x, z, 0.35)
                        || w.roadway.ramp_hit(x, z, ramp_r)
                        || w.street.streetscape_on_curb_ramp_or_crosswalk_apron_at(x, z, ramp_r)
                        || w.street.buildings.contains(x, z)
                        || !w.street.streetscape_is_walk_surface_at(x, z)
                    {
                        continue;
                    }
                    if props.iter().any(|p| (p.pos[0] - x).hypot(p.pos[2] - z) < 0.85) {
                        continue;
                    }
                    let y = w.ground(x, z);
                    props.push(Prop {
                        model: Model::Bollard,
                        pos: [x, y, z],
                        yaw: f.tx.atan2(f.tz),
                        scale: [1.0, 1.0, 1.0],
                        variant: 0,
                        live: Live::None,
                    });
                }
            }
        }
    }

    pub(crate) fn is_trade_frontage(&self, x: f64, z: f64, reach: f64) -> bool {
        let Some(id) = self.buildings.frontage_at(x, z, reach) else { return false };
        let r = &self.buildings.recs[id as usize];
        r.retail
            || r.shop
            || r.use_.is_some()
            || r.usage.is_some_and(|u| self.js.consts.frontage_trade_usages.iter().any(|x| x == &self.buildings.usages[u as usize]))
    }

    /// (`--wall-meter-model`) Place PG&E electric wall meters (`wallMeter-v1.glb`) strictly along
    /// interior urban service alleys (`highway == "service" | "alley"`, `class_rank == 1`), flush
    /// against solid flanking building corner piers well back from public street sidewalks.
    fn alley_wall_meters(&self, w: &PropsWorld, ei: usize, ids: Option<&SeedIds>, all_items: &[Item], out: &mut Vec<Prop>) {
        const MIN_ALLEY_LEN_M: f64 = 24.0;
        const END_SETBACK_M: f64 = 8.0;
        const PUBLIC_STREET_CLEAR_M: f64 = 8.0;
        const MIN_ALLEY_GAP_M: f64 = 36.0;
        const MIN_WORLD_GAP_M: f64 = 10.0;
        const MIN_PROP_CLEAR_M: f64 = 1.5;
        const METER_CLEAR_LANE_M: f64 = 0.25;
        const MAX_WALL_OFFSET_M: f64 = 3.0;
        const OPPOSITE_WALL_MAX_M: f64 = 8.5;
        const MIN_EDGE_LEN_M: f64 = 3.5;
        const PIER_INSET_M: f64 = 0.28;
        const WALL_STANDOFF_M: f64 = 0.002;
        const SPAWN_CHANCE: f64 = 0.55;

        let e = &w.street.plan.entries[ei];
        if e.class_rank != 1 || !(e.highway == "service" || e.highway == "alley") || e.structure_leg.is_some() || e.length < MIN_ALLEY_LEN_M {
            return;
        }
        let s_lo = e.trim_start + END_SETBACK_M;
        let s_hi = e.length - e.trim_end - END_SETBACK_M;
        if s_hi - s_lo < 4.0 {
            return;
        }

        let seg_id = self.entry_seed(w, ei, ids);
        let mut placed: Vec<(i8, f64, [f64; 2])> = vec![];

        for side in [1.0f64, -1.0] {
            let side_i = if side > 0.0 { 1i8 } else { -1i8 };
            let mut rng = StreetRandom::new(&format!("{}:alley_meter:{}:{}", self.seed, seg_id, int_str(side)));
            let mut station = s_lo + rng.next() * 6.0;
            while station <= s_hi {
                let step = 12.0 + rng.next() * 6.0;
                let pick = rng.next();
                let st_try = station;
                station += step;
                if pick > SPAWN_CHANCE || e.in_yield_span(st_try) {
                    continue;
                }
                let st = station_at(e, st_try, false);
                let nlen = st.nx.hypot(st.nz);
                if !(nlen > 1e-9) {
                    continue;
                }
                let dir = [side * st.nx / nlen, side * st.nz / nlen];
                let max_ray = e.half + MAX_WALL_OFFSET_M;
                let Some(hit) = w.street.buildings.ray_wall([st.x, st.z], dir, max_ray) else { continue };
                if hit.t < e.half + METER_CLEAR_LANE_M || hit.length < MIN_EDGE_LEN_M {
                    continue;
                }
                let face_dot = hit.normal[0] * (-dir[0]) + hit.normal[1] * (-dir[1]);
                if face_dot < 0.80 {
                    continue;
                }
                // Require an enclosed urban alley (flanked by a building across the lane too),
                // rejecting open parking lots, gas stations, and park service drives.
                let opp = [-dir[0], -dir[1]];
                if w.street.buildings.ray_wall([st.x, st.z], opp, e.half + OPPOSITE_WALL_MAX_M).is_none() {
                    continue;
                }

                let u = [(hit.b[0] - hit.a[0]) / hit.length, (hit.b[1] - hit.a[1]) / hit.length];
                let near_s = if hit.s <= hit.length * 0.5 { PIER_INSET_M } else { hit.length - PIER_INSET_M };
                let far_s = hit.length - near_s;

                for s_cand in [near_s, far_s] {
                    let q = [hit.a[0] + u[0] * s_cand, hit.a[1] + u[1] * s_cand];

                    // Skip commercial/glass-storefront trade buildings (indoor utility rooms,
                    // protruding ground-floor curtain-wall pilasters).
                    if self.is_trade_frontage(q[0], q[1], 1.5) {
                        continue;
                    }

                    // Solid building mass behind the full 0.36 m cabinet width and open alley in front.
                    let backed_by_wall = [-0.17, 0.0, 0.17].iter().all(|&du| {
                        w.street.buildings.contains(q[0] + u[0] * du - hit.normal[0] * 0.10, q[1] + u[1] * du - hit.normal[1] * 0.10)
                    });
                    if !backed_by_wall {
                        continue;
                    }
                    let clear_box = [(0.0, 0.04), (0.0, 0.30), (0.0, 0.55), (-0.22, 0.14), (0.22, 0.14)].iter().all(|&(du, dn)| {
                        !w.street.buildings.contains(q[0] + u[0] * du + hit.normal[0] * dn, q[1] + u[1] * du + hit.normal[1] * dn)
                    });
                    if !clear_box {
                        continue;
                    }

                    // Keep strictly away from public streets, sidewalks, and cross-street junctions.
                    if self.roadway.hit_public_street(q[0], q[1], PUBLIC_STREET_CLEAR_M) {
                        continue;
                    }
                    // Never encroach on the alley carriageway or any crossing service lane.
                    if self.roadway.hit(q[0] + hit.normal[0] * 0.14, q[1] + hit.normal[1] * 0.14, 0.08) {
                        continue;
                    }

                    let Some((q_st, _, signed_lat)) = project(e, q[0], q[1]) else { continue };
                    let q_lat = signed_lat * side;
                    if q_st < s_lo || q_st > s_hi || e.in_yield_span(q_st) {
                        continue;
                    }
                    if q_lat < e.half + METER_CLEAR_LANE_M || q_lat > max_ray {
                        continue;
                    }

                    if all_items.iter().any(|other| (q[0] - other.x).hypot(q[1] - other.z) < MIN_PROP_CLEAR_M) {
                        continue;
                    }
                    let too_close = placed.iter().any(|&(ps, pst, pxz)| {
                        (ps == side_i && (q_st - pst).abs() < MIN_ALLEY_GAP_M)
                            || (q[0] - pxz[0]).hypot(q[1] - pxz[1]) < MIN_WORLD_GAP_M
                    });
                    if too_close {
                        continue;
                    }

                    // Ground at wall must match alley grade (reject retaining walls / sudden drops).
                    let y_wall = w.ground(q[0] + hit.normal[0] * 0.05, q[1] + hit.normal[1] * 0.05);
                    let st_q = station_at(e, q_st, false);
                    let y_alley = w.ground(st_q.x, st_q.z);
                    if (y_wall - y_alley).abs() > 0.35 {
                        continue;
                    }

                    // Local +Z faces into wall (-normal); local -Z faces outward into alley (+normal).
                    let yaw = (-hit.normal[0]).atan2(-hit.normal[1]);
                    let pos = [q[0] + hit.normal[0] * WALL_STANDOFF_M, y_wall, q[1] + hit.normal[1] * WALL_STANDOFF_M];
                    placed.push((side_i, q_st, [pos[0], pos[2]]));
                    out.push(Prop {
                        model: Model::WallMeter,
                        pos,
                        yaw,
                        scale: [1.0, 1.0, 1.0],
                        variant: crate::wall_meter::VARIANT_SURFACE,
                        live: Live::None,
                    });
                    break;
                }
            }
        }
    }

    /// (`--wall-meter-model`) Realistic San Francisco residential electric meter positions:
    /// 1. Detached/semi-detached homes with an open side passage/driveway: surface-mounted PG&E
    ///    meter (`VARIANT_SURFACE`, `wallMeter-v1.glb`) tucked 1.75..2.40 m back on the exposed
    ///    perpendicular side wall (off the sidewalk; skipped when `--facade-clutter` is active so
    ///    `eo-kit` owns side-wall meters without duplicating them).
    /// 2. Zero-lot-line attached rowhouses touching a neighbour wall-to-wall: flush recessed
    ///    stucco metal cabinet door (`VARIANT_RECESSED`, `wallMeterRecessed-v1.glb`, only 23 mm
    ///    proud) seated cleanly on the solid party-wall front pier clear of corner downspouts.
    fn residential_wall_meters(&self, w: &PropsWorld, ei: usize, ids: Option<&SeedIds>, all_items: &[Item], out: &mut Vec<Prop>) {
        const END_SETBACK_M: f64 = 6.0;
        const MIN_FRONT_LEN_M: f64 = 4.2;
        const MIN_RECESSED_FRONT_LEN_M: f64 = 6.0;
        const MIN_SIDE_LEN_M: f64 = 4.5;
        const SIDE_SETBACK_MIN_M: f64 = 1.75;
        const SIDE_SETBACK_SPAN_M: f64 = 0.65;
        // Center of the 0.24 m wide flush recessed stucco cabinet at 0.145 m from the party-wall
        // corner spans 0.025..0.265 m, staying strictly inside every 0.28-0.50 m solid end pier.
        const RECESSED_PIER_INSET_M: f64 = 0.145;
        const MIN_SIDE_BLOCK_GAP_M: f64 = 38.0;
        const MIN_RECESSED_BLOCK_GAP_M: f64 = 44.0;
        const MIN_WORLD_GAP_M: f64 = 11.0;
        const MIN_PROP_CLEAR_M: f64 = 1.5;
        const WALL_STANDOFF_M: f64 = 0.002;
        const SIDE_SPAWN_CHANCE: f64 = 0.50;
        const RECESSED_SPAWN_CHANCE: f64 = 0.35;

        let e = &w.street.plan.entries[ei];
        if e.class_rank != 3 || e.highway != "residential" || e.structure_leg.is_some() {
            return;
        }
        let s_lo = e.trim_start + END_SETBACK_M;
        let s_hi = e.length - e.trim_end - END_SETBACK_M;
        if s_hi - s_lo < 6.0 {
            return;
        }

        let seg_id = self.entry_seed(w, ei, ids);
        let ramp_clear = self.js.options.kerb_ramp_clear_m;
        let mut visited_buildings: HashSet<u32> = HashSet::new();
        let mut placed: Vec<(i8, f64, [f64; 2], u16)> = vec![];

        for side in [1.0f64, -1.0] {
            let Some(band) = w.band(e, side, self.js.options.through_route) else { continue };
            let side_i = if side > 0.0 { 1i8 } else { -1i8 };
            let ramps = &segment_kerb_ramps(e, &w.street.o)[if side > 0.0 { 0 } else { 1 }];
            let mut rng = StreetRandom::new(&format!("{}:res_meter:{}:{}", self.seed, seg_id, int_str(side)));
            let mut station = s_lo + rng.next() * 7.0;

            while station <= s_hi {
                let st_try = station;
                station += 14.0 + rng.next() * 8.0;
                let side_roll = rng.next();
                let rec_roll = rng.next();
                let corner_flip = rng.next() < 0.5;
                let side_setback = SIDE_SETBACK_MIN_M + rng.next() * SIDE_SETBACK_SPAN_M;

                if e.in_yield_span(st_try) {
                    continue;
                }
                let st = station_at(e, st_try, false);
                let nlen = st.nx.hypot(st.nz);
                if !(nlen > 1e-9) {
                    continue;
                }
                let dir = [side * st.nx / nlen, side * st.nz / nlen];
                let kerb = [st.x + dir[0] * band.inner, st.z + dir[1] * band.inner];
                let max_ray = (band.outer - band.inner) + 3.0;
                let Some(hit) = w.street.buildings.ray_wall(kerb, dir, max_ray) else { continue };
                if hit.length < MIN_FRONT_LEN_M {
                    continue;
                }
                let face_dot = hit.normal[0] * (-dir[0]) + hit.normal[1] * (-dir[1]);
                if face_dot < 0.80 {
                    continue;
                }
                if !visited_buildings.insert(hit.building) {
                    continue;
                }
                if self.is_trade_frontage(hit.point[0], hit.point[1], 2.0) {
                    continue;
                }

                let ring = &w.street.buildings.rings[hit.building as usize];
                let n = ring.len();
                if n < 3 {
                    continue;
                }
                let front_u = [(hit.b[0] - hit.a[0]) / hit.length, (hit.b[1] - hit.a[1]) / hit.length];
                // Adjacent edges meeting front_hit.a (prev) and front_hit.b (next).
                let corners = if corner_flip {
                    [(hit.a, ring[(hit.edge + n - 1) % n], true), (hit.b, ring[(hit.edge + 2) % n], false)]
                } else {
                    [(hit.b, ring[(hit.edge + 2) % n], false), (hit.a, ring[(hit.edge + n - 1) % n], true)]
                };

                let mut placed_here = false;

                // 1) Try tucked-back exposed side wall first (surface PG&E meter, Medium/default).
                if !self.wall_meter_facade_clutter && side_roll <= SIDE_SPAWN_CHANCE {
                    for &(corner, far, _is_a) in &corners {
                        let se = [far[0] - corner[0], far[1] - corner[1]];
                        let slen = se[0].hypot(se[1]);
                        if slen < MIN_SIDE_LEN_M || slen < side_setback + 0.6 {
                            continue;
                        }
                        let sdir = [se[0] / slen, se[1] / slen];
                        // Side wall must run nearly perpendicularly back away from the street.
                        let back_dot = sdir[0] * (-hit.normal[0]) + sdir[1] * (-hit.normal[1]);
                        let perp_dot = (sdir[0] * front_u[0] + sdir[1] * front_u[1]).abs();
                        if back_dot < 0.72 || perp_dot > 0.30 {
                            continue;
                        }

                        // Compute outward normal of this side wall (verified outside `ring`).
                        let q = [corner[0] + sdir[0] * side_setback, corner[1] + sdir[1] * side_setback];
                        let mut side_n = [sdir[1], -sdir[0]];
                        if eo_street::point_in_ring(q[0] + side_n[0] * 0.06, q[1] + side_n[1] * 0.06, ring) {
                            side_n = [-side_n[0], -side_n[1]];
                        }
                        if eo_street::point_in_ring(q[0] + side_n[0] * 0.06, q[1] + side_n[1] * 0.06, ring) {
                            continue;
                        }

                        // Solid building mass behind the cabinet width on THIS ring.
                        let backed = [-0.18, 0.0, 0.18].iter().all(|&du| {
                            eo_street::point_in_ring(
                                q[0] + sdir[0] * du - side_n[0] * 0.12,
                                q[1] + sdir[1] * du - side_n[1] * 0.12,
                                ring,
                            )
                        });
                        if !backed {
                            continue;
                        }
                        // PG&E Greenbook working clearance (>= 1.0 m open passage in front of meter).
                        let clear_passage = [(0.0, 0.05), (0.0, 0.35), (0.0, 0.70), (0.0, 1.00), (-0.26, 0.25), (0.26, 0.25)].iter().all(|&(du, dn)| {
                            !w.street.buildings.contains(q[0] + sdir[0] * du + side_n[0] * dn, q[1] + sdir[1] * du + side_n[1] * dn)
                        });
                        if !clear_passage {
                            continue;
                        }

                        // Keep strictly off corner-lot cross-streets and public roadways.
                        if self.roadway.hit(q[0], q[1], 2.2)
                            || self.roadway.hit_other_public_street(ei, q[0], q[1], 4.5)
                            || self.roadway.hit_other_public_street(ei, q[0] + side_n[0] * 4.5, q[1] + side_n[1] * 4.5, 4.0)
                        {
                            continue;
                        }
                        let Some((q_st, _, signed_lat)) = project(e, q[0], q[1]) else { continue };
                        let q_lat = signed_lat * side;
                        if q_st < s_lo || q_st > s_hi || q_lat < band.outer + 1.1 {
                            continue;
                        }
                        if all_items.iter().any(|other| (q[0] - other.x).hypot(q[1] - other.z) < MIN_PROP_CLEAR_M) {
                            continue;
                        }
                        let too_close = placed.iter().any(|&(ps, pst, pxz, _)| {
                            (ps == side_i && (q_st - pst).abs() < MIN_SIDE_BLOCK_GAP_M)
                                || (q[0] - pxz[0]).hypot(q[1] - pxz[1]) < MIN_WORLD_GAP_M
                        });
                        if too_close {
                            continue;
                        }

                        let y_wall = w.ground(q[0] + side_n[0] * 0.08, q[1] + side_n[1] * 0.08);
                        let st_q = station_at(e, q_st, false);
                        let nq = st_q.nx.hypot(st_q.nz).max(1e-9);
                        let y_walk = w.ground(
                            st_q.x + (side * st_q.nx / nq) * (band.inner + 0.5),
                            st_q.z + (side * st_q.nx / nq) * (band.inner + 0.5),
                        );
                        if (y_wall - y_walk).abs() > 0.45 {
                            continue;
                        }

                        let yaw = (-side_n[0]).atan2(-side_n[1]);
                        let pos = [q[0] + side_n[0] * WALL_STANDOFF_M, y_wall, q[1] + side_n[1] * WALL_STANDOFF_M];
                        placed.push((side_i, q_st, [pos[0], pos[2]], crate::wall_meter::VARIANT_SURFACE));
                        out.push(Prop {
                            model: Model::WallMeter,
                            pos,
                            yaw,
                            scale: [1.0, 1.0, 1.0],
                            variant: crate::wall_meter::VARIANT_SURFACE,
                            live: Live::None,
                        });
                        placed_here = true;
                        break;
                    }
                }

                if placed_here {
                    continue;
                }

                // 2) Attached zero-lot-line 1-2 storey rowhouse front: flush recessed stucco cabinet door
                //    (only 22 mm proud) on a verified coplanar party-wall corner pier.
                //    Taller 3+ storey apartment blocks (> 8.5 m) use indoor meter rooms (and carry corner
                //    downspouts under --facade-clutter).
                const MAX_RECESSED_BUILDING_H_M: f32 = 8.5;
                let low_rise_rowhouse = self.building_heights.get(hit.building as usize).is_none_or(|&h| h <= MAX_RECESSED_BUILDING_H_M);
                if rec_roll <= RECESSED_SPAWN_CHANCE
                    && low_rise_rowhouse
                    && hit.length >= MIN_RECESSED_FRONT_LEN_M
                    && hit.t >= w.std.throughway_min + 0.10
                    && hit.t <= (band.outer - band.inner) + 1.4
                {
                    for &(corner, _far, is_a) in &corners {
                        // Outward along front_hit past `corner` toward the adjacent lot line.
                        let away_u = if is_a { [-front_u[0], -front_u[1]] } else { front_u };
                        let into_u = [-away_u[0], -away_u[1]];
                        // Verify this corner is a flush, coplanar attached party wall touching a
                        // neighbour building (rejecting stepped/recessed front jogs).
                        let touches_neighbour = [0.20, 0.50, 0.80].iter().any(|&du| {
                            let px = corner[0] + away_u[0] * du - hit.normal[0] * 0.40;
                            let pz = corner[1] + away_u[1] * du - hit.normal[1] * 0.40;
                            w.street.buildings.at(px, pz).is_some_and(|other| other != hit.building)
                        });
                        let neighbour_projects = w.street.buildings.contains(
                            corner[0] + away_u[0] * 0.35 + hit.normal[0] * 0.25,
                            corner[1] + away_u[1] * 0.35 + hit.normal[1] * 0.25,
                        );
                        if !touches_neighbour || neighbour_projects {
                            continue;
                        }

                        let q = [corner[0] + into_u[0] * RECESSED_PIER_INSET_M, corner[1] + into_u[1] * RECESSED_PIER_INSET_M];
                        if self.is_trade_frontage(q[0], q[1], 1.5) {
                            continue;
                        }
                        let backed = [-0.11, 0.0, 0.11].iter().all(|&du| {
                            eo_street::point_in_ring(
                                q[0] + front_u[0] * du - hit.normal[0] * 0.12,
                                q[1] + front_u[1] * du - hit.normal[1] * 0.12,
                                ring,
                            )
                        });
                        if !backed {
                            continue;
                        }
                        let clear_front = [(0.0, 0.04), (0.0, 0.40), (-0.22, 0.10), (0.22, 0.10)].iter().all(|&(du, dn)| {
                            !w.street.buildings.contains(q[0] + front_u[0] * du + hit.normal[0] * dn, q[1] + front_u[1] * du + hit.normal[1] * dn)
                        });
                        if !clear_front {
                            continue;
                        }
                        if self.roadway.hit(q[0] + hit.normal[0] * 0.10, q[1] + hit.normal[1] * 0.10, 0.40) {
                            continue;
                        }

                        let Some((q_st, _, signed_lat)) = project(e, q[0], q[1]) else { continue };
                        let q_lat = signed_lat * side;
                        if q_st < s_lo || q_st > s_hi || q_lat < band.inner + w.std.throughway_min + 0.10 || q_lat > band.outer + 1.4 {
                            continue;
                        }
                        if self.in_driveway(w, ei, side, q_st, 0.9) {
                            continue;
                        }
                        let in_ramp = ramps.iter().any(|rw| {
                            let lo = (if rw.flare_lo.is_finite() { rw.flare_lo.min(rw.lo) } else { rw.lo }) - ramp_clear;
                            let hi = (if rw.flare_hi.is_finite() { rw.flare_hi.max(rw.hi) } else { rw.hi }) + ramp_clear;
                            q_st > lo && q_st < hi
                        });
                        if in_ramp {
                            continue;
                        }
                        if all_items.iter().any(|other| (q[0] - other.x).hypot(q[1] - other.z) < MIN_PROP_CLEAR_M) {
                            continue;
                        }
                        let too_close = placed.iter().any(|&(ps, pst, pxz, _)| {
                            (ps == side_i && (q_st - pst).abs() < MIN_RECESSED_BLOCK_GAP_M)
                                || (q[0] - pxz[0]).hypot(q[1] - pxz[1]) < MIN_WORLD_GAP_M
                        });
                        if too_close {
                            continue;
                        }

                        let y_wall = w.ground(q[0] + hit.normal[0] * 0.05, q[1] + hit.normal[1] * 0.05);
                        let st_q = station_at(e, q_st, false);
                        let nq = st_q.nx.hypot(st_q.nz).max(1e-9);
                        let y_walk = w.ground(
                            st_q.x + (side * st_q.nx / nq) * (band.inner + 0.5),
                            st_q.z + (side * st_q.nx / nq) * (band.inner + 0.5),
                        );
                        if (y_wall - y_walk).abs() > 0.30 {
                            continue;
                        }

                        let yaw = (-hit.normal[0]).atan2(-hit.normal[1]);
                        let pos = [q[0] + hit.normal[0] * WALL_STANDOFF_M, y_wall, q[1] + hit.normal[1] * WALL_STANDOFF_M];
                        placed.push((side_i, q_st, [pos[0], pos[2]], crate::wall_meter::VARIANT_RECESSED));
                        out.push(Prop {
                            model: Model::WallMeter,
                            pos,
                            yaw,
                            scale: [1.0, 1.0, 1.0],
                            variant: crate::wall_meter::VARIANT_RECESSED,
                            live: Live::None,
                        });
                        break;
                    }
                }
            }
        }
    }

    /// The district lights' median spacing on one ribbon (`placeStreetLights`: by the
    /// street's class), or None where the walk stands no lamps (a distribution way,
    /// whose timber poles carry the cobra heads, or a class with no measured spacing).
    pub fn lamp_spacing(&self, w: &PropsWorld, ei: usize) -> Option<f64> {
        let seg = w.segment_of(&w.street.plan.entries[ei]);
        if Furniture::way_id(seg.street_id.as_deref()).is_some_and(|id| self.dist_ways.contains(&id)) {
            return None;
        }
        let hw = seg.highway.as_str();
        let cls = if hw.starts_with("primary") || hw.starts_with("trunk") {
            "primary"
        } else if hw.starts_with("secondary") {
            "secondary"
        } else if hw.starts_with("tertiary") {
            "tertiary"
        } else {
            "residential"
        };
        self.js.street_lights.spacing.get(cls).and_then(|v| v["medianM"].as_f64()).filter(|v| *v != 0.0)
    }

    /// A district street light (`lampCobra`, `lampBanner`, `lampHistoric`).
    pub fn is_street_light(&self, k: u16) -> bool {
        matches!(self.kind_id(k), "lampCobra" | "lampBanner" | "lampHistoric")
    }

    /// One lamp item stood at `to` instead (a lamp standard that is also a trolley
    /// support pole, `overhead::Overhead::lamp_moves`): its prop and its light.
    pub fn moved_lamp(&self, it: &Item, to: [f64; 3]) -> Option<(Prop, Option<LampLight>)> {
        let model = self.model_of(it.kind)?;
        let mut m = it.clone();
        (m.x, m.y, m.z) = (to[0], to[1], to[2]);
        let prop = Prop { model, pos: to, yaw: m.rotation, scale: [m.scale as f32, m.height_scale as f32, m.scale as f32], variant: m.variant as u16, live: Live::None };
        Some((prop, self.lamp_light(&m, model)))
    }

    /// `districtLightFixtures` + `streetLampHead` + `lampPoolOptics` for a district light.
    fn lamp_light(&self, it: &Item, model: Model) -> Option<LampLight> {
        let id = self.kind_id(it.kind);
        if !matches!(id, "lampCobra" | "lampBanner" | "lampHistoric") {
            return None;
        }
        let historic = id == "lampHistoric";
        let heads = &self.js.consts.lamp_head;
        // A historic post has no optics override and is not `arterial`: the column head, no arm.
        let spec = if historic { heads["column"] } else { heads["district"] };
        let toward = [-it.rotation.sin(), -it.rotation.cos()];
        let reach = if historic { 0.0 } else { spec.reach_m };
        let head = [it.x + toward[0] * reach, it.y + spec.height_m, it.z + toward[1] * reach];
        Some(self.luminaire(head, [it.x, it.y, it.z], spec.height_m, model))
    }

    /// A street luminaire's light (`LAMP_PRACTICALS` with `lampPoolOptics`):
    /// its head at `head`, `h` metres over the surface it lights, on the
    /// post whose foot is `base`. The district lights' own, and the deck
    /// luminaires' (`clearance`, stage A6).
    pub fn luminaire(&self, head: [f64; 3], base: [f64; 3], h: f64, model: Model) -> LampLight {
        let p = &self.js.consts.lamp_practicals;
        let (lift, angle, penumbra, gain) = if !(h > 1.0) {
            (0.0, p.angle, p.penumbra, 1.0)
        } else {
            let lift = p.source_lift_m_h * h;
            let big = h + lift;
            let outer = (p.pool_outer_m_h * h / big).atan();
            let inner = (p.pool_inner_m_h * h / big).atan();
            (lift, outer, 1.0 - inner / outer, (big / h).powi(2))
        };
        LampLight {
            pos: head,
            base,
            colour_linear: self.lamp_colour,
            intensity: (p.intensity * gain) as f32,
            range_m: (p.distance + lift) as f32,
            decay: p.decay as f32,
            angle: angle as f32,
            penumbra: penumbra as f32,
            source_lift_m: lift as f32,
            kind: model,
        }
    }
}

/// `treeSurveyCovers(segment)`.
fn tree_covers(w: &PropsWorld, e: &Entry) -> bool {
    let seg = w.segment_of(e);
    if !seg.street_id.as_deref().unwrap_or("").starts_with("sf-street-") {
        return false;
    }
    let b = w.js.trees.bounds;
    e.points.iter().all(|q| q[0] >= b.min_x && q[0] <= b.max_x && q[1] >= b.min_z && q[1] <= b.max_z)
}

/// `surveyCovers(segment, bounds)`.
fn survey_covers(street_id: Option<&str>, e: &Entry, b: data::XzBounds) -> bool {
    if !street_id.unwrap_or("").starts_with("sf-street-") {
        return false;
    }
    e.points.iter().all(|q| q[0] >= b.min_x && q[0] <= b.max_x && q[1] >= b.min_z && q[1] <= b.max_z)
}

/// An end with a junction trim shorter than this is a joint between two pieces of one
/// street (or where a link leaves it): the footway runs on through it (`tree_span`).
const TREE_JOINT_TRIM_M: f64 = 0.05;

/// The stations a list tree may stand at on ribbon `e`: the walk's span
/// (`trim + 1.2 m` at each end); with `--tree-keep` the 1.2 m pad only at an end
/// trimmed for a junction (`set_tree_keep`).
fn tree_span(e: &Entry, keep: bool) -> (f64, f64) {
    let pad = |trim: f64| if keep && trim < TREE_JOINT_TRIM_M { 0.0 } else { TREE_END_PAD_M };
    (e.trim_start + pad(e.trim_start), e.length - e.trim_end - pad(e.trim_end))
}

/// The walk's end pad (`trim + 1.2`).
const TREE_END_PAD_M: f64 = 1.2;

/// (`--tree-keep`) Whether a point projected onto a ribbon (`project`: distance, lateral) lies
/// past its end by more than the end pad: with no pad at an untrimmed end, a projection clamped
/// to the end would otherwise take a point far beyond it.
fn past_end(distance: f64, lateral: f64) -> bool {
    (distance * distance - lateral * lateral).max(0.0).sqrt() > TREE_END_PAD_M
}

/// `classBand(classRank)`.
fn class_band(rank: i32) -> usize {
    if rank <= 2 {
        0
    } else if rank == 3 {
        1
    } else if rank == 4 {
        2
    } else {
        3
    }
}

// ---------------------------------------------------------------------------
// the walk
// ---------------------------------------------------------------------------

/// One side of one ribbon as the walk sees it.
struct SideCtx {
    ei: usize,
    seg_id: String,
    side: f64,
    band: Band,
    s0: f64,
    s1: f64,
    /// The stations a list tree may take (`tree_span`): `s0`, `s1` unless `--tree-keep`.
    tree_s0: f64,
    tree_s1: f64,
    /// The drawn kerb ramp windows of this side.
    ramps: Vec<RampWin>,
    /// Only a tree using extra paving needs the signal plan. Reuse it through
    /// the walk's seat attempts, including when a junction is in another tile.
    signal_faces: std::cell::OnceCell<Vec<Prop>>,
}

impl SideCtx {
    fn covers_signal(&self, w: &PropsWorld, shifts: &[f64], foot: [f64; 3], radius: f64, height: f64) -> bool {
        let faces = self.signal_faces.get_or_init(|| {
            let e = &w.street.plan.entries[self.ei];
            [e.approach_start, e.approach_end].into_iter().flatten()
                .filter(|&(ni, _)| w.street.plan.nodes[ni].signalised())
                .flat_map(|(ni, _)| w.signal_node_props(ni))
                .filter(|p| p.model == Model::SignalHead)
                .collect()
        });
        if faces.is_empty() {
            return false;
        }
        let half = w.js.num("signalHardware", "headHalfHeightM");
        // Sweep the face toward the approaching traffic by the walk's
        // permitted shift. Moving the tree along that line clears the
        // housing but leaves the crown directly in front of the lenses.
        let travel = shifts.iter().map(|s| s.abs()).fold(0.0, f64::max);
        faces.iter().any(|face| covers_face(face, half, travel, foot, radius, height))
    }
}

fn covers_face(face: &Prop, half: f64, travel: f64, [x, y, z]: [f64; 3], radius: f64, height: f64) -> bool {
    let [hx, hy, hz] = face.pos;
    if hy + half < y || hy - half > y + height {
        return false;
    }
    let (fx, fz) = face.yaw.sin_cos();
    let (dx, dz) = (x - hx, z - hz);
    let along = (dx * fx + dz * fz).clamp(0.0, travel);
    (dx - along * fx).hypot(dz - along * fz) <= radius + crate::signals::head_half_width(half)
}

#[test]
fn signal_clearance_follows_the_face_and_its_elevation() {
    for yaw in [0.0, std::f64::consts::FRAC_PI_2, -1.2] {
        let face = Prop { model: Model::SignalHead, pos: [4.0, 8.0, -1.0], yaw, scale: [1.0; 3], variant: 0, live: Live::None };
        let (fx, fz) = yaw.sin_cos();
        let blocks = |ahead: f64, across: f64, y: f64| {
            let foot = [4.0 + fx * ahead + fz * across, y, -1.0 + fz * ahead - fx * across];
            covers_face(&face, 0.5, 2.0, foot, 0.6, 4.0)
        };
        assert!(blocks(0.0, 0.0, 5.0));
        assert!(blocks(1.5, 0.2, 5.0));
        assert!(!blocks(-1.5, 0.2, 5.0));
        assert!(!blocks(1.5, 1.5, 5.0));
        assert!(!blocks(4.0, 0.0, 5.0));
        assert!(!blocks(1.5, 0.0, 2.0));
        assert!(!blocks(1.5, 0.0, 9.0));
    }
}

#[derive(Default, Clone)]
struct TreeSpec {
    variant: Option<usize>,
    form: Option<String>,
    leaf: Option<String>,
    crown_m: Option<f64>,
    height_m: Option<f64>,
    /// (`--tree-sizes`) the crown and height are the DBH allometry's (`TREE_SIZED_SCALE`).
    sized: bool,
    /// A list tree (`tree_spec`): the survey stands it here (`--tree-walk-room`).
    listed: bool,
}

struct Spec<'k> {
    station: f64,
    kind: usize,
    /// `treeFit.kind`, when the alley fit replaces the kind's footprint.
    fit: Option<&'k KindSpec>,
    forced: bool,
    node: Option<u32>,
    tree: Option<TreeSpec>,
}

struct Walk<'a> {
    w: &'a PropsWorld,
    f: &'a Furniture,
    ids: Option<&'a SeedIds>,
    /// The ribbon (or node) this walk plans.
    owner: u32,
    occ: Occupancy,
    items: Vec<Item>,
    last_rejection: &'static str,
    /// Points this walk has placed (`surveyedClaimed`, per walk).
    claimed: HashSet<(Layer, u32)>,
    /// The list trees this walk was offered (census).
    tree_fates: Vec<TreeFate>,
    /// The phase placing now (`Item::phase`).
    phase: Phase,
}

impl<'a> Walk<'a> {
    fn new(w: &'a PropsWorld, f: &'a Furniture, ids: Option<&'a SeedIds>, owner: u32) -> Self {
        Walk { w, f, ids, owner, occ: Occupancy::default(), items: vec![], last_rejection: "", claimed: HashSet::new(), tree_fates: vec![], phase: Phase::Walk }
    }

    fn reject(&mut self, why: &'static str) {
        self.last_rejection = why;
    }

    fn side_ctx(&self, ei: usize, side: f64) -> Option<SideCtx> {
        let e = &self.w.street.plan.entries[ei];
        let band = self.w.band(e, side, self.f.js.options.through_route)?;
        let ramps = segment_kerb_ramps(e, &self.w.street.o);
        let (tree_s0, tree_s1) = tree_span(e, self.f.tree_keep);
        Some(SideCtx {
            ei,
            seg_id: self.f.entry_seed(self.w, ei, self.ids),
            side,
            band,
            s0: e.trim_start + 1.2,
            s1: e.length - e.trim_end - 1.2,
            tree_s0,
            tree_s1,
            ramps: ramps[if side > 0.0 { 0 } else { 1 }].clone(),
            signal_faces: Default::default(),
        })
    }

    fn ramp_span(&self, win: &RampWin) -> (f64, f64) {
        let clear = self.f.js.options.kerb_ramp_clear_m;
        let lo = (if win.flare_lo.is_finite() { win.flare_lo.min(win.lo) } else { win.lo }) - clear;
        let hi = (if win.flare_hi.is_finite() { win.flare_hi.max(win.hi) } else { win.hi }) + clear;
        (lo, hi)
    }

    /// `kerbRampBlocker(...)(s)`.
    fn ramp_blocked(&self, sc: &SideCtx, s: f64) -> bool {
        sc.ramps.iter().any(|w| {
            let (lo, hi) = self.ramp_span(w);
            s > lo && s < hi
        })
    }

    /// `kerbRampReservedMetres`.
    fn ramp_reserved(&self, sc: &SideCtx, from: f64, to: f64) -> f64 {
        if sc.ramps.is_empty() || !(to > from) {
            return 0.0;
        }
        let mut spent = 0.0;
        for w in &sc.ramps {
            let (lo, hi) = self.ramp_span(w);
            spent += (hi.min(to) - lo.max(from)).max(0.0);
        }
        spent.min(to - from)
    }

    /// `pastKerbRamp(state, segment, side, s, limit, dir)`.
    fn past_ramp(&self, sc: &SideCtx, s: f64, limit: f64, dir: f64) -> Option<f64> {
        if sc.ramps.is_empty() {
            return Some(s);
        }
        let mut out = s;
        let mut i = 0;
        while i < sc.ramps.len() + 1 && self.ramp_blocked(sc, out) {
            let mut next = out;
            for w in &sc.ramps {
                let (lo, hi) = self.ramp_span(w);
                if !(out > lo && out < hi) {
                    continue;
                }
                next = if dir >= 0.0 { next.max(hi + 0.02) } else { next.min(lo - 0.02) };
            }
            if next == out {
                break;
            }
            out = next;
            i += 1;
        }
        if self.ramp_blocked(sc, out) {
            return None;
        }
        if dir >= 0.0 { (out <= limit).then_some(out) } else { (out >= limit).then_some(out) }
    }

    /// `lateralFor(kind, band, throughRoute)`: (lateral, limit).
    fn lateral_for(&self, kind: &KindSpec, band: &Band) -> (f64, f64) {
        let through = kind.through.unwrap_or(self.f.js.options.through_route);
        let limit = band.outer - through;
        match kind.zone {
            Zone::Building => (band.outer + kind.reach.unwrap_or(self.f.js.options.wall_reach) - kind.depth, band.outer),
            Zone::Mid => {
                let wanted = band.inner + (kind.depth + 0.1).max(band.usable * 0.5);
                (wanted.min(limit - kind.depth), limit)
            }
            Zone::Curb => (band.inner + kind.depth + 0.06, limit),
        }
    }

    /// `itemOnRoadway(state, kind, x, z, ox, oz)`.
    fn on_roadway(&self, kind: &KindSpec, x: f64, z: f64, ox: f64, oz: f64) -> bool {
        let depth = kind.depth.max(0.18) + 0.06;
        let half = (kind.radius - kind.depth).max(0.0);
        let (ax, az) = (-oz, ox);
        let ts: &[f64] = if half > 0.05 { &[-half, 0.0, half] } else { &[0.0] };
        ts.iter().any(|&t| {
            let (qx, qz) = (x + ax * t, z + az * t);
            self.f.roadway.hit(qx, qz, depth)
                || self.w.street.streetscape_in_switchback_roadway_at(qx, qz, depth)
                || self.w.street.streetscape_in_switchback_terrace_at(qx, qz, 0.25)
        })
    }

    /// `placeItem(state, spec)`.
    fn place(&mut self, sc: &SideCtx, spec: Spec) -> Option<usize> {
        match self.seat(sc, spec, true) {
            Ok((item, occ_r)) => {
                self.occ.add(item.x, item.z, occ_r);
                self.items.push(item);
                Some(self.items.len() - 1)
            }
            Err(why) => {
                self.reject(why);
                None
            }
        }
    }

    /// `placeItem`'s seat and tests: the item and its occupancy radius, or the refusal. With
    /// `occ` false the walk's occupancy is not asked (`--tree-keep`'s owner test).
    fn seat(&self, sc: &SideCtx, spec: Spec, occ: bool) -> Result<(Item, f64), &'static str> {
        let f = self.f;
        let w = self.w;
        let e = &w.street.plan.entries[sc.ei];
        let kind_id = f.kinds[spec.kind].id.as_str();
        let kind: &KindSpec = spec.fit.unwrap_or(&f.kinds[spec.kind]);
        let side = sc.side;
        let station = spec.station;
        if kind.zone != Zone::Building && self.ramp_blocked(sc, station) {
            return Err("in-kerb-ramp");
        }
        if kind.zone != Zone::Building && station_in_yield_span(e, side, station, 0.0) {
            return Err("in-yield-span");
        }
        // (`--tree-keep`) a trunk off driveways and alley mouths.
        if f.tree_keep && matches!(kind_id, "tree" | "palm") && f.in_driveway(w, sc.ei, side, station, kind.radius) {
            return Err("in-driveway");
        }
        // (`--street-dress`) nothing on the walk stands in a garage's kerb cut (off: as before).
        if kind.zone != Zone::Building && crate::street_dress::in_garage_cut(w, sc.ei, side, station, kind.radius) {
            return Err("in-garage-cut");
        }
        // (`--street-tapers`) keep curb/sidewalk items behind the actual tapered kerb line.
        let half_here = w.street.half_at(sc.ei, station);
        let band = if (half_here - e.half).abs() > 1e-6 {
            let inner = half_here + w.street.o.curb_top_width;
            let outer = sc.band.outer;
            let usable = outer - inner;
            if !(usable > 0.25) {
                return Err("inside-curb");
            }
            let clear = usable.min(sc.band.clear);
            Band { side: sc.band.side, walk: outer - half_here, inner, outer, usable, clear }
        } else {
            sc.band
        };
        let wall_reach = f.js.options.wall_reach;
        let reach_kind = KindSpec { reach: Some(wall_reach), ..kind.clone() };
        let (lateral, mut limit) = self.lateral_for(&reach_kind, &band);
        let mut used_walk_room = false;
        if lateral - kind.depth < band.inner - 0.05 {
            return Err("inside-curb");
        }
        if kind.zone != Zone::Building {
            if lateral + kind.depth > band.outer + 0.05 {
                return Err("past-property-line");
            }
            if lateral + kind.depth > limit + 1e-6 {
                // (`--tree-walk-room`) a list tree's through route runs on over the footway the
                // street draws behind the band, as far as SF's minimum sidewalk for a street tree
                // (and the 0.30 m the seat may still nudge out): see `set_tree_walk_room`.
                let short = lateral + kind.depth - limit;
                let standard = w.std.tree_basin[0][0] - band.walk;
                let listed = f.tree_walk_room && matches!(kind_id, "tree" | "palm") && spec.tree.as_ref().is_some_and(|t| t.listed);
                if !listed || short > standard + 1e-6 {
                    return Err("blocks-through-route");
                }
                let room = f.drawn_walk_behind(w, sc.ei, side, station, kind.radius, band.outer, standard.min(short + 0.30));
                if room + 1e-6 < short {
                    return Err("blocks-through-route");
                }
                limit += room;
                used_walk_room = true;
            }
        }
        let st = station_at(e, station, false);
        let (nx, nz) = (st.nx * st.miter, st.nz * st.miter);
        let mut placed_lateral = lateral;
        if kind.zone == Zone::Building {
            let floor = band.inner + kind.depth + 0.05;
            let ceiling = band.outer + wall_reach;
            let mut snapped = None;
            let mut probe = lateral.min(ceiling);
            while probe >= floor {
                let (px, pz) = (st.x + nx * side * probe, st.z + nz * side * probe);
                let gap = f.buildings.distance_within(px, pz, 0.55);
                if gap > 0.02 && gap <= 0.55 {
                    snapped = Some(probe);
                    break;
                }
                if gap > 0.55 {
                    break;
                }
                probe -= 0.12;
            }
            let Some(s) = snapped else {
                return Err("no-facade");
            };
            placed_lateral = s;
            if let Some(off) = kind.wall_stand_off {
                let gap_now = f.buildings.distance_within(st.x + nx * side * placed_lateral, st.z + nz * side * placed_lateral, off);
                placed_lateral -= (off - gap_now).max(0.0) / nx.hypot(nz).max(1.0);
                if placed_lateral - kind.depth < band.inner + 0.3 {
                    return Err("stand-off-too-narrow");
                }
            }
        }
        let mut x = st.x + nx * side * placed_lateral;
        let mut z = st.z + nz * side * placed_lateral;
        let occ_r = kind.exclusive.unwrap_or(kind.radius);
        if occ && self.occ.hit(x, z, occ_r) {
            return Err("overlap");
        }
        let mut rng = StreetRandom::new(&format!("{}:item:{}:{}:{}:{}", f.seed, sc.seg_id, int_str(side), int_str(js_round(station * 100.0)), kind_id));
        let facing = (side * nx).atan2(side * nz);
        let spin = match kind_id {
            "tree" | "hydrant" | "bollard" | "wasteBin" => (rng.next() - 0.5) * std::f64::consts::PI,
            "barricade" | "sandwichBoard" => (rng.next() - 0.5) * 0.5,
            _ => (rng.next() - 0.5) * 0.06,
        };
        let rotation = facing + spin;
        if self.on_roadway(kind, x, z, rotation.sin(), rotation.cos()) {
            return Err("on-carriageway");
        }
        let clearance = if kind.zone == Zone::Building { 0.02 } else { 0.15 };
        if f.buildings.distance_within(x, z, clearance) <= clearance {
            return Err("inside-building");
        }
        // Not in the JS: a drawn footprint the JS index lacks (the footprint pack) is
        // stood clear of too, so nothing is placed inside a building this world draws.
        if f.guard_pack && w.street.buildings.contains(x, z) {
            return Err("inside-building");
        }
        // Verify curb/mid-zone furniture lands on drawn concrete sidewalk (`Layer::Sidewalk`),
        // not on lower asphalt (`Carriageway`), `CurbTop`, `Ramp`, or sloped `Verge`.
        // Checked after the cheap 2D guards so rejected candidates never trigger `SurfaceTile` builds.
        if matches!(kind.zone, Zone::Curb | Zone::Mid)
            && w.street.paved_layer_at(x, z) != Some(eo_street::Layer::Sidewalk)
        {
            let mut nudged = None;
            for delta in [0.15, 0.30] {
                let lat = placed_lateral + delta;
                if lat + kind.depth > band.outer + 0.05 || lat + kind.depth > limit + 1e-6 {
                    break;
                }
                let (nx_p, nz_p) = (st.x + nx * side * lat, st.z + nz * side * lat);
                if occ && self.occ.hit(nx_p, nz_p, occ_r) {
                    continue;
                }
                if self.on_roadway(kind, nx_p, nz_p, rotation.sin(), rotation.cos()) {
                    continue;
                }
                if f.buildings.distance_within(nx_p, nz_p, clearance) <= clearance {
                    continue;
                }
                if f.guard_pack && w.street.buildings.contains(nx_p, nz_p) {
                    continue;
                }
                if w.street.paved_layer_at(nx_p, nz_p) != Some(eo_street::Layer::Sidewalk) {
                    continue;
                }
                nudged = Some((lat, nx_p, nz_p));
                break;
            }
            let Some((lat, nx_p, nz_p)) = nudged else {
                return Err("off-sidewalk");
            };
            placed_lateral = lat;
            x = nx_p;
            z = nz_p;
        }
        let o = &w.street.o;
        let surface_lateral = placed_lateral.min(band.outer);
        if !(o.sidewalk_surface_y(0.0, surface_lateral, half_here) >= o.sidewalk_surface_y(0.0, half_here, half_here) - 1e-6) {
            return Err("below-curb");
        }
        let y = w.ground(x, z);
        let tree = kind_id == "tree";
        let mut scale = if tree { 0.82 + rng.next() * 0.5 } else { 0.965 + rng.next() * 0.07 };
        let variants = f.variant_count(spec.kind);
        let ts = spec.tree.clone().unwrap_or_default();
        let variant: usize = if tree {
            if let Some(v) = ts.variant {
                rng.next();
                v
            } else if let Some(form) = ts.form.as_deref() {
                rng.next();
                crate::eztree::surveyed_tree_variant(form, variants, station, ts.leaf.as_deref()).unwrap_or(0)
            } else {
                let year = f.buildings.frontage_year_at(x, z, 12.0);
                crate::eztree::street_tree_variant_for(rng.next(), variants, Some(band.walk), year, Some(e.half)).unwrap_or(0)
            }
        } else if variants > 1 {
            (hash32(&format!("{}:variant:{}:{}:{}", f.seed, sc.seg_id, int_str(side), kind_id)) % variants as u32) as usize
        } else {
            0
        };
        let species = if tree {
            crate::eztree::street_tree_species().ok().and_then(|s| s.get(variant)).and_then(|id| crate::eztree::ez_species(id).ok())
        } else {
            None
        };
        if tree && ts.crown_m.is_some_and(|c| c > 0.0) {
            let half = species.map(|s| s.max_half_crown_m).filter(|v| *v != 0.0 && v.is_finite()).unwrap_or(f.js.consts.street_tree_max_half_crown);
            let factor = species.and_then(|s| s.crown_factor).filter(|v| *v != 0.0).unwrap_or(1.0);
            // (`--tree-sizes`) a sized crown over the form's drawn leaves (`street_crown_widths`),
            // so the tree draws that wide; the list's own over `2 maxHalfCrownM`, as the JS.
            let drawn = if ts.sized { crate::eztree::street_crown_widths().get(variant).copied().filter(|w| w.is_finite() && *w > 0.5) } else { None };
            let width = drawn.unwrap_or(2.0 * half);
            let (lo, hi) = if ts.sized { TREE_SIZED_SCALE } else { (0.82, 1.35) };
            scale = clamp(ts.crown_m.unwrap() * factor / width, lo, hi);
        }
        let mut height_scale = if tree { scale * (0.92 + rng.next() * 0.2) } else { scale };
        if tree && ts.height_m.is_some_and(|h| h > 0.0) {
            if let Some(sp) = species {
                let species_height = sp.height_m;
                if species_height > 0.0 {
                    let clear = sp.clearance_m.filter(|v| *v != 0.0).unwrap_or(2.8);
                    // (`--tree-sizes`) a sized tree only as short as keeps its leaves over the walk.
                    let clearance = f.js.consts.street_tree_min_leaf_clearance_m / clear;
                    let floor = if ts.sized { clearance } else { (0.82f64).max(clearance) };
                    let max_h = sp.max_height_m.filter(|v| *v != 0.0).unwrap_or(f64::INFINITY);
                    let ceiling = floor.max((1.4f64).min(max_h / species_height));
                    let hf = sp.height_factor.filter(|v| *v != 0.0).unwrap_or(1.0);
                    height_scale = clamp((ts.height_m.unwrap() * hf / species_height) * (0.95 + rng.next() * 0.1), floor, ceiling);
                }
            }
        }
        if kind_id == "palm" && ts.height_m.is_some_and(|h| h > 0.0) {
            let reference = f.js.consts.palm_height_m.filter(|v| *v != 0.0).unwrap_or(kind.height);
            scale = clamp(ts.height_m.unwrap() / reference, 0.6, 1.5);
            height_scale = scale;
        }
        // A trunk can clear the walk while its crown covers a signal face.
        // Reserve the same envelope as the mast planner. Treat a conflict
        // like any occupied seat so ownership and placement try the same shifts.
        if used_walk_room && tree {
            let width = crate::eztree::street_crown_widths().get(variant).copied().filter(|w| w.is_finite() && *w > 0.0);
            let radius = width.map_or(kind.radius, |w| 0.5 * w * scale);
            let height = crate::eztree::street_form_heights().get(variant).copied().filter(|&v| v > 0.0).unwrap_or(kind.height);
            if sc.covers_signal(w, &f.js.consts.kerb_shifts, [x, y, z], radius, height * height_scale) {
                return Err("overlap");
            }
        }
        let leans = tree && species.and_then(|s| s.street_lean_m).is_some_and(|l| l > 0.0);
        let item_rotation = if leans { facing + spin * 0.1 } else { rotation };
        if item_rotation != rotation && self.on_roadway(kind, x, z, item_rotation.sin(), item_rotation.cos()) {
            return Err("on-carriageway");
        }
        Ok((
            Item {
                kind: spec.kind as u16,
                x,
                y,
                z,
                rotation: item_rotation,
                scale,
                height_scale,
                variant: variant as u32,
                surveyed: false,
                used_walk_room,
                forced: spec.forced,
                entry: sc.ei as u32,
                side: side as i8,
                station,
                node: if spec.forced { spec.node } else { None },
                phase: if spec.forced { Phase::Corner } else { self.phase },
            },
            occ_r,
        ))
    }

    fn spec(&self, station: f64, kind: usize) -> Spec<'a> {
        Spec { station, kind, fit: None, forced: false, node: None, tree: None }
    }

    // -----------------------------------------------------------------------
    // corners
    // -----------------------------------------------------------------------

    /// `furnishCornerApproach(state, node, approach)`.
    fn corner_approach(&mut self, ni: usize, ai: usize) {
        let w = self.w;
        let node = &w.street.plan.nodes[ni];
        let app = &node.approaches[ai];
        let ei = app.entry;
        let e = &w.street.plan.entries[ei];
        let side = if app.at_start { 1.0 } else { -1.0 };
        let Some(sc) = self.side_ctx(ei, side) else { return };
        let hash = hash32(&format!("{}:corner:{}:{}:{}", self.f.seed, self.f.node_seed(w, ni, self.ids), sc.seg_id, int_str(side)));
        let mut wanted = vec!["signPole"];
        if hash % 5 == 0 {
            wanted.push("hydrant");
        }
        // (`--surveyed-furniture`) the corner's hashed bollard: none.
        if hash % 3 == 0 && !self.f.surveyed_first {
            wanted.push("bollard");
        }
        let dir = if app.at_start { 1.0 } else { -1.0 };
        let limit = if app.at_start { e.length - 0.3 } else { 0.3 };
        let mut offset = 1.3;
        for id in wanted {
            let k = self.f.k(id);
            let kind = &self.f.kinds[k];
            if sc.band.walk < kind.min_walk {
                continue;
            }
            let mut station = if app.at_start { app.trim + offset } else { e.length - app.trim - offset };
            if self.ramp_blocked(&sc, station) {
                let Some(moved) = self.past_ramp(&sc, station, limit, dir) else { continue };
                offset += (moved - station).abs();
                station = moved;
            }
            if station < 0.3 || station > e.length - 0.3 {
                continue;
            }
            let r2 = kind.radius * 2.0 + 0.9;
            self.place(&sc, Spec { forced: true, node: Some(ni as u32), ..self.spec(station, k) });
            offset += r2;
        }
    }

    // -----------------------------------------------------------------------
    // the side
    // -----------------------------------------------------------------------

    fn mark_surveyed(&mut self, idx: Option<usize>) {
        if let Some(i) = idx {
            self.items[i].surveyed = true;
        }
    }

    fn owns(&self, layer: Layer, id: u32, p: P2) -> bool {
        self.f.owner(self.w, layer, id, p) == Some(self.owner)
    }

    /// `surveyedTreesAlong(index, segment, reach)` over a survey (or the tree list).
    fn along(&self, cells: &HashMap<(i32, i32), Vec<u32>>, e: &Entry, reach: f64) -> Vec<u32> {
        let cell = self.f.js.consts.surveyed_cell_m;
        let span = (reach / cell).ceil() as i32;
        let step = cell / 2.0;
        let mut seen = HashSet::new();
        let mut out = vec![];
        let mut s = 0.0;
        while s <= e.length + 1e-6 {
            let st = station_at(e, s.min(e.length), false);
            let (cx, cz) = ((st.x / cell).floor() as i32, (st.z / cell).floor() as i32);
            for a in -span..=span {
                for b in -span..=span {
                    if seen.insert((cx + a, cz + b)) {
                        if let Some(v) = cells.get(&(cx + a, cz + b)) {
                            out.extend_from_slice(v);
                        }
                    }
                }
            }
            s += step;
        }
        out
    }

    /// `createFurnitureSideCursor` + `advanceFurnitureSideCursor`.
    fn furnish_side(&mut self, ei: usize, side: f64) {
        let w = self.w;
        let f = self.f;
        let e = &w.street.plan.entries[ei];
        let Some(sc) = self.side_ctx(ei, side) else { return };
        let seg = w.segment_of(e);
        let overlay = observed::overlay_for(&f.js.overlays, seg.street_id.as_deref());
        if sc.s1 - sc.s0 < 2.0 {
            // (`--tree-keep`) a ribbon too short for the walk still seats its list trees.
            if f.tree_keep && sc.tree_s1 > sc.tree_s0 {
                self.phase = Phase::Trees;
                self.trees(&sc, overlay, &mut HashSet::new());
                self.phase = Phase::Walk;
            }
            return;
        }
        let mut rng = StreetRandom::new(&format!("{}:furnish:{}:{}", f.seed, sc.seg_id, int_str(side)));
        let mut suppress: HashSet<&'static str> = HashSet::new();
        self.phase = Phase::Transit;
        self.transit(&sc, overlay, &mut suppress);
        self.phase = Phase::Trees;
        self.trees(&sc, overlay, &mut suppress);
        self.phase = Phase::Meters;
        self.meters(&sc, overlay, &mut suppress);
        self.phase = Phase::Hydrants;
        self.hydrants(&sc, &mut suppress);
        self.phase = Phase::Observed;
        self.observed_kit(&sc, overlay, &mut suppress);
        self.phase = Phase::Dressing;
        self.dressing(&sc, overlay, &mut suppress);
        self.phase = Phase::StreetLights;
        self.street_lights(&sc);
        self.phase = Phase::Walk;
        // `state.signInventory`: San Francisco's signs are SFMTA's inventory.
        if !w.js.signs.posts.is_empty() {
            suppress.insert("signPole");
        }
        let absent = observed::absent_windows(overlay, e, side);
        let opts = &f.js.options;
        let corner_zone = opts.corner_zone;
        let base_pitch = if e.class_rank >= 5 { 3.0 } else if e.class_rank >= 4 { 3.6 } else { 4.8 };
        let node_start = e.approach_start.map(|a| a.0);
        let node_end = e.approach_end.map(|a| a.0);
        let pitch_factor = |me: &Self, from: f64, to: f64| -> f64 {
            let zone = to - from;
            if !(zone > 0.1) {
                return 1.0;
            }
            clamp((zone - me.ramp_reserved(&sc, from, to)) / zone, 0.3, 1.0)
        };
        let start_pitch = if node_start.is_some() { pitch_factor(self, sc.s0, sc.s1.min(sc.s0 + corner_zone)) } else { 1.0 };
        let end_pitch = if node_end.is_some() { pitch_factor(self, (sc.s1 - corner_zone).max(sc.s0), sc.s1) } else { 1.0 };
        let mut last_at: HashMap<usize, f64> = HashMap::new();
        let mut last_placed: Option<usize> = None;
        let parks = seg.parking[if side > 0.0 { 0 } else { 1 }] > 0.0;
        let pitch_scale = f.js.consts.near_ring["pitchScale"].as_f64().unwrap_or(1.0);
        let mut station = sc.s0 + rng.next() * 1.5;
        let mut guard = 0;
        let band = sc.band;
        while station < sc.s1 && guard < 4000 {
            guard += 1;
            if self.ramp_blocked(&sc, station) {
                match self.past_ramp(&sc, station, sc.s1, 1.0) {
                    Some(n) => {
                        station = n;
                        continue;
                    }
                    None => break,
                }
            }
            let st = station_at(e, station, false);
            let (nx, nz) = (st.nx * st.miter, st.nz * st.miter);
            let at_start = node_start.is_some() && station - sc.s0 < corner_zone;
            let at_end = node_end.is_some() && sc.s1 - station < corner_zone;
            let at_corner = at_start || at_end;
            let corner_node = if at_start { node_start } else if at_end { node_end } else { None };
            let signal_corner = corner_node.is_some_and(|n| w.street.plan.nodes[n].signalised());
            let (ox, oz) = (st.x + nx * side * band.outer, st.z + nz * side * band.outer);
            let gap = f.buildings.distance_within(ox, oz, opts.wall_reach);
            let frontage = if gap <= opts.wall_reach { f.buildings.frontage_at(ox, oz, opts.wall_reach + 0.5) } else { None };
            let along = |a: f64| f.buildings.frontage_at(ox - nz * a, oz + nx * a, opts.wall_reach + 0.5);
            let choice = self.choose_kind(&ChooseCtx {
                band: &band,
                class_rank: e.class_rank,
                at_corner,
                signal_corner,
                last_at: &last_at,
                station,
                building_gap: gap,
                frontage,
                suppress: &suppress,
                parks,
                absent: absent.as_deref(),
                last_placed,
                along: &along,
            }, rng.next());
            let corner_pitch = if at_start { start_pitch } else if at_end { end_pitch } else { 1.0 };
            let Some(k) = choice else {
                station += base_pitch * corner_pitch;
                continue;
            };
            let kr = f.kinds[k].radius;
            // (`--surveyed-furniture`) a rare kind's slot, and a street-commerce kind's away from a
            // trading frontage, stay empty: the walk steps on as if the item stood there, with the
            // same one draw a placement spends, so its later draws (every other item) are as before.
            if f.surveyed_first && self.sf_drops(k, frontage) {
                let step = (kr * 2.0 + 0.5).max(0.9) + base_pitch * pitch_scale * (if at_corner { 0.75 } else { 1.0 }) * (0.6 + rng.next() * 0.7);
                station += if at_corner { (kr * 2.0 + 0.35).max(step * corner_pitch) } else { step };
                continue;
            }
            if self.place(&sc, self.spec(station, k)).is_some() {
                last_at.insert(k, station);
                last_placed = Some(k);
                let step = (kr * 2.0 + 0.5).max(0.9) + base_pitch * pitch_scale * (if at_corner { 0.75 } else { 1.0 }) * (0.6 + rng.next() * 0.7);
                station += if at_corner { (kr * 2.0 + 0.35).max(step * corner_pitch) } else { step };
            } else {
                station += 1.6 + rng.next();
            }
        }
    }

    /// (`--surveyed-furniture`) Whether the walk's choice of kind `k` with this frontage is left empty.
    fn sf_drops(&self, k: usize, frontage: Option<u32>) -> bool {
        let f = self.f;
        let id = f.kinds[k].id.as_str();
        if RARE_KINDS.contains(&id) {
            return true;
        }
        if !COMMERCE_KINDS.contains(&id) {
            return false;
        }
        let b = &f.buildings;
        let trades = frontage.map(|i| &b.recs[i as usize]).is_some_and(|r| {
            r.retail || r.shop || r.use_.is_some() || r.usage.is_some_and(|u| f.js.consts.frontage_trade_usages.iter().any(|x| x == &b.usages[u as usize]))
        });
        !trades
    }

    /// `chooseKind(state, context, draw)`.
    fn choose_kind(&self, c: &ChooseCtx, draw: f64) -> Option<usize> {
        let f = self.f;
        let b = &f.buildings;
        let mut total = 0.0;
        let mut legal: Vec<(usize, f64)> = vec![];
        let fr = c.frontage.map(|i| &b.recs[i as usize]);
        let use_of = |r: &BRec| r.use_.map(|u| b.uses[u as usize].as_str());
        let usage_of = |r: &BRec| r.usage.map(|u| b.usages[u as usize].as_str());
        for (k, kind) in f.kinds.iter().enumerate() {
            let id = kind.id.as_str();
            if c.suppress.contains(id) {
                continue;
            }
            if c.absent.is_some_and(|a| observed::absent_at(a, id, c.station)) {
                continue;
            }
            if kind.catalogue_available == Some(false) || kind.fixture {
                continue;
            }
            if kind.parking_only && !c.parks {
                continue;
            }
            if id == "signPole" && c.at_corner {
                continue;
            }
            if (id == "pedSignalPost" || id == "signalCabinet") && !c.signal_corner {
                continue;
            }
            // (`--no-one-cabinet` off) the junction's one cabinet is the overhead's
            if id == "signalCabinet" && crate::overhead::one_cabinet() {
                continue;
            }
            if c.band.walk < kind.min_walk {
                continue;
            }
            if kind.zone == Zone::Mid && c.band.usable - kind.depth * 2.0 < 1.0 {
                continue;
            }
            if kind.zone == Zone::Building && !(c.building_gap <= f.js.options.wall_reach) {
                continue;
            }
            if let (Some(deny), Some(u)) = (&kind.frontage_deny, fr.and_then(use_of)) {
                if deny.iter().any(|d| d == u) {
                    continue;
                }
            }
            if kind.retail_frontage == Some(false) && fr.is_some_and(|r| r.retail) {
                continue;
            }
            if kind.frontage_evidence {
                let ok = fr.is_some_and(|r| r.use_.is_some() || usage_of(r).is_some_and(|u| f.js.consts.frontage_evidence_usages.iter().any(|x| x == u)));
                if !ok {
                    continue;
                }
            }
            if kind.frontage_trade {
                let ok = fr.is_some_and(|r| r.retail || r.use_.is_some() || usage_of(r).is_some_and(|u| f.js.consts.frontage_trade_usages.iter().any(|x| x == u)));
                if !ok {
                    continue;
                }
            }
            if let Some(wz) = &kind.work_zone {
                if c.last_placed.map(|l| f.kinds[l].id.as_str()) != Some(wz.as_str()) {
                    continue;
                }
            }
            let since = c.station - c.last_at.get(&k).copied().unwrap_or(-1e9);
            if since < kind.gap {
                continue;
            }
            if kind.shop_front == Some(false) && [0.0, -kind.radius, kind.radius].iter().any(|&a| (c.along)(a).is_some_and(|i| b.recs[i as usize].shop)) {
                continue;
            }
            let weight = if c.at_corner { kind.corner } else { kind.weight[class_band(c.class_rank)] };
            if !(weight > 0.0) {
                continue;
            }
            total += weight;
            legal.push((k, weight));
        }
        if legal.is_empty() {
            return None;
        }
        let mut cursor = draw * total;
        for &(k, wgt) in &legal {
            cursor -= wgt;
            if cursor <= 0.0 {
                return Some(k);
            }
        }
        legal.last().map(|l| l.0)
    }

    // -----------------------------------------------------------------------
    // surveyed placement
    // -----------------------------------------------------------------------

    /// `placeSurveyedTransit`.
    fn transit(&mut self, sc: &SideCtx, overlay: Option<&Overlay>, suppress: &mut HashSet<&'static str>) {
        let w = self.w;
        let f = self.f;
        let e = &w.street.plan.entries[sc.ei];
        let covered = f.transit_covers(e);
        let all_transit = |s: &mut HashSet<&'static str>| {
            s.insert("busStopFlag");
            s.insert("transitShelter");
        };
        let band = sc.band;
        let reach = band.outer + 4.0;
        let cell = f.js.consts.surveyed_cell_m;
        // `surveyedPointsForSegment`: the cells round each polyline vertex.
        let span = (reach / cell).ceil() as i32;
        let mut seen = HashSet::new();
        let mut nearby: Vec<u32> = vec![];
        for q in &e.points {
            let (cx, cz) = ((q[0] / cell).floor() as i32, (q[1] / cell).floor() as i32);
            for a in -span..=span {
                for b in -span..=span {
                    if seen.insert((cx + a, cz + b)) {
                        if let Some(v) = f.stops.cells.get(&(cx + a, cz + b)) {
                            nearby.extend_from_slice(v);
                        }
                    }
                }
            }
        }
        const STOP_END_SLACK_M: f64 = 3.0;
        let mut cands: Vec<(u32, f64, f64)> = vec![];
        for &id in &nearby {
            if self.claimed.contains(&(Layer::Stop, id)) {
                continue;
            }
            let p = f.stops.points[id as usize];
            let Some((station, distance, lateral)) = project(e, p.x, p.z) else { continue };
            if station < sc.s0 - STOP_END_SLACK_M || station > sc.s1 + STOP_END_SLACK_M {
                continue;
            }
            if lateral.abs() > reach || distance > reach.hypot(STOP_END_SLACK_M) {
                continue;
            }
            if lateral.abs() < e.half * 0.5
                && nearby.iter().any(|&q| q != id && {
                    let o = f.stops.points[q as usize];
                    (o.x - p.x).hypot(o.z - p.z) < 15.0
                })
            {
                continue;
            }
            if (if lateral >= 0.0 { 1.0 } else { -1.0 }) != sc.side {
                continue;
            }
            if !self.owns(Layer::Stop, id, [p.x, p.z]) {
                continue;
            }
            cands.push((id, station.clamp(sc.s0, sc.s1), lateral.abs()));
        }
        if cands.is_empty() {
            if covered {
                all_transit(suppress);
            }
            return;
        }
        cands.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.2.total_cmp(&b.2)));
        const STOP_MERGE_M: f64 = 12.0;
        let mut stops: Vec<Vec<(u32, f64, f64)>> = vec![];
        for c in cands {
            match stops.last_mut() {
                Some(last) if c.1 - last[0].1 <= STOP_MERGE_M => last.push(c),
                _ => stops.push(vec![c]),
            }
        }
        let (mut placed_any, mut shelter_stated) = (false, false);
        let flag_k = f.k("busStopFlag");
        let shelter_k = f.k("transitShelter");
        let tree_k = f.k("tree");
        for stop in stops {
            let lead = stop.iter().find(|m| f.stops.points[m.0 as usize].attr != '-' as u32).copied().unwrap_or(stop[0]);
            let (pid, station, _) = lead;
            let point = f.stops.points[pid as usize];
            let mut flag = None;
            let mut flag_station = station;
            for &shift in &f.js.consts.stop_shifts {
                let at = station + shift;
                if at < sc.s0 || at > sc.s1 {
                    continue;
                }
                flag = self.place(sc, self.spec(at, flag_k));
                if flag.is_some() {
                    flag_station = at;
                    break;
                }
            }
            let Some(flag) = flag else { continue };
            for m in &stop {
                self.claimed.insert((Layer::Stop, m.0));
            }
            placed_any = true;
            if point.attr != '-' as u32 {
                shelter_stated = true;
            }
            self.mark_surveyed(Some(flag));
            // `surveyedStopSheltered`.
            let sheltered = if point.attr == 'S' as u32 || point.attr == 's' as u32 {
                true
            } else if point.attr != '-' as u32 {
                false
            } else {
                let h = hash32(&format!("{}:stop-shelter:{}:{}", f.seed, int_str(js_round(point.x * 10.0)), int_str(js_round(point.z * 10.0))));
                ((h % 1000) as f64) / 1000.0 < f.js.consts.unstated_shelter_share
            };
            if !sheltered {
                continue;
            }
            let shelter = &f.kinds[shelter_k];
            let flag_r = f.kinds[flag_k].radius;
            if band.walk < shelter.min_walk {
                self.shelter_fallback(sc, flag_station);
                continue;
            }
            let offset = shelter.radius + flag_r + 0.5;
            let trees = self.tree_candidates(sc, overlay).map(|t| t.0);
            let tree_clear = shelter.radius + f.kinds[tree_k].radius;
            let clear_of_trees = |at: f64| trees.as_ref().is_none_or(|t| t.iter().all(|c| (c.1 - at).abs() >= tree_clear));
            let mut slots = vec![];
            for &shift in &f.js.consts.kerb_shifts {
                if shift < 0.0 {
                    continue;
                }
                slots.push(flag_station + offset + shift);
                slots.push(flag_station - offset - shift);
            }
            let mut ordered: Vec<f64> = slots.into_iter().filter(|&a| clear_of_trees(a)).collect();
            ordered.push(flag_station + offset);
            ordered.push(flag_station - offset);
            let mut tried = HashSet::new();
            let mut done = false;
            for at in ordered {
                let key = js_round(at * 100.0) as i64;
                if tried.contains(&key) || at < sc.s0 || at > sc.s1 {
                    continue;
                }
                tried.insert(key);
                let p = self.place(sc, self.spec(at, shelter_k));
                if p.is_some() {
                    self.mark_surveyed(p);
                    done = true;
                    break;
                }
            }
            if !done {
                self.shelter_fallback(sc, flag_station);
            }
        }
        if covered {
            all_transit(suppress);
        } else if placed_any {
            suppress.insert("busStopFlag");
            if shelter_stated {
                suppress.insert("transitShelter");
            }
        }
    }

    /// `placeSurveyedShelterFallback`.
    fn shelter_fallback(&mut self, sc: &SideCtx, flag_station: f64) {
        let f = self.f;
        let flag_r = f.kinds[f.k("busStopFlag")].radius;
        for id in f.js.consts.shelter_fallback_kinds.clone() {
            let Some(k) = f.kind_of(&id).map(|k| k as usize) else { continue };
            let kind = &f.kinds[k];
            if kind.catalogue_available == Some(false) || sc.band.walk < kind.min_walk {
                continue;
            }
            let offset = kind.radius + flag_r + 0.5;
            let mut placed = None;
            'outer: for &shift in &f.js.consts.kerb_shifts {
                if shift < 0.0 {
                    continue;
                }
                for at in [flag_station + offset + shift, flag_station - offset - shift] {
                    if at < sc.s0 || at > sc.s1 {
                        continue;
                    }
                    placed = self.place(sc, self.spec(at, k));
                    if placed.is_some() {
                        break 'outer;
                    }
                }
            }
            if placed.is_some() {
                self.mark_surveyed(placed);
                return;
            }
        }
    }

    /// `surveyedTreeCandidates`: (list id, station), or None where the list does not cover the ribbon;
    /// with the owned trees an overlay's observed absence drops (census).
    fn tree_candidates(&self, sc: &SideCtx, overlay: Option<&Overlay>) -> Option<(Vec<(u32, f64)>, Vec<TreeFate>)> {
        let w = self.w;
        let e = &w.street.plan.entries[sc.ei];
        if !tree_covers(w, e) {
            return None;
        }
        let reach = sc.band.outer + 1.5;
        let absent = observed::windows(overlay, e, sc.side, "treesAbsent");
        let mut out = vec![];
        let mut dropped = vec![];
        for id in self.along(&w.tree_cells, e, reach) {
            if self.claimed.contains(&(Layer::Tree, id)) {
                continue;
            }
            let t = self.f.tree(w, id);
            let Some((station, distance, lateral)) = project(e, t.x, t.z) else { continue };
            if station < sc.tree_s0 || station > sc.tree_s1 || (self.f.tree_keep && past_end(distance, lateral)) {
                continue;
            }
            if lateral.abs() > reach || lateral.abs() < e.half - 3.0 {
                continue;
            }
            if (if lateral >= 0.0 { 1.0 } else { -1.0 }) != sc.side {
                continue;
            }
            if !self.owns(Layer::Tree, id, [t.x, t.z]) {
                continue;
            }
            // Empty basins and paved sites have no living tree, even with --tree-keep.
            if crate::survey_models::survey_required() && self.f.tree_join.as_ref().is_some_and(|j| j.vacant(id)) {
                dropped.push(TreeFate { id, why: "vacant", at: [f64::NAN; 2], variant: 0, scale: [0.0; 2] });
                continue;
            }
            // (`--tree-keep`) the survey wins over an observed absence.
            if !self.f.tree_keep && absent.iter().any(|win| station >= win.lo && station <= win.hi) {
                dropped.push(TreeFate { id, why: "overlay-absent", at: [f64::NAN; 2], variant: 0, scale: [0.0; 2] });
                continue;
            }
            out.push((id, station));
        }
        // (`--inventory-trees`) the export's trees take their seats first and the appended ones
        // after, so no listed tree loses its seat to one (off: every tree the export's, by station).
        let appended = |id: u32| w.js.trees.exported.is_some_and(|n| id as usize >= n);
        out.sort_by(|a, b| appended(a.0).cmp(&appended(b.0)).then(a.1.total_cmp(&b.1)));
        Some((out, dropped))
    }

    /// `surveyedAlleyTreeFit`: the narrower footprint and the oak variant a tall list tree
    /// takes on an alley's narrow footway, or None.
    fn tree_fit(&self, sc: &SideCtx, t: &TreeRec) -> Option<(KindSpec, usize)> {
        let f = self.f;
        let tree_k = f.k("tree");
        let oak = crate::eztree::street_tree_species().ok().and_then(|s| s.iter().position(|x| x == "street-oak"))?;
        let variants = f.variant_count(tree_k);
        let seg = self.w.segment_of(&self.w.street.plan.entries[sc.ei]);
        if t.form == "palm" || seg.street_type.as_deref() != Some("alley") || t.form != "tall" || !(sc.band.walk < 2.3) || variants == 0 {
            return None;
        }
        let tree_kind = &f.kinds[tree_k];
        let depth = 0.2;
        if sc.band.usable < depth * 2.0 + 0.06 + tree_kind.through.unwrap_or(0.0) {
            return None;
        }
        Some((KindSpec { radius: depth, depth, exclusive: Some(tree_kind.radius), ..tree_kind.clone() }, oak % variants))
    }

    /// The item a list tree asks for at station `at` (`placeSurveyedTrees`' spec).
    fn tree_spec<'k>(&self, t: &TreeRec, at: f64, fit: Option<&'k (KindSpec, usize)>) -> Spec<'k> {
        let f = self.f;
        let palm = t.form == "palm";
        let mut variant = fit.map(|x| x.1);
        // (`--tree-species`) the street form of the tree's species or genus (the alley fit keeps its own);
        // (`--species-table`) its species' row's in the species table, which supersedes those tables.
        if f.species_table && !palm && variant.is_none() {
            let species = f.tree_join.as_ref().and_then(|j| j.species(t.id));
            variant = species.and_then(|s| crate::arbor::species::table_tree_variant(s, f.variant_count(f.k("tree")), t.leaf.as_deref()));
        } else if f.tree_species && !palm && variant.is_none() {
            let species = f.tree_join.as_ref().and_then(|j| j.species(t.id));
            variant = crate::eztree::species_tree_variant(&t.genus, species, f.variant_count(f.k("tree")), t.leaf.as_deref());
        }
        Spec {
            station: at,
            kind: f.k(if palm { "palm" } else { "tree" }),
            fit: fit.map(|x| &x.0),
            forced: false,
            node: None,
            tree: Some(TreeSpec { variant, form: Some(t.form.clone()), leaf: t.leaf.clone(), crown_m: t.crown_m, height_m: t.height_m, sized: t.sized, listed: true }),
        }
    }

    /// `placeSurveyedTrees`.
    fn trees(&mut self, sc: &SideCtx, overlay: Option<&Overlay>, suppress: &mut HashSet<&'static str>) {
        let w = self.w;
        let f = self.f;
        let e = &w.street.plan.entries[sc.ei];
        let Some((cands, dropped)) = self.tree_candidates(sc, overlay) else { return };
        self.tree_fates.extend(dropped);
        let tree_k = f.k("tree");
        for (id, station) in cands {
            let t = f.tree(w, id);
            let fit = self.tree_fit(sc, &t);
            let mut placed = None;
            self.last_rejection = "shift-out-of-span";
            for &shift in &f.js.consts.kerb_shifts {
                let at = station + shift;
                if at < sc.tree_s0 || at > sc.tree_s1 {
                    continue;
                }
                placed = self.place(sc, self.tree_spec(&t, at, fit.as_ref()));
                if placed.is_some() {
                    break;
                }
                // Only a slot taken by another object is worth sliding out of; (`--tree-keep`)
                // and a kerb ramp's span or a driveway.
                let slides = self.last_rejection == "overlap" || (f.tree_keep && matches!(self.last_rejection, "in-kerb-ramp" | "in-driveway"));
                if shift == 0.0 && !slides {
                    break;
                }
            }
            if placed.is_none() {
                self.tree_fates.push(TreeFate { id, why: self.last_rejection, at: [f64::NAN; 2], variant: 0, scale: [0.0; 2] });
                continue;
            }
            // (`--steady-far-trees`) the look the far estimate drew
            f.steady_item(&t, fit.as_ref().map(|x| x.1), &mut self.items[placed.unwrap()]);
            let it = &self.items[placed.unwrap()];
            self.tree_fates.push(TreeFate { id, why: "placed", at: [it.x, it.z], variant: it.variant, scale: [it.scale as f32, it.height_scale as f32] });
            // (`--arbor`) a hero species' tree carries its arbor model (its genus class's
            // species, its assigned variant) above its street form (`arbor::tag_variant`).
            if f.arbor && t.form != "palm" {
                if let Some(taxon) = crate::arbor::taxon_for_genus(&t.genus) {
                    let it = &mut self.items[placed.unwrap()];
                    let v = f.arbor_variants.get(id as usize).copied().unwrap_or(0) as usize;
                    it.variant = crate::arbor::tag_variant(it.variant as u16, taxon, v) as u32;
                }
            }
            self.claimed.insert((Layer::Tree, id));
            self.mark_surveyed(placed);
        }
        // Overlay-added trees (`treesAdded`).
        for win in observed::windows(overlay, e, sc.side, "treesAdded") {
            let lo = win.lo;
            if lo < sc.s0 || lo > sc.s1 {
                continue;
            }
            for nudge in [0.0, 0.8, -0.8, 1.6, -1.6] {
                let spec = Spec {
                    tree: Some(TreeSpec {
                        variant: None,
                        form: Some(win.entry.form.clone().unwrap_or_else(|| "mature".into())),
                        leaf: None,
                        crown_m: Some(win.entry.crown_m.unwrap_or(0.0)),
                        height_m: Some(win.entry.height_m.unwrap_or(0.0)),
                        sized: false,
                        listed: false,
                    }),
                    ..self.spec(lo + nudge, tree_k)
                };
                if self.place(sc, spec).is_some() {
                    break;
                }
            }
        }
        suppress.insert("tree");
    }

    /// `placeSurveyedMeters`.
    fn meters(&mut self, sc: &SideCtx, overlay: Option<&Overlay>, suppress: &mut HashSet<&'static str>) {
        let w = self.w;
        let f = self.f;
        let e = &w.street.plan.entries[sc.ei];
        let seg = w.segment_of(e);
        if !survey_covers(seg.street_id.as_deref(), e, f.js.meters.bounds) {
            return;
        }
        let reach = sc.band.outer + 1.5;
        let mut cands: Vec<(u32, f64)> = vec![];
        for id in self.along(&f.meters.cells, e, reach) {
            if self.claimed.contains(&(Layer::Meter, id)) {
                continue;
            }
            let p = f.meters.points[id as usize];
            let Some((station, _, lateral)) = project(e, p.x, p.z) else { continue };
            if station < sc.s0 || station > sc.s1 || lateral.abs() > reach || lateral.abs() < e.half - 3.0 {
                continue;
            }
            if (if lateral >= 0.0 { 1.0 } else { -1.0 }) != sc.side {
                continue;
            }
            if !self.owns(Layer::Meter, id, [p.x, p.z]) {
                continue;
            }
            cands.push((id, station));
        }
        cands.sort_by(|a, b| a.1.total_cmp(&b.1));
        let kind_name = |p: &SPoint| f.js.meters.kinds.get(p.attr as usize).cloned().unwrap_or_default();
        let kiosks: Vec<SPoint> = cands.iter().map(|c| f.meters.points[c.0 as usize]).filter(|p| kind_name(p) == "payStation").collect();
        let absent = observed::absent_windows(overlay, e, sc.side);
        for (id, station) in cands {
            let p = f.meters.points[id as usize];
            let kn = kind_name(&p);
            if absent.as_ref().is_some_and(|a| observed::absent_at(a, &kn, station)) {
                continue;
            }
            if kn == "parkingMeter" && kiosks.iter().any(|k| (k.x - p.x).hypot(k.z - p.z) < 1.5) {
                continue;
            }
            let Some(k) = f.kind_of(&kn).map(|k| k as usize) else { continue };
            if sc.band.walk < f.kinds[k].min_walk {
                continue;
            }
            let mut placed = None;
            for nudge in [0.0, 0.7, -0.7, 1.4, -1.4] {
                let at = station + nudge;
                if at < sc.s0 || at > sc.s1 {
                    continue;
                }
                placed = self.place(sc, self.spec(at, k));
                if placed.is_some() {
                    break;
                }
            }
            if placed.is_none() {
                continue;
            }
            self.claimed.insert((Layer::Meter, id));
            self.mark_surveyed(placed);
        }
        suppress.insert("parkingMeter");
        suppress.insert("payStation");
    }

    /// `placeSurveyedHydrants`.
    fn hydrants(&mut self, sc: &SideCtx, suppress: &mut HashSet<&'static str>) {
        let w = self.w;
        let f = self.f;
        let e = &w.street.plan.entries[sc.ei];
        if f.hydrants.points.is_empty() {
            return;
        }
        let reach = sc.band.outer + 2.0;
        let k = f.k("hydrant");
        let mut any = false;
        for id in self.along(&f.hydrants.cells, e, reach) {
            if self.claimed.contains(&(Layer::Hydrant, id)) {
                continue;
            }
            let p = f.hydrants.points[id as usize];
            let Some((station, _, lateral)) = project(e, p.x, p.z) else { continue };
            if station < sc.s0 || station > sc.s1 || lateral.abs() > reach || lateral.abs() < e.half - 3.0 {
                continue;
            }
            if (if lateral >= 0.0 { 1.0 } else { -1.0 }) != sc.side {
                continue;
            }
            if !self.owns(Layer::Hydrant, id, [p.x, p.z]) {
                continue;
            }
            let mut placed = None;
            for nudge in [0.0, 0.8, -0.8, 1.6, -1.6] {
                let at = station + nudge;
                if at < sc.s0 || at > sc.s1 {
                    continue;
                }
                placed = self.place(sc, self.spec(at, k));
                if placed.is_some() {
                    break;
                }
            }
            if placed.is_none() {
                continue;
            }
            self.claimed.insert((Layer::Hydrant, id));
            self.mark_surveyed(placed);
            any = true;
        }
        if any {
            suppress.insert("hydrant");
        }
    }

    /// `placeObservedKit`.
    fn observed_kit(&mut self, sc: &SideCtx, overlay: Option<&Overlay>, suppress: &mut HashSet<&'static str>) {
        let w = self.w;
        let f = self.f;
        let e = &w.street.plan.entries[sc.ei];
        let mut placed_hydrant = false;
        let runs: [(&str, &str, [f64; 5]); 4] = [
            ("hydrants", "hydrant", [0.0, 0.8, -0.8, 1.6, -1.6]),
            ("payStations", "payStation", [0.0, 0.6, -0.6, 1.2, -1.2]),
            ("", "mailbox", [0.0, 0.6, -0.6, 1.2, -1.2]),
            ("bollards", "bollard", [0.0, 0.4, -0.4, 0.8, -0.8]),
        ];
        for (key, kind, nudges) in runs {
            let k = f.k(kind);
            if kind == "mailbox" {
                // Overlay mailboxes at world points (any overlay, any street).
                for o in &f.js.overlays {
                    for b in &o.mailboxes {
                        let (Some(x), Some(z)) = (b.x, b.z) else { continue };
                        let Some((offset, station, side)) = observed::world_point_on_segment_side(e, x, z) else { continue };
                        if side != sc.side || station < sc.s0 || station > sc.s1 || offset > e.half + sc.band.outer + 3.0 {
                            continue;
                        }
                        for nd in nudges {
                            if self.place(sc, self.spec(station + nd, k)).is_some() {
                                break;
                            }
                        }
                    }
                }
                continue;
            }
            for win in observed::windows(overlay, e, sc.side, key) {
                if win.lo < sc.s0 || win.lo > sc.s1 {
                    continue;
                }
                for nd in nudges {
                    if self.place(sc, self.spec(win.lo + nd, k)).is_some() {
                        if kind == "hydrant" {
                            placed_hydrant = true;
                        }
                        break;
                    }
                }
            }
        }
        let k = f.k("bikeRack");
        for win in observed::windows(overlay, e, sc.side, "bikeRacks") {
            if win.lo < sc.s0 || win.lo > sc.s1 {
                continue;
            }
            for nd in [0.0, 0.5, -0.5, 1.0, -1.0] {
                if self.place(sc, self.spec(win.lo + nd, k)).is_some() {
                    break;
                }
            }
        }
        if placed_hydrant {
            suppress.insert("hydrant");
        }
    }

    /// `placeSurveyedDressing`.
    fn dressing(&mut self, sc: &SideCtx, overlay: Option<&Overlay>, suppress: &mut HashSet<&'static str>) {
        let w = self.w;
        let f = self.f;
        let e = &w.street.plan.entries[sc.ei];
        let reach = sc.band.outer + 2.0;
        let absent = observed::absent_windows(overlay, e, sc.side);
        for id in self.along(&f.dressing.cells, e, reach) {
            if self.claimed.contains(&(Layer::Dressing, id)) {
                continue;
            }
            let p = f.dressing.points[id as usize];
            let Some(kind_id) = f.js.consts.surveyed_dressing_kinds.get(DRESSING[p.kind as usize]) else { continue };
            let Some(k) = f.kind_of(kind_id).map(|k| k as usize) else { continue };
            let kind = &f.kinds[k];
            if kind.catalogue_available == Some(false) {
                continue;
            }
            let Some((station, _, lateral)) = project(e, p.x, p.z) else { continue };
            if station < sc.s0 || station > sc.s1 || lateral.abs() > reach || lateral.abs() < e.half - 3.0 {
                continue;
            }
            if (if lateral >= 0.0 { 1.0 } else { -1.0 }) != sc.side {
                continue;
            }
            if absent.as_ref().is_some_and(|a| observed::absent_at(a, kind_id, station)) {
                continue;
            }
            if !self.owns(Layer::Dressing, id, [p.x, p.z]) {
                continue;
            }
            let racks = if DRESSING[p.kind as usize] == "bicycleParking" && p.attr > 1 { p.attr as usize } else { 1 };
            let mut any = false;
            for r in 0..racks {
                let centre = station + (r as f64 - (racks as f64 - 1.0) / 2.0) * kind.radius * 2.0;
                let mut placed = None;
                for nudge in [0.0, 0.8, -0.8, 1.6, -1.6] {
                    let at = centre + nudge;
                    if at < sc.s0 || at > sc.s1 {
                        continue;
                    }
                    placed = self.place(sc, self.spec(at, k));
                    if placed.is_some() {
                        break;
                    }
                }
                if placed.is_some() {
                    any = true;
                    self.mark_surveyed(placed);
                }
            }
            if any {
                self.claimed.insert((Layer::Dressing, id));
            }
        }
        if !f.js.bike_racks.data.is_empty() {
            suppress.insert("bikeRack");
        }
    }

    /// `placeStreetLights` (the district lights; on, as in the game).
    fn street_lights(&mut self, sc: &SideCtx) {
        let w = self.w;
        let f = self.f;
        let e = &w.street.plan.entries[sc.ei];
        let seg = w.segment_of(e);
        let way = Furniture::way_id(seg.street_id.as_deref());
        let Some(spacing) = f.lamp_spacing(w, sc.ei) else { return };
        let code = way.and_then(|id| f.light_ways.get(&id)).map(|c| c.to_string());
        let kind_id = if w.street.o.streetscape
            && matches!(seg.street_name.as_str(), "Market Street" | "Octavia Boulevard")
        {
            // Market Street Path of Gold & Octavia Boulevard double-globe historic standards
            // (Octavia upgrades to `Model::LampEmbarcadero` in `apply_streetscape_corridor_furniture`).
            "lampHistoric".to_string()
        } else {
            code.and_then(|c| f.js.consts.street_light_kind.get(&c).cloned()).unwrap_or_else(|| "lampCobra".into())
        };
        let k = f.k(&kind_id);
        let pitch = spacing * 2.0;
        let reach = (spacing / 3.0).floor() as i32;
        let mut station = sc.s0 + if sc.side > 0.0 { 0.0 } else { spacing };
        while station <= sc.s1 {
            for step in 0..=reach * 2 {
                let nudge = if step % 2 == 1 { ((step + 1) / 2) as f64 } else { -((step / 2) as f64) };
                let at = station + nudge;
                if at < sc.s0 || at > sc.s1 {
                    continue;
                }
                if self.place(sc, self.spec(at, k)).is_some() {
                    break;
                }
            }
            station += pitch;
        }
    }
}

struct ChooseCtx<'c> {
    band: &'c Band,
    class_rank: i32,
    at_corner: bool,
    signal_corner: bool,
    last_at: &'c HashMap<usize, f64>,
    station: f64,
    building_gap: f64,
    frontage: Option<u32>,
    suppress: &'c HashSet<&'static str>,
    parks: bool,
    absent: Option<&'c [observed::Window<'c>]>,
    last_placed: Option<usize>,
    along: &'c dyn Fn(f64) -> Option<u32>,
}

/// `stationInYieldSpan(segment, side, s, margin)` (same rule as `overhead.rs`).
fn station_in_yield_span(e: &Entry, side: f64, s: f64, margin: f64) -> bool {
    let pad = margin.max(0.0);
    let walk = &e.walk_yield_spans[if side > 0.0 { 0 } else { 1 }];
    walk.iter().chain(e.yield_spans.iter()).any(|sp| s >= sp[0] - pad && s <= sp[1] + pad)
}

fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

// ---------------------------------------------------------------------------
// the public surface
// ---------------------------------------------------------------------------

/// The hydrants one ribbon carries: (station, side, foot position). Used for
/// the 15 ft hydrant parking clearance.
pub fn hydrants_of_entry(w: &PropsWorld, ei: usize) -> Vec<(f64, i8, [f64; 3])> {
    let f = w.furniture();
    let Some(k) = f.kind_of("hydrant") else { return vec![] };
    f.entry(w, ei).items.iter().filter(|i| i.kind == k).map(|i| (i.station, i.side, [i.x, i.y, i.z])).collect()
}
