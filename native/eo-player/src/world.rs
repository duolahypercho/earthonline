//! The collision world, streamed per tile.
//!
//! Engine: Rapier (the `rapier3d` crate), because the JS game's player,
//! vehicle and world colliders are Rapier (`@dimforge/rapier3d-deterministic-compat`
//! 0.20, src/simulation/physics/core/physics-runtime.js): the same kinematic
//! character controller (`computeColliderMovement`), the same raycast vehicle
//! (`DynamicRayCastVehicleController`), the same shapes (heightfield, trimesh
//! prisms).
//!
//! What a tile holds (as src/simulation/physics/world/world-physics.js builds
//! them for the boot window, here cut per tile):
//! * ground: a Rapier heightfield sampled every `HEIGHTFIELD_SPACING_M` (4 m) from
//!   the ground provider (`terrainHeightfieldPhysicsDescriptor`), WORLD layer;
//! * buildings: every footprint whose centroid lies in the tile, as the JS
//!   `buildingFootprintPrismMesh` prism: the exact ring, from the lowest ground
//!   sample under it minus the 0.25 m skirt to the highest plus the ground lift
//!   plus the source height, capped by the earcut triangulation. All prisms of a
//!   tile are one trimesh collider (an engine detail: fewer colliders to insert);
//!   WORLD layer;
//! * street surface, kerb tops and kerb faces when a [`GroundProvider`] supplies
//!   them (`surface_tile`): tops on the STREET layer, faces on WORLD, as the JS
//!   street cross-section colliders are; with the grade-separated roads
//!   (`--structures`, `street_ground.rs`) also their deck tops (STREET) and
//!   concrete (WORLD), and the ground has several levels
//!   (`GroundProvider::multi_level`): `surface_below` and `floor_under` then
//!   find the surface nearest below a body, where `surface_y` and `floor_y`
//!   answer for the ground.
//!
//! Tiles are keyed by integer cell (`TileKey`), 128 m square, cooked on worker
//! threads (sampling, earcut, Rapier's trimesh BVH build: everything except the
//! insertion) and handed to the owner thread, which inserts a bounded number
//! per frame. Tiles past the drop radius are removed. With several levels
//! (`--structures`) every world inserts and drops them on one canonical
//! schedule, set by the streaming centre's path alone (`pump_canonical`), so
//! a server's fed world and a client's own hand out the same collider handles
//! and solve a body's contacts in the same order. A lockstep world (a
//! networked player's, `CollisionWorld::lockstep`) inserts and drops them
//! before each authoritative step instead (`ensure_step_tiles`; with several
//! levels on the same canonical schedule), so the server's and the client's
//! follow the body's step path, not the frames or the cookers. Nothing in a
//! tile depends on any other tile, so the keying scales to any number of
//! tiles; for a world bigger than f32 metres allow (the whole Earth) the key
//! gains a region and each region its own origin (not needed for one city:
//! SF spans 20 km, which f32 holds to about a millimetre).

use glam::{DQuat, DVec3};
use rapier3d::parry::query::ShapeCastOptions;
use rapier3d::parry::utils::Array2;
use rapier3d::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use crate::solids::{SolidSource, TileSolids};
use crate::tuning;

pub const TILE_SIZE_M: f64 = 128.0;
/// Tiles whose rectangle is within this distance of the body are wanted.
pub const LOAD_RADIUS_M: f64 = 160.0;
/// And dropped past this.
pub const DROP_RADIUS_M: f64 = 260.0;
/// With several levels (`CollisionWorld::pump_canonical`) tiles are asked
/// for this far beyond the load radius, so a tile is cooked before it is
/// due and the canonical schedule never waits on a worker in play: three
/// seconds at 32 m/s. INFERRED (a streaming margin).
pub const PREFETCH_M: f64 = 96.0;

/// The canonical order of tiles about a centre: nearest first, then by key.
fn canonical(a: &TileKey, b: &TileKey, c: (f64, f64)) -> std::cmp::Ordering {
    a.distance_to(c.0, c.1).total_cmp(&b.distance_to(c.0, c.1)).then(a.cmp(b))
}

/// The reach of one authoritative fixed step: every tile whose rectangle
/// lies within this of the body is resident before the step runs
/// (`CollisionWorld::ensure_step_tiles`). A step reads the building prisms of
/// the tiles within its sweep plus 64 m (`prisms_near`, a footprint is keyed
/// by its centroid), the car moves at most 1 m a step at its 60 m/s top speed
/// and the exit probe looks a car's width beside it: 96 m holds all of that
/// with a margin and stays inside the `LOAD_RADIUS_M` the stream prefetches.
pub const STEP_RADIUS_M: f64 = 96.0;
/// Resident tiles cooked again at once when a late solid source arrives
/// (`CollisionWorld::refresh_incomplete`): a few, so the cookers still serve
/// the stream first.
const REFRESH_IN_FLIGHT: usize = 2;

/// Collision layers (`PHYSICS_LAYERS` in src/simulation/physics/core/layers.js, the subset used here).
pub mod layer {
    use rapier3d::prelude::Group;
    pub const WORLD: Group = Group::GROUP_1;
    pub const STREET: Group = Group::GROUP_2;
    pub const VEHICLE: Group = Group::GROUP_3;
    pub const CHARACTER: Group = Group::GROUP_4;
    /// Walkable boat surfaces and simple hulls without authored decks.
    pub const BOAT: Group = Group::GROUP_5;
    pub const PEDESTRIAN: Group = Group::GROUP_6;
    /// Static vertical faces still block the chassis. A suspension ray
    /// grazing one reaches the load-bearing surface behind it.
    pub const VERTICAL_FACE: Group = Group::GROUP_7;
    /// Hulls with a separate walking mesh. Their exterior box blocks vehicles and shore.
    pub const BOAT_HULL: Group = Group::GROUP_8;
    /// (`--struck-joints`) A walker's capsule, and the parts of a person on joints, which are
    /// PEDESTRIAN too: these keep a body's own parts apart from each other and from walkers.
    pub const WALKER: Group = Group::GROUP_9;
    pub const BODY_CORE: Group = Group::GROUP_10;
    pub const BODY_ARM: Group = Group::GROUP_11;
    pub const BODY_LEFT_LEG: Group = Group::GROUP_12;
    pub const BODY_RIGHT_LEG: Group = Group::GROUP_13;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    pub x: i32,
    pub z: i32,
}

impl TileKey {
    pub fn of(x: f64, z: f64) -> Self {
        Self { x: (x / TILE_SIZE_M).floor() as i32, z: (z / TILE_SIZE_M).floor() as i32 }
    }
    pub fn origin(&self) -> (f64, f64) {
        (self.x as f64 * TILE_SIZE_M, self.z as f64 * TILE_SIZE_M)
    }
    /// Horizontal distance from (x, z) to this tile's rectangle.
    pub fn distance_to(&self, x: f64, z: f64) -> f64 {
        let (x0, z0) = self.origin();
        let dx = (x0 - x).max(0.0).max(x - (x0 + TILE_SIZE_M));
        let dz = (z0 - z).max(0.0).max(z - (z0 + TILE_SIZE_M));
        dx.hypot(dz)
    }
}

/// Extra walkable/barrier geometry for one tile, world coordinates.
#[derive(Clone, Debug, Default)]
pub struct SurfaceMesh {
    /// Walkable tops (street, sidewalk, kerb top): STREET layer.
    pub street: Vec<[[f64; 3]; 3]>,
    /// Barriers (kerb faces, retaining walls): WORLD layer.
    pub barrier: Vec<[[f64; 3]; 3]>,
}

/// Height (and, when the street mesh lands, kerb) provider. Another worker's
/// street-surface mesh plugs in here; the elevation grid is the default.
pub trait GroundProvider: Send + Sync {
    /// Bare ground height at (x, z), game metres (what the heightfield samples).
    fn ground_y(&self, x: f64, z: f64) -> f64;
    /// Height of the drawn hard paving under a structure, if the provider has it.
    fn hard_paving_y(&self, _x: f64, _z: f64) -> Option<f64> { None }
    /// Paved street cross-sections and junctions shared with traffic on this ground.
    fn traffic_plan(&self) -> eo_data::sim_source::TrafficPlan {
        eo_data::sim_source::TrafficPlan::default()
    }
    /// Mapped carriageway nearest this elevation for an arrival with no height hint.
    fn arrival_road_y(&self, _x: f64, _z: f64, _near_y: f64) -> Option<f64> { None }
    /// Graded paving or exposed soil above the terrain. A map arrival must
    /// confirm the support against the resident collision mesh.
    fn arrival_grade_y(&self, _x: f64, _z: f64) -> Option<f64> { None }
    /// True when an arrival probe at `(x, z, y)` only met an earth/ground skirt
    /// (no street, sidewalk, or deck paving at that level), so an elevated
    /// graded approach overhead should still be checked.
    fn arrival_on_ground_skirt(&self, _x: f64, _z: f64, _y: f64) -> bool { false }

    /// Sea floor and still-water surface for a playable water column, in world metres.
    fn water_column(&self, _x: f64, _z: f64) -> Option<(f64, f64)> { None }
    /// Lakes have their own still level and never inherit ocean forcing.
    fn inland_water(&self, _x: f64, _z: f64) -> bool { false }
    /// Street/sidewalk/kerb triangles inside a tile, if this provider has them.
    fn surface_tile(&self, _key: TileKey) -> Option<SurfaceMesh> {
        None
    }
    /// Optional per-tile heightfield sample spacing in game metres (for tiles
    /// carrying 2 m detail relief so Rapier matches rendered hill vertices
    /// without densifying flat city tiles). `None` uses `heightfield_spacing_m()`.
    fn tile_spacing_m(&self, _key: TileKey) -> Option<f64> {
        None
    }
    /// True when walkable surfaces stand over other walkable surfaces (the
    /// decks of the grade-separated roads, `--structures`): the collision
    /// world's level queries (`CollisionWorld::surface_below`,
    /// `floor_under`) then look for the surface nearest below a body instead
    /// of the one over the ground. False (one level, today's queries) unless
    /// a provider says otherwise.
    fn multi_level(&self) -> bool {
        false
    }
    /// The streamed surface already contains the physical landmark bridge panels.
    fn has_landmark_roads(&self) -> bool {
        false
    }
    /// Structural cut polygons intersecting a tile and its terrain sampling border.
    fn terrain_cuts_in(&self, _min: [f64; 2], _max: [f64; 2]) -> Vec<&eo_structures::TerrainCut> { Vec::new() }

    /// Reference elevation of the tunnel cut at (x, z). Providers with
    /// cut polygons distinguish a lowered open approach from a portal opening.
    /// A scalar-only provider retains the original removed-cell contract.
    fn terrain_cut(&self, _x: f64, _z: f64) -> Option<f64> {
        None
    }
}

/// How far over a body's feet (or a car's road datum) a surface beside it
/// still counts as its own level when the ground has several
/// (`GroundProvider::multi_level`): the reach `CollisionWorld::surface_y`
/// has always searched over the floor (a kerb, a ramp, a car put a few
/// metres up a 30 % hill). Every deck clears the street under it by far
/// more (`structure-vertical-clearance-local` plus the deck's depth).
pub const LEVEL_REACH_M: f64 = 3.0;

/// The elevation grid as a ground provider (`sf-elevation.bin.gz`, bilinear).
pub struct ElevationGround(pub Arc<eo_data::ElevationGrid>);

impl GroundProvider for ElevationGround {
    fn ground_y(&self, x: f64, z: f64) -> f64 {
        self.0.ground(x, z)
    }
}

/// One building as collision sees it.
#[derive(Clone, Debug)]
pub struct Footprint {
    pub ring: Vec<[f64; 2]>,
    pub height: f64,
}

/// Footprints bucketed by the tile holding their centroid.
pub struct BuildingSet {
    pub buildings: Vec<Footprint>,
    pub by_tile: HashMap<TileKey, Vec<u32>>,
    /// Metres the drawn shells stand above bare terrain (moves the prism top).
    pub ground_lift_m: f64,
    /// landmark access: the walkable decks, their lifts and the prisms they open.
    pub decks: Arc<InstalledDecks>,
    /// (`--enterable-houses`) each building's prism is its own collider, so one
    /// can be set aside while it stands open (`CollisionWorld::open_building`).
    /// Off: a tile's prisms are one collider, as before.
    pub separate: bool,
    /// The drawn solids besides the ground, the street and the prisms (the
    /// landmarks' meshes, the kit's parts and prism spans, the props), asked
    /// per tile by `cook_tile` (solids.rs). Empty: none, as before.
    pub solids: Vec<Arc<dyn SolidSource>>,
    /// Late sources answer (solids.rs `SolidSource::late`). Closed unless the
    /// world's owner opens it (`open_late_solids`: play's own world); a
    /// lockstep world closes it again (`CollisionWorld::pump`), and a fed or
    /// server world never opens it: their tiles must not depend on when the
    /// late inputs arrived.
    pub late_gate: Arc<AtomicBool>,
}

/// One landmark deck's collision: walkable floors (STREET layer) and its
/// railings, glazing and cores (WORLD layer), world metres. Every world
/// holds them from its creation (`CollisionWorld::new`, `fed`), not by tile,
/// so a lift's far stop is solid the step it is reached on a server and on
/// every client alike, whatever their tiles' streaming has done.
#[derive(Clone, Debug, Default)]
pub struct DeckPart {
    pub name: String,
    /// Building floors also participate in WORLD-only architectural probes.
    pub building_floor: bool,
    pub walk: Vec<[[f64; 3]; 3]>,
    pub barrier: Vec<[[f64; 3]; 3]>,
    /// The guards over the drawn rails: solid to a body, and nothing to the camera (`GUARD_USER_DATA`).
    pub guard: Vec<[[f64; 3]; 3]>,
}

impl From<&eo_landmarks::promenade::Surfaces> for DeckPart {
    fn from(s: &eo_landmarks::promenade::Surfaces) -> Self {
        let triangles = |faces: &[[[f32; 3]; 3]]| faces.iter().map(|t| t.map(|p| p.map(f64::from))).collect();
        Self { name: s.name.into(), walk: triangles(&s.walk), barrier: triangles(&s.barrier), ..Default::default() }
    }
}

/// Building prisms whose footprint centroid lies within `radius_m` of
/// `centre` are open between `y0` and `y1` (a deck stands inside them there):
/// both the prism collider and the analytic building guard are split.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrismCut {
    pub centre: [f64; 2],
    pub radius_m: f64,
    pub y0: f64,
    pub y1: f64,
}

/// A lift between two stops (a ground entrance and a deck, two floors of a
/// station): feet and the camera yaw (the player's convention, forward =
/// (sin yaw, 0, cos yaw), out of the car) at each stop; the floors' names
/// (`name` the top's); the car's rated speed (m/s) and acceleration (m/s²).
#[derive(Clone, Debug, PartialEq)]
pub struct LiftDef {
    /// Its id (eo-landmarks `Lift::id`: the host's drawn car is named for it).
    pub id: String,
    pub name: String,
    pub bottom_name: String,
    pub bottom: DVec3,
    pub bottom_yaw: f64,
    pub top: DVec3,
    pub top_yaw: f64,
    pub speed: f64,
    pub accel: f64,
}

/// Everything landmark access adds to the collision world (empty: none).
#[derive(Clone, Debug, Default)]
pub struct Decks {
    pub parts: Vec<DeckPart>,
    pub cuts: Vec<PrismCut>,
    pub lifts: Vec<LiftDef>,
    /// Parallel to `lifts`: `true` for station elevators with shaft landing doors (`eo-landmarks`
    /// `Lift::landing_doors`), which use interactive free-walk controls (`lift::ShaftState`);
    /// `false` (or omitted/empty) for tower lifts that use the automated `LiftRide` path.
    pub lift_landing_doors: Vec<bool>,
    /// Where the terrain and the street surface are opened (a station's
    /// stairwells): their cells and triangles are left out of the tiles.
    pub openings: Vec<DeckOpening>,
    /// Where a body under the terrain stands on the deck floors: the floor
    /// clamp (`floor_under`) lets it be under the ground there, and only there.
    pub underground: Vec<UndergroundRegion>,
    /// The running escalators (eo-landmarks `Conveyor`): a body standing on one is carried along it.
    pub conveyors: Vec<eo_landmarks::access::Conveyor>,
}

impl Decks {
    /// The velocity of the belt a body at `feet` stands on (zero off every belt).
    pub fn belt_velocity(&self, feet: DVec3) -> DVec3 {
        self.conveyors.iter().find_map(|c| c.velocity_at(feet.to_array())).map_or(DVec3::ZERO, DVec3::from_array)
    }

    /// True when lift `i` has shaft landing doors (interactive free-walk station elevator).
    pub fn lift_has_landing_doors(&self, i: usize) -> bool {
        self.lift_landing_doors.get(i).copied().unwrap_or(false)
    }
}

/// An opening in the terrain and the street surface: its ring and the floor under it.
#[derive(Clone, Debug, PartialEq)]
pub struct DeckOpening {
    pub ring: Vec<[f64; 2]>,
    pub floor_y: f64,
}

/// A region (plan ring, height span) where a deck runs under the ground.
#[derive(Clone, Debug, PartialEq)]
pub struct UndergroundRegion {
    pub ring: Vec<[f64; 2]>,
    pub y0: f64,
    pub y1: f64,
}

impl Decks {
    /// (x, z, y) is in a region where a deck runs under the ground.
    pub fn is_underground(&self, x: f64, z: f64, y: f64) -> bool {
        self.underground.iter().any(|u| (u.y0..=u.y1).contains(&y) && point_in_ring(x, z, &u.ring))
    }
}

/// Immutable map geometry. Each simulation world needs its own collider
/// handles, but all can reference the same cooked triangle meshes and BVHs.
#[derive(Default)]
pub struct InstalledDecks {
    layout: Decks,
    colliders: Vec<Collider>,
    shafts: Vec<crate::lift::ShaftDef>,
}

impl InstalledDecks {
    /// Precomputed interactive station elevator shafts (`landing_doors == true`).
    pub fn shafts(&self) -> &[crate::lift::ShaftDef] {
        &self.shafts
    }
}

impl std::ops::Deref for InstalledDecks {
    type Target = Decks;
    fn deref(&self) -> &Decks { &self.layout }
}

impl Decks {
    /// The vertical spans of a prism from `base_y` to `top_y` left by the cuts
    /// that reach its footprint centroid (`ax`, `az`).
    pub fn spans(&self, ax: f64, az: f64, base_y: f64, top_y: f64) -> Vec<(f64, f64)> {
        let mut spans = vec![(base_y, top_y)];
        for c in &self.cuts {
            if (ax - c.centre[0]).hypot(az - c.centre[1]) > c.radius_m {
                continue;
            }
            let mut next = Vec::with_capacity(spans.len() + 1);
            for (a, b) in spans {
                if c.y1 <= a || c.y0 >= b {
                    next.push((a, b));
                    continue;
                }
                if c.y0 > a {
                    next.push((a, c.y0));
                }
                if c.y1 < b {
                    next.push((c.y1, b));
                }
            }
            spans = next;
        }
        spans.retain(|(a, b)| b - a > 0.01);
        spans
    }
}

impl BuildingSet {
    pub fn new(buildings: Vec<Footprint>, ground_lift_m: f64) -> Self {
        let mut by_tile: HashMap<TileKey, Vec<u32>> = HashMap::new();
        for (i, b) in buildings.iter().enumerate() {
            if b.ring.len() < 3 {
                continue;
            }
            let n = b.ring.len() as f64;
            let cx = b.ring.iter().map(|p| p[0]).sum::<f64>() / n;
            let cz = b.ring.iter().map(|p| p[1]).sum::<f64>() / n;
            by_tile.entry(TileKey::of(cx, cz)).or_default().push(i as u32);
        }
        Self { buildings, by_tile, ground_lift_m, decks: Arc::default(), separate: false, solids: Vec::new(), late_gate: Arc::new(AtomicBool::new(false)) }
    }

    /// The same buildings with these solid sources (solids.rs), asked in this
    /// order (at most 255: a box's collider names its source in a byte).
    pub fn with_solids(mut self, sources: Vec<Arc<dyn SolidSource>>) -> Self {
        assert!(sources.len() < u8::MAX as usize, "too many solid sources");
        self.solids = sources;
        self
    }

    /// Each solid source's name, in `solids` order.
    pub fn solid_names(&self) -> Vec<&'static str> {
        self.solids.iter().map(|s| s.name()).collect()
    }

    /// Let the late solid sources answer (a world whose tiles may change when they arrive).
    pub fn open_late_solids(&self) {
        self.late_gate.store(true, Ordering::Relaxed);
    }

    /// Every solid source has its inputs (a late one: once they arrived), or the late ones are shut out.
    pub fn solids_ready(&self) -> bool {
        let open = self.late_gate.load(Ordering::Relaxed);
        self.solids.iter().all(|s| (s.late() && !open) || s.ready())
    }

    /// Every source's inputs for tile `key` have arrived (a late one only while the gate is open).
    pub fn solids_ready_for(&self, key: TileKey) -> bool {
        let open = self.late_gate.load(Ordering::Relaxed);
        self.solids.iter().all(|s| (s.late() && !open) || s.ready_for(key))
    }

    /// The solids of tile `key` from every source (a late one only while the gate is open).
    pub fn solids_in(&self, key: TileKey) -> TileSolids {
        let mut out = TileSolids::default();
        if self.solids.is_empty() {
            return out;
        }
        let ids = self.by_tile.get(&key).map_or(&[][..], |v| v.as_slice());
        let open = self.late_gate.load(Ordering::Relaxed);
        let mut ms = Vec::with_capacity(self.solids.len());
        for (i, s) in self.solids.iter().enumerate() {
            let t = Instant::now();
            if !(s.late() && !open) {
                out.append(s.tile(key, ids));
                out.box_source.resize(out.boxes.len(), i as u8);
            }
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        out.source_ms = ms;
        out
    }

    /// (`--enterable-houses`) each building's prism its own collider, so one can be
    /// set aside while it stands open (off: a tile's prisms are one collider, as before).
    pub fn with_separate_prisms(mut self, on: bool) -> Self {
        self.separate = on;
        self
    }

    /// The same buildings with landmark decks (their lifts, the prisms they open).
    pub fn with_decks(mut self, decks: Decks) -> Self {
        let shafts = crate::lift::ShaftDef::from_lifts(&decks.lifts, &decks.lift_landing_doors);
        self.decks = Arc::new(InstalledDecks { colliders: deck_colliders(&decks), shafts, layout: decks });
        self
    }

    /// Remove the footprint records the renderer omits at tunnel mouths.
    /// Retain city record indices so landmark replacements still address the same buildings.
    pub fn open_tunnel_approaches(&mut self, structures: Option<&eo_structures::StructureWorld>) {
        let Some(w) = structures.filter(|w| !w.terrain_cuts().is_empty()) else { return };
        let rings = self.buildings.iter().map(|b| b.ring.as_slice()).collect::<Vec<_>>();
        let omitted = w.buildings_over_cuts(&rings);
        for bucket in self.by_tile.values_mut() {
            bucket.retain(|&i| omitted.binary_search(&(i as usize)).is_err());
        }
    }

    /// Every merged building of the city (`City::buildings`).
    pub fn from_city(city: &eo_data::City, ground_lift_m: f64) -> Self {
        let b = city
            .buildings
            .iter()
            .map(|b| Footprint { ring: b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect(), height: b.height as f64 })
            .collect();
        Self::new(b, ground_lift_m)
    }

    pub fn empty() -> Self {
        Self::new(vec![], 0.0)
    }
}

/// An analytic copy of one prism (the JS controller's `exteriorBuildingBlocked`
/// guard reads these, not the collider).
#[derive(Clone, Debug)]
pub struct Prism {
    /// The building's index in the set.
    pub building: u32,
    pub ring: Vec<[f64; 2]>,
    pub base_y: f64,
    pub top_y: f64,
    pub min: [f64; 2],
    pub max: [f64; 2],
}

/// The tile's ground samples, so the floor under any point is the collider's own surface.
#[derive(Clone, Debug)]
pub struct TileHeights {
    pub origin: [f64; 2],
    pub spacing: f64,
    pub n: usize,
    /// Row-major by z then x: `h[iz * n + ix]`.
    pub h: Vec<f32>,
    /// The cut reference floor by cell (row-major z then x). Open cuts
    /// use the sampled terrain heights. Inside a portal opening this is
    /// the query fallback. Outside cuts the value is NaN.
    pub cut: Vec<f32>,
    /// Cells replaced by terrain triangles clipped at the cut or canopy.
    removed: Vec<bool>,
    canopy_rings: Vec<Vec<[f64; 2]>>,
    open_rings: Vec<(Vec<[f64; 2]>, f64)>,
}

impl TileHeights {
    /// Height of the heightfield triangle under (x, z) (parry's default split:
    /// the diagonal runs from (x0, z1) to (x1, z0)).
    pub fn height_at(&self, x: f64, z: f64) -> Option<f64> {
        let fx = (x - self.origin[0]) / self.spacing;
        let fz = (z - self.origin[1]) / self.spacing;
        let cells = (self.n - 1) as f64;
        if !(fx >= 0.0 && fz >= 0.0 && fx <= cells && fz <= cells) {
            return None;
        }
        let j = (fx.floor() as usize).min(self.n - 2);
        let i = (fz.floor() as usize).min(self.n - 2);
        let cell = i * (self.n - 1) + j;
        if self.removed.get(cell) == Some(&true) && ((self.canopy_rings.is_empty() && self.open_rings.is_empty())
            || self.canopy_rings.iter().any(|ring| point_in_ring(x, z, ring))) {
            return Some(self.cut[cell] as f64);
        }
        let u = fx - j as f64;
        let v = fz - i as f64;
        let y = |iz: usize, ix: usize| self.h[iz * self.n + ix] as f64;
        let (y00, y10, y01, y11) = (y(i, j), y(i + 1, j), y(i, j + 1), y(i + 1, j + 1));
        let terrain = if u + v <= 1.0 { y00 + (y01 - y00) * u + (y10 - y00) * v } else { y11 + (y10 - y11) * (1.0 - u) + (y01 - y11) * (1.0 - v) };
        Some(if self.removed.get(cell) == Some(&true) {
            self.open_rings.iter().filter(|(ring, _)| point_in_ring(x, z, ring)).map(|(_, floor)| *floor).fold(terrain, f64::min)
        } else { terrain })
    }
}

/// A tile cooked off-thread, ready to insert. (`Clone` shares the
/// collider shapes, so one cooked tile can be inserted in many worlds.)
#[derive(Clone)]
pub struct BuiltTile {
    pub key: TileKey,
    pub colliders: Vec<Collider>,
    /// (`BuildingSet::separate`) each building's own prism collider: (building, index in `colliders`).
    pub building_colliders: Vec<(u32, usize)>,
    pub heights: Arc<TileHeights>,
    pub prisms: Arc<Vec<Prism>>,
    pub cook_ms: f64,
    pub triangles: usize,
    /// The solid boxes (props, kit parts) its compound colliders hold (solids.rs).
    pub solid_boxes: usize,
    /// The drawn solids' triangles (a landmark's meshes) in its trimesh, and
    /// the time each solid source took to give them (ms, `BuildingSet::solids` order).
    pub solid_triangles: usize,
    pub solid_source_ms: Vec<f64>,
    /// A late solid source was not ready when it was cooked: cooked again and
    /// swapped in once it is (`CollisionWorld::pump`).
    pub incomplete: bool,
    /// (`--breakaway-props`) the props among its boxes that can give way (breakaway.rs).
    pub breakables: Arc<crate::breakaway::Cooked>,
}

fn v3(p: [f64; 3]) -> Vector {
    Vector::new(p[0] as f32, p[1] as f32, p[2] as f32)
}

/// the heightfield's sample spacing. At scale 1 the JS's 4 m: a
/// 128 m tile's lattice holds every node of the 8 m elevation grid, so the
/// collider follows the bilinear terrain's creases exactly. On a scaled plan
/// the grid's cells are 8 x s m; the spacing is the largest of 4, 2, 1 m that
/// divides both the tile and the scaled cell (2 m at 1.25: 10 m cells), so the
/// lattice holds the grid's nodes again (the feet would otherwise sink up to
/// 0.2 m under a crease the lattice cuts across).
pub fn heightfield_spacing_m() -> f64 {
    let base = tuning::world::HEIGHTFIELD_SPACING_M;
    let cell = 8.0 * eo_data::groundscale::scale();
    [base, base / 2.0, base / 4.0]
        .into_iter()
        .find(|sp| (TILE_SIZE_M / sp).fract().abs() < 1e-9 && ((cell / sp) - (cell / sp).round()).abs() < 1e-9)
        .unwrap_or(base / 4.0)
}

/// the elevation grid's surveyed origin (sf-elevation.bin.gz header,
/// originX / originZ; a whole number of 8 m cells).
pub const ELEVATION_ORIGIN_SURVEYED_M: [f64; 2] = [-9872.0, -7512.0];

/// where the lattice starts past a multiple of its spacing (x, z), so it
/// holds the grid's nodes. The nodes are cell centres, origin + (i + 0.5) x
/// cell: at scale 1 on the 4 m lattice (offset 0, as before); at 1.25 they fall
/// 5 m past a multiple of 10 m, which a lattice from the tile corner missed
/// (Mount Vernon Avenue's 0.200 m spot): the 2 m lattice starts 1 m in.
pub fn heightfield_offset_m() -> [f64; 2] {
    let (sp, s) = (heightfield_spacing_m(), eo_data::groundscale::scale());
    ELEVATION_ORIGIN_SURVEYED_M.map(|o| {
        let r = (o * s + 4.0 * s).rem_euclid(sp);
        if r.abs() < 1e-9 || (sp - r).abs() < 1e-9 { 0.0 } else { r }
    })
}

/// Sample modified terrain on the elevation grid the city draws, then subdivide
/// its two triangles onto the physics lattice. Unmodified terrain retains its
/// normal height sampling. Adjacent physics tiles use the same survey origin.
fn shape_open_cut_ground(heights: &mut [f32], n: usize, origin: [f64; 2], spacing: f64,
    cell: f64, reach: f64, cuts: &[&eo_structures::TerrainCut], ground: &dyn GroundProvider) {
    let scale = eo_data::groundscale::scale();
    let first = ELEVATION_ORIGIN_SURVEYED_M.map(|v| v * scale + cell * 0.5);
    let base = [0, 1].map(|i| first[i] + ((origin[i] - first[i]) / cell).floor() * cell);
    let span = (n - 1) as f64 * spacing;
    let dims = [0, 1].map(|i| ((origin[i] + span - base[i]) / cell).floor() as usize + 2);
    let mut vertices = Vec::with_capacity(dims[0] * dims[1]);
    for iz in 0..dims[1] {
        for ix in 0..dims[0] {
            let (x, z) = (base[0] + ix as f64 * cell, base[1] + iz as f64 * cell);
            let y = ground.ground_y(x, z) as f32;
            let lowered = eo_structures::cut_ground::terrain_cut_floor(cuts, x, z, reach)
                .map_or(y, |floor| y.min(floor as f32));
            vertices.push((lowered, lowered < y));
        }
    }
    for (k, height) in heights.iter_mut().enumerate() {
        let x = (origin[0] - base[0] + (k % n) as f64 * spacing) / cell;
        let z = (origin[1] - base[1] + (k / n) as f64 * spacing) / cell;
        let j = z.floor() as usize * dims[0] + x.floor() as usize;
        let (u, v) = (x.fract() as f32, z.fract() as f32);
        let (ids, weights) = if u + v <= 1.0 {
            ([j, j + 1, j + dims[0]], [1.0 - u - v, u, v])
        } else {
            ([j + dims[0] + 1, j + dims[0], j + 1], [u + v - 1.0, 1.0 - u, 1.0 - v])
        };
        if ids.iter().any(|&i| vertices[i].1) {
            // Difference form keeps a flat cut floor exactly at its surveyed height.
            let [a, b, c] = ids.map(|i| vertices[i].0);
            *height = a + (b - a) * weights[1] + (c - a) * weights[2];
        }
    }
}

/// Heightfield spacing matching the rendered 2 m relief lattice (4 steps per
/// 8 m surveyed cell: 2.0 m at 1:1, 2.5 m at 1.25x).
pub fn relief_spacing_m() -> f64 {
    2.0 * eo_data::groundscale::scale()
}

/// Two triangles of the ground share an edge that is not there to feel. Without this a body that
/// slides over it is struck from the side or below, and one a car pushes along springs metres up.
/// The street has the same ([`surface_collider`]). Part of `--struck-people`.
fn ground_edges(smooth: bool) -> rapier3d::parry::shape::HeightFieldFlags {
    if smooth { rapier3d::parry::shape::HeightFieldFlags::FIX_INTERNAL_EDGES } else { rapier3d::parry::shape::HeightFieldFlags::empty() }
}

/// Cook one tile: heightfield, building prisms, provider surface. Pure; runs on any thread.
pub fn cook_tile(key: TileKey, ground: &dyn GroundProvider, buildings: &BuildingSet) -> BuiltTile {
    let t = Instant::now();
    let (tx0, tz0) = key.origin();
    let (spacing, cells, x0, z0) = if let Some(sp) = ground.tile_spacing_m(key).filter(|sp| sp.is_finite() && *sp > 0.25) {
        // Align the tile's heightfield directly to the elevation/relief lattice
        // (`ELEVATION_ORIGIN_SURVEYED_M * s + 4 * s + k * sp`) so every relief
        // vertex and 8 m/10 m grid node lands on an exact heightfield sample.
        let s = eo_data::groundscale::scale();
        let first = ELEVATION_ORIGIN_SURVEYED_M.map(|o| o * s + 4.0 * s);
        let snap = |t0: f64, f0: f64| -> f64 {
            let k = ((t0 - f0) / sp).floor();
            let v = f0 + k * sp;
            if (v + sp - t0).abs() < 1e-9 { t0 } else { v }
        };
        let x0 = snap(tx0, first[0]);
        let z0 = snap(tz0, first[1]);
        let cx = (((tx0 + TILE_SIZE_M - x0) / sp) - 1e-9).ceil().max(1.0) as usize;
        let cz = (((tz0 + TILE_SIZE_M - z0) / sp) - 1e-9).ceil().max(1.0) as usize;
        (sp, cx.max(cz), x0, z0)
    } else {
        let spacing = heightfield_spacing_m();
        // an offset lattice (`heightfield_offset_m`) starts one spacing
        // before the tile and has one cell more, so it still covers the tile
        // (neighbours overlap by a strip of the same surface).
        let off = heightfield_offset_m();
        let shifted = off != [0.0, 0.0];
        let cells = (TILE_SIZE_M / spacing).round() as usize + usize::from(shifted);
        let (x0, z0) = if shifted { (tx0 + off[0] - spacing, tz0 + off[1] - spacing) } else { (tx0, tz0) };
        (spacing, cells, x0, z0)
    };
    let n = cells + 1;
    let span = cells as f64 * spacing;
    let mut h = vec![0f32; n * n];
    for iz in 0..n {
        for ix in 0..n {
            h[iz * n + ix] = ground.ground_y(x0 + ix as f64 * spacing, z0 + iz as f64 * spacing) as f32;
        }
    }
    let mut colliders = vec![];
    let mut triangles = cells * cells * 2;
    // Locate cut cells and preserve the existing heightfield away from tunnels.
    let corner_cut: Vec<Option<f64>> = (0..n * n).map(|k| ground.terrain_cut(x0 + (k % n) as f64 * spacing, z0 + (k / n) as f64 * spacing)).collect();
    let grid_cell = 8.0 * eo_data::groundscale::scale();
    let reach = eo_structures::cut_ground::CUT_REACH_CELLS * grid_cell;
    let border = reach + grid_cell;
    let cuts = ground.terrain_cuts_in([x0 - border, z0 - border], [x0 + span + border, z0 + span + border]);
    if !cuts.is_empty() {
        shape_open_cut_ground(&mut h, n, [x0, z0], spacing, grid_cell, reach, &cuts, ground);
    }
    let sections: Vec<_> = cuts.iter().flat_map(|c| c.sections()).collect();
    let mut cut = vec![];
    let mut removed = vec![];
    let mut edges = vec![];
    if !sections.is_empty() || corner_cut.iter().any(Option::is_some) {
        cut = vec![f32::NAN; cells * cells];
        removed = vec![false; cells * cells];
        for iz in 0..cells {
            for ix in 0..cells {
                let cell = iz * cells + ix;
                let k = iz * n + ix;
                let corners = [k, k + 1, k + n, k + n + 1];
                let floor = corners.iter().filter_map(|&i| corner_cut[i]).fold(f64::INFINITY, f64::min);
                if floor.is_finite() {
                    cut[cell] = floor as f32;
                    removed[cell] = cuts.is_empty(); // A provider with only the historical cut mask.
                }
                let (x, z) = (x0 + ix as f64 * spacing, z0 + iz as f64 * spacing);
                let mut boundary: Option<Vec<[[f64; 3]; 3]>> = None;
                let original = || {
                    let p = corners.map(|i| [x0 + (i % n) as f64 * spacing, f64::from(h[i]), z0 + (i / n) as f64 * spacing]);
                    [[p[0], p[2], p[1]], [p[1], p[2], p[3]]]
                };
                for section in &sections {
                    if !section.intersects([x, z], [x + spacing, z + spacing]) { continue; }
                    let mut next = Vec::new();
                    let mut changed = false;
                    for triangle in boundary.take().unwrap_or_else(|| original().to_vec()) {
                        let Some(polys) = section.shape(triangle) else { next.push(triangle); continue };
                        changed = true;
                        for poly in polys {
                            for j in 1..poly.len()-1 {
                                let tri = [poly[0], poly[j], poly[j+1]];
                                let ab = DVec3::from_array(tri[1]) - DVec3::from_array(tri[0]);
                                let ac = DVec3::from_array(tri[2]) - DVec3::from_array(tri[0]);
                                if ab.cross(ac).y > 1e-8 { next.push(tri); }
                            }
                        }
                    }
                    if changed {
                        removed[cell] = true;
                        // Preserve a floor-query fallback inside canopy holes
                        // whose tips may fall between all four lattice corners.
                        cut[cell] = if cut[cell].is_finite() { cut[cell].min(section.floor as f32) } else { section.floor as f32 };
                    }
                    if removed[cell] { boundary = Some(next); }
                }
                if let Some(tris) = boundary { edges.extend(tris); }
            }
        }
    }
    // the deck openings (a station's stairwells): their cells removed, the floor under them answering height queries
    let lattice = ([x0, z0], [x0 + span, z0 + span]);
    let openings: Vec<&DeckOpening> = buildings.decks.openings.iter().filter(|o| ring_meets(&o.ring, lattice.0, lattice.1)).collect();
    if !openings.is_empty() {
        if cut.is_empty() {
            cut = vec![f32::NAN; cells * cells];
            removed = vec![false; cells * cells];
        }
        for iz in 0..cells {
            for ix in 0..cells {
                let (x, z) = (x0 + ix as f64 * spacing, z0 + iz as f64 * spacing);
                let probes = [[x, z], [x + spacing, z], [x, z + spacing], [x + spacing, z + spacing], [x + spacing * 0.5, z + spacing * 0.5]];
                for o in &openings {
                    if probes.iter().any(|p| point_in_ring(p[0], p[1], &o.ring)) {
                        let cell = iz * cells + ix;
                        removed[cell] = true;
                        cut[cell] = if cut[cell].is_finite() { cut[cell].min(o.floor_y as f32) } else { o.floor_y as f32 };
                    }
                }
            }
        }
    }
    // Parry: rows advance along z, columns along x, column-major data.
    let mut data = vec![0f32; n * n];
    for j in 0..n {
        for i in 0..n {
            data[i + j * n] = h[i * n + j];
        }
    }
    let shape = Vector::new(span as f32, 1.0, span as f32);
    let hf = if cut.is_empty() {
        ColliderBuilder::heightfield_with_flags(Array2::new(n, n, data), shape, ground_edges(crate::people_contact::struck_people())) // span
    } else {
        // parry's cells: row i along z, column j along x.
        let mut field = HeightField::with_flags(Array2::new(n, n, data), shape, ground_edges(crate::people_contact::struck_people()));
        for iz in 0..cells {
            for ix in 0..cells {
                if removed[iz * cells + ix] {
                    field.set_cell_status(iz, ix, HeightFieldCellStatus::CELL_REMOVED);
                    triangles -= 2;
                }
            }
        }
        ColliderBuilder::new(SharedShape::new(field))
    };
    let hf = hf
        .translation(Vector::new((x0 + span / 2.0) as f32, 0.0, (z0 + span / 2.0) as f32))
        .friction(tuning::world::TERRAIN_FRICTION)
        .collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And))
        .build();
    colliders.push(hf);
    triangles += edges.len();
    if let Some(collider) = surface_collider(&edges, [x0 + span * 0.5, z0 + span * 0.5], layer::WORLD | layer::STREET) {
        colliders.push(collider);
    }
    let canopy_rings = cuts.iter().filter(|c| c.canopy).map(|c| c.ring.clone()).chain(openings.iter().map(|o| o.ring.clone())).collect();
    // The floor is part of the same single-precision shape as the heightfield.
    let open_rings = cuts.iter().filter(|c| !c.canopy).map(|c| (c.ring.clone(), f64::from(c.floor as f32))).collect();
    let heights = Arc::new(TileHeights { origin: [x0, z0], spacing, n, h, cut, removed, canopy_rings, open_rings });

    // The drawn solids besides the ground, the street and the prisms (solids.rs),
    // first: a kit building's prism takes its span from them.
    let solids = buildings.solids_in(key);
    let spans: HashMap<u32, (f64, f64)> = solids.spans.iter().map(|&(b, lo, hi)| (b, (lo, hi))).collect();
    // Building prisms.
    let mut prisms = vec![];
    let mut building_colliders = vec![];
    let mut verts: Vec<Vector> = vec![];
    let mut tris: Vec<[u32; 3]> = vec![];
    let (cx, cz) = (tx0 + TILE_SIZE_M / 2.0, tz0 + TILE_SIZE_M / 2.0); // the tile, not the lattice
    if let Some(ids) = buildings.by_tile.get(&key) {
        let mut ear = earcut::Earcut::<f64>::new();
        let mut tri_out: Vec<u32> = vec![];
        for &id in ids {
            let b = &buildings.buildings[id as usize];
            let ring = &b.ring;
            let n = ring.len();
            if n < 3 || !(b.height > 0.0) {
                continue;
            }
            let ax = ring.iter().map(|p| p[0]).sum::<f64>() / n as f64;
            let az = ring.iter().map(|p| p[1]).sum::<f64>() / n as f64;
            let mut lo = ground.ground_y(ax, az);
            let mut hi = lo;
            for p in ring {
                let g = ground.ground_y(p[0], p[1]);
                lo = lo.min(g);
                hi = hi.max(g);
            }
            let (mut base_y, mut top_y) = (lo - tuning::world::BUILDING_SKIRT_M, hi + buildings.ground_lift_m + b.height);
            // (`--no-kit-prisms` off) the kit's drawn floor and top: down to the lower of
            // the drawn floor and the ground's skirt, up to the drawn top
            if let Some(&(floor, top)) = spans.get(&id).filter(|s| s.0.is_finite() && s.1 > s.0) {
                base_y = base_y.min(floor);
                top_y = top;
            }
            tri_out.clear();
            ear.earcut(ring.iter().map(|p| [p[0], p[1]]), &[] as &[u32], &mut tri_out);
            if tri_out.is_empty() {
                continue;
            }
            let mut min = [f64::MAX; 2];
            let mut max = [f64::MIN; 2];
            for p in ring {
                min[0] = min[0].min(p[0]);
                min[1] = min[1].min(p[1]);
                max[0] = max[0].max(p[0]);
                max[1] = max[1].max(p[1]);
            }
            // landmark access: a deck inside the footprint opens the prism there.
            let spans = if buildings.decks.cuts.is_empty() { vec![(base_y, top_y)] } else { buildings.decks.spans(ax, az, base_y, top_y) };
            // (`separate`) this building's triangles start here
            let (v_from, t_from) = (verts.len(), tris.len());
            for (base_y, top_y) in spans {
                let base = verts.len() as u32;
                for y in [base_y, top_y] {
                    for p in ring {
                        verts.push(Vector::new((p[0] - cx) as f32, y as f32, (p[1] - cz) as f32));
                    }
                }
                let nn = n as u32;
                for t in tri_out.chunks_exact(3) {
                    // Floor and roof; Rapier's trimesh is two-sided for queries.
                    tris.push([base + t[0], base + t[1], base + t[2]]);
                    tris.push([base + nn + t[2], base + nn + t[1], base + nn + t[0]]);
                }
                for e in 0..nn {
                    let a = e;
                    let b2 = (e + 1) % nn;
                    tris.push([base + a, base + b2, base + nn + b2]);
                    tris.push([base + a, base + nn + b2, base + nn + a]);
                }
                prisms.push(Prism { building: id, ring: ring.clone(), base_y, top_y, min, max });
            }
            if buildings.separate && tris.len() > t_from {
                let vs: Vec<Vector> = verts.drain(v_from..).collect();
                let ts: Vec<[u32; 3]> = tris.drain(t_from..).map(|t| t.map(|i| i - v_from as u32)).collect();
                triangles += ts.len();
                if let Ok(b) = ColliderBuilder::trimesh(vs, ts) {
                    building_colliders.push((id, colliders.len()));
                    colliders.push(
                        b.translation(Vector::new(cx as f32, 0.0, cz as f32))
                            .friction(tuning::world::BUILDING_FRICTION)
                            .collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And))
                            .build(),
                    );
                }
            }
        }
    }
    if !tris.is_empty() {
        triangles += tris.len();
        if let Ok(b) = ColliderBuilder::trimesh(verts, tris) {
            colliders.push(
                b.translation(Vector::new(cx as f32, 0.0, cz as f32))
                    .friction(tuning::world::BUILDING_FRICTION)
                    .collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And))
                    .build(),
            );
        }
    }
    if let Some(mut surface) = ground.surface_tile(key) {
        if !buildings.decks.openings.is_empty() {
            // the street surface over a deck opening (a stairwell in the sidewalk) is left out
            let open = |t: &[[f64; 3]; 3]| {
                let c = [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][2] + t[1][2] + t[2][2]) / 3.0];
                buildings.decks.openings.iter().any(|o| point_in_ring(c[0], c[1], &o.ring))
            };
            surface.street.retain(|t| !open(t));
            surface.barrier.retain(|t| !open(t));
        }
        for (list, group) in [(&surface.street, layer::STREET), (&surface.barrier, layer::WORLD)] {
            triangles += list.len();
            add_surface_colliders(&mut colliders, list, [cx, cz], group);
        }
    }
    // the drawn solids: the landmarks' meshes (WORLD, walls flagged) and the boxes (props, kit parts)
    if !solids.triangles.is_empty() {
        triangles += solids.triangles.len();
        let first = colliders.len();
        add_surface_colliders(&mut colliders, &solids.triangles, [cx, cz], layer::WORLD);
        for c in &mut colliders[first..] {
            c.user_data = crate::solids::solid_user_data(None);
        }
    }
    let (boxes, placed) = crate::solids::placed_box_colliders(&solids.boxes, &solids.box_source, [cx, cz], tuning::world::BUILDING_FRICTION);
    let breakables = crate::breakaway::cook(&solids, &placed, colliders.len());
    colliders.extend(boxes);
    BuiltTile {
        key,
        colliders,
        building_colliders,
        heights,
        prisms: Arc::new(prisms),
        cook_ms: t.elapsed().as_secs_f64() * 1e3,
        triangles,
        solid_boxes: solids.boxes.len(),
        solid_triangles: solids.triangles.len(),
        solid_source_ms: solids.source_ms.clone(),
        incomplete: solids.incomplete,
        breakables,
    }
}

struct Queue {
    wanted: Vec<TileKey>,
    center: (f64, f64),
    stop: bool,
}

/// Worker threads that cook requested tiles, nearest first.
pub struct TileCooker {
    shared: Arc<(Mutex<Queue>, Condvar)>,
    rx: Receiver<BuiltTile>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl TileCooker {
    pub fn start(ground: Arc<dyn GroundProvider>, buildings: Arc<BuildingSet>, threads: usize) -> Self {
        let shared = Arc::new((Mutex::new(Queue { wanted: vec![], center: (0.0, 0.0), stop: false }), Condvar::new()));
        let (tx, rx): (Sender<BuiltTile>, Receiver<BuiltTile>) = channel();
        let mut hs = vec![];
        for i in 0..threads.max(1) {
            let shared = shared.clone();
            let tx = tx.clone();
            let ground = ground.clone();
            let buildings = buildings.clone();
            hs.push(
                std::thread::Builder::new()
                    .name(format!("eo-player-tiles-{i}"))
                    .spawn(move || {
                        loop {
                            let key = {
                                let (m, cv) = &*shared;
                                let mut q = m.lock().unwrap();
                                loop {
                                    if q.stop {
                                        return;
                                    }
                                    if !q.wanted.is_empty() {
                                        let (cx, cz) = q.center;
                                        let mut best = 0;
                                        for (k, t) in q.wanted.iter().enumerate() {
                                            if t.distance_to(cx, cz) < q.wanted[best].distance_to(cx, cz) {
                                                best = k;
                                            }
                                        }
                                        break q.wanted.swap_remove(best);
                                    }
                                    q = cv.wait(q).unwrap();
                                }
                            };
                            let built = cook_tile(key, &*ground, &buildings);
                            if tx.send(built).is_err() {
                                return;
                            }
                        }
                    })
                    .expect("spawn tile cooker"),
            );
        }
        Self { shared, rx, threads: hs }
    }

    fn request(&self, keys: &[TileKey], center: (f64, f64)) {
        let (m, cv) = &*self.shared;
        let mut q = m.lock().unwrap();
        q.center = center;
        for k in keys {
            if !q.wanted.contains(k) {
                q.wanted.push(*k);
            }
        }
        cv.notify_all();
    }

    fn cancel_except(&self, keep: &HashSet<TileKey>) {
        let (m, _) = &*self.shared;
        m.lock().unwrap().wanted.retain(|k| keep.contains(k));
    }
}

impl Drop for TileCooker {
    fn drop(&mut self) {
        {
            let (m, cv) = &*self.shared;
            m.lock().unwrap().stop = true;
            cv.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

struct Resident {
    colliders: Vec<ColliderHandle>,
    /// Cooked before a late solid source was ready (`BuiltTile::incomplete`).
    incomplete: bool,
    /// (`BuildingSet::separate`) each building's prism collider.
    buildings: Vec<(u32, ColliderHandle)>,
    heights: Arc<TileHeights>,
    prisms: Arc<Vec<Prism>>,
}

#[derive(Clone, Debug, Default)]
pub struct StreamStats {
    pub tiles_inserted: usize,
    pub tiles_removed: usize,
    pub tiles_resident: usize,
    pub triangles_resident: usize,
    pub cook_ms_total: f64,
    pub cook_ms_max: f64,
    /// Longest owner-thread time spent inserting or removing tiles in one pump.
    pub pump_ms_max: f64,
    /// Longest single tile insertion / removal on the owner thread.
    pub insert_ms_max: f64,
    pub remove_ms_max: f64,
    /// Solid boxes (props, kit parts) in the tiles inserted (solids.rs).
    pub solid_boxes_inserted: usize,
    /// The drawn solids' triangles in the tiles inserted, and the cook time
    /// each solid source took over them (ms, `BuildingSet::solids` order).
    pub solid_triangles_inserted: usize,
    pub solid_source_ms: Vec<f64>,
    /// Tiles cooked again and swapped in once a late solid source was ready.
    pub tiles_refreshed: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct RayHit {
    pub distance: f64,
    pub point: DVec3,
    pub normal: DVec3,
    pub collider: ColliderHandle,
    pub vehicle: bool,
}

/// where a world's tiles come from when it does not cook its own: a
/// server cooks each tile once and every player's world inserts a copy
/// (`BuiltTile::clone` shares the shapes).
pub trait TileFeed: Send + Sync {
    /// The cooked tile if it is ready; else None, and the tile is queued
    /// (nearest `center` first).
    fn fetch(&self, key: TileKey, center: (f64, f64)) -> Option<BuiltTile>;

    /// Request a tile without moving the caller's current collision world.
    /// Shared feeds may check availability without copying the tile.
    fn prefetch(&self, key: TileKey, center: (f64, f64)) -> bool {
        self.fetch(key, center).is_some()
    }
}

struct OpenBuilding {
    id: u32,
    ring: Vec<[f64; 2]>,
    floor: f64,
    top: f64,
}

/// The Rapier world plus the tile stream.
pub struct CollisionWorld {
    pub walking_bodies: crate::people_contact::WalkingBodies,
    pub dog_bodies: crate::dog_contact::DogBodies,
    pub contact_traffic: crate::traffic_contact::ContactTraffic,
    pub physics: PhysicsWorld,
    pub ground: Arc<dyn GroundProvider>,
    pub buildings: Arc<BuildingSet>,
    cooker: Option<TileCooker>, // None when fed
    feed: Option<Arc<dyn TileFeed>>, // net
    resident: HashMap<TileKey, Resident>,
    requested: HashSet<TileKey>,
    pending: Vec<BuiltTile>,
    pub stats: StreamStats,
    /// At most this many tiles are inserted per pump (the rest wait a frame).
    pub insert_per_pump: usize,
    /// LOCKSTEP: what the world holds at each fixed step is a function of
    /// where the body has been, never of how fast the cookers ran. `pump`
    /// then only requests and collects cooked tiles; `ensure_step_tiles`
    /// (before every authoritative step) inserts the tiles within
    /// `STEP_RADIUS_M`, waiting for a cook that is late, and drops the tiles
    /// past `DROP_RADIUS_M`, both in key order (with several levels, on the
    /// canonical schedule: `pump_canonical`). A client and the server
    /// stepping the same inputs, or a client replaying them after a
    /// correction, see the same colliders however loaded the machine is.
    pub lockstep: bool,
    /// Longest wait for a late cook in `ensure_step_tiles`, ms, and how many
    /// steps waited at all.
    pub step_wait_ms_max: f64,
    pub step_waits: u64,
    /// Removed tiles go here to be freed on another thread (None when fed: shared shapes are freed in place).
    graveyard: Option<Sender<(Vec<Collider>, Arc<TileHeights>, Arc<Vec<Prism>>)>>,
    /// The ground has walkable surfaces over others (`GroundProvider::multi_level`).
    multi_level: bool,
    /// The moored boats this world floats (harbour.rs; None: no boats).
    pub harbour: Option<crate::harbour::Harbour>,
    pub water_motion: Option<crate::water::WaterMotion>,
    /// (`--enterable-houses`) the buildings standing open: their shells' colliders.
    open: HashMap<u32, Vec<ColliderHandle>>,
    /// The open buildings' outlines and lowest floors: inside one the building owns the
    /// ground (its storey below the terrain on a sloping lot; `open_ground_at`).
    open_ground: Vec<OpenBuilding>,
    /// Resident tiles asked to be cooked again now that a late solid source is ready.
    refreshing: HashSet<TileKey>,
    /// Those cooked again, waiting to be swapped in (out of `pending`, which drops resident keys).
    refreshed: Vec<BuiltTile>,
    /// (`--car-damage`; off in every world until its owner turns it on) the cars' crash
    /// record: what each step's car-to-car contacts cost (damage.rs).
    pub damage: crate::damage::CarDamage,
    /// (`--breakaway-props`; off in every world until its owner turns it on) the props a car
    /// can knock loose, and those that are (breakaway.rs).
    pub breakaway: crate::breakaway::Breakaway,
}

/// The `user_data` of a `MovableBox`'s collider: it moves, so a body inside an open
/// building meets it (`meets_inside`). Clear of the drawn solids' mark and source bits.
const MOVABLE_USER_DATA: u128 = 0x4d4f_5645; // "MOVE"
/// A movable box a camera sees through: a fare gate's clear leaf.
const CLEAR_USER_DATA: u128 = 0x434c_4541; // "CLEA"
const GUARD_USER_DATA: u128 = 0x4755_5244; // "GURD"

/// The camera looks through it: a clear leaf, and a guard over its drawn rail.
fn unseen(c: &Collider) -> bool {
    c.user_data == CLEAR_USER_DATA || c.user_data == GUARD_USER_DATA
}

/// The pace at which a body steps out of the way of a leaf it asked for (m/s).
pub const GIVE_WAY_MPS: f64 = 0.8;

/// Where a box stands: centre, half extents, yaw. For leaves that must not swing into a body.
#[derive(Clone, Copy, Debug)]
pub struct BoxPose {
    pub centre: DVec3,
    pub half: DVec3,
    pub yaw: f64,
}

impl BoxPose {
    /// Level distance from a standing body's feet to the box (negative inside), if they share its height.
    pub fn distance(&self, feet: DVec3) -> Option<f64> {
        let body = 2.0 * (tuning::capsule::RADIUS_M + tuning::capsule::HALF_HEIGHT_M);
        if feet.y >= self.centre.y + self.half.y - 0.02 || feet.y + body <= self.centre.y - self.half.y {
            return None;
        }
        let d = glam::DQuat::from_rotation_y(-self.yaw) * (feet - self.centre);
        let (x, z) = (d.x.abs() - self.half.x, d.z.abs() - self.half.z);
        Some(if x > 0.0 || z > 0.0 { x.max(0.0).hypot(z.max(0.0)) } else { x.max(z) })
    }

    /// Whether moving here from `from` brings the box further into the body at `feet`.
    pub fn enters(&self, from: &BoxPose, feet: DVec3) -> bool {
        self.distance(feet)
            .is_some_and(|d| d < tuning::capsule::RADIUS_M && d < from.distance(feet).unwrap_or(f64::INFINITY) - 1e-9)
    }

    /// The level way from the box to a body at `feet`: the way to step back from a leaf.
    pub fn away(&self, feet: DVec3) -> DVec3 {
        let turn = glam::DQuat::from_rotation_y(self.yaw);
        let d = turn.inverse() * (feet - self.centre);
        let out = turn * DVec3::new(d.x - d.x.clamp(-self.half.x, self.half.x), 0.0, d.z - d.z.clamp(-self.half.z, self.half.z));
        out.try_normalize().unwrap_or_else(|| turn * DVec3::Z * d.z.signum())
    }

    /// The upright, axis-aligned box round it.
    pub fn bounds(&self) -> (DVec3, DVec3) {
        let (s, c) = self.yaw.sin_cos();
        let e = DVec3::new(c.abs() * self.half.x + s.abs() * self.half.z, self.half.y, s.abs() * self.half.x + c.abs() * self.half.z);
        (self.centre - e, self.centre + e)
    }
}

/// A freestanding box whose pose can change without recooking its city tile.
/// Its dimensions and transform are expressed in world metres and radians.
pub struct MovableBox(ColliderHandle);

impl MovableBox {
    pub fn new(world: &mut CollisionWorld, half: DVec3, center: DVec3, yaw: f64) -> Self {
        let shape = ColliderBuilder::cuboid(half.x as f32, half.y as f32, half.z as f32)
            .position(Self::pose(center, yaw))
            .collision_groups(InteractionGroups::new(
                layer::WORLD,
                Group::ALL,
                InteractionTestMode::And,
            ))
            .user_data(MOVABLE_USER_DATA)
            .build();
        Self(world.physics.insert_collider(shape, None))
    }

    /// Of clear glass: solid to a body, and nothing to the camera behind it.
    pub fn clear(self, world: &mut CollisionWorld) -> Self {
        if let Some(c) = world.physics.colliders.get_mut(self.0) {
            c.user_data = CLEAR_USER_DATA;
        }
        self
    }

    fn pose(center: DVec3, yaw: f64) -> Pose {
        Pose::from_parts(
            Vector::new(center.x as f32, center.y as f32, center.z as f32),
            Rotation::from_rotation_y(yaw as f32),
        )
    }

    pub fn move_to(&self, world: &mut CollisionWorld, center: DVec3, yaw: f64) {
        world.physics.colliders[self.0].set_position(Self::pose(center, yaw));
    }

    /// Take the box out of the world.
    pub fn remove(self, world: &mut CollisionWorld) {
        world.physics.remove_collider(self.0);
    }
}

fn new_physics(decks: &InstalledDecks) -> PhysicsWorld {
    let mut physics = PhysicsWorld::new();
    physics.gravity = Vector::new(0.0, -tuning::GRAVITY_MPS2 as f32, 0.0);
    physics.integration_parameters.dt = tuning::FIXED_STEP_S as f32;
    physics.integration_parameters.num_solver_iterations = tuning::SOLVER_ITERATIONS;
    // landmark access: every deck, from the start, in the same order on every world.
    for collider in &decks.colliders {
        physics.insert_collider(collider.clone(), None);
    }
    physics
}

/// Cook the faces around a nearby origin to preserve precision. Adjacent
/// triangles on a road or floor share an edge; a chassis contacting that
/// edge should receive the surface normal, from either side of a deck.
fn surface_collider<'a>(faces: impl IntoIterator<Item = &'a [[f64; 3]; 3]>, centre: [f64; 2], group: Group) -> Option<Collider> {
    // Vertices and queries must subtract the same origin that Rapier stores.
    // Rounding only the pose shifts the whole floor away from its drawn edge.
    let centre = centre.map(|coordinate| f64::from(coordinate as f32));
    let faces = faces.into_iter();
    let count = faces.size_hint().0;
    let mut vertices = Vec::with_capacity(count * 3);
    let mut indices = Vec::with_capacity(count);
    for face in faces {
        let i = vertices.len() as u32;
        vertices.extend(face.map(|p| v3([p[0] - centre[0], p[1], p[2] - centre[1]])));
        indices.push([i, i + 1, i + 2]);
    }
    if indices.is_empty() {
        return None;
    }
    let flags = if group.intersects(layer::STREET) {
        rapier3d::parry::shape::TriMeshFlags::FIX_INTERNAL_EDGES_TWO_SIDED
    } else {
        Default::default()
    };
    let mesh = ColliderBuilder::trimesh_with_flags(vertices, indices, flags).ok()?;
    Some(
        mesh.translation(Vector::new(centre[0] as f32, 0.0, centre[1] as f32))
            .friction(tuning::world::TERRAIN_FRICTION)
            .collision_groups(InteractionGroups::new(
                group,
                Group::ALL,
                InteractionTestMode::And,
            ))
            .build(),
    )
}

fn add_surface_colliders(out: &mut Vec<Collider>, faces: &[[[f64; 3]; 3]], centre: [f64; 2], group: Group) {
    if group != layer::WORLD {
        out.extend(surface_collider(faces, centre, group));
        return;
    }
    let (walls, other): (Vec<_>, Vec<_>) = faces.iter().partition(|face| {
        let [a, b, c] = face.map(DVec3::from_array);
        let n = (b - a).cross(c - a);
        // A vertical plane has no projected area in plan. Allow rounding of
        // surveyed vertices to f32 during the geometry bake.
        n.y * n.y <= 1e-10 * n.length_squared()
    });
    out.extend(surface_collider(other, centre, group));
    out.extend(surface_collider(walls, centre, group | layer::VERTICAL_FACE));
}

pub(crate) fn wheel_supports_contact(_: ColliderHandle, collider: &Collider) -> bool {
    !collider.collision_groups().memberships.contains(layer::VERTICAL_FACE)
}

/// The decks' colliders: per part a walkable trimesh (STREET), a barrier
/// trimesh and a guard's (WORLD), each about its own centre (f32 holds the city to a millimetre).
pub fn deck_colliders(decks: &Decks) -> Vec<Collider> {
    let mut out = vec![];
    for part in &decks.parts {
        let floors = if part.building_floor { layer::WORLD | layer::STREET } else { layer::STREET };
        for (list, group) in [(&part.walk, floors), (&part.barrier, layer::WORLD), (&part.guard, layer::WORLD)] {
            if list.is_empty() {
                continue;
            }
            let first = out.len();
            let n = (list.len() * 3) as f64;
            let cx = list.iter().flatten().map(|p| p[0]).sum::<f64>() / n;
            let cz = list.iter().flatten().map(|p| p[2]).sum::<f64>() / n;
            add_surface_colliders(&mut out, list, [cx, cz], group);
            if std::ptr::eq(list, &part.guard) {
                out[first..].iter_mut().for_each(|c| c.user_data = GUARD_USER_DATA);
            }
        }
    }
    out
}

impl CollisionWorld {
    pub fn new(ground: Arc<dyn GroundProvider>, buildings: Arc<BuildingSet>, threads: usize) -> Self {
        let physics = new_physics(&buildings.decks);
        let cooker = TileCooker::start(ground.clone(), buildings.clone(), threads);
        let (graveyard, rx) = channel::<(Vec<Collider>, Arc<TileHeights>, Arc<Vec<Prism>>)>();
        std::thread::Builder::new()
            .name("eo-player-tile-free".into())
            .spawn(move || {
                while let Ok(dead) = rx.recv() {
                    drop(dead);
                }
            })
            .expect("spawn tile graveyard");
        let multi_level = ground.multi_level();
        Self { walking_bodies: Default::default(), dog_bodies: Default::default(), contact_traffic: Default::default(), physics, ground, buildings, cooker: Some(cooker), feed: None, resident: HashMap::new(), requested: HashSet::new(), pending: vec![], stats: StreamStats::default(), insert_per_pump: 1, lockstep: false, step_wait_ms_max: 0.0, step_waits: 0, graveyard: Some(graveyard), multi_level, harbour: None, water_motion: None, open: HashMap::new(), open_ground: Vec::new(), refreshing: HashSet::new(), refreshed: Vec::new(), damage: Default::default(), breakaway: Default::default() }
    }

    /// a world whose tiles come from a shared feed (no threads of its own).
    pub fn fed(ground: Arc<dyn GroundProvider>, buildings: Arc<BuildingSet>, feed: Arc<dyn TileFeed>) -> Self {
        let multi_level = ground.multi_level();
        Self { walking_bodies: Default::default(), dog_bodies: Default::default(), contact_traffic: Default::default(), physics: new_physics(&buildings.decks), ground, buildings, cooker: None, feed: Some(feed), resident: HashMap::new(), requested: HashSet::new(), pending: vec![], stats: StreamStats::default(), insert_per_pump: 1, lockstep: false, step_wait_ms_max: 0.0, step_waits: 0, graveyard: None, multi_level, harbour: None, water_motion: None, open: HashMap::new(), open_ground: Vec::new(), refreshing: HashSet::new(), refreshed: Vec::new(), damage: Default::default(), breakaway: Default::default() }
    }

    /// (x, z, y) is where a deck runs under the ground (a subway station: `Decks::underground`).
    pub fn is_underground(&self, x: f64, z: f64, y: f64) -> bool {
        self.buildings.decks.is_underground(x, z, y)
    }

    /// The ground has walkable surfaces over others (decks, `--structures`):
    /// the level queries pick the surface nearest below a body.
    pub fn multi_level(&self) -> bool {
        // Landmark floors are permanently resident. They affect support
        // queries, while only streamed structures need canonical tile order.
        self.multi_level || !self.buildings.decks.parts.is_empty()
    }

    /// One physics step: the boats' buoyancy and mooring first (harbour.rs), then Rapier's.
    pub fn step_physics(&mut self) {
        if !self.walking_bodies.is_empty() {
            let mut walkers = std::mem::take(&mut self.walking_bodies);
            walkers.step(self);
            self.walking_bodies = walkers;
        }
        if !self.dog_bodies.is_empty() {
            let mut dogs = std::mem::take(&mut self.dog_bodies);
            dogs.step(self);
            self.dog_bodies = dogs;
        }
        if !self.contact_traffic.is_empty() {
            let mut traffic = std::mem::take(&mut self.contact_traffic);
            traffic.step(self);
            self.contact_traffic = traffic;
        }
        if let Some(h) = self.harbour.as_mut() {
            h.apply_in_water(&mut self.physics, crate::tuning::FIXED_STEP_S, self.water_motion.as_ref().filter(|w| w.rigid), Some(self.ground.as_ref()));
        }
        if !self.breakaway.is_idle() {
            let mut props = std::mem::take(&mut self.breakaway);
            props.before_step(self);
            self.breakaway = props;
        }
        if !self.damage.measuring() {
            self.physics.step();
            self.breakaway.after_step(&mut self.physics);
            return;
        }
        // (`--car-damage`) the cars' state before the step, their contacts' cost after it.
        for (id, car, model) in self.contact_traffic.cars() {
            self.damage.name(&self.physics, id, car, model);
        }
        self.damage.before_step(&mut self.physics);
        if self.damage.crumple.on() {
            self.physics.step_with_events(&self.damage.crumple, &());
        } else {
            self.physics.step();
        }
        self.damage.after_step(&self.physics);
        self.damage.crumple.end(&mut self.physics);
        self.breakaway.after_step(&mut self.physics);
    }

    /// Float the boats of `fleet` near the streaming centre on `sea`, the sea's clock at `time` (s).
    pub fn set_harbour(&mut self, fleet: std::sync::Arc<crate::harbour::Fleet>, sea: std::sync::Arc<crate::harbour::Sea>, time: f64) {
        self.harbour = Some(crate::harbour::Harbour::new(fleet, sea, time));
    }

    /// Bodies for the boats near `center` (called with the tile streaming).
    pub fn stream_harbour(&mut self, center: DVec3) {
        if let Some(h) = self.harbour.as_mut() {
            h.stream(&mut self.physics, center);
        }
    }

    fn wanted(x: f64, z: f64, radius: f64) -> Vec<TileKey> {
        let r = (radius / TILE_SIZE_M).ceil() as i32 + 1;
        let c = TileKey::of(x, z);
        let mut out = vec![];
        for dz in -r..=r {
            for dx in -r..=r {
                let k = TileKey { x: c.x + dx, z: c.z + dz };
                if k.distance_to(x, z) <= radius {
                    out.push(k);
                }
            }
        }
        out
    }

    /// Stage a remote arrival in the shared feed. Keep the player's existing
    /// contacts and pending tiles until the authoritative move. A lockstep
    /// world with decks can insert from the whole load ring before the step.
    pub fn prefetch_arrival(&self, center: DVec3) -> bool {
        let canonical = self.lockstep && self.multi_level;
        let radius = if canonical { LOAD_RADIUS_M } else { STEP_RADIUS_M };
        let Some(feed) = &self.feed else { return self.tiles_ready(center, radius) };
        let mut ready = true;
        for key in Self::wanted(center.x, center.z, radius) {
            ready &= feed.prefetch(key, (center.x, center.z));
        }
        ready
    }

    /// Owner-thread streaming: request what is near `center`, insert what has
    /// been cooked (bounded), drop what is far. Returns the ms spent here.
    /// With several levels (`multi_level`) the tiles are inserted on the
    /// canonical schedule instead (`pump_canonical`). A lockstep world only
    /// requests and collects here, with one level or several: its tiles go
    /// in and out in `ensure_step_tiles`, on the body's step path.
    pub fn pump(&mut self, center: DVec3) -> f64 {
        self.breakaway.stream(&mut self.physics, center);
        if self.multi_level {
            return self.pump_canonical(center);
        }
        let t = Instant::now();
        let want = Self::wanted(center.x, center.z, LOAD_RADIUS_M);
        if let Some(feed) = &self.feed {
            // a fed world takes what the shared feed has cooked.
            for k in want.iter() {
                if !self.resident.contains_key(k) && !self.pending.iter().any(|b| b.key == *k) {
                    if let Some(b) = feed.fetch(*k, (center.x, center.z)) {
                        self.pending.push(b);
                    }
                }
            }
        } else if let Some(cooker) = &self.cooker {
            let missing: Vec<TileKey> = want.iter().copied().filter(|k| !self.resident.contains_key(k) && !self.requested.contains(k)).collect();
            if !missing.is_empty() {
                self.requested.extend(missing.iter().copied());
                cooker.request(&missing, (center.x, center.z));
            }
            while let Ok(b) = cooker.rx.try_recv() {
                self.pending.push(b);
            }
        }
        self.refresh_incomplete((center.x, center.z));
        // Nearest first.
        self.pending.sort_by(|a, b| b.key.distance_to(center.x, center.z).partial_cmp(&a.key.distance_to(center.x, center.z)).unwrap());
        let mut inserted = 0;
        // Lockstep: the cooked tiles wait in `pending` for `ensure_step_tiles`.
        let budget = if self.lockstep { 0 } else { self.insert_per_pump };
        while inserted < budget {
            let Some(b) = self.pending.pop() else { break };
            self.requested.remove(&b.key);
            if b.key.distance_to(center.x, center.z) > DROP_RADIUS_M || self.resident.contains_key(&b.key) {
                continue;
            }
            self.insert(b);
            inserted += 1;
        }
        // Drop far tiles, one per pump (and forget far requests). The removed
        // colliders (heightfield and trimesh buffers) are freed off-thread.
        let far = if self.lockstep { None } else { self.resident.keys().copied().filter(|k| k.distance_to(center.x, center.z) > DROP_RADIUS_M).max_by(|a, b| a.distance_to(center.x, center.z).partial_cmp(&b.distance_to(center.x, center.z)).unwrap()) };
        if let Some(k) = far {
            self.remove_tile(k);
        }
        let keep: HashSet<TileKey> = Self::wanted(center.x, center.z, DROP_RADIUS_M).into_iter().collect();
        self.requested.retain(|k| keep.contains(k));
        if let Some(cooker) = &self.cooker {
            cooker.cancel_except(&keep);
        }
        let resident = &self.resident;
        self.pending.retain(|b| keep.contains(&b.key) && !resident.contains_key(&b.key));
        self.stats.tiles_resident = self.resident.len();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        self.stats.pump_ms_max = self.stats.pump_ms_max.max(ms);
        ms
    }

    /// `pump` with the grade-separated roads: a body can touch concrete of
    /// several tiles at once (a deck's barrier crosses a tile seam), and the
    /// physics solves contacts in the order of the colliders' handles, which
    /// the world hands out in insertion order (reusing the slots of removed
    /// ones); so that a server's fed world and a client's own agree contact
    /// for contact, every world inserts and removes tiles on a schedule that
    /// depends only on the path of `center`, never on when a worker finished
    /// a tile: each pump inserts the nearest due tiles (inside the load
    /// radius, not resident; nearest first, then by key), at most
    /// `insert_per_pump`, waiting for one not yet cooked (tiles are asked
    /// for `PREFETCH_M` beyond the load radius, so they are cooked long
    /// before they are due), and drops the farthest tile past the drop
    /// radius (then by key) (`canonical_move`). A lockstep world makes that
    /// move before each authoritative step instead (`ensure_step_tiles`), at
    /// the body's position, which is where the pump after the step before
    /// makes it in a world that is not lockstep: the two keep the same tiles
    /// in the same order, step for step.
    fn pump_canonical(&mut self, center: DVec3) -> f64 {
        let t = Instant::now();
        let c = (center.x, center.z);
        let ask: Vec<TileKey> = Self::wanted(c.0, c.1, LOAD_RADIUS_M + PREFETCH_M)
            .into_iter()
            .filter(|k| !self.resident.contains_key(k) && !self.pending.iter().any(|b| b.key == *k))
            .collect();
        if let Some(feed) = &self.feed {
            for k in ask {
                match feed.fetch(k, c) {
                    Some(b) => {
                        self.requested.remove(&k);
                        self.pending.push(b);
                    }
                    None => {
                        self.requested.insert(k);
                    }
                }
            }
        } else if let Some(cooker) = &self.cooker {
            let missing: Vec<TileKey> = ask.into_iter().filter(|k| !self.requested.contains(k)).collect();
            if !missing.is_empty() {
                self.requested.extend(missing.iter().copied());
                cooker.request(&missing, c);
            }
            while let Ok(b) = cooker.rx.try_recv() {
                self.requested.remove(&b.key);
                self.pending.push(b);
            }
        }
        self.refresh_incomplete(c);
        if !self.lockstep {
            self.canonical_move(c);
        }
        let keep: HashSet<TileKey> = Self::wanted(c.0, c.1, DROP_RADIUS_M.max(LOAD_RADIUS_M + PREFETCH_M)).into_iter().collect();
        self.requested.retain(|k| keep.contains(k));
        if let Some(cooker) = &self.cooker {
            cooker.cancel_except(&keep);
        }
        self.pending.retain(|b| keep.contains(&b.key));
        self.stats.tiles_resident = self.resident.len();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        self.stats.pump_ms_max = self.stats.pump_ms_max.max(ms);
        ms
    }

    /// One move of the canonical schedule about `c` (`pump_canonical`): the
    /// nearest due tiles (inside the load radius, not resident; nearest
    /// first, then by key), at most `insert_per_pump`, inserted (waiting for
    /// one not yet cooked), and the farthest tile past the drop radius (then
    /// by key) dropped. Returns the tiles inserted.
    fn canonical_move(&mut self, c: (f64, f64)) -> usize {
        let mut inserted = 0;
        let mut due: Vec<TileKey> = Self::wanted(c.0, c.1, LOAD_RADIUS_M).into_iter().filter(|k| !self.resident.contains_key(k)).collect();
        due.sort_by(|a, b| canonical(a, b, c));
        for k in due.into_iter().take(self.insert_per_pump) {
            if let Some(b) = self.take_cooked(k, c) {
                self.insert(b);
                inserted += 1;
            }
        }
        let far = self.resident.keys().copied().filter(|k| k.distance_to(c.0, c.1) > DROP_RADIUS_M).max_by(|a, b| canonical(a, b, c));
        if let Some(k) = far {
            self.remove_tile(k);
        }
        inserted
    }

    /// Tile `k` cooked: from the pending ones, else waited for (asked for
    /// now if it never was). None only when no cooker or feed is left.
    fn take_cooked(&mut self, k: TileKey, c: (f64, f64)) -> Option<BuiltTile> {
        if let Some(i) = self.pending.iter().position(|b| b.key == k) {
            self.requested.remove(&k);
            return Some(self.pending.swap_remove(i));
        }
        if let Some(feed) = self.feed.clone() {
            loop {
                if let Some(b) = feed.fetch(k, c) {
                    self.requested.remove(&k);
                    return Some(b);
                }
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
        let cooker = self.cooker.as_ref()?;
        if !self.requested.contains(&k) {
            self.requested.insert(k);
            cooker.request(&[k], c);
        }
        loop {
            let b = cooker.rx.recv().ok()?;
            self.requested.remove(&b.key);
            if b.key == k {
                return Some(b);
            }
            self.pending.push(b);
        }
    }

    /// Tiles cooked before a late solid source (the props) was ready, cooked
    /// again once it is and swapped in whole, one per pump (the old tile's
    /// colliders out, the new one's in, in the same pump: no frame without
    /// ground). Only a world with its own cookers whose late gate is open
    /// (`BuildingSet::open_late_solids`); a lockstep world shuts the gate.
    fn refresh_incomplete(&mut self, c: (f64, f64)) {
        if self.lockstep {
            self.buildings.late_gate.store(false, Ordering::Relaxed);
            return;
        }
        if self.cooker.is_none() || !self.buildings.late_gate.load(Ordering::Relaxed) {
            return;
        }
        let resident = &self.resident;
        self.refreshing.retain(|k| resident.contains_key(k));
        let mut i = 0;
        while i < self.pending.len() {
            if self.refreshing.contains(&self.pending[i].key) {
                self.refreshed.push(self.pending.swap_remove(i));
            } else {
                i += 1;
            }
        }
        let resident = &self.resident;
        self.refreshed.retain(|b| resident.contains_key(&b.key));
        if let Some(b) = self.refreshed.pop() {
            self.refreshing.remove(&b.key);
            self.remove_tile(b.key);
            self.insert(b);
            self.stats.tiles_refreshed += 1;
        }
        if self.refreshing.len() < REFRESH_IN_FLIGHT {
            // (a tile whose sources are not all in yet waits: no cook again for nothing)
            let mut due: Vec<TileKey> = self
                .resident
                .iter()
                .filter(|(k, r)| r.incomplete && !self.refreshing.contains(k) && self.buildings.solids_ready_for(**k))
                .map(|(k, _)| *k)
                .collect();
            due.sort_by(|a, b| canonical(a, b, c));
            let ask: Vec<TileKey> = due.into_iter().take(REFRESH_IN_FLIGHT - self.refreshing.len()).collect();
            if let (Some(cooker), false) = (&self.cooker, ask.is_empty()) {
                self.refreshing.extend(ask.iter().copied());
                cooker.request(&ask, c);
            }
        }
    }

    fn remove_tile(&mut self, k: TileKey) {
        let tr = Instant::now();
        if let Some(r) = self.resident.remove(&k) {
            self.breakaway.tile_out(k);
            let mut gone = Vec::with_capacity(r.colliders.len());
            for h in r.colliders {
                if let Some(c) = self.physics.remove_collider(h) {
                    gone.push(c);
                }
            }
            if let Some(g) = &self.graveyard {
                let _ = g.send((gone, r.heights, r.prisms));
            }
            self.stats.tiles_removed += 1;
        }
        self.stats.remove_ms_max = self.stats.remove_ms_max.max(tr.elapsed().as_secs_f64() * 1e3);
    }

    /// Before an authoritative fixed step at `center` (the body): every tile
    /// within `STEP_RADIUS_M` resident, waiting for the cook of any that is
    /// not ready yet (normally none: the stream asked for them 64 m earlier),
    /// inserted in key order; in a lockstep world, the tiles past
    /// `DROP_RADIUS_M` removed, in key order. With several levels a lockstep
    /// world first makes the canonical schedule's move at `center`
    /// (`canonical_move`, as `pump_canonical` makes it in a world that is not
    /// lockstep) and drops on that schedule. No physics step is taken (the
    /// tiles that arrive here lie 95 m or more from the body, so the step
    /// cannot touch them before the next one). Returns the tiles inserted.
    ///
    /// Why: without it the colliders at a step depend on how fast the
    /// worker threads cooked relative to the stepping. A replay that runs
    /// faster than real time (a correction, a test) or a loaded machine
    /// steps the body over tiles that are not resident yet in one run and
    /// are in another, and the two runs part (tens of metres, measured with
    /// a 40 ms cook: `eo-server` `determinism`).
    pub fn ensure_step_tiles(&mut self, center: DVec3) -> usize {
        let (x, z) = (center.x, center.z);
        let mut inserted = 0;
        if self.lockstep && self.multi_level {
            inserted += self.canonical_move((x, z));
        }
        let want = Self::wanted(x, z, STEP_RADIUS_M); // row by row: a fixed key order
        let missing: Vec<TileKey> = want.into_iter().filter(|k| !self.resident.contains_key(k)).collect();
        if !missing.is_empty() {
            let t = Instant::now();
            let mut got: Vec<Option<BuiltTile>> = missing
                .iter()
                .map(|k| {
                    let i = self.pending.iter().position(|b| b.key == *k)?;
                    Some(self.pending.swap_remove(i))
                })
                .collect();
            let mut waited = false;
            let mut asked = Instant::now() - std::time::Duration::from_secs(10);
            while got.iter().any(Option::is_none) {
                if let Some(feed) = self.feed.clone() {
                    for (k, g) in missing.iter().zip(got.iter_mut()) {
                        if g.is_none() {
                            *g = feed.fetch(*k, (x, z));
                        }
                    }
                    if got.iter().any(Option::is_none) {
                        waited = true;
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                } else if let Some(cooker) = &self.cooker {
                    // (Re)ask for what is neither cooked nor known to be queued; once a second
                    // ask again for all of it (a request the stream cancelled meanwhile).
                    if asked.elapsed().as_secs_f64() > 1.0 {
                        let ask: Vec<TileKey> = missing.iter().zip(&got).filter(|(_, g)| g.is_none()).map(|(k, _)| *k).collect();
                        self.requested.extend(ask.iter().copied());
                        cooker.request(&ask, (x, z));
                        asked = Instant::now();
                    }
                    waited = true;
                    match cooker.rx.recv_timeout(std::time::Duration::from_millis(250)) {
                        Ok(b) => match missing.iter().position(|k| *k == b.key) {
                            Some(i) if got[i].is_none() => got[i] = Some(b),
                            _ => self.pending.push(b),
                        },
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                        Err(_) => break,
                    }
                } else {
                    break;
                }
            }
            for b in got.into_iter().flatten() {
                self.requested.remove(&b.key);
                self.insert(b);
                inserted += 1;
            }
            if waited {
                self.step_waits += 1;
                self.step_wait_ms_max = self.step_wait_ms_max.max(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        if self.lockstep && !self.multi_level {
            let mut far: Vec<TileKey> = self.resident.keys().copied().filter(|k| k.distance_to(x, z) > DROP_RADIUS_M).collect();
            far.sort_unstable();
            for k in far {
                self.remove_tile(k);
            }
        }
        self.stats.tiles_resident = self.resident.len();
        if inserted > 0 {
            // Synchronize Rapier's query pipeline immediately so vertical fall
            // sweeps and floor probes after fast travel or steep mountain descent
            // always see newly inserted tile colliders on the very first step.
            self.physics.detect_collisions(&(), &());
        }
        inserted
    }

    fn insert(&mut self, b: BuiltTile) {
        let t = Instant::now();
        let mut handles = vec![];
        for c in b.colliders {
            handles.push(self.physics.insert_collider(c, None));
        }
        // (`--enterable-houses`) a building standing open keeps its prism set aside
        let buildings: Vec<(u32, ColliderHandle)> = b.building_colliders.iter().map(|&(id, k)| (id, handles[k])).collect();
        for (id, h) in &buildings {
            if self.open.contains_key(id) {
                self.physics.colliders[*h].set_enabled(false);
            }
        }
        // (`--breakaway-props`) never where another world must hold the same colliders
        if self.breakaway.is_on() && !self.lockstep && self.feed.is_none() {
            self.breakaway.tile_in(&mut self.physics, b.key, &b.breakables, &handles);
        }
        self.stats.tiles_inserted += 1;
        self.stats.triangles_resident += b.triangles;
        self.stats.cook_ms_total += b.cook_ms;
        self.stats.cook_ms_max = self.stats.cook_ms_max.max(b.cook_ms);
        self.stats.solid_boxes_inserted += b.solid_boxes;
        self.stats.solid_triangles_inserted += b.solid_triangles;
        if self.stats.solid_source_ms.len() < b.solid_source_ms.len() {
            self.stats.solid_source_ms.resize(b.solid_source_ms.len(), 0.0);
        }
        for (a, m) in self.stats.solid_source_ms.iter_mut().zip(&b.solid_source_ms) {
            *a += m;
        }
        self.resident.insert(b.key, Resident { colliders: handles, incomplete: b.incomplete, buildings, heights: b.heights, prisms: b.prisms });
        self.stats.insert_ms_max = self.stats.insert_ms_max.max(t.elapsed().as_secs_f64() * 1e3);
    }

    /// Block until every tile within `radius` of `center` is resident (setup
    /// and tests). With several levels (`multi_level`) they are inserted in
    /// the canonical order (nearest first, then by key) whatever order they
    /// were cooked in.
    pub fn load_blocking(&mut self, center: DVec3, radius: f64) {
        let want = Self::wanted(center.x, center.z, radius);
        if self.multi_level && (self.feed.is_some() || self.cooker.is_some()) {
            let c = (center.x, center.z);
            let mut due: Vec<TileKey> = want.iter().copied().filter(|k| !self.resident.contains_key(k)).collect();
            due.sort_by(|a, b| canonical(a, b, c));
            // (asked for all at once, so they cook side by side.)
            if let Some(cooker) = &self.cooker {
                let missing: Vec<TileKey> = due.iter().copied().filter(|k| !self.requested.contains(k) && !self.pending.iter().any(|b| b.key == *k)).collect();
                self.requested.extend(missing.iter().copied());
                cooker.request(&missing, c);
            }
            for k in due {
                if let Some(b) = self.take_cooked(k, c) {
                    self.insert(b);
                }
            }
            self.stats.tiles_resident = self.resident.len();
            self.physics.detect_collisions(&(), &());
            return;
        }
        // Every tile cooked first, then inserted in `want`'s fixed order: the
        // order the cooks finish in varies from run to run, and the colliders'
        // handles (and so the solver's contact order) follow the insertion order.
        let mut got: HashMap<TileKey, BuiltTile> = HashMap::new();
        if let Some(feed) = self.feed.clone() {
            // Use already prefetched tiles before requesting more from the feed.
            for i in (0..self.pending.len()).rev() {
                if want.contains(&self.pending[i].key) {
                    let tile = self.pending.swap_remove(i);
                    self.requested.remove(&tile.key);
                    got.insert(tile.key, tile);
                }
            }
            loop {
                for k in &want {
                    if !self.resident.contains_key(k) && !got.contains_key(k) {
                        if let Some(b) = feed.fetch(*k, (center.x, center.z)) {
                            got.insert(*k, b);
                        }
                    }
                }
                if want.iter().all(|k| self.resident.contains_key(k) || got.contains_key(k)) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        } else if self.cooker.is_some() {
            let missing: Vec<TileKey> = want.iter().copied().filter(|k| !self.resident.contains_key(k) && !self.requested.contains(k)).collect();
            self.requested.extend(missing.iter().copied());
            self.cooker.as_ref().unwrap().request(&missing, (center.x, center.z));
            loop {
                for i in (0..self.pending.len()).rev() {
                    if want.contains(&self.pending[i].key) {
                        let b = self.pending.swap_remove(i);
                        self.requested.remove(&b.key);
                        if !self.resident.contains_key(&b.key) {
                            got.insert(b.key, b);
                        }
                    }
                }
                if want.iter().all(|k| self.resident.contains_key(k) || got.contains_key(k)) {
                    break;
                }
                match self.cooker.as_ref().unwrap().rx.recv() {
                    Ok(b) => self.pending.push(b),
                    Err(_) => break,
                }
            }
        } else {
            return;
        }
        for k in &want {
            if let Some(b) = got.remove(k) {
                self.insert(b);
            }
        }
        self.stats.tiles_resident = self.resident.len();
        // Make the ground queryable immediately. Loading a tile can happen
        // between game ticks, including while a body is in free flight.
        self.physics.detect_collisions(&(), &());
    }

    /// A joining peer can prepare the spawn off-thread, then insert all of
    /// its shapes in the same order as a predicting client.
    pub fn tiles_ready(&self, center: DVec3, radius: f64) -> bool {
        Self::wanted(center.x, center.z, radius).iter().all(|k|
            self.resident.contains_key(k) || self.pending.iter().any(|tile| tile.key == *k))
    }

    pub fn is_resident(&self, x: f64, z: f64) -> bool {
        self.resident.contains_key(&TileKey::of(x, z))
    }

    /// Keep the tiles for a sparse group of authoritative contact bodies.
    /// These bodies use the shared feed and step on the server's clock.
    pub fn sync_traffic_tiles(&mut self, footprints: &[(DVec3, f64)]) {
        let Some(feed) = self.feed.clone() else { return };
        let mut wanted = std::collections::BTreeSet::new();
        for &(centre, radius) in footprints {
            let lo = TileKey::of(centre.x - radius, centre.z - radius);
            let hi = TileKey::of(centre.x + radius, centre.z + radius);
            for x in lo.x..=hi.x {
                for z in lo.z..=hi.z {
                    wanted.insert(TileKey { x, z });
                }
            }
        }
        let mut far: Vec<_> = self.resident.keys().filter(|key| !wanted.contains(key)).copied().collect();
        far.sort_unstable();
        let mut changed = !far.is_empty();
        for key in far {
            self.remove_tile(key);
        }
        for key in wanted {
            if !self.resident.contains_key(&key) && let Some(tile) = feed.fetch(key, key.origin()) {
                self.insert(tile);
                changed = true;
            }
        }
        self.stats.tiles_resident = self.resident.len();
        if changed {
            self.physics.detect_collisions(&(), &());
        }
    }

    /// The swept footprint must have collision before the actor can enter it.
    /// Usually the render-frame pump has already prefetched these tiles.
    pub fn prepare_support(&mut self, start: DVec3, end: DVec3, radius: f64) {
        let low = TileKey::of(start.x.min(end.x) - radius, start.z.min(end.z) - radius);
        let high = TileKey::of(start.x.max(end.x) + radius, start.z.max(end.z) + radius);
        for z in low.z..=high.z {
            for x in low.x..=high.x {
                let key = TileKey { x, z };
                if !self.resident.contains_key(&key) {
                    let (ox, oz) = key.origin();
                    let at = DVec3::new(ox + TILE_SIZE_M * 0.5, end.y, oz + TILE_SIZE_M * 0.5);
                    if self.ensure_step_tiles(at) > 0 {
                        self.physics.detect_collisions(&(), &());
                    }
                }
            }
        }
    }

    /// The floor under (x, z): the resident heightfield's own triangle, or the
    /// provider's ground where the tile is not resident yet.
    pub fn floor_y(&self, x: f64, z: f64) -> f64 {
        let terrain = 'terrain: {
            if let Some(r) = self.resident.get(&TileKey::of(x, z)) {
                if let Some(y) = r.heights.height_at(x, z) {
                    break 'terrain y;
                }
            }
            self.ground.ground_y(x, z)
        };
        match self.open_ground_at(x, z) {
            Some(floor) => terrain.min(floor),
            None => terrain,
        }
    }

    /// The top walkable surface at (x, z) within 3 m over the floor: a street
    /// or sidewalk where the provider draws one (resident tiles), else the floor.
    pub fn surface_y(&self, x: f64, z: f64) -> f64 {
        let floor = self.floor_y(x, z);
        self.surface_at_floor(x, z, floor)
    }

    fn surface_at_floor(&self, x: f64, z: f64, floor: f64) -> f64 {
        match self.raycast(DVec3::new(x, floor + 3.0, z), DVec3::NEG_Y, 3.5, layer::STREET, None) {
            Some(h) => h.point.y.max(floor),
            None => floor,
        }
    }

    /// A map arrival has no previous level. Prefer a mapped road, then
    /// a verified grade above the normal ground probe. Existing walkers
    /// and parked cars with a known floor use level-relative probes instead.
    pub fn arrival_y(&self, x: f64, z: f64) -> f64 {
        let local = self.surface_y(x, z);
        let on_floor = local <= self.floor_y(x, z) + tuning::capsule::CONTROLLER_OFFSET_M;
        let road = (self.multi_level() && (on_floor || self.ground.arrival_on_ground_skirt(x, z, local)))
            .then(|| self.ground.arrival_road_y(x, z, local))
            .flatten();
        let support = road.or_else(|| {
            if !on_floor { return None; }
            let grade = self.ground.arrival_grade_y(x, z)?;
            if self.open_ground_at(x, z).is_some() || self.is_underground(x, z, local)
                || self.ground.terrain_cut(x, z).is_some()
            {
                return None;
            }
            Some(grade)
        });
        let Some(y) = support.filter(|y| *y > local) else { return local };
        let margin = tuning::kerb::GROUND_CONTACT_TOLERANCE_M;
        self.raycast(DVec3::new(x, y + margin, z), DVec3::NEG_Y, 2.0 * margin, layer::STREET, None)
            .map_or(local, |hit| hit.point.y)
    }

    /// The walkable surface nearest below `from_y` at (x, z) (the body's
    /// height plus a margin, `LEVEL_REACH_M`): a deck where the point is on
    /// one, the street under it where it is under one. Walkable is the
    /// street layer (street, kerb tops, deck tops: the first hit of a ray down
    /// from `from_y`) and the ground heightfield (the floor, when it is under
    /// `from_y`), whichever is higher; never a building roof or the
    /// structures' concrete (a barrier top, or the inside of a girder a
    /// reference height may start in). Where the ground stands over `from_y`
    /// (under the terrain: a future tunnel) the street layer under it, else
    /// the floor. A measured street can cross above the terrain even in
    /// surface-street mode. Probe from the caller's level on that crossing.
    pub fn surface_below(&self, x: f64, z: f64, from_y: f64) -> f64 {
        let floor = self.floor_y(x, z);
        if !self.multi_level() {
            // An elevated surveyed crossing is still walkable with structures
            // disabled. Ordinary streets use the same ray origin as surface_y:
            // probing them from flight height loses precision in the collider.
            let street_limit = floor + 3.0;
            if from_y > street_limit
                && let Some(y) = self.street_below(x, z, from_y, floor)
                && y > street_limit
            {
                return y;
            }
            return self.surface_at_floor(x, z, floor);
        }
        match self.street_below(x, z, from_y, floor) {
            Some(y) if floor <= from_y => y.max(floor),
            Some(y) => y,
            None => floor,
        }
    }

    /// Follow the walker's level to a nearby parking spot. Resolving the
    /// intervening slope keeps an overhead floor out of the next probe.
    pub fn surface_beside(&self, feet: DVec3, x: f64, z: f64) -> f64 {
        if !self.multi_level() {
            let floor = self.floor_y(x, z);
            if feet.y + LEVEL_REACH_M <= floor + 3.0 {
                return self.surface_at_floor(x, z, floor);
            }
        }
        let dx = x - feet.x;
        let dz = z - feet.z;
        let distance = dx.hypot(dz);
        if distance > LOAD_RADIUS_M {
            // A remote spawn has no resident path to trace.
            return self.surface_below(x, z, feet.y + LEVEL_REACH_M);
        }
        let steps = (distance / tuning::capsule::CENTER_FROM_FEET_M).ceil().max(1.0) as usize;
        let rise = tuning::capsule::MAX_STEP_HEIGHT_M + distance / steps as f64
            * tuning::capsule::MAX_SLOPE_DEGREES.to_radians().tan();
        let mut y = feet.y;
        for i in 1..=steps {
            let t = i as f64 / steps as f64;
            y = self.surface_below(feet.x + t * dx, feet.z + t * dz, y + rise);
        }
        y
    }

    /// The height a body moving to (x, z) is never let below (the on-foot
    /// controller's floor clamp, `containmentFloorY`): the floor where it is
    /// under `from_y` (the capsule's centre); where the ground stands over
    /// `from_y` (a body under the terrain, in a tunnel: the old clamp would
    /// push it up through the ground) resolve safely through:
    /// 1. direct `street_below` hit on `layer::STREET`;
    /// 2. seam-bridging micro-offsets (`±0.15 m`) on `layer::STREET`;
    /// 3. verified `terrain_cut(x, z)` floor at or below `from_y + LEVEL_REACH_M`;
    /// 4. downward ray on `layer::WORLD | layer::STREET` hitting an upward face;
    /// 5. terrain recovery (`floor`) when no lower structural level exists,
    ///    so a body can never receive `f64::NEG_INFINITY` and fall into the void.
    pub fn floor_under(&self, x: f64, z: f64, from_y: f64) -> f64 {
        let floor = self.floor_y(x, z);
        if floor <= from_y || !(self.multi_level || self.buildings.decks.is_underground(x, z, from_y)) {
            return floor;
        }
        if let Some(y) = self.street_below(x, z, from_y, floor) {
            return y;
        }
        // Bridge hairline triangle seams between adjacent bore/deck segments.
        let seam_eps = 0.15;
        let mut best_seam: Option<f64> = None;
        for (dx, dz) in [(seam_eps, 0.0), (-seam_eps, 0.0), (0.0, seam_eps), (0.0, -seam_eps)] {
            if let Some(y) = self.street_below(x + dx, z + dz, from_y, floor) {
                best_seam = Some(best_seam.map_or(y, |b| b.max(y)));
            }
        }
        if let Some(y) = best_seam {
            return y;
        }
        if let Some(cut_y) = self.ground.terrain_cut(x, z)
            && cut_y <= from_y + LEVEL_REACH_M
        {
            return cut_y;
        }
        // Catch solid structural concrete floors or rock ledges under `from_y`.
        if let Some(hit) = self.raycast(DVec3::new(x, from_y, z), DVec3::NEG_Y, 32.0, layer::WORLD | layer::STREET, None)
            && hit.normal.y > 0.1
        {
            return hit.point.y;
        }
        // No lower structural surface or tunnel cut exists here: recover to terrain.
        floor
    }

    /// The first street-layer hit (street, kerb tops, deck tops) of a ray
    /// down from `from_y` to just under the floor (or `LEVEL_REACH_M` under
    /// `from_y` where the floor is over it).
    fn street_below(&self, x: f64, z: f64, from_y: f64, floor: f64) -> Option<f64> {
        let to = floor.min(from_y - LEVEL_REACH_M) - 0.5;
        self.raycast(DVec3::new(x, from_y, z), DVec3::NEG_Y, from_y - to, layer::STREET, None).map(|h| h.point.y)
    }

    /// Prisms of the resident tiles around (x, z) within `reach`.
    pub fn prisms_near(&self, x: f64, z: f64, reach: f64) -> Vec<Arc<Vec<Prism>>> {
        let mut out = vec![];
        for k in Self::wanted(x, z, reach + 64.0) {
            if let Some(r) = self.resident.get(&k) {
                if !r.prisms.is_empty() {
                    out.push(r.prisms.clone());
                }
            }
        }
        out
    }

    /// (`--enterable-houses`) Building `b` stands open: its prism is set aside
    /// (now and whenever its tile is inserted again) and the shell stands for it
    /// (`ring` its outline, inside which it owns the ground: `open_ground_at`):
    /// `walk` its floors and step tops (WORLD and STREET, as a building's floor
    /// deck), `barrier` its walls, doorway jambs and step faces (WORLD). The
    /// analytic building guard passes it by (`is_open`). Opening it again
    /// replaces the shell. Needs `BuildingSet::separate`.
    pub fn open_building(&mut self, b: u32, ring: &[[f64; 2]], walk: &[[[f64; 3]; 3]], barrier: &[[[f64; 3]; 3]]) {
        self.close_building(b);
        let mut colliders = vec![];
        for (list, group) in [(walk, layer::WORLD | layer::STREET), (barrier, layer::WORLD)] {
            if list.is_empty() {
                continue;
            }
            let n = (list.len() * 3) as f64;
            let cx = list.iter().flatten().map(|p| p[0]).sum::<f64>() / n;
            let cz = list.iter().flatten().map(|p| p[2]).sum::<f64>() / n;
            add_surface_colliders(&mut colliders, list, [cx, cz], group);
        }
        let handles: Vec<ColliderHandle> = colliders.into_iter().map(|c| self.physics.insert_collider(c, None)).collect();
        self.set_prism_enabled(b, false);
        self.open.insert(b, handles);
        let lowest = walk.iter().flatten().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        if ring.len() >= 3 && lowest.is_finite() {
            let top = barrier.iter().chain(walk).flatten().map(|p| p[1]).fold(lowest, f64::max);
            self.open_ground.push(OpenBuilding { id: b, ring: ring.to_vec(), floor: lowest, top });
        }
    }

    /// (`--enterable-houses`) Inside an open building's outline: its lowest floor. There the
    /// building owns the ground: the floor query goes no higher than it, and the body passes
    /// the terrain's heightfield by (a sloping lot's terrain stands over the back of a storey
    /// dug into it; the building's own floors carry the body).
    pub fn open_ground_at(&self, x: f64, z: f64) -> Option<f64> {
        self.open_at(x, z).map(|e| e.1)
    }

    /// The open building whose outline holds (x, z), and its lowest floor.
    pub fn open_at(&self, x: f64, z: f64) -> Option<(u32, f64)> {
        self.open_ground.iter().find(|b| point_in_ring(x, z, &b.ring)).map(|b| (b.id, b.floor))
    }

    /// The actual shell bounds apply even in a recessed doorway. A camera
    /// above the roof or underneath the building keeps its own framing.
    pub(crate) fn in_open_shell(&self, at: DVec3) -> bool {
        self.open_ground.iter().any(|b| at.y >= b.floor && at.y < b.top && point_in_ring(at.x, at.z, &b.ring))
    }

    /// Whether a body inside open building `b` meets collider `h`: its shell, or anything that
    /// moves (its door leaf, people, cars); not the fixed world under and round it (the terrain,
    /// a yard's paving and its edge faces run on into the outline): the house owns its inside.
    pub fn meets_inside(&self, b: u32, h: ColliderHandle, c: &Collider) -> bool {
        c.parent().is_some() || c.user_data == MOVABLE_USER_DATA || c.user_data == CLEAR_USER_DATA || self.open.get(&b).is_some_and(|shell| shell.contains(&h))
    }

    /// Building `b` closed again: its shell removed and its prism back.
    pub fn close_building(&mut self, b: u32) {
        if let Some(handles) = self.open.remove(&b) {
            for h in handles {
                self.physics.remove_collider(h);
            }
            self.set_prism_enabled(b, true);
        }
        self.open_ground.retain(|e| e.id != b);
    }

    /// Whether building `b` stands open (`open_building`).
    pub fn is_open(&self, b: u32) -> bool {
        self.open.contains_key(&b)
    }

    fn set_prism_enabled(&mut self, b: u32, on: bool) {
        for r in self.resident.values() {
            for (id, h) in &r.buildings {
                if *id == b {
                    self.physics.colliders[*h].set_enabled(on);
                }
            }
        }
    }

    /// What a collider is, for a report (the play bench's stall probe):
    /// `drawn_solid_box` (a prop's, a kit part's or a parked car's box,
    /// solids.rs), `drawn_solid_mesh` (a landmark's mesh), `terrain`, `street`
    /// (walkable paving and decks), `prism`, `vehicle`, else `barrier` (kerb
    /// faces, structure and deck barriers).
    pub fn collider_kind(&self, h: ColliderHandle) -> &'static str {
        let Some(c) = self.physics.colliders.get(h) else { return "gone" };
        let m = c.collision_groups().memberships;
        if crate::solids::is_solid(c.user_data) {
            if c.shape().as_compound().is_some() { "drawn_solid_box" } else { "drawn_solid_mesh" }
        } else if c.shape().as_heightfield().is_some() {
            "terrain"
        } else if m.contains(layer::STREET) {
            "street"
        } else if m.contains(layer::VEHICLE) {
            "vehicle"
        } else if c.friction() == tuning::world::BUILDING_FRICTION {
            "prism"
        } else {
            "barrier"
        }
    }

    /// The solid source a drawn solid's collider came from (`SolidSource::name`).
    pub fn solid_source_name(&self, h: ColliderHandle) -> Option<&'static str> {
        let c = self.physics.colliders.get(h)?;
        self.buildings.solids.get(crate::solids::solid_source(c.user_data)?).map(|s| s.name())
    }

    /// The box of a drawn solid's compound collider `h` the ray from `origin`
    /// along `dir` meets first within `max`: its centre, half extents and yaw
    /// (its local +Z turned about +Y the three.js way).
    pub fn solid_box_hit(&self, h: ColliderHandle, origin: DVec3, dir: DVec3, max: f64) -> Option<([f64; 3], [f64; 3], f64)> {
        let c = self.physics.colliders.get(h)?;
        let compound = c.shape().as_compound()?;
        let ray = Ray::new(Vector::new(origin.x as f32, origin.y as f32, origin.z as f32), Vector::new(dir.x as f32, dir.y as f32, dir.z as f32));
        let mut best: Option<(f32, Pose, &SharedShape)> = None;
        for (pose, shape) in compound.shapes() {
            let at = *c.position() * *pose;
            if let Some(t) = shape.cast_ray(&at, &ray, max as f32, true)
                && best.as_ref().is_none_or(|b| t < b.0)
            {
                best = Some((t, at, shape));
            }
        }
        let (_, at, shape) = best?;
        let half = shape.as_cuboid()?.half_extents;
        let z = at.rotation * Vector::Z;
        Some(([at.translation.x as f64, at.translation.y as f64, at.translation.z as f64], [half.x as f64, half.y as f64, half.z as f64], (z.x as f64).atan2(z.z as f64)))
    }

    /// The boxes of the drawn solids' compound colliders whose bounds meet the
    /// box `centre` +- `half` (a report: what holds a stalled body): each one's
    /// collider, centre, half extents and yaw (`solid_box_hit`).
    pub fn solid_boxes_near(&self, centre: DVec3, half: DVec3) -> Vec<(ColliderHandle, [f64; 3], [f64; 3], f64)> {
        let (lo, hi) = (centre - half, centre + half);
        let bounds = Aabb::new(Vector::new(lo.x as f32, lo.y as f32, lo.z as f32), Vector::new(hi.x as f32, hi.y as f32, hi.z as f32));
        let mut out = vec![];
        for (h, c) in self.physics.intersect_aabb_conservative(bounds, QueryFilter::default()) {
            let Some(compound) = c.shape().as_compound().filter(|_| crate::solids::is_solid(c.user_data)) else { continue };
            for (pose, shape) in compound.shapes() {
                let at = *c.position() * *pose;
                let Some(cuboid) = shape.as_cuboid() else { continue };
                if !shape.compute_aabb(&at).intersects(&bounds) {
                    continue;
                }
                let z = at.rotation * Vector::Z;
                let e = cuboid.half_extents;
                out.push((h, [at.translation.x as f64, at.translation.y as f64, at.translation.z as f64], [e.x as f64, e.y as f64, e.z as f64], (z.x as f64).atan2(z.z as f64)));
            }
        }
        out
    }

    /// Every collider whose bounds meet the box `centre` +- `half` (a report:
    /// what holds a stalled body): its handle, its kind (`collider_kind`), its
    /// solid source if any, and its bounds (min, max).
    pub fn colliders_near(&self, centre: DVec3, half: DVec3) -> Vec<(ColliderHandle, &'static str, Option<&'static str>, [f64; 3], [f64; 3])> {
        let (lo, hi) = (centre - half, centre + half);
        let bounds = Aabb::new(Vector::new(lo.x as f32, lo.y as f32, lo.z as f32), Vector::new(hi.x as f32, hi.y as f32, hi.z as f32));
        self.physics
            .intersect_aabb_conservative(bounds, QueryFilter::default())
            .filter_map(|(h, c)| {
                let b = c.compute_aabb();
                b.intersects(&bounds).then(|| (h, self.collider_kind(h), self.solid_source_name(h), [b.mins.x, b.mins.y, b.mins.z].map(f64::from), [b.maxs.x, b.maxs.y, b.maxs.z].map(f64::from)))
            })
            .collect()
    }

    /// Whether a car of `spec` set down at `datum` (its place on the ground) facing `yaw` would
    /// stand clear of every car there is, the route's own boxes among them, and of every wall.
    pub fn car_fits(&self, spec: &crate::vehicle::VehicleSpec, datum: DVec3, yaw: f64) -> bool {
        let rot = DQuat::from_rotation_y(yaw);
        // its box over the sills, a hand's breadth smaller all round: a car parked close is fine
        let half = DVec3::new(spec.width / 2.0 - 0.05, spec.height / 2.0 - 0.2, spec.length / 2.0 - 0.05);
        let centre = datum + DVec3::Y * (spec.height / 2.0 + 0.15);
        let pose = rapier3d::prelude::Pose::from_parts(
            Vector::from_array(centre.as_vec3().to_array()),
            rapier3d::prelude::Rotation::from_array(rot.as_quat().to_array()),
        );
        let shape = rapier3d::prelude::Cuboid::new(Vector::new(half.x as f32, half.y as f32, half.z as f32));
        let filter = rapier3d::prelude::QueryFilter::default().groups(InteractionGroups::new(Group::ALL, layer::VEHICLE | layer::WORLD, InteractionTestMode::And));
        let fits = self.physics.intersect_shape(pose, &shape, filter).next().is_none();
        fits
    }

    /// A ray against the given layers. `exclude` skips a body (the driven car).
    pub fn raycast(&self, origin: DVec3, dir: DVec3, max: f64, filter: Group, exclude: Option<RigidBodyHandle>) -> Option<RayHit> {
        self.ray_meeting(origin, dir, max, filter, exclude, |_| true)
    }

    /// `raycast` for the camera, on through what is not seen (`unseen`).
    pub fn lens_ray(&self, origin: DVec3, dir: DVec3, max: f64, filter: Group, exclude: Option<RigidBodyHandle>) -> Option<RayHit> {
        self.ray_meeting(origin, dir, max, filter, exclude, |c| !unseen(c))
    }

    #[allow(clippy::too_many_arguments)]
    fn ray_meeting(&self, origin: DVec3, dir: DVec3, max: f64, filter: Group, exclude: Option<RigidBodyHandle>, meets: impl Fn(&Collider) -> bool) -> Option<RayHit> {
        let ray = Ray::new(Vector::new(origin.x as f32, origin.y as f32, origin.z as f32), Vector::new(dir.x as f32, dir.y as f32, dir.z as f32));
        let mut f = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, filter, InteractionTestMode::And));
        if let Some(b) = exclude {
            f = f.exclude_rigid_body(b);
        }
        // in an open building its own shell is all the fixed world there is (`meets_inside`)
        let inside = self.open_at(origin.x, origin.z).map(|e| e.0);
        let own = |h: ColliderHandle, c: &Collider| meets(c) && inside.is_none_or(|b| self.meets_inside(b, h, c));
        f = f.predicate(&own);
        let (h, hit) = if dir == DVec3::NEG_Y && filter.intersects(layer::WORLD | layer::STREET) {
            // Rounding a city coordinate to f32 before subtracting the tile
            // origin can move a ray across a road seam or a cut terrain edge.
            // Find candidates in world space and cast in each shape's frame.
            let bottom = (origin.y - max) as f32;
            let bounds = Aabb::new(
                Vector::new(ray.origin.x.next_down(), bottom.next_down(), ray.origin.z.next_down()),
                Vector::new(ray.origin.x.next_up(), ray.origin.y.next_up(), ray.origin.z.next_up()),
            );
            self.physics.intersect_aabb_conservative(bounds, f).filter_map(|(handle, collider)| {
                let pose = collider.position();
                let offset = origin - DVec3::new(pose.translation.x.into(), pose.translation.y.into(), pose.translation.z.into());
                let inverse = pose.rotation.inverse();
                let local = Ray::new(inverse * Vector::new(offset.x as f32, offset.y as f32, offset.z as f32), inverse * ray.dir);
                let mut hit = collider.shape().cast_local_ray_and_get_normal(&local, max as f32, true)?;
                hit.normal = pose.rotation * hit.normal;
                Some((handle, hit))
            }).min_by(|(ha, a), (hb, b)| a.time_of_impact.total_cmp(&b.time_of_impact)
                .then_with(|| ha.into_raw_parts().cmp(&hb.into_raw_parts())))
        } else {
            self.physics.cast_ray_and_get_normal(&ray, max as f32, true, f)
        }?;
        let vehicle = self.physics.colliders.get(h).map(|c| c.collision_groups().memberships.contains(layer::VEHICLE)).unwrap_or(false);
        let d = hit.time_of_impact as f64;
        Some(RayHit {
            distance: d,
            point: origin + dir * d,
            normal: DVec3::new(hit.normal.x as f64, hit.normal.y as f64, hit.normal.z as f64),
            collider: h,
            vehicle,
        })
    }

    /// What stands within a metre of a body's feet the way it goes (`way`, unit, level), at five
    /// heights: how far off, its layer and mark, the side met and its box; and the people near.
    /// In words, for a walk that is held.
    pub fn in_the_way(&self, feet: DVec3, way: DVec3) -> String {
        let solid = Group::ALL & !(layer::CHARACTER | layer::PEDESTRIAN);
        let mut out: Vec<String> = [0.08, 0.3, 0.6, 1.1, 1.6]
            .into_iter()
            .filter_map(|h| {
                let hit = self.raycast(feet + DVec3::Y * h, way, 1.0, solid, None)?;
                let c = self.physics.colliders.get(hit.collider)?;
                let (b, n) = (c.compute_aabb(), hit.normal);
                Some(format!(
                    "{h:.2} m up: {:.2} m off, layer {:#x}, mark {:#x}, facing ({:.1}, {:.1}, {:.1}), box ({:.1}, {:.1}, {:.1}) to ({:.1}, {:.1}, {:.1})",
                    hit.distance, c.collision_groups().memberships.bits(), c.user_data, n.x, n.y, n.z,
                    b.mins.x, b.mins.y, b.mins.z, b.maxs.x, b.maxs.y, b.maxs.z
                ))
            })
            .collect();
        // a level surface across the body, which a level ray passes over and under
        for (dx, dz) in [(0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.0, 0.3), (0.0, -0.3)] {
            let Some(hit) = self.raycast(feet + DVec3::new(dx, 1.75, dz), DVec3::NEG_Y, 1.72, solid, None) else { continue };
            let Some(c) = self.physics.colliders.get(hit.collider) else { continue };
            let b = c.compute_aabb();
            out.push(format!(
                "a surface {:.2} m above the feet at ({dx}, {dz}), layer {:#x}, mark {:#x}, facing up {:.2}, box ({:.1}, {:.1}, {:.1}) to ({:.1}, {:.1}, {:.1})",
                hit.point.y - feet.y, c.collision_groups().memberships.bits(), c.user_data, hit.normal.y, b.mins.x, b.mins.y, b.mins.z, b.maxs.x, b.maxs.y, b.maxs.z
            ));
        }
        let people = crate::people_contact::people_about(self, feet, 1.5);
        if !people.is_empty() {
            out.push(format!("people at {people:.2?}"));
        }
        if let Some(b) = self.open_at(feet.x, feet.z) {
            out.push(format!("inside the open building {}", b.0));
        }
        if out.is_empty() { "nothing a ray meets".into() } else { out.join("; ") }
    }

    /// A sphere swept along a ray.
    pub fn sphere_cast(&self, origin: DVec3, dir: DVec3, max: f64, radius: f64, filter: Group, exclude: Option<RigidBodyHandle>) -> Option<(f64, bool)> {
        self.ball_cast(origin, dir, max, radius, filter, exclude, |_| true)
    }

    /// `sphere_cast` for the camera, on through what is not seen (`unseen`).
    pub fn lens_cast(&self, origin: DVec3, dir: DVec3, max: f64, radius: f64, filter: Group, exclude: Option<RigidBodyHandle>) -> Option<(f64, bool)> {
        self.ball_cast(origin, dir, max, radius, filter, exclude, |c| !unseen(c))
    }

    #[allow(clippy::too_many_arguments)]
    fn ball_cast(&self, origin: DVec3, dir: DVec3, max: f64, radius: f64, filter: Group, exclude: Option<RigidBodyHandle>, meets: impl Fn(&Collider) -> bool) -> Option<(f64, bool)> {
        let ball = Ball::new(radius as f32);
        let pos = Pose::from_translation(Vector::new(origin.x as f32, origin.y as f32, origin.z as f32));
        let mut f = QueryFilter::default().groups(InteractionGroups::new(Group::ALL, filter, InteractionTestMode::And));
        if let Some(b) = exclude {
            f = f.exclude_rigid_body(b);
        }
        let meets = |_: ColliderHandle, c: &Collider| meets(c);
        f = f.predicate(&meets);
        let opts = ShapeCastOptions { max_time_of_impact: max as f32, target_distance: 0.0, stop_at_penetration: true, compute_impact_geometry_on_penetration: false };
        let (h, hit) = self.physics.cast_shape(&pos, Vector::new(dir.x as f32, dir.y as f32, dir.z as f32), &ball, opts, f)?;
        let vehicle = self.physics.colliders.get(h).map(|c| c.collision_groups().memberships.contains(layer::VEHICLE)).unwrap_or(false);
        Some((hit.time_of_impact as f64, vehicle))
    }
}

/// `pointInFootprint` (world-physics.js): even-odd test.
/// A ring's bounds meet the box [min, max].
fn ring_meets(ring: &[[f64; 2]], min: [f64; 2], max: [f64; 2]) -> bool {
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in ring {
        lo = [lo[0].min(p[0]), lo[1].min(p[1])];
        hi = [hi[0].max(p[0]), hi[1].max(p[1])];
    }
    lo[0] <= max[0] && hi[0] >= min[0] && lo[1] <= max[1] && hi[1] >= min[1]
}

pub fn point_in_ring(x: f64, z: f64, ring: &[[f64; 2]]) -> bool {
    let mut inside = false;
    let n = ring.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, zi) = (ring[i][0], ring[i][1]);
        let (xj, zj) = (ring[j][0], ring[j][1]);
        if (zi > z) != (zj > z) && x < (xj - xi) * (z - zi) / (zj - zi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// `distanceToFootprintBoundary`.
pub fn distance_to_ring(x: f64, z: f64, ring: &[[f64; 2]]) -> f64 {
    let mut best = f64::INFINITY;
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dz * dz;
        let t = if l2 > 0.0 { (((x - a[0]) * dx + (z - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let (px, pz) = (a[0] + dx * t, a[1] + dz * t);
        best = best.min((x - px).hypot(z - pz));
    }
    best
}

#[cfg(test)]
mod movable_tests {
    use super::*;
    use crate::{Player, StepInput};

    struct Flat;
    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }
    }

    /// A fare gate that has closed behind the player holds a body and not the camera, which
    /// jumped from over the shoulder into the head at every gate.
    #[test]
    fn a_clear_leaf_holds_a_body_and_not_the_camera() {
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        cw.load_blocking(DVec3::ZERO, 78.0);
        let (half, at) = (DVec3::new(0.5, 1.1, 0.08), DVec3::new(0.0, 1.1, 0.0));
        let (eye, back) = (DVec3::new(0.0, 1.5, 1.0), DVec3::NEG_Z);
        for clear in [false, true] {
            let leaf = MovableBox::new(&mut cw, half, at, 0.0);
            let leaf = if clear { leaf.clear(&mut cw) } else { leaf };
            cw.step_physics();
            assert!(cw.sphere_cast(eye, back, 3.0, 0.2, layer::WORLD, None).is_some());
            assert_eq!(cw.lens_cast(eye, back, 3.0, 0.2, layer::WORLD, None).is_none(), clear);
            assert_eq!(cw.lens_ray(eye, back, 3.0, layer::WORLD, None).is_none(), clear);
            leaf.remove(&mut cw);
        }
    }

    /// The guard goes on over a drawn rail so that no jump clears it. The camera behind a rider on an
    /// escalator met that unseen wall and jumped into the head.
    #[test]
    fn a_guard_over_a_rail_holds_a_body_and_not_the_camera() {
        let wall = |y0: f64, y1: f64| vec![[[-2.0, y0, 0.0], [2.0, y0, 0.0], [2.0, y1, 0.0]], [[-2.0, y0, 0.0], [2.0, y1, 0.0], [-2.0, y1, 0.0]]];
        let part = DeckPart { barrier: wall(-0.2, 1.067), guard: wall(1.067, 1.6), ..Default::default() };
        let decks = Decks { parts: vec![part], ..Default::default() };
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty().with_decks(decks)), 1);
        cw.load_blocking(DVec3::ZERO, 78.0);
        cw.step_physics();
        for (y, rail) in [(0.8, true), (1.4, false)] {
            let eye = DVec3::new(0.0, y, 1.0);
            assert!(cw.raycast(eye, DVec3::NEG_Z, 3.0, layer::WORLD, None).is_some() && cw.sphere_cast(eye, DVec3::NEG_Z, 3.0, 0.1, layer::WORLD, None).is_some(), "a body at {y} m is held");
            assert_eq!(cw.lens_ray(eye, DVec3::NEG_Z, 3.0, layer::WORLD, None).is_some(), rail, "the lens at {y} m");
            assert_eq!(cw.lens_cast(eye, DVec3::NEG_Z, 3.0, 0.1, layer::WORLD, None).is_some(), rail, "the lens at {y} m");
        }
        let mut p = Player::new(DVec3::new(0.0, 0.05, 2.0), std::f64::consts::PI);
        for k in 0..240 {
            p.fixed_step(&mut cw, &StepInput { move_y: 1.0, sprint: true, jump: k % 20 == 0, ..Default::default() });
        }
        assert!(p.character.feet().z > 0.2, "over the rail: {:?}", p.character.feet());
    }

    #[test]
    fn exposed_soil_only_carries_an_arrival_where_its_surface_is_solid_and_open() {
        struct Bank;
        impl GroundProvider for Bank {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
            fn arrival_grade_y(&self, _: f64, _: f64) -> Option<f64> { Some(5.0) }
            fn terrain_cut(&self, x: f64, _: f64) -> Option<f64> { (x > 6.0).then_some(0.0) }
            fn surface_tile(&self, key: TileKey) -> Option<SurfaceMesh> {
                if key != TileKey::of(4.0, 4.0) { return None; }
                Some(SurfaceMesh {
                    street: vec![
                        [[1., 5., 1.], [1., 5., 9.], [9., 5., 9.]],
                        [[1., 5., 1.], [9., 5., 9.], [9., 5., 1.]],
                    ],
                    ..SurfaceMesh::default()
                })
            }
        }
        let mut world = CollisionWorld::new(Arc::new(Bank), Arc::new(BuildingSet::empty()), 1);
        assert_eq!(world.arrival_y(3., 4.), 0., "no resident tile yet");
        world.load_blocking(DVec3::new(4., 0., 4.), 8.);
        assert!((world.arrival_y(3., 4.) - 5.).abs() < 0.001);
        assert_eq!(world.arrival_y(3., 10.), 0., "the mesh ends before the hint");
        assert_eq!(world.arrival_y(7., 4.), 0., "cut below a hillside");
        assert_eq!(world.surface_below(3., 4., 0.5), 0., "a walker on a lower floor stays there");
        let ring = [[2., 3.], [4., 3.], [4., 5.], [2., 5.]];
        let floor = [[[2., 0., 3.], [2., 0., 5.], [4., 0., 5.]], [[2., 0., 3.], [4., 0., 5.], [4., 0., 3.]]];
        world.open_building(1, &ring, &floor, &[]);
        assert_eq!(world.arrival_y(3., 4.), 0., "open building owns its floor");
        world.close_building(1);
        assert!((world.arrival_y(3., 4.) - 5.).abs() < 0.001);
    }

    #[test]
    fn preparing_an_arrival_requests_all_missing_contacts_without_moving_the_player() {
        use std::sync::Mutex;

        #[derive(Default)]
        struct Feed {
            requests: Mutex<Vec<TileKey>>,
            ready: Mutex<HashSet<TileKey>>,
        }
        impl TileFeed for Feed {
            fn fetch(&self, _: TileKey, _: (f64, f64)) -> Option<BuiltTile> {
                panic!("a preview must leave the active stream alone");
            }
            fn prefetch(&self, key: TileKey, _: (f64, f64)) -> bool {
                self.requests.lock().unwrap().push(key);
                self.ready.lock().unwrap().contains(&key)
            }
        }

        let feed = Arc::new(Feed::default());
        let mut world = CollisionWorld::fed(Arc::new(Flat), Arc::new(BuildingSet::empty()), feed.clone());
        world.lockstep = true;
        let at = DVec3::new(351., 0., -809.);
        let step = CollisionWorld::wanted(at.x, at.z, STEP_RADIUS_M);
        let full = CollisionWorld::wanted(at.x, at.z, LOAD_RADIUS_M);
        assert!(full.len() > step.len() && step.len() > 1);
        assert!(!world.prefetch_arrival(at));
        assert_eq!(*feed.requests.lock().unwrap(), step);
        feed.ready.lock().unwrap().extend(step.iter().skip(1));
        assert!(!world.prefetch_arrival(at));
        feed.ready.lock().unwrap().insert(step[0]);
        assert!(world.prefetch_arrival(at));
        world.multi_level = true;
        feed.requests.lock().unwrap().clear();
        assert!(!world.prefetch_arrival(at));
        assert_eq!(*feed.requests.lock().unwrap(), full);
        feed.ready.lock().unwrap().extend(full);
        assert!(world.prefetch_arrival(at));
        assert!(world.resident.is_empty() && world.pending.is_empty() && world.requested.is_empty());
    }

    #[test]
    fn a_body_in_an_open_building_meets_a_movable_box_but_not_the_fixed_world() {
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        cw.load_blocking(DVec3::ZERO, 78.0);
        let ring = [[-3.0, -3.0], [3.0, -3.0], [3.0, 3.0], [-3.0, 3.0]];
        let floor = [
            [[-3.0, 0.0, -3.0], [-3.0, 0.0, 3.0], [3.0, 0.0, 3.0]],
            [[-3.0, 0.0, -3.0], [3.0, 0.0, 3.0], [3.0, 0.0, -3.0]],
        ];
        cw.open_building(1, &ring, &floor, &[]);
        let door = MovableBox::new(&mut cw, DVec3::new(3.0, 1.0, 0.05), DVec3::new(0.0, 1.0, 0.0), 0.0);
        // a fixed collider of the world's own, inside the outline and not of the shell
        let fixed = ColliderBuilder::cuboid(3.0, 1.0, 0.05)
            .translation(Vector::new(0.0, 1.0, 1.0))
            .collision_groups(InteractionGroups::new(layer::WORLD, Group::ALL, InteractionTestMode::And))
            .build();
        cw.physics.insert_collider(fixed, None);
        cw.step_physics();
        let mut player = Player::new(DVec3::new(0.0, 0.0, -2.0), 0.0);
        let forward = StepInput { move_y: 1.0, ..Default::default() };
        for _ in 0..600 {
            player.fixed_step(&mut cw, &forward);
        }
        let z = player.position(&cw).z;
        assert!(z < -0.3, "walked through the door to {z}");
        door.move_to(&mut cw, DVec3::new(0.0, 20.0, 0.0), 0.0);
        cw.step_physics();
        for _ in 0..600 {
            player.fixed_step(&mut cw, &forward);
        }
        let z = player.position(&cw).z;
        assert!(z > 1.5, "stopped at {z}");
    }

    /// Hills of up to 30%, their ridges at every angle to the way.
    struct Hills;

    impl GroundProvider for Hills {
        fn ground_y(&self, x: f64, z: f64) -> f64 {
            6.0 * (x * 0.031 + 0.4).sin() * (z * 0.047).cos() + 0.35 * (x * 0.31 + z * 0.23).sin()
        }
    }

    /// [`ground_edges`] is for a body that slides on the ground. Feet and wheels do as before,
    /// up to where the car's own body scrapes the ground; there it is jolted no harder.
    #[test]
    fn smooth_ground_edges_change_nothing_for_wheels_and_feet() {
        /// Where it was each step, its speed, and the steps in which the car's body was on the ground.
        type Way = (Vec<DVec3>, Vec<DVec3>, Vec<usize>);
        let way = |smooth: bool, drives: Option<f64>| -> Way {
            let mut cw = CollisionWorld::new(Arc::new(Hills), Arc::new(BuildingSet::empty()), 1);
            cw.load_blocking(DVec3::ZERO, 150.0);
            let mut player = Player::new(DVec3::new(-3.0, Hills.ground_y(-3.0, 0.0), 0.0), 0.4);
            let car = drives.map(|_| {
                let car = player.spawn_vehicle(&mut cw, 0.0, 0.0, 0.4);
                player.enter_vehicle(car);
                player.vehicles[car].body
            });
            let (mut at, mut speed, mut scraped) = (vec![], vec![], vec![]);
            for k in 0..900usize {
                for (_, c) in cw.physics.colliders.iter_mut() {
                    if let Some(field) = c.shape_mut().as_heightfield_mut() {
                        field.set_flags(ground_edges(smooth));
                    }
                }
                let steer = 0.3 * (k as f64 * 0.02).sin();
                let slow = k > 700;
                player.fixed_step(&mut cw, &match drives {
                    Some(throttle) => StepInput { throttle: if slow { 0.0 } else { throttle }, brake: f64::from(u8::from(slow)), steer, analog_steer: true, ..Default::default() },
                    None => StepInput { move_y: 1.0, move_x: steer, sprint: k > 300, jump: k % 200 == 150, ..Default::default() },
                });
                at.push(player.position(&cw));
                if let Some(car) = car {
                    let body = &cw.physics.bodies[car];
                    speed.push(DVec3::from(body.linvel().to_array().map(f64::from)));
                    let on_ground = |c: &ColliderHandle| {
                        cw.physics.narrow_phase.contact_pairs_with(*c).any(|p| {
                            let other = if p.collider1 == *c { p.collider2 } else { p.collider1 };
                            cw.physics.colliders[other].shape().as_heightfield().is_some() && p.has_any_active_contact()
                        })
                    };
                    if body.colliders().iter().any(on_ground) {
                        scraped.push(k);
                    }
                }
            }
            (at, speed, scraped)
        };
        for (what, drives) in [("on foot", None), ("driving slowly", Some(0.25)), ("driving", Some(0.4)), ("flat out", Some(1.0))] {
            let [sharp, smooth] = [false, true].map(|s| way(s, drives));
            let first = sharp.0.iter().zip(&smooth.0).position(|(a, b)| a != b);
            let jolt = |w: &Way| w.1.windows(2).map(|v| v[0].distance(v[1])).fold(0.0, f64::max);
            let end = |w: &Way| w.0[899].distance(w.0[0]);
            println!("{what}: {:.0} m and {:.0} m far, apart from step {first:?}; the body on the ground {} and {} steps, first {:?}, hardest jolt {:.2} and {:.2} m/s", end(&sharp), end(&smooth), sharp.2.len(), smooth.2.len(), sharp.2.first(), jolt(&sharp), jolt(&smooth));
            if let Some(first) = first {
                assert!(sharp.2.first().is_some_and(|k| *k <= first), "{what}: apart from step {first} with only its wheels on the ground");
                assert!(jolt(&smooth) < 1.1 * jolt(&sharp), "{what}: jolted harder");
            }
        }
    }
}
