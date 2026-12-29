//! A headless collision census of the world as `--play` builds it (no GPU).
//!
//!   EO_CENSUS_STEP=32 cargo run --release -p eo-player --example collision_census -- [out.json]
//!
//! The world: play's switches first (the street survey, Market Street brick,
//! the High tier's urban kerb edges, `--subway`'s stairwell openings, the
//! street trees, the surveyed furniture and tree basins, the High tier's kit
//! detail and facade clutter level 1, the kit relief); the street as
//! eo-app/src/streets.rs builds it (`StreetCity::load_with_park_widths`, Golden
//! Gate Park being on in the play look) and the grade-separated roads with
//! tunnels on it (`eo_structures::cache::build_joined_cached`, as
//! eo-app/src/structures.rs); wrapped in `WorldGround` with
//! `with_detail_or_cached_relief`, as play.rs `collision_world`; every
//! `City.buildings` record as `BuildingSet::from_city` with the construction
//! lift and the tunnel approaches left open; the permanent decks play installs
//! (landmark access decks, the bridge roads when the structures do not carry
//! them, the promenades, the landmark footway paving and floating-dock tops),
//! always built (`EO_CENSUS_LANDMARKS=0` only skips the (e) listing).
//!
//! Tiles are sampled by key, not by rank, so two runs over different street
//! worlds measure the same tiles: tile (x, z) is kept when
//! `splitmix64((x as u32) << 32 | (z as u32)) % EO_CENSUS_STEP == 0` (about one
//! in `EO_CENSUS_STEP`, default 8). Tiles touching Golden Gate Park are left out
//! and listed (play wraps the ground there in eo-app's `ParkGround`, which a
//! headless tool cannot build). Each kept tile is cooked with
//! `eo_player::world::cook_tile`, its eight neighbours with it, and rays are
//! cast at those colliders (parry, in each collider's own frame, as
//! `CollisionWorld::raycast` does). A hit on the tile's merged STREET or WORLD
//! surface collider is attributed to its source (the drawn street paving, a
//! structure deck, a drawn kerb face or a structure barrier) by casting the
//! same ray at each source's triangles alone. It measures:
//!
//! * (a) streets: each drawn near-street triangle (`StreetWorld::drawn_mesh`,
//!   the mesh the renderer draws) by layer: area collided, under a lid (split
//!   into drawn-over-drawn and colliders with no drawn surface), with a floor
//!   further down, with no floor within reach, collided but not on STREET;
//! * (b) kerb faces as faces, not triangles (a quad's two halves joined), probed
//!   every 2 m along their length at the middle of their visible band, toward
//!   them from the front their drawn normal faces: collided or not, the back
//!   lying in a run's carriageway band the front is not in, drawn carriageway
//!   on both sides (and standing in it), buried under or standing over the
//!   paving; structure barriers with drawn carriageway on both sides;
//! * (c) drivability: a 2 m grid over the drawn carriageway: STREET support,
//!   lids, and WORLD faces met by a wheel-height sweep along the run;
//! * (d) buildings: which records get a prism and why not, the kit's drawn floor
//!   and top (eo-render `kit_floor`, eo-kit `plan_building`, the near rung's
//!   parts as `build_rung` emits them through the mesh `Clamp`, and the facade
//!   clutter's pieces) against the prism, drawn kit volume under head height
//!   standing outside the record ring, footprints reaching past their tile;
//! * (e) drawn with no collider: every landmark structure, landmark near draw
//!   and quay-wall triangle, its centroid tested against the permanent decks'
//!   and the structures' colliders; prop placements and the far/coarse street
//!   strips (context: drawn only beyond ~220 m).
//!
//! Writes the census as JSON (first argument, default
//! `~/Code/earth/streets-ground-evidence/census.json`) and the worst hits as
//! CSV beside it (`<stem>-worst.csv`: kind,x,z,y,mag), one site per 4 m cell
//! per kind (area and length kinds summed over the cell, the others its
//! largest), ties broken by position; the JSON's `worst_kinds` says what each
//! kind's `mag` is.
//!
//! Environment: `EO_CENSUS_STEP` (default 8), `EO_CENSUS_THREADS` (default 6),
//! `EO_CENSUS_LIMIT` (stop after this many sampled tiles, in key order),
//! `EO_CENSUS_LANDMARKS=0`, `EO_CENSUS_PROPS=0`, `EO_CENSUS_KIT=0` (skip the
//! (e) landmark listing, the props, the kit), `EO_CENSUS_CACHE=<dir>` (read
//! and write the street world and structures caches there; unset: built).
//!
//! Not reproduced headless (eo-app or eo-render only): Golden Gate Park's
//! ground and walk-in buildings (`ParkGround`; its tiles are left out), the
//! park's own structures, the beaver house, supermarket and gas station
//! collision swaps, the shore press on the carpet (eo-water), the far-shore
//! DEM, the scanned rock outcrops, the floating-dock sides (props + boats), the
//! ocean swim ground, the garage portal decks in `plan_kit_building`, the
//! corridor palms, and the detail-ground provider eo-render installs (bank
//! weighted heights in the park's patches): headless the terrain is the cooked
//! relief, and the JSON records which.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use eo_player::street_ground::StreetGround;
use eo_player::world::{self, BuildingSet, GroundProvider, LOAD_RADIUS_M, STEP_RADIUS_M, TILE_SIZE_M, TileKey, layer};
use eo_player::{DeckOpening, DeckPart, Decks, PrismCut, WorldGround};
use eo_street::{Layer, StreetWorld};
use eo_structures::StructureWorld;
use glam::DVec3;
use rapier3d::prelude::*;
use serde_json::{Value, json};

/// A ray hit this close to the drawn surface is the drawn surface: the task's
/// 3 cm, over the f32 rounding of city coordinates (about a millimetre) and the
/// paint's lift over the carriageway (millimetres), under a kerb's 15 cm rise.
const ON_SURFACE_M: f64 = 0.03;
/// Rays start this far over the drawn surface, so a collider standing just
/// over it (a lid) is met first.
const RAY_START_ABOVE_M: f64 = 0.5;
/// Below the drawn surface a floor further than this counts as none: a body
/// would fall through to the heightfield or out of the world.
const FLOOR_REACH_M: f64 = 2.0;
/// The kerb-face probe starts this far out from the face, along its normal.
const KERB_PROBE_OUT_M: f64 = 0.3;
/// A kerb face's foot more than this under the paving on both sides is buried
/// (the task's 5 cm).
const BURIED_FOOT_M: f64 = 0.05;
/// A face standing in a roadway is a wall for anything under this height over
/// the paving: about a car body's height (the default car is 1.45 m tall).
const BODY_BAND_M: f64 = 2.0;
/// The drivability grid's spacing (the task's 2 m).
const DRIVE_GRID_M: f64 = 2.0;
/// Kerb faces and structure barriers are probed this often along their
/// length, as densely as the drivability grid samples the carriageway.
const FACE_SAMPLE_M: f64 = DRIVE_GRID_M;
/// The sweep's height over the carriageway (the task's 0.3 m): under the
/// default car's 0.34 m wheel radius (eo-player vehicle.rs), so a face a
/// wheel would meet lies across it.
const WHEEL_HEIGHT_M: f64 = 0.3;
/// The plan gradient of the kerb distance (`TileMesh::kerb`) is 1 across a
/// carriageway; under this the triangle has no usable across direction
/// (a junction pad's or a taper's vertices).
const KERB_GRADIENT_MIN: f64 = 0.5;
/// A permanent deck is probed from a tile when its bounds come this close to
/// the tile or the tile's drawn mesh: the drive sweep reaches one grid step
/// past the tile's edge.
const DECK_CULL_MARGIN_M: f64 = 2.0 * DRIVE_GRID_M;
/// Two triangles sharing an edge whose planes fold by less than about 10
/// degrees (this cosine) are one face: a quad split on its diagonal, a little
/// twisted where its foot and top follow different grades; a barrier's top
/// meets its side at a far larger angle.
const FACE_FOLD_COS: f64 = 0.985;
/// A ray at a source's own triangles meeting them within this of the merged
/// collider's hit is that hit: the same f32 triangles about a different
/// centre round within a millimetre.
const ATTRIBUTE_TOL_M: f64 = 0.001;
/// A kerb face with another kerb face this close behind it is one side of a
/// wall (eo-street's retaining wall closes its 0.30 m coping behind with a
/// second face, mesh.rs `COPING_WIDTH_M`): the wall's plan length counts once,
/// half to each side. A bike lane's buffer island is wider than this.
const WALL_PAIR_M: f64 = 0.35;
/// Worst hits within one cell of this size are one capture site.
const DEDUPE_CELL_M: f64 = 4.0;
/// Worst hits kept per kind in the CSV.
const WORST_PER_KIND: usize = 300;
/// Reporting buckets for building height mismatches (m): half a storey, a
/// tall kerb-to-floor step, a storey. A building is a worst-hit site only past
/// the first.
const BUILDING_BUCKETS_M: [f64; 3] = [0.5, 1.0, 3.0];
/// A footprint reaching past its centroid's tile by a quarter tile is
/// reported on its own (between none and the step radius).
const OVERHANG_QUARTER_TILE_M: f64 = TILE_SIZE_M / 4.0;
/// Drawn kit volume further than a body's radius past the record ring is
/// volume a body can walk into (eo-player tuning `capsule::RADIUS_M`).
const PART_OUTSIDE_M: f64 = eo_player::tuning::capsule::RADIUS_M;
/// Only drawn kit vertices under the walker's full capsule height over the
/// drawn floor can be walked into (a canopy or cornice passes overhead).
const WALK_INTO_HEIGHT_M: f64 = 2.0 * (eo_player::tuning::capsule::RADIUS_M + eo_player::tuning::capsule::HALF_HEIGHT_M);
/// (solids) A landmark mesh within this (m, in plan) of a drawn-solid site is named at it.
const SOLID_SITE_M: f64 = 1.5;
/// The High tier's facade clutter level (eo-app quality.rs `facade_clutter: Some(1)`).
const HIGH_FACADE_CLUTTER: u8 = 1;

const LAYERS: [Layer; 8] = [Layer::Carriageway, Layer::CurbFace, Layer::CurbTop, Layer::Sidewalk, Layer::Ramp, Layer::Verge, Layer::Marking, Layer::Ground];

/// What a collider is: by how `cook_tile` and `deck_colliders` build it, and
/// for a tile's merged surface colliders (`Street`, `Barrier`), by its source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Kind {
    Terrain,
    CutTerrain,
    Prism,
    /// A tile's merged STREET surface, its source not found.
    Street,
    /// A tile's merged WORLD barrier surface, its source not found.
    Barrier,
    DrawnStreet,
    StructureDeck,
    Kerb,
    StructureBarrier,
    Deck,
    DeckBarrier,
    /// (`EO_CENSUS_SOLIDS`) a drawn solid: a landmark's mesh as drawn (eo-player solids.rs).
    Solid,
}
const NK: usize = 12;
const KINDS: [Kind; NK] = [
    Kind::Terrain,
    Kind::CutTerrain,
    Kind::Prism,
    Kind::Street,
    Kind::Barrier,
    Kind::DrawnStreet,
    Kind::StructureDeck,
    Kind::Kerb,
    Kind::StructureBarrier,
    Kind::Deck,
    Kind::DeckBarrier,
    Kind::Solid,
];

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Terrain => "terrain",
            Kind::CutTerrain => "cut_terrain",
            Kind::Prism => "prism",
            Kind::Street => "street_unattributed",
            Kind::Barrier => "barrier_unattributed",
            Kind::DrawnStreet => "drawn_street",
            Kind::StructureDeck => "structure_deck",
            Kind::Kerb => "kerb",
            Kind::StructureBarrier => "structure_barrier",
            Kind::Deck => "deck",
            Kind::DeckBarrier => "deck_barrier",
            Kind::Solid => "drawn_solid",
        }
    }
    /// Whether the renderer draws a surface where this collider stands: the
    /// street paving, the ground carpet (the heightfield and the cut ground
    /// are cooked from it), kerbs, the structures and the landmark decks are
    /// drawn; a building prism stands for a kit building drawn on its own
    /// (section d). None: not attributed.
    fn drawn(self) -> Option<bool> {
        match self {
            Kind::Prism => Some(false),
            Kind::Street | Kind::Barrier => None,
            _ => Some(true),
        }
    }
    /// Of a cooked tile's collider.
    fn of_tile(c: &Collider) -> Kind {
        if c.shape().as_heightfield().is_some() {
            return Kind::Terrain;
        }
        let m = c.collision_groups().memberships;
        if eo_player::solids::is_solid(c.user_data) {
            Kind::Solid
        } else if m.contains(layer::STREET) && m.contains(layer::WORLD) {
            Kind::CutTerrain
        } else if m.contains(layer::STREET) {
            Kind::Street
        } else if c.friction() == eo_player::tuning::world::BUILDING_FRICTION {
            Kind::Prism
        } else {
            Kind::Barrier
        }
    }
    /// Of a permanent deck's collider.
    fn of_deck(c: &Collider) -> Kind {
        if c.collision_groups().memberships.contains(layer::STREET) { Kind::Deck } else { Kind::DeckBarrier }
    }
}

struct Shape {
    c: Collider,
    kind: Kind,
    groups: Group,
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Shape {
    fn new(c: Collider, kind: Kind) -> Self {
        let a = c.compute_aabb();
        let groups = c.collision_groups().memberships;
        let lo = [a.mins.x as f64, a.mins.y as f64, a.mins.z as f64];
        let hi = [a.maxs.x as f64, a.maxs.y as f64, a.maxs.z as f64];
        Self { c, kind, groups, lo, hi }
    }

    /// A triangle soup as one trimesh about its own centre (as `surface_collider` builds it).
    fn soup(tris: &[[[f64; 3]; 3]], kind: Kind, group: Group) -> Option<Self> {
        if tris.is_empty() {
            return None;
        }
        let n = (tris.len() * 3) as f64;
        let centre = [tris.iter().flatten().map(|p| p[0]).sum::<f64>() / n, tris.iter().flatten().map(|p| p[2]).sum::<f64>() / n].map(|c| f64::from(c as f32));
        let verts: Vec<Vector> = tris.iter().flatten().map(|p| Vector::new((p[0] - centre[0]) as f32, p[1] as f32, (p[2] - centre[1]) as f32)).collect();
        let idx: Vec<[u32; 3]> = (0..tris.len() as u32).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        let c = ColliderBuilder::trimesh(verts, idx)
            .ok()?
            .translation(Vector::new(centre[0] as f32, 0.0, centre[1] as f32))
            .collision_groups(InteractionGroups::new(group, Group::ALL, InteractionTestMode::And))
            .build();
        Some(Self::new(c, kind))
    }

    fn meets(&self, lo: DVec3, hi: DVec3) -> bool {
        !(lo.x > self.hi[0] || hi.x < self.lo[0] || lo.y > self.hi[1] || hi.y < self.lo[1] || lo.z > self.hi[2] || hi.z < self.lo[2])
    }

    /// The ray's time of impact within `max`, in the collider's own frame as `CollisionWorld::raycast` casts.
    fn cast(&self, o: DVec3, dir: DVec3, max: f64) -> Option<f64> {
        let e = o + dir * max;
        if !self.meets(o.min(e), o.max(e)) {
            return None;
        }
        let pose = self.c.position();
        let t = DVec3::new(pose.translation.x as f64, pose.translation.y as f64, pose.translation.z as f64);
        let off = o - t;
        let inv = pose.rotation.inverse();
        let ray = Ray::new(inv * Vector::new(off.x as f32, off.y as f32, off.z as f32), inv * Vector::new(dir.x as f32, dir.y as f32, dir.z as f32));
        self.c.shape().cast_local_ray(&ray, max as f32, true).map(f64::from)
    }

    /// Whether the collider's surface passes within `tol` of `p`.
    fn near(&self, p: DVec3, tol: f64) -> bool {
        let d = DVec3::splat(tol);
        if !self.meets(p - d, p + d) {
            return false;
        }
        let pose = self.c.position();
        let off = p - DVec3::new(pose.translation.x as f64, pose.translation.y as f64, pose.translation.z as f64);
        let local = pose.rotation.inverse() * Vector::new(off.x as f32, off.y as f32, off.z as f32);
        f64::from(self.c.shape().distance_to_local_point(local, false)) <= tol
    }
}

#[derive(Clone, Copy, Debug)]
struct Hit {
    toi: f64,
    kind: Kind,
    groups: Group,
}

/// The colliders a tile's rays meet: its own, its neighbours' prisms, the decks over it.
struct Probe<'a> {
    own: Vec<Shape>,
    decks: Vec<&'a Shape>,
    /// The tile's and its neighbours' surface sources (drawn street, structure
    /// decks, kerbs, structure barriers), each alone, for attribution only.
    sources: Vec<Shape>,
    /// The analytic prisms of the tile and its neighbours (`BuiltTile::prisms`).
    prisms: Vec<world::Prism>,
}

impl Probe<'_> {
    /// How far inside a building prism (x, y, z) stands, in plan (over its
    /// base, under its top by more than the tolerance), or None.
    fn in_prism(&self, x: f64, y: f64, z: f64) -> Option<f64> {
        self.prisms
            .iter()
            .filter(|p| x >= p.min[0] && x <= p.max[0] && z >= p.min[1] && z <= p.max[1] && y > p.base_y && y < p.top_y - ON_SURFACE_M && world::point_in_ring(x, z, &p.ring))
            .map(|p| world::distance_to_ring(x, z, &p.ring))
            .reduce(f64::max)
    }

    /// The nearest hit along `dir` within `max` on a collider that is a member
    /// of `want`, a merged surface collider's hit attributed to its source.
    fn cast(&self, o: DVec3, dir: DVec3, max: f64, want: Group) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        for s in self.own.iter().chain(self.decks.iter().copied()) {
            if !s.groups.intersects(want) {
                continue;
            }
            let limit = best.map_or(max, |b| b.toi);
            if let Some(toi) = s.cast(o, dir, limit) {
                if best.is_none_or(|b| toi < b.toi) {
                    best = Some(Hit { toi, kind: s.kind, groups: s.groups });
                }
            }
        }
        let mut hit = best?;
        if matches!(hit.kind, Kind::Street | Kind::Barrier) {
            let group = if hit.kind == Kind::Street { layer::STREET } else { layer::WORLD };
            let mut src: Option<(f64, Kind)> = None;
            for s in self.sources.iter().filter(|s| s.groups.intersects(group)) {
                if let Some(toi) = s.cast(o, dir, hit.toi + ATTRIBUTE_TOL_M) {
                    let err = (toi - hit.toi).abs();
                    if err <= ATTRIBUTE_TOL_M && src.is_none_or(|b| err < b.0) {
                        src = Some((err, s.kind));
                    }
                }
            }
            if let Some((_, k)) = src {
                hit.kind = k;
            }
        }
        Some(hit)
    }

    /// Whether a ray meets a source of `kind` within `max`.
    fn meets_source(&self, o: DVec3, dir: DVec3, max: f64, kind: Kind) -> bool {
        self.sources.iter().filter(|s| s.kind == kind).any(|s| s.cast(o, dir, max).is_some())
    }

    /// The first surface met going down from `top` within `reach`.
    fn down(&self, x: f64, z: f64, top: f64, reach: f64, want: Group) -> Option<(f64, Hit)> {
        self.cast(DVec3::new(x, top, z), DVec3::NEG_Y, reach, want).map(|h| (top - h.toi, h))
    }
}

#[derive(Clone, Copy, Default)]
struct LayerTot {
    tris: usize,
    drawn: f64,
    collided: f64,
    lid: f64,
    lid_by: [f64; NK],
    below: f64,
    no_floor: f64,
    off_street: f64,
    in_prism: f64,
}

impl LayerTot {
    fn merge(&mut self, b: &LayerTot) {
        self.tris += b.tris;
        self.drawn += b.drawn;
        self.collided += b.collided;
        self.lid += b.lid;
        self.below += b.below;
        self.no_floor += b.no_floor;
        self.off_street += b.off_street;
        self.in_prism += b.in_prism;
        for k in 0..NK {
            self.lid_by[k] += b.lid_by[k];
        }
    }
    /// The lid area by whether its collider is drawn: (drawn over drawn, no drawn surface, unattributed).
    fn lid_split(&self) -> (f64, f64, f64) {
        let mut s = (0.0, 0.0, 0.0);
        for k in KINDS {
            match k.drawn() {
                Some(true) => s.0 += self.lid_by[k as usize],
                Some(false) => s.1 += self.lid_by[k as usize],
                None => s.2 += self.lid_by[k as usize],
            }
        }
        s
    }
}

/// Probe samples and the face length they stand for.
#[derive(Clone, Copy, Default)]
struct Len {
    n: usize,
    m: f64,
}

impl Len {
    fn add(&mut self, m: f64) {
        self.n += 1;
        self.m += m;
    }
    fn merge(&mut self, o: Len) {
        self.n += o.n;
        self.m += o.m;
    }
    fn json(self) -> Value {
        json!({"samples": self.n, "length_m": round(self.m, 1)})
    }
}

#[derive(Clone, Copy, Default)]
struct KerbTot {
    /// Faces (a quad's two triangles are one) and their length, each once.
    faces: usize,
    face_m: f64,
    /// Faces drawn as one triangle (a clipped piece, or a quad's surviving half).
    single_triangle_faces: usize,
    /// The plan length: a wall's two back-to-back faces counted once.
    plan_m: f64,
    samples: Len,
    collided: Len,
    occluded: Len,
    no_collider: Len,
    foot_on_other_run: Len,
    carriageway_both_sides: Len,
    standing_in_roadway: Len,
    buried: Len,
    stub_over_paving: Len,
}

impl KerbTot {
    fn merge(&mut self, o: &KerbTot) {
        self.faces += o.faces;
        self.face_m += o.face_m;
        self.single_triangle_faces += o.single_triangle_faces;
        self.plan_m += o.plan_m;
        for (a, b) in [
            (&mut self.samples, o.samples),
            (&mut self.collided, o.collided),
            (&mut self.occluded, o.occluded),
            (&mut self.no_collider, o.no_collider),
            (&mut self.foot_on_other_run, o.foot_on_other_run),
            (&mut self.carriageway_both_sides, o.carriageway_both_sides),
            (&mut self.standing_in_roadway, o.standing_in_roadway),
            (&mut self.buried, o.buried),
            (&mut self.stub_over_paving, o.stub_over_paving),
        ] {
            a.merge(b);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DriveTot {
    points: usize,
    ok: usize,
    lid: usize,
    lid_by: [usize; NK],
    no_street: usize,
    overlap: usize,
    swept: usize,
    no_direction: usize,
    walls: usize,
    walls_by: [usize; NK],
    in_prism: usize,
    /// Points with a lid, no STREET support or a wall, each once.
    blocked: usize,
}

impl DriveTot {
    fn merge(&mut self, d: &DriveTot) {
        self.points += d.points;
        self.ok += d.ok;
        self.lid += d.lid;
        self.no_street += d.no_street;
        self.overlap += d.overlap;
        self.swept += d.swept;
        self.no_direction += d.no_direction;
        self.walls += d.walls;
        self.in_prism += d.in_prism;
        self.blocked += d.blocked;
        for k in 0..NK {
            self.lid_by[k] += d.lid_by[k];
            self.walls_by[k] += d.walls_by[k];
        }
    }
}

#[derive(Clone)]
struct Worst {
    kind: String,
    x: f64,
    z: f64,
    y: f64,
    mag: f64,
}

/// How a worst-hit kind's cells aggregate.
#[derive(Clone, Copy, PartialEq)]
enum Agg {
    Sum,
    Max,
}

/// What a worst-hit kind's `mag` is, and how one 4 m cell aggregates it.
fn mag_of(kind: &str) -> (&'static str, Agg) {
    match kind.split(':').next().unwrap_or(kind) {
        "no_floor" | "off_street" | "in_prism" => ("drawn area (m2), summed over the cell", Agg::Sum),
        "kerb_no_collider" | "kerb_foot_on_other_run" => ("kerb face length (m), summed over the cell", Agg::Sum),
        "lid" | "drive_lid" => ("height of the first collider over the drawn surface (m)", Agg::Max),
        "floor_below" => ("drop from the drawn surface to the first floor under it (m)", Agg::Max),
        "kerb_in_roadway" | "structure_barrier_in_roadway" => ("top over the carriageway paving (m)", Agg::Max),
        "kerb_buried" => ("foot under the lower side's paving (m)", Agg::Max),
        "kerb_stub" => ("top over the higher side's paving (m)", Agg::Max),
        "carriageway_overlap" => ("highest minus lowest drawn carriageway at the point (m)", Agg::Max),
        "drive_in_prism" => ("depth inside the building footprint, in plan (m)", Agg::Max),
        "drive_no_street" => ("gap to the first floor within 3 cm-2 m, or the 2 m reach (m)", Agg::Max),
        "drive_wall" => ("closeness: the 2 m sweep minus the distance to the face (m)", Agg::Max),
        "bldg_drawn_top_over_prism" | "bldg_prism_over_drawn_top" | "bldg_drawn_floor_under_prism" => ("height difference (m)", Agg::Max),
        "bldg_part_outside" => ("drawn kit volume's distance outside the record ring (m)", Agg::Max),
        "bldg_overhang_past_centroid_tile" => ("ring point's distance past its centroid's tile (m)", Agg::Max),
        _ => ("m", Agg::Max),
    }
}

/// One kit building against its prism.
struct KitRow {
    id: u32,
    floor_minus_base: f64,
    top_minus_top: f64,
    part_outside: f64,
    part_kind: String,
}

#[derive(Default)]
struct TileOut {
    key: (i32, i32),
    layers: [LayerTot; 8],
    kerb: KerbTot,
    /// Per buried kerb sample, its foot's depth under the lower side's paving; per stub, its top over the higher side's.
    kerb_buried_m: Vec<f64>,
    kerb_stub_m: Vec<f64>,
    structure_faces: usize,
    structure_barriers: Len,
    structure_in_roadway: Len,
    drive: DriveTot,
    kit: Vec<KitRow>,
    kit_unplanned: usize,
    kit_skipped_authored: usize,
    kit_skipped_claimed: usize,
    /// (solids) buildings whose parts out of the ring are boxes of their own.
    kit_parts_boxed: usize,
    props: BTreeMap<String, usize>,
    parked: usize,
    near_m2: f64,
    far_m2: f64,
    coarse_m2: f64,
    worst: Vec<Worst>,
    cook_ms: f64,
    colliders: usize,
}

struct Ctx<'a> {
    sw: &'a StreetWorld,
    structures: Option<&'a StructureWorld>,
    ground: &'a dyn GroundProvider,
    buildings: &'a BuildingSet,
    decks: &'a [Shape],
    kit: Option<&'a eo_kit::city::KitCity>,
    props: Option<&'a eo_props::PropsWorld>,
    claimed: &'a HashSet<usize>,
    /// (`EO_CENSUS_SOLIDS`, on by default) play's drawn solids (eo-player solids.rs, eo-app
    /// solids.rs): a kit building's prism from its drawn floor to its roof top, its parts
    /// standing out of the ring under a walker's reach boxes of their own.
    solids: bool,
    /// The kerb's side probes, out from the face: in front, the middle of the
    /// gutter pan (`gutter_width / 2`); behind, the middle of the kerb top
    /// (`curb_top_width / 2`); a structure barrier's both sides at the gutter's.
    front_m: f64,
    back_m: f64,
    side_m: f64,
    /// Grid points nearer a kerb line than this are not swept: a parked car's
    /// wheels stand within 18 in of the kerb (CVC 22502, `parking-curb-distance`),
    /// and the sweep along the run's tangent meets a bend's own kerb face there.
    sweep_clear_m: f64,
}

fn round(v: f64, d: i32) -> f64 {
    let k = 10f64.powi(d);
    (v * k).round() / k
}

fn env_num(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn env_on(k: &str) -> bool {
    std::env::var(k).map_or(true, |v| v != "0")
}

/// splitmix64's output function (Steele, Lea, Flood 2014): a fixed integer hash.
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Whether tile `key` is in the 1-in-`step` sample: by its key alone, so the
/// same tiles are kept whichever other tiles a world has.
fn sampled(key: (i32, i32), step: usize) -> bool {
    step <= 1 || splitmix64((u64::from(key.0 as u32) << 32) | u64::from(key.1 as u32)) % step as u64 == 0
}

fn tri_area(p: &[DVec3; 3]) -> f64 {
    0.5 * (p[1] - p[0]).cross(p[2] - p[0]).length()
}

fn tri_normal(p: &[DVec3; 3]) -> DVec3 {
    (p[1] - p[0]).cross(p[2] - p[0])
}

/// A drawn face: one triangle, or two consecutive triangles sharing an edge in
/// one plane (eo-street's `quad` writes a face's four corners and splits it on
/// its diagonal, [a b c] then [a c d]).
struct Face {
    tris: Vec<[DVec3; 3]>,
    /// Its horizontal normal (a kerb's: the drawn normal's, toward its front).
    nh: [f64; 2],
    area: f64,
}

/// Faces from triangles in mesh order, each with its horizontal normal: a
/// triangle with the next when the two share an edge and fold by less than
/// `FACE_FOLD_COS` (left to right, so a quad's halves pair before either
/// meets a neighbouring quad).
fn faces_of(tris: &[([DVec3; 3], [f64; 2])]) -> Vec<Face> {
    let mut out = vec![];
    let mut i = 0;
    while i < tris.len() {
        let (a, nh) = tris[i];
        let mut f = Face { tris: vec![a], nh, area: tri_area(&a) };
        if let Some((b, _)) = tris.get(i + 1) {
            let shared = a.iter().filter(|p| b.contains(p)).count();
            let (na, nb) = (tri_normal(&a), tri_normal(b));
            if shared == 2 && na.dot(nb).abs() >= FACE_FOLD_COS * na.length() * nb.length() {
                f.tris.push(*b);
                f.area += tri_area(b);
                i += 1;
            }
        }
        out.push(f);
        i += 1;
    }
    out
}

/// One probe station on a face: its plan point, the face's foot and top
/// there, and the length and area it stands for.
struct Sample {
    plan: [f64; 2],
    foot: f64,
    top: f64,
    len: f64,
    area: f64,
}

/// The face's length along its plan line, and its stations every
/// `FACE_SAMPLE_M`: at each, the vertical section through the whole face
/// (every edge of its triangles cut by the vertical plane there), its lowest
/// and highest points the foot and top.
fn face_samples(f: &Face) -> (f64, Vec<Sample>) {
    let h = [-f.nh[1], f.nh[0]];
    let t = |v: DVec3| v.x * h[0] + v.z * h[1];
    let (mut t0, mut t1) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in f.tris.iter().flatten() {
        t0 = t0.min(t(*v));
        t1 = t1.max(t(*v));
    }
    let len = t1 - t0;
    let n = ((len / FACE_SAMPLE_M).ceil() as usize).max(1);
    let mut out = vec![];
    for k in 0..n {
        let tk = t0 + (k as f64 + 0.5) * len / n as f64;
        let (mut lo, mut hi): (Option<DVec3>, Option<DVec3>) = (None, None);
        for tri in &f.tris {
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                let (a, b) = (t(tri[i]), t(tri[j]));
                if (a - b).abs() < 1e-9 {
                    continue;
                }
                let u = (tk - a) / (b - a);
                if !(-1e-9..=1.0 + 1e-9).contains(&u) {
                    continue;
                }
                let q = tri[i] + (tri[j] - tri[i]) * u;
                if lo.is_none_or(|l| q.y < l.y) {
                    lo = Some(q);
                }
                if hi.is_none_or(|l| q.y > l.y) {
                    hi = Some(q);
                }
            }
        }
        if let (Some(lo), Some(hi)) = (lo, hi) {
            out.push(Sample { plan: [0.5 * (lo.x + hi.x), 0.5 * (lo.z + hi.z)], foot: lo.y, top: hi.y, len: len / n as f64, area: f.area / n as f64 });
        }
    }
    if out.is_empty() {
        // no plan length (a sliver): one station at its centroid
        let vs: Vec<DVec3> = f.tris.iter().flatten().copied().collect();
        let c = vs.iter().copied().sum::<DVec3>() / vs.len() as f64;
        let (foot, top) = vs.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(v.y), a.1.max(v.y)));
        out.push(Sample { plan: [c.x, c.z], foot, top, len: 0.0, area: f.area });
    }
    (len.max(0.0), out)
}

/// A piece of a run's plan line, for its drawn carriageway band.
struct Seg {
    ei: usize,
    a: [f64; 2],
    b: [f64; 2],
    s0: f64,
    len: f64,
}

/// The runs near a tile whose drawn carriageway band can reach `[lo, hi]`.
fn band_segments(sw: &StreetWorld, key: (i32, i32), lo: [f64; 2], hi: [f64; 2]) -> Vec<Seg> {
    let mut runs: Vec<usize> = vec![];
    for dz in -1..=1 {
        for dx in -1..=1 {
            if let Some(t) = sw.tiles.get(&(key.0 + dx, key.1 + dz)) {
                runs.extend(t.spans.iter().map(|s| s.0 as usize));
            }
        }
    }
    runs.sort_unstable();
    runs.dedup();
    let mut out = vec![];
    for ei in runs {
        let e = &sw.plan.entries[ei];
        // (as `on_other_carriageway`'s road pieces: a structure leg has no drawn carriageway)
        if e.structure_leg.is_some() {
            continue;
        }
        for (i, w) in e.points.windows(2).enumerate() {
            let r = e.half;
            let (x0, x1) = (w[0][0].min(w[1][0]) - r, w[0][0].max(w[1][0]) + r);
            let (z0, z1) = (w[0][1].min(w[1][1]) - r, w[0][1].max(w[1][1]) + r);
            if x1 < lo[0] || x0 > hi[0] || z1 < lo[1] || z0 > hi[1] {
                continue;
            }
            let len = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            out.push(Seg { ei, a: w[0], b: w[1], s0: e.cum[i], len });
        }
    }
    out
}

/// The runs whose drawn carriageway band holds (x, z): within the half-width
/// the run is drawn at there (`half_at`, tapers included) across one of its
/// plan pieces, as `on_other_carriageway` tests its pieces.
fn runs_at(sw: &StreetWorld, segs: &[Seg], x: f64, z: f64) -> Vec<usize> {
    let mut out = vec![];
    for g in segs {
        if g.len < 1e-6 || out.contains(&g.ei) {
            continue;
        }
        let (dx, dz) = (g.b[0] - g.a[0], g.b[1] - g.a[1]);
        let t = ((x - g.a[0]) * dx + (z - g.a[1]) * dz) / (g.len * g.len);
        if !(0.0..=1.0).contains(&t) {
            continue;
        }
        let d = (x - g.a[0] - dx * t).hypot(z - g.a[1] - dz * t);
        if d < sw.half_at(g.ei, g.s0 + g.len * t) {
            out.push(g.ei);
        }
    }
    out
}

/// Whether the street draws carriageway paving at (x, z) within the
/// tolerance of `y` (the collided paving's height there).
fn carriageway_at(sw: &StreetWorld, x: f64, z: f64, y: f64) -> bool {
    sw.paved_layers(x, z).iter().any(|&(h, l)| l == Layer::Carriageway && (h - y).abs() <= ON_SURFACE_M)
}

/// eo-render `kit_floor` (kit.rs:528), copied: eo-render needs a GPU crate.
fn kit_floor(kc: &eo_kit::city::KitCity, sw: &StreetWorld, b: u32) -> eo_street::grounding::Floor {
    let rec = &kc.records[b as usize];
    let ring: Vec<[f64; 2]> = rec.polygon.iter().map(|p| [p.x, p.z]).collect();
    let front = eo_kit::pipeline::classify_loaded(rec).and_then(|c| eo_kit::pipeline::resolve_frame(rec, &c, &kc.world, b)).and_then(|(frame, front, _)| {
        if front.source != "street" && front.source != "service" {
            return None;
        }
        let fi = eo_kit::pipeline::front_edge_index(&frame, &front);
        frame.edges.iter().find(|e| e.index == fi).map(|e| eo_street::grounding::FrontEdge { start: [e.start.x, e.start.z], u: [e.u.x, e.u.z], n: [e.n.x, e.n.z], length: e.length })
    });
    sw.street_front_floor(&ring, front.as_ref())
}

/// Whether a triangle's centroid stands in a deck opening (`cook_tile` leaves those out of the tile's surfaces).
fn in_opening(openings: &[DeckOpening], t: &[[f64; 3]; 3]) -> bool {
    let c = [(t[0][0] + t[1][0] + t[2][0]) / 3.0, (t[0][2] + t[1][2] + t[2][2]) / 3.0];
    openings.iter().any(|o| world::point_in_ring(c[0], c[1], &o.ring))
}

/// The structures' collision triangles over a tile, as `StreetGround::surface_tile` adds them.
fn structure_surface(ctx: &Ctx, key: (i32, i32)) -> Option<Arc<eo_structures::StructureSurface>> {
    ctx.structures.and_then(|s| s.surface_tile_shared(key)).filter(|d| !d.street.is_empty() || !d.barrier.is_empty())
}

/// A tile's surface colliders split by source, each its own trimesh: the drawn
/// street's walkable paving (STREET) and kerb faces (WORLD), the structures'
/// decks (STREET) and barriers (WORLD), with the deck openings left out as
/// `cook_tile` leaves them.
fn source_shapes(ctx: &Ctx, key: (i32, i32)) -> Vec<Shape> {
    let open = &ctx.buildings.decks.openings;
    let m = ctx.sw.drawn_mesh(key);
    let p = |i: u32| m.positions[i as usize].map(f64::from);
    let (mut street, mut kerb) = (vec![], vec![]);
    for (t, &l) in m.indices.chunks_exact(3).zip(m.layers.iter()) {
        let tri = [p(t[0]), p(t[1]), p(t[2])];
        if in_opening(open, &tri) {
            continue;
        }
        match l {
            Layer::CurbFace => kerb.push(tri),
            Layer::Marking => {}
            l if l.walkable() => street.push(tri),
            _ => {}
        }
    }
    let mut out: Vec<Shape> = vec![];
    out.extend(Shape::soup(&street, Kind::DrawnStreet, layer::STREET));
    out.extend(Shape::soup(&kerb, Kind::Kerb, layer::WORLD));
    if let Some(d) = structure_surface(ctx, key) {
        let s: Vec<[[f64; 3]; 3]> = d.street.iter().filter(|t| !in_opening(open, t)).copied().collect();
        let b: Vec<[[f64; 3]; 3]> = d.barrier.iter().filter(|t| !in_opening(open, t)).copied().collect();
        out.extend(Shape::soup(&s, Kind::StructureDeck, layer::STREET));
        out.extend(Shape::soup(&b, Kind::StructureBarrier, layer::WORLD));
    }
    out
}

fn tile(ctx: &Ctx, key: (i32, i32)) -> TileOut {
    let mut out = TileOut { key, ..Default::default() };
    let tk = TileKey { x: key.0, z: key.1 };
    let (tx0, tz0) = tk.origin();
    let t0 = Instant::now();
    let built = world::cook_tile(tk, ctx.ground, ctx.buildings);
    out.cook_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut own: Vec<Shape> = built.colliders.iter().map(|c| Shape::new(c.clone(), Kind::of_tile(c))).collect();
    let mut prisms: Vec<world::Prism> = built.prisms.iter().cloned().collect();
    let mut sources = source_shapes(ctx, key);
    // the eight neighbours, cooked whole: play holds the tiles within 160 m of the body, so a
    // ray near this tile's edge meets theirs too (a footprint is keyed by its centroid's tile)
    for dz in -1..=1 {
        for dx in -1..=1 {
            if dx == 0 && dz == 0 {
                continue;
            }
            let nk = (key.0 + dx, key.1 + dz);
            let nb = world::cook_tile(TileKey { x: nk.0, z: nk.1 }, ctx.ground, ctx.buildings);
            own.extend(nb.colliders.iter().map(|c| Shape::new(c.clone(), Kind::of_tile(c))));
            prisms.extend(nb.prisms.iter().cloned());
            sources.extend(source_shapes(ctx, nk));
        }
    }
    let m = ctx.sw.drawn_mesh(key);
    // what the tile's rays reach: the tile and its drawn mesh (a kerb quad reaches past the tile)
    let (mut lo, mut hi) = ([tx0, tz0], [tx0 + TILE_SIZE_M, tz0 + TILE_SIZE_M]);
    for v in &m.positions {
        lo = [lo[0].min(v[0] as f64), lo[1].min(v[2] as f64)];
        hi = [hi[0].max(v[0] as f64), hi[1].max(v[2] as f64)];
    }
    let (lo, hi) = (lo.map(|c| c - DECK_CULL_MARGIN_M), hi.map(|c| c + DECK_CULL_MARGIN_M));
    let decks: Vec<&Shape> = ctx.decks.iter().filter(|s| s.lo[0] <= hi[0] && s.hi[0] >= lo[0] && s.lo[2] <= hi[1] && s.hi[2] >= lo[1]).collect();
    out.colliders = own.len() + decks.len();
    let probe = Probe { own, decks, sources, prisms };
    let segs = band_segments(ctx.sw, key, lo, hi);
    let all = layer::WORLD | layer::STREET;
    let mut worst = vec![];
    let mut push = |kind: String, x: f64, z: f64, y: f64, mag: f64| worst.push(Worst { kind, x, z, y, mag });

    let pos = |i: u32| {
        let v = m.positions[i as usize];
        DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)
    };
    // (c) the carriageway's grid samples: (y, across direction, plane normal, kerb distance)
    let cells = (TILE_SIZE_M / DRIVE_GRID_M).round() as usize;
    let mut grid: Vec<Option<(f64, Option<[f64; 2]>, DVec3, f64)>> = vec![None; cells * cells];
    let mut low: Vec<f64> = vec![f64::INFINITY; cells * cells];
    // (b) the kerb faces' triangles in mesh order, each with its drawn normal's horizontal part
    let mut kerb_tris: Vec<([DVec3; 3], [f64; 2])> = vec![];

    for (t, &l) in m.indices.chunks_exact(3).zip(m.layers.iter()) {
        let p = [pos(t[0]), pos(t[1]), pos(t[2])];
        let area = tri_area(&p);
        if !(area > 1e-6) {
            continue;
        }
        let c = (p[0] + p[1] + p[2]) / 3.0;
        let lt = &mut out.layers[l as usize];
        lt.tris += 1;
        lt.drawn += area;
        out.near_m2 += if l.walkable() { area } else { 0.0 };
        if l == Layer::CurbFace {
            // the drawn normal faces the kerb's front (eo-street `quad_normal` flips it toward
            // `face_ref`; the winding is the emitter's and says nothing of the front)
            let dn = m.normals.get(t[0] as usize).map_or([0.0; 3], |n| n.map(f64::from));
            let gn = tri_normal(&p);
            let (h, g) = (dn[0].hypot(dn[2]), gn.x.hypot(gn.z));
            let nh = if h > 1e-6 {
                [dn[0] / h, dn[2] / h]
            } else if g > 1e-9 {
                [gn.x / g, gn.z / g]
            } else {
                continue;
            };
            kerb_tris.push((p, nh));
            continue;
        }
        // (a) walkable layers and paint: straight down from over the centroid
        if l.walkable() && probe.in_prism(c.x, c.y, c.z).is_some() {
            lt.in_prism += area;
            push(format!("in_prism:{l:?}"), c.x, c.z, c.y, area);
        }
        let a = probe.down(c.x, c.z, c.y + RAY_START_ABOVE_M, RAY_START_ABOVE_M + FLOOR_REACH_M, all);
        match a {
            Some((y, h)) if (y - c.y).abs() <= ON_SURFACE_M => {
                lt.collided += area;
                if l.walkable() && !h.groups.contains(layer::STREET) && probe.down(c.x, c.z, c.y + ON_SURFACE_M, 2.0 * ON_SURFACE_M, layer::STREET).is_none() {
                    lt.off_street += area;
                    push(format!("off_street:{l:?}"), c.x, c.z, c.y, area);
                }
            }
            Some((y, h)) if y > c.y => {
                lt.lid += area;
                lt.lid_by[h.kind as usize] += area;
                push(format!("lid:{l:?}:{}", h.kind.name()), c.x, c.z, c.y, y - c.y);
            }
            Some((y, _)) => {
                lt.below += area;
                push(format!("floor_below:{l:?}"), c.x, c.z, c.y, c.y - y);
            }
            None => {
                lt.no_floor += area;
                push(format!("no_floor:{l:?}"), c.x, c.z, c.y, area);
            }
        }
        if l != Layer::Carriageway {
            continue;
        }
        // (c) rasterise the carriageway onto the 2 m grid
        let n = (p[1] - p[0]).cross(p[2] - p[0]);
        let n = if n.y < 0.0 { -n } else { n }.normalize();
        let kv = [t[0], t[1], t[2]].map(|i| m.kerb.get(i as usize).copied().unwrap_or(-1.0) as f64);
        let across = if kv.iter().all(|&k| k >= 0.0) {
            let (u, v) = (p[1] - p[0], p[2] - p[0]);
            let det = u.x * v.z - u.z * v.x;
            if det.abs() > 1e-9 {
                let (a1, b1) = (kv[1] - kv[0], kv[2] - kv[0]);
                let g = [(a1 * v.z - b1 * u.z) / det, (b1 * u.x - a1 * v.x) / det];
                let gl = g[0].hypot(g[1]);
                (gl > KERB_GRADIENT_MIN).then(|| [g[0] / gl, g[1] / gl])
            } else {
                None
            }
        } else {
            None
        };
        let (mnx, mxx) = (p.iter().map(|q| q.x).fold(f64::INFINITY, f64::min), p.iter().map(|q| q.x).fold(f64::NEG_INFINITY, f64::max));
        let (mnz, mxz) = (p.iter().map(|q| q.z).fold(f64::INFINITY, f64::min), p.iter().map(|q| q.z).fold(f64::NEG_INFINITY, f64::max));
        let i0 = (((mnx - tx0) / DRIVE_GRID_M - 0.5).ceil().max(0.0)) as usize;
        let i1 = (((mxx - tx0) / DRIVE_GRID_M - 0.5).floor().min(cells as f64 - 1.0)) as i64;
        let j0 = (((mnz - tz0) / DRIVE_GRID_M - 0.5).ceil().max(0.0)) as usize;
        let j1 = (((mxz - tz0) / DRIVE_GRID_M - 0.5).floor().min(cells as f64 - 1.0)) as i64;
        if i1 < 0 || j1 < 0 {
            continue;
        }
        let d = (p[1].z - p[2].z) * (p[0].x - p[2].x) + (p[2].x - p[1].x) * (p[0].z - p[2].z);
        if d.abs() < 1e-12 {
            continue;
        }
        for j in j0..=(j1 as usize) {
            for i in i0..=(i1 as usize) {
                let (x, z) = (tx0 + (i as f64 + 0.5) * DRIVE_GRID_M, tz0 + (j as f64 + 0.5) * DRIVE_GRID_M);
                let w0 = ((p[1].z - p[2].z) * (x - p[2].x) + (p[2].x - p[1].x) * (z - p[2].z)) / d;
                let w1 = ((p[2].z - p[0].z) * (x - p[2].x) + (p[0].x - p[2].x) * (z - p[2].z)) / d;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-9 || w1 < -1e-9 || w2 < -1e-9 {
                    continue;
                }
                let y = w0 * p[0].y + w1 * p[1].y + w2 * p[2].y;
                let kd = if kv.iter().all(|&k| k >= 0.0) { w0 * kv[0] + w1 * kv[1] + w2 * kv[2] } else { -1.0 };
                let g = j * cells + i;
                low[g] = low[g].min(y);
                if grid[g].is_none_or(|s| y > s.0) {
                    grid[g] = Some((y, across, n, kd));
                }
            }
        }
    }

    // (a) and (b) the kerb faces, as faces, probed along their length
    for f in faces_of(&kerb_tris) {
        let (len, samples) = face_samples(&f);
        let k = &mut out.kerb;
        k.faces += 1;
        k.face_m += len;
        k.single_triangle_faces += usize::from(f.tris.len() == 1);
        let nh = f.nh;
        for s in samples {
            let lt = &mut out.layers[Layer::CurbFace as usize];
            let k = &mut out.kerb;
            k.samples.add(s.len);
            let at = |d: f64| [s.plan[0] + nh[0] * d, s.plan[1] + nh[1] * d];
            let (a, b) = (at(ctx.front_m), at(-ctx.back_m));
            let reach = (s.top - s.foot) + RAY_START_ABOVE_M + FLOOR_REACH_M;
            let ya = probe.down(a[0], a[1], s.top + RAY_START_ABOVE_M, reach, layer::STREET).map(|r| r.0);
            let yb = probe.down(b[0], b[1], s.top + RAY_START_ABOVE_M, reach, layer::STREET).map(|r| r.0);
            // toward the face from its front, at the middle of the band the front sees
            let seen = ya.map_or(s.foot, |y| y.max(s.foot));
            let y = if s.top > seen + ON_SURFACE_M { 0.5 * (seen + s.top) } else { 0.5 * (s.foot + s.top) };
            let c = DVec3::new(s.plan[0], y, s.plan[1]);
            let dir = DVec3::new(-nh[0], 0.0, -nh[1]);
            match probe.cast(c - dir * KERB_PROBE_OUT_M, dir, 2.0 * KERB_PROBE_OUT_M, layer::WORLD) {
                Some(h) if (h.toi - KERB_PROBE_OUT_M).abs() <= ON_SURFACE_M => {
                    k.collided.add(s.len);
                    lt.collided += s.area;
                }
                Some(h) if h.toi < KERB_PROBE_OUT_M => {
                    k.occluded.add(s.len);
                    lt.lid += s.area;
                    lt.lid_by[h.kind as usize] += s.area;
                }
                _ => {
                    k.no_collider.add(s.len);
                    lt.no_floor += s.area;
                    push("kerb_no_collider".into(), c.x, c.z, c.y, s.len);
                }
            }
            // a wall's two sides: another kerb face just behind this one (from past this face's own
            // tolerance, so the ray cannot meet the face it starts on)
            let paired = probe.meets_source(c + dir * ON_SURFACE_M, dir, WALL_PAIR_M - ON_SURFACE_M, Kind::Kerb);
            k.plan_m += if paired { 0.5 * s.len } else { s.len };
            // the back in the band of a run the front is not in
            let (front_runs, back_runs) = (runs_at(ctx.sw, &segs, a[0], a[1]), runs_at(ctx.sw, &segs, b[0], b[1]));
            if back_runs.iter().any(|r| !front_runs.contains(r)) {
                k.foot_on_other_run.add(s.len);
                push("kerb_foot_on_other_run".into(), s.plan[0], s.plan[1], s.foot, s.len);
            }
            let (Some(ya), Some(yb)) = (ya, yb) else { continue };
            if carriageway_at(ctx.sw, a[0], a[1], ya) && carriageway_at(ctx.sw, b[0], b[1], yb) {
                k.carriageway_both_sides.add(s.len);
                let pave = ya.max(yb);
                if s.top > pave + ON_SURFACE_M && s.foot < pave + BODY_BAND_M {
                    k.standing_in_roadway.add(s.len);
                    push("kerb_in_roadway".into(), s.plan[0], s.plan[1], s.top, s.top - pave);
                }
            }
            if ya.min(yb) > s.foot + BURIED_FOOT_M {
                k.buried.add(s.len);
                out.kerb_buried_m.push(ya.min(yb) - s.foot);
                push("kerb_buried".into(), s.plan[0], s.plan[1], s.foot, ya.min(yb) - s.foot);
            }
            if s.top > ya.max(yb) + ON_SURFACE_M {
                k.stub_over_paving.add(s.len);
                out.kerb_stub_m.push(s.top - ya.max(yb));
                push("kerb_stub".into(), s.plan[0], s.plan[1], s.top, s.top - ya.max(yb));
            }
        }
    }

    // (c) drivability over the grid
    for j in 0..cells {
        for i in 0..cells {
            let g = j * cells + i;
            let Some((y, across, n, kd)) = grid[g] else { continue };
            let (x, z) = (tx0 + (i as f64 + 0.5) * DRIVE_GRID_M, tz0 + (j as f64 + 0.5) * DRIVE_GRID_M);
            let dv = &mut out.drive;
            dv.points += 1;
            let mut blocked = false;
            if let Some(depth) = probe.in_prism(x, y, z) {
                dv.in_prism += 1;
                push("drive_in_prism".into(), x, z, y, depth);
            }
            if y - low[g] > ON_SURFACE_M {
                dv.overlap += 1;
                push("carriageway_overlap".into(), x, z, y, y - low[g]);
            }
            match probe.down(x, z, y + RAY_START_ABOVE_M, RAY_START_ABOVE_M + FLOOR_REACH_M, all) {
                Some((hy, h)) if hy > y + ON_SURFACE_M => {
                    dv.lid += 1;
                    dv.lid_by[h.kind as usize] += 1;
                    blocked = true;
                    push(format!("drive_lid:{}", h.kind.name()), x, z, y, hy - y);
                }
                Some((hy, h)) if (hy - y).abs() <= ON_SURFACE_M
                    && (h.groups.contains(layer::STREET) || probe.down(x, z, y + ON_SURFACE_M, 2.0 * ON_SURFACE_M, layer::STREET).is_some()) =>
                {
                    dv.ok += 1;
                }
                other => {
                    dv.no_street += 1;
                    blocked = true;
                    let gap = other.map_or(FLOOR_REACH_M, |(hy, _)| (y - hy).abs());
                    push("drive_no_street".into(), x, z, y, gap);
                }
            }
            if let Some(a) = across {
                if kd >= ctx.sweep_clear_m {
                    dv.swept += 1;
                    // along the run, in the carriageway's plane
                    let along = DVec3::new(-a[1], 0.0, a[0]);
                    let along = (along - n * along.dot(n)).normalize();
                    let o = DVec3::new(x, y, z) + n * WHEEL_HEIGHT_M;
                    let mut wall: Option<Hit> = None;
                    for s in [1.0, -1.0] {
                        if let Some(h) = probe.cast(o, along * s, DRIVE_GRID_M, layer::WORLD) {
                            if wall.is_none_or(|b| h.toi < b.toi) {
                                wall = Some(h);
                            }
                        }
                    }
                    if let Some(h) = wall {
                        dv.walls += 1;
                        dv.walls_by[h.kind as usize] += 1;
                        blocked = true;
                        push(format!("drive_wall:{}", h.kind.name()), x, z, y, DRIVE_GRID_M - h.toi);
                    }
                }
            } else {
                dv.no_direction += 1;
            }
            dv.blocked += usize::from(blocked);
        }
    }

    // (b) the structures' barriers with drawn carriageway on both sides
    if let Some(surface) = structure_surface(ctx, key) {
        let open = &ctx.buildings.decks.openings;
        let tris: Vec<([DVec3; 3], [f64; 2])> = surface
            .barrier
            .iter()
            .filter(|t| !in_opening(open, t))
            .filter_map(|t| {
                let p = t.map(DVec3::from_array);
                let n = tri_normal(&p);
                let nl = n.x.hypot(n.z);
                (nl > 1e-9 && tri_area(&p) > 1e-6).then(|| (p, [n.x / nl, n.z / nl]))
            })
            .collect();
        for f in faces_of(&tris) {
            let (_, samples) = face_samples(&f);
            out.structure_faces += 1;
            for s in samples {
                out.structure_barriers.add(s.len);
                let at = |d: f64| [s.plan[0] + f.nh[0] * d, s.plan[1] + f.nh[1] * d];
                let (a, b) = (at(ctx.side_m), at(-ctx.side_m));
                let reach = (s.top - s.foot) + RAY_START_ABOVE_M + FLOOR_REACH_M;
                let ya = probe.down(a[0], a[1], s.top + RAY_START_ABOVE_M, reach, layer::STREET).map(|r| r.0);
                let yb = probe.down(b[0], b[1], s.top + RAY_START_ABOVE_M, reach, layer::STREET).map(|r| r.0);
                let (Some(ya), Some(yb)) = (ya, yb) else { continue };
                if !(carriageway_at(ctx.sw, a[0], a[1], ya) && carriageway_at(ctx.sw, b[0], b[1], yb)) {
                    continue;
                }
                let pave = ya.max(yb);
                if s.top > pave + ON_SURFACE_M && s.foot < pave + BODY_BAND_M {
                    out.structure_in_roadway.add(s.len);
                    push("structure_barrier_in_roadway".into(), s.plan[0], s.plan[1], s.top, s.top - pave);
                }
            }
        }
    }

    // (d) the kit's drawn building against its prism
    if let Some(kc) = ctx.kit {
        let mut prisms: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
        for pr in built.prisms.iter() {
            let e = prisms.entry(pr.building).or_insert((f64::INFINITY, f64::NEG_INFINITY));
            e.0 = e.0.min(pr.base_y);
            e.1 = e.1.max(pr.top_y);
        }
        for (&b, &(record_base, record_top)) in &prisms {
            if kc.excluded.contains(&(b as usize)) {
                out.kit_skipped_authored += 1;
                continue;
            }
            if ctx.claimed.contains(&(b as usize)) {
                out.kit_skipped_claimed += 1;
                continue;
            }
            let floor = kit_floor(kc, ctx.sw, b);
            let Some(planned) = eo_kit::pipeline::plan_building(&kc.records[b as usize], &kc.world, b, floor.y) else {
                out.kit_unplanned += 1;
                continue;
            };
            let base_y = if planned.plan.base_y.is_nan() { floor.y } else { planned.plan.base_y };
            // (solids) the prism as play's kit spans set it (eo-app solids.rs `KitSolids`): down to the
            // drawn floor at least (the foundation's bottom, under it, is not copied here), up to the roof
            // top; and the parts it does not hold (eo-player solids.rs `KitPrism`) whole boxes of their own
            let ring = &ctx.buildings.buildings[b as usize].ring;
            let prism = eo_player::solids::KitPrism { ring, top: base_y + planned.plan.envelope.roof_top };
            let (base, prism_top) = if ctx.solids { (record_base.min(base_y), prism.top) } else { (record_base, record_top) };
            // the highest a part's box reaches (solids), and whether any part was boxed
            let mut box_top = f64::NEG_INFINITY;
            let mut boxed_any = false;
            let mut boxed = |pts: &[[f64; 3]]| -> bool {
                if !ctx.solids || pts.is_empty() || prism.holds(pts) {
                    return false;
                }
                box_top = box_top.max(pts.iter().map(|q| q[1]).fold(f64::NEG_INFINITY, f64::max));
                boxed_any = true;
                true
            };
            let walk_top = base_y + WALK_INTO_HEIGHT_M;
            let mut drawn_top = f64::NEG_INFINITY;
            let mut outside = (0.0, String::new());
            let mut vertex = |x: f64, y: f64, z: f64, kind: &dyn Fn() -> String, drawn_top: &mut f64, has_box: bool| {
                // (the drawn top over every vertex; the walk-in volume under the capsule's height,
                // less the parts play boxes)
                *drawn_top = drawn_top.max(y);
                if !has_box && y < walk_top && !world::point_in_ring(x, z, ring) {
                    let d = world::distance_to_ring(x, z, ring);
                    if d > outside.0 {
                        outside = (d, kind());
                    }
                }
            };
            // the near rung as `build_rung_with` draws it at the game's clutter level: its parts
            // through the emitter's clamp (the escapes the clutter draws in their place left out)
            let level = eo_kit::clutter::level();
            let clutter = (level > 0).then(|| eo_kit::clutter::plan(&planned, level));
            let mut parts = eo_kit::pipeline::rung_parts(&planned, 0);
            if let Some(cp) = clutter.as_ref().filter(|cp| !cp.replaced.is_empty()) {
                parts.retain(|p| !(p.kind.starts_with("fire-escape") && p.edge.is_some_and(|e| cp.replaced.contains(&e))));
            }
            let mut clamp = eo_kit::mesh::Clamp::new(&planned.plan, &planned.frame);
            for part in &parts {
                let mut sink = eo_kit::mesh::Sink::default();
                eo_kit::mesh::emit_part(&mut sink, part, &mut clamp);
                let has_box = boxed(&sink.positions);
                for q in &sink.positions {
                    vertex(q[0], q[1], q[2], &|| part.kind.clone(), &mut drawn_top, has_box);
                }
            }
            // and the clutter's pieces: street-face boxes in their edge's basis, roof boxes in the world
            if let Some(cp) = &clutter {
                for (kind, edge, _, bx) in &cp.boxes {
                    let Some(e) = planned.frame.edges.iter().find(|e| e.index == *edge) else { continue };
                    let mut corners = vec![];
                    for s in [bx.s0, bx.s1] {
                        for w in [bx.w0, bx.w1] {
                            let (x, z) = e.basis.at(s, w);
                            corners.extend([bx.y0, bx.y1].map(|y| [x, y, z]));
                        }
                    }
                    let has_box = boxed(&corners);
                    for q in &corners {
                        vertex(q[0], q[1], q[2], &|| format!("clutter:{kind}"), &mut drawn_top, has_box);
                    }
                }
                for (_, lo, hi) in &cp.roof_boxes {
                    let corners: Vec<[f64; 3]> = (0..8).map(|k| [if k & 1 == 0 { lo[0] } else { hi[0] }, if k & 2 == 0 { lo[1] } else { hi[1] }, if k & 4 == 0 { lo[2] } else { hi[2] }]).collect();
                    boxed(&corners);
                    drawn_top = drawn_top.max(hi[1]);
                }
            }
            // (solids) the collider top: the prism's or a part's box over it
            let top = prism_top.max(box_top);
            let drawn_top = if drawn_top.is_finite() { drawn_top } else { base_y + planned.plan.envelope.roof_top };
            let n = ring.len() as f64;
            let (cx, cz) = (ring.iter().map(|p| p[0]).sum::<f64>() / n, ring.iter().map(|p| p[1]).sum::<f64>() / n);
            let row = KitRow { id: b, floor_minus_base: base_y - base, top_minus_top: drawn_top - top, part_outside: outside.0, part_kind: outside.1 };
            if row.top_minus_top > BUILDING_BUCKETS_M[0] {
                push("bldg_drawn_top_over_prism".into(), cx, cz, drawn_top, row.top_minus_top);
            } else if row.top_minus_top < -BUILDING_BUCKETS_M[0] {
                push("bldg_prism_over_drawn_top".into(), cx, cz, top, -row.top_minus_top);
            }
            if row.floor_minus_base < 0.0 {
                push("bldg_drawn_floor_under_prism".into(), cx, cz, base_y, -row.floor_minus_base);
            }
            if boxed_any {
                // (solids) parts standing out of the prism within a body's reach are boxes of their own
                out.kit_parts_boxed += 1;
            }
            if row.part_outside > PART_OUTSIDE_M {
                push(format!("bldg_part_outside:{}", row.part_kind), cx, cz, base_y, row.part_outside);
            }
            out.kit.push(row);
        }
    }

    // (e) drawn with no collider: props, the far and coarse strips
    if let Some(pw) = ctx.props {
        let pl = pw.plan_tile(key);
        for p in &pl.props {
            *out.props.entry(format!("{:?}", p.model)).or_default() += 1;
        }
        out.parked = pl.parked.len();
    }
    let walk_area = |mesh: &eo_street::TileMesh| -> f64 {
        mesh.indices
            .chunks_exact(3)
            .zip(mesh.layers.iter())
            .filter(|(_, l)| l.walkable())
            .map(|(t, _)| {
                let v = |i: u32| {
                    let q = mesh.positions[i as usize];
                    DVec3::new(q[0] as f64, q[1] as f64, q[2] as f64)
                };
                tri_area(&[v(t[0]), v(t[1]), v(t[2])])
            })
            .sum()
    };
    out.far_m2 = walk_area(&ctx.sw.far_tile_mesh(key));
    out.coarse_m2 = walk_area(&ctx.sw.coarse_tile_mesh(key));
    out.worst = worst;
    out
}

/// Per group, (triangles, triangles whose centroid lies within `ON_SURFACE_M`
/// of a collider): the permanent decks', and the structures' tile surfaces
/// (their bridge roads included), each tile's built once per thread.
fn collided_counts(groups: &[Vec<DVec3>], decks: &[Shape], structures: Option<&StructureWorld>, threads: usize) -> Vec<(usize, usize)> {
    let mut by_tile: BTreeMap<(i32, i32), Vec<(usize, DVec3)>> = BTreeMap::new();
    for (g, cs) in groups.iter().enumerate() {
        for &c in cs {
            let k = TileKey::of(c.x, c.z);
            by_tile.entry((k.x, k.z)).or_default().push((g, c));
        }
    }
    let keys: Vec<(i32, i32)> = by_tile.keys().copied().collect();
    let next = AtomicUsize::new(0);
    let totals = Mutex::new(vec![(0usize, 0usize); groups.len()]);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut cache: HashMap<(i32, i32), Vec<Shape>> = HashMap::new();
                let mut mine = vec![(0usize, 0usize); groups.len()];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(key) = keys.get(i) else { break };
                    for &(g, c) in &by_tile[key] {
                        mine[g].0 += 1;
                        let mut hit = decks.iter().any(|d| d.near(c, ON_SURFACE_M));
                        if !hit && let Some(sw) = structures {
                            // the centroid's tile, and a neighbour when the centroid stands within the tolerance of it
                            let (tx0, tz0) = TileKey { x: key.0, z: key.1 }.origin();
                            let side = |v: f64, v0: f64| if v - v0 <= ON_SURFACE_M { -1 } else if v0 + TILE_SIZE_M - v <= ON_SURFACE_M { 1 } else { 0 };
                            let (sx, sz) = (side(c.x, tx0), side(c.z, tz0));
                            'tiles: for dz in [0, sz] {
                                for dx in [0, sx] {
                                    let k = (key.0 + dx, key.1 + dz);
                                    let shapes = cache.entry(k).or_insert_with(|| {
                                        sw.surface_tile_shared(k)
                                            .map(|d| [Shape::soup(&d.street, Kind::StructureDeck, layer::STREET), Shape::soup(&d.barrier, Kind::StructureBarrier, layer::WORLD)].into_iter().flatten().collect())
                                            .unwrap_or_default()
                                    });
                                    if shapes.iter().any(|s| s.near(c, ON_SURFACE_M)) {
                                        hit = true;
                                        break 'tiles;
                                    }
                                }
                            }
                        }
                        mine[g].1 += usize::from(hit);
                    }
                }
                let mut t = totals.lock().unwrap();
                for (a, b) in t.iter_mut().zip(mine) {
                    a.0 += b.0;
                    a.1 += b.1;
                }
            });
        }
    });
    totals.into_inner().unwrap()
}

/// The triangle centroids of a landmark mesh (flat positions, indices).
fn centroids(m: &eo_landmarks::Frozen) -> Vec<DVec3> {
    let p = &m.positions;
    let v = |i: u32| -> Option<DVec3> {
        let k = 3 * i as usize;
        p.get(k..k + 3).map(|x| DVec3::new(x[0] as f64, x[1] as f64, x[2] as f64))
    };
    m.indices.chunks_exact(3).filter_map(|t| Some((v(t[0])? + v(t[1])? + v(t[2])?) / 3.0)).collect()
}

/// Distribution of a list of values.
fn quantiles(v: &mut [f64]) -> Value {
    if v.is_empty() {
        return Value::Null;
    }
    v.sort_by(f64::total_cmp);
    let q = |p: f64| round(v[((v.len() - 1) as f64 * p).round() as usize], 3);
    json!({"n": v.len(), "min": q(0.0), "p01": q(0.01), "p05": q(0.05), "p25": q(0.25), "p50": q(0.5), "p75": q(0.75), "p95": q(0.95), "p99": q(0.99), "max": q(1.0)})
}

fn buckets(v: &[f64]) -> Value {
    let mut o = serde_json::Map::new();
    for b in BUILDING_BUCKETS_M {
        o.insert(format!("over_{b}m"), json!(v.iter().filter(|&&x| x > b).count()));
        o.insert(format!("under_-{b}m"), json!(v.iter().filter(|&&x| x < -b).count()));
    }
    Value::Object(o)
}

fn main() -> Result<()> {
    let t_all = Instant::now();
    let out_path = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| {
        let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
        PathBuf::from(home).join("Code/earth/streets-ground-evidence/census.json")
    });
    let step = env_num("EO_CENSUS_STEP", 8).max(1);
    let threads = env_num("EO_CENSUS_THREADS", 6).max(1);
    let limit = env_num("EO_CENSUS_LIMIT", usize::MAX);
    let (want_landmarks, want_props, want_kit) = (env_on("EO_CENSUS_LANDMARKS"), env_on("EO_CENSUS_PROPS"), env_on("EO_CENSUS_KIT"));
    let want_solids = env_on("EO_CENSUS_SOLIDS");
    let cache_dir = std::env::var_os("EO_CENSUS_CACHE").map(PathBuf::from);
    let mut laps: Vec<(String, f64)> = vec![];
    let mut lap = {
        let mut t = Instant::now();
        move |name: &str, laps: &mut Vec<(String, f64)>| {
            let s = t.elapsed().as_secs_f64();
            eprintln!("census: {name} {s:.1} s");
            laps.push((name.into(), round(s, 2)));
            t = Instant::now();
        }
    };

    // play's one ground (`--one-ground`, on in the play look; `EO_CENSUS_ONE_GROUND=0`: off, as
    // before), before any options are parsed or the subway reads the street's lift
    eo_street::StreetOptions::publish_street_fill()?;
    eo_data::one_ground::set(env_on("EO_CENSUS_ONE_GROUND"));
    // play's measured ground behind the walks (`--street-relief`; `EO_CENSUS_STREET_RELIEF=0`: off,
    // the cut slope as before), the cooked relief installed as main.rs installs it
    eo_street::ground::set_street_relief(env_on("EO_CENSUS_STREET_RELIEF"));
    if let Some((relief, id)) = eo_hills::relief::street_sampler(&eo_hills::cache_dir()) {
        eo_street::ground::set_measured_relief(relief, id);
    }
    // play's street switches (play.rs `play_look_defaults_with`: the street survey, the bike lanes'
    // green, Market brick; quality.rs: High's urban kerb edges)
    eo_street::options::set_tapers(true);
    eo_street::options::set_bikeways(true);
    eo_street::options::set_bike_lane_green(true);
    eo_street::options::set_survey_parking(true);
    eo_street::options::set_midblock(true);
    eo_street::options::set_market_brick(true);
    eo_street::options::set_urban_curb_edges(true);
    // play's `--subway` (eo-net `game::set_subway`): the stations and their stairwells opened in the street
    eo_landmarks::features::set_subway(true);
    let subway_openings = match eo_landmarks::subway_deck::all_opening_rings() {
        Ok(rings) => {
            let n = rings.len();
            eo_street::set_ground_openings(rings);
            n
        }
        Err(e) => {
            eprintln!("census: subway stairwells not opened ({e:#})");
            0
        }
    };
    // play's street trees (`--tree-keep`, `--tree-sizes`, `--tree-species`) and, in every tier,
    // the tree basins and the surveyed furniture (eo-app props.rs, quality.rs)
    eo_props::furniture::set_tree_keep(true);
    eo_props::furniture::set_tree_sizes(true);
    eo_props::furniture::set_tree_species(true);
    eo_props::basins::set_tree_basins(true);
    eo_props::furniture::set_surveyed_first(true);
    // the High tier's kit (quality.rs: `kit_detail` on High and Hyper, `facade_clutter` 1) and the
    // play look's kit relief (play.rs `kit_relief`), before the kit city is built
    eo_kit::typology::set_detail(true);
    eo_kit::clutter::set_level(HIGH_FACADE_CLUTTER);
    eo_kit::relief::set_enabled(true);

    let paths = eo_data::DataPaths::discover()?;
    let city = eo_data::City::load(&paths)?;
    let elevation = Arc::new(eo_data::ElevationGrid::load(&paths)?);
    let ca = eo_data::CaStandards::load(&paths)?;
    lap("load city", &mut laps);

    // the street as eo-app/src/streets.rs builds it (Golden Gate Park's surveyed carriageway
    // widths: the park and `--park-widths` are both on in the play look), then the structures'
    // joins with tunnels as eo-app/src/structures.rs, and the street ground's cuts (street_ground.rs)
    let o = eo_street::StreetOptions::load()?;
    let sc = eo_street::StreetCity::load_with_park_widths(true)?;
    let plan = eo_street::plan::build_plan(&sc, &o);
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let lift = o.open_ground_lift;
    let (first, street_cache) = StreetWorld::from_plan_cached(o, sc, plan, eo_street::Terrain { grid: elevation.clone(), carpet_lift: lift }, eo_street::BuildingIndex::new(rings), cache_dir.as_deref(), false);
    let street_cache = match street_cache {
        eo_street::world_cache::Outcome::Hit { .. } => "hit",
        eo_street::world_cache::Outcome::Built { .. } => "built and written",
        eo_street::world_cache::Outcome::Uncached => "built (no cache)",
    };
    let first = Arc::new(first);
    let (joined, outcome) = eo_structures::cache::build_joined_cached(
        &first,
        &city,
        &ca,
        eo_landmarks::LandmarksJs::get(),
        eo_structures::StructureOptions { tunnels: true },
        &eo_structures::cache::CacheUse { dir: cache_dir.clone(), read: true },
    )?;
    outcome.log();
    let sw = match joined.streets {
        Some(s) => Arc::new(s),
        None => first,
    };
    let structures = Arc::new(joined.structures);
    if !structures.is_empty() {
        let s = structures.clone();
        sw.set_ground_cut(Arc::new(move |x, z| s.terrain_cut_at(x, z).map(|c| c.floor)));
    }
    let sg = Arc::new(StreetGround::new(sw.clone(), Some(structures.clone())));
    lap("street world (park widths, joined, tunnels)", &mut laps);

    // the landmarks as play builds them (main.rs: the set with play's options, the plaza job,
    // Dolores Park), always: their decks are part of the collision world
    let opts = eo_landmarks::set::Options { access: true, cove_detail: true, citywide_lakes_exclude_ggp: true, ..Default::default() };
    let g = elevation.clone();
    let mut set = eo_landmarks::LandmarkSet::build_with(&paths.repo_root, &|x: f64, z: f64| g.sample(x, z), &ca, opts)?;
    {
        let o = &sw.o;
        let fps: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let mut plazas = eo_landmarks::LandmarkSet::default();
        if let Err(e) = plazas.add_plazas_stitched(
            &paths.repo_root,
            &|x, z| sw.buildings.contains(x, z),
            &fps,
            &|x, z| sw.ground(x, z) + o.footway_lift,
            &|x, z| sw.paved_hard_at(x, z),
            &|a, b, c, d| sw.sidewalk_clip_segments_in_bbox(a, b, c, d),
            o.verge_max_drop,
            true,
        ) {
            eprintln!("census: plazas not built ({e:#})");
        }
        let carpet = |x: f64, z: f64| sw.carpet_y(x, z);
        plazas.add_promenades(&carpet, &carpet);
        let _ = plazas.add_ferry_building_stitched(
            &|x, z| sw.ground(x, z) + o.footway_lift,
            &|x, z| sw.paved_hard_at(x, z),
            &|a, b, c, d| sw.sidewalk_clip_segments_in_bbox(a, b, c, d),
            &carpet,
        );
        let _ = plazas.add_dolores_landmarks(&|x, z| sw.ground(x, z) + o.footway_lift);
        let rail_lift = o.junction_paint_lift + (o.junction_paint_lift - o.marking_lift).abs();
        if let Err(e) = plazas.add_tram_tracks(&paths.repo_root, &|x, z| sw.surface_at(x, z, None), rail_lift) {
            eprintln!("census: streetcar rails not built ({e:#})");
        }
        set.structures.extend(plazas.structures);
        set.promenade_surfaces.extend(plazas.promenade_surfaces);
        let drawn_ground = |x: f64, z: f64| eo_data::detail_ground::height(x, z).unwrap_or_else(|| sw.carpet_y(x, z));
        let _ = set.add_dolores_park(&drawn_ground);
        let _ = set.add_dolores_life(&drawn_ground);
    }
    lap("landmark set, plazas, promenades, Ferry Building, rails, Dolores", &mut laps);

    // the permanent decks play.rs `collision_world` installs
    let mut decks = Decks::default();
    let access = eo_landmarks::access::AccessSet::build(&|x: f64, z: f64| elevation.sample(x, z));
    for d in &access.decks {
        decks.parts.push(DeckPart { name: d.id.clone(), walk: d.walk.clone(), barrier: d.barrier.clone(), guard: d.guard.clone(), ..Default::default() });
        decks.cuts.extend(d.cuts.iter().map(|c| PrismCut { centre: c.centre, radius_m: c.radius_m, y0: c.y0, y1: c.y1 }));
        decks.openings.extend(d.openings.iter().map(|o| DeckOpening { ring: o.ring.clone(), floor_y: o.floor_y }));
    }
    let landmark_roads = structures.has_landmark_roads();
    if !landmark_roads {
        let dca = eo_landmarks::suspension::DeckStandards::load(&ca)?;
        for r in eo_landmarks::bridge_roads::surfaces(eo_landmarks::LandmarksJs::get(), &|x, z| elevation.sample(x, z), &dca) {
            decks.parts.push(DeckPart { name: r.deck.name().into(), walk: r.road, barrier: r.barrier, ..Default::default() });
        }
    }
    decks.parts.extend(set.promenade_surfaces.iter().map(DeckPart::from));
    let mut walk: Vec<[[f64; 3]; 3]> = vec![];
    for st in set.structures.iter().filter(|st| st.footway) {
        let p = &st.mesh.positions;
        let v = |i: u32| -> Option<[f64; 3]> {
            let k = 3 * i as usize;
            p.get(k..k + 3).map(|x| [x[0] as f64, x[1] as f64, x[2] as f64])
        };
        for t in st.mesh.indices.chunks_exact(3) {
            if let (Some(a), Some(b), Some(c)) = (v(t[0]), v(t[1]), v(t[2])) {
                walk.push([a, b, c]);
            }
        }
    }
    let sea = eo_landmarks::LandmarksJs::get().sea_level_y;
    walk.extend(eo_landmarks::floating_docks::walkable(&set.docks, sea).into_iter().map(|t| t.map(|p| p.map(f64::from))));
    let footway_tris = walk.len();
    decks.parts.push(DeckPart { name: "landmark paving".into(), walk, ..Default::default() });
    let deck_shapes: Vec<Shape> = world::deck_colliders(&decks)
        .into_iter()
        .map(|c| {
            let k = Kind::of_deck(&c);
            Shape::new(c, k)
        })
        .collect();
    lap("decks", &mut laps);

    // the buildings as `collision_world` gives them
    let placement: serde_json::Value = serde_json::from_str(include_str!("../../eo-assets/data/authored-placement.json"))?;
    let lift = placement["constructionLiftM"].as_f64().ok_or_else(|| anyhow!("authored-placement.json: no constructionLiftM"))?;
    let mut buildings = BuildingSet::from_city(&city, lift);
    buildings.open_tunnel_approaches(Some(&*structures));
    let mut buildings = buildings.with_decks(decks);
    // claimed records: drawn by a landmark, the kit draws nothing there (main.rs `landmark_claims`, with play's park)
    let mut claim_ids = eo_landmarks::set::claimed_records_with(eo_landmarks::set::Options::default());
    claim_ids.extend(eo_landmarks::park_buildings::RECORDS.iter().map(|s| s.to_string()));
    claim_ids.extend(eo_landmarks::conservatory::KIOSKS.iter().map(|s| s.to_string()));
    claim_ids.insert(eo_landmarks::conservatory::RECORD_ID.to_string());
    let claimed: HashSet<usize> = city.buildings.iter().enumerate().filter(|(_, b)| claim_ids.contains(b.id.trim_start_matches("sf-building-"))).map(|(i, _)| i).collect();
    // (solids) play's collision tiles take the landmarks' meshes as drawn, and a claimed record whose
    // walls they draw gives its prism way to them (eo-app solids.rs `drop_claimed_prisms`)
    let mut claimed_drop: HashSet<u32> = HashSet::new();
    if want_solids {
        let mut ms = eo_player::solids::MeshSolids::new();
        for (_, m) in set.solid_meshes(&HashSet::new()) {
            ms.push(&m.positions, &m.indices);
        }
        let drop: HashSet<u32> = claimed
            .iter()
            .filter(|&&i| ms.covers_record(&buildings.buildings[i].ring, buildings.buildings[i].height))
            .map(|&i| i as u32)
            .collect();
        for ids in buildings.by_tile.values_mut() {
            ids.retain(|id| !drop.contains(id));
        }
        claimed_drop = drop;
        buildings = buildings.with_solids(vec![Arc::new(ms)]);
    }
    let buildings = buildings;

    // the ground: the street carpet, then the hill relief over it, as play.rs `collision_world`
    // (`with_detail_or_cached_relief`: the detail-ground provider eo-render installs, headless
    // none, so the cooked relief when it is in the cache)
    let detail_provider = eo_data::detail_ground::provider().is_some();
    let relief_cached = eo_hills::relief::file_path(&eo_hills::cache_dir()).is_file();
    let mountain = eo_player::world_ground::mountain_collision_enabled();
    let ground: Arc<dyn GroundProvider> = if mountain {
        Arc::new(WorldGround::with_farshore(sg.clone(), elevation.clone(), None).with_detail_or_cached_relief().with_outcrops(None))
    } else {
        sg.clone()
    };
    let terrain_source = match (mountain, detail_provider, relief_cached) {
        (false, ..) => "street carpet (mountain collision off)",
        (true, true, _) => "detail-ground provider",
        (true, false, true) => "cooked relief (relief-v1.bin); play prefers eo-render's detail-ground provider",
        (true, false, false) => "street carpet and elevation (no relief in the cache)",
    };
    lap("buildings, ground", &mut laps);

    let kit = if want_kit {
        let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).map_err(|e| anyhow!("tenancy: {e}"))?;
        let kc = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
        lap("kit city", &mut laps);
        Some(kc)
    } else {
        None
    };
    let props = if want_props {
        let pw = eo_props::PropsWorld::new(sw.clone(), Arc::new(eo_props::JsProps::load()?), eo_props::Standards::load(&ca)?).with_structures(Some(structures.clone()));
        lap("props world", &mut laps);
        Some(pw)
    } else {
        None
    };

    // (d) every record: does it get a prism, and how far does it reach past its tile
    let kept: HashSet<u32> = buildings.by_tile.values().flatten().copied().collect();
    let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
    let mut overhang: Vec<f64> = vec![];
    let mut worst_overhang: Vec<Worst> = vec![];
    let mut claimed_with_prism = vec![];
    let mut ear = earcut::Earcut::<f64>::new();
    let mut tris: Vec<u32> = vec![];
    for (i, b) in buildings.buildings.iter().enumerate() {
        let reason = if b.ring.len() < 3 {
            "ring_under_3_points"
        } else if !(b.height > 0.0) {
            "height_not_positive"
        } else {
            tris.clear();
            ear.earcut(b.ring.iter().map(|p| [p[0], p[1]]), &[] as &[u32], &mut tris);
            if tris.is_empty() {
                "earcut_empty"
            } else if claimed_drop.contains(&(i as u32)) {
                "claimed_landmark_walls"
            } else if !kept.contains(&(i as u32)) {
                "tunnel_approach_left_open"
            } else {
                "prism"
            }
        };
        *reasons.entry(reason).or_default() += 1;
        if reason == "prism" && claimed.contains(&i) {
            claimed_with_prism.push(city.buildings[i].id.clone());
        }
        if b.ring.len() >= 3 {
            let n = b.ring.len() as f64;
            let (cx, cz) = (b.ring.iter().map(|p| p[0]).sum::<f64>() / n, b.ring.iter().map(|p| p[1]).sum::<f64>() / n);
            let key = TileKey::of(cx, cz);
            let (far, at) = b.ring.iter().map(|p| (key.distance_to(p[0], p[1]), *p)).fold((0.0, [cx, cz]), |a, b| if b.0 > a.0 { b } else { a });
            overhang.push(far);
            if far > 0.0 {
                worst_overhang.push(Worst { kind: "bldg_overhang_past_centroid_tile".into(), x: at[0], z: at[1], y: 0.0, mag: far });
            }
        }
    }

    // the tiles: sampled by key; Golden Gate Park's left out (play's `ParkGround` is eo-app's)
    let ggp: Vec<[f64; 2]> = eo_landmarks::plaza::load_areas(&paths.repo_root)
        .ok()
        .and_then(|(greens, _)| greens.into_iter().find(|g| g.id == eo_landmarks::inland_water::GGP_PARK_ID))
        .map(|g| g.polygon)
        .unwrap_or_default();
    if ggp.len() < 3 {
        eprintln!("census: Golden Gate Park's footprint not found; no tiles left out for the park");
    }
    let in_park = |k: (i32, i32)| -> bool {
        if ggp.len() < 3 {
            return false;
        }
        let (x0, z0) = TileKey { x: k.0, z: k.1 }.origin();
        let (x1, z1) = (x0 + TILE_SIZE_M, z0 + TILE_SIZE_M);
        let probes = [[x0, z0], [x1, z0], [x0, z1], [x1, z1], [0.5 * (x0 + x1), 0.5 * (z0 + z1)], [0.5 * (x0 + x1), z0], [0.5 * (x0 + x1), z1], [x0, 0.5 * (z0 + z1)], [x1, 0.5 * (z0 + z1)]];
        probes.iter().any(|p| world::point_in_ring(p[0], p[1], &ggp)) || ggp.iter().any(|p| p[0] >= x0 && p[0] <= x1 && p[1] >= z0 && p[1] <= z1)
    };
    let keys: Vec<(i32, i32)> = {
        let mut k = sw.tile_keys();
        k.sort_unstable();
        k
    };
    let (park_keys, sampled): (Vec<(i32, i32)>, Vec<(i32, i32)>) = keys.iter().copied().filter(|&k| sampled(k, step)).partition(|&k| in_park(k));
    let sampled: Vec<(i32, i32)> = sampled.into_iter().take(limit).collect();
    eprintln!("census: {} street tiles, sampling {} (1 in {step} by key; {} park tiles left out), {threads} threads", keys.len(), sampled.len(), park_keys.len());
    let structures_ref = Some(&*structures).filter(|s| !s.is_empty() || s.has_landmark_roads());
    let ctx = Ctx {
        sw: &sw,
        structures: structures_ref,
        ground: &*ground,
        buildings: &buildings,
        decks: &deck_shapes,
        kit: kit.as_ref(),
        props: props.as_ref(),
        claimed: &claimed,
        solids: want_solids,
        front_m: 0.5 * sw.o.gutter_width,
        back_m: 0.5 * sw.o.curb_top_width,
        side_m: 0.5 * sw.o.gutter_width,
        sweep_clear_m: ca.metric("parking-curb-distance")?,
    };
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<TileOut>> = Mutex::new(vec![]);
    let t_tiles = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&key) = sampled.get(i) else { break };
                let r = tile(&ctx, key);
                let mut g = results.lock().unwrap();
                g.push(r);
                if g.len() % 10 == 0 || g.len() == sampled.len() {
                    eprintln!("census: {}/{} tiles, {:.0} s", g.len(), sampled.len(), t_tiles.elapsed().as_secs_f64());
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    results.sort_by_key(|r| r.key);
    lap("tiles", &mut laps);

    // merge
    let mut layers = [LayerTot::default(); 8];
    let mut kerb = KerbTot::default();
    let (mut kerb_buried_m, mut kerb_stub_m): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
    let (mut sfaces, mut sb, mut sbr) = (0usize, Len::default(), Len::default());
    let mut drive = DriveTot::default();
    let mut props_by: BTreeMap<String, usize> = BTreeMap::new();
    let (mut parked, mut near, mut far, mut coarse, mut cook) = (0usize, 0.0, 0.0, 0.0, vec![]);
    let (mut fl, mut tp, mut po) = (vec![], vec![], vec![]);
    let mut kit_worst: Vec<(f64, u32, f64, f64)> = vec![];
    let (mut kit_unplanned, mut kit_authored, mut kit_claimed) = (0, 0, 0);
    let mut kit_boxed = 0usize;
    let mut part_kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut worst: Vec<Worst> = worst_overhang;
    let mut per_tile = vec![];
    for r in &mut results {
        for (a, b) in layers.iter_mut().zip(r.layers.iter()) {
            a.merge(b);
        }
        kerb.merge(&r.kerb);
        sfaces += r.structure_faces;
        sb.merge(r.structure_barriers);
        sbr.merge(r.structure_in_roadway);
        drive.merge(&r.drive);
        kerb_buried_m.extend_from_slice(&r.kerb_buried_m);
        kerb_stub_m.extend_from_slice(&r.kerb_stub_m);
        for (k, v) in &r.props {
            *props_by.entry(k.clone()).or_default() += v;
        }
        parked += r.parked;
        near += r.near_m2;
        far += r.far_m2;
        coarse += r.coarse_m2;
        cook.push(r.cook_ms);
        kit_unplanned += r.kit_unplanned;
        kit_authored += r.kit_skipped_authored;
        kit_claimed += r.kit_skipped_claimed;
        kit_boxed += r.kit_parts_boxed;
        for k in &r.kit {
            fl.push(k.floor_minus_base);
            tp.push(k.top_minus_top);
            po.push(k.part_outside);
            kit_worst.push((k.top_minus_top.abs().max(-k.floor_minus_base), k.id, k.top_minus_top, k.floor_minus_base));
            if k.part_outside > PART_OUTSIDE_M {
                *part_kinds.entry(k.part_kind.clone()).or_default() += 1;
            }
        }
        let lid: f64 = r.layers.iter().map(|l| l.lid).sum();
        let nf: f64 = r.layers.iter().map(|l| l.no_floor + l.below).sum();
        per_tile.push(json!({
            "key": [r.key.0, r.key.1], "origin": [r.key.0 as f64 * TILE_SIZE_M, r.key.1 as f64 * TILE_SIZE_M],
            "drawn_m2": round(r.layers.iter().map(|l| l.drawn).sum::<f64>(), 1), "lid_m2": round(lid, 1), "no_or_low_floor_m2": round(nf, 1),
            "kerb_in_roadway_m": round(r.kerb.standing_in_roadway.m, 1), "kerb_foot_on_other_run_m": round(r.kerb.foot_on_other_run.m, 1),
            "drive_points": r.drive.points, "drive_blocked_points": r.drive.blocked,
            "colliders": r.colliders, "cook_ms": round(r.cook_ms, 1),
        }));
        worst.append(&mut r.worst);
    }
    let kit_rows = fl.len();
    kit_worst.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let kit_worst: Vec<Value> = kit_worst
        .iter()
        .take(40)
        .map(|w| json!({"id": city.buildings[w.1 as usize].id, "drawn_top_minus_prism_top_m": round(w.2, 2), "drawn_floor_minus_prism_base_m": round(w.3, 2)}))
        .collect();

    // (e) landmark structures, near draws and the quay wall: each triangle's centroid against the colliders
    let mut lm_struct_names: BTreeMap<(bool, String), (usize, usize)> = BTreeMap::new();
    let mut lm_draw_ids: Vec<String> = vec![];
    let mut e_groups: Vec<Vec<DVec3>> = vec![];
    let mut e_slot: Vec<(u8, usize)> = vec![]; // (0 structure, 1 draw, 2 quay; index)
    // (solids) the meshes play cooks into each tile they touch (eo-landmarks `solid_meshes`; no park
    // structures here): every triangle of one is collided by construction
    let no_skip = HashSet::new();
    let solid: HashSet<*const eo_landmarks::Frozen> = if want_solids { set.solid_meshes(&no_skip).map(|(_, m)| m as *const _).collect() } else { HashSet::new() };
    let mut e_solid: Vec<bool> = vec![];
    type Counts<K> = BTreeMap<K, (usize, usize)>;
    let mut e_result: Option<(Counts<(bool, String)>, Counts<String>, (usize, usize))> = None;
    if want_landmarks {
        let mut names: Vec<(bool, String)> = vec![];
        for st in &set.structures {
            let key = (st.footway, st.name.clone());
            let i = names.iter().position(|n| *n == key).unwrap_or_else(|| {
                names.push(key.clone());
                names.len() - 1
            });
            lm_struct_names.entry(key).or_default().0 += 1;
            e_groups.push(centroids(&st.mesh));
            e_slot.push((0, i));
            e_solid.push(solid.contains(&(&st.mesh as *const _)));
        }
        for l in &set.landmarks {
            lm_draw_ids.push(l.id.clone());
            for d in l.draws.iter().filter(|d| !matches!(d.role, eo_landmarks::set::Role::Far)) {
                e_groups.push(centroids(&d.mesh));
                e_slot.push((1, lm_draw_ids.len() - 1));
                e_solid.push(solid.contains(&(&d.mesh as *const _)));
            }
        }
        for w in &set.walls {
            e_groups.push(centroids(&w.near));
            e_slot.push((2, 0));
            e_solid.push(solid.contains(&(&w.near as *const _)));
        }
        let counts: Vec<(usize, usize)> = collided_counts(&e_groups, &deck_shapes, structures_ref, threads)
            .into_iter()
            .zip(&e_solid)
            .map(|((n, c), &s)| (n, if s { n } else { c }))
            .collect();
        let mut by_name: BTreeMap<(bool, String), (usize, usize)> = BTreeMap::new();
        let mut draws: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        let mut quay_c = (0, 0);
        for (&(kind, i), (n, c)) in e_slot.iter().zip(counts) {
            let i = &i;
            match kind {
                0 => {
                    let e = by_name.entry(names[*i].clone()).or_default();
                    e.0 += n;
                    e.1 += c;
                }
                1 => {
                    let e = draws.entry(lm_draw_ids[*i].clone()).or_default();
                    e.0 += n;
                    e.1 += c;
                }
                _ => quay_c = (quay_c.0 + n, quay_c.1 + c),
            }
        }
        lap("(e) landmark triangles against the colliders", &mut laps);
        e_result = Some((by_name, draws, quay_c));
    }

    // worst hits: one per 4 m cell per kind; area and length kinds summed over the cell, the others
    // their largest; the site of the cell's largest hit; ties by position
    let mut by_kind: BTreeMap<String, BTreeMap<(i64, i64), (Worst, f64)>> = BTreeMap::new();
    for w in worst {
        let (_, agg) = mag_of(&w.kind);
        let cell = ((w.x / DEDUPE_CELL_M).floor() as i64, (w.z / DEDUPE_CELL_M).floor() as i64);
        let e = by_kind.entry(w.kind.clone()).or_default();
        match e.get_mut(&cell) {
            None => {
                let m = w.mag;
                e.insert(cell, (w, m));
            }
            Some((site, total)) => {
                *total = if agg == Agg::Sum { *total + w.mag } else { total.max(w.mag) };
                if w.mag > site.mag {
                    *site = w;
                }
            }
        }
    }
    let mut csv = String::from("kind,x,z,y,mag\n");
    let mut solid_sites: Vec<(String, f64, f64, f64, f64)> = vec![];
    let mut kind_counts = BTreeMap::new();
    for (k, cells) in &by_kind {
        let mut v: Vec<(&Worst, f64)> = cells.values().map(|(w, m)| (w, *m)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.x.total_cmp(&b.0.x)).then(a.0.z.total_cmp(&b.0.z)));
        let (meaning, agg) = mag_of(k);
        kind_counts.insert(k.clone(), json!({"sites": v.len(), "max": round(v.first().map_or(0.0, |w| w.1), 3), "mag": meaning, "cell": if agg == Agg::Sum { "sum" } else { "max" }}));
        for (w, m) in v.into_iter().take(WORST_PER_KIND) {
            csv.push_str(&format!("{},{:.2},{:.2},{:.2},{:.3}\n", w.kind, w.x, w.z, w.y, m));
            if k.contains("drawn_solid") {
                solid_sites.push((k.clone(), w.x, w.z, w.y, m));
            }
        }
    }
    // (solids) which landmark meshes stand at the drawn-solid sites (within SOLID_SITE_M in plan, from
    // under the drawn surface to a body's height over it)
    let solid_names: Vec<serde_json::Value> = if want_solids {
        let no_skip = HashSet::new();
        let meshes: Vec<(String, &eo_landmarks::Frozen, [f32; 3], [f32; 3])> = set
            .solid_meshes(&no_skip)
            .map(|(of, m)| {
                let name = match of {
                    eo_landmarks::set::SolidOf::Structure(n) => n.to_string(),
                    eo_landmarks::set::SolidOf::Draw(id) => format!("draw:{id}"),
                    eo_landmarks::set::SolidOf::Quay => "quay".to_string(),
                };
                let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
                for p in m.positions.chunks_exact(3) {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                (name, m, lo, hi)
            })
            .collect();
        solid_sites
            .iter()
            .map(|(kind, x, z, y, mag)| {
                let (x0, x1, z0, z1, y0, y1) = ((x - SOLID_SITE_M) as f32, (x + SOLID_SITE_M) as f32, (z - SOLID_SITE_M) as f32, (z + SOLID_SITE_M) as f32, (y - SOLID_SITE_M) as f32, (y + WALK_INTO_HEIGHT_M) as f32);
                let mut names: BTreeSet<String> = BTreeSet::new();
                for (name, m, lo, hi) in &meshes {
                    if hi[0] < x0 || lo[0] > x1 || hi[2] < z0 || lo[2] > z1 || hi[1] < y0 || lo[1] > y1 {
                        continue;
                    }
                    let near = m.indices.chunks_exact(3).any(|t| {
                        let c = [0, 1, 2].map(|k| (0..3).map(|v| m.positions[3 * t[v] as usize + k]).sum::<f32>() / 3.0);
                        c[0] >= x0 && c[0] <= x1 && c[2] >= z0 && c[2] <= z1 && c[1] >= y0 && c[1] <= y1
                    });
                    if near {
                        names.insert(name.clone());
                    }
                }
                json!({"kind": kind, "x": round(*x, 2), "z": round(*z, 2), "y": round(*y, 2), "mag": round(*mag, 3), "meshes": names})
            })
            .collect()
    } else {
        vec![]
    };

    // the table
    let pct = |a: f64, b: f64| if b > 0.0 { 100.0 * a / b } else { 0.0 };
    let kinds_list = |a: &dyn Fn(Kind) -> f64, digits: usize| -> String {
        KINDS.iter().filter(|k| a(**k) > 0.0).map(|k| format!("{} {:.*}", k.name(), digits, a(*k))).collect::<Vec<_>>().join(", ")
    };
    println!(
        "\ncollision census: {} of {} street tiles (1 in {step} by key, {} Golden Gate Park tiles left out), {threads} threads, {:.0} s",
        results.len(),
        keys.len(),
        park_keys.len(),
        t_all.elapsed().as_secs_f64()
    );
    println!("terrain: {terrain_source}; street world cache: {street_cache}");
    println!("\n(a) drawn near street (StreetWorld::drawn_mesh) vs colliders, by layer");
    println!(
        "{:<12} {:>8} {:>10} {:>9} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8}  lid by collider (m2)",
        "layer", "tris", "drawn m2", "collided", "lidDrawn", "lidNoDrw", "below", "nofloor", "offSTR", "inPrism"
    );
    for l in LAYERS {
        let t = &layers[l as usize];
        let (ld, lu, _) = t.lid_split();
        println!(
            "{:<12} {:>8} {:>10.0} {:>8.2}% {:>8.3}% {:>8.3}% {:>7.3}% {:>7.3}% {:>7.3}% {:>7.3}%  {}",
            format!("{l:?}"),
            t.tris,
            t.drawn,
            pct(t.collided, t.drawn),
            pct(ld, t.drawn),
            pct(lu, t.drawn),
            pct(t.below, t.drawn),
            pct(t.no_floor, t.drawn),
            pct(t.off_street, t.drawn),
            pct(t.in_prism, t.drawn),
            kinds_list(&|k| t.lid_by[k as usize], 0)
        );
    }
    println!("  collided: first hit within 3 cm of the drawn surface. Each walkable triangle is itself in its tile's STREET collider");
    println!("    (cook_tile), so 'collided', 'offSTR' (collided, walkable, no STREET within 3 cm) and (c)'s 'no STREET hit' can");
    println!("    only fall short where cook_tile drops the triangle (deck openings) or something lies over it: a 0 there is by construction.");
    println!("  lidDrawn: first hit 3-50 cm over the drawn surface on a collider the renderer also draws there (drawn street, structure,");
    println!("    kerb, terrain carpet, landmark deck): drawn over drawn. lidNoDrw: on a building prism (the kit draws the building on its own).");
    println!("  below: first hit 3 cm-2 m under it; nofloor: none within 2 m; inPrism: centroid inside a building prism (drawn paving");
    println!("    running under a record's footprint, where the drawn building hides it and its prism walls the body out).");
    println!("  CurbFace: probed as faces every {FACE_SAMPLE_M} m; 'collided' = a WORLD face within 3 cm of the drawn face, met from the front");
    println!("    its drawn normal faces, at the middle of the band the front paving leaves visible; 'lid' = something in front; 'nofloor' = no collider.");
    println!("\n(b) kerb faces (WORLD barriers): {} faces, {:.1} m drawn ({} drawn as one triangle), {:.1} m in plan (a wall's back-to-back faces once)", kerb.faces, kerb.face_m, kerb.single_triangle_faces, kerb.plan_m);
    println!("  probed every {FACE_SAMPLE_M} m; front probe {:.3} m out (half the gutter), back {:.3} m (half the kerb top)", ctx.front_m, ctx.back_m);
    println!("  {:<58} {:>8} {:>11}", "", "samples", "length m");
    for (name, v) in [
        ("all kerb-face samples", kerb.samples),
        ("collided (WORLD face within 3 cm)", kerb.collided),
        ("occluded (another collider in front)", kerb.occluded),
        ("no WORLD face at the drawn face (none, or only behind it)", kerb.no_collider),
        ("back in a run's band the front is not in", kerb.foot_on_other_run),
        ("drawn carriageway on both sides", kerb.carriageway_both_sides),
        ("  of which standing in the roadway", kerb.standing_in_roadway),
        ("foot buried >5 cm under the paving on both sides", kerb.buried),
        ("top >3 cm over the paving on both sides", kerb.stub_over_paving),
    ] {
        println!("  {:<58} {:>8} {:>11.1}", name, v.n, v.m);
    }
    println!("  buried depth under the lower side (m): {}", quantiles(&mut kerb_buried_m.clone()));
    println!("  stub height over the higher side (m):  {}", quantiles(&mut kerb_stub_m.clone()));
    println!("  structure barriers: {sfaces} faces, {} samples, {:.1} m; with drawn carriageway on both sides and standing in it: {} samples, {:.1} m", sb.n, sb.m, sbr.n, sbr.m);
    println!("\n(c) drivability: {} carriageway points on a 2 m grid", drive.points);
    println!("  STREET support within 3 cm      {:>7} ({:.2}%)", drive.ok, pct(drive.ok as f64, drive.points as f64));
    println!("  lid over the carriageway        {:>7} ({:.2}%)  {}", drive.lid, pct(drive.lid as f64, drive.points as f64), kinds_list(&|k| drive.lid_by[k as usize] as f64, 0));
    println!("  no STREET hit within 3 cm       {:>7} ({:.2}%)  (by construction, see (a))", drive.no_street, pct(drive.no_street as f64, drive.points as f64));
    println!("  overlapping carriageway >3 cm   {:>7} ({:.2}%)", drive.overlap, pct(drive.overlap as f64, drive.points as f64));
    println!("  inside a building prism         {:>7} ({:.2}%)", drive.in_prism, pct(drive.in_prism as f64, drive.points as f64));
    println!("  swept (>= {:.3} m from the kerb line, CVC parking-curb distance) {}; no run direction {}", ctx.sweep_clear_m, drive.swept, drive.no_direction);
    println!(
        "  points whose 2 m sweep at 0.3 m met a WORLD face {:>7} ({:.2}% of swept)  {}",
        drive.walls,
        pct(drive.walls as f64, drive.swept as f64),
        kinds_list(&|k| drive.walls_by[k as usize] as f64, 0)
    );
    println!("  points blocked (lid, no STREET or a wall; each once) {:>7} ({:.2}%)", drive.blocked, pct(drive.blocked as f64, drive.points as f64));
    println!("\n(d) buildings: {} records", buildings.buildings.len());
    for (k, v) in &reasons {
        println!("  {:<34} {:>7}", k, v);
    }
    println!("  claimed by a landmark, still a prism {:>5}", claimed_with_prism.len());
    let ov = |d: f64| overhang.iter().filter(|&&x| x > d).count();
    println!(
        "  footprint past its centroid tile: >0 m {}, >{OVERHANG_QUARTER_TILE_M} m {}, >{STEP_RADIUS_M} m {}, >{LOAD_RADIUS_M} m {}, max {:.0} m",
        ov(0.0),
        ov(OVERHANG_QUARTER_TILE_M),
        ov(STEP_RADIUS_M),
        ov(LOAD_RADIUS_M),
        overhang.iter().copied().fold(0.0, f64::max)
    );
    println!(
        "  kit vs prism (sampled tiles; detail {}, clutter level {}, relief {}): {kit_rows} compared, {kit_unplanned} unplanned, {kit_authored} authored builds, {kit_claimed} claimed",
        eo_kit::typology::detail_enabled(),
        eo_kit::clutter::level(),
        eo_kit::relief::enabled()
    );
    let fq = quantiles(&mut fl.clone());
    let tq = quantiles(&mut tp.clone());
    println!("    drawn floor - prism base: {fq}");
    println!("    drawn top - prism top:    {tq}");
    println!("    top buckets {}", buckets(&tp));
    println!(
        "    drawn under {WALK_INTO_HEIGHT_M} m over the floor, > {PART_OUTSIDE_M} m outside the ring: {} buildings; max {:.2} m; by kind {:?}",
        po.iter().filter(|&&d| d > PART_OUTSIDE_M).count(),
        po.iter().copied().fold(0.0, f64::max),
        part_kinds
    );
    println!("\n(e) drawn with no collider (a triangle is collided when its centroid lies within 3 cm of a deck or structure collider)");
    let mut e_json = json!(null);
    if let Some((by_name, draws, quay_c)) = &e_result {
        for footway in [false, true] {
            let (n, c) = by_name.iter().filter(|(k, _)| k.0 == footway).fold((0, 0), |a, (_, v)| (a.0 + v.0, a.1 + v.1));
            let names = by_name.keys().filter(|k| k.0 == footway).count();
            println!("  landmark structures footway={footway}: {names} names, {n} triangles, {c} collided ({:.1}%)", pct(c as f64, n as f64));
        }
        let mut top: Vec<_> = by_name.iter().collect();
        top.sort_by(|a, b| (b.1.0 - b.1.1).cmp(&(a.1.0 - a.1.1)).then(a.0.cmp(b.0)));
        for ((fw, n), (t, c)) in top.iter().take(12) {
            println!("    {:<44} {:>9} tris {:>9} uncollided{}", n, t, t - c, if *fw { " (footway)" } else { "" });
        }
        let (dn, dc) = draws.values().fold((0, 0), |a, v| (a.0 + v.0, a.1 + v.1));
        println!("  landmark near draws: {} landmarks, {dn} triangles, {dc} collided ({:.1}%)", draws.len(), pct(dc as f64, dn as f64));
        let mut topd: Vec<_> = draws.iter().collect();
        topd.sort_by(|a, b| (b.1.0 - b.1.1).cmp(&(a.1.0 - a.1.1)).then(a.0.cmp(b.0)));
        for (n, (t, c)) in topd.iter().take(8) {
            println!("    {:<44} {:>9} tris {:>9} uncollided", n, t, t - c);
        }
        println!("  quay wall (near): {} triangles, {} collided", quay_c.0, quay_c.1);
        e_json = json!({
            "landmark_structures": by_name.iter().map(|((fw, n), (t, c))| json!({"name": n, "footway": fw, "meshes": lm_struct_names.get(&(*fw, n.clone())).map_or(0, |v| v.0), "tris": t, "collided_tris": c})).collect::<Vec<_>>(),
            "landmark_near_draws": draws.iter().map(|(n, (t, c))| (n.clone(), json!({"tris": t, "collided_tris": c}))).collect::<serde_json::Map<_, _>>(),
            "quay_wall_near": {"tris": quay_c.0, "collided_tris": quay_c.1},
        });
    } else {
        println!("  (landmark listing skipped: EO_CENSUS_LANDMARKS=0)");
    }
    let pt: usize = props_by.values().sum();
    println!("  props in sampled tiles: {pt} placements, {parked} parked cars; {}", props_by.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", "));
    let n = results.len().max(1) as f64;
    println!("  street strips per sampled tile (context): near {:.0} m2, far {:.0} m2, coarse {:.0} m2", near / n, far / n, coarse / n);
    println!("\nworst-hit kinds (sites, max mag):");
    for (k, v) in &kind_counts {
        println!("  {:<44} {} {}", k, v["sites"], v["max"]);
    }

    // JSON
    let layer_json: serde_json::Map<String, Value> = LAYERS
        .iter()
        .map(|&l| {
            let t = &layers[l as usize];
            let by: serde_json::Map<String, Value> = KINDS.iter().filter(|k| t.lid_by[**k as usize] > 0.0).map(|k| (k.name().to_string(), json!(round(t.lid_by[*k as usize], 2)))).collect();
            let (ld, lu, lx) = t.lid_split();
            (
                format!("{l:?}"),
                json!({"tris": t.tris, "drawn_m2": round(t.drawn, 1), "collided_m2": round(t.collided, 1), "lid_m2": round(t.lid, 2),
                       "lid_drawn_over_drawn_m2": round(ld, 2), "lid_no_drawn_surface_m2": round(lu, 2), "lid_unattributed_m2": round(lx, 2), "lid_by_collider_m2": by,
                       "floor_below_m2": round(t.below, 2), "no_floor_m2": round(t.no_floor, 2), "collided_not_street_m2": round(t.off_street, 2), "inside_prism_m2": round(t.in_prism, 2)}),
            )
        })
        .collect();
    let kinds_json = |a: &[usize; NK]| -> Value { KINDS.iter().filter(|k| a[**k as usize] > 0).map(|k| (k.name().to_string(), json!(a[*k as usize]))).collect::<serde_json::Map<_, _>>().into() };
    let doc = json!({
        "config": {
            "step": step, "threads": threads, "street_tiles": keys.len(), "sampled_tiles": results.len(),
            "sampling": "tile (x, z) kept when splitmix64(((x as u32 as u64) << 32) | (z as u32 as u64)) % step == 0; tiles touching Golden Gate Park left out",
            "park_tiles_left_out": park_keys.iter().map(|k| json!([k.0, k.1])).collect::<Vec<_>>(),
            "play_switches": ["structures", "tunnels", "street-tapers", "bikeways", "bike-lane-green", "survey-parking", "midblock-crossings", "market-brick", "urban-curb-edges", "subway", "park-widths",
                              "landmark-access", "cove-detail", "citywide-lakes-exclude-ggp", "tree-keep", "tree-sizes", "tree-species", "tree-basins", "surveyed-furniture", "kit-detail", "facade-clutter 1", "kit-relief"],
            "subway_openings": subway_openings,
            "street_world_cache": street_cache,
            "terrain_source": terrain_source,
            "mountain_collision": mountain,
            "landmarks_listed": want_landmarks, "props": want_props, "kit": want_kit, "solids": want_solids,
            "kit_switches": {"detail": eo_kit::typology::detail_enabled(), "clutter_level": eo_kit::clutter::level(), "relief": eo_kit::relief::enabled()},
            "decks": {"parts": buildings.decks.parts.len(), "colliders": deck_shapes.len(), "footway_triangles": footway_tris, "landmark_roads_in_structures": landmark_roads},
            "construction_lift_m": lift,
            "tolerances_m": {"walk_into_height": WALK_INTO_HEIGHT_M, "on_surface": ON_SURFACE_M, "ray_start_above": RAY_START_ABOVE_M, "floor_reach": FLOOR_REACH_M, "kerb_probe_out": KERB_PROBE_OUT_M,
                             "kerb_front_probe": ctx.front_m, "kerb_back_probe": ctx.back_m, "structure_side_probe": ctx.side_m, "face_sample": FACE_SAMPLE_M, "face_fold_cos": FACE_FOLD_COS,
                             "attribute": ATTRIBUTE_TOL_M, "wall_pair": WALL_PAIR_M, "buried_foot": BURIED_FOOT_M, "body_band": BODY_BAND_M, "drive_grid": DRIVE_GRID_M, "wheel_height": WHEEL_HEIGHT_M,
                             "sweep_kerb_clear": ctx.sweep_clear_m, "part_outside": PART_OUTSIDE_M},
            "by_construction": "each walkable drawn triangle is itself in its tile's STREET collider: collided_not_street and drive no_street fire only where cook_tile drops it (deck openings)",
            "not_reproduced": ["Golden Gate Park ParkGround and walk-in buildings (its tiles left out)", "Golden Gate Park's own structures", "house / supermarket / gas station collision swaps",
                               "shore press on the carpet (eo-water)", "far-shore DEM", "scanned rock outcrops", "floating-dock sides", "ocean swim ground", "garage portal decks in plan_kit_building",
                               "corridor palms", "eo-render's detail-ground provider (bank-weighted park heights, gg3_ground terrain-detail): terrain_source says what was used"],
        },
        "timing_s": laps.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<_, _>>(),
        "cook_ms": quantiles(&mut cook),
        "streets": layer_json,
        "kerb_faces": {
            "faces": kerb.faces, "face_length_m": round(kerb.face_m, 1), "single_triangle_faces": kerb.single_triangle_faces, "plan_length_m": round(kerb.plan_m, 1),
            "samples": kerb.samples.json(), "collided": kerb.collided.json(), "occluded": kerb.occluded.json(), "no_collider": kerb.no_collider.json(),
            "back_in_other_run_band": kerb.foot_on_other_run.json(), "drawn_carriageway_both_sides": kerb.carriageway_both_sides.json(),
            "standing_in_roadway": kerb.standing_in_roadway.json(), "foot_buried_under_paving": kerb.buried.json(), "top_over_paving_both_sides": kerb.stub_over_paving.json(),
            "buried_depth_m": quantiles(&mut kerb_buried_m), "stub_height_m": quantiles(&mut kerb_stub_m),
        },
        "structure_barriers": {"faces": sfaces, "all": sb.json(), "drawn_carriageway_both_sides_standing_in_it": sbr.json()},
        "drive": {
            "points": drive.points, "street_support": drive.ok, "lid": drive.lid, "lid_by_collider": kinds_json(&drive.lid_by), "no_street": drive.no_street,
            "carriageway_overlap_points": drive.overlap, "inside_prism": drive.in_prism, "swept": drive.swept, "no_run_direction": drive.no_direction,
            "points_meeting_a_wall": drive.walls, "wall_hits_by_collider": kinds_json(&drive.walls_by), "blocked_points": drive.blocked,
        },
        "buildings": {
            "records": buildings.buildings.len(),
            "by_reason": reasons,
            "claimed_with_prism": {"count": claimed_with_prism.len(), "ids": claimed_with_prism},
            "claimed_prism_given_to_landmark_walls": claimed_drop.len(),
            "overhang_past_centroid_tile_m": quantiles(&mut overhang.clone()),
            "overhang_counts": {"over_0m": ov(0.0), "over_quarter_tile": ov(OVERHANG_QUARTER_TILE_M), "over_step_radius": ov(STEP_RADIUS_M), "over_load_radius": ov(LOAD_RADIUS_M)},
            "kit": {
                "compared": kit_rows, "unplanned": kit_unplanned, "authored_builds": kit_authored, "claimed": kit_claimed,
                "drawn_floor_minus_prism_base_m": fq, "drawn_floor_minus_prism_base_buckets": buckets(&fl),
                "drawn_top_minus_prism_top_m": tq, "drawn_top_minus_prism_top_buckets": buckets(&tp),
                "part_outside_ring_m": quantiles(&mut po.clone()),
                "buildings_with_part_outside": po.iter().filter(|&&d| d > PART_OUTSIDE_M).count(),
                "buildings_with_part_outside_boxed": kit_boxed,
                "part_outside_by_kind": part_kinds,
                "worst": kit_worst,
            },
        },
        "uncollided": {
            "landmarks": e_json,
            "props_in_sampled_tiles": props_by,
            "parked_cars_in_sampled_tiles": parked,
            "street_strip_m2_per_sampled_tile": {"near": round(near / n, 1), "far": round(far / n, 1), "coarse": round(coarse / n, 1)},
        },
        "worst_kinds": kind_counts,
        "drawn_solid_sites": solid_names,
        "per_tile": per_tile,
    });
    if let Some(dir) = out_path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    std::fs::write(&out_path, serde_json::to_string_pretty(&doc)?).with_context(|| format!("write {}", out_path.display()))?;
    let stem = out_path.file_stem().and_then(|s| s.to_str()).unwrap_or("census");
    let csv_path = out_path.with_file_name(format!("{stem}-worst.csv"));
    std::fs::write(&csv_path, csv).with_context(|| format!("write {}", csv_path.display()))?;
    println!("\nwrote {} and {}", out_path.display(), csv_path.display());
    Ok(())
}
