//! The ground the streets stand in (`--street-ground`, on by default;
//! `--no-street-ground` restores the ground as before).
//!
//! The drawn terrain is a grid of 8 m cells (10 m on the 1.25 plan). Before
//! this module, the carpet was held under every street, out to a whole cell
//! past its paved corridor, at the lowest centreline of any street that
//! reached the vertex (`StreetWorld::terrain_cap`). A cell is too coarse to
//! step between two streets at different levels, so wherever two such
//! streets came within a cell of each other the lower one dug the ground
//! out from under the higher one. Hillside blocks, frontage roads and
//! interchange ramps were left floating over pits with cliffs at their edges,
//! and every junction on a slope was dug to its lowest approach. A citywide
//! scan found 93 % of the paving floating more than 3 m over the drawn ground
//! there, and 4,455 of 10,521 junctions over a hole deeper than 1 m.
//!
//! Here the street world draws its own ground near the streets, on a 2 m
//! lattice per street tile (`ground_overlay`), with the near street packs:
//!
//! * away from the streets, the surveyed ground (the elevation grid, the
//!   carpet's lift, the shore's press), not dug; but eased down to the 8 m
//!   carpet in a building's footprint and over `HOLD_FADE_M` round it (a
//!   building stands on the street's floor; the bare-earth survey is
//!   interpolated through its footprint, up the slope behind it);
//! * under a street's paved corridor (its carriageway and the walk on that
//!   side), held under that street (`StreetWorld::street_ground`) at its own
//!   centreline level, as the old cap did, but not past the corridor: just
//!   past it the street's banks and retaining faces meet the surveyed ground
//!   (the retaining edge's wall stands where it rises behind the walk, the
//!   bank falls to it where it drops);
//! * not in a tunnel's terrain cut (`set_ground_cut`): left open there, as
//!   the terrain and the collision heightfield leave it; nor in a station's
//!   stairwell (`set_ground_openings`, `--subway`), cut out as the paving is;
//! * at a junction, its approaches' levels blended by distance
//!   (`PAD_SAFETY_M` under them), not the lowest of them;
//! * on the lattice (`overlay_grid`), not drawn under the paving, and the
//!   vertices next to it snapped onto the paving's edge, so the ground meets
//!   the top of a retaining wall, the foot of a bank, or the walk at grade
//!   along the edge itself: no 2 m triangle reaches up through a walk, and
//!   none is held down into a ditch behind one.
//!
//! The lattice is drawn only where it stands above the 8 m carpet (where the
//! old cap dug), so elsewhere the terrain tiles draw the ground exactly as
//! before; under the overlay the carpet is lower and hidden. The banks and
//! retaining faces at the back of the walk meet this ground
//! (`StreetWorld::edge_ground`), and the overlay is walkable street geometry,
//! so the player stands on what is drawn.

use crate::{Layer, StreetWorld, TileMesh};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// The overlay lattice's step, game metres.
pub const FINE_STEP_M: f64 = 2.0;
/// A junction's ground is held this far under its approaches' blended level
/// (the pad is a fan between them, not their blend).
pub const PAD_SAFETY_M: f64 = 0.25;
/// The overlay draws a lattice triangle where a corner stands this far over
/// the 8 m carpet (elsewhere the terrain tiles draw the same ground).
pub const SHOW_M: f64 = 0.03;
/// The drawn lattice stands at least this far under any street paving
/// at a vertex or a step from it.
pub const UNDER_PAVING_M: f64 = 0.05;
/// (`--ground-banks`) An open edge this far above what is beside it is closed.
const BANK_MIN_M: f64 = 0.35;
/// (`--ground-banks`) How far past an open edge the paving that closes it is looked for.
const BANK_PROBES_M: [f64; 5] = [0.3, 1.0, 2.0, 3.0, 4.0];
/// Round a building the street ground eases from the 8 m carpet (at the
/// footprint) to its own height over this distance, game metres (three
/// lattice steps: a smooth bank, not a lattice-sized saw along a footprint
/// edge oblique to the lattice).
pub const HOLD_FADE_M: f64 = 6.0;
/// The street ground is not drawn where the ground or the carpet stands
/// less than this over the sea (the water and the shore's own passes draw it there), game metres.
pub const SHORE_KEEP_M: f64 = 0.1;
/// The lattice steps `HOLD_FADE_M` spans.
const HOLD_STEPS: i64 = 3;
/// Paving standing this far over the street ground is a raised stub or
/// ramp, with the ground drawn under it (`overlay_grid`), game metres.
pub const CLEAR_M: f64 = 2.5;
/// Minimum vertical clearance separating grade-separated levels (e.g. elevated
/// freeway/bridge deck or tunnel bore under `--structures`), read from the active
/// standards Rulebook (`parking-vertical-clearance-accessible`, CBC 11B-502.5,
/// ~2.49 m — never hardcoded).
pub fn level_gap_m() -> f64 {
    static GAP: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| {
        eo_data::standards::Rulebook::bundled("us-ca-sf")
            .and_then(|rb| rb.parking_vertical_clearance_accessible())
            .expect("rulebook parking-vertical-clearance-accessible")
    })
}
/// Halvings that find where the paving's edge crosses a lattice edge (6: to
/// 3 cm on a 2 m edge).
const SNAP_ITERATIONS: usize = 6;
/// Finer halvings when `--sidewalk-blend` snaps boundary vertices directly onto
/// a graded apron's outer foot (10: to < 2 mm on a 2 m edge).
const BLEND_SNAP_ITERATIONS: usize = 10;
/// A vertex snapped onto the paving's edge stands at the ground this far
/// past it: where the street's retaining wall reads its top (`mesh`'s rise).
const SNAP_PROBE_M: f64 = 0.3;
/// A snapped vertex with no wall at the edge stands this far under the
/// paving's edge, game metres.
const EDGE_TUCK_M: f64 = 0.02;
/// The least plan area a drawn lattice triangle keeps (twice it, square metres).
const MIN_TRI_AREA2: f64 = 0.02;
/// Where a triangle on a vertex under the paving is sampled for a gap the
/// paving leaves open (barycentric: the centroid, the edges' midpoints, and
/// halfway from the centroid to each corner).
const GAP_SAMPLES: [[f64; 3]; 7] = [
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [0.5, 0.5, 0.0],
    [0.0, 0.5, 0.5],
    [0.5, 0.0, 0.5],
    [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
    [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
];
/// The most a gap's triangle lowers its vertices under the paving, game metres
/// (more: it is left open). A triangle lowered further is steep where it shows
/// (a pit seen through the gap, a saw along a curved edge).
const GAP_MAX_LOWER_M: f64 = 0.15;
/// Two pavings this far apart in height (game metres) with open ground
/// between two lattice vertices under them: a sliver whose vertices move onto
/// its edges (a smaller step is a gap the gap triangles close).
const SLIVER_STEP_M: f64 = 0.12;
/// The most a sliver's triangle (every vertex under the paving: a gap narrower
/// than the lattice) lowers its vertices, game metres: past it, the two
/// pavings are at two levels and their banks or walls meet.
const GAP_MAX_LOWER_SLIVER_M: f64 = 0.6;
/// A gap's triangle has at least this many of its `GAP_SAMPLES` open (fewer: a
/// sliver past a curved edge, not a gap).
const GAP_MIN_OPEN: usize = 2;
/// A street cut into the hill: the ground behind its walk's back edge rises
/// at most this (rise over run: 1V:1.5H, the usual steepest graded soil cut
/// slope; INFERRED, no SF standard for a street's cut slope is recorded).
const CUT_SLOPE: f64 = 1.0 / 1.5;
/// The cut slope's run, game metres (within the corridor index's reach past
/// a walk, `TERRAIN_CAP_MARGIN_M` on the ground plan): ground rising more than
/// the slope gains over it stands on a wall at the slope's foot.
const CUT_BAND_M: f64 = 9.0;
/// (`--street-relief`) The measured cut fades back to the 8 m survey over the
/// cut band's last two lattice steps, so the band's end is no step in the
/// drawn ground (a tolerance of the lattice, not a measured value).
const RELIEF_FADE_M: f64 = 2.0 * FINE_STEP_M;

/// A lone lattice vertex under paving is sampled this far round it: under a
/// sliver (fewer than two of four samples paved) it is open ground.
const SLIVER_PROBE_M: f64 = 0.5;
/// Lattice rings past a tile an island is looked for in (`street_islands`):
/// an island up to `ISLAND_MAX_STEPS` across touching the tile lies wholly
/// inside, so every tile it touches finds it the same.
const ISLAND_WINDOW: i64 = 13;
/// An island's extent at most, lattice steps (24 m).
const ISLAND_MAX_STEPS: i64 = 12;
/// An island's paving round it is the road's (the carriageway) at least this share.
const ISLAND_ROAD_SHARE: f64 = 0.75;
/// Open ground the paving encloses with less road round it (a gore between
/// two walks, a strip between a walk and a slip lane) up to this many lattice
/// steps across is filled flush with the paving round it.
const FLUSH_ISLAND_MAX_STEPS: i64 = 6;

/// A junction holds the ground under its pad out to this far past its
/// outline (the hull of its approach mouths; the corner returns' kerbs bow
/// out past it), game metres.
const NODE_CAP_MARGIN_M: f64 = 1.0;

/// An island's outline is traced on a grid this fine, game metres.
const ISLAND_TRACE_M: f64 = 0.5;
/// An island's traced outline is thinned to within this, game metres.
const ISLAND_THIN_M: f64 = 0.06;

/// A closed outline thinned (Douglas-Peucker, split at its two farthest points).
fn thin(p: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
    fn dp(p: &[[f64; 2]], tol: f64, out: &mut Vec<[f64; 2]>) {
        let (a, b) = (p[0], p[p.len() - 1]);
        let (ex, ez) = (b[0] - a[0], b[1] - a[1]);
        let l = (ex * ex + ez * ez).sqrt().max(1e-12);
        let (mut far, mut at) = (0.0, 0);
        for (k, q) in p.iter().enumerate().take(p.len() - 1).skip(1) {
            let d = ((q[0] - a[0]) * ez - (q[1] - a[1]) * ex).abs() / l;
            if d > far {
                far = d;
                at = k;
            }
        }
        if far > tol {
            dp(&p[..=at], tol, out);
            dp(&p[at..], tol, out);
        } else {
            out.push(a);
        }
    }
    if p.len() < 4 {
        return p.to_vec();
    }
    let far = (1..p.len()).max_by(|&a, &b| {
        let d = |k: usize| (p[k][0] - p[0][0]).powi(2) + (p[k][1] - p[0][1]).powi(2);
        d(a).total_cmp(&d(b))
    }).unwrap();
    let mut out = vec![];
    dp(&p[..=far], tol, &mut out);
    let mut back: Vec<[f64; 2]> = p[far..].to_vec();
    back.push(p[0]);
    dp(&back, tol, &mut out);
    out
}

/// A simple counter-clockwise polygon's triangles (ear clipping).
fn triangulate(p: &[[f64; 2]]) -> Vec<[[f64; 2]; 3]> {
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let mut out = vec![];
    let mut guard = 0;
    while idx.len() > 3 && guard < 10_000 {
        guard += 1;
        let n = idx.len();
        let mut clipped = false;
        for k in 0..n {
            let (a, b, c) = (p[idx[(k + n - 1) % n]], p[idx[k]], p[idx[(k + 1) % n]]);
            if cross(a, b, c) <= 1e-12 {
                continue;
            }
            let ear = idx.iter().all(|&q| {
                let r = p[q];
                r == a || r == b || r == c || !(cross(a, b, r) >= 0.0 && cross(b, c, r) >= 0.0 && cross(c, a, r) >= 0.0)
            });
            if ear {
                out.push([a, b, c]);
                idx.remove(k);
                clipped = true;
                break;
            }
        }
        if !clipped {
            break;
        }
    }
    if idx.len() == 3 {
        out.push([p[idx[0]], p[idx[1]], p[idx[2]]]);
    }
    out
}

/// The height of triangle `t` (x, y, z) over (x, z), None outside it.
fn tri_height(t: &[[f64; 3]; 3], x: f64, z: f64) -> Option<f64> {
    let [p0, p1, p2] = *t;
    let det = (p1[0] - p0[0]) * (p2[2] - p0[2]) - (p2[0] - p0[0]) * (p1[2] - p0[2]);
    if det.abs() < 1e-12 {
        return None;
    }
    let l1 = ((x - p0[0]) * (p2[2] - p0[2]) - (p2[0] - p0[0]) * (z - p0[2])) / det;
    let l2 = ((p1[0] - p0[0]) * (z - p0[2]) - (x - p0[0]) * (p1[2] - p0[2])) / det;
    (l1 >= -1e-9 && l2 >= -1e-9 && l1 + l2 <= 1.0 + 1e-9).then(|| p0[1] + (p1[1] - p0[1]) * l1 + (p2[1] - p0[1]) * l2)
}

/// Whether (x, z) lies in the counter-clockwise convex `hull` grown by `margin`.
pub(crate) fn inside_convex(hull: &[[f64; 2]], x: f64, z: f64, margin: f64) -> bool {
    (0..hull.len()).all(|i| {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let (ex, ez) = (b[0] - a[0], b[1] - a[1]);
        let l = (ex * ex + ez * ez).sqrt().max(1e-9);
        (ex * (z - a[1]) - ez * (x - a[0])) / l >= -margin
    })
}

/// The lattice neighbours a vertex shares a triangle with (the cells' diagonal runs (0,0)-(1,1)).
const STAR: [(i64, i64); 6] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)];

/// Alpha sentinel tag placed on `ground_overlay` vertices raised flush across
/// sidewalk-flanked urban plazas (`--sidewalk-blend`) so `eo-render` shades built-up
/// urban plazas with 4K CC0 concrete plaza paving while leaving parks/hillsides/yards
/// as natural terrain ground.
pub const PLAZA_GROUND_MARK: u32 = 0xa8;

/// One street tile's street ground on its lattice (`StreetWorld::overlay_grid`).
pub struct OverlayGrid {
    /// The lattice index of the tile's first vertex.
    pub i0: i64,
    pub j0: i64,
    /// Vertices a side.
    pub side: usize,
    /// Vertex positions (x, y, z), row by row: the lattice point, or where
    /// it is snapped onto the paving's edge.
    pub pos: Vec<[f64; 3]>,
    /// Shading normals.
    pub nrm: Vec<[f32; 3]>,
    /// Per cell: whether its triangles are drawn ([(0,0),(0,1),(1,1)], [(0,0),(1,1),(1,0)]).
    pub drawn: Vec<[bool; 2]>,
    /// Per vertex: an island's edge vertex, the paving's level at it (its kerb
    /// face's foot); NaN elsewhere (`street_islands`).
    pub kerb: Vec<f32>,
    /// (`--sidewalk-blend`) Per vertex: true when raised flush as part of a sidewalk-flanked
    /// inter-sidewalk / transit / urban plaza stitch (`w_plaza >= 0.35`, plus its snapped walk
    /// border and one-ring facade support). False everywhere when `--sidewalk-blend` is off.
    pub plaza_stitch: Vec<bool>,
    /// The islands traced from the paving's edge (`StreetWorld::island_outline`)
    /// this tile draws: their tops' triangles and their kerb faces (each with
    /// its outward direction).
    pub island_tris: Vec<[[f64; 3]; 3]>,
    /// Open ground clipped to graded verge edges. Rendering and height queries use the same faces.
    verge_tris: Vec<[[f64; 3]; 3]>,
    verge_faces: Vec<([[f64; 3]; 4], [f64; 2])>,
    pub island_faces: Vec<([[f64; 3]; 4], [f64; 2])>,
}

impl crate::tile_cache::HeapBytes for OverlayGrid {
    fn heap_bytes(&self) -> usize {
        use crate::tile_cache::vec_bytes;
        std::mem::size_of::<Self>() + vec_bytes(&self.pos) + vec_bytes(&self.nrm) + vec_bytes(&self.drawn) + vec_bytes(&self.kerb) + vec_bytes(&self.plaza_stitch) + vec_bytes(&self.island_tris) + vec_bytes(&self.verge_tris) + vec_bytes(&self.island_faces) + vec_bytes(&self.verge_faces)
    }
}

/// 0: not told (default on); 1 off; 2 on.
static ON: AtomicU8 = AtomicU8::new(0);
static ISLANDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static CUT_SLOPES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// eo-app, before the street world is built: whether the street ground is drawn.
pub fn set_street_ground(on: bool) {
    ON.store(if on { 2 } else { 1 }, Ordering::Relaxed);
}

/// Whether the street ground is drawn (`--street-ground`; default on).
pub fn street_ground_on() -> bool {
    ON.load(Ordering::Relaxed) != 1
}

/// (`--no-street-islands`) enable or disable kerbed islands inside road rings.
pub fn set_street_islands(on: bool) {
    ISLANDS.store(on, Ordering::Relaxed);
}

/// (`--no-street-islands`) a small piece of open ground a road's paving encloses
/// (a traffic circle's island, a pork chop between a slip lane and the road) is
/// drawn as a kerbed island when on (default).
pub fn street_islands() -> bool {
    ISLANDS.load(Ordering::Relaxed)
}

/// (`--no-cut-slopes`) enable or disable graded cut slopes behind walks.
pub fn set_cut_slopes(on: bool) {
    CUT_SLOPES.store(on, Ordering::Relaxed);
}

/// (`--no-cut-slopes`) the ground behind a walk rises at most `CUT_SLOPE` as a
/// graded cut slope when on (default).
pub fn cut_slopes() -> bool {
    CUT_SLOPES.load(Ordering::Relaxed)
}

/// (`--street-relief`, TE1) whether, with the one ground (eo-data `one_ground`), the
/// ground behind a walk cut into a hill is the measured ground (`set_measured_relief`)
/// instead of the inferred `CUT_SLOPE`. Off unless `--street-relief`.
static STREET_RELIEF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A measured relief: how far the ground at game (x, z) stands over the 8 m survey
/// there (the elevation grid as the carpet draws it), game metres; None where
/// nothing is measured (eo-app installs the hill builder's cooked 2 m relief of the
/// USGS 3DEP 1 m DEM, eo-hills `relief`).
pub type MeasuredRelief = Arc<dyn Fn(f64, f64) -> Option<f64> + Send + Sync>;

/// The installed measured relief and what identifies its data (the street world's
/// cache key holds it while it is read).
static MEASURED: std::sync::RwLock<Option<(MeasuredRelief, String)>> = std::sync::RwLock::new(None);

/// eo-app, before the street world is built: `--street-relief` / `--no-street-relief`.
pub fn set_street_relief(on: bool) {
    STREET_RELIEF.store(on, Ordering::Relaxed);
}

/// Whether `--street-relief` is set (it acts only with the one ground and a measured
/// relief installed: `measured_relief`).
pub fn street_relief() -> bool {
    STREET_RELIEF.load(Ordering::Relaxed)
}

/// Install (or replace) the measured relief, with an id of its data for the street
/// world's cache key (eo-app: the cooked relief's file header).
pub fn set_measured_relief(relief: MeasuredRelief, id: String) {
    *MEASURED.write().unwrap_or_else(|e| e.into_inner()) = Some((relief, id));
}

/// The measured relief the street world reads: installed, `--street-relief` on and the
/// one ground on; None otherwise (the inferred cut slope, as before).
pub fn measured_relief() -> Option<(MeasuredRelief, String)> {
    if !street_relief() || !eo_data::one_ground::on() {
        return None;
    }
    MEASURED.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The share of its own height the street ground keeps at a lattice vertex
/// `d` metres from the nearest building footprint (0 in it, 1 from `HOLD_FADE_M` on).
fn hold_weight(d: f64) -> f64 {
    let t = (d / HOLD_FADE_M).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The distance from lattice vertex (0, 0) to the nearest lattice point inside
/// a building within `HOLD_STEPS` (`inside(dx, dz)`), game metres; infinite if none.
fn building_distance(inside: impl Fn(i64, i64) -> bool) -> f64 {
    let mut best = f64::INFINITY;
    for dz in -HOLD_STEPS..=HOLD_STEPS {
        for dx in -HOLD_STEPS..=HOLD_STEPS {
            let d = ((dx * dx + dz * dz) as f64).sqrt() * FINE_STEP_M;
            if d < best && inside(dx, dz) {
                best = d;
            }
        }
    }
    best
}

impl StreetWorld {
    /// The ground the streets stand in at (x, z) (module docs): the surveyed
    /// ground, held under the paved corridors and junctions. Analytic (no tile mesh is read), so the banks can stand on it.
    pub fn street_ground(&self, x: f64, z: f64) -> f64 {
        let real = self.terrain.grid.ground(x, z) + self.terrain.carpet_lift;
        let y = match self.fine_cap(x, z) {
            Some(c) => real.min(c),
            None => real,
        };
        let y = match self.shore_press.get() {
            Some(p) => p(x, z, y),
            None => y,
        };
        match self.cut_floor(x, z) {
            Some(f) => y.min(f),
            None => y,
        }
    }

    /// Whether the shore's ground rule moves the ground at (x, z) (a beach on
    /// its foreshore, a seawall's quay): the 8 m carpet draws it there and the
    /// street ground is not drawn (it would stand over the water).
    pub fn shore_pressed(&self, x: f64, z: f64) -> bool {
        let y = self.terrain.grid.ground(x, z) + self.terrain.carpet_lift;
        // the shore and the water: the carpet and the water's own passes draw
        // them (the surf, the sand, a pier's deck over its piles), not the street ground.
        if y < eo_data::SEA_LEVEL_Y + SHORE_KEEP_M || self.ground_water.get().is_some_and(|w| w(x, z)) {
            return true;
        }
        let Some(p) = self.shore_press.get() else { return false };
        (p(x, z, y) - y).abs() > 0.01
    }

    /// Install where the water's press moves the drawn terrain (once; later
    /// calls are ignored): no street ground there. The street tiles drawn
    /// before it are dropped.
    pub fn set_ground_water(&self, water: crate::GroundWater) {
        if self.ground_water.set(water).is_ok() {
            self.drawn_cache.clear();
            self.overlay_cache.clear();
        }
    }

    /// Install the grade-separated roads' terrain cuts (once; later calls are
    /// ignored): the street ground leaves them open. The street tiles drawn
    /// before it are dropped.
    pub fn set_ground_cut(&self, cut: crate::GroundCut) {
        if self.ground_cut.set(cut).is_ok() {
            self.drawn_cache.clear();
            self.overlay_cache.clear();
            self.paving_cache.clear();
            self.surface_cache.clear();
            self.mesh_cache.clear();
            self.streetscape_cache.clear();
        }
    }

    /// The floor of the terrain cut holding (x, z), if any.
    pub fn cut_floor(&self, x: f64, z: f64) -> Option<f64> {
        self.ground_cut.get().and_then(|c| c(x, z))
    }

    /// How low the street ground is held round a building at (x, z) (`ground_overlay`'s
    /// hold): the 8 m carpet; with the one ground (`--one-ground`, eo-data `one_ground`), the
    /// street's own floor where a street holds the carpet (`StreetWorld::street_floor`), the
    /// walk a building beside it is seated on, never the carpet dug under the street (the
    /// hold to it left a moat between the walk and the house).
    fn hold_floor(&self, x: f64, z: f64) -> f64 {
        let c = self.carpet_y(x, z);
        if eo_data::one_ground::on() { self.street_floor(x, z).map_or(c, |f| f.max(c)) } else { c }
    }

    /// The ground the street's own banks and retaining faces meet at (x, z):
    /// `street_ground` with the street ground on, else the 8 m carpet.
    pub fn edge_ground(&self, x: f64, z: f64) -> f64 {
        if self.o.pavement_repairs && street_ground_on() { self.street_ground(x, z) } else { self.carpet_y(x, z) }
    }

    /// The open-ground surface actually drawn outside paving at `(x, z)`:
    /// the higher of `edge_ground` (`street_ground` when `--street-ground` is on)
    /// and the 8 m terrain `carpet_y`.
    pub fn drawn_open_ground(&self, x: f64, z: f64) -> f64 {
        self.edge_ground(x, z).max(self.carpet_y(x, z))
    }

    /// (`--sidewalk-blend`) Whether open ground outside a sidewalk edge at `p` (elevation `y`,
    /// outward unit normal `out`) spans an urban plaza, inter-sidewalk gap, or building setback
    /// flanked on the far side by another grade-level sidewalk or building within the standards-
    /// derived plaza span (without a steep drop `> verge_max_drop`, uphill cut `> curb_face_height`,
    /// terrain cut, or shoreline).
    /// When true, `mesh.rs` and `streetscape_adapter.rs` omit downward-sinking verge ditches and
    /// vertical `CurbFace` slab cliffs so `ground_overlay` stitches the entire plaza flush to the
    /// surrounding sidewalks.
    pub(crate) fn flanked_plaza_side(&self, p: [f64; 2], y: f64, out: [f64; 2], own: Option<usize>) -> bool {
        if !self.blend_sidewalk_edges_for_tile(crate::tile_key(p[0], p[1])) || !street_ground_on() {
            return false;
        }
        let probe = self.o.walk_probe_m.max(self.o.frontage_step).max(0.05);
        let q0 = [p[0] + out[0] * probe, p[1] + out[1] * probe];
        if self.cut_floor(q0[0], q0[1]).is_some() || self.shore_pressed(q0[0], q0[1]) {
            return false;
        }
        let eg0 = self.edge_ground(q0[0], q0[1]);
        if eg0 - y > self.o.curb_face_height || y - eg0 > self.o.verge_max_drop {
            return false;
        }
        let max_span = (ISLAND_WINDOW as f64 - 1.0) * FINE_STEP_M;
        let step = (FINE_STEP_M * 0.5).max(self.o.frontage_step);
        // Straight outward plus ±20° diagonals so angled intersections and triangular plazas
        // detect opposing sidewalks and building setbacks reliably without hitting acute own corners.
        let cos20 = 0.9396926207859084_f64;
        let sin20 = 0.3420201433256687_f64;
        let dirs = [
            (out, probe + step),
            ([out[0] * cos20 - out[1] * sin20, out[0] * sin20 + out[1] * cos20], self.o.verge_reach.max(probe + step)),
            ([out[0] * cos20 + out[1] * sin20, -out[0] * sin20 + out[1] * cos20], self.o.verge_reach.max(probe + step)),
        ];
        for (dir, start_d) in dirs {
            let mut d = start_d;
            let mut seen_open = own.is_some();
            while d <= max_span {
                let q = [p[0] + dir[0] * d, p[1] + dir[1] * d];
                if self.cut_floor(q[0], q[1]).is_some() || self.shore_pressed(q[0], q[1]) {
                    break;
                }
                let eg = self.edge_ground(q[0], q[1]);
                if y - eg > self.o.verge_max_drop || eg - y > self.o.verge_max_drop {
                    break;
                }
                if self.buildings.contains(q[0], q[1]) {
                    return true;
                }
                let hit_walk = self.walk_level_beside(q[0], q[1], own);
                let hit_pave = self.paving_level_beside(q[0], q[1], own);
                if hit_walk.is_none() && hit_pave.is_none() {
                    seen_open = true;
                } else if seen_open {
                    if let Some(other_walk) = hit_walk {
                        if (other_walk - y).abs() <= self.o.verge_max_drop {
                            return true;
                        }
                        break;
                    }
                    if let Some(other_pave) = hit_pave {
                        if (other_pave - y).abs() <= self.o.curb_face_height * 1.5 {
                            return true;
                        }
                        break;
                    }
                }
                d += step;
            }
        }
        false
    }

    /// The highest the ground may stand at (x, z) under a paved corridor or a
    /// junction: under the corridor's own centreline
    /// level (as `terrain_cap`), under a junction's approaches blended by
    /// distance. None away from the streets.
    fn fine_cap(&self, x: f64, z: f64) -> Option<f64> {
        let k = ((x / 32.0).floor() as i32, (z / 32.0).floor() as i32);
        let mut direct_cap: Option<f64> = None;
        let mut cut_cap: Option<f64> = None;
        let fix = self.o.underpass_bridge_fix;
        // (`--one-ground`: the datum on the open ground, the ground held under the run's
        // gutter, as `StreetWorld::terrain_cap` holds the carpet)
        let lift = if eo_data::one_ground::on() { -(self.o.gutter_depth + UNDER_PAVING_M) } else { self.terrain.carpet_lift - self.o.road_lift };
        let margin = 0.0;
        let cut = cut_slopes();
        let mut real: Option<f64> = None;
        // (`--street-relief`) read once per call, only behind a walk
        let mut measured_read = false;
        let mut measured: Option<(MeasuredRelief, String)> = None;
        if let Some(list) = self.road_cells.get(&k) {
            for &id in list {
                let (ei, a, b, _) = self.road_pieces[id as usize];
                let e = &self.plan.entries[ei as usize];
                let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                let len2 = dx * dx + dz * dz;
                if len2 < 1e-12 {
                    continue;
                }
                let t = ((x - a[0]) * dx + (z - a[1]) * dz) / len2;
                // past a run's own end, its cut slope rounds the end (no crease
                // where the band would stop square across a corner's slope)
                // (`seams`) round an interior vertex or a joint with the next run, as the ribbon's mitre
                let past_joint = !(0.0..=1.0).contains(&t) && self.piece_t(ei as usize, a, t).is_some();
                let end_cap = cut && !past_joint && ((t < 0.0 && e.points.first() == Some(&a)) || (t > 1.0 && e.points.last() == Some(&b)));
                if !(0.0..=1.0).contains(&t) && !end_cap && !past_joint {
                    continue;
                }
                let t = t.clamp(0.0, 1.0);
                let (px, pz) = (a[0] + dx * t, a[1] + dz * t);
                // the walk on the point's own side (plan frames: walks[0] on
                // the normal (-dz, dx), walks[1] opposite), not the wider of the two:
                // a street with a wide walk on one side only does not hold the
                // open ground down on the other; yielded or seamed-away walks and
                // carriageways do not hold open ground down either.
                let station = e.cum[crate::seg_index(e, a)] + t * len2.sqrt();
                if e.in_yield_span(station) {
                    continue;
                }
                let side = (x - px) * -dz + (z - pz) * dx;
                let k_side = if side >= 0.0 { 0 } else { 1 };
                let mut half_reach = e.half;
                let mut walk = if e.walk_yield_spans[k_side].iter().any(|sp| station >= sp[0] && station <= sp[1]) {
                    0.0
                } else {
                    e.walks[k_side]
                };
                if let Some(g) = self.geoms.get(ei as usize) {
                    if g.stations.len() >= 2 {
                        let (lo, hi) = g.clip_at(station, e.half);
                        if hi - lo < 1e-3 {
                            continue;
                        }
                        let clipped_side = if k_side == 0 {
                            half_reach = hi.max(0.0);
                            hi < e.half - 1e-3
                        } else {
                            half_reach = (-lo).max(0.0);
                            lo > -e.half + 1e-3
                        };
                        if clipped_side {
                            walk = 0.0;
                        } else if walk > 0.0 && !g.walk_w[k_side].is_empty() {
                            let kk = g.stations.partition_point(|f| f.s <= station).clamp(1, g.stations.len() - 1);
                            walk = g.walk_at(k_side, kk - 1, walk).max(g.walk_at(k_side, kk, walk));
                        }
                    }
                }
                let reach = half_reach + walk;
                let dist = ((x - px).powi(2) + (z - pz).powi(2)).sqrt();
                if dist > reach + margin || end_cap {
                    // past the walk: the cut slope from its back edge (`cut_slopes`)
                    if cut && dist <= reach + CUT_BAND_M {
                        // (`--street-relief`, with the one ground) the measured ground, not an
                        // inferred slope: the 8 m survey, lowered where the measured 2 m relief
                        // falls under it (a cut the 8 m cell blurs), faded back to the survey
                        // over the band's end. Where it stands over the walk, the walk's
                        // retaining face meets it at the back edge (`edge_ground`). Only behind
                        // a walk: a carriageway with no walk on this side has no retaining face
                        // to meet a step (`mesh` grades a verge bank from its edge), so the
                        // cut slope stays there (a 2 m lattice step drew a saw-toothed bank).
                        if walk > 0.0 && !measured_read {
                            measured = measured_relief();
                            measured_read = true;
                        }
                        if let Some((m, _)) = measured.as_ref().filter(|_| walk > 0.0) {
                            let past = dist - reach;
                            let t = ((CUT_BAND_M - past) / RELIEF_FADE_M).clamp(0.0, 1.0);
                            let fade = t * t * (3.0 - 2.0 * t);
                            let r = m(x, z).filter(|r| r.is_finite()).unwrap_or(0.0).min(0.0);
                            let y = real.get_or_insert_with(|| self.terrain.grid.ground(x, z) + self.terrain.carpet_lift).to_owned() + r * fade;
                            direct_cap = Some(direct_cap.map_or(y, |c: f64| c.min(y)));
                            continue;
                        }
                        if let Some(d) = self.geoms.get(ei as usize).and_then(|g| self.datum_at_station(g, station)) {
                            let edge = if walk > 0.0 { self.o.sidewalk_surface_y(d, reach, e.half) } else { self.o.cross_section_y(d, half_reach, e.half) };
                            let over = (real.get_or_insert_with(|| self.terrain.grid.ground(x, z) + self.terrain.carpet_lift).to_owned() - edge - CUT_SLOPE * CUT_BAND_M).max(0.0);
                            let y = edge + CUT_SLOPE * (dist - reach - SNAP_PROBE_M).max(0.0) + over;
                            if fix {
                                cut_cap = Some(cut_cap.map_or(y, |c: f64| c.min(y)));
                            } else {
                                direct_cap = Some(direct_cap.map_or(y, |c: f64| c.min(y)));
                            }
                        }
                    }
                    continue;
                }
                let mut y = self.ground(px, pz) + self.o.road_lift + lift;
                // a stub raised or lowered to a structure (`joins`), a run moved to meet
                // a busier one's surface (`seams`): its drawn datum.
                if e.structure_ends.iter().any(Option::is_some) || !e.structure_ramps.is_empty() || self.geoms.get(ei as usize).is_some_and(|g| g.seamed) {
                    if let Some(d) = self.geoms.get(ei as usize).and_then(|g| self.datum_at_station(g, station)) {
                        y = y.min(d + lift);
                    }
                }
                direct_cap = Some(direct_cap.map_or(y, |c: f64| c.min(y)));
            }
        }
        if let Some(list) = self.node_cells.get(&k) {
            for &ni in list {
                let n = &self.plan.nodes[ni as usize];
                let hull = &self.node_hulls()[ni as usize];
                if hull.len() >= 3 {
                    // a junction's pad only (`NODE_CAP_MARGIN_M` past its outline), not the
                    // disc round it: that reached past the corner walks into the
                    // ground behind them, a trench behind every uphill corner.
                    if !inside_convex(hull, x, z, NODE_CAP_MARGIN_M) {
                        continue;
                    }
                } else {
                    let r = n.approaches.iter().map(|a| a.trim + a.half).fold(0.0, f64::max);
                    if ((x - n.position[0]).powi(2) + (z - n.position[1]).powi(2)).sqrt() > r + margin {
                        continue;
                    }
                }
                let (mut wsum, mut ysum) = (0.0, 0.0);
                for app in &n.approaches {
                    let f = crate::plan::approach_end_frame(&self.plan.entries, app);
                    let d2 = ((x - f.x).powi(2) + (z - f.z).powi(2)).max(0.25);
                    let w = 1.0 / d2;
                    wsum += w;
                    let d = self.geoms.get(app.entry).filter(|g| g.seamed).and_then(|g| self.datum_at_station(g, f.s)).unwrap_or(self.ground(f.x, f.z) + self.o.road_lift);
                    ysum += w * (d + lift);
                }
                if wsum > 0.0 {
                    let y = ysum / wsum - PAD_SAFETY_M;
                    direct_cap = Some(direct_cap.map_or(y, |c: f64| c.min(y)));
                }
            }
        }
        match (direct_cap, cut_cap) {
            (Some(d), Some(c)) if fix && c < d - 1.0 => Some(d),
            (Some(d), Some(c)) => Some(d.min(c)),
            (Some(d), None) => Some(d),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        }
    }



    /// Each junction's pad outline (`StreetWorld::node_hulls`).
    pub(crate) fn node_hulls(&self) -> &Vec<Vec<[f64; 2]>> {
        self.node_hulls.get_or_init(|| {
            self.plan
                .nodes
                .iter()
                .map(|n| {
                    if n.approaches.len() < 3 {
                        return vec![];
                    }
                    let mut pts = vec![];
                    for app in &n.approaches {
                        let f = crate::plan::approach_end_frame(&self.plan.entries, app);
                        pts.push(f.at(-app.half));
                        pts.push(f.at(app.half));
                    }
                    let h = crate::plan::convex_hull(pts);
                    if h.len() >= 3 { h } else { vec![] }
                })
                .collect()
        })
    }

    #[doc(hidden)]
    /// (diagnostic) what `fine_cap` reads at (x, z): (what, level).
    pub fn fine_cap_sources(&self, x: f64, z: f64) -> Vec<(String, f64)> {
        let mut out = vec![];
        let k = ((x / 32.0).floor() as i32, (z / 32.0).floor() as i32);
        let lift = if eo_data::one_ground::on() { -(self.o.gutter_depth + UNDER_PAVING_M) } else { self.terrain.carpet_lift - self.o.road_lift };
        if let Some(list) = self.road_cells.get(&k) {
            for &id in list {
                let (ei, a, b, _) = self.road_pieces[id as usize];
                let e = &self.plan.entries[ei as usize];
                let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                let len2 = dx * dx + dz * dz;
                if len2 < 1e-12 { continue; }
                let t = ((x - a[0]) * dx + (z - a[1]) * dz) / len2;
                if !(0.0..=1.0).contains(&t) { continue; }
                let (px, pz) = (a[0] + dx * t, a[1] + dz * t);
                let side = (x - px) * -dz + (z - pz) * dx;
                let reach = e.half + if side >= 0.0 { e.walks[0] } else { e.walks[1] };
                let d = ((x - px).powi(2) + (z - pz).powi(2)).sqrt();
                if d > reach { continue; }
                let seg = &self.city.segments[e.road];
                out.push((format!("run {ei} {} {} d {:.1} reach {:.1} (half {:.1} walks {:?})", seg.id, e.highway, d, reach, e.half, e.walks), self.ground(px, pz) + self.o.road_lift + lift));
            }
        }
        if let Some(list) = self.node_cells.get(&k) {
            for &ni in list {
                let n = &self.plan.nodes[ni as usize];
                let r = n.approaches.iter().map(|a| a.trim + a.half).fold(0.0, f64::max);
                let d = ((x - n.position[0]).powi(2) + (z - n.position[1]).powi(2)).sqrt();
                let hull = &self.node_hulls()[ni as usize];
                if if hull.len() >= 3 { !inside_convex(hull, x, z, NODE_CAP_MARGIN_M) } else { d > r } { continue; }
                out.push((format!("node {ni} r {r:.1} d {d:.1} approaches {}", n.approaches.len()), f64::NAN));
            }
        }
        out
    }

    /// The lowest street paving drawn over (x, z) (any walkable street
    /// triangle of the paving, `cached_mesh`; not the street ground) that
    /// stands on the ground (less than `CLEAR_M` over the street ground; the
    /// ground is drawn under a raised stub or ramp), if any.
    fn low_paving(&self, x: f64, z: f64) -> Option<f64> {
        self.low_paving_layer(x, z).map(|(p, _)| p)
    }

    /// `low_paving` with its layer. Under `--streetscape`, ignore buried `Layer::Verge`
    /// skirts so they never punch trenches or trace bogus `island_faces` lips in plazas.
    /// Under `--sidewalk-blend`, respect standards-backed `level_gap_m()` for grade-separated
    /// decks/tunnels and include live walkable `Layer::Verge` graded aprons so the 2 m
    /// ground-overlay lattice snaps flush to the apron's outer foot with zero overlap.
    fn low_paving_layer(&self, x: f64, z: f64) -> Option<(f64, Layer)> {
        let blend_here = self.blend_sidewalk_edges_for_tile(crate::tile_key(x, z));
        let sb_active = self.switchbacks_active();
        if !blend_here && !sb_active {
            let (p, l) = self
                .paved_layers(x, z)
                .into_iter()
                .filter(|&(_, l)| !self.uses_streetscape_for_tile(crate::tile_key(x, z)) || l != Layer::Verge)
                .reduce(|a, b| if b.0 < a.0 { b } else { a })?;
            return (p - self.street_ground(x, z) < CLEAR_M).then_some((p, l));
        }
        let sg = self.street_ground(x, z);
        let gap = if blend_here { level_gap_m() } else { CLEAR_M };
        let mut paved: Option<(f64, Layer)> = None;
        let mut verge: Option<f64> = None;
        for (p, l) in self.paved_layers(x, z) {
            if l == Layer::Ground || (p - sg).abs() >= gap {
                continue;
            }
            if l == Layer::Verge {
                // Keep live walkable graded aprons and elevated switchback teardrop terraces;
                // ignore deeply tucked verge skirts.
                if p >= sg - self.o.curb_face_height {
                    verge = Some(verge.map_or(p, |cur| cur.max(p)));
                }
            } else {
                paved = Some(match paved {
                    Some(cur) if cur.0 <= p => cur,
                    _ => (p, l),
                });
            }
        }
        paved.or_else(|| verge.map(|v| (v, Layer::Verge)))
    }

    /// The street ground of one street tile on its 2 m lattice (cached; the
    /// drawing, the collision and `overlay_height` all read it), None where
    /// the tile draws none.
    ///
    /// A lattice cannot hold the edge of the paving where it runs obliquely
    /// to it: a 2 m triangle from under a walk to the open ground behind it
    /// either reaches up through the walk or, held under it, digs a ditch
    /// behind the walk's retaining wall (a row of pits that shade as dark
    /// spots along every street on a slope). So the lattice is made to meet
    /// the paving's edge: a vertex under the paving is not drawn (nor any
    /// triangle on it), and a vertex next to one (along a triangle's edge)
    /// is moved along that edge onto the paving's edge (the nearest such
    /// crossing). Its height there is the ground just past the edge, where
    /// the street's retaining wall reads its top (`SNAP_PROBE_M`), a little
    /// under that top where the wall stands; where no wall stands, the
    /// paving's own edge (the bank's foot, the walk at grade), just under it.
    /// Every vertex is computed from the lattice round it to a fixed reach
    /// (the tiles' margins), so two tiles agree on their edge. Away from
    /// the paving, `street_ground`, eased down to the 8 m carpet round a
    /// building (`HOLD_FADE_M`).
    pub fn overlay_grid(&self, key: (i32, i32)) -> Option<Arc<OverlayGrid>> {
        if !self.o.pavement_repairs || !street_ground_on() || !self.tiles.contains_key(&key) {
            return None;
        }
        if let Some(g) = self.overlay_cache.get(key) {
            return g;
        }
        self.overlay_cache.insert(key, self.build_overlay_grid(key).map(Arc::new))
    }

    // Two ground vertices snapped to different edges can leave an inside
    // corner of the sidewalk exposed. Recover the actual corner from a
    // paving triangle touching a snapped endpoint. Never invent a height
    // or extend the ground outside the empty part of the lattice cell.
    fn snapped_walk_corner(
        &self,
        surfaces: &crate::SurfaceTile,
        tri: [[f64; 3]; 3],
        layers: [Option<Layer>; 3],
        empty_half: Option<[[f64; 3]; 3]>,
    ) -> Option<[f64; 3]> {
        let [a, b, c] = tri;
        // The exposed edge may span several sidewalk triangles. Prefer
        // the corner that closes the whole opening to an intermediate
        // vertex along the straight run.
        let mut best = None;
        let mut best_area = MIN_TRI_AREA2;
        for (p, layer) in [(a, layers[0]), (b, layers[1])] {
            if !matches!(layer, Some(Layer::Sidewalk | Layer::Verge)) {
                continue;
            }
            let col = ((p[0] - surfaces.origin[0]) / surfaces.cell).floor() as usize;
            let row = ((p[2] - surfaces.origin[1]) / surfaces.cell).floor() as usize;
            if row >= surfaces.n || col >= surfaces.n {
                continue;
            }
            for &id in &surfaces.grid[row * surfaces.n + col] {
                if Some(surfaces.layers[id as usize]) != layer {
                    continue;
                }
                let v = surfaces.tris[id as usize];
                let face = [0, 3, 6].map(|k| [v[k] as f64, v[k + 1] as f64, v[k + 2] as f64]);
                if !tri_height(&face, p[0], p[2]).is_some_and(|y| (p[1] - y).abs() <= EDGE_TUCK_M) {
                    continue;
                }
                for q in face {
                    let area = (b[2] - a[2]) * (q[0] - a[0]) - (b[0] - a[0]) * (q[2] - a[2]);
                    if area <= best_area
                        || (q[0] - c[0]).hypot(q[2] - c[2]) > FINE_STEP_M * std::f64::consts::SQRT_2
                        || (tri_height(&tri, q[0], q[2]).is_none()
                            && empty_half.as_ref().is_none_or(|half| tri_height(half, q[0], q[2]).is_none()))
                        || !surfaces.hits_at(q[0], q[2]).any(|(l, y)| l == Layer::Sidewalk && (y - q[1]).abs() <= EDGE_TUCK_M)
                        || self.buildings.contains(q[0], q[2])
                        || self.cut_floor(q[0], q[2]).is_some()
                    {
                        continue;
                    }
                    let mut open = false;
                    let pokes = GAP_SAMPLES.iter().any(|bc| {
                        let at = |k: usize| bc[0] * a[k] + bc[1] * b[k] + bc[2] * q[k];
                        match self.low_paving(at(0), at(2)) {
                            Some(y) => at(1) > y + 0.005,
                            None => {
                                open = true;
                                false
                            }
                        }
                    });
                    if open && !pokes {
                        best_area = area;
                        best = Some(q);
                    }
                }
            }
        }
        best
    }

    fn cuts_paving(&self, px: f64, py: f64, pz: f64) -> bool {
        let hs = self.paved_heights(px, pz);
        if hs.is_empty() {
            return false;
        }
        let p_hi = hs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let p_lo = hs.iter().copied().fold(f64::INFINITY, f64::min);
        py > p_hi + 0.01 || (p_hi - p_lo > 1.0 && py > p_lo + 0.05 && py < p_hi - 0.05)
    }

    // Use the same triangles as the height queries, once per surface tile.
    fn for_paving_faces(
        s: &super::SurfaceTile,
        bounds: ([f64; 2], [f64; 2]),
        mut visit: impl FnMut(Layer, [[f64; 2]; 3]),
    ) {
        use eo_streetscape::geom2d::{bbox, bboxes_overlap};
        let cell = |p: [f64; 2]| [0, 1].map(|i| ((p[i] - s.origin[i]) / s.cell).floor() as isize);
        let [x0, z0] = cell(bounds.0);
        let [x1, z1] = cell(bounds.1);
        if x0 < 0 || z0 < 0 || x1 >= s.n as isize || z1 >= s.n as isize {
            return;
        }
        let mut ids = Vec::new();
        for z in z0..=z1 {
            for x in x0..=x1 {
                ids.extend_from_slice(&s.grid[z as usize * s.n + x as usize]);
            }
        }
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let f = &s.tris[id as usize];
            let ring = [0, 3, 6].map(|k| [f[k] as f64, f[k + 2] as f64]);
            if bboxes_overlap(bounds, bbox(&ring), 0.) {
                visit(s.layers[id as usize], ring);
            }
        }
    }

    // A chord between two snapped corners can pass above the actual verge in
    // between. Subtract the paved footprint and keep just the open ground.
    fn close_verge_gap(&self, key: (i32, i32), tri: [[f64; 3]; 3], walk: bool, out: &mut Vec<[[f64; 3]; 3]>) {
        use eo_streetscape::geom2d::{bbox, poly_difference, triangulate_polygon};
        let ring = tri.map(|[x, _, z]| [x, z]);
        let bounds = bbox(&ring);
        // Clip against the walkable triangles used by the paving height queries.
        let s = self.surface_tile(key);
        // A clipped bank can extend outside its owning tile. Include the
        // sidewalk triangles of every tile touched by the corner.
        let mut clips = Vec::new();
        let mut clip_against = |s: &super::SurfaceTile| {
            Self::for_paving_faces(s, bounds, |_, ring| clips.push(ring.to_vec()));
        };
        clip_against(&s);
        if walk {
            let lo = crate::tile_key(bounds.0[0], bounds.0[1]);
            let hi = crate::tile_key(bounds.1[0], bounds.1[1]);
            for z in lo.1..=hi.1 {
                for x in lo.0..=hi.0 {
                    if (x, z) != key {
                        clip_against(&self.surface_tile((x, z)));
                    }
                }
            }
        }
        if clips.is_empty() {
            return;
        }
        let lift = |[x, z]: [f64; 2]| {
            if self.cut_floor(x, z).is_some() || self.shore_pressed(x, z) || self.buildings.contains(x, z) {
                return None;
            }
            let y = tri_height(&tri, x, z)?;
            // At the foot of a kerb both the kerb and the graded soil can share
            // an edge. Keep the lower soil contact without lifting the old plane.
            let mut h = self.low_paving(x, z).unwrap_or(y);
            let adj = crate::tile_key(x, z);
            let neighbour = (walk && adj != key).then(|| self.surface_tile(adj));
            let s = neighbour.as_ref().unwrap_or(&s);
            for (layer, surface) in s.hits_at(x, z) {
                if layer == Layer::Verge && (surface - y).abs() <= self.o.verge_max_drop {
                    h = h.min(surface);
                }
            }
            if (h - y).abs() > self.o.verge_max_drop {
                return None;
            }
            // A clipped footway corner ends on the walk itself if it is within a kerb rise.
            let join_walk = walk && h > y && h - y <= self.o.curb_face_height
                && s.hits_at(x, z).any(|(l, p)| l == Layer::Sidewalk && (h - p).abs() < EDGE_TUCK_M);
            let height = if join_walk { h } else { h.min(y) };
            (height.is_finite() && height >= self.carpet_y(x, z)).then_some([x, height, z])
        };
        for shape in poly_difference(&ring, &clips) {
            let (points, faces) = triangulate_polygon(&shape.outer, &shape.holes);
            for f in faces {
                let [Some(a), Some(b), Some(c)] = f.map(|i| lift(points[i])) else {
                    continue;
                };
                let area = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]);
                if area.abs() < MIN_TRI_AREA2 {
                    continue;
                }
                let span = a[1].max(b[1]).max(c[1]) - a[1].min(b[1]).min(c[1]);
                if self.o.underpass_bridge_fix && span > 1.5 {
                    continue;
                }
                let pokes = GAP_SAMPLES.iter().any(|bc| {
                    let at = |k: usize| bc[0] * a[k] + bc[1] * b[k] + bc[2] * c[k];
                    if self.o.underpass_bridge_fix && span > 0.6 && self.cuts_paving(at(0), at(1), at(2)) {
                        return true;
                    }
                    self.low_paving(at(0), at(2)).is_some_and(|p| at(1) > p + 0.005)
                });
                if !pokes {
                    out.push([a, b, c]);
                }
            }
        }
    }

    /// Where the junction meets a lower bank, close just the exposed side.
    /// Test both sides along the edge to leave driveways, cuts and open water alone.
    fn junction_faces(
        &self,
        [a, b, soil]: [[f64; 3]; 3],
        [ha, hb]: [f64; 2],
        faces: &mut Vec<([[f64; 3]; 4], [f64; 2])>,
    ) {
        let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
        let len = dx.hypot(dz);
        if len <= EDGE_TUCK_M {
            return;
        }
        let normal = [dz / len, -dx / len];
        let side = (soil[0] - a[0]) * normal[0] + (soil[2] - a[2]) * normal[1];
        let out = normal.map(|v| if side > 0.0 { v } else { -v });
        let [tx, tz] = out.map(|v| v * EDGE_TUCK_M);
        for f in [0.25, 0.5, 0.75] {
            let (x, z) = (a[0] + dx * f, a[2] + dz * f);
            let h = ha + f * (hb - ha);
            if self.low_paving(x + tx, z + tz).is_some()
                || !self.low_paving_layer(x - tx, z - tz)
                    .is_some_and(|(y, l)| l == Layer::Carriageway && (h - y).abs() < self.o.curb_face_height)
                || self.cut_floor(x, z).is_some()
                || self.buildings.contains(x, z)
                || self.shore_pressed(x, z)
            {
                return;
            }
        }
        // The top lies just inside the road. Each triangle can have a
        // different pitch. A single straight line between the two corners
        // can stand proud of the paving or leave daylight underneath.
        use eo_streetscape::geom2d::{bbox, intersect_segments};
        let [start, end] = [a, b].map(|p| [p[0] - tx, p[2] - tz]);
        let bounds = bbox(&[start, end]);
        let [lo, hi] = [bounds.0, bounds.1].map(|[x, z]| crate::tile_key(x, z));
        let mut cuts = Vec::new();
        for z in lo.1..=hi.1 {
            for x in lo.0..=hi.0 {
                Self::for_paving_faces(&self.surface_tile((x, z)), bounds, |layer, ring| {
                    if layer != Layer::Carriageway {
                        return;
                    }
                    for i in 0..3 {
                        if let Some((_, t, _)) = intersect_segments(start, end, ring[i], ring[(i + 1) % 3], 0.) {
                            cuts.push(t);
                        }
                    }
                });
            }
        }
        cuts.sort_unstable_by(f64::total_cmp);
        let plan = |t: f64| [start[0] + t * dx, start[1] + t * dz].map(|v| v as f32);
        // Adjacent triangles can share a cut. Keep the original ends and
        // split only where the stored mesh can represent two distinct edges.
        let foot_plan = |t: f64| [a[0] + t * dx, a[2] + t * dz].map(|v| v as f32);
        let same = |r, l| plan(r) == plan(l) || foot_plan(r) == foot_plan(l);
        cuts.retain(|&t| !same(0., t) && !same(1., t));
        cuts.dedup_by(|r, l| same(*r, *l));
        cuts.push(1.);
        let at = |t: f64| {
            let [x, z] = plan(t).map(f64::from);
            let edge = ha + t * (hb - ha);
            let foot = [0, 1, 2].map(|i| a[i] + t * (b[i] - a[i]));
            let height = self.carriageway_near(x, z, edge)
                .filter(|&h| (h - edge).abs() < self.o.curb_face_height && h > foot[1])
                .unwrap_or(edge);
            ([x, height, z], foot)
        };
        let mut previous = at(0.);
        for t in cuts {
            let next = at(t);
            faces.push(([previous.0, next.0, next.1, previous.1], out));
            previous = next;
        }
    }

    /// Clip a terminal bank triangle against the paving. Reuse its soil
    /// only if the original triangle was suppressed and a face closes it.
    fn close_junction_corner(
        &self,
        key: (i32, i32),
        tri: [[f64; 3]; 3],
        shown: bool,
        verge_tris: &mut Vec<[[f64; 3]; 3]>,
        verge_faces: &mut Vec<([[f64; 3]; 4], [f64; 2])>,
    ) {
        let mut soil = Vec::new();
        self.close_verge_gap(key, tri, true, &mut soil);
        let before = verge_faces.len();
        for piece in &soil {
            for k in 0..3 {
                self.junction_corner_edge([0, 1, 2].map(|r| piece[(k + r) % 3]), verge_faces);
            }
        }
        if !shown && verge_faces.len() > before {
            verge_tris.extend(soil);
        }
    }

    fn junction_corner_edge(
        &self,
        [a, b, c]: [[f64; 3]; 3],
        faces: &mut Vec<([[f64; 3]; 4], [f64; 2])>,
    ) {
        let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
        let len = dx.hypot(dz);
        if len <= EDGE_TUCK_M {
            return;
        }
        let side = (c[0] - a[0]) * dz - (c[2] - a[2]) * dx;
        let offset = side.signum() * EDGE_TUCK_M / len;
        let top = |[x, y, z]: [f64; 3]| {
            self.carriageway_near(x - dz * offset, z + dx * offset, y)
                .filter(|&h| h > y && h - y <= self.o.verge_max_drop)
        };
        // A clipped line can span the road and its kerb. End
        // the face at the last road point the mesh can store.
        let trim = |mut p: [f64; 3], mut q: [f64; 3]| {
            for _ in 0..f64::MANTISSA_DIGITS {
                if [0, 2].iter().all(|&k| p[k] as f32 == q[k] as f32) {
                    break;
                }
                let mid = [0, 1, 2].map(|k| 0.5 * (p[k] + q[k]));
                if top(mid).is_some() {
                    p = mid;
                } else {
                    q = mid;
                }
            }
            p
        };
        let on_kerb = |[x, _, z]: [f64; 3]| {
            matches!(self.low_paving_layer(x - dz * offset, z + dx * offset),
                Some((_, Layer::CurbTop | Layer::Sidewalk)))
        };
        let (a, b) = match (top(a), top(b)) {
            (Some(_), Some(_)) => (a, b),
            (Some(_), None) if on_kerb(b) => (a, trim(a, b)),
            (None, Some(_)) if on_kerb(a) => (trim(b, a), b),
            _ => return,
        };
        if let (Some(ha), Some(hb)) = (top(a), top(b)) {
            self.junction_faces([a, b, c], [ha, hb], faces);
        }
    }

    fn build_overlay_grid(&self, key: (i32, i32)) -> Option<OverlayGrid> {
        let tm = crate::STREET_TILE_M;
        let n = (tm / FINE_STEP_M).round() as i64;
        let side = (n + 1) as usize;
        let (i0, j0) = ((key.0 as f64 * tm / FINE_STEP_M).round() as i64, (key.1 as f64 * tm / FINE_STEP_M).round() as i64);
        // margins (lattice rings past the tile): the vertices one ring (the
        // normals' triangles); the paving one more (a vertex's star); the
        // buildings HOLD_STEPS more than the vertices.
        const R: i64 = 1;
        let ge = side + 2 * R as usize;
        let pe_r = R + 1;
        let pe = side + 2 * pe_r as usize;
        let be_r = R + HOLD_STEPS;
        let be = side + 2 * be_r as usize;
        let at = |i: i64, j: i64| (i as f64 * FINE_STEP_M, j as f64 * FINE_STEP_M);
        // the paving under the lattice, out to the islands' window
        let islands_on = street_islands();
        let blend = self.blend_sidewalk_edges_for_tile(key);
        let wr = if islands_on || blend { R + ISLAND_WINDOW } else { pe_r };
        let we = side + 2 * wr as usize;
        let mut wmin = vec![f64::INFINITY; we * we];
        let mut wroad = vec![false; we * we];
        let mut wlayer: Vec<Option<Layer>> = if blend { vec![None; we * we] } else { vec![] };
        let mut wbld: Vec<bool> = if blend { vec![false; we * we] } else { vec![] };
        for j in 0..we {
            for i in 0..we {
                let (x, z) = at(i0 + i as i64 - wr, j0 + j as i64 - wr);
                if let Some((p, l)) = self.low_paving_layer(x, z) {
                    wmin[j * we + i] = p;
                    wroad[j * we + i] = l == Layer::Carriageway;
                    if blend {
                        wlayer[j * we + i] = Some(l);
                    }
                }
                if blend {
                    wbld[j * we + i] = self.buildings.contains(x, z);
                }
            }
        }
        // a lone vertex on a sliver of paving (a kerb corner's tip, a pad's
        // point) is not under it: its six triangles left undrawn were a hole
        // four metres across round a few centimetres of paving
        let wi = we as i64;
        let lone: Vec<usize> = (0..we * we)
            .filter(|&k| {
                let (ki, kj) = ((k % we) as i64, (k / we) as i64);
                wmin[k].is_finite()
                    && STAR.iter().all(|&(di, dj)| {
                        let (a, b) = (ki + di, kj + dj);
                        a >= 0 && b >= 0 && a < wi && b < wi && !wmin[b as usize * we + a as usize].is_finite()
                    })
            })
            .collect();
        for k in lone {
            let (x, z) = at(i0 + (k % we) as i64 - wr, j0 + (k / we) as i64 - wr);
            let h = SLIVER_PROBE_M;
            let covered = [(h, 0.0), (-h, 0.0), (0.0, h), (0.0, -h)].iter().filter(|(dx, dz)| self.low_paving(x + dx, z + dz).is_some()).count();
            if covered < 2 {
                wmin[k] = f64::INFINITY;
                wroad[k] = false;
                if blend {
                    wlayer[k] = None;
                }
            }
        }
        let mut pmin = vec![f64::INFINITY; pe * pe];
        let wo = (wr - pe_r) as usize;
        for j in 0..pe {
            for i in 0..pe {
                pmin[j * pe + i] = wmin[(j + wo) * we + i + wo];
            }
        }
        // the islands: open ground the road's paving encloses, small (each a
        // plane through the paving round it, raised one kerb face)
        let mut island: Vec<Option<usize>> = vec![None; we * we];
        // (centre x, z, y, gradient x, z, the lift over that plane)
        let mut planes: Vec<[f64; 6]> = vec![];
        let mut island_kerbed: Vec<bool> = vec![];
        if islands_on {
            let mut seen = vec![false; we * we];
            for start in 0..we * we {
                if seen[start] || wmin[start].is_finite() {
                    continue;
                }
                let (mut members, mut queue) = (vec![start], vec![start]);
                seen[start] = true;
                let mut border = false;
                while let Some(k) = queue.pop() {
                    let (ki, kj) = ((k % we) as i64, (k / we) as i64);
                    for (di, dj) in STAR {
                        let (a, b) = (ki + di, kj + dj);
                        if a < 0 || b < 0 || a >= wi || b >= wi {
                            border = true;
                            continue;
                        }
                        let q = b as usize * we + a as usize;
                        if !seen[q] && !wmin[q].is_finite() {
                            seen[q] = true;
                            members.push(q);
                            queue.push(q);
                        }
                    }
                }
                // (the whole component is drained first, so no part of a large one is taken for an island)
                if members.len() > ((ISLAND_MAX_STEPS + 1) * (ISLAND_MAX_STEPS + 1)) as usize {
                    continue;
                }
                if border || members.len() < 3 {
                    continue;
                }
                let (mut i_lo, mut i_hi, mut j_lo, mut j_hi) = (i64::MAX, i64::MIN, i64::MAX, i64::MIN);
                for &k in &members {
                    let (ki, kj) = ((k % we) as i64, (k / we) as i64);
                    i_lo = i_lo.min(ki);
                    i_hi = i_hi.max(ki);
                    j_lo = j_lo.min(kj);
                    j_hi = j_hi.max(kj);
                }
                if i_hi - i_lo > ISLAND_MAX_STEPS || j_hi - j_lo > ISLAND_MAX_STEPS {
                    continue;
                }
                // Never turn a viaduct/tunnel-portal slot bordering a terrain cut into a
                // raised grassy `street_islands` mound sloping up into bridge parapets!
                let touches_cut = members.iter().any(|&k| {
                    let (ki, kj) = ((k % we) as i64, (k / we) as i64);
                    let (x, z) = at(i0 + ki - wr, j0 + kj - wr);
                    self.cut_floor(x, z).is_some()
                        || [(-4.0, 0.0), (4.0, 0.0), (0.0, -4.0), (0.0, 4.0)]
                            .iter()
                            .any(|&(dx, dz)| self.cut_floor(x + dx, z + dz).is_some())
                });
                if touches_cut {
                    continue;
                }
                // the paving round it: the road's at least ISLAND_ROAD_SHARE; its plane
                let (mut edge, mut road) = (0usize, 0usize);
                let mut pts: Vec<[f64; 3]> = vec![];
                for &k in &members {
                    let (ki, kj) = ((k % we) as i64, (k / we) as i64);
                    let mut on_edge = false;
                    let mut by_road = false;
                    for (di, dj) in STAR {
                        let q = (kj + dj) as usize * we + (ki + di) as usize;
                        if wmin[q].is_finite() {
                            on_edge = true;
                            by_road |= wroad[q];
                            let (x, z) = at(i0 + ki + di - wr, j0 + kj + dj - wr);
                            pts.push([x, z, wmin[q]]);
                        }
                    }
                    edge += on_edge as usize;
                    road += by_road as usize;
                }
                if edge < 3 {
                    continue;
                }
                // the road round most of it: a kerbed island, one kerb face proud;
                // else (a gore between two walks at an acute corner, a strip between
                // a walk and a slip lane) a small one is filled flush with the paving
                // round it: held under the walks' level it was a pit between them.
                let kerbed = (road as f64) >= ISLAND_ROAD_SHARE * edge as f64;
                if !kerbed && (i_hi - i_lo > FLUSH_ISLAND_MAX_STEPS || j_hi - j_lo > FLUSH_ISLAND_MAX_STEPS) {
                    continue;
                }
                let nf = pts.len() as f64;
                let (mx, mz, my) = (pts.iter().map(|p| p[0]).sum::<f64>() / nf, pts.iter().map(|p| p[1]).sum::<f64>() / nf, pts.iter().map(|p| p[2]).sum::<f64>() / nf);
                let (mut sxx, mut sxz, mut szz, mut sxy, mut szy) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for p in &pts {
                    let (dx, dz, dy) = (p[0] - mx, p[1] - mz, p[2] - my);
                    sxx += dx * dx;
                    sxz += dx * dz;
                    szz += dz * dz;
                    sxy += dx * dy;
                    szy += dz * dy;
                }
                let det = sxx * szz - sxz * sxz;
                let (gx, gz) = if det.abs() > 1e-6 { ((sxy * szz - szy * sxz) / det, (szy * sxx - sxy * sxz) / det) } else { (0.0, 0.0) };
                let id = planes.len();
                let lift = if kerbed {
                    self.o.curb_face_height
                } else if blend {
                    0.0
                } else {
                    -EDGE_TUCK_M
                };
                planes.push([mx, mz, my, gx, gz, lift]);
                island_kerbed.push(kerbed);
                for &k in &members {
                    island[k] = Some(id);
                }
            }
        }
        let island_y = |id: usize, x: f64, z: f64| {
            let p = planes[id];
            p[2] + p[3] * (x - p[0]) + p[4] * (z - p[1]) + p[5]
        };
        // each island traced from the paving's own edge where it can be (a
        // simple outline): its lattice triangles are not drawn, and the tile
        // holding the outline's first lattice member draws it
        let mut traced = vec![false; planes.len()];
        let (mut island_tris, mut island_faces) = (vec![], vec![]);
        for id in 0..planes.len() {
            let members: Vec<usize> = (0..we * we).filter(|&k| island[k] == Some(id)).collect();
            // (only an island on this tile's own lattice, its ring included, concerns it)
            let lo = (wr - R) as usize;
            if !members.iter().any(|&k| (lo..lo + ge).contains(&(k % we)) && (lo..lo + ge).contains(&(k / we))) {
                continue;
            }
            let pts: Vec<[f64; 2]> = members.iter().map(|&k| { let (x, z) = at(i0 + (k % we) as i64 - wr, j0 + (k / we) as i64 - wr); [x, z] }).collect();
            let Some(outline) = self.island_outline(&pts) else { continue };
            let tris = triangulate(&outline);
            if tris.len() + 2 != outline.len() {
                continue;
            }
            traced[id] = true;
            // the owner: the tile holding the island's lowest lattice index (the same in every tile)
            let first = members.iter().map(|&k| (j0 + (k / we) as i64 - wr, i0 + (k % we) as i64 - wr)).min().unwrap();
            let owner = crate::tile_key(first.1 as f64 * FINE_STEP_M, first.0 as f64 * FINE_STEP_M);
            if owner != key {
                continue;
            }
            let y = |p: [f64; 2]| island_y(id, p[0], p[1]);
            for t in tris {
                island_tris.push(t.map(|p| [p[0], y(p), p[1]]));
            }
            let n = outline.len();
            // Under `--sidewalk-blend`, only genuinely kerbed road islands emit vertical
            // `Layer::CurbFace` walls; flush open-ground patches bordered by sidewalks/aprons stay flush.
            if !blend || island_kerbed[id] {
                for a in 0..n {
                    let (p, q) = (outline[a], outline[(a + 1) % n]);
                    // (counter-clockwise in x, z: outward is the edge turned clockwise)
                    let (ex, ez) = (q[0] - p[0], q[1] - p[1]);
                    let l = (ex * ex + ez * ez).sqrt().max(1e-9);
                    let out = [ez / l, -ex / l];
                    let foot = |r: [f64; 2]| {
                        let o = [r[0] + out[0] * 0.15, r[1] + out[1] * 0.15];
                        self.low_paving(o[0], o[1]).unwrap_or(y(r) - self.o.curb_face_height).min(y(r)) - UNDER_PAVING_M
                    };
                    island_faces.push(([[p[0], y(p), p[1]], [q[0], y(q), q[1]], [q[0], foot(q), q[1]], [p[0], foot(p), p[1]]], out));
                }
            }
        }
        let mut bld = vec![false; be * be];
        for j in 0..be {
            for i in 0..be {
                let (x, z) = at(i0 + i as i64 - be_r, j0 + j as i64 - be_r);
                bld[j * be + i] = self.buildings.contains(x, z);
            }
        }
        let rise = self.o.curb_face_height;
        // (`--sidewalk-blend`) Raise and stitch open ground in inter-sidewalk plazas, transit
        // plazas, building setbacks, and un-verged sidewalk margins flush to the surrounding
        // grade-level sidewalks (eliminating the ~0.49 m sunken bare-ground pit while preserving
        // wide open parks, hillside retaining walls > verge_max_drop, cuts, and shorelines).
        // Computed purely from the symmetric `we x we` halo (`plaza_span < ISLAND_WINDOW * 2 m`),
        // so neighboring tiles produce bit-identical elevations along shared tile borders.
        let mut stitch_y: Vec<f64> = if blend { vec![f64::NAN; ge * ge] } else { vec![] };
        let mut plaza_stitch_g: Vec<bool> = if blend { vec![false; ge * ge] } else { vec![] };
        if blend {
            #[derive(Clone, Copy)]
            enum RayHit {
                Open,
                Walk { dist: f64, y: f64 },
                Building { dist: f64 },
                Road { dist: f64, y: f64 },
                Blocked,
            }
            const DIRS8: [(i64, i64); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
            let lift_gap = (self.o.footway_lift - self.o.open_ground_lift).max(rise);
            let fade_tan = self.o.ramp_running_slope_max.max(1e-3);
            let park_fade = (lift_gap / fade_tan).max(self.o.verge_reach);
            let plaza_span = (ISLAND_WINDOW as f64 - 1.0) * FINE_STEP_M;
            let smoothstep = |t: f64| {
                let u = t.clamp(0.0, 1.0);
                u * u * (3.0 - 2.0 * u)
            };
            let w_off = (wr - R) as i64;
            for j in 0..ge {
                for i in 0..ge {
                    let k = j * ge + i;
                    let (wx, wz) = (i as i64 + w_off, j as i64 + w_off);
                    let wk = wz as usize * we + wx as usize;
                    if wmin[wk].is_finite() || wbld[wk] || island[wk].is_some() {
                        continue;
                    }
                    let (x, z) = at(i0 + i as i64 - R, j0 + j as i64 - R);
                    if self.cut_floor(x, z).is_some() || self.shore_pressed(x, z) {
                        continue;
                    }
                    let y_raw = self.street_ground(x, z);
                    let mut hits = [RayHit::Open; 8];
                    let mut walk_wsum = 0.0_f64;
                    let mut walk_ysum = 0.0_f64;
                    let mut min_walk_d = f64::INFINITY;
                    let mut road_cap = f64::INFINITY;
                    for (di_idx, &(dx, dz)) in DIRS8.iter().enumerate() {
                        let step_m = FINE_STEP_M * ((dx * dx + dz * dz) as f64).sqrt();
                        let max_s = (plaza_span / step_m).floor() as i64;
                        let mut hit = RayHit::Open;
                        for s in 1..=max_s {
                            let (cx, cz) = (wx + dx * s, wz + dz * s);
                            if cx < 0 || cz < 0 || cx >= wi || cz >= wi {
                                break;
                            }
                            let ck = cz as usize * we + cx as usize;
                            let dist = s as f64 * step_m;
                            if wbld[ck] {
                                hit = RayHit::Building { dist };
                                break;
                            }
                            if wmin[ck].is_finite() {
                                let (px, pz) = at(i0 + cx - wr, j0 + cz - wr);
                                match wlayer[ck] {
                                    Some(Layer::Sidewalk | Layer::Ramp | Layer::CurbTop) => {
                                        let sg_c = self.street_ground(px, pz);
                                        let drop_c = wmin[ck] - sg_c;
                                        if drop_c > 0.0
                                            && drop_c <= self.o.verge_max_drop
                                            && self.cut_floor(px, pz).is_none()
                                            && !self.shore_pressed(px, pz)
                                        {
                                            hit = RayHit::Walk { dist, y: wmin[ck] };
                                        } else {
                                            hit = RayHit::Blocked;
                                        }
                                    }
                                    Some(Layer::Carriageway) => {
                                        hit = RayHit::Road { dist, y: wmin[ck] };
                                    }
                                    Some(Layer::Verge) => {
                                        hit = RayHit::Blocked;
                                    }
                                    _ => {
                                        hit = RayHit::Blocked;
                                    }
                                }
                                break;
                            }
                        }
                        hits[di_idx] = hit;
                        match hit {
                            RayHit::Walk { dist, y } => {
                                let w = 1.0 / (dist + 0.5);
                                walk_wsum += w;
                                walk_ysum += w * y;
                                min_walk_d = min_walk_d.min(dist);
                            }
                            RayHit::Road { dist, y } => {
                                road_cap = road_cap.min(y + dist * self.o.verge_grade_tan);
                            }
                            _ => {}
                        }
                    }
                    if walk_wsum <= 0.0 {
                        continue;
                    }
                    let y_walk = walk_ysum / walk_wsum;
                    let delta = y_walk - y_raw;
                    if delta < -self.o.curb_face_height || delta > self.o.verge_max_drop {
                        continue;
                    }
                    // Opposing-ray plaza/setback weight: full stitch where flanked by sidewalks
                    // or sidewalk+building within 75% of `plaza_span`, fading smoothly to 0 at
                    // `plaza_span` so plaza mouths transition seamlessly into wide parks.
                    // Also handle tight L-corner plazas (90° apart) where both sidewalk/building
                    // legs lie within `1.5 * park_fade`.
                    let mut w_plaza = 0.0_f64;
                    let fade_lo = plaza_span * 0.75;
                    let corner_lim = park_fade * 1.5;
                    for a_idx in 0..8 {
                        let RayHit::Walk { dist: da, .. } = hits[a_idx] else { continue };
                        for off_d in [3usize, 4, 5] {
                            let b_idx = (a_idx + off_d) % 8;
                            let db = match hits[b_idx] {
                                RayHit::Walk { dist, .. } | RayHit::Building { dist } => dist,
                                _ => continue,
                            };
                            let span = da + db;
                            if span <= plaza_span {
                                let pair_w = if span <= fade_lo {
                                    1.0
                                } else {
                                    smoothstep(1.0 - (span - fade_lo) / (plaza_span - fade_lo).max(1e-3))
                                };
                                w_plaza = w_plaza.max(pair_w);
                            }
                        }
                        if da <= corner_lim {
                            for off_d in [2usize, 6] {
                                let b_idx = (a_idx + off_d) % 8;
                                let db = match hits[b_idx] {
                                    RayHit::Walk { dist, .. } | RayHit::Building { dist } => dist,
                                    _ => continue,
                                };
                                if db <= corner_lim {
                                    let dmax = da.max(db);
                                    let cw = if dmax <= corner_lim * 0.65 {
                                        1.0
                                    } else {
                                        smoothstep(1.0 - (dmax - corner_lim * 0.65) / (corner_lim * 0.35).max(1e-3))
                                    };
                                    w_plaza = w_plaza.max(cw);
                                }
                            }
                        }
                    }
                    // Smooth edge fade outside any un-verged grade-level sidewalk so no 0.49 m
                    // cliff can ever appear at a sidewalk outer edge.
                    let w_edge = if min_walk_d < park_fade {
                        smoothstep(1.0 - min_walk_d / park_fade)
                    } else {
                        0.0
                    };
                    let w = w_plaza.max(w_edge);
                    if w > 1e-4 {
                        if delta > 0.0 {
                            let y_s = (y_raw + w * delta).min(y_walk).min(road_cap);
                            if y_s > y_raw + 1e-4 {
                                stitch_y[k] = y_s;
                                if w_plaza >= 0.35 {
                                    plaza_stitch_g[k] = true;
                                }
                            }
                        } else if w_plaza >= 0.35 && y_raw <= road_cap + 1e-4 {
                            // Already flush with the surrounding sidewalk/building plaza (e.g. a
                            // corner doorway alcove on a hillside where terrain meets the walk
                            // without needing lift): keep raw elevation and shade as urban plaza.
                            plaza_stitch_g[k] = true;
                        }
                    }
                }
            }
            // One-ring interior facade support: for building-interior vertices directly adjacent
            // to a stitched exterior plaza vertex, hold them just under the plaza level instead of
            // digging down 0.49 m to `carpet_y` right across the exterior facade wall (still 5 cm
            // below the building's floor slab so ground never pokes inside doorways).
            let ext_stitch = stitch_y.clone();
            let ext_plaza = plaza_stitch_g.clone();
            for j in 0..ge {
                for i in 0..ge {
                    let k = j * ge + i;
                    let (wx, wz) = (i as i64 + w_off, j as i64 + w_off);
                    let wk = wz as usize * we + wx as usize;
                    if !wbld[wk] || wmin[wk].is_finite() {
                        continue;
                    }
                    let mut sum = 0.0_f64;
                    let mut cnt = 0usize;
                    let mut adj_plaza = false;
                    for (di, dj) in STAR {
                        let (ni, nj) = (i as i64 + di, j as i64 + dj);
                        if ni >= 0 && nj >= 0 && ni < ge as i64 && nj < ge as i64 {
                            let nk = nj as usize * ge + ni as usize;
                            let sy = ext_stitch[nk];
                            if sy.is_finite() {
                                sum += sy;
                                cnt += 1;
                            }
                            adj_plaza |= ext_plaza[nk];
                        }
                    }
                    if cnt > 0 {
                        stitch_y[k] = sum / cnt as f64 - UNDER_PAVING_M;
                    }
                    if adj_plaza {
                        plaza_stitch_g[k] = true;
                    }
                }
            }
        }
        // each vertex: under the paving, snapped to its edge, or free
        let mut pos = vec![[0.0f64; 3]; ge * ge];
        let mut under = vec![false; ge * ge];
        let mut was_under = vec![false; ge * ge];
        // the vertices standing on the open survey itself (not held by a
        // street, a building or the paving's edge): shaded as the terrain is
        let mut natural = vec![false; ge * ge];
        // a free vertex snapped onto a paving's edge: that paving's height there (NaN elsewhere)
        let mut edge_ph = vec![f64::NAN; ge * ge];
        // (`--sidewalk-blend`) layer of the paving edge this vertex snapped onto
        let mut edge_layer: Vec<Option<Layer>> = vec![None; ge * ge];
        // an island's edge vertex: the paving's level at it
        let mut kerb_at = vec![f64::NAN; ge * ge];
        // a traced island's lattice vertex (its triangles are not drawn)
        let mut in_traced = vec![false; ge * ge];
        let hold_at = |i: usize, j: usize, px: f64, pz: f64, y: f64| -> f64 {
            let (bi, bj) = (i as i64 + HOLD_STEPS, j as i64 + HOLD_STEPS);
            let d = building_distance(|dx, dz| bld[((bj + dz) as usize) * be + (bi + dx) as usize]);
            if d.is_finite() || self.buildings.contains(px, pz) {
                let c = self.hold_floor(px, pz);
                if y > c {
                    let w = if self.buildings.contains(px, pz) { 0.0 } else { hold_weight(d) };
                    return c + w * (y - c);
                }
            }
            y
        };
        for j in 0..ge {
            for i in 0..ge {
                let k = j * ge + i;
                let isl = island[(j + (wr - R) as usize) * we + i + (wr - R) as usize];
                in_traced[k] = isl.is_some_and(|id| traced[id]);
                let (li, lj) = (i0 + i as i64 - R, j0 + j as i64 - R);
                let (x, z) = at(li, lj);
                let pk = |di: i64, dj: i64| ((j as i64 + dj + (pe_r - R)) as usize) * pe + (i as i64 + di + (pe_r - R)) as usize;
                if pmin[pk(0, 0)].is_finite() {
                    // a vertex under one paving whose neighbour along the star is
                    // under another at another level, with open ground between
                    // (a sliver narrower than the lattice between a junction's pad
                    // and a run, two runs of a cluster): moved onto its paving's edge
                    // facing the sliver, at that edge, so the sliver's triangles
                    // span it from edge to edge (held under both, they could not
                    // reach the step between them and the 8 m carpet showed, a pit).
                    let here = pmin[pk(0, 0)];
                    let mut best: Option<(f64, [f64; 3])> = None;
                    for (di, dj) in STAR {
                        let q = pmin[pk(di, dj)];
                        if !q.is_finite() || (q - here).abs() < SLIVER_STEP_M {
                            continue;
                        }
                        let (nx, nz) = at(li + di, lj + dj);
                        if !self.paved_heights((x + nx) / 2.0, (z + nz) / 2.0).is_empty() {
                            continue;
                        }
                        let (mut lo, mut hi, mut ph) = (0.0f64, 0.5f64, here);
                        for _ in 0..SNAP_ITERATIONS {
                            let t = 0.5 * (lo + hi);
                            match self.low_paving(x + (nx - x) * t, z + (nz - z) * t) {
                                Some(p) if (p - here).abs() < SLIVER_STEP_M => {
                                    lo = t;
                                    ph = p;
                                }
                                _ => hi = t,
                            }
                        }
                        if best.is_none_or(|(bt, _)| lo < bt) {
                            let (px, pz) = (x + (nx - x) * lo, z + (nz - z) * lo);
                            let y = hold_at(i, j, px, pz, ph - EDGE_TUCK_M);
                            best = Some((lo, [px, y, pz]));
                        }
                    }
                    if let Some((_, p)) = best {
                        pos[k] = p;
                        was_under[k] = true;
                        continue;
                    }
                    under[k] = true;
                    pos[k] = [x, here - UNDER_PAVING_M, z];
                    continue;
                }
                let sy_k = if blend { stitch_y[k] } else { f64::NAN };
                let (bi, bj) = (i as i64 + HOLD_STEPS, j as i64 + HOLD_STEPS);
                let d = building_distance(|dx, dz| bld[((bj + dz) as usize) * be + (bi + dx) as usize]);
                let held = |px: f64, pz: f64, y: f64| -> f64 {
                    if d.is_finite() {
                        let c = self.hold_floor(px, pz);
                        let floor_cap = if sy_k.is_finite() { c.max(sy_k) } else { c };
                        if y > floor_cap {
                            return floor_cap + hold_weight(d) * (y - floor_cap);
                        }
                    }
                    y
                };
                // the nearest crossing of the paving's edge along the vertex's star:
                // (sort metric, lo share, hi share, paving height, paving layer, edge direction)
                let snap_iters = if blend { BLEND_SNAP_ITERATIONS } else { SNAP_ITERATIONS };
                let mut best: Option<(f64, f64, f64, f64, Layer, [f64; 2])> = None;
                for (di, dj) in STAR {
                    let q = pmin[pk(di, dj)];
                    if !q.is_finite() {
                        continue;
                    }
                    let (nx, nz) = at(li + di, lj + dj);
                    let (mut lo, mut hi, mut ph, mut pl) = (0.0f64, 1.0f64, q, Layer::Carriageway);
                    if blend {
                        if let Some((p_end, l_end)) = self.low_paving_layer(nx, nz) {
                            ph = p_end;
                            pl = l_end;
                        }
                    }
                    for _ in 0..snap_iters {
                        let t = 0.5 * (lo + hi);
                        if blend {
                            match self.low_paving_layer(x + (nx - x) * t, z + (nz - z) * t) {
                                Some((p, l)) => {
                                    hi = t;
                                    ph = p;
                                    pl = l;
                                }
                                None => lo = t,
                            }
                        } else {
                            match self.low_paving(x + (nx - x) * t, z + (nz - z) * t) {
                                Some(p) => {
                                    hi = t;
                                    ph = p;
                                }
                                None => lo = t,
                            }
                        }
                    }
                    let dir = [nx - x, nz - z];
                    let metric = if blend { lo * dir[0].hypot(dir[1]) } else { lo };
                    if best.is_none_or(|b| metric < b.0) {
                        best = Some((metric, lo, hi, ph, pl, dir));
                    }
                }
                pos[k] = match best {
                    None => {
                        let y_raw = self.street_ground(x, z);
                        let y = if sy_k.is_finite() { y_raw.max(sy_k) } else { y_raw };
                        let real = self.terrain.grid.ground(x, z) + self.terrain.carpet_lift;
                        natural[k] = !d.is_finite() && !sy_k.is_finite() && (y - real).abs() < 0.01;
                        [x, held(x, z, y), z]
                    }
                    Some((_, t, t_hi, ph, pl, dir)) => {
                        edge_ph[k] = ph;
                        edge_layer[k] = Some(pl);
                        if isl.is_some_and(|id| !traced[id] && (!blend || island_kerbed[id])) {
                            kerb_at[k] = ph;
                        }
                        if blend && pl == Layer::Verge {
                            // Snap directly onto the graded apron's outer foot (0 mm crack,
                            // 0 mm vertical lip, 0 overlap with the apron!).
                            let (px, pz) = (x + dir[0] * t_hi, z + dir[1] * t_hi);
                            [px, ph, pz]
                        } else {
                            let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
                            let (px, pz) = (x + dir[0] * t, z + dir[1] * t);
                            let back = SNAP_PROBE_M.min(t * len) / len;
                            let (qx, qz) = (px - dir[0] * back, pz - dir[1] * back);
                            let g_raw = held(qx, qz, self.street_ground(qx, qz));
                            let g = if sy_k.is_finite() { g_raw.max(sy_k) } else { g_raw };
                            if blend
                                && sy_k.is_finite()
                                && matches!(pl, Layer::Sidewalk | Layer::Ramp | Layer::CurbTop)
                                && g_raw - ph <= rise
                                && ph - g_raw <= self.o.verge_max_drop
                            {
                                // Plaza / setback / un-verged grade-level sidewalk: attach flush
                                // directly onto the sidewalk's outer edge (0 mm gap, 3 mm tuck).
                                let (sx, sz) = (x + dir[0] * t_hi, z + dir[1] * t_hi);
                                [sx, ph - 0.003, sz]
                            } else {
                                let y = if g - ph > rise {
                                    g - UNDER_PAVING_M
                                } else if blend && ph - g > rise {
                                    g
                                } else {
                                    g.min(ph) - EDGE_TUCK_M
                                };
                                [px, y, pz]
                            }
                        }
                    }
                };
                if let Some(id) = isl {
                    pos[k][1] = island_y(id, pos[k][0], pos[k][2]);
                    natural[k] = false;
                }
            }
        }
        // a vertex under one paving next to a free vertex snapped onto another
        // paving's edge at another level, open ground between (a sliver narrower
        // than the lattice: its one free row snaps to its nearer edge and leaves
        // the other bare): moved onto its own paving's edge toward it, so the
        // sliver's triangles span it from edge to edge.
        let snapped_under: Vec<(usize, [f64; 3])> = (0..ge * ge)
            .filter(|&k| under[k])
            .filter_map(|k| {
                let (i, j) = ((k % ge) as i64, (k / ge) as i64);
                let (li, lj) = (i0 + i - R, j0 + j - R);
                let (x, z) = at(li, lj);
                let here = pos[k][1] + UNDER_PAVING_M;
                let mut best: Option<(f64, [f64; 3])> = None;
                for (di, dj) in STAR {
                    let (ni, nj) = (i + di, j + dj);
                    if ni < 0 || nj < 0 || ni >= ge as i64 || nj >= ge as i64 {
                        continue;
                    }
                    let n = nj as usize * ge + ni as usize;
                    if under[n] || !edge_ph[n].is_finite() || (edge_ph[n] - here).abs() < SLIVER_STEP_M {
                        continue;
                    }
                    let (nx, nz) = at(li + di, lj + dj);
                    if !self.paved_heights((x + nx) / 2.0, (z + nz) / 2.0).is_empty() {
                        continue;
                    }
                    let (mut lo, mut hi, mut ph) = (0.0f64, 0.5f64, here);
                    for _ in 0..SNAP_ITERATIONS {
                        let t = 0.5 * (lo + hi);
                        match self.low_paving(x + (nx - x) * t, z + (nz - z) * t) {
                            Some(p) if (p - here).abs() < SLIVER_STEP_M => {
                                lo = t;
                                ph = p;
                            }
                            _ => hi = t,
                        }
                    }
                    if best.is_none_or(|(bt, _)| lo < bt) {
                        let (px, pz) = (x + (nx - x) * lo, z + (nz - z) * lo);
                        // Respect building ground hold: an elevated frontage
                        // slab inside a building is already closed by a vertical
                        // CurbFace retaining wall, so the ground outside it must
                        // stay down at the carpet instead of draping a floating
                        // sloped flap out of the building wall/pier.
                        let y = hold_at(i as usize, j as usize, px, pz, ph - EDGE_TUCK_M);
                        best = Some((lo, [px, y, pz]));
                    }
                }
                best.map(|(_, p)| (k, p))
            })
            .collect();
        for (k, p) in snapped_under {
            under[k] = false;
            was_under[k] = true;
            pos[k] = p;
        }
        let gcell = ge - 1;
        let tri_of = |i: usize, j: usize, t: usize| -> [(usize, usize); 3] {
            if t == 0 { [(i, j), (i, j + 1), (i + 1, j + 1)] } else { [(i, j), (i + 1, j + 1), (i + 1, j)] }
        };
        // a triangle on a vertex under the paving that the paving leaves partly
        // open: a gap narrower than the lattice between two streets, which a
        // vertex snapped to one edge does not close. It is drawn, its vertices
        // under the paving lowered so it stays under that paving (one pass, from
        // the snapped heights: a vertex on a tile's edge has all its triangles in
        // both tiles, so they agree).
        let mut gap = vec![[false; 2]; gcell * gcell];
        let mut lower = vec![0.0f64; ge * ge];
        for j in 0..gcell {
            for i in 0..gcell {
                for t in 0..2 {
                    let tri = tri_of(i, j, t);
                    let und = tri.map(|(a, b)| under[b * ge + a]);
                    if !und.iter().any(|&u| u) {
                        continue;
                    }
                    // Never sprout a gap-fill ground ramp from an elevated
                    // paving vertex standing inside a building footprint.
                    // Under `--streetscape`, only drop a triangle when ALL its
                    // under-paving vertices sit inside a building AND its centroid
                    // lies inside a building footprint — so acute building corners
                    // beside sidewalks never punch undrawn triangular corner pits!
                    let skip_bld_gap = if self.o.streetscape {
                        let cx = (pos[tri[0].1 * ge + tri[0].0][0]
                            + pos[tri[1].1 * ge + tri[1].0][0]
                            + pos[tri[2].1 * ge + tri[2].0][0])
                            / 3.0;
                        let cz = (pos[tri[0].1 * ge + tri[0].0][2]
                            + pos[tri[1].1 * ge + tri[1].0][2]
                            + pos[tri[2].1 * ge + tri[2].0][2])
                            / 3.0;
                        self.buildings.contains(cx, cz)
                            && tri.iter().all(|&(a, b)| {
                                !under[b * ge + a]
                                    || bld[(b as i64 + HOLD_STEPS) as usize * be + (a as i64 + HOLD_STEPS) as usize]
                            })
                    } else {
                        tri.iter().any(|&(a, b)| {
                            under[b * ge + a]
                                && bld[(b as i64 + HOLD_STEPS) as usize * be + (a as i64 + HOLD_STEPS) as usize]
                        })
                    };
                    if skip_bld_gap {
                        continue;
                    }
                    let ps = tri.map(|(a, b)| pos[b * ge + a]);
                    // every vertex under the paving: a gap narrower than the
                    // lattice between two pavings (a sliver between a junction's
                    // pad and a run, two runs of a cluster) left no triangle,
                    // and the 8 m carpet showed through it, a pit up to a metre
                    // deep. Drawn too where the paving leaves it open (first
                    // the cheap test: no paving at all at the samples).
                    if und.iter().all(|&u| u) {
                        let open = GAP_SAMPLES
                            .iter()
                            .filter(|bc| {
                                let at = |c: usize| bc[0] * ps[0][c] + bc[1] * ps[1][c] + bc[2] * ps[2][c];
                                self.paved_heights(at(0), at(2)).is_empty()
                            })
                            .count();
                        if open < GAP_MIN_OPEN {
                            continue;
                        }
                    }
                    let (mut open, mut need) = (0usize, 0.0f64);
                    for bc in GAP_SAMPLES {
                        let at = |c: usize| bc[0] * ps[0][c] + bc[1] * ps[1][c] + bc[2] * ps[2][c];
                        match self.low_paving(at(0), at(2)) {
                            None => open += 1,
                            Some(p) => {
                                let poke = at(1) - (p - EDGE_TUCK_M);
                                if poke > 0.0 {
                                    let share: f64 = (0..3).filter(|&q| und[q]).map(|q| bc[q]).sum();
                                    need = need.max(poke / share.max(1e-3));
                                }
                            }
                        }
                    }
                    // (a sliver between two pavings at two levels: lowered under the
                    // lower one it shows a step at the higher one's edge, not the carpet
                    // a metre down)
                    let most = if und.iter().all(|&u| u) { GAP_MAX_LOWER_SLIVER_M } else { GAP_MAX_LOWER_M };
                    if open < GAP_MIN_OPEN || need > most {
                        continue;
                    }
                    gap[j * gcell + i][t] = true;
                    for q in 0..3 {
                        if und[q] {
                            let k = tri[q].1 * ge + tri[q].0;
                            lower[k] = lower[k].max(need);
                        }
                    }
                }
            }
        }
        for (p, l) in pos.iter_mut().zip(&lower) {
            p[1] -= l;
        }
        let graded_bends = blend && self.has_switchback_candidate_tile(key);
        // the triangles that may be drawn: none of their vertices under the
        // paving (or a gap's), not folded
        let mut drawable = vec![[false; 2]; gcell * gcell];
        let mut verge_tris = Vec::new();
        let mut nacc = vec![[0.0f64; 3]; ge * ge];
        for j in 0..gcell {
            for i in 0..gcell {
                for t in 0..2 {
                    let tri = tri_of(i, j, t);
                    if tri.iter().any(|&(a, b)| in_traced[b * ge + a]) {
                        continue;
                    }
                    if !gap[j * gcell + i][t] && tri.iter().any(|&(a, b)| under[b * ge + a]) {
                        continue;
                    }
                    let [p0, p1, p2] = tri.map(|(a, b)| pos[b * ge + a]);
                    let (u, v) = ([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]]);
                    // plan area (x, z), negative the lattice's own winding
                    if u[0] * v[2] - u[2] * v[0] > -MIN_TRI_AREA2 {
                        continue;
                    }
                    let close_gap = |out: &mut Vec<_>| {
                        let r = R as usize;
                        // The margin contributes to normals only. Its neighbour owns the face.
                        if graded_bends && (r..r + side - 1).contains(&i) && (r..r + side - 1).contains(&j) {
                            let ids = tri.map(|(a, b)| b * ge + a);
                            if ids.iter().any(|&k| edge_layer[k] == Some(Layer::Verge))
                                && ids.iter().filter(|&&k| edge_ph[k].is_finite()).count() >= 2
                                && !ids.iter().any(|&k| under[k] || kerb_at[k].is_finite())
                                && [p0, p1, p2]
                                    .iter()
                                    .any(|p| p[1] - self.carpet_y(p[0], p[2]) > SHOW_M)
                            {
                                self.close_verge_gap(key, [p0, p1, p2], false, out);
                            }
                        }
                    };
                    // Suppress overlay triangles bridging vertically across a retained drop
                    // between parallel grade-separated roads (sawtooth grass teeth across
                    // retaining walls / frontage edges).
                    if self.o.underpass_bridge_fix {
                        let y_min = p0[1].min(p1[1]).min(p2[1]);
                        let y_max = p0[1].max(p1[1]).max(p2[1]);
                        let near_paving = tri.iter().any(|&(a, b)| {
                            let idx = b * ge + a;
                            was_under[idx] || edge_ph[idx].is_finite() || kerb_at[idx].is_finite()
                        });
                        if y_max - y_min > 1.5 && near_paving {
                            // A verge can end against a kerb on a different grade.
                            // Keep only pieces outside the paving that pass the same drop test.
                            if tri
                                .iter()
                                .all(|&(a, b)| matches!(edge_layer[b * ge + a], None | Some(Layer::Verge | Layer::CurbTop)))
                            {
                                close_gap(&mut verge_tris);
                            }
                            continue;
                        }
                        if y_max - y_min > 0.6 && near_paving {
                            let cuts_paving = GAP_SAMPLES.iter().any(|bc| {
                                let at = |k: usize| bc[0] * p0[k] + bc[1] * p1[k] + bc[2] * p2[k];
                                self.cuts_paving(at(0), at(1), at(2))
                            });
                            if cuts_paving {
                                close_gap(&mut verge_tris);
                                continue;
                            }
                        }
                    }
                    // a snapped sliver triangle spanning across a narrow carriageway or
                    // driveway must never poke up through the paving it crosses; under
                    // `--sidewalk-blend`, guard every boundary/snapped ground triangle against
                    // poking above same-level road, sidewalk, or graded apron paving.
                    let check_pokes = if blend {
                        tri.iter().any(|&(a, b)| was_under[b * ge + a] || edge_ph[b * ge + a].is_finite())
                            || self.low_paving_layer(
                                (p0[0] + p1[0] + p2[0]) / 3.0,
                                (p0[2] + p1[2] + p2[2]) / 3.0,
                            ).is_some()
                    } else {
                        !gap[j * gcell + i][t] && tri.iter().any(|&(a, b)| was_under[b * ge + a])
                    };
                    if check_pokes {
                        let tol = if blend { 0.005 } else { 0.01 };
                        let pokes = GAP_SAMPLES.iter().any(|bc| {
                            let px = bc[0] * p0[0] + bc[1] * p1[0] + bc[2] * p2[0];
                            let py = bc[0] * p0[1] + bc[1] * p1[1] + bc[2] * p2[1];
                            let pz = bc[0] * p0[2] + bc[1] * p1[2] + bc[2] * p2[2];
                            self.low_paving(px, pz).is_some_and(|p| py > p + tol)
                        });
                        if pokes {
                            close_gap(&mut verge_tris);
                            continue;
                        }
                    }
                    drawable[j * gcell + i][t] = true;
                    // the face normal (area weighted), up
                    let c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                    let s = if c[1] < 0.0 { -1.0 } else { 1.0 };
                    for &(a, b) in &tri {
                        let acc = &mut nacc[b * ge + a];
                        for q in 0..3 {
                            acc[q] += s * c[q];
                        }
                    }
                }
            }
        }
        // Use only an unused, buried lattice vertex opposite a drawn
        // ground edge. This leaves every existing triangle in place, and
        // keeps drawing, collision and overlay_height on the same mesh.
        if self.o.streetscape && self.o.surveyed_frontages {
            let surfaces = self.surface_tile(key);
            for j in 1..gcell - 1 {
                for i in 1..gcell - 1 {
                    let cell = j * gcell + i;
                    for t in 0..2 {
                        if drawable[cell][t] {
                            continue;
                        }
                        let ids = tri_of(i, j, t).map(|(x, z)| z * ge + x);
                        let Some(apex) = ids.iter().position(|&k| under[k] && nacc[k][1] == 0.0) else {
                            continue;
                        };
                        let adjacent = if t == 0 {
                            [cell + gcell, cell, cell - 1]
                        } else {
                            [cell + 1, cell - gcell, cell]
                        };
                        if !drawable[adjacent[apex]][1 - t] || ids.iter().any(|&k| in_traced[k] || kerb_at[k].is_finite()) {
                            continue;
                        }
                        let [a, b, c] = [1, 2, 0].map(|d| ids[(apex + d) % 3]);
                        let face = [a, b, c].map(|k| pos[k]);
                        let layers = [a, b, c].map(|k| edge_layer[k]);
                        let empty_half = (!drawable[cell][1 - t]).then(|| tri_of(i, j, 1 - t).map(|(x, z)| pos[z * ge + x]));
                        let Some(q) = self.snapped_walk_corner(&surfaces, face, layers, empty_half) else {
                            continue;
                        };
                        pos[c] = q;
                        drawable[cell][t] = true;
                        let u = [0, 1, 2].map(|k| pos[a][k] - q[k]);
                        let v = [0, 1, 2].map(|k| pos[b][k] - q[k]);
                        nacc[c] = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                    }
                }
            }
        }
        if blend {
            for _pass in 0..2 {
                let pre_plaza = plaza_stitch_g.clone();
                for j in 0..ge {
                    for i in 0..ge {
                        let k = j * ge + i;
                        let walk_snapped = matches!(
                            edge_layer[k],
                            Some(Layer::Sidewalk | Layer::Ramp | Layer::CurbTop | Layer::Verge)
                        );
                        // Also allow sidewalk-tucked (`under[k]` / `was_under[k]`) and verge-snapped
                        // boundary vertices directly adjacent to an exterior or walk-snapped plaza
                        // vertex to inherit `plaza_stitch` so chamfered corner doorway alcoves
                        // (e.g. Portola x Woodside) render as flush concrete instead of dark-grey
                        // bare dirt triangles!
                        let eligible = walk_snapped || under[k] || was_under[k];
                        if pre_plaza[k] || !eligible {
                            continue;
                        }
                        let adj_plaza = STAR.iter().any(|&(di, dj)| {
                            let (ni, nj) = (i as i64 + di, j as i64 + dj);
                            ni >= 0
                                && nj >= 0
                                && ni < ge as i64
                                && nj < ge as i64
                                && pre_plaza[nj as usize * ge + ni as usize]
                        });
                        if adj_plaza {
                            plaza_stitch_g[k] = true;
                        }
                    }
                }
            }
        }
        // the tile's vertices: positions, normals, what is shown
        let off = R as usize;
        let mut out_pos = vec![[0.0f64; 3]; side * side];
        let mut nrm = vec![[0.0f32; 3]; side * side];
        let mut out_plaza = vec![false; side * side];
        let mut show = vec![false; side * side];
        let mut cut = vec![false; side * side];
        let mut any = false;
        for j in 0..side {
            for i in 0..side {
                let g = (j + off) * ge + i + off;
                let p = pos[g];
                let k = j * side + i;
                out_pos[k] = p;
                if blend {
                    out_plaza[k] = plaza_stitch_g[g];
                }
                let a = nacc[g];
                let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
                let mut n = if l > 1e-12 { [a[0] / l, a[1] / l, a[2] / l] } else { [0.0, 1.0, 0.0] };
                // the open survey shaded as the terrain tiles shade it (central
                // differences over a survey cell, `smooth_terrain`), not by the
                // 2 m faces of its bilinear cells (their creases read as blocks);
                // blended to the faces' by the share of the vertex's star that is natural.
                let w = (std::iter::once((0i64, 0i64)).chain(STAR).filter(|&(di, dj)| natural[((j + off) as i64 + dj) as usize * ge + ((i + off) as i64 + di) as usize]).count()) as f64 / 7.0;
                if w > 0.0 {
                    let real = |x: f64, z: f64| self.terrain.grid.ground(x, z);
                    let c = self.terrain.grid.meta.cell_size;
                    let hx = (real(p[0] + c, p[2]) - real(p[0] - c, p[2])) / (2.0 * c);
                    let hz = (real(p[0], p[2] + c) - real(p[0], p[2] - c)) / (2.0 * c);
                    let sl = (hx * hx + 1.0 + hz * hz).sqrt();
                    let sm = [-hx / sl, 1.0 / sl, -hz / sl];
                    let b = [0, 1, 2].map(|q| w * sm[q] + (1.0 - w) * n[q]);
                    let bl = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt().max(1e-12);
                    n = b.map(|v| v / bl);
                }
                nrm[k] = n.map(|v| v as f32);
                // (not on the shore's or the water's ground: the carpet and the water draw them)
                let show_thresh = if blend && matches!(edge_layer[g], Some(Layer::Verge | Layer::Sidewalk | Layer::Ramp | Layer::CurbTop)) {
                    0.002
                } else {
                    SHOW_M
                };
                show[k] = p[1] - self.carpet_y(p[0], p[2]) > show_thresh && !self.shore_pressed(p[0], p[2]);
                any |= show[k];
                cut[k] = self.cut_floor(p[0], p[2]).is_some();
            }
        }
        if !any && island_tris.is_empty() && verge_tris.is_empty() {
            return None;
        }
        let ncell = side - 1;
        let mut drawn = vec![[false; 2]; ncell * ncell];
        for j in 0..ncell {
            for i in 0..ncell {
                for t in 0..2 {
                    if !drawable[(j + off) * gcell + i + off][t] {
                        continue;
                    }
                    let tri = tri_of(i, j, t);
                    let shown = tri.iter().any(|&(a, b)| show[b * side + a]);
                    // a tunnel's cut is left open (as the terrain and the collision leave it)
                    let in_cut = tri.iter().any(|&(a, b)| cut[b * side + a]);
                    drawn[j * ncell + i][t] = shown && !in_cut;
                }
            }
        }
        let mut verge_faces = Vec::new();
        if graded_bends && let Some(sw) = self.streetscape_tile(key) {
            let mut junctions = Vec::new();
            if self.o.urban_curb_edges && let Some(tile) = self.tiles.get(&key) {
                for &id in &tile.nodes {
                    let node = &self.plan.nodes[id as usize];
                    let reach = node.approaches.iter().map(|a| a.trim + a.half).fold(0.0, f64::max);
                    if sw.switchbacks.point_near_any_envelope_or_stairway(node.position, reach) {
                        let hull = &self.node_hulls()[id as usize];
                        if hull.len() >= 3 {
                            junctions.push(hull.as_slice());
                        }
                    }
                }
            }
            // Each interior vertex belongs to two consecutive faces.
            // Cancel pairs so only the ends of exposed runs remain.
            let mut ends = Vec::new();
            let mut corners = Vec::new();
            let exposed = |q: usize| {
                let drop = edge_ph[q] - pos[q][1];
                edge_layer[q] == Some(Layer::Carriageway)
                    && drop > rise && drop <= self.o.verge_max_drop && !kerb_at[q].is_finite()
            };
            // At the tip of a bank the opposite vertex can be snapped from
            // under the paving. Recover the road height at that final point.
            let road_top = |q: usize| {
                let [x, y, z] = pos[q];
                let h = match edge_layer[q] {
                    Some(Layer::Carriageway) => edge_ph[q],
                    None if was_under[q] && !under[q] => {
                        let (h, Layer::Carriageway) = self.low_paving_layer(x, z)? else { return None };
                        h
                    }
                    _ => return None,
                };
                (h > y && h - y <= self.o.verge_max_drop && !kerb_at[q].is_finite()).then_some(h)
            };
            for j in 0..ncell {
                for i in 0..ncell {
                    let cell = j * ncell + i;
                    for t in 0..2 {
                        let ids = tri_of(i + off, j + off, t).map(|(x, z)| z * ge + x);
                        if !junctions.is_empty() && ids.iter().filter(|&&k| under[k] || was_under[k]).count() >= 2
                            && ids.iter().all(|&k| !in_traced[k] && !kerb_at[k].is_finite())
                        {
                            corners.push((ids, drawn[cell][t]));
                        }
                        if drawn[cell][t] {
                            if !junctions.is_empty() {
                                for k in 0..3 {
                                    let [a, b, c] = [0, 1, 2].map(|r| ids[(k + r) % 3]);
                                    if !exposed(a) && !exposed(b) {
                                        continue;
                                    }
                                    let mid = |q: usize| (pos[a][q] + pos[b][q]) * 0.5;
                                    if junctions.iter().any(|h| inside_convex(h, mid(0), mid(2), NODE_CAP_MARGIN_M))
                                        && let (Some(ha), Some(hb)) = (road_top(a), road_top(b))
                                    {
                                        let before = verge_faces.len();
                                        self.junction_faces([pos[a], pos[b], pos[c]], [ha, hb], &mut verge_faces);
                                        if verge_faces.len() > before {
                                            for k in [a, b] {
                                                if let Some(i) = ends.iter().position(|&p| p == k) {
                                                    ends.swap_remove(i);
                                                } else {
                                                    ends.push(k);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            continue;
                        }
                        if ids.iter().any(|&k| in_traced[k] || kerb_at[k].is_finite()) {
                            continue;
                        }
                        let corners = ids.map(|k| pos[k]);
                        let [a, b, c] = corners;
                        let mid = [0, 2].map(|k| (a[k] + b[k] + c[k]) / 3.0);
                        let area = (b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]);
                        if area > -MIN_TRI_AREA2
                            || !corners.iter().any(|p| p[1] - self.carpet_y(p[0], p[2]) > SHOW_M)
                            || !sw.switchbacks.point_near_any_envelope_or_stairway(mid, FINE_STEP_M)
                        {
                            continue;
                        }
                        // A corner caught under the walk can leave a sliver of soil exposed.
                        if ids.iter().any(|&k| under[k]) {
                            if ids.iter().any(|&k| was_under[k] && !under[k])
                                && ids.iter().any(|&k| edge_layer[k] == Some(Layer::Sidewalk))
                            {
                                self.close_verge_gap(key, corners, true, &mut verge_tris);
                            }
                            continue;
                        }
                        // Only an interior triangle bounded by three drawn neighbours can
                        // inherit their continuous slope. Never bridge a missing neighbour.
                        if i == 0 || j == 0 || i + 1 == ncell || j + 1 == ncell
                            || ids.iter().filter(|&&k| edge_ph[k].is_finite()).count() != 1
                        {
                            continue;
                        }
                        let adjacent = if t == 0 { [cell + ncell, cell, cell - 1] } else { [cell + 1, cell - ncell, cell] };
                        if adjacent.iter().all(|&k| drawn[k][1 - t])
                            && let Some(tip) = ids.iter().position(|&k| edge_layer[k] == Some(Layer::Verge))
                        {
                            let [u, v, p] = [1, 2, 0].map(|r| corners[(tip + r) % 3]);
                            if (u[1] - v[1]).abs() > 1.5 {
                                let h = [0, 1, 2].map(|k| (u[k] + v[k]) * 0.5);
                                for part in [[u, h, p], [h, v, p]] {
                                    self.close_verge_gap(key, part, false, &mut verge_tris);
                                }
                            }
                        }
                    }
                }
            }
            // At the end of a bank the two next lattice samples can both
            // be under paving. Follow the actual road edge through that last
            // triangle. A drawn sliver needs only its face, never more soil.
            let mut tips = Vec::new();
            for &(ids, _) in &corners {
                for k in 0..3 {
                    let [a, b, c] = [0, 1, 2].map(|r| ids[(r + k) % 3]);
                    if ends.contains(&a) && (under[b] || was_under[b]) && (under[c] || was_under[c]) {
                        tips.push((b, c));
                    }
                }
            }
            for (ids, shown) in corners {
                if !ids.iter().any(|k| ends.contains(k)) && !tips.iter().any(|(a, b)| ids.contains(a) && ids.contains(b)) {
                    continue;
                }
                if !ids.iter().all(|&k| under[k] || was_under[k] || ends.contains(&k)) {
                    continue;
                }
                self.close_junction_corner(
                    key, ids.map(|k| pos[k]), shown, &mut verge_tris, &mut verge_faces,
                );
            }
        }
        let kerb: Vec<f32> = (0..side * side).map(|k| kerb_at[(k / side + off) * ge + k % side + off] as f32).collect();
        Some(OverlayGrid {
            i0,
            j0,
            side,
            pos: out_pos,
            nrm,
            drawn,
            kerb,
            plaza_stitch: out_plaza,
            island_tris,
            verge_tris,
            island_faces,
            verge_faces,
        })
    }

    /// An island's outline traced from the paving's edge round its lattice
    /// members `pts` (counter-clockwise in x, z), or None where it is not one
    /// simple outline within reach (left to the lattice): the open ground
    /// round the members flooded on a `ISLAND_TRACE_M` grid, its edge by
    /// marching squares, each crossing found on the paving's own edge, then
    /// thinned (`ISLAND_THIN_M`).
    fn island_outline(&self, pts: &[[f64; 2]]) -> Option<Vec<[f64; 2]>> {
        let h = ISLAND_TRACE_M;
        let (mut x0, mut x1, mut z0, mut z1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for p in pts {
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            z0 = z0.min(p[1]);
            z1 = z1.max(p[1]);
        }
        let pad = 2.0 * FINE_STEP_M;
        let (x0, z0) = (((x0 - pad) / h).floor() * h, ((z0 - pad) / h).floor() * h);
        let nx = ((x1 + pad - x0) / h).ceil() as usize + 1;
        let nz = ((z1 + pad - z0) / h).ceil() as usize + 1;
        let at = |i: usize, j: usize| [x0 + i as f64 * h, z0 + j as f64 * h];
        let open: Vec<bool> = (0..nx * nz).map(|k| self.low_paving(at(k % nx, k / nx)[0], at(k % nx, k / nx)[1]).is_none()).collect();
        let mut inside = vec![false; nx * nz];
        let mut queue: Vec<usize> = vec![];
        for p in pts {
            let (i, j) = (((p[0] - x0) / h).round() as usize, ((p[1] - z0) / h).round() as usize);
            let k = j * nx + i;
            if i < nx && j < nz && open[k] && !inside[k] {
                inside[k] = true;
                queue.push(k);
            }
        }
        while let Some(k) = queue.pop() {
            let (i, j) = (k % nx, k / nx);
            if i == 0 || j == 0 || i + 1 == nx || j + 1 == nz {
                return None; // not closed by the paving within reach
            }
            for q in [k - 1, k + 1, k - nx, k + nx] {
                if open[q] && !inside[q] {
                    inside[q] = true;
                    queue.push(q);
                }
            }
        }
        // the crossing on a grid edge between an inside sample and an outside one
        let cross = |a: [f64; 2], b: [f64; 2]| -> [f64; 2] {
            let (mut lo, mut hi) = (0.0, 1.0); // lo inside (open), hi paved side
            for _ in 0..5 {
                let t = 0.5 * (lo + hi);
                if self.low_paving(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t).is_none() { lo = t } else { hi = t }
            }
            [a[0] + (b[0] - a[0]) * lo, a[1] + (b[1] - a[1]) * lo]
        };
        // marching squares: each cell's segments between its edges (0 bottom, 1 right, 2 top, 3 left)
        let edge_id = |i: usize, j: usize, e: usize| -> (usize, usize, u8) {
            match e {
                0 => (i, j, 0),     // (i,j)-(i+1,j)
                1 => (i + 1, j, 1), // (i+1,j)-(i+1,j+1)
                2 => (i, j + 1, 0), // (i,j+1)-(i+1,j+1)
                _ => (i, j, 1),     // (i,j)-(i,j+1)
            }
        };
        let mut adj: std::collections::HashMap<(usize, usize, u8), Vec<(usize, usize, u8)>> = std::collections::HashMap::new();
        for j in 0..nz - 1 {
            for i in 0..nx - 1 {
                let c = [inside[j * nx + i], inside[j * nx + i + 1], inside[(j + 1) * nx + i + 1], inside[(j + 1) * nx + i]];
                let case = c[0] as u8 | (c[1] as u8) << 1 | (c[2] as u8) << 2 | (c[3] as u8) << 3;
                let segs: &[(usize, usize)] = match case {
                    1 | 14 => &[(3, 0)],
                    2 | 13 => &[(0, 1)],
                    3 | 12 => &[(3, 1)],
                    4 | 11 => &[(1, 2)],
                    6 | 9 => &[(0, 2)],
                    7 | 8 => &[(3, 2)],
                    5 => &[(3, 0), (1, 2)],
                    10 => &[(0, 1), (2, 3)],
                    _ => &[],
                };
                for &(a, b) in segs {
                    let (ea, eb) = (edge_id(i, j, a), edge_id(i, j, b));
                    adj.entry(ea).or_default().push(eb);
                    adj.entry(eb).or_default().push(ea);
                }
            }
        }
        if adj.values().any(|v| v.len() != 2) {
            return None;
        }
        // one loop round all of it (more: holes or pieces, left to the lattice)
        let start = *adj.keys().min()?;
        let mut ring = vec![start];
        let (mut prev, mut cur) = (start, adj[&start][0]);
        while cur != start {
            ring.push(cur);
            let nb = &adj[&cur];
            let next = if nb[0] == prev { nb[1] } else { nb[0] };
            prev = cur;
            cur = next;
            if ring.len() > adj.len() {
                return None;
            }
        }
        if ring.len() != adj.len() || ring.len() < 3 {
            return None;
        }
        let mut poly: Vec<[f64; 2]> = ring
            .iter()
            .map(|&(i, j, d)| {
                let (a, b) = (at(i, j), if d == 0 { at(i + 1, j) } else { at(i, j + 1) });
                let (ka, kb) = (j * nx + i, if d == 0 { j * nx + i + 1 } else { (j + 1) * nx + i });
                if inside[ka] && !inside[kb] { cross(a, b) } else { cross(b, a) }
            })
            .collect();
        poly = thin(&poly, ISLAND_THIN_M);
        if poly.len() < 3 {
            return None;
        }
        let area: f64 = (0..poly.len()).map(|a| { let (p, q) = (poly[a], poly[(a + 1) % poly.len()]); p[0] * q[1] - q[0] * p[1] }).sum();
        if area < 0.0 {
            poly.reverse();
        }
        Some(poly)
    }

    /// The street ground as `ground_overlay` draws it at (x, z) (`overlay_grid`),
    /// None where the terrain tiles draw the ground (or the street ground is off).
    pub fn overlay_height(&self, x: f64, z: f64) -> Option<f64> {
        // Clipped ground and island tops may extend into a neighbouring tile.
        let k0 = crate::tile_key(x, z);
        for dj in -1..=1 {
            for di in -1..=1 {
                let Some(g) = self.overlay_grid((k0.0 + di, k0.1 + dj)) else { continue };
                for t in g.island_tris.iter().chain(&g.verge_tris) {
                    if let Some(y) = tri_height(t, x, z) {
                        return Some(y);
                    }
                }
            }
        }
        let n = (crate::STREET_TILE_M / FINE_STEP_M).round() as i64;
        let (ci, cj) = ((x / FINE_STEP_M).floor() as i64, (z / FINE_STEP_M).floor() as i64);
        let mut last: Option<((i32, i32), Option<Arc<OverlayGrid>>)> = None;
        // a snapped vertex moves under a step, so a triangle covers its own cell's neighbours at most
        for dj in [0i64, -1, 1] {
            for di in [0i64, -1, 1] {
                let (a, b) = (ci + di, cj + dj);
                let key = (a.div_euclid(n) as i32, b.div_euclid(n) as i32);
                if last.as_ref().is_none_or(|(k, _)| *k != key) {
                    last = Some((key, self.overlay_grid(key)));
                }
                let Some(g) = last.as_ref().and_then(|(_, g)| g.as_ref()) else { continue };
                let (i, j) = ((a - g.i0) as usize, (b - g.j0) as usize);
                let ncell = g.side - 1;
                if i >= ncell || j >= ncell {
                    continue;
                }
                for t in 0..2 {
                    if !g.drawn[j * ncell + i][t] {
                        continue;
                    }
                    let tri = if t == 0 { [(i, j), (i, j + 1), (i + 1, j + 1)] } else { [(i, j), (i + 1, j + 1), (i + 1, j)] };
                    let [p0, p1, p2] = tri.map(|(a, b)| g.pos[b * g.side + a]);
                    let det = (p1[0] - p0[0]) * (p2[2] - p0[2]) - (p2[0] - p0[0]) * (p1[2] - p0[2]);
                    if det.abs() < 1e-12 {
                        continue;
                    }
                    let l1 = ((x - p0[0]) * (p2[2] - p0[2]) - (p2[0] - p0[0]) * (z - p0[2])) / det;
                    let l2 = ((p1[0] - p0[0]) * (z - p0[2]) - (x - p0[0]) * (p1[2] - p0[2])) / det;
                    let eps = -1e-9;
                    if l1 >= eps && l2 >= eps && l1 + l2 <= 1.0 - eps {
                        return Some(p0[1] + (p1[1] - p0[1]) * l1 + (p2[1] - p0[1]) * l2);
                    }
                }
            }
        }
        None
    }

    /// The street ground of one street tile as a mesh (`overlay_grid`'s drawn
    /// triangles). Empty with the street ground off. Layer `Ground`; colours
    /// 0 (the renderer gives the terrain's own). The stations' stairwells
    /// (`set_ground_openings`) are cut out of it as they are out of the paving:
    /// the paving's hole is not paving, so the lattice would fill it.
    pub fn ground_overlay(&self, key: (i32, i32)) -> TileMesh {
        let mut m = TileMesh::default();
        let Some(g) = self.overlay_grid(key) else { return m };
        let side = g.side;
        let ncell = side - 1;
        let plaza_rgba = (crate::mesh::rgba(crate::material::StreetMaterial::get().tint("sidewalk"))
            & 0x00ff_ffff)
            | (PLAZA_GROUND_MARK << 24);
        let blend_tile = self.blend_sidewalk_edges_for_tile(key);
        let mut index = vec![u32::MAX; side * side];
        let mut index_plaza = vec![u32::MAX; if blend_tile { side * side } else { 0 }];
        let mut vert = |m: &mut TileMesh, i: usize, j: usize, plaza: bool| -> u32 {
            let k = j * side + i;
            let slot = if plaza { &mut index_plaza[k] } else { &mut index[k] };
            if *slot == u32::MAX {
                let p = g.pos[k];
                m.positions.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                m.normals.push(g.nrm[k]);
                m.colors.push(if plaza { plaza_rgba } else { 0 });
                m.kerb.push(-1.0);
                *slot = (m.positions.len() - 1) as u32;
            }
            *slot
        };
        let sb_sw = (blend_tile && self.switchbacks_active())
            .then(|| self.streetscape_tile(key))
            .flatten()
            .filter(|sw| !sw.switchbacks.is_empty());
        for j in 0..ncell {
            for i in 0..ncell {
                let c = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)];
                for (t, tri) in [[c[0], c[2], c[3]], [c[0], c[3], c[1]]].iter().enumerate() {
                    if !g.drawn[j * ncell + i][t] {
                        continue;
                    }
                    let mut is_plaza = blend_tile
                        && tri.iter().all(|&(a, b)| g.plaza_stitch[b * side + a]);
                    if is_plaza {
                        if let Some(ref sw) = sb_sw {
                            let p0 = g.pos[tri[0].1 * side + tri[0].0];
                            let p1 = g.pos[tri[1].1 * side + tri[1].0];
                            let p2 = g.pos[tri[2].1 * side + tri[2].0];
                            let mid = [(p0[0] + p1[0] + p2[0]) / 3.0, (p0[2] + p1[2] + p2[2]) / 3.0];
                            if sw.switchbacks.point_near_any_envelope_or_stairway(mid, 1.0) {
                                is_plaza = false;
                            }
                        }
                    }
                    let v: Vec<u32> = tri.iter().map(|&(a, b)| vert(&mut m, a, b, is_plaza)).collect();
                    m.indices.extend_from_slice(&v);
                    m.layers.push(Layer::Ground);
                }
            }
        }
        // an island's kerb face: along each lattice edge between two of its edge
        // vertices with its triangle drawn on one side only, down to the paving
        let drawn_at = |ci: i64, cj: i64, t: usize| ci >= 0 && cj >= 0 && (ci as usize) < ncell && (cj as usize) < ncell && g.drawn[cj as usize * ncell + ci as usize][t];
        let tri_pts = |ci: i64, cj: i64, t: usize| -> [[f64; 3]; 3] {
            let (i, j) = (ci as usize, cj as usize);
            let c = if t == 0 { [(i, j), (i, j + 1), (i + 1, j + 1)] } else { [(i, j), (i + 1, j + 1), (i + 1, j)] };
            c.map(|(a, b)| g.pos[b * side + a])
        };
        for j in 0..side as i64 {
            for i in 0..side as i64 {
                // the edges from (i, j): along x, along z, the diagonal; the triangles either side
                for (di, dj, adj) in [(1i64, 0i64, [(i, j, 1usize), (i, j - 1, 0usize)]), (0, 1, [(i, j, 0), (i - 1, j, 1)]), (1, 1, [(i, j, 0), (i, j, 1)])] {
                    let (a, b) = (i + di, j + dj);
                    if a >= side as i64 || b >= side as i64 {
                        continue;
                    }
                    let (ku, kv) = (j as usize * side + i as usize, b as usize * side + a as usize);
                    let (fu, fv) = (g.kerb[ku], g.kerb[kv]);
                    if !fu.is_finite() || !fv.is_finite() {
                        continue;
                    }
                    let on: Vec<(i64, i64, usize)> = adj.iter().copied().filter(|&(ci, cj, t)| drawn_at(ci, cj, t)).collect();
                    if on.len() != 1 {
                        continue;
                    }
                    let (pu, pv) = (g.pos[ku], g.pos[kv]);
                    let tp = tri_pts(on[0].0, on[0].1, on[0].2);
                    let (cx, cz) = ((tp[0][0] + tp[1][0] + tp[2][0]) / 3.0, (tp[0][2] + tp[1][2] + tp[2][2]) / 3.0);
                    let out = [(pu[0] + pv[0]) / 2.0 - cx, (pu[2] + pv[2]) / 2.0 - cz];
                    let foot = |p: [f64; 3], f: f32| (f as f64).min(p[1]) - UNDER_PAVING_M;
                    m.quad(
                        Layer::CurbFace,
                        [[pu[0], pu[1], pu[2]], [pv[0], pv[1], pv[2]], [pv[0], foot(pv, fv), pv[2]], [pu[0], foot(pu, fu), pu[2]]],
                        [crate::mesh::CURB_FACE(); 4],
                        Some(out),
                    );
                }
            }
        }
        // Clipped ground and island tops use the lattice winding, followed by island kerbs.
        for t in g.island_tris.iter().chain(&g.verge_tris) {
            let (u, v) = ([t[1][0] - t[0][0], t[1][1] - t[0][1], t[1][2] - t[0][2]], [t[2][0] - t[0][0], t[2][1] - t[0][1], t[2][2] - t[0][2]]);
            let mut nr = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            if nr[1] < 0.0 {
                nr = nr.map(|c| -c);
            }
            let l = (nr[0] * nr[0] + nr[1] * nr[1] + nr[2] * nr[2]).sqrt().max(1e-12);
            // wound as the lattice's own triangles: clockwise in x, z seen from above
            let cw = u[0] * v[2] - u[2] * v[0] < 0.0;
            let order = if cw { [0, 1, 2] } else { [0, 2, 1] };
            for &q in &order {
                m.positions.push([t[q][0] as f32, t[q][1] as f32, t[q][2] as f32]);
                m.normals.push([(nr[0] / l) as f32, (nr[1] / l) as f32, (nr[2] / l) as f32]);
                m.colors.push(0);
                m.kerb.push(-1.0);
            }
            let b = m.positions.len() as u32 - 3;
            m.indices.extend_from_slice(&[b, b + 1, b + 2]);
            m.layers.push(Layer::Ground);
        }
        for (q, out) in g.island_faces.iter().chain(&g.verge_faces) {
            m.quad(Layer::CurbFace, *q, [crate::mesh::CURB_FACE(); 4], Some(*out));
        }
        if self.o.ground_banks {
            self.ground_banks(key, &g, &mut m);
        }
        m.open_roadways(self.ground_openings.get_or_init(|| self.build_ground_openings()));
        m.open_site(&self.site_openings_vol());
        m
    }

    /// (`--ground-banks`) Places on tile `key`'s banks, about one a square metre of bank, for
    /// ground cover: none without the switch.
    pub fn ground_bank_places(&self, key: (i32, i32)) -> Vec<[f64; 3]> {
        if !self.o.ground_banks {
            return vec![];
        }
        let Some(g) = self.overlay_grid(key) else { return vec![] };
        let mut m = TileMesh::default();
        self.ground_banks(key, &g, &mut m);
        let mut out = vec![];
        for t in m.indices.chunks_exact(3) {
            let p = [0, 1, 2].map(|k| m.positions[t[k] as usize].map(f64::from));
            let e = |k: usize| [p[k][0] - p[0][0], p[k][1] - p[0][1], p[k][2] - p[0][2]];
            let (a, b) = (e(1), e(2));
            let area = 0.5 * ((a[1] * b[2] - a[2] * b[1]).powi(2) + (a[2] * b[0] - a[0] * b[2]).powi(2) + (a[0] * b[1] - a[1] * b[0]).powi(2)).sqrt();
            for k in 0..(area + 0.5).floor().min(12.0) as u64 {
                // the low-discrepancy pair of the plastic constant, folded into the triangle
                let mut u = (0.5 + 0.754_877_666 * k as f64).fract();
                let mut v = (0.5 + 0.569_840_291 * k as f64).fract();
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                let q = [0, 1, 2].map(|i| p[0][i] + a[i] * u + b[i] * v);
                if self.paved_layers(q[0], q[2]).iter().all(|&(y, _)| (y - q[1]).abs() > 0.3) {
                    out.push(q);
                }
            }
        }
        out
    }

    /// (`--ground-banks`) The overlay's open edges closed. A lattice edge with its triangle drawn
    /// on one side only is looked past, outward: where the paving or the ground there is more than
    /// [`BANK_MIN_M`] below the edge, a bank runs from the edge down to it. Each vertex has one
    /// foot (from the mean outward direction of its open edges), so the bank has no cracks. Edges
    /// on the tile's border are left to the neighbour, kerb faces already close their own.
    fn ground_banks(&self, key: (i32, i32), g: &OverlayGrid, m: &mut TileMesh) {
        let side = g.side;
        let ncell = side - 1;
        let tri_ix = |i: usize, j: usize, t: usize| -> [usize; 3] {
            let c = if t == 0 { [(i, j), (i, j + 1), (i + 1, j + 1)] } else { [(i, j), (i + 1, j + 1), (i + 1, j)] };
            c.map(|(a, b)| b * side + a)
        };
        let mut edges: Vec<(usize, usize)> = vec![];
        let mut out = vec![[0.0f64; 2]; side * side];
        for j in 0..side {
            for i in 0..side {
                // along x, along z, the diagonal: the triangles either side
                // (on the tile's border one side is the neighbour's: its bank there lies under
                // the neighbour's sheet, or closes the gap where that draws none)
                let none = (usize::MAX, usize::MAX, 0usize);
                let below = if j > 0 { (i, j - 1, 0usize) } else { none };
                let above = if j < ncell { (i, j, 1) } else { none };
                let east = if i < ncell { (i, j, 0) } else { none };
                let west = if i > 0 { (i - 1, j, 1) } else { none };
                let along_x = (i < ncell).then(|| (i + 1, j, [above, below]));
                let along_z = (j < ncell).then(|| (i, j + 1, [east, west]));
                let diagonal = (i < ncell && j < ncell).then(|| (i + 1, j + 1, [(i, j, 0), (i, j, 1)]));
                for (a, b, adj) in [along_x, along_z, diagonal].into_iter().flatten() {
                    let (u, v) = (j * side + i, b * side + a);
                    if g.kerb[u].is_finite() && g.kerb[v].is_finite() {
                        continue;
                    }
                    let mut on = adj.iter().filter(|&&(ci, cj, t)| ci < ncell && cj < ncell && g.drawn[cj * ncell + ci][t]);
                    let (Some(&(ci, cj, t)), None) = (on.next(), on.next()) else { continue };
                    let tp = tri_ix(ci, cj, t).map(|k| g.pos[k]);
                    let (pu, pv) = (g.pos[u], g.pos[v]);
                    // square to the edge, away from its drawn triangle
                    let mut n = [pv[2] - pu[2], pu[0] - pv[0]];
                    let l = n[0].hypot(n[1]);
                    if l < 1e-6 {
                        continue;
                    }
                    n = n.map(|c| c / l);
                    let c = [(tp[0][0] + tp[1][0] + tp[2][0]) / 3.0, (tp[0][2] + tp[1][2] + tp[2][2]) / 3.0];
                    if n[0] * (pu[0] - c[0]) + n[1] * (pu[2] - c[1]) < 0.0 {
                        n = n.map(|c| -c);
                    }
                    for k in [u, v] {
                        out[k] = [out[k][0] + n[0], out[k][1] + n[1]];
                    }
                    edges.push((u, v));
                }
            }
        }
        // the sheet itself at (x, z), from this tile's drawn triangles
        let (i0, j0) = (g.i0, g.j0);
        let sheet = |x: f64, z: f64| -> Option<f64> {
            let (ci, cj) = ((x / FINE_STEP_M).floor() as i64 - i0, (z / FINE_STEP_M).floor() as i64 - j0);
            let mut best: Option<f64> = None;
            for dj in -1..=1i64 {
                for di in -1..=1i64 {
                    let (i, j) = (ci + di, cj + dj);
                    if i < 0 || j < 0 || i >= ncell as i64 || j >= ncell as i64 {
                        continue;
                    }
                    for t in 0..2 {
                        if !g.drawn[j as usize * ncell + i as usize][t] {
                            continue;
                        }
                        if let Some(y) = tri_height(&tri_ix(i as usize, j as usize, t).map(|k| g.pos[k]), x, z) {
                            best = Some(best.map_or(y, |b| b.max(y)));
                        }
                    }
                }
            }
            best
        };
        // where a vertex's bank lands, None where nothing is open beyond it
        let foot = |k: usize| -> Option<[f64; 3]> {
            let p = g.pos[k];
            let l = out[k][0].hypot(out[k][1]);
            if l < 1e-6 {
                return None;
            }
            let n = [out[k][0] / l, out[k][1] / l];
            for d in BANK_PROBES_M {
                let (x, z) = (p[0] + n[0] * d, p[2] + n[1] * d);
                if self.buildings.contains(x, z) || self.cut_floor(x, z).is_some() || self.shore_pressed(x, z) {
                    return None;
                }
                if sheet(x, z).is_some_and(|y| y > p[1] - BANK_MIN_M) {
                    return None;
                }
                // paving far above the edge is a wall's top, not what closes it
                let paved = self.paved_layers(x, z).into_iter().map(|(y, _)| y).filter(|&y| y <= p[1] + BANK_MIN_M).fold(f64::NEG_INFINITY, f64::max);
                if paved.is_finite() {
                    return (p[1] - paved > BANK_MIN_M).then(|| [x, paved - UNDER_PAVING_M, z]);
                }
            }
            // nothing paved near: down the first step to the terrain
            let (x, z) = (p[0] + n[0] * BANK_PROBES_M[0], p[2] + n[1] * BANK_PROBES_M[0]);
            let y = self.carpet_y(x, z);
            (p[1] - y > BANK_MIN_M).then(|| [x, y - UNDER_PAVING_M, z])
        };
        let mut feet: std::collections::HashMap<usize, Option<[f64; 3]>> = std::collections::HashMap::new();
        for (u, v) in edges {
            let fu = *feet.entry(u).or_insert_with(|| foot(u));
            let fv = *feet.entry(v).or_insert_with(|| foot(v));
            if fu.is_none() && fv.is_none() {
                continue;
            }
            let (pu, pv) = (g.pos[u], g.pos[v]);
            // where only one end has somewhere to land (the other is at a wall), the other drops
            // straight to the terrain, so no wedge is left open beside the wall
            let drop = |p: [f64; 3]| {
                let y = self.carpet_y(p[0], p[2]) - UNDER_PAVING_M;
                if p[1] - y > UNDER_PAVING_M { [p[0], y, p[2]] } else { p }
            };
            let (qu, qv) = (fu.unwrap_or_else(|| drop(pu)), fv.unwrap_or_else(|| drop(pv)));
            // the side the bank is seen from: out from the edge and up
            let see = [out[u][0] + out[v][0], out[u][1] + out[v][1]];
            for tri in [[pu, pv, qv], [pu, qv, qu]] {
                let e = |a: [f64; 3], b: [f64; 3]| [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                let (a, b) = (e(tri[0], tri[1]), e(tri[0], tri[2]));
                let mut n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
                let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                if l < 1e-6 {
                    continue;
                }
                n = n.map(|c| c / l);
                // wound as the lattice's own triangles (their cross points away from the seen side)
                let turned = n[0] * see[0] + n[2] * see[1] + n[1] < 0.0;
                if turned {
                    n = n.map(|c| -c);
                }
                let order = if turned { [0, 1, 2] } else { [0, 2, 1] };
                let base = m.positions.len() as u32;
                for q in order {
                    m.positions.push([tri[q][0] as f32, tri[q][1] as f32, tri[q][2] as f32]);
                    m.normals.push([n[0] as f32, n[1] as f32, n[2] as f32]);
                    m.colors.push(0);
                    m.kerb.push(-1.0);
                }
                m.indices.extend_from_slice(&[base, base + 1, base + 2]);
                m.layers.push(Layer::Ground);
            }
        }
    }

    /// The near street tile as drawn and collided with: the paving
    /// (`cached_mesh`) and, with the street ground on, its ground (`ground_overlay`).
    pub fn drawn_mesh(&self, key: (i32, i32)) -> std::sync::Arc<TileMesh> {
        let paving = self.cached_mesh(key);
        let distress = crate::options::pavement_distress();
        let ground = self.o.pavement_repairs && street_ground_on();
        if !ground && !distress {
            return paving;
        }
        if let Some(m) = self.drawn_cache.get(key) {
            return m;
        }
        // Only the streamed near mesh is shared with the vehicle collider.
        // Reuse this tile's overlay. Querying overlay_height here would cook
        // the surrounding eight ground grids on a cold cache.
        let over = if ground { self.ground_overlay(key) } else { TileMesh::default() };
        let mut paving = paving;
        if distress {
            crate::distress::apply(&mut paving, &over, |x, z| self.carpet_y(x, z));
        }
        let out = if over.indices.is_empty() {
            paving
        } else {
            let mut m = std::sync::Arc::unwrap_or_clone(paving);
            let base = m.positions.len() as u32;
            m.positions.extend_from_slice(&over.positions);
            m.normals.extend_from_slice(&over.normals);
            m.colors.extend_from_slice(&over.colors);
            m.kerb.extend_from_slice(&over.kerb);
            m.indices.extend(over.indices.iter().map(|i| i + base));
            m.layers.extend_from_slice(&over.layers);
            if !m.semantics.is_empty() {
                let tile_seed =
                    (eo_streetscape::stable_id("ground-tile", &format!("{}:{}", key.0, key.1))
                        & 0xFFFF_FFFF) as u32;
                let block_var = eo_streetscape::paving_material::BlockSlabVariation::for_block(
                    eo_streetscape::stable_id("plaza-block", &format!("{}:{}", key.0, key.1)),
                );
                let plaza_seed = (tile_seed & 0xFFFF_0000) | (block_var.seed & 0x0000_FFFF);
                let plaza_mat = if self.o.real_paving {
                    eo_streetscape::paving_material::pack_material_id(
                        eo_streetscape::paving_material::PavingMaterial::ConcreteCommercial,
                        eo_streetscape::paving_material::CurbMaterial::ConcreteCurb,
                    )
                } else {
                    eo_streetscape::SurfaceKind::Sidewalk as u8
                };
                m.semantics.reserve(over.positions.len());
                for (vi, &p) in over.positions.iter().enumerate() {
                    let alpha = over.colors[vi] >> 24;
                    let sem = if alpha == PLAZA_GROUND_MARK {
                        eo_streetscape::VertexSemantics {
                            surface_kind: eo_streetscape::SurfaceKind::Sidewalk as u8,
                            material_id: plaza_mat,
                            lane_id: 0,
                            uv: [p[0], p[2]],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: -1.0,
                            wear_seed: plaza_seed,
                            flags: eo_streetscape::sem_flags::NO_PARK_ZONE,
                        }
                    } else if alpha == 0xff {
                        eo_streetscape::VertexSemantics {
                            surface_kind: eo_streetscape::SurfaceKind::CurbFace as u8,
                            material_id: eo_streetscape::SurfaceKind::CurbFace as u8,
                            lane_id: 0,
                            uv: [p[0], p[2]],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: 0.0,
                            wear_seed: tile_seed,
                            flags: 0,
                        }
                    } else {
                        eo_streetscape::VertexSemantics {
                            surface_kind: eo_streetscape::SurfaceKind::Grass as u8,
                            material_id: eo_streetscape::SurfaceKind::Grass as u8,
                            lane_id: 0,
                            uv: [p[0], p[2]],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: -1.0,
                            wear_seed: tile_seed,
                            flags: 0,
                        }
                    };
                    m.semantics.push(sem);
                }
            }
            std::sync::Arc::new(m)
        };
        self.drawn_cache.insert(key, out)
    }
}
