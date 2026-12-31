//! Street surface geometry per 128 m tile, from the plan: a port of the
//! construction `emitSegment`, `emitJunction` and `emitCurbRing` lay in
//! src/world/streets/street-surface-v2.js, on the same cross-section
//! functions (crossSectionY, curbTopY, footwayRiseAt, sidewalkSurfaceY,
//! gradedBankReach) and the same plan (trims, corner arcs and chords, ramp
//! windows, yield spans):
//!
//!   carriageway  cambered, gutter pan to the invert, one datum per centreline
//!                station (terrain + roadLift), mitred at bends
//!   kerb         a real face (invert -> kerb top), kerb top with its fall
//!   footway      from the back of the kerb, on the footway cross slope
//!   kerb ramps   the kerb top runs down to the gutter invert across a ramp
//!                window (flat part + flared shoulders), the ramp climbing
//!                `rampRun` back into the walk; on the ribbon at every painted
//!                crossing and on corner returns (arc pair, or the chord's)
//!   frontage     paving level with the walk to a facade within reach, or to
//!                the surveyed property line (a simplified `frontageDepth`)
//!   verge bank   from the back of the paving to the ground carpet
//!   junction pad triangulates the approaches' mouth sections and the corner
//!                kerb lines; corner returns carry the kerb, ramps
//!                and footway round the fillet or the chord
//!   paint        lane lines (dashed per CA MUTCD broken-line pattern), centre
//!                lines, edge lines, cycle lanes, continental crosswalk bars,
//!                limit lines, lifted `markingLift` / `junctionPaintLift`
//!
//! Every primitive belongs to the tile holding its anchor (a span's centreline
//! midpoint, a node's position), so tiles never draw the same triangle twice
//! and need no clipping. Colours are placeholder tones for this slice (the
//! JS tints a scanned texture; no texture is drawn here), not a look.

mod marking;
mod apron;
pub(crate) mod junction;
pub(crate) mod surveyed_junction;
pub(crate) use apron::Apron;

/// (`--front-walk-floor`) How often the frontage depth is read along a span
/// (m), and at most how many pieces a span is drawn in: a sampling interval,
/// not a street standard.
const FRONTAGE_SAMPLE_M: f64 = 1.0;
const FRONTAGE_SAMPLES_MAX: f64 = 64.0;
/// (`--front-walk-floor`) How far the frontage runs on into a building's
/// outline (m): the deepest recess a front cuts (a stucco row's stair porch,
/// about 5 m), with room to spare; it stops sooner where it leaves the outline.
const FRONTAGE_INTO_OUTLINE_M: f64 = 6.0;
/// (`--front-yards`) How far past the walk's back edge the frontage runs on to
/// a facade set back behind the property line (m): a front yard. INFERRED from
/// the citywide sample of residential fronts (eo-render `examples/front_yard_scan`:
/// the facade stands within 10 m of the walk for 94.5 % of them at 1:1); a facade
/// farther back keeps the ground before it (a deep lawn, a forecourt).
pub const FRONT_YARD_REACH_M: f64 = 10.0;
/// (`--front-yards`) The yard is paved at the walk's level only over ground
/// between this far under it (m; deeper, its side edges would stand as cliffs
/// over the lowered ground) and `FRONT_YARD_RISE_M` over it (higher, the ground
/// would show through it: an uphill yard keeps its bank). INFERRED: the lowered
/// ground in front of houses lies about 0.5 m under the walk (front_yard_scan).
const FRONT_YARD_DROP_M: f64 = 1.2;
const FRONT_YARD_RISE_M: f64 = 0.03;

use crate::plan::{self, Approach, CORNER_IN_PAD_M, CurbStation, Entry, Frame, Node, RampWin};
use crate::{Layer, StreetWorld};
use std::f64::consts::PI;

// The vertex colours are the JS palette's albedo tints
// (STREET_SURFACE_V2_PALETTES.sf, data/street-material.json); the renderer
// multiplies them by the scanned set's base fold and variance as the JS
// ground materials do.
fn pal(key: &str) -> [u8; 3] {
    crate::material::StreetMaterial::get().tint(key)
}
#[allow(non_snake_case)]
fn GUTTER() -> [u8; 3] {
    pal("gutterPan")
}
#[allow(non_snake_case)]
fn PAD() -> [u8; 3] {
    pal("junction")
}
#[allow(non_snake_case)]
pub(crate) fn CURB_FACE() -> [u8; 3] {
    pal("curbFace")
}
#[allow(non_snake_case)]
fn CURB_TOP() -> [u8; 3] {
    pal("curbTop")
}
#[allow(non_snake_case)]
fn WALK() -> [u8; 3] {
    pal("sidewalk")
}
#[allow(non_snake_case)]
fn RAMP() -> [u8; 3] {
    pal("ramp")
}
#[allow(non_snake_case)]
fn VERGE() -> [u8; 3] {
    pal("verge")
}

/// how far a retaining face reaches below the lower paving it closes
/// onto, metres (retaining-edge.js `RETAINING_WALL_TUCK_M`: a buried footing,
/// so the face and the paving never part; below the paving it is not seen).
const RETAINING_TUCK_M: f64 = 1.0;

/// A stub's datum this far over the ground's own datum is on an approach
/// embankment (`joins::StructureEnd::rise`): a side with no footway gets a
/// bank. A drawing tolerance, not a street dimension.
const RAISED_M: f64 = 0.02;

/// A stub's end cap (`emit_stub_cap`) stands this far inside the stub, so it
/// never shares a plane with the structure's own end face at the same end.
/// A drawing offset, not a street dimension.
const CAP_SET_BACK_M: f64 = 0.02;
/// (`--bikeways`) A bike lane's raised island stops this short of the run's
/// marked ends (m), its nose clear of the crosswalk. INFERRED.
const ISLAND_END_M: f64 = 1.5;

/// The kerb depression of side `k` at station `i` (0 when none recorded).
fn mesh_dep(g: &EntryGeom, k: usize, i: usize) -> f64 {
    g.dep[k].get(i).copied().unwrap_or(0.0)
}

/// Weathered SFMTA red bus-zone curb face & top tints.
const RED_CURB_FACE: [u8; 3] = [164, 44, 40];
const RED_CURB_TOP: [u8; 3] = [178, 48, 44];
/// Matte charcoal concrete saw-cut / expansion joint tint.
const JOINT_CONCRETE: [u8; 3] = [74, 78, 82];
/// Light-grey poured concrete Muni bus-pad tint.
const BUS_PAD_CONCRETE: [u8; 3] = [198, 202, 204];

fn scale_rgb(c: [u8; 3], factor: f64) -> [u8; 3] {
    [
        (c[0] as f64 * factor).round().clamp(0.0, 255.0) as u8,
        (c[1] as f64 * factor).round().clamp(0.0, 255.0) as u8,
        (c[2] as f64 * factor).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Commercial poured-concrete driveway crossing & apron tint with soft curved two-way
/// tire-track rubber wear ground directly into the 4K concrete vertex colours.
/// `u_frac`: 0.0 at gutter lip / apron break -> 1.0 at lot property line.
fn commercial_driveway_tint(
    walk_tint: [u8; 3],
    w: &RampWin,
    s: f64,
    u_frac: f64,
    on_apron: bool,
) -> [u8; 3] {
    let span = (w.hi - w.lo).max(1.0);
    let u_clamped = u_frac.clamp(0.0, 1.0);
    let curve = (1.0 - u_clamped) * (1.0 - u_clamped);
    // Subtle brighter aggregate pour for the commercial concrete crossing & sky-facing apron.
    let base_mult = if on_apron { 1.09 - 0.04 * u_clamped } else { 1.045 };
    // Inbound & outbound SUV wheel paths (half-track ~0.79 m), curving softly toward the curb lane.
    let lanes: &[f64] = if span >= 6.0 {
        &[0.27 - 0.05 * curve, 0.73 + 0.05 * curve]
    } else {
        &[0.50]
    };
    let mut wear = 0.0_f64;
    for &frac in lanes {
        let center = w.lo + span * frac;
        for &offset in &[-0.79, 0.79] {
            let d = (s - (center + offset)) / 0.28;
            wear = wear.max((-d * d).exp());
        }
        // Faint centre oil/soot track between the two wheels.
        let dc = (s - center) / 0.36;
        wear = wear.max(0.32 * (-dc * dc).exp());
    }
    // Fade wear gently near the outer edges of the driveway opening.
    let edge_m = (s - w.lo).min(w.hi - s).clamp(0.0, 0.65) / 0.65;
    let mult = base_mult * (1.0 - 0.22 * wear * edge_m);
    scale_rgb(walk_tint, mult)
}
#[allow(non_snake_case)]
fn WHITE() -> [u8; 3] {
    pal("markingWhite")
}
#[allow(non_snake_case)]
fn CROSSWALK() -> [u8; 3] {
    pal("crosswalk")
}
#[allow(non_snake_case)]
fn YELLOW() -> [u8; 3] {
    pal("markingYellow")
}
#[allow(non_snake_case)]
fn GREEN() -> [u8; 3] {
    pal("markingBikeGreen")
}

/// The gutter pan's colour as packed RGB (the renderer draws it as the pan).
pub fn gutter_rgb() -> u32 {
    let g = GUTTER();
    (g[0] as u32) | ((g[1] as u32) << 8) | ((g[2] as u32) << 16)
}
/// The junction pad's colour as packed RGB.
pub fn pad_rgb() -> u32 {
    let g = PAD();
    (g[0] as u32) | ((g[1] as u32) << 8) | ((g[2] as u32) << 16)
}

pub fn rgba(c: [u8; 3]) -> u32 {
    (c[0] as u32) | ((c[1] as u32) << 8) | ((c[2] as u32) << 16) | (255u32 << 24)
}

fn tone(c: [u8; 3], k: f64) -> [u8; 3] {
    [(c[0] as f64 * k).clamp(0.0, 255.0) as u8, (c[1] as f64 * k).clamp(0.0, 255.0) as u8, (c[2] as f64 * k).clamp(0.0, 255.0) as u8]
}

fn blend_col(a: [u8; 3], b: [u8; 3], t: f64) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f64 + (b[0] as f64 - a[0] as f64) * t).round().clamp(0.0, 255.0) as u8,
        (a[1] as f64 + (b[1] as f64 - a[1] as f64) * t).round().clamp(0.0, 255.0) as u8,
        (a[2] as f64 + (b[2] as f64 - a[2] as f64) * t).round().clamp(0.0, 255.0) as u8,
    ]
}

/// A junction's pad follows the survey filtered over this, game metres (`pad_ground`).
const PAD_SMOOTH_M: f64 = 4.0;

/// (`wall_coping`) a retaining wall rising more than this over the walk is
/// capped (`bank`), game metres.
const COPING_MIN_RISE_M: f64 = 0.35;
/// A capped wall stands this far over the ground it holds, game metres.
const COPING_UPSTAND_M: f64 = 0.10;
/// A wall's coping runs this far back over that ground, game metres (a
/// cast-in-place wall's 12 in top; INFERRED, no SF standard recorded).
const COPING_WIDTH_M: f64 = 0.30;

static WALL_COPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static JUNCTION_GROUND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static EDGE_BEVEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// (`--edge-bevel` / `--no-edge-bevel`) Emit a smooth quarter-round bullnose bevel
/// with face-weighted normals along the top arris of every raised street curb.
pub fn set_edge_bevel(on: bool) {
    EDGE_BEVEL.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn edge_bevel_enabled() -> bool {
    EDGE_BEVEL.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_wall_coping(on: bool) {
    WALL_COPING.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// (`--no-wall-coping`) a retaining wall behind a walk over `COPING_MIN_RISE_M`
/// stands `COPING_UPSTAND_M` proud, capped by a coping when on (default).
pub fn wall_coping() -> bool {
    WALL_COPING.load(std::sync::atomic::Ordering::Relaxed)
}

/// A bank whose run another paving cuts shorter than this at both ends is
/// drawn as a face (`bank`), game metres.
const BANK_SLIVER_M: f64 = 0.1;

/// A junction pad's fan is subdivided this far apart along its spokes when
/// it follows the ground (`junction_ground`), game metres: the 8 m terrain
/// grid's half on the 1.25 plan's metres (an INFERRED sampling of a smooth surface).
pub const JUNCTION_GROUND_STEP_M: f64 = 4.0;

pub fn set_junction_ground(on: bool) {
    JUNCTION_GROUND.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// (`--no-junction-ground`) junction pads and corners follow the ground between
/// mouths when on (default).
pub fn junction_ground() -> bool {
    JUNCTION_GROUND.load(std::sync::atomic::Ordering::Relaxed)
}

/// Geometry of one tile, ready for the GPU (positions in world metres).
#[derive(Clone, Debug, Default)]
pub struct TileMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<u32>,
    pub indices: Vec<u32>,
    /// One layer per triangle.
    pub layers: Vec<Layer>,
    /// Per vertex: distance to the kerb line on the carriageway (m), and
    /// (cc0) on a run's footway the distance across the walk from the kerb
    /// line (the renderer's sidewalk scoring grid), on a kerb face the height
    /// above the gutter flow line, on a marking its across-the-line coordinate
    /// (0..1), else -1.
    pub kerb: Vec<f32>,
    /// (`--streetscape`) Optional 32-byte per-vertex layout semantics emitted by
    /// `eo-streetscape` (`len == positions.len()` when active, empty on legacy
    /// fallback for 0 cost when `--streetscape` is off).
    pub semantics: Vec<eo_streetscape::VertexSemantics>,
    /// Temporary per-face flag marking `with_edges`-only hard paving (`wall_coping`,
    /// `--bikeways` island caps) so `paving::PavingTile` stays identical between
    /// `draw_tile(key, false)` and `draw_tile(key, true)` and never shifts ordinals.
    /// Cleared before the tile enters `mesh_cache`.
    pub(crate) edge_paving: Vec<bool>,
    /// Eligible near spans and their original vertex range, before clipping.
    pub(crate) reports: Vec<(std::ops::Range<usize>, crate::profiles::Report)>,
}

impl crate::tile_cache::HeapBytes for TileMesh {
    fn heap_bytes(&self) -> usize {
        use crate::tile_cache::vec_bytes;
        std::mem::size_of::<Self>() + vec_bytes(&self.positions) + vec_bytes(&self.normals) + vec_bytes(&self.colors) + vec_bytes(&self.indices) + vec_bytes(&self.layers) + vec_bytes(&self.kerb) + vec_bytes(&self.semantics) + vec_bytes(&self.edge_paving) + vec_bytes(&self.reports)
    }
}

impl TileMesh {
    /// Walkable stair faces at street level. Use the source tags even
    /// when the renderer does not request a semantic vertex buffer.
    pub fn stair_paving(&self) -> Vec<u32> {
        use eo_streetscape::sem_flags as flags;
        let step = flags::STAIR_TREAD | flags::STAIR_LANDING;
        let separate = flags::ELEVATED | flags::UNDERGROUND;
        if self.semantics.is_empty() || self.semantics.len() != self.positions.len() {
            return Vec::new();
        }
        let mut indices = Vec::new();
        for tri in self.indices.chunks_exact(3) {
            if tri.iter().all(|&i| {
                let f = self.semantics[i as usize].flags;
                f & step != 0 && f & separate == 0
            }) {
                indices.extend_from_slice(tri);
            }
        }
        indices
    }

    /// Give back the capacity its buffers' pushes over-allocated (a cached tile is counted by
    /// capacity, `HeapBytes`).
    pub(crate) fn shrink_to_fit(&mut self) {
        self.positions.shrink_to_fit();
        self.normals.shrink_to_fit();
        self.colors.shrink_to_fit();
        self.indices.shrink_to_fit();
        self.layers.shrink_to_fit();
        self.kerb.shrink_to_fit();
        self.semantics.shrink_to_fit();
        self.edge_paving.shrink_to_fit();
    }

    pub(crate) fn mark_edge_paving(&mut self, from_face: usize) {
        let len = self.layers.len();
        if from_face >= len {
            return;
        }
        if self.edge_paving.len() < len {
            self.edge_paving.resize(len, false);
        }
        for flag in &mut self.edge_paving[from_face..len] {
            *flag = true;
        }
    }

    #[inline]
    pub(crate) fn is_edge_paving(&self, face: usize) -> bool {
        self.edge_paving.get(face).copied().unwrap_or(false)
    }

    pub(crate) fn open_roadways(&mut self, openings: &crate::road_openings::RoadOpenings) {
        if self.indices.is_empty() || openings.is_empty() { return; }
        let (lo, hi) = self.bounds();
        if !openings.intersects_bounds(lo, hi) { return; }
        self.clip_faces(0, openings, |layer| !matches!(layer, Layer::Marking | Layer::Carriageway));
    }

    /// Clip every layer inside a hand-built site's lot opening (`set_site_openings`),
    /// including lot-internal service carriageways and markings, while leaving the
    /// public street and driveway aprons outside the lot boundary intact.
    pub(crate) fn open_site(&mut self, openings: &crate::road_openings::RoadOpenings) {
        if self.indices.is_empty() || openings.is_empty() { return; }
        let (lo, hi) = self.bounds();
        if !openings.intersects_bounds(lo, hi) { return; }
        self.clip_faces(0, openings, |_| true);
    }

    pub(crate) fn clip_faces(&mut self, first: usize, openings: &crate::road_openings::RoadOpenings, include: impl Fn(Layer) -> bool) {
        self.clip_faces_with(first, |_, layer, triangle| {
            if include(layer) { openings.clip(triangle) } else { None }
        });
    }

    pub(crate) fn clip_faces_with(&mut self, first: usize, mut clip: impl FnMut(usize, Layer, [[f32; 3]; 3]) -> Option<Vec<[crate::road_openings::Vertex; 3]>>) {
        let old = self.indices.split_off(first * 3);
        let layers = self.layers.split_off(first);
        let old_edge = if self.edge_paving.len() > first {
            self.edge_paving.split_off(first)
        } else {
            Vec::new()
        };
        for (t, (face, layer)) in old.chunks_exact(3).zip(layers).enumerate() {
            let is_edge = old_edge.get(t).copied().unwrap_or(false);
            let ids = [face[0], face[1], face[2]].map(|i| i as usize);
            let source = ids.map(|i| self.positions[i]);
            let Some(pieces) = clip(first+t, layer, source) else {
                let face_idx = self.layers.len();
                self.indices.extend_from_slice(face);
                self.layers.push(layer);
                if is_edge {
                    self.mark_edge_paving(face_idx);
                }
                continue;
            };
            for triangle in pieces {
                let positions = triangle.map(|v| v.mesh_position(source));
                let [a,b,c] = positions.map(|p| p.map(f64::from));
                if tri_area(&a,&b,&c) <= 1e-9 { continue; }
                if layer == Layer::Verge {
                    // A top face narrower than one position unit at this
                    // location collapses onto the pavement edge on the GPU.
                    let area2 = ((b[0]-a[0])*(c[2]-a[2])-(b[2]-a[2])*(c[0]-a[0])).abs();
                    let edge = [(&a,&b),(&b,&c),(&c,&a)].iter().map(|(u,v)| (u[0]-v[0]).hypot(u[2]-v[2])).fold(0.0,f64::max);
                    let ulp = positions.iter().flat_map(|p| [p[0],p[2]]).map(|q| f64::from(q.abs().next_up()-q.abs())).fold(0.0,f64::max);
                    if area2 <= edge * ulp { continue; }
                }
                let k = self.positions.len() as u32;
                let has_sem = !self.semantics.is_empty();
                for (v,p) in triangle.into_iter().zip(positions) {
                    self.positions.push(p);
                    self.normals.push(v.interpolate(ids.map(|i| self.normals[i])));
                    self.colors.push(v.color(ids.map(|i| self.colors[i])));
                    self.kerb.push(v.interpolate(ids.map(|i| [self.kerb[i]]))[0]);
                    if has_sem {
                        self.semantics.push(self.semantics[ids[0]]);
                    }
                }
                let face_idx = self.layers.len();
                self.indices.extend_from_slice(&[k, k+1, k+2]);
                self.layers.push(layer);
                if is_edge {
                    self.mark_edge_paving(face_idx);
                }
            }
        }
    }

    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &self.positions {
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        (mn, mx)
    }

    fn vert(&mut self, p: [f64; 3], n: [f64; 3], c: [u8; 3]) -> u32 {
        self.positions.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        self.normals.push([n[0] as f32, n[1] as f32, n[2] as f32]);
        self.colors.push(rgba(c));
        self.kerb.push(-1.0);
        (self.positions.len() - 1) as u32
    }

    /// `quad`, recording each vertex's distance to the kerb line.
    fn quad_kerb(&mut self, layer: Layer, p: [[f64; 3]; 4], c: [[u8; 3]; 4], kerb: [f32; 4]) {
        self.quad_kerb_face(layer, p, c, None, kerb);
    }

    /// `quad` facing `face_ref`, recording a per-vertex coordinate in `kerb`
    /// (a kerb face's height above the gutter flow line).
    fn quad_kerb_face(&mut self, layer: Layer, p: [[f64; 3]; 4], c: [[u8; 3]; 4], face_ref: Option<[f64; 2]>, kerb: [f32; 4]) {
        let first = self.positions.len();
        self.quad(layer, p, c, face_ref);
        if self.positions.len() == first + 4 {
            self.kerb[first..first + 4].copy_from_slice(&kerb);
            // (`--edge-bevel`) Quarter-round bullnose chamfer along the curb's upper arris
            // with face-weighted normals (face -> 45 deg -> top) so every curb catches sunlit rim highlights.
            if edge_bevel_enabled() && layer == Layer::CurbFace && kerb[2] >= 0.08 && kerb[3] >= 0.08 {
                if let Some(n) = quad_normal(&p, face_ref) {
                    let hn_len = n[0].hypot(n[2]);
                    if hn_len > 0.5 {
                        let (nx, nz) = (n[0] / hn_len, n[2] / hn_len);
                        let n_face = [nx, 0.0, nz];
                        let n_mid = norm([nx * 0.76, 0.65, nz * 0.76]);
                        let n_top = [0.0, 1.0, 0.0];
                        let top_a = p[3];
                        let top_b = p[2];
                        let shift = |q: [f64; 3], out: f64, dy: f64| [q[0] + nx * out, q[1] + dy, q[2] + nz * out];
                        let lo_a = shift(top_a, 0.0015, -0.022);
                        let lo_b = shift(top_b, 0.0015, -0.022);
                        let md_a = shift(top_a, 0.0065, -0.003);
                        let md_b = shift(top_b, 0.0065, -0.003);
                        let hi_a = shift(top_a, -0.022, 0.003);
                        let hi_b = shift(top_b, -0.022, 0.003);
                        let c_bevel = [c[3], c[2], c[2], c[3]];
                        let f1 = self.positions.len();
                        self.quad_smooth(Layer::CurbFace, [lo_a, lo_b, md_b, md_a], [n_face, n_face, n_mid, n_mid], c_bevel);
                        if self.positions.len() == f1 + 4 {
                            self.kerb[f1..f1 + 4].copy_from_slice(&[kerb[3], kerb[2], kerb[2], kerb[3]]);
                        }
                        let f2 = self.positions.len();
                        self.quad_smooth(Layer::CurbTop, [md_a, md_b, hi_b, hi_a], [n_mid, n_mid, n_top, n_top], c_bevel);
                        if self.positions.len() == f2 + 4 {
                            self.kerb[f2..f2 + 4].copy_from_slice(&[kerb[3], kerb[2], kerb[2], kerb[3]]);
                        }
                    }
                }
            }
        }
    }

    /// A planar-ish quad a b c d (in order round it), one flat normal facing up
    /// (or, for a vertical face, toward `face_ref`). Degenerate quads are dropped.
    pub(crate) fn quad(&mut self, layer: Layer, p: [[f64; 3]; 4], c: [[u8; 3]; 4], face_ref: Option<[f64; 2]>) {
        let n = quad_normal(&p, face_ref);
        let Some(n) = n else { return };
        let base = self.positions.len() as u32;
        for k in 0..4 {
            self.vert(p[k], n, c[k]);
        }
        let area1 = tri_area(&p[0], &p[1], &p[2]);
        let area2 = tri_area(&p[0], &p[2], &p[3]);
        if area1 > 1e-9 {
            self.indices.extend_from_slice(&[base, base + 1, base + 2]);
            self.layers.push(layer);
        }
        if area2 > 1e-9 {
            self.indices.extend_from_slice(&[base, base + 2, base + 3]);
            self.layers.push(layer);
        }
    }

    /// A quad with explicit per-vertex upward normals (used on subdivided
    /// curb-ramp flares so wet specular transitions smoothly without a flat
    /// pinched triangle crease).
    fn quad_smooth(&mut self, layer: Layer, p: [[f64; 3]; 4], n: [[f64; 3]; 4], c: [[u8; 3]; 4]) {
        let area1 = tri_area(&p[0], &p[1], &p[2]);
        let area2 = tri_area(&p[0], &p[2], &p[3]);
        if area1 <= 1e-9 && area2 <= 1e-9 {
            return;
        }
        let base = self.positions.len() as u32;
        for k in 0..4 {
            self.vert(p[k], norm(n[k]), c[k]);
        }
        if area1 > 1e-9 {
            self.indices.extend_from_slice(&[base, base + 1, base + 2]);
            self.layers.push(layer);
        }
        if area2 > 1e-9 {
            self.indices.extend_from_slice(&[base, base + 2, base + 3]);
            self.layers.push(layer);
        }
    }

    /// `tri`, recording each vertex's across-the-marking coordinate (a
    /// marking's wear mask reads it; -1, `tri`'s, reads as worn away).
    pub(crate) fn tri_kerb(&mut self, layer: Layer, p: [[f64; 3]; 3], c: [[u8; 3]; 3], kerb: [f32; 3]) {
        let first = self.positions.len();
        self.tri(layer, p, c);
        if self.positions.len() == first + 3 {
            self.kerb[first..first + 3].copy_from_slice(&kerb);
        }
    }

    pub(crate) fn tri(&mut self, layer: Layer, p: [[f64; 3]; 3], c: [[u8; 3]; 3]) {
        if tri_area(&p[0], &p[1], &p[2]) <= 1e-9 {
            return;
        }
        let e1 = sub(p[1], p[0]);
        let e2 = sub(p[2], p[0]);
        let mut n = cross(e1, e2);
        if n[1] < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        let n = norm(n);
        let base = self.positions.len() as u32;
        for k in 0..3 {
            self.vert(p[k], n, c[k]);
        }
        self.indices.extend_from_slice(&[base, base + 1, base + 2]);
        self.layers.push(layer);
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l < 1e-12 { [0.0, 1.0, 0.0] } else { [v[0] / l, v[1] / l, v[2] / l] }
}
pub(crate) fn tri_area(a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> f64 {
    let n = cross(sub(*b, *a), sub(*c, *a));
    0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
}
fn quad_normal(p: &[[f64; 3]; 4], face_ref: Option<[f64; 2]>) -> Option<[f64; 3]> {
    // Newell normal.
    let mut n = [0.0; 3];
    for i in 0..4 {
        let (a, b) = (p[i], p[(i + 1) % 4]);
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if l < 1e-10 {
        return None;
    }
    let mut n = [n[0] / l, n[1] / l, n[2] / l];
    match face_ref {
        Some(r) => {
            if n[0] * r[0] + n[2] * r[1] < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
        }
        None => {
            if n[1] < 0.0 {
                n = [-n[0], -n[1], -n[2]];
            }
        }
    }
    Some(n)
}

#[inline]
fn p3(xz: [f64; 2], y: f64) -> [f64; 3] {
    [xz[0], y, xz[1]]
}

/// Per-entry construction resolved once: stations, datums, kept spans, ramps.
#[derive(Clone, Debug, Default)]
pub struct EntryGeom {
    pub(crate) shared_ends: [bool; 2],
    pub(crate) driveways: Option<Box<crate::driveway::Driveways>>,
    pub stations: Vec<Frame>,
    pub datums: Vec<f64>,
    pub keep: Vec<bool>,
    /// Kerb depression (0 full kerb .. 1 ramp lip) per station, [left, right].
    pub dep: [Vec<f64>; 2],
    /// (`seams`) the carriageway's drawn lateral interval per station, -half..half
    /// where it is drawn whole; empty where no station is clipped.
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    /// (`seams`) when whole-lane snapping pulls `lo`/`hi` inward from the busier
    /// road's edge to avoid leaving an undrivable partial-lane sliver, these hold
    /// the raw clipped boundary so the snapped-off wedge is paved as a raised
    /// concrete gore/median instead of an open gap; empty where none.
    pub seam_gore_lo: Vec<f64>,
    pub seam_gore_hi: Vec<f64>,
    /// (`seams`) the datums were moved to meet a busier run's surface.
    pub seamed: bool,
    /// (`seams`) a run clipped by a busier one at another level: the busier
    /// surface at each station's [lo, hi] clipped edge (NaN where not), a
    /// face drawn between the two along the seam; empty where none.
    pub face_lo: Vec<f64>,
    pub face_hi: Vec<f64>,
    /// (`seams`) each side's [left, right] drawn walk width per station
    /// (a busier run's walk alongside takes the rest; empty where whole),
    /// and its outer edge's height where it meets that walk (NaN where its own).
    pub walk_w: [Vec<f64>; 2],
    pub walk_y: [Vec<f64>; 2],
}

impl EntryGeom {
    /// The drawn lateral interval at station `i` of a run `half` wide.
    pub fn clip(&self, i: usize, half: f64) -> (f64, f64) {
        if self.lo.is_empty() { (-half, half) } else { (self.lo[i], self.hi[i]) }
    }

    /// The drawn lateral interval at arc length `s` (the narrower of its span's two stations).
    pub fn clip_at(&self, s: f64, half: f64) -> (f64, f64) {
        if self.lo.is_empty() || self.stations.len() < 2 {
            return (-half, half);
        }
        let k = self.stations.partition_point(|f| f.s <= s).clamp(1, self.stations.len() - 1);
        (self.lo[k - 1].max(self.lo[k]), self.hi[k - 1].min(self.hi[k]))
    }

    /// Side `k`'s walk width at station `i` of a run whose walk is `walk` there (`seams`).
    pub fn walk_at(&self, k: usize, i: usize, walk: f64) -> f64 {
        self.walk_w[k].get(i).map_or(walk, |&w| w.min(walk))
    }

    /// Side `k`'s walk was narrowed to a busier walk at station `i` (`seams`).
    pub fn walk_met(&self, k: usize, i: usize, walk: f64) -> bool {
        self.walk_w[k].get(i).is_some_and(|&w| w < walk - 1e-3)
    }

    /// Side `k` (0 the +normal side, 1 the other) of span `i` is clipped: the
    /// busier run's carriageway lies there, and no kerb, footway or bank is drawn.
    pub fn side_clipped(&self, i: usize, k: usize, half: f64) -> bool {
        if self.lo.is_empty() {
            return false;
        }
        let edge = |j: usize| if k == 0 { self.hi[j] < half - 1e-3 } else { self.lo[j] > -half + 1e-3 };
        edge(i) || edge(i + 1)
    }
}

impl EntryGeom {
    /// Clipping a neighbouring strip can insert vertices along the shared
    /// edge. At city-scale f32 coordinates those vertices may round to
    /// opposite sides of the edge. Overlap the two paved sections by one
    /// position unit on each side before converting their triangles to f32.
    fn paving_frame(&self, i: usize) -> Frame {
        let mut f = self.stations[i];
        let sign = if i == 0 && self.shared_ends[0] { -1.0 }
            else if i + 1 == self.stations.len() && self.shared_ends[1] { 1.0 }
            else { return f };
        let magnitude = f.x.abs().max(f.z.abs()) as f32;
        let shift = sign * f64::from(magnitude.next_up() - magnitude);
        f.x += shift * f.tx;
        f.z += shift * f.tz;
        f
    }
}

/// `depAt` of `emitSegment` / the ring: depression across a window list at parameter `v`.
pub fn dep_at(wins: &[RampWin], v: f64) -> f64 {
    let mut best: f64 = 0.0;
    for w in wins {
        if v > w.lo - 1e-9 && v < w.hi + 1e-9 {
            return 1.0;
        }
        if v >= w.flare_lo && v < w.lo && w.lo - w.flare_lo > 1e-9 {
            best = best.max((v - w.flare_lo) / (w.lo - w.flare_lo));
        } else if v > w.hi && v <= w.flare_hi && w.flare_hi - w.hi > 1e-9 {
            best = best.max((w.flare_hi - v) / (w.flare_hi - w.hi));
        }
    }
    best.clamp(0.0, 1.0)
}

impl StreetWorld {
    pub(crate) fn traffic_ribbon(&self, entry: usize, start: f64, end: f64) -> Option<eo_data::sim_source::TrafficRibbon> {
        use eo_data::sim_source::TrafficRibbon;

        let geom = &self.geoms[entry];
        let half = self.plan.entries[entry].half;
        let offsets = geom.section_offsets(&self.o, half);
        let row = |i| {
            let frame = geom.paving_frame(i);
            offsets.iter().map(move |&u| p3(frame.at(u), geom.pavement_y(&self.o, i, u, half)).map(|v| v as f32))
        };
        let mut runs: Vec<Vec<[f32; 3]>> = Vec::new();
        let mut previous = None;
        for (i, _) in geom.stations.windows(2).zip(&geom.keep).enumerate().filter(|&(_, (stations, &keep))| {
            keep && stations[0].s < end && stations[1].s > start
        }) {
            if previous != i.checked_sub(1) || runs.is_empty() {
                runs.push(row(i).collect());
            }
            // Retain an entire drawn span when it crosses a source-way
            // split. Cutting its rows again would move the quad diagonal.
            runs.last_mut().unwrap().extend(row(i + 1));
            previous = Some(i);
        }
        (!runs.is_empty()).then_some(TrafficRibbon { columns: offsets.len(), runs })
    }

    /// a run's carriageway tint (class hex x segment jitter x the
    /// street's age bleach, street-surface-age.js) and its footway tint (the
    /// per-street pour jitter), as `emitSegment` writes them.
    fn run_tints(&self, ei: usize) -> ([u8; 3], [u8; 3]) {
        let e = &self.plan.entries[ei];
        let seg = &self.city.segments[e.road];
        let m = crate::material::StreetMaterial::get();
        // (`--market-brick`) a surveyed brick footway's tint (special_paving).
        let walk = if self.brick_walk(ei) { m.brick_tint(&seg.id, seg.street_id.as_deref()) } else { m.footway_tint(&seg.id, seg.street_id.as_deref()) };
        (m.carriageway_tint(&seg.id, seg.street_id.as_deref(), &e.highway), walk)
    }

    /// Kerb top at a station with depression `dep`: the full kerb at 0, the
    /// gutter invert (+ lip and lift) at 1.
    fn kerb_y(&self, datum: f64, dep: f64) -> f64 {
        let o = &self.o;
        let full = o.curb_top_y(datum);
        let lip = datum - o.gutter_depth + o.ramp_lip_height + o.ramp_lift;
        full + (lip - full) * dep
    }

    /// How far back from the kerb line the ramp (or the kerb top) reaches.
    fn ramp_reach(&self, dep: f64) -> f64 {
        self.o.curb_top_width + dep * self.o.ramp_run
    }

    /// The bank foot at plan point `foot` (`bankFootY` on open ground): the
    /// carpet the terrain mesh draws there, less `vergeUndercut`, so the bank
    /// runs into the ground instead of meeting it coplanar. Where the drop is
    /// over `vergeMaxDrop` the JS stands a retaining wall (not ported); the bank
    /// is carried down to the ground instead, steeper, so nothing hangs.
    fn bank_foot_y(&self, foot: [f64; 2], edge_y: f64, own: Option<usize>) -> f64 {
        let mut y = self.edge_ground(foot[0], foot[1]) - self.o.verge_undercut;
        // bankFootY: a foot landing on another street's paving stops just under
        // that street's walk level (its 0.03 m tuck), never above its own edge.
        if let Some(walk) = self.walk_level_beside(foot[0], foot[1], own) {
            y = y.max(edge_y.min(walk - 0.03));
        }
        // a bank never climbs over another street's paving (walk or
        // frontage). Where the ground is above that paving (an uphill bank
        // landing on it, the tan wedge at building corners), the foot is
        // tucked under the paving instead. The JS rejects these intersections
        // in its own admission pass (`bankFootY`'s note; not ported).
        if let Some(pave) = self.paving_level_beside(foot[0], foot[1], own) {
            y = y.min(pave - 0.03);
        }
        y
    }

    /// One bank strip between two outer rail points, outward along `out`.
    /// When `paved_walk` is true and `self.o.urban_curb_edges` is enabled,
    /// closes onto lower ground with a vertical concrete `Layer::CurbFace`
    /// retaining edge instead of projecting a sloped `Layer::Verge` wedge.
    /// (`--sidewalk-blend` on: `bank_blended` closes the edge instead.)
    #[allow(clippy::too_many_arguments)]
    fn bank(&self, m: &mut TileMesh, own: Option<usize>, a: [f64; 2], ay: f64, a_out: [f64; 2], b: [f64; 2], by: f64, b_out: [f64; 2], paved_walk: bool) {
        if self.o.underpass_bridge_fix {
            let (tx, tz) = (b[0] - a[0], b[1] - a[1]);
            let ua = self.higher_parallel_carriageway(a[0], a[1], ay, tx, tz, a_out[0], a_out[1], 14.5, 0.85, own);
            let ub = self.higher_parallel_carriageway(b[0], b[1], by, tx, tz, b_out[0], b_out[1], 14.5, 0.85, own);
            if ua.is_some() || ub.is_some() {
                // Suppress uphill `Layer::Verge` spikes & protruding coping underneath a
                // parallel higher frontage carriageway (`Δy > 1.0 m`). When `eo-structures`
                // owns the trench retaining wall on this approach (`stub_walls`), keep only a
                // clean buried curb-back seal so there is zero double-walling; otherwise close
                // vertically with `CurbFace` strictly below the upper carriageway edge.
                let is_struct_stub = self.o.structures.is_some()
                    && own.is_some_and(|ei| {
                        let e = &self.plan.entries[ei];
                        e.structure_ends.iter().any(Option::is_some) || !e.structure_ramps.is_empty()
                    });
                let inward = [-(a_out[0] + b_out[0]), -(a_out[1] + b_out[1])];
                if is_struct_stub {
                    let out = [a_out[0] + b_out[0], a_out[1] + b_out[1]];
                    m.quad(
                        Layer::CurbFace,
                        [p3(a, ay), p3(b, by), p3(b, by - RETAINING_TUCK_M), p3(a, ay - RETAINING_TUCK_M)],
                        [CURB_FACE(); 4],
                        Some(out),
                    );
                    return;
                }
                let cap_y = |u: Option<(f64, f64)>, p: [f64; 2], y: f64, out: [f64; 2]| {
                    let g = self.edge_ground(p[0] + out[0] * 0.3, p[1] + out[1] * 0.3);
                    match u {
                        Some((_, uy)) => g.min(uy - 0.05).max(y),
                        None => g.max(y),
                    }
                };
                let (ta, tb) = (cap_y(ua, a, ay, a_out), cap_y(ub, b, by, b_out));
                if ta > ay + 0.02 || tb > by + 0.02 {
                    m.quad(
                        Layer::CurbFace,
                        [p3(a, ay - RETAINING_TUCK_M), p3(b, by - RETAINING_TUCK_M), p3(b, tb), p3(a, ta)],
                        [CURB_FACE(); 4],
                        Some(inward),
                    );
                }
                return;
            }
            // Downhill edge overlooking a sunken trench or lower parallel road (`Δy > 1.0 m`,
            // e.g. upper frontage road or bridge-junction corner return overlooking an underpass
            // approach): close with a crisp vertical concrete `CurbFace` retaining wall instead
            // of projecting sloped `Layer::Verge` triangles down into the trench.
            let is_raised_stub = self.o.structures.is_some()
                && own.is_some_and(|ei| {
                    let e = &self.plan.entries[ei];
                    (e.structure_ends.iter().any(Option::is_some) || !e.structure_ramps.is_empty())
                        && (ay > self.ground(a[0], a[1]) + self.o.road_lift + 0.25
                            || by > self.ground(b[0], b[1]) + self.o.road_lift + 0.25)
                });
            let trench_drop = |p: [f64; 2], y: f64, out: [f64; 2]| -> Option<f64> {
                let mut best: Option<f64> = None;
                let raw_g0 = self.ground(p[0], p[1]);
                for step_i in 1..=12 {
                    let s = step_i as f64 * 0.5;
                    let q = [p[0] + out[0] * s, p[1] + out[1] * s];
                    if let Some(cf) = self.cut_floor(q[0], q[1]) {
                        if cf < y - 0.8 {
                            best = Some(best.map_or(cf, |prev| prev.min(cf)));
                        }
                    }
                    if let Some(lv) = self.paving_level_beside(q[0], q[1], own) {
                        if lv < y - 1.0 {
                            best = Some(best.map_or(lv, |prev| prev.min(lv)));
                        }
                    }
                    // Retain sheer trench drops (> verge_max_drop + 0.8 m within 4 m),
                    // while leaving raised structure approach embankments over flat ground
                    // free to emit their normal embankment verge banks.
                    if s <= 4.0 && (!is_raised_stub || raw_g0 - self.ground(q[0], q[1]) > 1.0) {
                        let g = self.edge_ground(q[0], q[1]);
                        if y - g > self.o.verge_max_drop + 0.8 {
                            best = Some(best.map_or(g, |prev| prev.min(g)));
                        }
                    }
                }
                if let Some((_, lv)) = self.lower_parallel_carriageway(p[0], p[1], y, tx, tz, out[0], out[1], 14.5, 0.85, own) {
                    best = Some(best.map_or(lv, |prev| prev.min(lv)));
                }
                best
            };
            let (da, db) = (trench_drop(a, ay, a_out), trench_drop(b, by, b_out));
            if da.is_some() || db.is_some() {
                let down = |d: Option<f64>, p: [f64; 2], y: f64| {
                    let g = self.edge_ground(p[0], p[1]);
                    d.unwrap_or(g).min(g).min(y) - RETAINING_TUCK_M
                };
                let (ba, bb) = (down(da, a, ay), down(db, b, by));
                let face = [a_out[0] + b_out[0], a_out[1] + b_out[1]];
                m.quad(Layer::CurbFace, [p3(a, ay), p3(b, by), p3(b, bb), p3(a, ba)], [CURB_FACE(); 4], Some(face));
                return;
            }
        }
        if self.o.sidewalk_blend {
            self.bank_blended(m, own, a, ay, a_out, b, by, b_out);
            return;
        }
        let foot = |p: [f64; 2], y: f64, out: [f64; 2]| {
            let carpet = self.edge_ground(p[0], p[1]);
            let drop = y - (carpet - self.o.verge_undercut);
            let mut reach = self.o.graded_bank_reach(drop);
            // a bank stops where another street's paving starts
            // below it (two streets meeting at different levels): it falls
            // there as a steep face, tucked under that paving, instead of
            // sloping out over it (the wedge over the paving). The JS rejects
            // such a bank in its admission pass and stands a retaining wall
            // where the drop is large; neither is ported.
            let step = 0.25;
            let mut s = step * 0.5;
            while s < reach {
                let q = [p[0] + out[0] * s, p[1] + out[1] * s];
                if let Some(level) = self.paving_level_beside(q[0], q[1], own) {
                    if level < y - 0.05 {
                        reach = (s - step * 0.5).max(0.05);
                        let fp = [p[0] + out[0] * reach, p[1] + out[1] * reach];
                        return (fp, level - 0.03);
                    }
                }
                s += step;
            }
            let fp = [p[0] + out[0] * reach, p[1] + out[1] * reach];
            (fp, self.bank_foot_y(fp, y, own))
        };
        // where this bank's run meets another street's paving standing
        // more than one kerb face (`RETAINING_EDGE_MIN_RISE_M`, the SF
        // 6 in curb) below the walk edge, the JS closes the step with a
        // vertical face in its `retaining` layer (drawn in the kerb face's
        // concrete, `layers.retaining.extra` = the curb-face kind): "a walk
        // further off is a step a face closes, as a retaining edge separates
        // two walks that far apart" (street-surface-v2.js, the plaza and
        // retaining-edge rules). The face stands on the walk's own outer
        // vertices, from the walk edge down under the lower paving, so no
        // sloped bank face (the tan wedge) is drawn over that paving.
        let lower = |p: [f64; 2], y: f64, out: [f64; 2]| -> Option<f64> {
            let step = 0.25;
            let mut s = step * 0.5;
            let reach = self.o.graded_bank_reach(y - (self.edge_ground(p[0], p[1]) - self.o.verge_undercut)).max(step);
            while s < reach {
                let q = [p[0] + out[0] * s, p[1] + out[1] * s];
                if let Some(level) = self.paving_level_beside(q[0], q[1], own) {
                    if level < y - self.o.curb_face_height {
                        return Some(level);
                    }
                }
                s += step;
            }
            None
        };
        // THE RETAINING EDGE (retaining-edge.js `retainingRiseAt`, the
        // street verge's rule): open ground standing more than one kerb face
        // (`RETAINING_EDGE_MIN_RISE_M`) above the back of the walk is held by
        // a wall standing on the footway's own outer vertices, its top at that
        // ground, its foot buried `RETAINING_WALL_TUCK_M` under the walk edge;
        // no bank is drawn on a span that touches it. (Before: the bank graded
        // up into that ground as a steep tan face, the wedge against building
        // bases on the uphill side of a street.)
        let rise = |p: [f64; 2], y: f64, out: [f64; 2]| -> Option<f64> {
            let q = [p[0] + out[0] * 0.3, p[1] + out[1] * 0.3];
            let g = self.edge_ground(q[0], q[1]);
            (g - y > self.o.curb_face_height).then_some(g)
        };
        let (ra, rb) = (rise(a, ay, a_out), rise(b, by, b_out));
        if ra.is_some() || rb.is_some() {
            let (ta, tb) = (ra.unwrap_or(ay).max(ay), rb.unwrap_or(by).max(by));
            let inward = [-(a_out[0] + b_out[0]), -(a_out[1] + b_out[1])];
            // (`wall_coping`) a wall of some height stands a little proud of the
            // ground it holds, capped by a coping run back over that ground, and
            // closed behind down into it (not a bare face flush with the turf)
            let (a2, b2) = ([a[0] + a_out[0] * COPING_WIDTH_M, a[1] + a_out[1] * COPING_WIDTH_M], [b[0] + b_out[0] * COPING_WIDTH_M, b[1] + b_out[1] * COPING_WIDTH_M]);
            let cope = self.o.pavement_repairs
                && wall_coping()
                && (ta - ay).max(tb - by) > COPING_MIN_RISE_M
                && !self.buildings.contains(a2[0], a2[1])
                && !self.buildings.contains(b2[0], b2[1]);
            let (ca, cb) = if cope { (ta + COPING_UPSTAND_M, tb + COPING_UPSTAND_M) } else { (ta, tb) };
            m.quad(Layer::CurbFace, [p3(a, ay - RETAINING_TUCK_M), p3(b, by - RETAINING_TUCK_M), p3(b, cb), p3(a, ca)], [CURB_FACE(); 4], Some(inward));
            if cope {
                let first_coping = m.layers.len();
                m.quad(Layer::CurbTop, [p3(a, ca), p3(b, cb), p3(b2, cb), p3(a2, ca)], [CURB_TOP(); 4], None);
                m.mark_edge_paving(first_coping);
                let back = |p: [f64; 2], top: f64| (self.edge_ground(p[0], p[1]) - self.o.verge_undercut).min(top) - RETAINING_TUCK_M;
                let out = [a_out[0] + b_out[0], a_out[1] + b_out[1]];
                m.quad(Layer::CurbFace, [p3(a2, ca), p3(b2, cb), p3(b2, back(b2, cb)), p3(a2, back(a2, ca))], [CURB_FACE(); 4], Some(out));
            }
            return;
        }
        // a bank whose run would reach a building (a walk standing over
        // the lower ground beside a building's base, the wedge in
        // sidewalk_walk frame 195) is closed the same way, a face on the walk's
        // outer vertices down under the ground, so no sloped verge face lies
        // against the facade.
        let into_building = |p: [f64; 2], y: f64, out: [f64; 2]| -> bool {
            let drop = y - (self.edge_ground(p[0], p[1]) - self.o.verge_undercut);
            if drop <= self.o.curb_face_height {
                return false;
            }
            let reach = self.o.graded_bank_reach(drop);
            let mut s = 0.0;
            while s <= reach + 1e-6 {
                if self.buildings.contains(p[0] + out[0] * s, p[1] + out[1] * s) {
                    return true;
                }
                s += 0.25;
            }
            false
        };
        let (mut la, mut lb) = (lower(a, ay, a_out), lower(b, by, b_out));
        let into_promenade = self.o.pavement_repairs && (self.promenade_ahead(a, a_out) || self.promenade_ahead(b, b_out));
        if into_building(a, ay, a_out) || into_building(b, by, b_out) || into_promenade {
            la = Some(la.unwrap_or_else(|| self.edge_ground(a[0], a[1]) - self.o.verge_undercut));
            lb = Some(lb.unwrap_or_else(|| self.edge_ground(b[0], b[1]) - self.o.verge_undercut));
        }
        if la.is_some() || lb.is_some() {
            let tuck = |l: Option<f64>, p: [f64; 2], y: f64| l.unwrap_or_else(|| self.bank_foot_y(p, y, own)).min(y) - RETAINING_TUCK_M;
            let (ba, bb) = (tuck(la, a, ay), tuck(lb, b, by));
            let face = [a_out[0] + b_out[0], a_out[1] + b_out[1]];
            m.quad(Layer::CurbFace, [p3(a, ay), p3(b, by), p3(b, bb), p3(a, ba)], [CURB_FACE(); 4], Some(face));
            return;
        }
        if self.o.urban_curb_edges && paved_walk {
            let down = |p: [f64; 2], y: f64| (self.edge_ground(p[0], p[1]) - self.o.verge_undercut).min(y) - RETAINING_TUCK_M;
            let face = [a_out[0] + b_out[0], a_out[1] + b_out[1]];
            m.quad(Layer::CurbFace, [p3(a, ay), p3(b, by), p3(b, down(b, by)), p3(a, down(a, ay))], [CURB_FACE(); 4], Some(face));
            return;
        }
        let (fa, fay) = foot(a, ay, a_out);
        let (fb, fby) = foot(b, by, b_out);
        // (`street_ground` on) a bank cut back to nothing at both ends by
        // another street's paving starting at the walk's edge is a face down
        // under that paving, not a sliver of verge lying over it.
        let span = |p: [f64; 2], f: [f64; 2]| (f[0] - p[0]).hypot(f[1] - p[1]);
        if self.o.pavement_repairs && crate::ground::street_ground_on() && span(a, fa) < BANK_SLIVER_M && span(b, fb) < BANK_SLIVER_M {
            let face = [a_out[0] + b_out[0], a_out[1] + b_out[1]];
            m.quad(Layer::CurbFace, [p3(a, ay), p3(b, by), p3(b, fby.min(by) - RETAINING_TUCK_M), p3(a, fay.min(ay) - RETAINING_TUCK_M)], [CURB_FACE(); 4], Some(face));
            return;
        }
        let edge = tone(VERGE(), 1.15);
        m.quad(Layer::Verge, [p3(a, ay), p3(b, by), p3(fb, fby), p3(fa, fay)], [edge, edge, VERGE(), VERGE()], None);
    }

    /// (`--sidewalk-blend`) Walkable sidewalk-to-ground blending & overlap-free attachment for
    /// default (`!streetscape`) street tiles:
    /// - Steep uphill cuts (`> curb_face_height`) retain crisp vertical `Layer::CurbFace` walls.
    /// - Steep open-ground drops (`> verge_max_drop`) retain crisp vertical `Layer::CurbFace` walls.
    /// - Adjacent buildings within frontage reach receive flush `Layer::Sidewalk` concrete closure
    ///   (never a 0.5–1.2 m vertical cliff into a pit in front of the building).
    /// - Nearby lower paving within `curb_face_height` closes only the shallow step down to the
    ///   adjacent paving (never dangling `RETAINING_TUCK_M` down into an open plaza).
    /// - Flanked urban plazas, inter-sidewalk gaps, transit entrances, and building setbacks omit
    ///   downward-diving verge trenches and vertical cliffs so `ground_overlay` stitches the entire
    ///   plaza seamlessly flush to the surrounding sidewalks.
    /// - Open parks and unbuilt ground emit smooth walkable graded aprons (`slope <= verge_grade_tan`,
    ///   preferring `ideal_grade_tan`) flush to `drawn_open_ground` with zero `verge_undercut`.
    #[allow(clippy::too_many_arguments)]
    fn bank_blended(&self, m: &mut TileMesh, own: Option<usize>, a: [f64; 2], ay: f64, a_out: [f64; 2], b: [f64; 2], by: f64, b_out: [f64; 2]) {
        let curb_h = self.o.curb_face_height;
        let verge_grade_tan = self.o.verge_grade_tan.max(1e-3);
        let ideal_grade_tan = (verge_grade_tan * 0.65).max(self.o.ramp_running_slope_max);
        let verge_min_reach = self.o.verge_min_reach.max(0.05);
        let verge_max_drop = self.o.verge_max_drop.max(curb_h);
        let max_blend_reach = (verge_max_drop / verge_grade_tan).max(self.o.verge_reach);
        let step = self.o.frontage_step.max(0.05);
        let probe = self.o.walk_probe_m.max(step);
        let embed = self.o.foundation_embed_m.max(0.05);
        let face_out = [a_out[0] + b_out[0], a_out[1] + b_out[1]];
        let face_in = [-face_out[0], -face_out[1]];

        // 1. Steep uphill cut (`> curb_face_height` behind the walk): crisp uphill retaining wall.
        let rise = |p: [f64; 2], y: f64, out: [f64; 2]| -> Option<f64> {
            let q = [p[0] + out[0] * probe, p[1] + out[1] * probe];
            let g = self.edge_ground(q[0], q[1]);
            (g - y > curb_h).then_some(g)
        };
        let (ra, rb) = (rise(a, ay, a_out), rise(b, by, b_out));
        if ra.is_some() || rb.is_some() {
            let (ta, tb) = (ra.unwrap_or(ay).max(ay), rb.unwrap_or(by).max(by));
            let (a2, b2) = ([a[0] + a_out[0] * COPING_WIDTH_M, a[1] + a_out[1] * COPING_WIDTH_M], [b[0] + b_out[0] * COPING_WIDTH_M, b[1] + b_out[1] * COPING_WIDTH_M]);
            let cope = self.o.pavement_repairs
                && wall_coping()
                && (ta - ay).max(tb - by) > COPING_MIN_RISE_M
                && !self.buildings.contains(a2[0], a2[1])
                && !self.buildings.contains(b2[0], b2[1]);
            let (ca, cb) = if cope { (ta + COPING_UPSTAND_M, tb + COPING_UPSTAND_M) } else { (ta, tb) };
            m.quad(Layer::CurbFace, [p3(a, ay - RETAINING_TUCK_M), p3(b, by - RETAINING_TUCK_M), p3(b, cb), p3(a, ca)], [CURB_FACE(); 4], Some(face_in));
            if cope {
                let first_coping = m.layers.len();
                m.quad(Layer::CurbTop, [p3(a, ca), p3(b, cb), p3(b2, cb), p3(a2, ca)], [CURB_TOP(); 4], None);
                m.mark_edge_paving(first_coping);
                let back = |p: [f64; 2], top: f64| (self.edge_ground(p[0], p[1]) - self.o.verge_undercut).min(top) - RETAINING_TUCK_M;
                m.quad(Layer::CurbFace, [p3(a2, ca), p3(b2, cb), p3(b2, back(b2, cb)), p3(a2, back(a2, ca))], [CURB_FACE(); 4], Some(face_out));
            }
            return;
        }

        let qa0 = [a[0] + a_out[0] * probe, a[1] + a_out[1] * probe];
        let qb0 = [b[0] + b_out[0] * probe, b[1] + b_out[1] * probe];
        let ga0 = self.drawn_open_ground(qa0[0], qa0[1]);
        let gb0 = self.drawn_open_ground(qb0[0], qb0[1]);
        let drop_a0 = ay - ga0;
        let drop_b0 = by - gb0;

        // 2. Check if another same-level street's paving sits directly outside this edge.
        let level_gap = crate::ground::level_gap_m();
        let near_pave = |p: [f64; 2], y: f64, out: [f64; 2]| -> Option<(f64, f64)> {
            let mut s = step * 0.5;
            while s <= verge_min_reach.max(probe * 2.0) + 1e-6 {
                let q = [p[0] + out[0] * s, p[1] + out[1] * s];
                if let Some(lv) = self.paving_level_beside(q[0], q[1], own) {
                    if (y - lv).abs() < level_gap {
                        return Some((s, lv));
                    }
                }
                s += step;
            }
            None
        };
        let (pa, pb) = (near_pave(a, ay, a_out), near_pave(b, by, b_out));
        if let (Some((_, lva)), Some((_, lvb))) = (pa, pb) {
            let step_a = (ay - lva).max(0.0);
            let step_b = (by - lvb).max(0.0);
            // Flush or shallow step into adjacent sidewalk/curb: close only down to the adjacent
            // paving (never `RETAINING_TUCK_M` down into bare ground!).
            if step_a.max(step_b) > 0.03 {
                let tuck = 0.02;
                let ba = (lva - tuck).min(ay);
                let bb = (lvb - tuck).min(by);
                m.quad(Layer::CurbFace, [p3(a, ay), p3(b, by), p3(b, bb), p3(a, ba)], [CURB_FACE(); 4], Some(face_out));
            }
            return;
        }

        // 3. Steep drop (> verge_max_drop) right outside the walk: crisp downward retaining wall.
        if drop_a0 > verge_max_drop || drop_b0 > verge_max_drop {
            let ba = (ga0 - embed).min(ay - curb_h);
            let bb = (gb0 - embed).min(by - curb_h);
            m.quad(Layer::CurbFace, [p3(a, ay), p3(b, by), p3(b, bb), p3(a, ba)], [CURB_FACE(); 4], Some(face_out));
            return;
        }

        // 4. Adjacent building within frontage reach (not a sheer drop): bridge flush with concrete
        //    instead of emitting a vertical `CurbFace` cliff into a recessed pit.
        let frontage_lim = self.o.frontage_reach + self.o.frontage_past_line;
        let bldg_hit = |p: [f64; 2], out: [f64; 2]| -> Option<f64> {
            if self.buildings.contains(p[0] + out[0] * probe, p[1] + out[1] * probe) {
                return Some(probe);
            }
            self.buildings.ray_wall(p, out, frontage_lim).map(|h| h.t)
        };
        if let (Some(da), Some(db)) = (bldg_hit(a, a_out), bldg_hit(b, b_out)) {
            let ra_b = (da + step * 2.0).min(frontage_lim);
            let rb_b = (db + step * 2.0).min(frontage_lim);
            let clear = |p: [f64; 2], out: [f64; 2], r: f64| -> bool {
                let mut s = step;
                while s <= r {
                    let q = [p[0] + out[0] * s, p[1] + out[1] * s];
                    if self.paving_level_beside(q[0], q[1], own).is_some() {
                        return false;
                    }
                    s += step;
                }
                true
            };
            if clear(a, a_out, ra_b) && clear(b, b_out, rb_b) {
                let walk_c = crate::material::StreetMaterial::get().tint("sidewalk");
                let a2 = [a[0] + a_out[0] * ra_b, a[1] + a_out[1] * ra_b];
                let b2 = [b[0] + b_out[0] * rb_b, b[1] + b_out[1] * rb_b];
                let first_bridge = m.layers.len();
                m.quad(Layer::Sidewalk, [p3(a, ay), p3(b, by), p3(b2, by), p3(a2, ay)], [walk_c; 4], None);
                m.mark_edge_paving(first_bridge);
                return;
            }
        }

        // 5. Flanked urban plaza, inter-sidewalk gap, transit entrance, or building setback:
        //    omit downward-sinking verge ditches and vertical cliffs so `ground_overlay` stitches
        //    the entire plaza smoothly flush to the surrounding sidewalks.
        if self.flanked_plaza_side(a, ay, a_out, own) || self.flanked_plaza_side(b, by, b_out, own) {
            return;
        }

        // 6. Open ground / wide park: smooth walkable graded apron (`slope <= verge_grade_tan`,
        //    preferring `ideal_grade_tan`) meeting `drawn_open_ground` flush (ZERO `verge_undercut`!).
        let solve_foot = |p: [f64; 2], y: f64, out: [f64; 2]| -> Option<([f64; 2], f64)> {
            let mut max_clear = max_blend_reach;
            let mut s = step;
            while s <= max_blend_reach + 1e-6 {
                let q = [p[0] + out[0] * s, p[1] + out[1] * s];
                let hit_pave = self.paving_level_beside(q[0], q[1], own).is_some_and(|lv| (lv - y).abs() < level_gap);
                if hit_pave || self.buildings.contains(q[0], q[1]) || self.cut_floor(q[0], q[1]).is_some() || self.shore_pressed(q[0], q[1]) {
                    max_clear = (s - step).max(0.0);
                    break;
                }
                s += step;
            }
            if max_clear < verge_min_reach {
                return None;
            }
            let mut best_ideal: Option<([f64; 2], f64)> = None;
            let mut best_walkable: Option<([f64; 2], f64)> = None;
            let mut r = verge_min_reach;
            loop {
                let rc = r.min(max_clear);
                let fp = [p[0] + out[0] * rc, p[1] + out[1] * rc];
                let eg = self.drawn_open_ground(fp[0], fp[1]);
                let d_down = y - eg;
                let d_up = eg - y;
                let slope = d_down.max(d_up).max(0.0) / rc;
                if d_down <= verge_max_drop && d_up <= curb_h {
                    if slope <= ideal_grade_tan && best_ideal.is_none() {
                        best_ideal = Some((fp, eg));
                        break;
                    }
                    if slope <= verge_grade_tan && best_walkable.is_none() {
                        best_walkable = Some((fp, eg));
                    }
                }
                if rc >= max_clear - 1e-6 {
                    break;
                }
                r += step;
            }
            best_ideal.or(best_walkable)
        };
        if let (Some((fa, fay)), Some((fb, fby))) = (solve_foot(a, ay, a_out), solve_foot(b, by, b_out)) {
            let edge = tone(VERGE(), 1.15);
            m.quad(Layer::Verge, [p3(a, ay), p3(b, by), p3(fb, fby), p3(fa, fay)], [edge, edge, VERGE(), VERGE()], None);
        } else if let (Some((_, lva)), _) | (_, Some((_, lva))) = (pa, pb) {
            let lvb = pb.map(|(_, l)| l).unwrap_or(lva);
            let lva = pa.map(|(_, l)| l).unwrap_or(lvb);
            if (ay - lva).max(by - lvb) > 0.03 {
                let tuck = 0.02;
                m.quad(Layer::CurbFace, [p3(a, ay), p3(b, by), p3(b, (lvb - tuck).min(by)), p3(a, (lva - tuck).min(ay))], [CURB_FACE(); 4], Some(face_out));
            }
        } else if drop_a0 > curb_h || drop_b0 > curb_h {
            // Tight clearance with a drop > curb height and no adjacent plaza -> crisp retaining wall.
            let ba = (ga0 - embed).min(ay - curb_h);
            let bb = (gb0 - embed).min(by - curb_h);
            m.quad(Layer::CurbFace, [p3(a, ay), p3(b, by), p3(b, bb), p3(a, ba)], [CURB_FACE(); 4], Some(face_out));
        }
    }

    /// Pure spatial check (safe in both `draw_tile(key, false)` and `true` with
    /// zero recursion into `paving_tile`): whether an outer sidewalk edge meets
    /// open ground/verge rather than a building or another street's corridor,
    /// so it should carry a flush concrete edging band of width `o.curb_top_width`.
    fn open_verge_edge(&self, pa: [f64; 2], out_a: [f64; 2], pb: [f64; 2], out_b: [f64; 2], skip_entry: Option<usize>, skip_node: Option<usize>) -> bool {
        if !self.o.pavement_repairs {
            return false;
        }
        let probe = self.o.curb_top_width * 2.0;
        let on_other_corridor = |x: f64, z: f64| -> bool {
            let cell = ((x / 32.0).floor() as i32, (z / 32.0).floor() as i32);
            let Some(list) = self.road_cells.get(&cell) else { return false };
            for &id in list {
                let (ei, a, b, half) = self.road_pieces[id as usize];
                let eu = ei as usize;
                if skip_entry == Some(eu) {
                    continue;
                }
                if let Some(ni) = skip_node {
                    if self.plan.nodes[ni].approaches.iter().any(|app| app.entry == eu) {
                        continue;
                    }
                }
                let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                let len2 = dx * dx + dz * dz;
                if len2 < 1e-12 {
                    continue;
                }
                let t = ((x - a[0]) * dx + (z - a[1]) * dz) / len2;
                if !(0.0..=1.0).contains(&t) {
                    continue;
                }
                let e = &self.plan.entries[eu];
                let reach = half + e.walks[0].max(e.walks[1]);
                let d = ((x - a[0] - dx * t).powi(2) + (z - a[1] - dz * t).powi(2)).sqrt();
                if d < reach {
                    return true;
                }
            }
            false
        };
        let clear = |p: [f64; 2], out: [f64; 2]| {
            let q = [p[0] + out[0] * probe, p[1] + out[1] * probe];
            !self.buildings.contains(q[0], q[1]) && !on_other_corridor(q[0], q[1]) && !self.promenade_ahead(p, out)
        };
        clear(pa, out_a) && clear(pb, out_b)
    }

    /// Frontage depth at a frame and side (a simplified `frontageDepth`): pave to
    /// a facade met within reach (or within `frontagePastLine` past the property
    /// line), else to the surveyed property line; another street's carriageway
    /// stops the march unpaved.
    pub fn frontage_depth(&self, ei: usize, f: &Frame, side: f64, walk: f64) -> f64 {
        let o = &self.o;
        let e = &self.plan.entries[ei];
        let base = e.half + walk;
        let row = self.city.segments[e.road].right_of_way.filter(|r| *r > 0.0);
        let to_line = row.map(|r| (r / 2.0 - base).max(0.0));
        let limit = to_line.unwrap_or(o.frontage_reach);
        let far = match to_line {
            Some(l) => (l + o.frontage_past_line).max(o.frontage_reach),
            None => o.frontage_reach,
        };
        // (`--front-yards`) on past the property line to a facade within FRONT_YARD_REACH_M:
        // the front yard between them is paved at the walk's level too, not left as the
        // lowered ground. Past where the frontage stopped without it (the property line and
        // `frontagePastLine`, or without a surveyed line the frontage reach), not over another
        // street's paving or frontage, nor over ground that rises over the walk or falls far
        // under it.
        let yards = crate::grounding::front_yards();
        let k = usize::from(side < 0.0);
        let on_site_frontage = e.site_frontage_lift(k, f.s).is_some();
        let site_rings = if on_site_frontage { crate::site_openings() } else { Vec::new() };
        let past = to_line.map_or(o.frontage_reach, |l| l + o.frontage_past_line);
        let far = if yards { far.max(FRONT_YARD_REACH_M) } else { far };
        let far = if on_site_frontage { far.max(6.0) } else { far };
        let walk_y = if yards && !on_site_frontage {
            let u = side * (base - 0.1);
            self.walk_level_beside(f.x + f.nx * u * f.miter, f.z + f.nz * u * f.miter, None)
        } else {
            None
        };
        let step = o.frontage_step.max(0.05);
        let mut t = step;
        while t <= far + 1e-6 {
            let u = side * (base + t);
            let x = f.x + f.nx * u * f.miter;
            let z = f.z + f.nz * u * f.miter;
            if on_site_frontage && site_rings.iter().any(|r| crate::point_in_ring(x, z, r)) {
                let mut lo = (t - step).max(0.0);
                let mut hi = t;
                for _ in 0..8 {
                    let mid = 0.5 * (lo + hi);
                    let um = side * (base + mid);
                    let xm = f.x + f.nx * um * f.miter;
                    let zm = f.z + f.nz * um * f.miter;
                    if site_rings.iter().any(|r| crate::point_in_ring(xm, zm, r)) {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                return hi + 0.02;
            }
            if yards && !on_site_frontage && t > past + 1e-6 && !self.buildings.contains(x, z) {
                let ground = self.carpet_y(x, z).max(self.edge_ground(x, z));
                let off = walk_y.is_none_or(|y| ground > y + FRONT_YARD_RISE_M || ground < y - FRONT_YARD_DROP_M);
                if off || self.paving_level_beside(x, z, Some(ei)).is_some() {
                    return to_line.unwrap_or(0.0);
                }
            }
            if self.buildings.contains(x, z) {
                let met = if t <= limit + o.frontage_past_line + 1e-6 || to_line.is_none() || yards { t } else { return to_line.unwrap_or(0.0) };
                // (`--front-walk-floor`) on into the outline, up to FRONTAGE_INTO_OUTLINE_M or
                // until it leaves it: the recesses and the strips the kit's straightened walls
                // leave inside it are paved in the walk's own concrete, level with the yard.
                // (`--ground-level`) not into it: the paving ends a step inside the outline,
                // under the kit's foundation slab, which floors the recesses and strips.
                if !crate::grounding::front_walk_floor() || crate::grounding::ground_level() {
                    return met;
                }
                let mut d = met;
                while d < met + FRONTAGE_INTO_OUTLINE_M {
                    let u = side * (base + d + step);
                    if !self.buildings.contains(f.x + f.nx * u * f.miter, f.z + f.nz * u * f.miter) {
                        break;
                    }
                    d += step;
                }
                return d;
            }
            if self.on_other_carriageway(x, z, ei) || (o.pavement_repairs && self.on_promenade(x, z)) {
                return if t <= limit { 0.0 } else { to_line.unwrap_or(0.0) };
            }
            t += step;
        }
        to_line.unwrap_or(0.0)
    }

    // -----------------------------------------------------------------------
    // ribbons
    // -----------------------------------------------------------------------

    pub(crate) fn emit_span(&self, m: &mut TileMesh, ei: usize, i: usize, with_edges: bool) {
        let o = &self.o;
        let e: &Entry = &self.plan.entries[ei];
        let g = &self.geoms[ei];
        let (a, b) = (g.paving_frame(i), g.paving_frame(i + 1));
        let (da, db) = (g.datums[i], g.datums[i + 1]);
        let half = e.half;
        // (`--street-tapers`) the carriageway's drawn half at each station: `half`
        // without a taper; the kerb, gutter and crown follow it, the building line holds.
        let (mut ha, mut hb) = (self.half_at(ei, a.s), self.half_at(ei, b.s));
        // The JS palette's tint for this run's highway class (the per-block
        // tone the JS varies in its shader's macro field, not per run).
        let (asphalt, walk_tint) = self.run_tints(ei);
        // Carriageway and gutter pans.
        let gutter = GUTTER();
        let tapered = (ha - half).abs() > 1e-4 || (hb - half).abs() > 1e-4;
        if tapered && g.lo.is_empty() {
            let mut offs_a = g.section_offsets(o, ha).into_owned();
            let mut offs_b = g.section_offsets(o, hb).into_owned();
            if offs_a.len() != offs_b.len() {
                if offs_a.len() == 3 && offs_b.len() == 5 {
                    let ga = (ha - o.gutter_width).max(0.0);
                    offs_a = vec![-ha, -ga, 0.0, ga, ha];
                } else if offs_b.len() == 3 && offs_a.len() == 5 {
                    let gb = (hb - o.gutter_width).max(0.0);
                    offs_b = vec![-hb, -gb, 0.0, gb, hb];
                } else {
                    ha = half;
                    hb = half;
                    offs_a = g.section_offsets(o, half).into_owned();
                    offs_b = offs_a.clone();
                }
            }
            let (gs_a, gs_b) = ((ha - o.gutter_width).max(0.0), (hb - o.gutter_width).max(0.0));
            let col = |u: f64, gs: f64| if u.abs() <= gs + 1e-9 { asphalt } else { gutter };
            let kd = |h: f64, u: f64| (h - u.abs()).max(0.0) as f32;
            for k in 0..offs_a.len() - 1 {
                let (u0a, u1a, u0b, u1b) = (offs_a[k], offs_a[k + 1], offs_b[k], offs_b[k + 1]);
                m.quad_kerb(
                    Layer::Carriageway,
                    [
                        p3(a.at(u0a), g.pavement_y(o, i, u0a, ha)),
                        p3(b.at(u0b), g.pavement_y(o, i + 1, u0b, hb)),
                        p3(b.at(u1b), g.pavement_y(o, i + 1, u1b, hb)),
                        p3(a.at(u1a), g.pavement_y(o, i, u1a, ha)),
                    ],
                    [col(u0a, gs_a), col(u0b, gs_b), col(u1b, gs_b), col(u1a, gs_a)],
                    [kd(ha, u0a), kd(hb, u0b), kd(hb, u1b), kd(ha, u1a)],
                );
            }
        } else {
            let offs = g.section_offsets(o, half);
            let (gs_a, gs_b) = ((ha - o.gutter_width).max(0.0), (hb - o.gutter_width).max(0.0));
            let col = |u: f64, gs: f64| if u.abs() <= gs + 1e-9 { asphalt } else { gutter };
            let kd = |h: f64, u: f64| (h - u.abs()).max(0.0) as f32;
            // (`seams`) the part of the section each station draws: a busier run's
            // carriageway alongside covers the rest. The band both stations draw
            // is laid in whole strips (each strip's offset the same at both ends:
            // the renderer takes the road's frame from the kerb distance's
            // gradient, and a strip clamped differently at its two ends turned
            // its patches askew triangle by triangle); the sliver between the two
            // stations' clips is fanned from the narrower one's edge.
            let ((cla, cha), (clb, chb)) = (g.clip(i, half), g.clip(i + 1, half));
            let (cla, cha) = (cla.clamp(-ha, ha), cha.clamp(-ha, ha));
            let (clb, chb) = (clb.clamp(-hb, hb), chb.clamp(-hb, hb));
            let (cl, ch) = (cla.max(clb), cha.min(chb));
            if ch - cl > 1e-4 {
                let mut us = vec![cl];
                us.extend(offs.iter().copied().filter(|&u| u > cl + 1e-4 && u < ch - 1e-4));
                us.push(ch);
                for w in us.windows(2) {
                    let (u0, u1) = (w[0], w[1]);
                    m.quad_kerb(
                        Layer::Carriageway,
                        [
                            p3(a.at(u0), g.pavement_y(o, i, u0, ha)),
                            p3(b.at(u0), g.pavement_y(o, i + 1, u0, hb)),
                            p3(b.at(u1), g.pavement_y(o, i + 1, u1, hb)),
                            p3(a.at(u1), g.pavement_y(o, i, u1, ha)),
                        ],
                        [col(u0, gs_a), col(u0, gs_b), col(u1, gs_b), col(u1, gs_a)],
                        [kd(ha, u0), kd(hb, u0), kd(hb, u1), kd(ha, u1)],
                    );
                }
            }
            if ch - cl <= 1e-4 {
                // no band both draw (a run going under a busier one): each strip clamped at both ends.
                for k in 0..offs.len() - 1 {
                    let (u0, u1) = (offs[k], offs[k + 1]);
                    let (a0, a1, b0, b1) = (u0.clamp(cla, cha), u1.clamp(cla, cha), u0.clamp(clb, chb), u1.clamp(clb, chb));
                    if a1 - a0 < 1e-4 && b1 - b0 < 1e-4 {
                        continue;
                    }
                    m.quad_kerb(
                        Layer::Carriageway,
                        [
                            p3(a.at(a0), g.pavement_y(o, i, a0, ha)),
                            p3(b.at(b0), g.pavement_y(o, i + 1, b0, hb)),
                            p3(b.at(b1), g.pavement_y(o, i + 1, b1, hb)),
                            p3(a.at(a1), g.pavement_y(o, i, a1, ha)),
                        ],
                        [col(a0, gs_a), col(b0, gs_b), col(b1, gs_b), col(a1, gs_a)],
                        [kd(ha, a0), kd(hb, b0), kd(hb, b1), kd(ha, a1)],
                    );
                }
            }
            // the slivers: (edge at a, edge at b, the band's edge)
            for (ea, eb, inner) in [(cla, clb, cl), (cha, chb, ch)] {
                if (ea - eb).abs() < 1e-4 || ch - cl <= 1e-4 {
                    continue;
                }
                let a_wide = (ea - inner).abs() > (eb - inner).abs();
                let (edge, iw, in_, hw, hn, gsw, gsn) = if a_wide {
                    (ea, i, i + 1, ha, hb, gs_a, gs_b)
                } else {
                    (eb, i + 1, i, hb, ha, gs_b, gs_a)
                };
                let (wide, narrow) = if a_wide { (&a, &b) } else { (&b, &a) };
                let (lo_u, hi_u) = (edge.min(inner), edge.max(inner));
                let mut us = vec![lo_u];
                us.extend(offs.iter().copied().filter(|&u| u > lo_u + 1e-4 && u < hi_u - 1e-4));
                us.push(hi_u);
                let apex = p3(narrow.at(inner), g.pavement_y(o, in_, inner, hn));
                for w in us.windows(2) {
                    let (u0, u1) = (w[0], w[1]);
                    let (p0, p1) = (p3(wide.at(u0), g.pavement_y(o, iw, u0, hw)), p3(wide.at(u1), g.pavement_y(o, iw, u1, hw)));
                    // the strip's winding: a at u0, b at u0, b at u1, a at u1
                    let (q, c, k) = if a_wide {
                        ([p0, apex, apex, p1], [col(u0, gsw), col(inner, gsn), col(inner, gsn), col(u1, gsw)], [kd(hw, u0), kd(hn, inner), kd(hn, inner), kd(hw, u1)])
                    } else {
                        ([apex, p0, p1, apex], [col(inner, gsn), col(u0, gsw), col(u1, gsw), col(inner, gsn)], [kd(hn, inner), kd(hw, u0), kd(hw, u1), kd(hn, inner)])
                    };
                    m.quad_kerb(Layer::Carriageway, q, c, k);
                }
            }
            // (`seams`) flush paved shoulder/gore over any partial-lane strip
            // snapped off to prevent undrivable seam slivers (keeps surface closed
            // without introducing a sudden raised curb inside a merge/parallel zone).
            if !g.seam_gore_lo.is_empty() && ch - cl > 1e-4 {
                let gore_lo_a = g.seam_gore_lo[i].clamp(-ha, cla);
                let gore_lo_b = g.seam_gore_lo[i + 1].clamp(-hb, clb);
                if (cla - gore_lo_a > 0.02) || (clb - gore_lo_b > 0.02) {
                    let ya_in = g.pavement_y(o, i, cla, ha);
                    let yb_in = g.pavement_y(o, i + 1, clb, hb);
                    let ya_out = g.pavement_y(o, i, gore_lo_a, ha);
                    let yb_out = g.pavement_y(o, i + 1, gore_lo_b, hb);
                    m.quad_kerb(
                        Layer::Carriageway,
                        [
                            p3(a.at(gore_lo_a), ya_out),
                            p3(b.at(gore_lo_b), yb_out),
                            p3(b.at(clb), yb_in),
                            p3(a.at(cla), ya_in),
                        ],
                        [gutter; 4],
                        [0.0, 0.0, kd(hb, clb), kd(ha, cla)],
                    );
                }
                let gore_hi_a = g.seam_gore_hi[i].clamp(cha, ha);
                let gore_hi_b = g.seam_gore_hi[i + 1].clamp(chb, hb);
                if (gore_hi_a - cha > 0.02) || (gore_hi_b - chb > 0.02) {
                    let ya_in = g.pavement_y(o, i, cha, ha);
                    let yb_in = g.pavement_y(o, i + 1, chb, hb);
                    let ya_out = g.pavement_y(o, i, gore_hi_a, ha);
                    let yb_out = g.pavement_y(o, i + 1, gore_hi_b, hb);
                    m.quad_kerb(
                        Layer::Carriageway,
                        [
                            p3(a.at(cha), ya_in),
                            p3(b.at(chb), yb_in),
                            p3(b.at(gore_hi_b), yb_out),
                            p3(a.at(gore_hi_a), ya_out),
                        ],
                        [gutter; 4],
                        [kd(ha, cha), kd(hb, chb), 0.0, 0.0],
                    );
                }
            }
            // (`seams`) a busier run at another level along a clipped edge: a face between the two.
            if !g.face_lo.is_empty() {
                for (faces, side, ea, eb) in [(&g.face_hi, 1.0, cha, chb), (&g.face_lo, -1.0, cla, clb)] {
                    let (ya, yb) = (faces[i], faces[i + 1]);
                    if !(ya.is_finite() && yb.is_finite()) || (ea - side * ha).abs() < 1e-3 || (eb - side * hb).abs() < 1e-3 {
                        continue;
                    }
                    let (oa, ob) = (g.pavement_y(o, i, ea, ha), g.pavement_y(o, i + 1, eb, hb));
                    // facing the lower side
                    let up = (oa + ob) > (ya + yb);
                    let n = [side * (a.nx + b.nx) / 2.0, side * (a.nz + b.nz) / 2.0];
                    let face = if up { n } else { [-n[0], -n[1]] };
                    m.quad(Layer::CurbFace, [p3(a.at(ea), oa), p3(b.at(eb), ob), p3(b.at(eb), yb), p3(a.at(ea), ya)], [CURB_FACE(); 4], Some(face));
                }
            }
        }
        let first_footway = (m.layers.len(), m.positions.len());
        // Kerb, footway, frontage and bank per side.
        let mid_s = (a.s + b.s) / 2.0;
        // a stub raised on an approach embankment (`joins::StructureEnd::rise`):
        // a side with no footway gets its bank from the carriageway's edge.
        let raised = self.o.structures.is_some() && (self.datum_raise(ei, i) > RAISED_M || self.datum_raise(ei, i + 1) > RAISED_M);
        let retained = raised && self.surveyed_datum(e, [a.x, a.z], da).is_some();
        for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
            let walk = e.walks[k];
            if g.side_clipped(i, k, half) {
                continue;
            }
            if !(walk >= o.min_sidewalk_width) {
                if with_edges {
                    let (out_a, out_b) = ([side * a.nx, side * a.nz], [side * b.nx, side * b.nz]);
                    // Retain the narrow approach at its road edge. A sloping
                    // earth bank here can project across the adjacent ramp.
                    let (left, right) = (a.at(side * ha), b.at(side * hb));
                    let (ya, yb) = (da - o.gutter_depth, db - o.gutter_depth);
                    if raised {
                        if retained {
                            self.ring_edge(m, left, ya, out_a, right, yb, out_b, true, false);
                        } else {
                            self.bank(m, Some(ei), left, ya, out_a, right, yb, out_b, false);
                        }
                    } else if o.underpass_bridge_fix {
                        self.emit_kerbless_retaining_skirt(m, ei, left, ya, out_a, right, yb, out_b, [a.tx, a.tz]);
                    }
                }
                continue;
            }
            if e.walk_yield_spans[k].iter().any(|sp| mid_s >= sp[0] && mid_s <= sp[1]) {
                continue;
            }
            let (dep_a, dep_b) = (g.dep[k][i], g.dep[k][i + 1]);
            let section = |s, datum, dep| {
                let driveway = dep_at(&e.driveway_cuts[k], s);
                let full = o.curb_top_y(datum);
                let lip = datum - o.gutter_depth + o.driveway.lip;
                let height = self.kerb_y(datum, dep).min(full + (lip - full) * driveway);
                let apron = o.curb_top_width + driveway * (o.driveway.depth.min(walk) - o.curb_top_width);
                (height, self.ramp_reach(dep).max(apron), dep.max(driveway))
            };
            let (ka, ra, pa) = section(a.s, da, dep_a);
            let (kb, rb, pb) = section(b.s, db, dep_b);
            let (ramp_c, top_c) = (RAMP(), CURB_TOP());
            let bus_pad_w = e.bus_zone_width(k, mid_s);
            let curb_face_c = if bus_pad_w.is_some() { RED_CURB_FACE } else { CURB_FACE() };
            let curb_top_c = if bus_pad_w.is_some() { RED_CURB_TOP } else { top_c };
            // (`--street-dress` or surveyed `SiteDriveway`) a driveway apron with no crossing ramp
            // in it is poured like the walk it crosses, in the walk's tint, not the crossing ramp's
            // near white (off: as before).
            let site_cut_win: Option<RampWin> = e.driveway_cuts[k]
                .iter()
                .find(|w| {
                    w.node == crate::SITE_DRIVEWAY_NODE
                        && b.s > w.flare_lo + 1e-4
                        && a.s < w.flare_hi - 1e-4
                })
                .copied();
            let is_site_cut = |s: f64| {
                site_cut_win.is_some_and(|w| s >= w.flare_lo - 1e-4 && s <= w.flare_hi + 1e-4)
            };
            let apron_at = |s: f64, dep: f64| {
                (crate::street_dress::street_dress() || is_site_cut(s)) && dep <= 0.0
            };
            // (`--garage-aprons`) a garage's cut, flares and all, is its own pour.
            let garage_at = |s: f64| {
                crate::street_dress::garage_aprons()
                    && e.driveway_cuts[k].iter().any(|w| {
                        w.node == crate::street_dress::GARAGE_NODE && s >= w.flare_lo - 1e-4 && s <= w.flare_hi + 1e-4
                    })
            };
            // (`seams`) a walk narrowed to a busier one alongside meets it at its edge;
            // (`--street-tapers`) the walk widens over a taper, its outer edge held at `half + walk`.
            let (wwa, wwb) = (g.walk_at(k, i, walk), g.walk_at(k, i + 1, walk));
            let met = g.walk_met(k, i, walk) || g.walk_met(k, i + 1, walk);
            let outer_y = |j: usize, d: f64, w: f64, h: f64| g.walk_y[k].get(j).copied().filter(|y| y.is_finite()).unwrap_or_else(|| o.sidewalk_surface_y(d, half + w, h));
            let (eya, eyb) = (outer_y(i, da, wwa, ha), outer_y(i + 1, db, wwb, hb));
            let (wa, wb) = (half + wwa - ha, half + wwb - hb);
            // a walk meeting a busier one at its level: no frontage, no bank (the other walk goes on).
            let level = met && [i, i + 1].iter().all(|&j| g.walk_y[k].get(j).is_some_and(|y| y.is_finite()) || !g.walk_met(k, j, walk));
            // Precompute frontage samples so we know whether the span borders
            // an open verge (no frontage) and can add a flush concrete edging
            // border of width `o.curb_top_width` without re-querying frontage.
            let pieces = if crate::grounding::front_walk_floor() && !met { ((b.s - a.s).abs() / FRONTAGE_SAMPLE_M).ceil().clamp(1.0, FRONTAGE_SAMPLES_MAX) as usize } else { 1 };
            let lerp = |va: f64, vb: f64, t: f64| if t <= 0.0 { va } else if t >= 1.0 { vb } else { va + (vb - va) * t };
            let frame_at = |j: usize| if j == 0 { a } else if j == pieces { b } else { a.split(b, a.s + (b.s - a.s) * j as f64 / pieces as f64) };
            let f_depths: Vec<f64> = if level || met {
                vec![0.0; pieces + 1]
            } else {
                (0..=pieces).map(|j| self.frontage_depth(ei, &frame_at(j), side, walk)).collect()
            };
            let no_frontage = f_depths.iter().all(|&fd| fd <= o.frontage_step);
            let edge_w = o.curb_top_width;
            let (wa2_end, wb2_end) = (wa.max(ra), wb.max(rb));
            let edging = !level
                && !met
                && no_frontage
                && wa2_end > ra + edge_w * 2.0
                && wb2_end > rb + edge_w * 2.0
                && self.open_verge_edge(
                    a.at(side * (ha + wa2_end)),
                    [side * a.nx, side * a.nz],
                    b.at(side * (hb + wb2_end)),
                    [side * b.nx, side * b.nz],
                    Some(ei),
                    None,
                );
            let brick = self.brick_walk(ei);
            let emit_walk_strip = |m: &mut TileMesh, fa_fr: Frame, fb_fr: Frame, h0: f64, h1: f64, r0: f64, r1: f64, wy0: f64, wy1: f64, w0: f64, w1: f64, ey0: f64, ey1: f64, border_sub: usize| {
                if !(w0 > r0 + 0.02 || w1 > r1 + 0.02) {
                    return;
                }
                let (w0, w1) = (w0.max(r0), w1.max(r1));
                if edging && w0 > r0 + edge_w && w1 > r1 + edge_w {
                    let (e0, e1) = (w0 - edge_w, w1 - edge_w);
                    let t0 = (e0 - r0) / (w0 - r0).max(1e-9);
                    let t1 = (e1 - r1) / (w1 - r1).max(1e-9);
                    let (my0, my1) = (wy0 + (ey0 - wy0) * t0, wy1 + (ey1 - wy1) * t1);
                    let sub = if border_sub > 1 {
                        border_sub
                    } else {
                        ((fb_fr.s - fa_fr.s).abs() / FRONTAGE_SAMPLE_M).ceil().clamp(1.0, FRONTAGE_SAMPLES_MAX) as usize
                    };
                    if sub <= 1 {
                        let walk_quad = [p3(fa_fr.at(side * (h0 + r0)), wy0), p3(fb_fr.at(side * (h1 + r1)), wy1), p3(fb_fr.at(side * (h1 + e1)), my1), p3(fa_fr.at(side * (h0 + e0)), my0)];
                        if brick {
                            m.quad(Layer::Sidewalk, walk_quad, [walk_tint; 4], None);
                        } else {
                            m.quad_kerb(Layer::Sidewalk, walk_quad, [walk_tint; 4], [r0 as f32, r1 as f32, e1 as f32, e0 as f32]);
                        }
                        let border_quad = [p3(fa_fr.at(side * (h0 + e0)), my0), p3(fb_fr.at(side * (h1 + e1)), my1), p3(fb_fr.at(side * (h1 + w1)), ey1), p3(fa_fr.at(side * (h0 + w0)), ey0)];
                        m.quad(Layer::CurbTop, border_quad, [top_c; 4], None);
                    } else {
                        // Subdivide the 6 in edging strip along `s` to match `pieces`
                        // (`<= 1 m` segments) so every outer vertex is bit-for-bit
                        // shared with `bank()` and no razor-thin quad diagonal sits
                        // within an f32 ULP of the verge seam.
                        let mut in_pts = Vec::with_capacity(sub + 1);
                        let mut out_pts = Vec::with_capacity(sub + 1);
                        let mut ek = Vec::with_capacity(sub + 1);
                        for j in 0..=sub {
                            let tj = j as f64 / sub as f64;
                            let fr = if j == 0 {
                                fa_fr
                            } else if j == sub {
                                fb_fr
                            } else {
                                fa_fr.split(fb_fr, fa_fr.s + (fb_fr.s - fa_fr.s) * tj)
                            };
                            let ox = lerp(h0 + w0, h1 + w1, tj);
                            let ex = lerp(h0 + e0, h1 + e1, tj);
                            in_pts.push(p3(fr.at(side * ex), lerp(my0, my1, tj)));
                            out_pts.push(p3(fr.at(side * ox), lerp(ey0, ey1, tj)));
                            ek.push(lerp(e0, e1, tj) as f32);
                        }
                        let p_r0 = p3(fa_fr.at(side * (h0 + r0)), wy0);
                        let p_r1 = p3(fb_fr.at(side * (h1 + r1)), wy1);
                        let emit_walk_tri = |m: &mut TileMesh, pts: [[f64; 3]; 3], ks: [f32; 3]| {
                            if brick {
                                m.tri(Layer::Sidewalk, pts, [walk_tint; 3]);
                            } else {
                                m.tri_kerb(Layer::Sidewalk, pts, [walk_tint; 3], ks);
                            }
                        };
                        let mid = sub / 2;
                        for j in 0..mid {
                            emit_walk_tri(m, [p_r0, in_pts[j + 1], in_pts[j]], [r0 as f32, ek[j + 1], ek[j]]);
                        }
                        emit_walk_tri(m, [p_r0, p_r1, in_pts[mid]], [r0 as f32, r1 as f32, ek[mid]]);
                        for j in mid..sub {
                            emit_walk_tri(m, [p_r1, in_pts[j + 1], in_pts[j]], [r1 as f32, ek[j + 1], ek[j]]);
                        }
                        for j in 0..sub {
                            m.quad(Layer::CurbTop, [in_pts[j], in_pts[j + 1], out_pts[j + 1], out_pts[j]], [top_c; 4], None);
                        }
                    }
                } else if let Some(cw) = site_cut_win.filter(|w| !brick && fb_fr.s > w.lo + 1e-4 && fa_fr.s < w.hi - 1e-4) {
                    // Subdivided heavy-duty commercial concrete driveway crossing with curved
                    // tire-track rubber wear baked smoothly into 4K CC0 concrete vertex tints.
                    let ns = ((fb_fr.s - fa_fr.s).abs() / 0.65).ceil().clamp(2.0, 14.0) as usize;
                    let nu = 6usize;
                    let mut grid_p = vec![vec![[0.0f64; 3]; nu + 1]; ns + 1];
                    let mut grid_k = vec![vec![0.0f32; nu + 1]; ns + 1];
                    let mut grid_c = vec![vec![walk_tint; nu + 1]; ns + 1];
                    for js in 0..=ns {
                        let ts = js as f64 / ns as f64;
                        let fr = if js == 0 {
                            fa_fr
                        } else if js == ns {
                            fb_fr
                        } else {
                            fa_fr.split(fb_fr, fa_fr.s + (fb_fr.s - fa_fr.s) * ts)
                        };
                        let hs_i = lerp(h0, h1, ts);
                        let rs_i = lerp(r0, r1, ts);
                        let ws_i = lerp(w0, w1, ts);
                        let wy_i = lerp(wy0, wy1, ts);
                        let ey_i = lerp(ey0, ey1, ts);
                        for ju in 0..=nu {
                            let tu = ju as f64 / nu as f64;
                            let dist = lerp(rs_i, ws_i, tu);
                            let y = lerp(wy_i, ey_i, tu);
                            grid_p[js][ju] = p3(fr.at(side * (hs_i + dist)), y);
                            grid_k[js][ju] = dist as f32;
                            // Map walk distance into 0.2..1.0 so tire wear continues smoothly from the apron (0.0..0.2).
                            let u_frac = 0.20 + 0.80 * tu;
                            grid_c[js][ju] = commercial_driveway_tint(walk_tint, &cw, fr.s, u_frac, false);
                        }
                    }
                    for js in 0..ns {
                        for ju in 0..nu {
                            m.quad_kerb(
                                Layer::Sidewalk,
                                [grid_p[js][ju], grid_p[js + 1][ju], grid_p[js + 1][ju + 1], grid_p[js][ju + 1]],
                                [grid_c[js][ju], grid_c[js + 1][ju], grid_c[js + 1][ju + 1], grid_c[js][ju + 1]],
                                [grid_k[js][ju], grid_k[js + 1][ju], grid_k[js + 1][ju + 1], grid_k[js][ju + 1]],
                            );
                        }
                    }
                } else {
                    let walk_quad = [p3(fa_fr.at(side * (h0 + r0)), wy0), p3(fb_fr.at(side * (h1 + r1)), wy1), p3(fb_fr.at(side * (h1 + w1)), ey1), p3(fa_fr.at(side * (h0 + w0)), ey0)];
                    if brick {
                        // (`--market-brick`) laid pavers, not a scored pour: no kerb distance (special_paving).
                        m.quad(Layer::Sidewalk, walk_quad, [walk_tint; 4], None);
                    } else {
                        // each vertex's distance across the walk from the kerb line.
                        m.quad_kerb(Layer::Sidewalk, walk_quad, [walk_tint; 4], [r0 as f32, r1 as f32, w1 as f32, w0 as f32]);
                    }
                }
            };
            let flare = o.pavement_repairs && (pa - pb).abs() > 1e-4;
            if flare {
                // Subdivide flared curb/driveway ramps along `s` so the twisted
                // transition between full kerb and depressed throat never
                // collapses into a pinched 2-triangle sliver with a harsh
                // flat-quad normal fold.
                let slices = ((b.s - a.s).abs() / 0.35).ceil().clamp(4.0, 8.0) as usize;
                let mut frs = Vec::with_capacity(slices + 1);
                let mut hs = Vec::with_capacity(slices + 1);
                let mut is_y = Vec::with_capacity(slices + 1);
                let mut ks = Vec::with_capacity(slices + 1);
                let mut rs = Vec::with_capacity(slices + 1);
                let mut ps = Vec::with_capacity(slices + 1);
                let mut deps = Vec::with_capacity(slices + 1);
                let mut wys = Vec::with_capacity(slices + 1);
                let mut ws = Vec::with_capacity(slices + 1);
                let mut eys = Vec::with_capacity(slices + 1);
                let mut curb_pts = Vec::with_capacity(slices + 1);
                let mut back_pts = Vec::with_capacity(slices + 1);
                for q in 0..=slices {
                    let t = q as f64 / slices as f64;
                    let fq = if q == 0 { a } else if q == slices { b } else { a.split(b, a.s + (b.s - a.s) * t) };
                    let dq = lerp(da, db, t);
                    let hq = if q == 0 { ha } else if q == slices { hb } else { self.half_at(ei, fq.s) };
                    let depq = lerp(dep_a, dep_b, t);
                    let (kq, rq, pq) = section(fq.s, dq, depq);
                    let iq = dq - o.gutter_depth;
                    let wyq = o.sidewalk_surface_y(dq, hq + rq, hq);
                    let wwq = lerp(wwa, wwb, t);
                    let eyq = lerp(eya, eyb, t);
                    let wq = half + wwq - hq;
                    curb_pts.push(p3(fq.at(side * hq), kq));
                    back_pts.push(p3(fq.at(side * (hq + rq)), wyq));
                    frs.push(fq);
                    hs.push(hq);
                    is_y.push(iq);
                    ks.push(kq);
                    rs.push(rq);
                    ps.push(pq);
                    deps.push(depq);
                    wys.push(wyq);
                    ws.push(wq);
                    eys.push(eyq);
                }
                let mut nc = vec![[0.0f64; 3]; slices + 1];
                let mut nb = vec![[0.0f64; 3]; slices + 1];
                let add_n = |dst: &mut [f64; 3], n: [f64; 3]| {
                    dst[0] += n[0];
                    dst[1] += n[1];
                    dst[2] += n[2];
                };
                for q in 0..slices {
                    let (c0, c1, b1, b0) = (curb_pts[q], curb_pts[q + 1], back_pts[q + 1], back_pts[q]);
                    let mut n1 = cross(sub(c1, c0), sub(b1, c0));
                    if n1[1] < 0.0 { n1 = [-n1[0], -n1[1], -n1[2]]; }
                    add_n(&mut nc[q], n1);
                    add_n(&mut nc[q + 1], n1);
                    add_n(&mut nb[q + 1], n1);
                    let mut n2 = cross(sub(b1, c0), sub(b0, c0));
                    if n2[1] < 0.0 { n2 = [-n2[0], -n2[1], -n2[2]]; }
                    add_n(&mut nc[q], n2);
                    add_n(&mut nb[q + 1], n2);
                    add_n(&mut nb[q], n2);
                }
                // Anchor the un-depressed shoulder to the flat sidewalk normal
                // and the full-throat end to the pure cross-slope normal, and
                // soften the back edge along the sidewalk seam so wet specular
                // never flips sharply across the flare boundary.
                let flat_n = quad_normal(&[back_pts[0], back_pts[slices], p3(b.at(side * (hb + wb2_end)), eyb), p3(a.at(side * (ha + wa2_end)), eya)], None).unwrap_or([0.0, 1.0, 0.0]);
                for q in 0..=slices {
                    if ps[q] <= 1e-4 {
                        nc[q] = flat_n;
                        nb[q] = flat_n;
                    } else if ps[q] >= 1.0 - 1e-4 {
                        let across = sub(back_pts[q], curb_pts[q]);
                        let along = [frs[q].tx, 0.0, frs[q].tz];
                        let mut tn = cross(along, across);
                        if tn[1] < 0.0 { tn = [-tn[0], -tn[1], -tn[2]]; }
                        let tn = norm(tn);
                        nc[q] = tn;
                        nb[q] = norm([tn[0] * 0.65 + flat_n[0] * 0.35, tn[1] * 0.65 + flat_n[1] * 0.35, tn[2] * 0.65 + flat_n[2] * 0.35]);
                    } else {
                        let bn = norm(nb[q]);
                        nb[q] = norm([bn[0] * 0.6 + flat_n[0] * 0.4, bn[1] * 0.6 + flat_n[1] * 0.4, bn[2] * 0.6 + flat_n[2] * 0.4]);
                    }
                }
                let flare_col = |s: f64, p: f64, dep: f64| {
                    let tgt = if garage_at(s) {
                        crate::street_dress::GARAGE_APRON_RGB
                    } else if apron_at(s, dep) {
                        site_cut_win.map_or(walk_tint, |cw| commercial_driveway_tint(walk_tint, &cw, s, 0.10, true))
                    } else {
                        ramp_c
                    };
                    blend_col(curb_top_c, tgt, p)
                };
                for q in 0..slices {
                    let face = [side * frs[q].nx * -1.0, side * frs[q].nz * -1.0];
                    m.quad_kerb_face(
                        Layer::CurbFace,
                        [p3(frs[q].at(side * hs[q]), is_y[q]), p3(frs[q + 1].at(side * hs[q + 1]), is_y[q + 1]), curb_pts[q + 1], curb_pts[q]],
                        [curb_face_c; 4],
                        Some(face),
                        [0.0, 0.0, (ks[q + 1] - is_y[q + 1]).max(0.0) as f32, (ks[q] - is_y[q]).max(0.0) as f32],
                    );
                    let (c0, c1) = (flare_col(frs[q].s, ps[q], deps[q]), flare_col(frs[q + 1].s, ps[q + 1], deps[q + 1]));
                    m.quad_smooth(
                        Layer::Ramp,
                        [curb_pts[q], curb_pts[q + 1], back_pts[q + 1], back_pts[q]],
                        [nc[q], nc[q + 1], nb[q + 1], nb[q]],
                        [c0, c1, c1, c0],
                    );
                    emit_walk_strip(m, frs[q], frs[q + 1], hs[q], hs[q + 1], rs[q], rs[q + 1], wys[q], wys[q + 1], ws[q], ws[q + 1], eys[q], eys[q + 1], 1);
                }
            } else {
                let (ia, ib) = (da - o.gutter_depth, db - o.gutter_depth);
                let face = [side * a.nx * -1.0, side * a.nz * -1.0];
                // each vertex's height above the gutter flow line (the renderer's kerb-face grime).
                m.quad_kerb_face(
                    Layer::CurbFace,
                    [p3(a.at(side * ha), ia), p3(b.at(side * hb), ib), p3(b.at(side * hb), kb), p3(a.at(side * ha), ka)],
                    [curb_face_c; 4],
                    Some(face),
                    [0.0, 0.0, (kb - ib).max(0.0) as f32, (ka - ia).max(0.0) as f32],
                );
                let (wya, wyb) = (o.sidewalk_surface_y(da, ha + ra, ha), o.sidewalk_surface_y(db, hb + rb, hb));
                if let Some(cw) = site_cut_win.filter(|w| pa > 0.0 && pb > 0.0 && b.s > w.lo + 1e-4 && a.s < w.hi - 1e-4 && dep_a <= 0.0 && dep_b <= 0.0) {
                    // Subdivide the 36-in sloped commercial driveway apron so tire-track wear
                    // flows unbroken from the 1-in gutter lip onto the commercial crossing slabs.
                    let ns = ((b.s - a.s).abs() / 0.65).ceil().clamp(2.0, 14.0) as usize;
                    for js in 0..ns {
                        let t0 = js as f64 / ns as f64;
                        let t1 = (js + 1) as f64 / ns as f64;
                        let f0 = if js == 0 { a } else { a.split(b, a.s + (b.s - a.s) * t0) };
                        let f1 = if js + 1 == ns { b } else { a.split(b, a.s + (b.s - a.s) * t1) };
                        let (h0, h1) = (lerp(ha, hb, t0), lerp(ha, hb, t1));
                        let (r0, r1) = (lerp(ra, rb, t0), lerp(ra, rb, t1));
                        let (k0, k1) = (lerp(ka, kb, t0), lerp(ka, kb, t1));
                        let (wy0, wy1) = (lerp(wya, wyb, t0), lerp(wya, wyb, t1));
                        let c0_lo = commercial_driveway_tint(walk_tint, &cw, f0.s, 0.0, true);
                        let c1_lo = commercial_driveway_tint(walk_tint, &cw, f1.s, 0.0, true);
                        let c0_hi = commercial_driveway_tint(walk_tint, &cw, f0.s, 0.20, true);
                        let c1_hi = commercial_driveway_tint(walk_tint, &cw, f1.s, 0.20, true);
                        m.quad(
                            Layer::Ramp,
                            [
                                p3(f0.at(side * h0), k0),
                                p3(f1.at(side * h1), k1),
                                p3(f1.at(side * (h1 + r1)), wy1),
                                p3(f0.at(side * (h0 + r0)), wy0),
                            ],
                            [c0_lo, c1_lo, c1_hi, c0_hi],
                            None,
                        );
                    }
                } else {
                    let top_col = |s: f64, d: f64, dep: f64| if d > 0.0 { if garage_at(s) { crate::street_dress::GARAGE_APRON_RGB } else if apron_at(s, dep) { walk_tint } else { ramp_c } } else { curb_top_c };
                    m.quad(
                        if pa > 0.0 || pb > 0.0 { Layer::Ramp } else { Layer::CurbTop },
                        [p3(a.at(side * ha), ka), p3(b.at(side * hb), kb), p3(b.at(side * (hb + rb)), wyb), p3(a.at(side * (ha + ra)), wya)],
                        [top_col(a.s, pa, dep_a), top_col(b.s, pb, dep_b), top_col(b.s, pb, dep_b), top_col(a.s, pa, dep_a)],
                        None,
                    );
                }
                emit_walk_strip(m, a, b, ha, hb, ra, rb, wya, wyb, wa, wb, eya, eyb, pieces);
            }
            // Embedded SF DPW Standard Plan 87,171 commercial driveway saw-cut & expansion joints
            // (apron break line, flare wings, panel grid, gutter seam) — works globally for any
            // registered `SiteDriveway` without per-site meshes.
            if with_edges {
                if let Some(cw) = site_cut_win {
                    let lift = o.marking_lift;
                    let jw = 0.032; // crisp 1.25-in weathered concrete saw-cut / expansion joint
                    let span_len = (b.s - a.s).max(1e-6);
                    let surface_at = |s_val: f64, u_dist: f64| -> [f64; 3] {
                        let t = ((s_val - a.s) / span_len).clamp(0.0, 1.0);
                        let fr = if t <= 1e-6 { a } else if t >= 1.0 - 1e-6 { b } else { a.split(b, s_val) };
                        let d_i = lerp(da, db, t);
                        let h_i = lerp(ha, hb, t);
                        let dep_i = lerp(dep_a, dep_b, t);
                        let (k_i, r_i, _) = section(s_val, d_i, dep_i);
                        let wy_i = o.sidewalk_surface_y(d_i, h_i + r_i, h_i);
                        let w_i = lerp(wa, wb, t);
                        let ey_i = lerp(eya, eyb, t);
                        let y = if u_dist <= r_i {
                            let f = (u_dist / r_i.max(1e-6)).clamp(0.0, 1.0);
                            k_i + (wy_i - k_i) * f
                        } else {
                            let f = ((u_dist - r_i) / (w_i - r_i).max(1e-6)).clamp(0.0, 1.0);
                            wy_i + (ey_i - wy_i) * f
                        };
                        p3(fr.at(side * (h_i + u_dist)), y + lift)
                    };
                    let mut emit_joint = |s0: f64, s1: f64, u0: f64, u1: f64| {
                        let s0 = s0.clamp(a.s, b.s);
                        let s1 = s1.clamp(a.s, b.s);
                        if s1 <= s0 + 1e-4 || u1 <= u0 + 1e-4 {
                            return;
                        }
                        m.quad(
                            Layer::Marking,
                            [surface_at(s0, u0), surface_at(s1, u0), surface_at(s1, u1), surface_at(s0, u1)],
                            [JOINT_CONCRETE; 4],
                            None,
                        );
                    };
                    let apron_d = o.driveway.depth.min(walk);
                    // 1. 36-in apron break joint parallel to the curb across the full flare width.
                    emit_joint(cw.flare_lo, cw.flare_hi, (apron_d - jw * 0.5).max(0.0), apron_d + jw * 0.5);
                    // 2. 1-in depressed gutter lip concrete seam along the curb edge.
                    emit_joint(cw.flare_lo, cw.flare_hi, 0.0, jw * 1.15);
                    // 3. Mid-walk longitudinal expansion joint across the commercial crossing.
                    let mid_u = 0.5 * (apron_d + walk);
                    if walk > apron_d + 1.2 {
                        emit_joint(cw.lo, cw.hi, mid_u - jw * 0.4, mid_u + jw * 0.4);
                    }
                    // 4. Transverse saw-cut joints: outer flares, inner flares, and ~2.6 m commercial slab grid.
                    let n_panels = ((cw.hi - cw.lo) / 2.6).round().clamp(2.0, 6.0) as usize;
                    let mut joints_s = vec![cw.flare_lo, cw.lo, cw.hi, cw.flare_hi];
                    for p_idx in 1..n_panels {
                        joints_s.push(cw.lo + (cw.hi - cw.lo) * p_idx as f64 / n_panels as f64);
                    }
                    for sj in joints_s {
                        if sj >= a.s - jw && sj <= b.s + jw {
                            // Split at apron break line so the joint hugs both the 14% ramp and flat walk.
                            emit_joint(sj - jw * 0.5, sj + jw * 0.5, 0.0, apron_d);
                            emit_joint(sj - jw * 0.5, sj + jw * 0.5, apron_d, walk);
                        }
                    }
                }
                // Flush poured-concrete bus pad in the curb lane beside an adjacent red bus-zone curb
                // (`Layer::Marking` like colored bike lanes so `paving.rs` keeps carriageway ownership clean).
                if let Some(pad_w_raw) = bus_pad_w {
                    let lift = o.marking_lift * 0.75;
                    let joint_lift = o.marking_lift * 1.10;
                    let bw_a = pad_w_raw.min(ha * 0.85);
                    let bw_b = pad_w_raw.min(hb * 0.85);
                    if bw_a > 0.5 && bw_b > 0.5 {
                        let ga = (ha - o.gutter_width).max(ha - bw_a);
                        let gb = (hb - o.gutter_width).max(hb - bw_b);
                        let pad_pt = |fr: Frame, idx: usize, h_edge: f64, u_abs: f64, dz: f64| {
                            let u_signed = side * u_abs;
                            p3(fr.at(u_signed), g.pavement_y(o, idx, u_signed, h_edge) + dz)
                        };
                        // Inner lane portion (crown slope) + outer gutter pan portion.
                        for (u0a, u1a, u0b, u1b) in [
                            (ha - bw_a, ga, hb - bw_b, gb),
                            (ga, ha, gb, hb),
                        ] {
                            if (u1a - u0a) > 0.02 && (u1b - u0b) > 0.02 {
                                m.quad(
                                    Layer::Marking,
                                    [
                                        pad_pt(a, i, ha, u0a, lift),
                                        pad_pt(b, i + 1, hb, u0b, lift),
                                        pad_pt(b, i + 1, hb, u1b, lift),
                                        pad_pt(a, i, ha, u1a, lift),
                                    ],
                                    [BUS_PAD_CONCRETE; 4],
                                    None,
                                );
                            }
                        }
                        // Crisp dark concrete expansion joint along the bus pad outer edge and end.
                        let jw = 0.045;
                        m.quad(
                            Layer::Marking,
                            [
                                pad_pt(a, i, ha, ha - bw_a, joint_lift),
                                pad_pt(b, i + 1, hb, hb - bw_b, joint_lift),
                                pad_pt(b, i + 1, hb, hb - bw_b + jw, joint_lift),
                                pad_pt(a, i, ha, ha - bw_a + jw, joint_lift),
                            ],
                            [JOINT_CONCRETE; 4],
                            None,
                        );
                    }
                }
            }
            if level {
                continue;
            }
            // Frontage: level with the walk edge, FRONTAGE_LIFT_M proud. Its depth is
            // read at the span's two frames; with `--front-walk-floor` also at frames
            // every FRONTAGE_SAMPLE_M between them, so a front yard is paved up to its
            // own facade, not to the line between the facades met at the span's ends
            // (a deeper-set house kept a strip of lowered ground against its wall).
            let (out_x_a, out_x_b) = (ha + wa.max(ra), hb + wb.max(rb));
            let by_leg = retained || self.by_leg_junction(e, mid_s);
            let step = o.frontage_step;
            let emit_frontage_piece = |m: &mut TileMesh, pa_fr: Frame, pb_fr: Frame, ey0: f64, ey1: f64, mut ox0: f64, mut ox1: f64, fa: f64, fb: f64| {
                let (mut oy0, mut oy1) = (ey0, ey1);
                let mut sealed_to_site = false;
                if fa > step || fb > step {
                    let site_lift = e.site_frontage_lift(k, 0.5 * (pa_fr.s + pb_fr.s));
                    if let Some(lift) = site_lift {
                        let in_a = pa_fr.at(side * (half + walk));
                        let in_b = pb_fr.at(side * (half + walk));
                        let out_a = pa_fr.at(side * (half + walk + fa));
                        let out_b = pb_fr.at(side * (half + walk + fb));
                        let out_ya = self.ground(out_a[0], out_a[1]) + o.road_lift + lift;
                        let out_yb = self.ground(out_b[0], out_b[1]) + o.road_lift + lift;
                        m.quad(
                            Layer::Sidewalk,
                            [
                                p3(in_a, ey0),
                                p3(in_b, ey1),
                                p3(out_b, out_yb),
                                p3(out_a, out_ya),
                            ],
                            [walk_tint; 4],
                            None,
                        );
                        ox0 += fa;
                        ox1 += fb;
                        oy0 = out_ya;
                        oy1 = out_yb;
                        sealed_to_site = fa > step && fb > step;
                    } else {
                        let (ya, yb) = (ey0 + o.frontage_lift, ey1 + o.frontage_lift);
                        // (`--ground-level`) the house's own yard past the property line, from its planned front
                        if !(crate::grounding::ground_level() && self.frontage_ground_level(m, ei, &pa_fr, &pb_fr, side, walk, fa, fb, ya, yb, walk_tint)) {
                            m.quad(
                                Layer::Sidewalk,
                                [
                                    p3(pa_fr.at(side * (half + walk)), ya),
                                    p3(pb_fr.at(side * (half + walk)), yb),
                                    p3(pb_fr.at(side * (half + walk + fb)), yb),
                                    p3(pa_fr.at(side * (half + walk + fa)), ya),
                                ],
                                [walk_tint; 4],
                                None,
                            );
                        }
                        ox0 += fa;
                        ox1 += fb;
                        oy0 = ya;
                        oy1 = yb;
                    }
                }
                if !with_edges || sealed_to_site {
                    return;
                }
                // Verge bank from the outer edge down (or up) to the carpet.
                let out_a = [side * pa_fr.nx, side * pa_fr.nz];
                let out_b = [side * pb_fr.nx, side * pb_fr.nz];
                if by_leg {
                    // (by a junction with a structure's leg: a face, as its corners.)
                    self.ring_edge(m, pa_fr.at(side * ox0), oy0, out_a, pb_fr.at(side * ox1), oy1, out_b, true, true);
                } else {
                    self.bank(m, Some(ei), pa_fr.at(side * ox0), oy0, out_a, pb_fr.at(side * ox1), oy1, out_b, true);
                }
            };
            for j in 0..pieces {
                let (ta, tb) = (j as f64 / pieces as f64, (j + 1) as f64 / pieces as f64);
                let (pa_fr, pb_fr) = (frame_at(j), frame_at(j + 1));
                let (ey0, ey1) = (lerp(eya, eyb, ta), lerp(eya, eyb, tb));
                let (ox0, ox1) = (lerp(out_x_a, out_x_b, ta), lerp(out_x_a, out_x_b, tb));
                let (fa, fb) = (f_depths[j], f_depths[j + 1]);
                // Where frontage jumps abruptly at a building corner (zero on
                // one end, deep on the other), bisect to the exact corner
                // station so the frontage steps squarely with a clean vertical
                // concrete cheek face instead of shearing a diagonal triangle
                // and twisted triangular verge pit across the plaza.
                if o.pavement_repairs && !met && (fa <= step) != (fb <= step) && (fa - fb).abs() > step * 2.0 {
                    let a_has = fa > step;
                    let (mut lo_s, mut hi_s) = (pa_fr.s, pb_fr.s);
                    let (mut lo_f, mut hi_f) = (fa, fb);
                    for _ in 0..8 {
                        let mid = 0.5 * (lo_s + hi_s);
                        let mf = pa_fr.split(pb_fr, mid);
                        let fd = self.frontage_depth(ei, &mf, side, walk);
                        if (fd > step) == a_has {
                            lo_s = mid;
                            lo_f = fd;
                        } else {
                            hi_s = mid;
                            hi_f = fd;
                        }
                    }
                    let span_s = (pb_fr.s - pa_fr.s).max(1e-9);
                    let mid_s = 0.5 * (lo_s + hi_s);
                    let u_mid = ((mid_s - pa_fr.s) / span_s).clamp(0.0, 1.0);
                    let fr_mid = if u_mid <= 1e-6 {
                        pa_fr
                    } else if u_mid >= 1.0 - 1e-6 {
                        pb_fr
                    } else {
                        pa_fr.split(pb_fr, mid_s)
                    };
                    let ey_mid = lerp(ey0, ey1, u_mid);
                    let ox_mid = lerp(ox0, ox1, u_mid);
                    if mid_s - pa_fr.s > 1e-4 {
                        emit_frontage_piece(m, pa_fr, fr_mid, ey0, ey_mid, ox0, ox_mid, fa, lo_f);
                    }
                    if with_edges {
                        let ey_top = ey_mid + o.frontage_lift;
                        let f_deep = lo_f.max(hi_f);
                        let p_in = fr_mid.at(side * ox_mid);
                        let p_out = fr_mid.at(side * (ox_mid + f_deep));
                        // (`--sidewalk-blend`) beside a plaza or setback the ground overlay stitches
                        // flush to the walk (`flanked_plaza_side`), the cheek closes only that shallow
                        // step, one kerb face down, as `bank_blended` does: not `RETAINING_TUCK_M`
                        // down into the open plaza.
                        let stitched = o.sidewalk_blend && self.flanked_plaza_side(p_in, ey_mid, [side * fr_mid.nx, side * fr_mid.nz], Some(ei));
                        let foot = |p: [f64; 2]| {
                            if stitched {
                                ey_mid - o.curb_face_height
                            } else {
                                (self.edge_ground(p[0], p[1]) - o.verge_undercut).min(ey_top) - RETAINING_TUCK_M
                            }
                        };
                        let cheek_n = if a_has { [fr_mid.tx, fr_mid.tz] } else { [-fr_mid.tx, -fr_mid.tz] };
                        m.quad(
                            Layer::CurbFace,
                            [p3(p_in, ey_top), p3(p_out, ey_top), p3(p_out, foot(p_out)), p3(p_in, foot(p_in))],
                            [CURB_FACE(); 4],
                            Some(cheek_n),
                        );
                    }
                    if pb_fr.s - mid_s > 1e-4 {
                        emit_frontage_piece(m, fr_mid, pb_fr, ey_mid, ey1, ox_mid, ox1, hi_f, fb);
                    }
                } else {
                    emit_frontage_piece(m, pa_fr, pb_fr, ey0, ey1, ox0, ox1, fa, fb);
                }
            }
        }
        // Up to the fitted seam the service drive owns the floor. Retaining
        // walls and the old sidewalk slab end at the sides of the entrance.
        if let Some(openings) = self.driveway_openings.get(&ei) {
            m.clip_faces(first_footway.0, openings, |_| true);
        }
        self.trim_arterial_footway(m, ei, first_footway.0, first_footway.1);
        // Lane paint along this span.
        if with_edges {
            self.emit_span_paint(m, ei, i);
            // (`--bikeways`) the kerbside bike lane as the city's network builds it.
            if self.bikeway(ei).is_some() {
                self.emit_bikeway(m, ei, i);
            }
            // (`--kerb-stalls`) the metered kerbs' stall marks along this span.
            if self.kerb_stalls.get(ei).is_some_and(|k| !k[0].is_empty() || !k[1].is_empty()) {
                self.emit_kerb_stalls(m, ei, i);
            }
            // (`--midblock-crossings`) a crossing between junctions whose centre lies in this span.
            if self.midblock.get(ei).is_some_and(|v| !v.is_empty()) {
                self.emit_midblock(m, ei, i);
            }
        }
        // a stub's end at a structure (`joins`): its open section capped.
        if e.structure_ends[0].is_some() && i == 0 && e.approach_start.is_none() {
            self.emit_stub_cap(m, ei, 0);
        }
        if e.structure_ends[1].is_some() && i + 2 == g.stations.len() && e.approach_end.is_none() {
            self.emit_stub_cap(m, ei, 1);
        }
    }

    /// Station `s` of run `e` lies within its junction trim and a bank's
    /// reach of an end at a junction with a structure's leg (`joins`): its
    /// banks there would lie over the junction's pad.
    fn by_leg_junction(&self, e: &Entry, s: f64) -> bool {
        if self.o.structures.is_none() {
            return false;
        }
        [(e.approach_start, s), (e.approach_end, e.length - s)].iter().any(|&(app, d)| {
            app.is_some_and(|(n, a)| {
                let node = &self.plan.nodes[n];
                node.approaches.iter().any(|x| self.plan.entries[x.entry].structure_leg.is_some()) && d < node.approaches[a].trim + self.o.verge_reach + self.o.max_step
            })
        })
    }

    /// The cap over a stub's open end where it meets a structure
    /// (`joins::StructureEnd`): a vertical face in the kerb face's concrete
    /// over the stub's section beyond what the structure's own end face
    /// closes (its roadway and barriers, `StructureEnd::closed`), from the
    /// drawn surface (kerb top, ramp, footway, frontage, the bank to its
    /// foot) down under the ground carpet, `CAP_SET_BACK_M` inside the stub.
    fn emit_stub_cap(&self, m: &mut TileMesh, ei: usize, end: usize) {
        let o = &self.o;
        let e = &self.plan.entries[ei];
        let g = &self.geoms[ei];
        let Some(joins) = o.structures.as_ref() else { return };
        let Some(se) = e.structure_ends[end].and_then(|j| joins.ends.get(j)) else { return };
        let n = g.stations.len();
        if n < 2 {
            return;
        }
        let (i, j) = if end == 0 { (0, 1) } else { (n - 1, n - 2) };
        let (f0, f1) = (g.stations[i], g.stations[j]);
        // An angled deck and a square-ended street leave a wedge outside
        // the bend. Its sides are the actual end frames of the two ribbons.
        if let Some(q) = se.line.get(1) {
            let (dx, dz) = (q[0] - se.at[0], q[1] - se.at[1]);
            let len = dx.hypot(dz);
            let direction = if end == 0 { 1.0 } else { -1.0 };
            let turn = (f0.tx * dz - f0.tz * dx) * direction;
            if len > 0.0 && turn.abs() > len * 1e-6 {
                let a = f0.at(-turn.signum() * direction * e.half);
                let b = [se.at[0] - turn.signum() * dz * se.half / len,
                         se.at[1] + turn.signum() * dx * se.half / len];
                let datum = g.datums[i];
                let color = self.run_tints(ei).0;
                m.tri(Layer::Carriageway, [
                    p3([f0.x, f0.z], o.cross_section_y(datum, 0.0, e.half)),
                    p3(a, o.cross_section_y(datum, e.half, e.half)),
                    p3(b, o.cross_section_y(datum, se.half, se.half)),
                ], [color; 3]);
            }
        }
        let step = (f1.s - f0.s).abs().max(1e-6);
        let t = (CAP_SET_BACK_M / step).min(0.5);
        let lerp = |p: f64, q: f64| p + (q - p) * t;
        let f = plan::Frame { s: lerp(f0.s, f1.s), x: lerp(f0.x, f1.x), z: lerp(f0.z, f1.z), nx: f0.nx, nz: f0.nz, miter: f0.miter, tx: f0.tx, tz: f0.tz };
        let d = lerp(g.datums[i], g.datums[j]);
        let out = if end == 0 { [-f0.tx, -f0.tz] } else { [f0.tx, f0.tz] };
        let half = e.half;
        let raised = self.datum_raise(ei, i) > RAISED_M;
        for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
            let raw_walk = e.walks[k];
            let walk = if o.underpass_bridge_fix && raw_walk >= o.min_sidewalk_width {
                g.walk_at(k, i, raw_walk)
            } else {
                raw_walk
            };
            let drawn = raw_walk >= o.min_sidewalk_width
                && walk > 1e-3
                && !e.walk_yield_spans[k].iter().any(|sp| f.s >= sp[0] && f.s <= sp[1]);
            if !drawn && !raised {
                continue;
            }
            // (offset, top) across the section, outward from the carriageway.
            let mut prof: Vec<(f64, f64)> = vec![(0.0, o.cross_section_y(d, 0.0, half)), (half, d - o.gutter_depth)];
            let mut outer = (half, d - o.gutter_depth);
            if drawn {
                let dep = mesh_dep(g, k, i);
                let ra = self.ramp_reach(dep).min(walk);
                prof.push((half, self.kerb_y(d, dep)));
                prof.push((half + ra, o.sidewalk_surface_y(d, half + ra, half)));
                let ey = o.sidewalk_surface_y(d, half + walk, half);
                prof.push((half + walk, ey));
                outer = (half + walk, ey);
                let met = o.underpass_bridge_fix && g.walk_met(k, i, raw_walk);
                let fd = if met { 0.0 } else { self.frontage_depth(ei, &f, side, walk) };
                if fd > o.frontage_step {
                    prof.push((half + walk, ey + o.frontage_lift));
                    prof.push((half + walk + fd, ey + o.frontage_lift));
                    outer = (half + walk + fd, ey + o.frontage_lift);
                }
            }
            // the bank to its foot (`bank`'s graded reach).
            let edge = f.at(side * outer.0);
            let drop = outer.1 - (self.edge_ground(edge[0], edge[1]) - o.verge_undercut);
            let reach = o.graded_bank_reach(drop);
            let foot = f.at(side * (outer.0 + reach));
            if !raised || self.surveyed_datum(e, [f.x, f.z], d).is_none() {
                prof.push((outer.0 + reach, self.bank_foot_y(foot, outer.1, Some(ei))));
            }
            // clipped to what the structure's own end face leaves open.
            let lo = se.closed.max(0.0);
            let mut pts: Vec<(f64, f64)> = vec![];
            for w in prof.windows(2) {
                let ((u0, y0), (u1, y1)) = (w[0], w[1]);
                if u1 <= lo {
                    continue;
                }
                if u0 < lo && u1 > u0 {
                    let t = (lo - u0) / (u1 - u0);
                    pts.push((lo, y0 + (y1 - y0) * t));
                } else if pts.is_empty() || pts.last() != Some(&(u0, y0)) {
                    pts.push((u0, y0));
                }
                pts.push((u1, y1));
            }
            for w in pts.windows(2) {
                let ((u0, y0), (u1, y1)) = (w[0], w[1]);
                if (u1 - u0).abs() < 1e-4 {
                    continue;
                }
                let (p0, p1) = (f.at(side * u0), f.at(side * u1));
                let base = |p: [f64; 2], top: f64| (self.edge_ground(p[0], p[1]) - o.verge_undercut).min(top) - RETAINING_TUCK_M;
                m.quad(Layer::CurbFace, [p3(p0, y0), p3(p1, y1), p3(p1, base(p1, y1)), p3(p0, base(p0, y0))], [CURB_FACE(); 4], Some(out));
            }
        }
    }

    /// The bike lane's green: the palette's, or with `--bikeways` the green
    /// colored pavement of the standards (crate::bikeway), encoded as the
    /// street shader decodes it with `--bike-lane-green` (as before without).
    fn bike_green(&self) -> [u8; 3] {
        match &self.bike_dims {
            Some(d) if self.o.bikeways && self.o.bike_lane_green => crate::bikeway::srgb_bytes(d.green),
            Some(d) if self.o.bikeways => crate::bikeway::albedo_bytes(d.green),
            _ => GREEN(),
        }
    }

    /// (`--bikeways`) A run's kerbside bike lane in span `i` (crate::bikeway):
    /// a two-way bikeway's broken yellow centre line, the buffer's diagonal
    /// markings, its tubular markers or its raised island, and the bicycle
    /// symbol with its arrow downstream after each intersection, per
    /// direction the lane carries. Each piece is drawn by the span its start
    /// lies in.
    /// (`--kerb-stalls`, `kerb_stalls`) Run `ei`'s stall marks in span `i`: on each kerb side's
    /// parking lane line (`parking_lane_width` in from the kerb), a T where two stalls meet (its
    /// bar along the line an arm each way, its stem an arm toward the kerb), an L at a run's end
    /// (its bar into the stall alone), white, the stall line's width, a `marking_lift` up.
    fn emit_kerb_stalls(&self, m: &mut TileMesh, ei: usize, i: usize) {
        let (Some(d), Some(sides)) = (self.stall_dims, self.kerb_stalls.get(ei)) else { return };
        let o = &self.o;
        let e = &self.plan.entries[ei];
        let g = &self.geoms[ei];
        let (a, b) = (g.stations[i], g.stations[i + 1]);
        let (da, db) = (g.datums[i], g.datums[i + 1]);
        let span = (b.s - a.s).max(1e-9);
        // a point on the drawn surface (its markings scaled with a taper as the paint is)
        let pt = |s: f64, u: f64| -> [f64; 3] {
            let h = self.half_at(ei, s);
            let u = if h == e.half { u } else { u * h / e.half.max(1e-6) };
            let t = (s - a.s) / span;
            let (pa, pb) = (a.at(u), b.at(u));
            let dat = da + (db - da) * t;
            [pa[0] + (pb[0] - pa[0]) * t, o.cross_section_y(dat, u, h) + o.marking_lift, pa[1] + (pb[1] - pa[1]) * t]
        };
        let white = WHITE();
        let hw = d.line / 2.0;
        // a quad from s0 to s1 between u0 and u1, cut to the span
        let mut paint = |s0: f64, s1: f64, u0: f64, u1: f64| {
            let (s0, s1) = (s0.max(a.s), s1.min(b.s));
            if s1 - s0 > 1e-4 {
                m.quad_kerb(Layer::Marking, [pt(s0, u0), pt(s1, u0), pt(s1, u1), pt(s0, u1)], [white; 4], [0.0, 0.0, 1.0, 1.0]);
            }
        };
        for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
            if sides[k].is_empty() {
                continue;
            }
            let line_u = side * (e.half - self.parking_lane_width(ei, k));
            let (bar_lo, bar_hi) = (line_u - hw, line_u + hw);
            // the stem from the line's kerb edge an arm toward the kerb
            let (stem_a, stem_b) = (line_u + side * hw, line_u + side * (hw + d.arm));
            let (stem_lo, stem_hi) = (stem_a.min(stem_b), stem_a.max(stem_b));
            for mk in crate::kerb_stalls::marks(&sides[k]) {
                let (at, from, to) = match mk {
                    crate::kerb_stalls::Mark::T(s) => (s, s - d.arm, s + d.arm),
                    crate::kerb_stalls::Mark::L(s, dir) => (s, s.min(s + dir * d.arm), s.max(s + dir * d.arm)),
                };
                if to < a.s || from > b.s {
                    continue;
                }
                paint(from, to, bar_lo, bar_hi);
                paint(at - hw, at + hw, stem_lo, stem_hi);
            }
        }
    }

    fn emit_bikeway(&self, m: &mut TileMesh, ei: usize, i: usize) {
        let (Some(st), Some(d)) = (self.bikeway(ei).copied(), self.bike_dims) else { return };
        let o = &self.o;
        let e = &self.plan.entries[ei];
        let g = &self.geoms[ei];
        let (a, b) = (g.stations[i], g.stations[i + 1]);
        let (da, db) = (g.datums[i], g.datums[i + 1]);
        let span = (b.s - a.s).max(1e-9);
        let (m0, m1) = (e.marking_trim_start.max(e.s0()), (e.length - e.marking_trim_end).min(e.s1()));
        let (lo, hi) = (a.s.max(m0), b.s.min(m1));
        if !(hi - lo > 0.05) {
            return;
        }
        // (`--street-tapers`) shift kerbside bikeway markings inward cleanly with `half_at(ei, s)`
        // instead of accordion-squashing every lane; skip spans where the bikeway drops or is seam-clipped.
        let shift_bike_u = |s: f64, u: f64, uc_side: f64| -> Option<f64> {
            let h = self.half_at(ei, s);
            let delta = (e.half - h).max(0.0);
            let u_new = if delta > 1e-4 { u - uc_side.signum() * delta } else { u };
            let (cl, ch) = g.clip_at(s, e.half);
            let lo_u = cl.max(-h + 0.04);
            let hi_u = ch.min(h - 0.04);
            if u_new < lo_u || u_new > hi_u || u_new * uc_side <= 0.0 {
                None
            } else {
                Some(u_new)
            }
        };
        let pt = |s: f64, u: f64, lift: f64| -> [f64; 3] {
            let h = self.half_at(ei, s);
            let t = (s - a.s) / span;
            let (pa, pb) = (a.at(u), b.at(u));
            let dat = da + (db - da) * t;
            [pa[0] + (pb[0] - pa[0]) * t, o.cross_section_y(dat, u, h) + lift, pa[1] + (pb[1] - pa[1]) * t]
        };
        let lines = &self.lines[ei];
        let white = WHITE();
        for lane in lines.iter().filter(|l| l.role == "cycle-lane") {
            let (uc, w) = (lane.u, lane.width);
            let smid = 0.5 * (lo + hi);
            let Some(uc_mid) = shift_bike_u(smid, uc, uc) else {
                continue;
            };
            if shift_bike_u(lo, uc - w * 0.5, uc).is_none()
                || shift_bike_u(lo, uc + w * 0.5, uc).is_none()
                || shift_bike_u(hi, uc - w * 0.5, uc).is_none()
                || shift_bike_u(hi, uc + w * 0.5, uc).is_none()
            {
                continue;
            }
            let pt_bike = |s: f64, u: f64, lift: f64| -> [f64; 3] {
                let h = self.half_at(ei, s);
                let delta = (e.half - h).max(0.0);
                let (cl, ch) = g.clip_at(s, e.half);
                let lo_u = cl.max(-h + 0.03);
                let hi_u = ch.min(h - 0.03);
                let raw = if delta > 1e-4 { u - uc.signum() * delta } else { u };
                let u_s = if hi_u > lo_u { raw.clamp(lo_u, hi_u) } else { 0.5 * (lo_u + hi_u) };
                pt(s, u_s, lift)
            };
            let _ = uc_mid;
            let buffer = lines.iter().filter(|l| l.role == "cycle-buffer").min_by(|x, y| (x.u - uc).abs().total_cmp(&(y.u - uc).abs())).map(|l| (l.u, l.width));
            // a. a two-way bikeway's broken yellow centre line (Section 9E.13), phased from the run's start
            if st.two_way {
                let period = d.centre_segment + d.centre_gap;
                let mut k = ((lo - m0) / period).floor();
                loop {
                    let s0 = m0 + k * period;
                    if s0 >= hi {
                        break;
                    }
                    let (p0, p1) = (s0.max(lo), (s0 + d.centre_segment).min(hi));
                    for [p0, p1] in self.cut_midblock(ei, p0, p1) {
                        if p1 > p0 + 0.02 {
                            let hw = d.line_width / 2.0;
                            m.quad_kerb(Layer::Marking, [pt_bike(p0, uc - hw, o.marking_lift), pt_bike(p1, uc - hw, o.marking_lift), pt_bike(p1, uc + hw, o.marking_lift), pt_bike(p0, uc + hw, o.marking_lift)], [YELLOW(); 4], [0.0, 0.0, 1.0, 1.0]);
                        }
                    }
                    k += 1.0;
                }
            }
            if buffer.is_none() && st.posts {
                // c'. no marked buffer: tubular markers along the lane's line on the traffic side
                let edge = lines.iter().filter(|l| l.role == "cycle-lane-edge").min_by(|x, y| x.u.abs().total_cmp(&y.u.abs())).map(|l| l.u);
                if let Some(ue) = edge {
                    let (mark, gap) = crate::paint::broken_line_pattern(&self.city.segments[e.road], &e.highway, o);
                    let step = ((mark + gap) / 2.0).max(1.0);
                    let mut k = ((lo - m0 - step / 2.0) / step).ceil().max(0.0);
                    loop {
                        let sp = m0 + step / 2.0 + k * step;
                        if sp >= hi || sp > m1 - step / 2.0 {
                            break;
                        }
                        if !self.midblock_gaps(ei).iter().any(|g| sp > g[0] && sp < g[1]) {
                            self.tubular_marker(m, pt_bike(sp, ue, 0.0), d.post_width / 2.0, d.post_height);
                        }
                        k += 1.0;
                    }
                }
            }
            if let Some((ub, wb)) = buffer {
                let (u_in, u_out) = (ub - wb / 2.0, ub + wb / 2.0);
                if shift_bike_u(lo, u_in, uc).is_some()
                    && shift_bike_u(lo, u_out, uc).is_some()
                    && shift_bike_u(hi, u_in, uc).is_some()
                    && shift_bike_u(hi, u_out, uc).is_some()
                {
                if st.island {
                    // d. the raised island over the buffer, a kerb's height, short of the run's ends
                    // (at a plain joint the island runs on into the next run: no nose, no gap)
                    let (j0, j1) = (e.approach_start.is_some(), e.approach_end.is_some());
                    let (is0, is1) = (if j0 { m0 + ISLAND_END_M } else { m0 }, if j1 { m1 - ISLAND_END_M } else { m1 });
                    let gaps = self.midblock_gaps(ei);
                    for [s0, s1] in self.cut_midblock(ei, lo.max(is0), hi.min(is1)) {
                    // a nose where the island stops for a junction or a mid-block crossing
                    let (nose0, nose1) = ((j0 && s0 == is0) || gaps.iter().any(|g| g[1] == s0), (j1 && s1 == is1) || gaps.iter().any(|g| g[0] == s1));
                    if s1 > s0 + 0.02 {
                        let hgt = o.curb_face_height;
                        let top = |s: f64, u: f64| pt_bike(s, u, hgt);
                        let base = |s: f64, u: f64| pt_bike(s, u, 0.0);
                        let first_island = m.layers.len();
                        m.quad(Layer::CurbTop, [top(s0, u_in), top(s1, u_in), top(s1, u_out), top(s0, u_out)], [CURB_TOP(); 4], None);
                        let nrm = [a.nx, a.nz];
                        for (u, out) in [(u_in, -1.0), (u_out, 1.0)] {
                            m.quad_kerb_face(Layer::CurbFace, [base(s0, u), base(s1, u), top(s1, u), top(s0, u)], [CURB_FACE(); 4], Some([nrm[0] * out, nrm[1] * out]), [0.0, 0.0, hgt as f32, hgt as f32]);
                        }
                        let tan = [a.tx, a.tz];
                        for (sx, out, here) in [(s0, -1.0, nose0), (s1, 1.0, nose1)] {
                            if here {
                                m.quad_kerb_face(Layer::CurbFace, [base(sx, u_in), base(sx, u_out), top(sx, u_out), top(sx, u_in)], [CURB_FACE(); 4], Some([tan[0] * out, tan[1] * out]), [0.0, 0.0, hgt as f32, hgt as f32]);
                            }
                        }
                        // The island's sides and noses can add bevel faces to the
                        // cap. All are absent from the neighbour's paving pass.
                        m.mark_edge_paving(first_island);
                    }
                    }
                } else if wb >= d.buffer_chevrons_from {
                    // b. diagonal buffer markings at 45 degrees (Section 9E.07 paras 15-16)
                    let lw = d.line_width * std::f64::consts::SQRT_2;
                    let mut k = ((lo - m0) / d.chevron_spacing).ceil();
                    loop {
                        let s0 = m0 + k * d.chevron_spacing;
                        if s0 >= hi {
                            break;
                        }
                        let gapped = self.midblock_gaps(ei).iter().any(|g| s0 + wb + lw > g[0] && s0 < g[1]);
                        if s0 + wb + lw <= m1 && !gapped {
                            m.quad_kerb(Layer::Marking, [pt_bike(s0, u_in, o.marking_lift), pt_bike(s0 + lw, u_in, o.marking_lift), pt_bike(s0 + wb + lw, u_out, o.marking_lift), pt_bike(s0 + wb, u_out, o.marking_lift)], [white; 4], [0.0, 0.0, 1.0, 1.0]);
                        }
                        k += 1.0;
                    }
                }
                if st.posts {
                    // c. tubular markers down the buffer's middle, N / 2 apart (Sections 3I.02, 3B.16)
                    let (mark, gap) = crate::paint::broken_line_pattern(&self.city.segments[e.road], &e.highway, o);
                    let step = ((mark + gap) / 2.0).max(1.0);
                    let mut k = ((lo - m0 - step / 2.0) / step).ceil().max(0.0);
                    loop {
                        let sp = m0 + step / 2.0 + k * step;
                        if sp >= hi || sp > m1 - step / 2.0 {
                            break;
                        }
                        if !self.midblock_gaps(ei).iter().any(|g| sp > g[0] && sp < g[1]) {
                            self.tubular_marker(m, pt_bike(sp, ub, 0.0), d.post_width / 2.0, d.post_height);
                        }
                        k += 1.0;
                    }
                }
                }
            }
            // e. the bicycle symbol, its arrow downstream, after each intersection per direction served
            let dirs: Vec<(f64, f64)> = if st.two_way {
                vec![(1.0, uc + w / 4.0), (-1.0, uc - w / 4.0)]
            } else if e.oneway {
                vec![(1.0, uc)]
            } else {
                vec![(if uc >= 0.0 { 1.0 } else { -1.0 }, uc)]
            };
            let need = 2.0 * d.symbol_gap + d.symbol_len + d.arrow_len;
            if m1 - m0 < need {
                continue;
            }
            for (dir, u0) in dirs {
                // after an intersection only (a plain joint between two runs is mid-block)
                if (dir > 0.0 && e.approach_start.is_none()) || (dir < 0.0 && e.approach_end.is_none()) {
                    continue;
                }
                let start = if dir > 0.0 { m0 + d.symbol_gap } else { m1 - d.symbol_gap };
                let arrow_at = start + dir * (d.symbol_len + d.symbol_gap);
                for (shape, at) in [(crate::bikeway::bicycle(d.symbol_len), start), (crate::bikeway::arrow(d.arrow_len), arrow_at)] {
                    if !(at >= lo && at < hi) || (dir < 0.0 && at == hi) {
                        continue;
                    }
                    for t in &shape {
                        let p = t.map(|q| pt_bike(at + dir * q[0], u0 + dir * q[1], o.marking_lift * 1.5));
                        m.tri_kerb(Layer::Marking, p, [white; 3], [0.5; 3]);
                    }
                }
            }
        }
    }

    /// (`--midblock-crossings`) The crossings between junctions whose centre
    /// lies in span `i` of run `ei`: the continental crosswalk across the
    /// carriageway (`crossing_stripes`, as a junction's), and for a signal or
    /// a beacon the limit line of each direction's traffic arriving, set back
    /// from the crosswalk by `stopBarClearance` (right-hand traffic: the +s
    /// direction keeps to the +u side of the run's centre line).
    fn emit_midblock(&self, m: &mut TileMesh, ei: usize, i: usize) {
        let o = &self.o;
        let e = &self.plan.entries[ei];
        let g = &self.geoms[ei];
        let (a, b) = (g.stations[i].s, g.stations[i + 1].s);
        let at = |s: f64, u: f64, lift: f64| -> [f64; 3] {
            let h = self.half_at(ei, s);
            let f = e.frame(s, false);
            let datum = self.datum_at_station(g, s).unwrap_or_else(|| self.ground(f.x, f.z) + o.road_lift);
            let xz = f.at(u);
            [xz[0], o.cross_section_y(datum, u, h) + lift, xz[1]]
        };
        for c in self.midblock[ei].iter().filter(|c| c.s >= a && c.s < b) {
            let (b0, b1) = (c.s - c.depth / 2.0, c.s + c.depth / 2.0);
            let h_cw = self.half_at(ei, c.s).min(self.half_at(ei, b0)).min(self.half_at(ei, b1));
            let (cl, ch) = g.clip_at(c.s, e.half);
            let (cl, ch) = (cl.max(-h_cw + 0.02), ch.min(h_cw - 0.02));
            let lift = o.junction_paint_lift;
            for v in &crate::paint::crossing_stripes(h_cw, o).stripes {
                if o.pavement_repairs {
                    marking::paint_tapered(
                        m,
                        g,
                        o,
                        e.half,
                        |s| self.half_at(ei, s),
                        [b0, b1],
                        |_s, h| {
                            let lim = (h - o.crosswalk_edge_inset).max(0.0);
                            let lo = v[0].max(-lim);
                            let hi = v[1].min(lim);
                            (hi - lo > 0.02).then_some([lo, hi])
                        },
                        marking::StripeWidth::AcrossRoad,
                        CROSSWALK(),
                        lift,
                    );
                    continue;
                }
                let (v0, v1) = (v[0].max(cl), v[1].min(ch));
                if v1 - v0 <= 0.02 {
                    continue;
                }
                for [d0, d1] in [[b0, c.s], [c.s, b1]] {
                    m.quad_kerb(Layer::Marking, [at(d0, v0, lift), at(d1, v0, lift), at(d1, v1, lift), at(d0, v1, lift)], [CROSSWALK(); 4], [0.0, 0.0, 1.0, 1.0]);
                }
            }
            if c.kind > 2 {
                continue;
            }
            let boundary = self.lines[ei].iter().find(|l| l.role == "centre" || l.role == "unpainted-centre" || l.role == "centre-turn-boundary").map(|l| l.u).unwrap_or(0.0);
            let inset = o.stop_bar_edge_inset;
            let bar_specs = if e.oneway {
                vec![(b0 - o.stop_bar_clearance, -1.0, true, false)]
            } else {
                vec![
                    (b0 - o.stop_bar_clearance, -1.0, false, true),
                    (b1 + o.stop_bar_clearance, 1.0, false, false),
                ]
            };
            for (d_near, dir, is_oneway, pos_side) in bar_specs {
                let d_far = d_near + dir * o.stop_bar_depth;
                let h_bar = self.half_at(ei, d_near).min(self.half_at(ei, d_far));
                let (cl_n, ch_n) = g.clip_at(d_near, e.half);
                let (cl_f, ch_f) = g.clip_at(d_far, e.half);
                let cl_b = cl_n.max(cl_f).max(-h_bar + inset);
                let ch_b = ch_n.min(ch_f).min(h_bar - inset);
                let (lo, hi) = if is_oneway {
                    (cl_b, ch_b)
                } else if pos_side {
                    (boundary.max(cl_b), ch_b)
                } else {
                    (cl_b, boundary.min(ch_b))
                };
                if hi - lo < 0.5 {
                    continue;
                }
                if o.pavement_repairs {
                    marking::paint_tapered(
                        m,
                        g,
                        o,
                        e.half,
                        |s| self.half_at(ei, s),
                        [d_near, d_far],
                        |_s, h| {
                            let lim = (h - inset).max(0.0);
                            let u0 = lo.max(-lim);
                            let u1 = hi.min(lim);
                            (u1 - u0 > 0.25).then_some([u0, u1])
                        },
                        marking::StripeWidth::AlongRoad,
                        WHITE(),
                        lift,
                    );
                } else {
                    m.quad_kerb(Layer::Marking, [at(d_near, lo, lift), at(d_far, lo, lift), at(d_far, hi, lift), at(d_near, hi, lift)], [WHITE(); 4], [0.0, 1.0, 1.0, 0.0]);
                }
            }
        }
    }

    /// (`--bikeways`) A tubular marker: an octagonal white post of radius
    /// `r`, `h` tall, anchored on a beveled dark rubber surface-mount base
    /// collar standing at `base`.
    pub(crate) fn tubular_marker(&self, m: &mut TileMesh, base: [f64; 3], r: f64, h: f64) {
        let n = 8;
        let c = WHITE();
        let rubber = [36, 38, 42];
        let rubber_top = [46, 49, 54];
        let ring = |rad: f64, k: usize, y: f64| {
            let t = k as f64 / n as f64 * std::f64::consts::TAU;
            [base[0] + rad * t.cos(), base[1] + y, base[2] + rad * t.sin()]
        };
        // Surface-mount rubber base plate & flex boot collar proportioned to
        // the CA MUTCD post radius `r` (`tubular-marker` minWidth / 2) and
        // tucked slightly under `base[1]` so cambered asphalt leaves no gap.
        let r_base = crate::bikeway::marker_foot_radius(r);
        let r_collar = r * 1.65;
        let y_tuck = -r * 0.3;
        let y_flange = r * 0.65;
        let y_bevel = r * 1.25;
        let y_collar = (r * 2.4).min(h * 0.25);
        for k in 0..n {
            let t = (k as f64 + 0.5) / n as f64 * std::f64::consts::TAU;
            let out = Some([t.cos(), t.sin()]);
            m.quad_kerb_face(
                Layer::Marking,
                [ring(r_base, k, y_tuck), ring(r_base, k + 1, y_tuck), ring(r_base, k + 1, y_flange), ring(r_base, k, y_flange)],
                [rubber; 4],
                out,
                [0.5; 4],
            );
            m.quad_kerb(
                Layer::Marking,
                [ring(r_base, k + 1, y_flange), ring(r_base, k, y_flange), ring(r_collar, k, y_bevel), ring(r_collar, k + 1, y_bevel)],
                [rubber, rubber, rubber_top, rubber_top],
                [0.5; 4],
            );
            m.quad_kerb_face(
                Layer::Marking,
                [ring(r_collar, k, y_bevel), ring(r_collar, k + 1, y_bevel), ring(r_collar, k + 1, y_collar), ring(r_collar, k, y_collar)],
                [rubber_top; 4],
                out,
                [0.5; 4],
            );
            m.quad_kerb(
                Layer::Marking,
                [ring(r_collar, k + 1, y_collar), ring(r_collar, k, y_collar), ring(r, k, y_collar), ring(r, k + 1, y_collar)],
                [rubber_top; 4],
                [0.5; 4],
            );
            m.quad_kerb_face(
                Layer::Marking,
                [ring(r, k, y_collar), ring(r, k + 1, y_collar), ring(r, k + 1, h), ring(r, k, h)],
                [c; 4],
                out,
                [0.5; 4],
            );
            m.tri_kerb(Layer::Marking, [[base[0], base[1] + h, base[2]], ring(r, k, h), ring(r, k + 1, h)], [c; 3], [0.5; 3]);
        }
    }

    /// CA MUTCD Section 3B.09 / 3B.12 lateral stripe bounds `[u0, u1]` at drawn half-width `h`.
    /// - Untapered (`h == orig_half`): exact original `[l.u - l.width/2, l.u + l.width/2]`.
    /// - Edge lines & kerbside bikeway lines shift cleanly inward with the narrowing curb (never squashing
    ///   lanes and never crossing the curb into the sidewalk).
    /// - Interior lane dividers hold their constant lane position and terminate cleanly before the tapering
    ///   outer edge line (discrete lane drop, never crossing into the sidewalk).
    fn tapered_line_across(l: &crate::paint::Line, orig_half: f64, h: f64, o: &crate::StreetOptions) -> Option<[f64; 2]> {
        let hw = l.width * 0.5;
        let margin = 0.02;
        if (h - orig_half).abs() <= 1e-4 {
            let u0 = l.u - hw;
            let u1 = l.u + hw;
            if u0 < -h + margin - 1e-4 || u1 > h - margin + 1e-4 {
                let c0 = u0.max(-h + margin);
                let c1 = u1.min(h - margin);
                return (c1 - c0 > 0.01).then_some([c0, c1]);
            }
            return Some([u0, u1]);
        }
        let delta = (orig_half - h).max(0.0);
        match l.role {
            "edge" => {
                let inset = (orig_half - l.u.abs()).max(hw + margin);
                let sgn = if l.u >= 0.0 { 1.0 } else { -1.0 };
                let u_new = sgn * (h - inset);
                if u_new * sgn <= hw + margin || u_new.abs() + hw > h - margin {
                    None
                } else {
                    Some([u_new - hw, u_new + hw])
                }
            }
            "cycle-lane" | "cycle-lane-edge" | "cycle-buffer" | "cycle-buffer-edge" | "cycle-buffer-inner" => {
                let sgn = if l.u >= 0.0 { 1.0 } else { -1.0 };
                let u_new = l.u - sgn * delta;
                if u_new * sgn <= hw + 0.05 || u_new.abs() + hw > h - margin {
                    None
                } else {
                    Some([u_new - hw, u_new + hw])
                }
            }
            "divider" => {
                // CA MUTCD 3B.09 discrete lane-drop termination: terminate cleanly before the tapering edge line.
                let edge_clear = o.gutter_width + o.edge_line_width + hw + 0.15;
                if l.u.abs() > h - edge_clear {
                    None
                } else {
                    Some([l.u - hw, l.u + hw])
                }
            }
            _ => {
                // Centerlines / TWLTL / median edges keep their alignment while inside the drawn carriageway.
                let edge_clear = o.gutter_width.min(0.25) + hw + margin;
                if l.u.abs() > h - edge_clear {
                    None
                } else {
                    Some([l.u - hw, l.u + hw])
                }
            }
        }
    }

    fn emit_span_paint(&self, m: &mut TileMesh, ei: usize, i: usize) {
        let o = &self.o;
        let e = &self.plan.entries[ei];
        let g = &self.geoms[ei];
        let lines = &self.lines[ei];
        if lines.is_empty() {
            return;
        }
        let (a, b) = (g.paving_frame(i), g.paving_frame(i + 1));
        let lo = a.s.max(e.marking_trim_start).max(e.s0());
        let hi = b.s.min(e.length - e.marking_trim_end).min(e.s1());
        if !(hi - lo > 0.05) {
            return;
        }
        let (da, db) = (g.datums[i], g.datums[i + 1]);
        let span = (b.s - a.s).max(1e-9);
        let at_raw = |s: f64, u: f64, h: f64| -> [f64; 3] {
            let t = ((s - a.s) / span).clamp(0.0, 1.0);
            let (pa, pb) = (a.at(u), b.at(u));
            let xz = [pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t];
            let d = da + (db - da) * t;
            [xz[0], o.cross_section_y(d, u, h) + o.marking_lift, xz[1]]
        };
        let (mark, gap) = crate::paint::broken_line_pattern(&self.city.segments[e.road], &e.highway, o);
        let ((cla, cha), (clb, chb)) = (g.clip(i, e.half), g.clip(i + 1, e.half));
        for l in lines {
            let c = match l.paint {
                crate::paint::Paint::White => WHITE(),
                crate::paint::Paint::Yellow => YELLOW(),
                crate::paint::Paint::Green => self.bike_green(),
                crate::paint::Paint::Red => crate::fillmore_geary::BUS_LANE_RED_RGB,
                crate::paint::Paint::None => continue,
            };
            if !(l.width > 0.0) {
                continue;
            }
            let mut pieces: Vec<[f64; 2]> = vec![];
            if l.dashed {
                let (dm, dg) = if l.role == "centre-turn-boundary" { (o.twltl_dash_mark, o.twltl_dash_gap) } else { (mark, gap) };
                let period = dm + dg;
                // Dashes are phased from the run's start, so neighbouring spans agree.
                let mut k = ((lo - e.marking_trim_start) / period).floor();
                loop {
                    let d0 = e.marking_trim_start + k * period;
                    if d0 > hi {
                        break;
                    }
                    let (s0, s1) = (d0.max(lo), (d0 + dm).min(hi));
                    if s1 > s0 + 0.02 {
                        pieces.push([s0, s1]);
                    }
                    k += 1.0;
                }
            } else {
                pieces.push([lo, hi]);
            }
            // (`--midblock-crossings`) no lane line across a mid-block crosswalk and its limit lines
            let pieces: Vec<[f64; 2]> = pieces.into_iter().flat_map(|p| self.cut_midblock(ei, p[0], p[1])).filter(|p| p[1] > p[0] + 0.02).collect();
            for [s0, s1] in pieces {
                if e.in_yield_span((s0 + s1) / 2.0) {
                    continue;
                }
                // each vertex's across-the-line coordinate, 0..1 (the renderer's worn-paint mask follows the line).
                if o.pavement_repairs {
                    marking::paint_tapered(
                        m,
                        g,
                        o,
                        e.half,
                        |s| self.half_at(ei, s),
                        [s0, s1],
                        |_s, h| Self::tapered_line_across(l, e.half, h, o),
                        marking::StripeWidth::AcrossRoad,
                        c,
                        o.marking_lift,
                    );
                } else {
                    let h0 = self.half_at(ei, s0);
                    let h1 = self.half_at(ei, s1);
                    let (Some([u0a, u1a]), Some([u0b, u1b])) = (
                        Self::tapered_line_across(l, e.half, h0, o),
                        Self::tapered_line_across(l, e.half, h1, o),
                    ) else {
                        continue;
                    };
                    let (cl, ch) = (cla.max(clb), cha.min(chb));
                    if u0a < cl - 0.01 || u1a > ch + 0.01 || u0b < cl - 0.01 || u1b > ch + 0.01 {
                        continue;
                    }
                    m.quad_kerb(Layer::Marking, [at_raw(s0, u0a, h0), at_raw(s1, u0b, h1), at_raw(s1, u1b, h1), at_raw(s0, u1a, h0)], [c; 4], [0.0, 0.0, 1.0, 1.0]);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // junctions
    // -----------------------------------------------------------------------

    /// The datum of approach `app`'s trimmed end frame (`junctionDatums`).
    fn approach_datum(&self, app: &Approach) -> (Frame, f64) {
        let f = crate::plan::approach_end_frame(&self.plan.entries, app);
        let terrain = self.ground(f.x, f.z) + self.o.road_lift;
        if let Some(d) = self.surveyed_datum(&self.plan.entries[app.entry], [f.x, f.z], terrain) {
            return (f, d);
        }
        // (`seams`) a run moved to meet a busier one's surface meets its pad there.
        if let Some(g) = self.geoms.get(app.entry).filter(|g| g.seamed) {
            if let Some(d) = self.datum_at_station(g, f.s) {
                return (f, d);
            }
        }
        (f, terrain)
    }

    fn junction_pad(&self, node: &Node, ends: &[(Frame, f64)]) -> ([f64; 3], Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let o = &self.o;
        let n = node.approaches.len();
        let mut rim = Vec::new();
        for (i, app) in node.approaches.iter().enumerate() {
            let (f, d) = ends[i];
            let s = if app.at_start { 1.0 } else { -1.0 };
            for lat in o.section_offsets(app.half) {
                rim.push(p3(f.at(s * lat), o.cross_section_y(d, lat, app.half)));
            }
            // The corner path from this approach to the next (interior stations: the kerb line).
            let path = &node.paths[i];
            let datums = self.path_datums(&path.stations, ends[path.a].1, ends[path.b].1, false);
            let last = path.stations.len().saturating_sub(1);
            for (k, st) in path.stations.iter().enumerate() {
                if k == 0 || k == last {
                    continue;
                }
                rim.push(p3([st.x, st.z], datums[k] - o.gutter_depth));
            }
        }
        let mean_d = ends.iter().map(|e| e.1).sum::<f64>() / n as f64;
        let mean_half = node.approaches.iter().map(|a| a.half).sum::<f64>() / n as f64;
        let center = p3(node.position, mean_d + o.cross_slope * mean_half);
        let triangles = junction::surface(center, &mut rim, || {
            let mut mouths = Vec::new();
            for (app, (frame, _)) in node.approaches.iter().zip(ends) {
                mouths.push(frame.at(0.0));
                let source = &self.city.segments[self.plan.entries[app.entry].road];
                for lane in source.lane_layout.iter().flatten().filter(|lane| lane.motor) {
                    mouths.push(frame.at(-lane.lateral));
                }
            }
            mouths
        });
        (center, rim, triangles)
    }

    pub(crate) fn traffic_junction_pad(&self, node: &Node) -> ([f32; 3], Vec<[f32; 3]>, Vec<[usize; 3]>) {
        let ends: Vec<_> = node.approaches.iter().map(|a| self.approach_datum(a)).collect();
        let (center, rim, triangles) = self.junction_pad(node, &ends);
        // Match the near street mesh's stored vertex positions.
        let vertex = |p: [f64; 3]| p.map(|v| v as f32);
        (vertex(center), rim.into_iter().map(vertex).collect(), triangles)
    }

    fn node_junction_ground(&self, node: &Node, ends: &[(Frame, f64)]) -> bool {
        if !self.o.pavement_repairs || !junction_ground() {
            return false;
        }
        // Surveyed bridge/rail crossings (e.g. Mariposa over the rail cut) carry measured
        // elevations that intentionally sit above the bare-earth DEM; do not bend their pads
        // or corner returns down toward the bare-earth terrain.
        !node.approaches.iter().zip(ends).any(|(a, (f, _))| {
            let terrain = self.ground(f.x, f.z) + self.o.road_lift;
            self.surveyed_datum(&self.plan.entries[a.entry], [f.x, f.z], terrain).is_some()
        })
    }

    pub(crate) fn emit_node(&self, m: &mut TileMesh, ni: usize, with_edges: bool) {
        let o = &self.o;
        let node: &Node = &self.plan.nodes[ni];
        let n = node.approaches.len();
        if n == 0 {
            return;
        }
        let ends: Vec<(Frame, f64)> = node.approaches.iter().map(|a| self.approach_datum(a)).collect();
        // (`seams`) a slip road merging alongside a through leg (`plan::Approach::merge_trim`)
        // is drawn by its own ribbon: no mouth in the pad, no corner either side of it.
        let merge: Vec<bool> = node.approaches.iter().map(|a| a.merge_trim.is_some() && o.pavement_repairs && crate::seams::road_seams()).collect();
        let use_jg = self.node_junction_ground(node, &ends);
        let pad = PAD();
        if use_jg {
            // --- the pad: one ring round the node, fanned from its centre. -------
            let ring = self.pad_ring(node, &ends, &merge, use_jg);
            let mean_half = node.approaches.iter().map(|a| a.half).sum::<f64>() / n as f64;
            // the fan subdivided every JUNCTION_GROUND_STEP_M along each spoke,
            // each point on the ground (+ road lift) plus an offset blended from
            // the apex's (the ring's mean offset and the crown) to its ring
            // point's, so the mouths meet their ribbons exactly and a long pad
            // (an acute fork's, cut back tens of metres) follows its slope
            // instead of standing as one flat slab across it.
            let lift = o.road_lift;
            let off: Vec<f64> = ring.iter().map(|(p, y)| y - (self.pad_ground(p[0], p[1]) + lift)).collect();
            let apex_off = off.iter().sum::<f64>() / off.len().max(1) as f64 + o.cross_slope * mean_half;
            // the fan's apex: a point the whole ring is seen from (its kernel's
            // centroid); a ring seen whole from no point (concave round its
            // corners, an approach cut back far past the others: a fifth of the
            // city's pads) is ear-clipped instead, the fan from the node had
            // folded over itself, two pad surfaces one over the other.
            let a = match Self::ring_kernel(&ring) {
                Some(k) => k,
                None => {
                    if self.emit_pad_clipped(m, &ring, &off, lift, pad) {
                        return self.emit_node_rest(m, ni, &ends, &merge, use_jg, with_edges);
                    }
                    node.position
                }
            };
            let reach = ring.iter().map(|(p, _)| ((p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2)).sqrt()).fold(0.0, f64::max);
            let levels = ((reach / JUNCTION_GROUND_STEP_M).ceil() as usize).max(1);
            let at = |k: usize, j: usize| -> [f64; 3] {
                let t = j as f64 / levels as f64;
                let r = ring[k].0;
                let x = [a[0] + (r[0] - a[0]) * t, a[1] + (r[1] - a[1]) * t];
                if j == levels {
                    return p3(r, ring[k].1);
                }
                p3(x, self.pad_ground(x[0], x[1]) + lift + apex_off + (off[k] - apex_off) * t)
            };
            let apex = p3(a, self.pad_ground(a[0], a[1]) + lift + apex_off);
            for k in 0..ring.len() {
                let q_k = (k + 1) % ring.len();
                let (p, q) = (ring[k].0, ring[q_k].0);
                if (p[0] - q[0]).abs() < 1e-9 && (p[1] - q[1]).abs() < 1e-9 {
                    continue;
                }
                m.tri(Layer::Carriageway, [apex, at(q_k, 1), at(k, 1)], [pad, pad, pad]);
                for j in 1..levels {
                    // (the fan's own winding: apex, q, p)
                    m.tri(Layer::Carriageway, [at(k, j), at(q_k, j), at(q_k, j + 1)], [pad, pad, pad]);
                    m.tri(Layer::Carriageway, [at(k, j), at(q_k, j + 1), at(k, j + 1)], [pad, pad, pad]);
                }
            }
        } else {
            let (apex, rim, triangles) = self.junction_pad(node, &ends);
            let vertex = |i| if i == 0 { apex } else { rim[i - 1] };
            for [a, b, c] in junction::faces(rim.len(), &triangles) {
                let [a, b, c] = [vertex(a), vertex(b), vertex(c)];
                if (b[0] - c[0]).abs() < 1e-9 && (b[2] - c[2]).abs() < 1e-9 {
                    continue;
                }
                m.tri(Layer::Carriageway, [a, c, b], [pad; 3]);
            }
        }
        self.emit_node_rest(m, ni, &ends, &merge, use_jg, with_edges);
    }

    /// A node's corner returns and paint (after its pad).
    fn emit_node_rest(&self, m: &mut TileMesh, ni: usize, ends: &[(Frame, f64)], merge: &[bool], use_jg: bool, with_edges: bool) {
        let o = &self.o;
        let node: &Node = &self.plan.nodes[ni];
        let merge_path = |p: &crate::plan::CornerPath| merge.get(p.a).copied().unwrap_or(false) || merge.get(p.b).copied().unwrap_or(false);
        // --- corner returns: kerb, ramps, footway, bank. ----------------------
        let first_corner_face = m.layers.len();
        let first_corner_vertex = m.positions.len();
        let retained = node.approaches.iter().zip(ends).any(|(a, (f, datum))| {
            self.plan.entries[a.entry].structure_leg.is_some()
                || (datum - (self.ground(f.x, f.z) + o.road_lift)).abs() > RAISED_M
        });
        for path in node.paths.iter().filter(|p| !merge_path(p)) {
            let datums = self.path_datums(&path.stations, ends[path.a].1, ends[path.b].1, use_jg);
            let st = &path.stations;
            let reach_full = o.curb_top_width + o.ramp_run;
            let deps: Vec<f64> = st
                .iter()
                .map(|s| match s.ang {
                    Some(ang) if !path.ramps.is_empty() && s.walk > reach_full + 0.05 => dep_at(&path.ramps, ang),
                    _ => 0.0,
                })
                .collect();
            // (`--market-brick`) a corner beside a surveyed brick run is laid in its brick (special_paving).
            let walk_c = [path.a, path.b]
                .iter()
                .filter_map(|&k| node.approaches.get(k).map(|ap| ap.entry))
                .find(|&ei| self.brick_walk(ei))
                .map_or_else(WALK, |ei| self.run_tints(ei).1);
            let walkless_corner = o.underpass_bridge_fix
                && st.first().is_none_or(|s| s.walk < o.min_sidewalk_width)
                && st.last().is_none_or(|s| s.walk < o.min_sidewalk_width);
            for k in 0..st.len().saturating_sub(1) {
                let (sa, sb) = (&st[k], &st[k + 1]);
                if (sa.x - sb.x).abs() < 1e-7 && (sa.z - sb.z).abs() < 1e-7 {
                    continue;
                }
                self.ring_span(m, ni, sa, sb, datums[k], datums[k + 1], deps[k], deps[k + 1], retained, with_edges, walk_c, walkless_corner);
            }
        }
        self.trim_arterial_corner(m, node, first_corner_face, first_corner_vertex);
        // --- junction paint: crosswalk bars and limit lines. ------------------
        // (none on a structure's leg: its mouth is the structure's own deck.)
        if with_edges && node.earns_paint {
            for (i, app) in node.approaches.iter().enumerate() {
                if self.plan.entries[app.entry].structure_leg.is_some() || merge[i] {
                    continue;
                }
                self.emit_approach_paint(m, node, app, ends[i].1);
            }
        }
    }

    /// A pad whose ring no fan covers once (`ring_kernel` None): the ring
    /// ear-clipped, each ear subdivided (the same count on every ear, so
    /// shared edges agree) so it follows the ground (+ road lift) with the
    /// ring's offsets from it blended across, its edges along the ring
    /// straight between their ring points (the mouths meet their ribbons
    /// exactly). False where the ring does not clip (not simple): the fan.
    fn emit_pad_clipped(&self, m: &mut TileMesh, ring: &[([f64; 2], f64)], off: &[f64], lift: f64, pad: [u8; 3]) -> bool {
        // (consecutive duplicate points dropped: a corner's first station on a mouth's corner)
        let mut keep: Vec<usize> = vec![];
        for k in 0..ring.len() {
            let p = ring[k].0;
            if keep.last().is_some_and(|&l| (ring[l].0[0] - p[0]).hypot(ring[l].0[1] - p[1]) < 1e-6) {
                continue;
            }
            keep.push(k);
        }
        while keep.len() > 1 && (ring[keep[0]].0[0] - ring[*keep.last().unwrap()].0[0]).hypot(ring[keep[0]].0[1] - ring[*keep.last().unwrap()].0[1]) < 1e-6 {
            keep.pop();
        }
        let n = keep.len();
        if n < 3 {
            return false;
        }
        let pts: Vec<[f64; 2]> = keep.iter().map(|&k| ring[k].0).collect();
        let area: f64 = (0..n).map(|k| { let (p, q) = (pts[k], pts[(k + 1) % n]); p[0] * q[1] - q[0] * p[1] }).sum();
        let ccw = area > 0.0;
        // ear clipping on the ring made counter-clockwise (indices into `pts`)
        let order: Vec<usize> = if ccw { (0..n).collect() } else { (0..n).rev().collect() };
        let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
        let mut idx = order.clone();
        let mut ears: Vec<[usize; 3]> = vec![];
        let mut guard = 0;
        while idx.len() > 3 && guard < 4 * n * n {
            guard += 1;
            let len = idx.len();
            let mut clipped = false;
            for k in 0..len {
                let (ia, ib, ic) = (idx[(k + len - 1) % len], idx[k], idx[(k + 1) % len]);
                let (a, b, c) = (pts[ia], pts[ib], pts[ic]);
                if cross(a, b, c) <= 1e-9 {
                    continue;
                }
                let ear = idx.iter().all(|&q| q == ia || q == ib || q == ic || { let r = pts[q]; !(cross(a, b, r) >= -1e-9 && cross(b, c, r) >= -1e-9 && cross(c, a, r) >= -1e-9) });
                if ear {
                    ears.push([ia, ib, ic]);
                    idx.remove(k);
                    clipped = true;
                    break;
                }
            }
            if !clipped {
                return false;
            }
        }
        if idx.len() == 3 {
            ears.push([idx[0], idx[1], idx[2]]);
        }
        let mut longest = 0.0f64;
        for e in &ears {
            for q in 0..3 {
                let (a, b) = (pts[e[q]], pts[e[(q + 1) % 3]]);
                longest = longest.max((a[0] - b[0]).hypot(a[1] - b[1]));
            }
        }
        let div = ((longest / JUNCTION_GROUND_STEP_M).ceil() as usize).clamp(1, 12);
        let ring_edge = |i: usize, j: usize| (i + 1) % n == j || (j + 1) % n == i;
        let y_of = |k: usize| ring[keep[k]].1;
        let off_of = |k: usize| off[keep[k]];
        for e in &ears {
            // a point at barycentric (u, v, w) of the ear, (i, j) of `div`
            let at = |i: usize, j: usize| -> [f64; 3] {
                let (u, v) = (i as f64 / div as f64, j as f64 / div as f64);
                let w = 1.0 - u - v;
                let (pa, pb, pc) = (pts[e[0]], pts[e[1]], pts[e[2]]);
                let x = [pa[0] * w + pb[0] * u + pc[0] * v, pa[1] * w + pb[1] * u + pc[1] * v];
                // a corner: its ring height; along a ring edge: straight between its ends
                let bc = [(w, e[0]), (u, e[1]), (v, e[2])];
                if let Some(&(_, k)) = bc.iter().find(|(t, _)| (*t - 1.0).abs() < 1e-9) {
                    return p3(x, y_of(k));
                }
                for q in 0..3 {
                    let (t0, k0) = bc[q];
                    let (t1, k1) = bc[(q + 1) % 3];
                    let (t2, _) = bc[(q + 2) % 3];
                    if t2.abs() < 1e-9 && ring_edge(k0, k1) {
                        return p3(x, (y_of(k0) * t0 + y_of(k1) * t1) / (t0 + t1).max(1e-12));
                    }
                }
                let o = off_of(e[0]) * w + off_of(e[1]) * u + off_of(e[2]) * v;
                p3(x, self.pad_ground(x[0], x[1]) + lift + o)
            };
            for j in 0..div {
                for i in 0..div - j {
                    // (the fan's winding: opposite the ring's; the ears run counter-clockwise)
                    let t1 = [at(i, j), at(i + 1, j), at(i, j + 1)];
                    m.tri(Layer::Carriageway, if ccw { [t1[0], t1[2], t1[1]] } else { t1 }, [pad, pad, pad]);
                    if i + j + 1 < div {
                        let t2 = [at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                        m.tri(Layer::Carriageway, if ccw { [t2[0], t2[2], t2[1]] } else { t2 }, [pad, pad, pad]);
                    }
                }
            }
        }
        true
    }

    /// A node's pad ring: each approach's mouth section (a merging slip's
    /// none), then the corner path to the next (its interior stations, the
    /// kerb line), with their heights.
    fn pad_ring(&self, node: &Node, ends: &[(Frame, f64)], merge: &[bool], use_jg: bool) -> Vec<([f64; 2], f64)> {
        let o = &self.o;
        let mut ring: Vec<([f64; 2], f64)> = vec![];
        for (i, app) in node.approaches.iter().enumerate() {
            let (f, d) = ends[i];
            let s = if app.at_start { 1.0 } else { -1.0 };
            if !merge[i] {
                for lat in o.section_offsets(app.half) {
                    ring.push((f.at(s * lat), o.cross_section_y(d, lat, app.half)));
                }
            }
            let path = &node.paths[i];
            if merge.get(path.a).copied().unwrap_or(false) || merge.get(path.b).copied().unwrap_or(false) {
                continue;
            }
            let datums = self.path_datums(&path.stations, ends[path.a].1, ends[path.b].1, use_jg);
            let last = path.stations.len().saturating_sub(1);
            for (k, st) in path.stations.iter().enumerate() {
                if k == 0 || k == last {
                    continue;
                }
                ring.push(([st.x, st.z], datums[k] - o.gutter_depth));
            }
        }
        ring
    }

    /// A point the whole ring can be seen from (the centroid of its kernel,
    /// the half-planes inside every edge), None where there is none (a ring
    /// not star-shaped: no fan covers it once).
    pub(crate) fn ring_kernel(ring: &[([f64; 2], f64)]) -> Option<[f64; 2]> {
        let n = ring.len();
        if n < 3 {
            return None;
        }
        let area: f64 = (0..n).map(|k| { let (p, q) = (ring[k].0, ring[(k + 1) % n].0); p[0] * q[1] - q[0] * p[1] }).sum();
        let ccw = area > 0.0;
        let (mut x0, mut x1, mut z0, mut z1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for (p, _) in ring {
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            z0 = z0.min(p[1]);
            z1 = z1.max(p[1]);
        }
        let mut poly = vec![[x0 - 1.0, z0 - 1.0], [x1 + 1.0, z0 - 1.0], [x1 + 1.0, z1 + 1.0], [x0 - 1.0, z1 + 1.0]];
        if !ccw {
            poly.reverse();
        }
        for k in 0..n {
            let (p, q) = (ring[k].0, ring[(k + 1) % n].0);
            let (ex, ez) = (q[0] - p[0], q[1] - p[1]);
            if ex.abs() < 1e-9 && ez.abs() < 1e-9 {
                continue;
            }
            // inside: left of p->q on a counter-clockwise ring, right on a clockwise one (shrunk 1 cm)
            let side = |r: [f64; 2]| { let c = ex * (r[1] - p[1]) - ez * (r[0] - p[0]); (if ccw { c } else { -c }) / ex.hypot(ez) - 0.01 };
            let mut out = vec![];
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                let (sa, sb) = (side(a), side(b));
                if sa >= 0.0 {
                    out.push(a);
                }
                if (sa >= 0.0) != (sb >= 0.0) {
                    let t = sa / (sa - sb);
                    out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
                }
            }
            poly = out;
            if poly.len() < 3 {
                return None;
            }
        }
        let a2: f64 = (0..poly.len()).map(|k| { let (p, q) = (poly[k], poly[(k + 1) % poly.len()]); p[0] * q[1] - q[0] * p[1] }).sum();
        if a2.abs() < 1e-4 {
            return None;
        }
        let (mut cx, mut cz) = (0.0, 0.0);
        for k in 0..poly.len() {
            let (p, q) = (poly[k], poly[(k + 1) % poly.len()]);
            let c = p[0] * q[1] - q[0] * p[1];
            cx += (p[0] + q[0]) * c;
            cz += (p[1] + q[1]) * c;
        }
        Some([cx / (3.0 * a2), cz / (3.0 * a2)])
    }

    /// (diagnostic) a node's pad fan: its triangles folded back over the
    /// others (the ring not star-shaped from its apex), and all of them.
    pub fn pad_folds(&self, ni: usize) -> (usize, usize) {
        let node: &Node = &self.plan.nodes[ni];
        if node.approaches.is_empty() {
            return (0, 0);
        }
        let ends: Vec<(Frame, f64)> = node.approaches.iter().map(|a| self.approach_datum(a)).collect();
        let merge: Vec<bool> = node.approaches.iter().map(|a| a.merge_trim.is_some() && self.o.pavement_repairs && crate::seams::road_seams()).collect();
        let use_jg = self.node_junction_ground(node, &ends);
        let ring = self.pad_ring(node, &ends, &merge, use_jg);
        let a = node.position;
        let cross: Vec<f64> = (0..ring.len()).map(|k| { let (p, q) = (ring[k].0, ring[(k + 1) % ring.len()].0); (p[0] - a[0]) * (q[1] - a[1]) - (p[1] - a[1]) * (q[0] - a[0]) }).filter(|c| c.abs() > 1e-6).collect();
        let pos = cross.iter().filter(|&&c| c > 0.0).count();
        let neg = cross.len() - pos;
        let folded = pos.min(neg);
        // (with `junction_ground`: none where the ring has a kernel (the fan
        // from its centroid) or ear-clips; the fan from the node else)
        if folded > 0 && use_jg {
            let lift = self.o.road_lift;
            let off: Vec<f64> = ring.iter().map(|(p, y)| y - (self.pad_ground(p[0], p[1]) + lift)).collect();
            if Self::ring_kernel(&ring).is_some() || self.emit_pad_clipped(&mut TileMesh::default(), &ring, &off, lift, PAD()) {
                return (0, cross.len());
            }
        }
        (folded, cross.len())
    }

    /// One datum per corner station, blended by chord length from A's to B's
    /// (with `junction_ground`, the ground at the station plus the road lift
    /// and that blend's offset from it, so a long corner follows its slope).
    fn path_datums(&self, st: &[CurbStation], da: f64, db: f64, use_jg: bool) -> Vec<f64> {
        let mut cum = vec![0.0];
        for k in 1..st.len() {
            cum.push(cum[k - 1] + ((st[k].x - st[k - 1].x).powi(2) + (st[k].z - st[k - 1].z).powi(2)).sqrt());
        }
        let total = cum.last().copied().unwrap_or(0.0).max(1e-9);
        if use_jg && st.len() >= 2 {
            let g = |k: usize| self.pad_ground(st[k].x, st[k].z) + self.o.road_lift;
            let (oa, ob) = (da - g(0), db - g(st.len() - 1));
            return cum.iter().enumerate().map(|(k, c)| g(k) + oa + (ob - oa) * c / total).collect();
        }
        cum.iter().map(|c| da + (db - da) * c / total).collect()
    }

    /// The ground a junction's pad and corner returns follow (`junction_ground`):
    /// the survey filtered over `PAD_SMOOTH_M` (a 3 x 3 binomial), so the pad
    /// carries no crease of the survey's bilinear cells nor a valley's V, but a
    /// sag or crest drawn round as a road's vertical curve is.
    fn pad_ground(&self, x: f64, z: f64) -> f64 {
        let r = PAD_SMOOTH_M;
        let mut sum = 0.0;
        for (dz, wz) in [(-r, 1.0), (0.0, 2.0), (r, 1.0)] {
            for (dx, wx) in [(-r, 1.0), (0.0, 2.0), (r, 1.0)] {
                sum += wx * wz * self.ground(x + dx, z + dz);
            }
        }
        sum / 16.0
    }

    #[allow(clippy::too_many_arguments)]
    fn ring_span(&self, m: &mut TileMesh, ni: usize, sa: &CurbStation, sb: &CurbStation, da: f64, db: f64, pa: f64, pb: f64, leg: bool, with_edges: bool, walk_c: [u8; 3], walkless_corner: bool) {
        let o = &self.o;
        let off = |s: &CurbStation, d: f64| [s.x + s.out[0] * d * s.scale, s.z + s.out[1] * d * s.scale];
        // a corner return lying on a neighbouring junction's pad (a cluster of
        // junctions: a traffic circle, a divided road's crossing) is not drawn:
        // its kerb and walk would stand over or under that pad at their own datum.
        let mid = [(sa.x + sb.x) / 2.0, (sa.z + sb.z) / 2.0];
        if self.pads.on_other_pad(mid[0], mid[1], ni) {
            return;
        }
        let (sa_walk, sb_walk) = if walkless_corner { (0.0, 0.0) } else { (sa.walk, sb.walk) };
        let walk_on_pad = {
            let (wm, om) = ((sa_walk + sb_walk) / 2.0, [(sa.out[0] + sb.out[0]) / 2.0, (sa.out[1] + sb.out[1]) / 2.0]);
            let wp = [mid[0] + om[0] * wm * 0.6, mid[1] + om[1] * wm * 0.6];
            wm > 0.0 && (self.pads.on_other_pad(wp[0], wp[1], ni) || self.pads.deep_in_own_pad(wp[0], wp[1], ni, CORNER_IN_PAD_M))
        };
        if walk_on_pad && o.pavement_repairs {
            // The footway behind this corner span lies inside a junction pad:
            // emitting a bare CurbFace + retaining back-face here would leave a
            // freestanding curb wall standing in the middle of the roadway.
            return;
        }
        let (wa, wb) = if walk_on_pad { (0.0, 0.0) } else { (sa_walk, sb_walk) };
        if !(wa > 0.0 || wb > 0.0) {
            if o.underpass_bridge_fix && self.crosses_separated_bridge_mouth(self.plan.nodes[ni].position, sa, sb) {
                return;
            }
            let (ia, ib) = (da - o.gutter_depth, db - o.gutter_depth);
            let (ka, kb) = (self.kerb_y(da, pa), self.kerb_y(db, pb));
            let face = [-(sa.out[0] + sb.out[0]), -(sa.out[1] + sb.out[1])];
            m.quad_kerb_face(Layer::CurbFace, [p3([sa.x, sa.z], ia), p3([sb.x, sb.z], ib), p3([sb.x, sb.z], kb), p3([sa.x, sa.z], ka)], [CURB_FACE(); 4], Some(face), [0.0, 0.0, (kb - ib).max(0.0) as f32, (ka - ia).max(0.0) as f32]);
            // A side with no footway: the bank starts at the kerb top.
            if with_edges { self.ring_edge(m, [sa.x, sa.z], ka, sa.out, [sb.x, sb.z], kb, sb.out, leg, false); }
            return;
        }
        let (ra, rb) = (self.ramp_reach(pa).min(wa.max(o.curb_top_width)), self.ramp_reach(pb).min(wb.max(o.curb_top_width)));
        let walk_y = |d: f64, dist: f64| o.curb_top_y(d) + o.footway_rise_at(dist);
        let (ramp_c, top_c) = (RAMP(), CURB_TOP());
        let (wa2, wb2) = (wa.max(ra), wb.max(rb));
        let edge_w = o.curb_top_width;
        let edging = wa2 > ra + edge_w * 2.0
            && wb2 > rb + edge_w * 2.0
            && self.open_verge_edge(off(sa, wa2), sa.out, off(sb, wb2), sb.out, None, Some(ni));
        let emit_ring_walk = |m: &mut TileMesh, a_st: &CurbStation, b_st: &CurbStation, d0: f64, d1: f64, r0: f64, r1: f64, w0: f64, w1: f64| {
            if !(w0 > r0 + 0.02 || w1 > r1 + 0.02) {
                return;
            }
            let (w0, w1) = (w0.max(r0), w1.max(r1));
            if edging && w0 > r0 + edge_w && w1 > r1 + edge_w {
                let (e0, e1) = (w0 - edge_w, w1 - edge_w);
                m.quad(
                    Layer::Sidewalk,
                    [p3(off(a_st, r0), walk_y(d0, r0)), p3(off(b_st, r1), walk_y(d1, r1)), p3(off(b_st, e1), walk_y(d1, e1)), p3(off(a_st, e0), walk_y(d0, e0))],
                    [walk_c; 4],
                    None,
                );
                m.quad(
                    Layer::CurbTop,
                    [p3(off(a_st, e0), walk_y(d0, e0)), p3(off(b_st, e1), walk_y(d1, e1)), p3(off(b_st, w1), walk_y(d1, w1)), p3(off(a_st, w0), walk_y(d0, w0))],
                    [top_c; 4],
                    None,
                );
            } else {
                m.quad(
                    Layer::Sidewalk,
                    [p3(off(a_st, r0), walk_y(d0, r0)), p3(off(b_st, r1), walk_y(d1, r1)), p3(off(b_st, w1), walk_y(d1, w1)), p3(off(a_st, w0), walk_y(d0, w0))],
                    [walk_c; 4],
                    None,
                );
            }
        };
        let chord_len = (sb.x - sa.x).hypot(sb.z - sa.z);
        if o.pavement_repairs && (pa - pb).abs() > 1e-4 && chord_len > 0.25 {
            let slices = (chord_len / 0.35).ceil().clamp(4.0, 8.0) as usize;
            let mut sts = Vec::with_capacity(slices + 1);
            let mut ds = Vec::with_capacity(slices + 1);
            let mut ps = Vec::with_capacity(slices + 1);
            let mut ks = Vec::with_capacity(slices + 1);
            let mut rs = Vec::with_capacity(slices + 1);
            let mut ws = Vec::with_capacity(slices + 1);
            let mut curb_pts = Vec::with_capacity(slices + 1);
            let mut back_pts = Vec::with_capacity(slices + 1);
            for q in 0..=slices {
                let t = q as f64 / slices as f64;
                let st = if q == 0 {
                    *sa
                } else if q == slices {
                    *sb
                } else {
                    let ox = sa.out[0] + (sb.out[0] - sa.out[0]) * t;
                    let oz = sa.out[1] + (sb.out[1] - sa.out[1]) * t;
                    let ol = ox.hypot(oz).max(1e-9);
                    CurbStation {
                        x: sa.x + (sb.x - sa.x) * t,
                        z: sa.z + (sb.z - sa.z) * t,
                        out: [ox / ol, oz / ol],
                        scale: sa.scale + (sb.scale - sa.scale) * t,
                        walk: sa.walk + (sb.walk - sa.walk) * t,
                        ang: None,
                        mouth: None,
                    }
                };
                let dq = da + (db - da) * t;
                let pq = pa + (pb - pa) * t;
                let wq = wa + (wb - wa) * t;
                let rq = self.ramp_reach(pq).min(wq.max(o.curb_top_width));
                let kq = self.kerb_y(dq, pq);
                curb_pts.push(p3([st.x, st.z], kq));
                back_pts.push(p3(off(&st, rq), walk_y(dq, rq)));
                sts.push(st);
                ds.push(dq);
                ps.push(pq);
                ks.push(kq);
                rs.push(rq);
                ws.push(wq);
            }
            let mut nc = vec![[0.0f64; 3]; slices + 1];
            let mut nb = vec![[0.0f64; 3]; slices + 1];
            let add_n = |dst: &mut [f64; 3], n: [f64; 3]| {
                dst[0] += n[0];
                dst[1] += n[1];
                dst[2] += n[2];
            };
            for q in 0..slices {
                let (c0, c1, b1, b0) = (curb_pts[q], curb_pts[q + 1], back_pts[q + 1], back_pts[q]);
                let mut n1 = cross(sub(c1, c0), sub(b1, c0));
                if n1[1] < 0.0 { n1 = [-n1[0], -n1[1], -n1[2]]; }
                add_n(&mut nc[q], n1);
                add_n(&mut nc[q + 1], n1);
                add_n(&mut nb[q + 1], n1);
                let mut n2 = cross(sub(b1, c0), sub(b0, c0));
                if n2[1] < 0.0 { n2 = [-n2[0], -n2[1], -n2[2]]; }
                add_n(&mut nc[q], n2);
                add_n(&mut nb[q + 1], n2);
                add_n(&mut nb[q], n2);
            }
            let flat_n = quad_normal(&[back_pts[0], back_pts[slices], p3(off(sb, wb2), walk_y(db, wb2)), p3(off(sa, wa2), walk_y(da, wa2))], None).unwrap_or([0.0, 1.0, 0.0]);
            for q in 0..=slices {
                if ps[q] <= 1e-4 {
                    nc[q] = flat_n;
                    nb[q] = flat_n;
                } else if ps[q] >= 1.0 - 1e-4 {
                    let across = sub(back_pts[q], curb_pts[q]);
                    let along = [-sts[q].out[1], 0.0, sts[q].out[0]];
                    let mut tn = cross(along, across);
                    if tn[1] < 0.0 { tn = [-tn[0], -tn[1], -tn[2]]; }
                    let tn = norm(tn);
                    nc[q] = tn;
                    nb[q] = norm([tn[0] * 0.65 + flat_n[0] * 0.35, tn[1] * 0.65 + flat_n[1] * 0.35, tn[2] * 0.65 + flat_n[2] * 0.35]);
                } else {
                    let bn = norm(nb[q]);
                    nb[q] = norm([bn[0] * 0.6 + flat_n[0] * 0.4, bn[1] * 0.6 + flat_n[1] * 0.4, bn[2] * 0.6 + flat_n[2] * 0.4]);
                }
            }
            for q in 0..slices {
                let (i0, i1) = (ds[q] - o.gutter_depth, ds[q + 1] - o.gutter_depth);
                let face = [-(sts[q].out[0] + sts[q + 1].out[0]), -(sts[q].out[1] + sts[q + 1].out[1])];
                m.quad_kerb_face(
                    Layer::CurbFace,
                    [p3([sts[q].x, sts[q].z], i0), p3([sts[q + 1].x, sts[q + 1].z], i1), curb_pts[q + 1], curb_pts[q]],
                    [CURB_FACE(); 4],
                    Some(face),
                    [0.0, 0.0, (ks[q + 1] - i1).max(0.0) as f32, (ks[q] - i0).max(0.0) as f32],
                );
                let (c0, c1) = (blend_col(top_c, ramp_c, ps[q]), blend_col(top_c, ramp_c, ps[q + 1]));
                m.quad_smooth(Layer::Ramp, [curb_pts[q], curb_pts[q + 1], back_pts[q + 1], back_pts[q]], [nc[q], nc[q + 1], nb[q + 1], nb[q]], [c0, c1, c1, c0]);
                emit_ring_walk(m, &sts[q], &sts[q + 1], ds[q], ds[q + 1], rs[q], rs[q + 1], ws[q], ws[q + 1]);
                let (w0, w1) = (ws[q].max(rs[q]), ws[q + 1].max(rs[q + 1]));
                if with_edges {
                    self.ring_edge(m, off(&sts[q], w0), walk_y(ds[q], w0), sts[q].out, off(&sts[q + 1], w1), walk_y(ds[q + 1], w1), sts[q + 1].out, leg, true);
                }
            }
        } else {
            let (ia, ib) = (da - o.gutter_depth, db - o.gutter_depth);
            let (ka, kb) = (self.kerb_y(da, pa), self.kerb_y(db, pb));
            let face = [-(sa.out[0] + sb.out[0]), -(sa.out[1] + sb.out[1])];
            // each vertex's height above the gutter flow line (the renderer's kerb-face grime).
            m.quad_kerb_face(Layer::CurbFace, [p3([sa.x, sa.z], ia), p3([sb.x, sb.z], ib), p3([sb.x, sb.z], kb), p3([sa.x, sa.z], ka)], [CURB_FACE(); 4], Some(face), [0.0, 0.0, (kb - ib).max(0.0) as f32, (ka - ia).max(0.0) as f32]);
            let top_col = |p: f64| if p > 0.0 { ramp_c } else { top_c };
            m.quad(
                if pa > 0.0 || pb > 0.0 { Layer::Ramp } else { Layer::CurbTop },
                [p3([sa.x, sa.z], ka), p3([sb.x, sb.z], kb), p3(off(sb, rb), walk_y(db, rb)), p3(off(sa, ra), walk_y(da, ra))],
                [top_col(pa), top_col(pb), top_col(pb), top_col(pa)],
                None,
            );
            let rsub = if edging && chord_len > FRONTAGE_SAMPLE_M && wa2 > ra + edge_w && wb2 > rb + edge_w {
                (chord_len / FRONTAGE_SAMPLE_M).ceil().clamp(1.0, FRONTAGE_SAMPLES_MAX) as usize
            } else {
                1
            };
            if rsub <= 1 {
                emit_ring_walk(m, sa, sb, da, db, ra, rb, wa, wb);
                if with_edges { self.ring_edge(m, off(sa, wa2), walk_y(da, wa2), sa.out, off(sb, wb2), walk_y(db, wb2), sb.out, leg, true); }
            } else {
                let (ea, eb) = (wa2 - edge_w, wb2 - edge_w);
                let (pa_in, pb_in) = (off(sa, ea), off(sb, eb));
                let (pa_out, pb_out) = (off(sa, wa2), off(sb, wb2));
                let (ya_in, yb_in) = (walk_y(da, ea), walk_y(db, eb));
                let (ya_out, yb_out) = (walk_y(da, wa2), walk_y(db, wb2));
                let mut in_pts = Vec::with_capacity(rsub + 1);
                let mut out_xz = Vec::with_capacity(rsub + 1);
                let mut out_y = Vec::with_capacity(rsub + 1);
                let mut out_dir = Vec::with_capacity(rsub + 1);
                for j in 0..=rsub {
                    let tj = j as f64 / rsub as f64;
                    let ix = pa_in[0] + (pb_in[0] - pa_in[0]) * tj;
                    let iz = pa_in[1] + (pb_in[1] - pa_in[1]) * tj;
                    let ox = pa_out[0] + (pb_out[0] - pa_out[0]) * tj;
                    let oz = pa_out[1] + (pb_out[1] - pa_out[1]) * tj;
                    let dx = sa.out[0] + (sb.out[0] - sa.out[0]) * tj;
                    let dz = sa.out[1] + (sb.out[1] - sa.out[1]) * tj;
                    let dl = dx.hypot(dz).max(1e-9);
                    in_pts.push(p3([ix, iz], ya_in + (yb_in - ya_in) * tj));
                    out_xz.push([ox, oz]);
                    out_y.push(ya_out + (yb_out - ya_out) * tj);
                    out_dir.push([dx / dl, dz / dl]);
                }
                let p_r0 = p3(off(sa, ra), walk_y(da, ra));
                let p_r1 = p3(off(sb, rb), walk_y(db, rb));
                let mid = rsub / 2;
                for j in 0..mid {
                    m.tri(Layer::Sidewalk, [p_r0, in_pts[j + 1], in_pts[j]], [walk_c; 3]);
                }
                m.tri(Layer::Sidewalk, [p_r0, p_r1, in_pts[mid]], [walk_c; 3]);
                for j in mid..rsub {
                    m.tri(Layer::Sidewalk, [p_r1, in_pts[j + 1], in_pts[j]], [walk_c; 3]);
                }
                for j in 0..rsub {
                    m.quad(Layer::CurbTop, [in_pts[j], in_pts[j + 1], p3(out_xz[j + 1], out_y[j + 1]), p3(out_xz[j], out_y[j])], [top_c; 4], None);
                    if with_edges {
                        self.ring_edge(m, out_xz[j], out_y[j], out_dir[j], out_xz[j + 1], out_y[j + 1], out_dir[j + 1], leg, true);
                    }
                }
            }
        }
    }

    /// The outer edge of a corner return: its verge bank; or, at a junction
    /// with a structure's leg (`joins`), a face in the kerb face's concrete
    /// down under the ground carpet (the structure's own walls and fill stand
    /// round it, where a sloped bank would lie over paving).
    #[allow(clippy::too_many_arguments)]
    fn ring_edge(&self, m: &mut TileMesh, a: [f64; 2], ay: f64, a_out: [f64; 2], b: [f64; 2], by: f64, b_out: [f64; 2], leg: bool, paved_walk: bool) {
        if !leg {
            self.bank(m, None, a, ay, a_out, b, by, b_out, paved_walk);
            return;
        }
        let foot = |p: [f64; 2], y: f64| (self.edge_ground(p[0], p[1]) - self.o.verge_undercut).min(y) - RETAINING_TUCK_M;
        let face = [a_out[0] + b_out[0], a_out[1] + b_out[1]];
        m.quad(Layer::CurbFace, [p3(a, ay), p3(b, by), p3(b, foot(b, by)), p3(a, foot(a, ay))], [CURB_FACE(); 4], Some(face));
    }

    /// Close a kerbless carriageway edge (`walk == 0`) with a solid vertical cast-concrete
    /// retaining wall skirt and coping/curb lip whenever it overlooks lower ground or an
    /// adjacent lower trench (`y - ground > curb_face_height`), so upper frontage ramp slabs
    /// never float paper-thin above an underpass cut.
    #[allow(clippy::too_many_arguments)]
    fn emit_kerbless_retaining_skirt(
        &self,
        m: &mut TileMesh,
        ei: usize,
        left: [f64; 2],
        ya: f64,
        out_a: [f64; 2],
        right: [f64; 2],
        yb: f64,
        out_b: [f64; 2],
        tan: [f64; 2],
    ) {
        let o = &self.o;
        let mid = [0.5 * (left[0] + right[0]), 0.5 * (left[1] + right[1])];
        let mid_out = [0.5 * (out_a[0] + out_b[0]), 0.5 * (out_a[1] + out_b[1])];
        let ol = mid_out[0].hypot(mid_out[1]).max(1e-9);
        let (ox, oz) = (mid_out[0] / ol, mid_out[1] / ol);
        let mid_y = 0.5 * (ya + yb);
        // Do not place a curb/retaining skirt across same-level adjoining paving.
        if let Some(adj_y) = self.paving_level_beside(mid[0] + ox * 0.35, mid[1] + oz * 0.35, Some(ei)) {
            if (adj_y - mid_y).abs() <= 0.45 {
                return;
            }
        }
        let trench_low = |p: [f64; 2], y: f64, out: [f64; 2]| -> f64 {
            let mut lo = self.edge_ground(p[0], p[1]);
            for d in [0.4, 1.0, 2.0] {
                let q = [p[0] + out[0] * d, p[1] + out[1] * d];
                lo = lo.min(self.edge_ground(q[0], q[1]));
                if let Some(cf) = self.cut_floor(q[0], q[1]) {
                    lo = lo.min(cf);
                }
            }
            if let Some((_, lower_y)) = self.lower_parallel_carriageway(
                p[0],
                p[1],
                y,
                tan[0],
                tan[1],
                out[0],
                out[1],
                14.5,
                o.curb_face_height,
                Some(ei),
            ) {
                lo = lo.min(lower_y);
            }
            lo
        };
        let (ga, gb) = (trench_low(left, ya, out_a), trench_low(right, yb, out_b));
        let (drop_a, drop_b) = (ya - ga, yb - gb);
        if drop_a <= o.curb_face_height && drop_b <= o.curb_face_height {
            return;
        }
        // Only raise an above-asphalt protective curb lip (`lip_h`) on genuine upper frontage
        // roads overlooking a lower depressed carriageway (`has_lower_parallel`), never along an
        // interior median edge beside a same-grade twin carriageway or tunnel cut.
        let has_lower_parallel = self
            .lower_parallel_carriageway(
                mid[0],
                mid[1],
                mid_y,
                tan[0],
                tan[1],
                ox,
                oz,
                14.5,
                0.85,
                Some(ei),
            )
            .is_some();
        let deep = has_lower_parallel && drop_a.max(drop_b) > 0.60;
        let lip_h = if deep { o.curb_face_height } else { 0.0 };
        let lip_w = if deep { (o.curb_top_width.max(0.15) + 0.10).min(0.28) } else { 0.14 };
        let left2 = [left[0] + out_a[0] * lip_w, left[1] + out_a[1] * lip_w];
        let right2 = [right[0] + out_b[0] * lip_w, right[1] + out_b[1] * lip_w];
        let (top_a, top_b) = if deep {
            (ya + lip_h, yb + lip_h)
        } else {
            (ya - 0.03, yb - 0.03)
        };
        let foot_a = ga.min(ya) - RETAINING_TUCK_M - 0.5;
        let foot_b = gb.min(yb) - RETAINING_TUCK_M - 0.5;
        let face_out = [out_a[0] + out_b[0], out_a[1] + out_b[1]];
        let face_in = [-face_out[0], -face_out[1]];
        // The lip and skirt can both emit bevels classified as curb tops.
        // Keep the entire edge out of the shared paving face order.
        let first_coping = m.layers.len();
        // 1. Inner curb lip facing the carriageway on deep retaining edges.
        if lip_h > 0.0 {
            m.quad_kerb_face(
                Layer::CurbFace,
                [p3(left, ya), p3(right, yb), p3(right, top_b), p3(left, top_a)],
                [CURB_FACE(); 4],
                Some(face_in),
                [0.0, 0.0, lip_h as f32, lip_h as f32],
            );
        }
        // 2. Concrete coping / curb-lip top cap.
        m.quad(
            Layer::CurbTop,
            [p3(left, top_a), p3(right, top_b), p3(right2, top_b), p3(left2, top_a)],
            [CURB_TOP(); 4],
            None,
        );
        // 3. Outer vertical cast-concrete retaining wall skirt down to buried foot.
        m.quad_kerb_face(
            Layer::CurbFace,
            [p3(left2, foot_a), p3(right2, foot_b), p3(right2, top_b), p3(left2, top_a)],
            [CURB_FACE(); 4],
            Some(face_out),
            [0.0, 0.0, (top_b - foot_b).max(0.0) as f32, (top_a - foot_a).max(0.0) as f32],
        );
        m.mark_edge_paving(first_coping);
    }

    /// Distances from the junction along this approach to the edges of its
    /// drawn crosswalk. Short arms can have a surveyed crossing and too
    /// little road between their two junctions to paint the band.
    pub fn painted_crossing_band(&self, node: &Node, app: &Approach) -> Option<[f64; 2]> {
        let e = &self.plan.entries[app.entry];
        let available = app.run_length - if app.at_start { e.trim_end } else { e.trim_start };
        let start = app.trim + self.o.crosswalk_clearance;
        let end = start + node.band_depth;
        (node.earns_paint && app.crossing_painted && end + 0.4 <= available).then_some([start, end])
    }

    fn approach_limit_line(&self, node: &Node, app: &Approach) -> Option<([f64; 2], [f64; 2])> {
        let o = &self.o;
        let e = &self.plan.entries[app.entry];
        let available = app.run_length - if app.at_start { e.trim_end } else { e.trim_start };
        let band1 = app.trim + o.crosswalk_clearance + node.band_depth;
        if !(app.flows_toward && band1 + o.stop_bar_clearance + o.stop_bar_depth + 0.2 <= available) {
            return None;
        }
        let d0 = band1 + o.stop_bar_clearance;
        let d1 = d0 + o.stop_bar_depth;
        let sgn = if app.at_start { 1.0 } else { -1.0 };
        let inset = o.stop_bar_edge_inset;
        let boundary = if app.oneway {
            app.half
        } else {
            self.lines[app.entry]
                .iter()
                .find(|l| matches!(l.role, "centre" | "unpainted-centre" | "centre-turn-boundary"))
                .map_or(0.0, |l| l.u * sgn)
        };
        let across = [-app.half + inset, boundary.min(app.half - inset)];
        (across[1] - across[0] > 0.5).then_some(([d0, d1], across))
    }

    pub(crate) fn traffic_limit_line_edges(&self, node: &Node, app: &Approach) -> Option<[[[f64; 2]; 2]; 2]> {
        let (along, across) = self.approach_limit_line(node, app)?;
        let e = &self.plan.entries[app.entry];
        let stations = along.map(|d| if app.at_start { d } else { e.length - d });
        let offsets = across.map(|u| if app.at_start { u } else { -u });
        if !self.o.pavement_repairs {
            return Some(stations.map(|s| offsets.map(|u| e.frame(s, false).at(u))));
        }
        // Match `marking::paint`: export the drawn stop bar whenever at least
        // one kept ribbon span draws a positive-depth stripe, trimming to the
        // actually painted longitudinal extent across minor repair breaks.
        let g = &self.geoms[app.entry];
        let lo = stations[0].min(stations[1]);
        let hi = stations[0].max(stations[1]);
        let start = g.stations.partition_point(|f| f.s <= lo).saturating_sub(1);
        let mut first: Option<(usize, f64)> = None;
        let mut last: Option<(usize, f64)> = None;
        for i in start..g.keep.len() {
            let a = g.stations[i];
            let b = g.stations[i + 1];
            if a.s >= hi {
                break;
            }
            if !g.keep[i] || b.s <= lo || b.s <= a.s {
                continue;
            }
            let near = lo.max(a.s);
            let far = hi.min(b.s);
            if far > near {
                if first.is_none() {
                    first = Some((i, near));
                }
                last = Some((i, far));
            }
        }
        let (Some((i_lo, s_lo)), Some((i_hi, s_hi))) = (first, last) else {
            return None;
        };
        if !(s_hi - s_lo > 1e-4) {
            return None;
        }
        let pair = if app.at_start {
            [(i_lo, s_lo), (i_hi, s_hi)]
        } else {
            [(i_hi, s_hi), (i_lo, s_lo)]
        };
        Some(pair.map(|(i, s)| {
            let frame = g.stations[i].split(g.stations[i + 1], s);
            offsets.map(|u| frame.at(u))
        }))
    }

    fn emit_approach_paint(&self, m: &mut TileMesh, node: &Node, app: &Approach, _d_end: f64) {
        let o = &self.o;
        let e = &self.plan.entries[app.entry];
        let g = &self.geoms[app.entry];
        let available = app.run_length - if app.at_start { e.trim_end } else { e.trim_start };
        let band0 = app.trim + o.crosswalk_clearance;
        let band1 = band0 + node.band_depth;
        let lift = o.junction_paint_lift;
        let sgn = if app.at_start { 1.0 } else { -1.0 };
        // A point `d` from the node along the approach, `lat` across it
        // (+perpCCW(u)), on the cambered carriageway.
        let at = |d: f64, lat: f64| -> [f64; 3] {
            let s = if app.at_start { d } else { e.length - d };
            let s = s.clamp(0.0, e.length);
            let f = e.frame(s, false);
            let datum = self.datum_at_station(g, s).unwrap_or_else(|| self.ground(f.x, f.z) + o.road_lift);
            let xz = f.at(sgn * lat);
            [xz[0], o.cross_section_y(datum, lat, app.half) + lift, xz[1]]
        };
        let station = |d: f64| if app.at_start { d } else { e.length - d };
        if let Some([band0, band1]) = self.painted_crossing_band(node, app) {
            let seg = &self.city.segments[e.road];
            if crate::fillmore_geary::active(o)
                && crate::fillmore_geary::suppress_auto_crosswalk_at_node(seg, node.position)
            {
                // Replaced by sidewalk-aligned continental zebra crosswalks in `fillmore_geary`.
            } else {
            let cw_color = if crate::fillmore_geary::active(o)
                && crate::fillmore_geary::is_school_crosswalk_at_node(node.position)
            {
                YELLOW()
            } else {
                CROSSWALK()
            };
            let s_mid = station(0.5 * (band0 + band1));
            let h_cw = self.half_at(app.entry, s_mid).min(app.half);
            let stripes = crate::paint::crossing_stripes(h_cw, o);
            for v in &stripes.stripes {
                if o.pavement_repairs {
                    marking::paint_tapered(
                        m,
                        g,
                        o,
                        e.half,
                        |s| self.half_at(app.entry, s),
                        [station(band0), station(band1)],
                        |_s, h| {
                            let lim = (h - o.crosswalk_edge_inset).max(0.0);
                            let (a0, a1) = (sgn * v[0], sgn * v[1]);
                            let lo = a0.min(a1).max(-lim);
                            let hi = a0.max(a1).min(lim);
                            (hi - lo > 0.02).then_some(if a0 <= a1 { [lo, hi] } else { [hi, lo] })
                        },
                        marking::StripeWidth::AcrossRoad,
                        cw_color,
                        lift,
                    );
                    continue;
                }
                let dm = (band0 + band1) / 2.0;
                for [d0, d1] in [[band0, dm], [dm, band1]] {
                    m.quad_kerb(Layer::Marking, [at(d0, v[0]), at(d1, v[0]), at(d1, v[1]), at(d0, v[1])], [cw_color; 4], [0.0, 0.0, 1.0, 1.0]);
                }
            }
            }
        }
        // Limit line on the approach traffic arrives by.
        if app.flows_toward && band1 + o.stop_bar_clearance + o.stop_bar_depth + 0.2 <= available {
            let d0 = band1 + o.stop_bar_clearance;
            let d1 = d0 + o.stop_bar_depth;
            let inset = o.stop_bar_edge_inset;
            let s_mid = station(0.5 * (d0 + d1));
            let h_sb = self.half_at(app.entry, s_mid).min(app.half);
            let (lo, hi) = if app.oneway {
                (-h_sb + inset, h_sb - inset)
            } else {
                // Right-hand traffic arriving along -u keeps to -perpCCW(u):
                // from the kerb to the direction boundary.
                let boundary = self.lines[app.entry]
                    .iter()
                    .find(|l| l.role == "centre" || l.role == "unpainted-centre" || l.role == "centre-turn-boundary")
                    .map(|l| l.u * sgn)
                    .unwrap_or(0.0);
                (-h_sb + inset, boundary.min(h_sb - inset))
            };
            if hi - lo > 0.5 {
                if o.pavement_repairs {
                    marking::paint_tapered(
                        m,
                        g,
                        o,
                        e.half,
                        |s| self.half_at(app.entry, s),
                        [station(d0), station(d1)],
                        |_s, h| {
                            let lim = (h - inset).max(0.0);
                            let (a0, a1) = (sgn * lo, sgn * hi);
                            let u0 = a0.min(a1).max(-lim);
                            let u1 = a0.max(a1).min(lim);
                            (u1 - u0 > 0.25).then_some(if a0 <= a1 { [u0, u1] } else { [u1, u0] })
                        },
                        marking::StripeWidth::AlongRoad,
                        WHITE(),
                        lift,
                    );
                } else {
                    m.quad_kerb(Layer::Marking, [at(d0, lo), at(d1, lo), at(d1, hi), at(d0, hi)], [WHITE(); 4], [0.0, 1.0, 1.0, 0.0]);
                }
            }
        }
    }

    /// The datum the ribbon draws at arc length `s` (linear between its stations).
    pub fn datum_at_station(&self, g: &EntryGeom, s: f64) -> Option<f64> {
        let st = &g.stations;
        if st.len() < 2 || s < st[0].s - 1e-6 || s > st[st.len() - 1].s + 1e-6 {
            return None;
        }
        let k = st.partition_point(|f| f.s <= s).clamp(1, st.len() - 1);
        let (a, b) = (st[k - 1], st[k]);
        let t = ((s - a.s) / (b.s - a.s).max(1e-9)).clamp(0.0, 1.0);
        Some(g.datums[k - 1] + (g.datums[k] - g.datums[k - 1]) * t)
    }

    // -----------------------------------------------------------------------
    // far level
    // -----------------------------------------------------------------------

    /// The far level of a span: the carriageway and both footways as flat
    /// strips at the drawn datums, no kerb face, no paint.
    pub(crate) fn emit_far_span(&self, m: &mut TileMesh, ei: usize, i: usize, j: usize) {
        let o = &self.o;
        let e = &self.plan.entries[ei];
        let g = &self.geoms[ei];
        if g.crosses_apron(i,j) {
            for span in i..j { self.emit_span(m, ei, span, false); }
            return;
        }
        let (a, b) = (g.paving_frame(i), g.paving_frame(j));
        let (da, db) = (g.datums[i], g.datums[j]);
        let h = e.half;
        // (`--street-tapers`) the drawn half at each end; the walk's outer edge held
        // (`seams`) clamped to the drawn part of the section at each end.
        let (ha, hb) = (self.half_at(ei, a.s), self.half_at(ei, b.s));
        let ((cla, cha), (clb, chb)) = (g.clip(i, h), g.clip(j, h));
        let (cla, cha) = (cla.clamp(-ha, ha), cha.clamp(-ha, ha));
        let (clb, chb) = (clb.clamp(-hb, hb), chb.clamp(-hb, hb));
        if cha - cla > 1e-4 || chb - clb > 1e-4 {
            m.quad(
                Layer::Carriageway,
                [p3(a.at(cla), da), p3(b.at(clb), db), p3(b.at(chb), db), p3(a.at(cha), da)],
                [self.run_tints(ei).0; 4],
                None,
            );
        }
        let first_footway = (m.layers.len(), m.positions.len());
        for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
            let w = e.walks[k];
            if !(w >= o.min_sidewalk_width) || g.side_clipped(i, k, h) || g.side_clipped(j.saturating_sub(1), k, h) {
                continue;
            }
            // (`--far-walk-yield` or clipped trench walk) a walk the near level yields (to another
            // roadway or pad) or narrows (to a busier walk or trench wall alongside) somewhere in
            // these spans: drawn station by station as the near level draws it, so it does not lie
            // over the other paving
            if (crate::options::far_walk_yield() || o.underpass_bridge_fix) && (i..j).any(|st| far_walk_cut(e, g, k, st, w)) {
                for st in i..j {
                    let (fa, fb) = (g.paving_frame(st), g.paving_frame(st + 1));
                    let mid_s = (fa.s + fb.s) / 2.0;
                    if e.walk_yield_spans[k].iter().any(|sp| mid_s >= sp[0] && mid_s <= sp[1]) || g.side_clipped(st, k, h) {
                        continue;
                    }
                    let (wa, wb) = (g.walk_at(k, st, w), g.walk_at(k, st + 1, w));
                    if wa < 1e-3 && wb < 1e-3 {
                        continue;
                    }
                    let (dsa, dsb) = (g.datums[st], g.datums[st + 1]);
                    let (hsa, hsb) = (self.half_at(ei, fa.s), self.half_at(ei, fb.s));
                    let (ya, yb) = (o.sidewalk_surface_y(dsa, h + wa, hsa), o.sidewalk_surface_y(dsb, h + wb, hsb));
                    m.quad(
                        Layer::Sidewalk,
                        [p3(fa.at(side * hsa), o.curb_top_y(dsa)), p3(fb.at(side * hsb), o.curb_top_y(dsb)), p3(fb.at(side * (h + wb)), yb), p3(fa.at(side * (h + wa)), ya)],
                        [self.run_tints(ei).1; 4],
                        None,
                    );
                }
                continue;
            }
            let (ya, yb) = (o.sidewalk_surface_y(da, h + w, ha), o.sidewalk_surface_y(db, h + w, hb));
            m.quad(
                Layer::Sidewalk,
                [p3(a.at(side * ha), o.curb_top_y(da)), p3(b.at(side * hb), o.curb_top_y(db)), p3(b.at(side * (h + w)), yb), p3(a.at(side * (h + w)), ya)],
                [self.run_tints(ei).1; 4],
                None,
            );
        }
        self.trim_arterial_footway(m, ei, first_footway.0, first_footway.1);
    }

    /// The coarse level of a run's spans `i..j` (every 4th station): the
    /// carriageway and its footways as one flat strip.
    pub(crate) fn emit_coarse_span(&self, m: &mut TileMesh, ei: usize, i: usize, j: usize) {
        let e = &self.plan.entries[ei];
        let g = &self.geoms[ei];
        if g.crosses_apron(i,j) {
            for span in i..j { self.emit_span(m, ei, span, false); }
            return;
        }
        let (a, b) = (g.paving_frame(i), g.paving_frame(j));
        let (da, db) = (g.datums[i], g.datums[j]);
        // (`--far-walk-yield` or clipped trench walk) a side whose walk the near level yields or
        // narrows anywhere in these spans ends at its kerb line, not over the other paving
        let cut = |k: usize| (crate::options::far_walk_yield() || self.o.underpass_bridge_fix) && (i..j).any(|st| far_walk_cut(e, g, k, st, e.walks[k]));
        let wl = if e.walks[0] >= self.o.min_sidewalk_width && !cut(0) { e.walks[0] } else { 0.0 };
        let wr = if e.walks[1] >= self.o.min_sidewalk_width && !cut(1) { e.walks[1] } else { 0.0 };
        let (l, r) = (e.half + wl, -(e.half + wr));
        // (`seams`) a clipped side ends at its clip, no footway.
        let ((la, ha), (lb, hb)) = (g.clip(i, e.half), g.clip(j, e.half));
        let side = |c: f64, full: f64, edge: f64| if (c - edge).abs() > 1e-3 { c } else { full };
        let (ra, rb) = (side(la, r, -e.half), side(lb, r, -e.half));
        let (lfa, lfb) = (side(ha, l, e.half), side(hb, l, e.half));
        if lfa - ra < 1e-4 && lfb - rb < 1e-4 {
            return;
        }
        m.quad(Layer::Carriageway, [p3(a.at(ra), da), p3(b.at(rb), db), p3(b.at(lfb), db), p3(a.at(lfa), da)], [self.run_tints(ei).0; 4], None);
    }

    /// The far level of a node: its pad over the mouths' kerb corners.
    pub(crate) fn emit_far_node(&self, m: &mut TileMesh, ni: usize) {
        let o = &self.o;
        let node = &self.plan.nodes[ni];
        let mut ring: Vec<([f64; 2], f64)> = vec![];
        let mut sum = 0.0;
        for app in node.approaches.iter().filter(|a| !(a.merge_trim.is_some() && o.pavement_repairs && crate::seams::road_seams())) {
            let (f, d) = self.approach_datum(app);
            let s = if app.at_start { 1.0 } else { -1.0 };
            ring.push((f.at(-s * app.half), d));
            ring.push((f.at(s * app.half), d));
            sum += d;
        }
        if ring.len() < 3 {
            return;
        }
        let apex = p3(node.position, sum / (ring.len() / 2).max(1) as f64);
        for k in 0..ring.len() {
            let (p, py) = ring[k];
            let (q, qy) = ring[(k + 1) % ring.len()];
            m.tri(Layer::Carriageway, [apex, p3(q, qy), p3(p, py)], [PAD(); 3]);
        }
        let _ = (o, PI);
    }

    /// Outer-edge / curb-line boundary segments of street hard paving intersecting
    /// `[min_x, max_x] x [min_z, max_z]`. Mirrors `emit_span` and `ring_span` so
    /// adjacent plazas can clip cleanly against exact straight sidewalk edges.
    pub(crate) fn outer_paving_segments_in_bbox(&self, min_x: f64, min_z: f64, max_x: f64, max_z: f64) -> Vec<([f64; 2], [f64; 2])> {
        if !(min_x <= max_x && min_z <= max_z) {
            return Vec::new();
        }
        if self.o.streetscape {
            return self.streetscape_outer_paving_segments_in_bbox(min_x, min_z, max_x, max_z);
        }
        let o = &self.o;
        let margin = 24.0;
        let (tx0, tz0) = crate::tile_key(min_x - margin, min_z - margin);
        let (tx1, tz1) = crate::tile_key(max_x + margin, max_z + margin);
        let mut out = Vec::new();
        let mut push_seg = |p0: [f64; 2], p1: [f64; 2]| {
            if (p1[0] - p0[0]).hypot(p1[1] - p0[1]) <= 1e-6 {
                return;
            }
            if p0[0].max(p1[0]) < min_x || p0[0].min(p1[0]) > max_x || p0[1].max(p1[1]) < min_z || p0[1].min(p1[1]) > max_z {
                return;
            }
            out.push((p0, p1));
        };

        for tz in tz0..=tz1 {
            for tx in tx0..=tx1 {
                let Some(refs) = self.tiles.get(&(tx, tz)) else { continue };
                for &(ei, span_i) in &refs.spans {
                    let (ei, i) = (ei as usize, span_i as usize);
                    let e = &self.plan.entries[ei];
                    let g = &self.geoms[ei];
                    if !g.keep.get(i).copied().unwrap_or(false) || i + 1 >= g.stations.len() {
                        continue;
                    }
                    let (a, b) = (g.stations[i], g.stations[i + 1]);
                    let half = e.half;
                    let (ha, hb) = (self.half_at(ei, a.s), self.half_at(ei, b.s));
                    let mid_s = (a.s + b.s) / 2.0;
                    for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
                        if g.side_clipped(i, k, half) {
                            continue;
                        }
                        let walk = e.walks[k];
                        let has_walk = walk >= o.min_sidewalk_width
                            && !e.walk_yield_spans[k].iter().any(|sp| mid_s >= sp[0] && mid_s <= sp[1]);
                        if !has_walk {
                            let (loa, hia) = g.clip(i, ha);
                            let (lob, hib) = g.clip(i + 1, hb);
                            let (ea, eb) = if k == 0 { (hia, hib) } else { (loa, lob) };
                            push_seg(a.at(ea), b.at(eb));
                            continue;
                        }
                        let (pa, pb) = (g.dep[k][i], g.dep[k][i + 1]);
                        let section_reach = |s, dep| {
                            let driveway = dep_at(&e.driveway_cuts[k], s);
                            let apron = o.curb_top_width + driveway * (o.driveway.depth.min(walk) - o.curb_top_width);
                            self.ramp_reach(dep).max(apron)
                        };
                        let (ra, rb) = (section_reach(a.s, pa), section_reach(b.s, pb));
                        let (wwa, wwb) = (g.walk_at(k, i, walk), g.walk_at(k, i + 1, walk));
                        let met = g.walk_met(k, i, walk) || g.walk_met(k, i + 1, walk);
                        let level = met && [i, i + 1].iter().all(|&j| g.walk_y[k].get(j).is_some_and(|y| y.is_finite()) || !g.walk_met(k, j, walk));
                        if level {
                            continue;
                        }
                        let (wa, wb) = (half + wwa - ha, half + wwb - hb);
                        let (out_x_a, out_x_b) = (ha + wa.max(ra), hb + wb.max(rb));
                        let pieces = if crate::grounding::front_walk_floor() && !met {
                            ((b.s - a.s).abs() / FRONTAGE_SAMPLE_M).ceil().clamp(1.0, FRONTAGE_SAMPLES_MAX) as usize
                        } else {
                            1
                        };
                        let lerp = |va: f64, vb: f64, t: f64| if t <= 0.0 { va } else if t >= 1.0 { vb } else { va + (vb - va) * t };
                        let frame_at = |j: usize| if j == 0 { a } else if j == pieces { b } else { a.split(b, a.s + (b.s - a.s) * j as f64 / pieces as f64) };
                        let step = o.frontage_step;
                        for j in 0..pieces {
                            let (ta, tb) = (j as f64 / pieces as f64, (j + 1) as f64 / pieces as f64);
                            let (fa_frame, fb_frame) = (frame_at(j), frame_at(j + 1));
                            let (fa, fb) = if met { (0.0, 0.0) } else { (self.frontage_depth(ei, &fa_frame, side, walk), self.frontage_depth(ei, &fb_frame, side, walk)) };
                            let (mut ox_a, mut ox_b) = (lerp(out_x_a, out_x_b, ta), lerp(out_x_a, out_x_b, tb));
                            if fa > step || fb > step {
                                ox_a += fa;
                                ox_b += fb;
                            }
                            push_seg(fa_frame.at(side * ox_a), fb_frame.at(side * ox_b));
                        }
                    }
                    // Dead-end transverse caps where a run terminates with no junction and no joint.
                    if i == 0 && e.approach_start.is_none() && self.joints.get(ei).is_none_or(|j| j[0].is_none()) {
                        let w1 = if e.walks[1] >= o.min_sidewalk_width { if o.underpass_bridge_fix { g.walk_at(1, i, e.walks[1]) } else { e.walks[1] } } else { 0.0 };
                        let w0 = if e.walks[0] >= o.min_sidewalk_width { if o.underpass_bridge_fix { g.walk_at(0, i, e.walks[0]) } else { e.walks[0] } } else { 0.0 };
                        let lo = -(ha + w1);
                        let hi = ha + w0;
                        push_seg(a.at(lo), a.at(hi));
                    }
                    if i + 2 == g.stations.len() && e.approach_end.is_none() && self.joints.get(ei).is_none_or(|j| j[1].is_none()) {
                        let w1 = if e.walks[1] >= o.min_sidewalk_width { if o.underpass_bridge_fix { g.walk_at(1, i + 1, e.walks[1]) } else { e.walks[1] } } else { 0.0 };
                        let w0 = if e.walks[0] >= o.min_sidewalk_width { if o.underpass_bridge_fix { g.walk_at(0, i + 1, e.walks[0]) } else { e.walks[0] } } else { 0.0 };
                        let lo = -(hb + w1);
                        let hi = hb + w0;
                        push_seg(b.at(lo), b.at(hi));
                    }
                }
                for &ni_u32 in &refs.nodes {
                    let ni = ni_u32 as usize;
                    let node: &Node = &self.plan.nodes[ni];
                    let merge: Vec<bool> = node.approaches.iter().map(|a| a.merge_trim.is_some() && o.pavement_repairs && crate::seams::road_seams()).collect();
                    let merge_path = |p: &crate::plan::CornerPath| merge.get(p.a).copied().unwrap_or(false) || merge.get(p.b).copied().unwrap_or(false);
                    let reach_full = o.curb_top_width + o.ramp_run;
                    let off = |s: &CurbStation, d: f64| [s.x + s.out[0] * d * s.scale, s.z + s.out[1] * d * s.scale];
                    for path in node.paths.iter().filter(|p| !merge_path(p)) {
                        let st = &path.stations;
                        let deps: Vec<f64> = st
                            .iter()
                            .map(|s| match s.ang {
                                Some(ang) if !path.ramps.is_empty() && s.walk > reach_full + 0.05 => dep_at(&path.ramps, ang),
                                _ => 0.0,
                            })
                            .collect();
                        let walkless_corner = o.underpass_bridge_fix
                            && st.first().is_none_or(|s| s.walk < o.min_sidewalk_width)
                            && st.last().is_none_or(|s| s.walk < o.min_sidewalk_width);
                        for k in 0..st.len().saturating_sub(1) {
                            let (sa, sb) = (&st[k], &st[k + 1]);
                            if (sa.x - sb.x).abs() < 1e-7 && (sa.z - sb.z).abs() < 1e-7 {
                                continue;
                            }
                            let mid = [(sa.x + sb.x) / 2.0, (sa.z + sb.z) / 2.0];
                            if self.pads.on_other_pad(mid[0], mid[1], ni) {
                                continue;
                            }
                            let (sa_walk, sb_walk) = if walkless_corner { (0.0, 0.0) } else { (sa.walk, sb.walk) };
                            let walk_on_pad = {
                                let (wm, om) = ((sa_walk + sb_walk) / 2.0, [(sa.out[0] + sb.out[0]) / 2.0, (sa.out[1] + sb.out[1]) / 2.0]);
                                let wp = [mid[0] + om[0] * wm * 0.6, mid[1] + om[1] * wm * 0.6];
                                wm > 0.0 && (self.pads.on_other_pad(wp[0], wp[1], ni) || self.pads.deep_in_own_pad(wp[0], wp[1], ni, CORNER_IN_PAD_M))
                            };
                            let (wa, wb) = if walk_on_pad { (0.0, 0.0) } else { (sa_walk, sb_walk) };
                            if !(wa > 0.0 || wb > 0.0) {
                                push_seg([sa.x, sa.z], [sb.x, sb.z]);
                            } else {
                                let (ra, rb) = (self.ramp_reach(deps[k]).min(wa.max(o.curb_top_width)), self.ramp_reach(deps[k + 1]).min(wb.max(o.curb_top_width)));
                                let (wa2, wb2) = (wa.max(ra), wb.max(rb));
                                push_seg(off(sa, wa2), off(sb, wb2));
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod taper_marking_tests {
    use super::*;
    use crate::paint::{Line, Paint};

    #[test]
    fn tapered_lines_stay_inside_drawn_half_and_drop_discretely() {
        let o = crate::StreetOptions::load().expect("bundled CA standards");
        let orig_half = 8.0;
        let edge = Line { u: 7.4, width: 0.15, paint: Paint::White, dashed: false, role: "edge", direction: 0, side: 1 };
        let outer_div = Line { u: 4.5, width: 0.15, paint: Paint::White, dashed: true, role: "divider", direction: 1, side: 0 };
        let inner_div = Line { u: 1.5, width: 0.15, paint: Paint::White, dashed: true, role: "divider", direction: 1, side: 0 };
        let centre = Line { u: 0.0, width: 0.15, paint: Paint::Yellow, dashed: false, role: "centre", direction: 0, side: 0 };

        // Taper from 8.0m down to 4.5m:
        let h = 4.5;
        let [e0, e1] = StreetWorld::tapered_line_across(&edge, orig_half, h, &o).expect("edge shifts inward");
        assert!(e1 < h - 0.01 && e0 > 0.0, "edge line [{e0}, {e1}] must stay inside drawn half {h}");
        assert!((h - 0.5 * (e0 + e1) - 0.6).abs() < 1e-6, "edge keeps 0.6m kerb inset");

        // Outer divider at u=4.5 drops cleanly instead of crossing into sidewalk or squashing lanes.
        assert!(
            StreetWorld::tapered_line_across(&outer_div, orig_half, h, &o).is_none(),
            "outer divider at u=4.5 must terminate before tapered edge at h=4.5"
        );
        // Inner divider at u=1.5 keeps its true lane offset (zero lateral squashing).
        let [d0, d1] = StreetWorld::tapered_line_across(&inner_div, orig_half, h, &o).expect("inner divider stays");
        assert!((0.5 * (d0 + d1) - 1.5).abs() < 1e-6, "inner divider must not squash laterally");
        // Centre line stays at u=0.
        let [c0, c1] = StreetWorld::tapered_line_across(&centre, orig_half, h, &o).expect("centre stays");
        assert!((0.5 * (c0 + c1)).abs() < 1e-6);
    }
}

#[cfg(test)]
mod tests {
    use crate::city::{Intersection, Lane, Segment};
    use crate::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain, TileMesh};
    use eo_data::{DataPaths, ElevationGrid};
    use std::sync::Arc;

    fn seg(id: &str, name: &str, points: Vec<[f64; 2]>, lw: f64) -> Segment {
        Segment {
            key: None,
            id: id.into(),
            street_name: name.into(),
            street_id: Some(format!("sf-street-{id}")),
            highway: "secondary".into(),
            width: 2.0 * lw,
            lanes: Some(2.0),
            oneway: "both".into(),
            sidewalk_w: None,
            sidewalk_left: None,
            sidewalk_right: None,
            points,
            separated: false,
            lane_layout: Some(vec![
                Lane { dir: 1, role: "through".into(), width: lw, lateral: -0.5 * lw, motor: true },
                Lane { dir: -1, role: "through".into(), width: lw, lateral: 0.5 * lw, motor: true },
            ]),
            parking: [0.0; 2],
            cycle: [0.0; 2],
            cycle_kerbside: [false; 2],
            cycle_buffer: [0.0; 2],
            shoulder: [0.0; 2],
            median: 0.0,
            street_type: None,
            maxspeed_kmh: None,
            maxspeed: String::new(),
            right_of_way: None,
            pedestrian_eligible: true,
        }
    }

    #[test]
    fn traffic_limit_line_edges_survives_minor_pavement_repair_break() {
        let paths = DataPaths::discover().unwrap();
        let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
        let mut o = StreetOptions::load().unwrap();
        o.pavement_repairs = true;
        let lw = o.parking_moving_lane_min;
        let lift = o.open_ground_lift;
        let city = StreetCity {
            segments: vec![
                seg("101", "Main St", vec![[-60.0, 0.0], [0.0, 0.0]], lw),
                seg("102", "Main St", vec![[0.0, 0.0], [60.0, 0.0]], lw),
                seg("103", "Cross St", vec![[0.0, -60.0], [0.0, 0.0]], lw),
                seg("104", "Cross St", vec![[0.0, 0.0], [0.0, 60.0]], lw),
            ],
            intersections: vec![Intersection {
                id: "ix-0".into(),
                k: None,
                x: 0.0,
                z: 0.0,
                sig: Some("traffic_signals".into()),
            }],
            crossings: vec![],
            crossing_nodes: vec![],
            continental: vec![],
        };
        let mut w = StreetWorld::build(
            o,
            city,
            Terrain { grid: elev, carpet_lift: lift },
            BuildingIndex::new(vec![]),
        );
        let (ni, ai) = w
            .plan
            .nodes
            .iter()
            .enumerate()
            .find_map(|(ni, node)| {
                node.approaches
                    .iter()
                    .enumerate()
                    .find(|(_, app)| w.traffic_limit_line_edges(node, app).is_some())
                    .map(|(ai, _)| (ni, ai))
            })
            .expect("4-way signalised intersection has at least one painted stop bar");
        let node = w.plan.nodes[ni].clone();
        let app = node.approaches[ai].clone();
        let (along, _) = w.approach_limit_line(&node, &app).unwrap();
        let e_len = w.plan.entries[app.entry].length;
        let stations = along.map(|d| if app.at_start { d } else { e_len - d });
        let lo = stations[0].min(stations[1]);
        let hi = stations[0].max(stations[1]);
        let mid = lo.midpoint(hi);

        // Insert a station right at `mid` inside the stop bar so the bar spans
        // two consecutive `g.keep` intervals.
        {
            let g = &mut w.geoms[app.entry];
            let idx = g.stations.partition_point(|f| f.s < mid);
            assert!(idx > 0 && idx < g.stations.len());
            if (g.stations[idx].s - mid).abs() > 1e-6 {
                let f = g.stations[idx - 1].split(g.stations[idx], mid);
                let d0 = g.datums[idx - 1];
                let d1 = g.datums[idx];
                let t = (mid - g.stations[idx - 1].s) / (g.stations[idx].s - g.stations[idx - 1].s);
                g.stations.insert(idx, f);
                g.datums.insert(idx, d0 + (d1 - d0) * t);
                let keep = g.keep[idx - 1];
                g.keep.insert(idx, keep);
                for side in 0..2 {
                    let dep = g.dep[side][idx - 1];
                    g.dep[side].insert(idx, dep);
                }
            }
            let split = g.stations.partition_point(|f| f.s < mid);
            // Drop only the first sub-span overlapping [lo, mid]; keep [mid, hi].
            g.keep[split - 1] = false;
            g.keep[split] = true;
        }
        let partial = w
            .traffic_limit_line_edges(&node, &app)
            .expect("minor repair break over part of stop bar must still export drawn portion");
        let depth = (partial[1][0][0] - partial[0][0][0]).hypot(partial[1][0][1] - partial[0][0][1]);
        assert!(
            (depth - (hi - mid)).abs() < 1e-3,
            "exported stop bar depth {depth} should match kept overlap {}",
            hi - mid
        );

        // Dropping every overlapping sub-span yields None.
        {
            let g = &mut w.geoms[app.entry];
            for i in 0..g.keep.len() {
                if g.stations[i + 1].s > lo && g.stations[i].s < hi {
                    g.keep[i] = false;
                }
            }
        }
        assert!(
            w.traffic_limit_line_edges(&node, &app).is_none(),
            "fully unkept stop bar must not export"
        );
    }

    #[test]
    fn tubular_marker_has_grounded_rubber_base_collar() {
        let paths = DataPaths::discover().unwrap();
        let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
        let mut o = StreetOptions::load().unwrap();
        o.bikeways = true;
        let lift = o.open_ground_lift;
        let w = StreetWorld::build(
            o,
            StreetCity {
                segments: vec![],
                intersections: vec![],
                crossings: vec![],
                crossing_nodes: vec![],
                continental: vec![],
            },
            Terrain { grid: elev, carpet_lift: lift },
            BuildingIndex::new(vec![]),
        );
        let d = w.bike_dims.expect("bike dims loaded from CaStandards");
        let r = d.post_width / 2.0;
        let h = d.post_height;
        let mut m = TileMesh::default();
        w.tubular_marker(&mut m, [10.0, 2.0, -5.0], r, h);
        let mut dark_tris = 0usize;
        let mut white_tris = 0usize;
        let mut min_y = f32::INFINITY;
        let mut max_r = 0.0f64;
        for (idx, &layer) in m.indices.chunks_exact(3).zip(&m.layers) {
            assert_eq!(layer, Layer::Marking);
            let red = (m.colors[idx[0] as usize] & 0xff) as u8;
            if red < 60 {
                dark_tris += 1;
            } else {
                white_tris += 1;
            }
            for &vi in idx {
                let p = m.positions[vi as usize];
                min_y = min_y.min(p[1]);
                max_r = max_r.max((p[0] as f64 - 10.0).hypot(p[2] as f64 + 5.0));
            }
        }
        assert!(dark_tris >= 48, "expected beveled dark rubber base collar, got {dark_tris} dark tris");
        assert!(white_tris >= 24, "expected white octagonal post shaft + cap, got {white_tris} white tris");
        assert!(min_y < 2.0, "rubber base must tuck slightly below pavement plane, min_y={min_y}");
        assert!(max_r > r * 3.0, "rubber mounting plate must flare wider than post radius, max_r={max_r:.4} vs r={r:.4}");
    }

    #[test]
    fn sf_tier2_street_geometry_invariants() {
        let paths = DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
        let mut o = StreetOptions::load().unwrap();
        o.pavement_repairs = true;
        o.tapers = true;
        o.midblock = true;
        o.market_brick = true;
        let lift = o.open_ground_lift;
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let w = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: elev, carpet_lift: lift }, BuildingIndex::new(rings));

        let node = w
            .plan
            .nodes
            .iter()
            .find(|n| (n.position[0] - 2026.94).hypot(n.position[1] + 1689.61) < 5.0)
            .expect("Market/Drumm/Main junction node");
        for app in &node.approaches {
            let e = &w.plan.entries[app.entry];
            if w.city.segments[e.road].street_name == "Drumm Street" && e.length < 15.0 {
                assert!(!e.walk_yield_spans[0].is_empty(), "short Drumm St stub walk must yield inside sf-int-100 pad");
            }
        }
        // No floating Sidewalk slab on Market St carriageway at (2036.0, -1699.0).
        let mid_pad = w.paved_layers(2036.0, -1699.0);
        assert!(
            mid_pad.iter().all(|(_, l)| *l == Layer::Carriageway),
            "unexpected non-carriageway surface over Market/Drumm pad: {mid_pad:?}"
        );

        // 2. Market St foreground brick walk bordering open verge carries a flush concrete CurbTop edging band.
        let m15 = w.cached_mesh(crate::tile_key(node.position[0], node.position[1]));
        let mut edging_tris = 0usize;
        for (idx, layer) in m15.indices.chunks_exact(3).zip(&m15.layers) {
            if *layer != Layer::CurbTop {
                continue;
            }
            let p = [0, 1, 2].map(|q| m15.positions[idx[q] as usize]);
            let cx = (p[0][0] + p[1][0] + p[2][0]) as f64 / 3.0;
            let cz = (p[0][2] + p[1][2] + p[2][2]) as f64 / 3.0;
            if (2037.0..=2062.0).contains(&cx) && (-1710.0..=-1684.0).contains(&cz) && cx + cz > 351.0 {
                edging_tris += 1;
            }
        }
        assert!(edging_tris >= 2, "Market St foreground brick walk must have concrete edging CurbTop border, got {edging_tris}");

        // 3. Embarcadero midblock curb-ramp flare is smoothly subdivided (not a 2-tri pinched fold).
        let m17 = w.cached_mesh(crate::tile_key(2257.0, -1901.5));
        let flare_tris = m17
            .indices
            .chunks_exact(3)
            .zip(&m17.layers)
            .filter(|(idx, layer)| {
                if **layer != Layer::Ramp {
                    return false;
                }
                let p = [0, 1, 2].map(|q| m17.positions[idx[q] as usize]);
                let cx = (p[0][0] + p[1][0] + p[2][0]) as f64 / 3.0;
                let cz = (p[0][2] + p[1][2] + p[2][2]) as f64 / 3.0;
                (cx - 2257.0).hypot(cz + 1901.5) < 4.5
            })
            .count();
        assert!(flare_tris >= 16, "Embarcadero curb-ramp flares must be subdivided, got {flare_tris} tris");

        // 4. California St (150 California St corner): no steep sideways-tilted diagonal Verge pit
        //    and no elevated Layer::Ground flap shooting out of the building pier in `drawn_mesh`.
        let tk14 = crate::tile_key(1861.5, -1718.5);
        let m14 = w.drawn_mesh(tk14);
        let twisted_verge = m14
            .indices
            .chunks_exact(3)
            .zip(&m14.layers)
            .filter(|(idx, layer)| {
                if **layer != Layer::Verge {
                    return false;
                }
                let p = [0, 1, 2].map(|q| m14.positions[idx[q] as usize]);
                let cx = (p[0][0] + p[1][0] + p[2][0]) as f64 / 3.0;
                let cz = (p[0][2] + p[1][2] + p[2][2]) as f64 / 3.0;
                let n = m14.normals[idx[0] as usize];
                (1860.0..=1862.5).contains(&cx) && (-1723.5..=-1717.0).contains(&cz) && n[0].abs() > 0.5
            })
            .count();
        assert_eq!(twisted_verge, 0, "California St building corner must not produce a sideways-tilted diagonal Verge pit");
        let floating_ground_flap = m14
            .indices
            .chunks_exact(3)
            .zip(&m14.layers)
            .filter(|(idx, layer)| {
                if **layer != Layer::Ground {
                    return false;
                }
                let p = [0, 1, 2].map(|q| m14.positions[idx[q] as usize]);
                let near_pier = p.iter().any(|v| (1860.0..=1863.5).contains(&(v[0] as f64)) && (-1722.5..=-1718.0).contains(&(v[2] as f64)));
                near_pier && p.iter().any(|v| (v[1] as f64) > w.carpet_y(v[0] as f64, v[2] as f64) + 0.10)
            })
            .count();
        assert_eq!(floating_ground_flap, 0, "California St building pier must not sprout a floating Layer::Ground flap");

        // 5. Embarcadero bayside promenade facing Ferry Building (`nw [2206.4,-2006.2]` to
        //    `sw [2325.5,-1844.6]`): zero sunken `Layer::Verge` dirt bank and zero frontage
        //    overrun across Herb Caen Way (`v <= 14.8 m`), leaving a crisp flush sidewalk edge
        //    for the Ferry Building forecourt & Ribbon of Light.
        let s = eo_data::groundscale::scale();
        let nw = [2206.4 * s, -2006.2 * s];
        let sw = [2325.5 * s, -1844.6 * s];
        let flen = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
        let fu = [(sw[0] - nw[0]) / flen, (sw[1] - nw[1]) / flen];
        let fnrm = [-fu[1], fu[0]];
        let fnb = [2244.6 * s, -2033.9 * s];
        let fnrm = if (nw[0] - fnb[0]) * fnrm[0] + (nw[1] - fnb[1]) * fnrm[1] < 0.0 { [-fnrm[0], -fnrm[1]] } else { fnrm };
        let fxy = |u: f64, v: f64| [nw[0] + fu[0] * u + fnrm[0] * v, nw[1] + fu[1] * u + fnrm[1] * v];
        for ui in -6..=208 {
            let u = ui as f64 * s;
            for vi in 18..=40 {
                let v = vi as f64 * 0.5 * s;
                let p = fxy(u, v);
                assert_ne!(
                    w.paved_layer_at(p[0], p[1]),
                    Some(Layer::Verge),
                    "Embarcadero promenade facing Ferry Building must have zero Layer::Verge trench at u={u:.1} v={v:.1}"
                );
            }
            if (0..=208).contains(&ui) {
                for vi in 20..=29 {
                    let v = vi as f64 * 0.5 * s; // 10.0..14.5 m (Ribbon of Light & forecourt band)
                    let p = fxy(u, v);
                    assert!(
                        w.paved_at(p[0], p[1]).is_none(),
                        "Embarcadero frontage/verge must stay clear of Ferry apron/Ribbon band at u={u:.1} v={v:.1}: {:?}",
                        w.paved_layer_at(p[0], p[1])
                    );
                }
            }
        }
    }

    fn simple_cross_world(urban_curb_edges: bool) -> StreetWorld {
        let paths = DataPaths::discover().unwrap();
        let elev = Arc::new(ElevationGrid::load(&paths).unwrap());
        let mut o = StreetOptions::load().unwrap();
        o.urban_curb_edges = urban_curb_edges;
        let lw = o.parking_moving_lane_min;
        let lift = o.open_ground_lift;
        let mut s1 = seg("201", "Test Ave", vec![[-50.0, 0.0], [50.0, 0.0]], lw);
        s1.sidewalk_w = Some(3.0);
        let city = StreetCity {
            segments: vec![s1],
            intersections: vec![],
            crossings: vec![],
            crossing_nodes: vec![],
            continental: vec![],
        };
        StreetWorld::build(o, city, Terrain { grid: elev, carpet_lift: lift }, BuildingIndex::new(vec![]))
    }

    #[test]
    fn urban_curb_edges_replaces_paved_sidewalk_verge_with_vertical_curb_face() {
        let off = simple_cross_world(false);
        let on = simple_cross_world(true);

        let count_layers = |w: &StreetWorld| -> (usize, usize) {
            let (mut verge, mut curb_face) = (0, 0);
            for k in w.tile_keys() {
                let m = w.cached_mesh(k);
                for &l in &m.layers {
                    if l == crate::Layer::Verge {
                        verge += 1;
                    } else if l == crate::Layer::CurbFace {
                        curb_face += 1;
                    }
                }
            }
            (verge, curb_face)
        };

        let (verge_off, curb_off) = count_layers(&off);
        let (verge_on, curb_on) = count_layers(&on);
        assert!(verge_off > 0, "default urban_curb_edges=false should emit Layer::Verge banks");
        assert_eq!(verge_on, 0, "urban_curb_edges=true should emit zero Layer::Verge on paved sidewalks");
        assert!(
            curb_on > curb_off,
            "urban_curb_edges=true should emit vertical Layer::CurbFace retaining edges (on={curb_on}, off={curb_off})"
        );
    }

    #[test]
    fn paved_hard_at_excludes_verge_and_keeps_hard_paving() {
        let w = simple_cross_world(false);
        let e = &w.plan.entries[0];
        let half = e.half;
        let walk = e.walks[0];
        assert!(walk >= w.o.min_sidewalk_width);

        // Centreline carriageway: both paved_at and paved_hard_at return Some.
        assert!(w.paved_at(0.0, 0.0).is_some());
        assert!(w.paved_hard_at(0.0, 0.0).is_some());

        // Mid-sidewalk: both paved_at and paved_hard_at return Some.
        let walk_z = half + walk * 0.5;
        assert!(w.paved_at(0.0, walk_z).is_some());
        assert!(w.paved_hard_at(0.0, walk_z).is_some());

        // Just outside the sidewalk outer edge, over the sloped Layer::Verge bank:
        // paved_at sees the verge, while paved_hard_at explicitly excludes it.
        let verge_z = half + walk + 0.4;
        assert_eq!(w.paved_layer_at(0.0, verge_z), Some(crate::Layer::Verge));
        assert!(w.paved_at(0.0, verge_z).is_some());
        assert!(
            w.paved_hard_at(0.0, verge_z).is_none(),
            "paved_hard_at must exclude Layer::Verge"
        );
    }

    #[test]
    fn sidewalk_clip_segments_in_bbox_returns_valid_outer_edges() {
        let w = simple_cross_world(true);
        let e = &w.plan.entries[0];
        let expected_outer = e.half + e.walks[0];

        let segs = w.sidewalk_clip_segments_in_bbox(-20.0, -20.0, 20.0, 20.0);
        assert!(!segs.is_empty(), "expected sidewalk outer-edge segments inside bbox");
        let mut found_pos_side = false;
        let mut found_neg_side = false;
        for (a, b) in &segs {
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            assert!(len > 1e-6, "segment must be non-degenerate");
            if (a[1] - expected_outer).abs() < 0.05 && (b[1] - expected_outer).abs() < 0.05 {
                found_pos_side = true;
            }
            if (a[1] + expected_outer).abs() < 0.05 && (b[1] + expected_outer).abs() < 0.05 {
                found_neg_side = true;
            }
        }
        assert!(found_pos_side && found_neg_side, "expected both +z and -z sidewalk outer edges at +/-{expected_outer}, got {segs:?}");

        // Distant bbox with no streets returns empty.
        assert!(w.sidewalk_clip_segments_in_bbox(500.0, 500.0, 520.0, 520.0).is_empty());
    }

    #[test]
    fn underpass_trench_walk_clip_and_frontage_retaining_skirt_with_kill_switch() {
        // Synthetic Geary-like cross-section:
        // - Sunken road along z = 0 (y = 32 m), half = 3.05 m, raw south walk = 4.88 m (k = 0, +Z).
        // - Parallel upper frontage road along z = +10.0 m (y = 37 m), half = 3.05 m,
        //   kerbless on north side facing trench (k = 1, -Z, walk = 0.0) and building walk on south (k = 0).
        // Terrain steps sharply from 32 m (z <= 5 m) up to 37 m (z >= 6.5 m).
        let build_case = |fix_on: bool| -> StreetWorld {
            let mut o = StreetOptions::load().unwrap();
            o.underpass_bridge_fix = fix_on;
            o.sidewalk_blend = false;
            o.urban_curb_edges = false;
            let lift = o.open_ground_lift;
            let (cols, rows, cell) = (40usize, 40usize, 4.0f64);
            let (ox, oz) = (-80.0f64, -80.0f64);
            let mut lidar = vec![32.0f32; cols * rows];
            for r in 0..rows {
                let z = oz + (r as f64 + 0.5) * cell;
                let y = if z >= 6.0 { 37.0f32 } else { 32.0f32 };
                for c in 0..cols {
                    lidar[r * cols + c] = y;
                }
            }
            let nodata = -32768i32;
            let elev = Arc::new(eo_data::ElevationGrid {
                meta: eo_data::ElevationMeta {
                    version: "synthetic".into(),
                    origin_x: ox,
                    origin_z: oz,
                    cell_size: cell,
                    width: cols,
                    height: rows,
                    nodata,
                },
                lidar,
                topobathy: vec![nodata as i16; cols * rows],
                height_scale: 1.0,
            });
            let mut sunken = seg("sunken-eb", "Geary Blvd", vec![[-40.0, 0.0], [40.0, 0.0]], 3.05);
            sunken.highway = "primary".into();
            sunken.oneway = "forward".into();
            sunken.sidewalk_w = None;
            sunken.sidewalk_left = Some(4.88);
            sunken.sidewalk_right = Some(0.0);
            let mut frontage = seg("upper-frontage", "Geary Blvd", vec![[-40.0, 10.0], [40.0, 10.0]], 3.05);
            frontage.highway = "secondary".into();
            frontage.oneway = "forward".into();
            frontage.sidewalk_w = None;
            frontage.sidewalk_left = Some(3.0);
            frontage.sidewalk_right = Some(0.0);
            let city = StreetCity {
                segments: vec![sunken, frontage],
                intersections: vec![],
                crossings: vec![],
                crossing_nodes: vec![],
                continental: vec![],
            };
            StreetWorld::build(o, city, Terrain { grid: elev, carpet_lift: lift }, BuildingIndex::new(vec![]))
        };

        let off = build_case(false);
        let on = build_case(true);

        // 1. Sunken road's trench-side sidewalk (k=0, +Z) is clipped to ~0.45 m with fix ON,
        //    and stays at full 4.88 m with fix OFF.
        let sunken_on = on.plan.entries.iter().position(|e| on.city.segments[e.road].id.contains("sunken-eb")).unwrap();
        let sunken_off = off.plan.entries.iter().position(|e| off.city.segments[e.road].id.contains("sunken-eb")).unwrap();
        let g_on = &on.geoms[sunken_on];
        let g_off = &off.geoms[sunken_off];
        let mid_on = g_on.stations.len() / 2;
        let mid_off = g_off.stations.len() / 2;
        let w_on = g_on.walk_at(0, mid_on, on.plan.entries[sunken_on].walks[0]);
        let w_off = g_off.walk_at(0, mid_off, off.plan.entries[sunken_off].walks[0]);
        assert!(w_on <= 0.50, "trench-side walk should clip to ~0.45 m, got {w_on:.3}");
        assert!((w_off - 4.88).abs() < 0.05, "legacy fix=false must keep 4.88 m walk, got {w_off:.3}");

        // 2. Kerbless upper frontage edge (z ~ 6.95 m) gets a vertical CurbFace retaining skirt
        //    with fix ON, and ZERO Verge triangles exist in the trench band (z in 3.0..7.2 m).
        let inspect = |w: &StreetWorld| -> (usize, usize) {
            let (mut trench_verge, mut frontage_skirt) = (0usize, 0usize);
            for k in w.tile_keys() {
                let m = w.cached_mesh(k);
                for (ti, tri) in m.indices.chunks_exact(3).enumerate() {
                    let p0 = m.positions[tri[0] as usize];
                    let p1 = m.positions[tri[1] as usize];
                    let p2 = m.positions[tri[2] as usize];
                    let cx = (p0[0] + p1[0] + p2[0]) as f64 / 3.0;
                    let cz = (p0[2] + p1[2] + p2[2]) as f64 / 3.0;
                    let y_lo = p0[1].min(p1[1]).min(p2[1]) as f64;
                    let y_hi = p0[1].max(p1[1]).max(p2[1]) as f64;
                    if (-25.0..=25.0).contains(&cx) {
                        if (3.0..=7.3).contains(&cz) && m.layers[ti] == crate::Layer::Verge {
                            trench_verge += 1;
                        }
                        if (6.5..=7.4).contains(&cz) && m.layers[ti] == crate::Layer::CurbFace && y_hi > 36.5 && y_lo < 33.0 {
                            frontage_skirt += 1;
                        }
                    }
                }
            }
            (trench_verge, frontage_skirt)
        };
        let (verge_off, skirt_off) = inspect(&off);
        let (verge_on, skirt_on) = inspect(&on);
        assert_eq!(skirt_off, 0, "legacy fix=false had no kerbless frontage skirt");
        assert!(skirt_on > 0, "fix=true must emit vertical CurbFace retaining skirt on kerbless upper frontage");
        assert_eq!(verge_on, 0, "fix=true must emit zero Verge spikes inside trench (off had {verge_off})");

        // 3. Lower sunken road's TERRAIN_CAP_MARGIN_M must not pull carpet down >1 m under upper frontage,
        //    and upper frontage's far-side sidewalk must not project direct_cap back over the sunken trench curb.
        let cap_on = on.terrain_cap(0.0, 10.0).unwrap();
        assert!(cap_on > 36.0, "terrain_cap under upper frontage must stay near upper frontage (~37 m), got {cap_on:.3}");
        let trench_cap = on.terrain_cap(0.0, 4.5).unwrap();
        assert!(trench_cap < 33.0, "terrain_cap inside trench must not be lifted by upper frontage's far walk, got {trench_cap:.3}");
    }
}

/// Side `k`'s walk (`walk` wide) on span `st` of run `e` is yielded (to another roadway or
/// pad, `walk_yield_spans`) or narrowed to a busier walk (`seams`) on the near level.
fn far_walk_cut(e: &crate::plan::Entry, g: &EntryGeom, k: usize, st: usize, walk: f64) -> bool {
    let (Some(a), Some(b)) = (g.stations.get(st), g.stations.get(st + 1)) else { return false };
    let mid_s = (a.s + b.s) / 2.0;
    e.walk_yield_spans[k].iter().any(|sp| mid_s >= sp[0] && mid_s <= sp[1]) || g.walk_met(k, st, walk) || g.walk_met(k, st + 1, walk)
}

#[test]
fn only_ground_level_stair_tops_displace_grass() {
    use eo_streetscape::sem_flags as flag;
    let mut tile = crate::TileMesh::default();
    for f in [
        flag::STAIR_TREAD, flag::STAIR_LANDING, flag::STAIR_RISER, flag::STAIR_TREAD | flag::ELEVATED,
        flag::STAIR_LANDING | flag::UNDERGROUND, 0,
    ] {
        for _ in 0..3 {
            tile.indices.push(tile.positions.len() as u32);
            tile.positions.push([0.; 3]);
            tile.semantics.push(eo_streetscape::VertexSemantics { flags: f, ..Default::default() });
        }
    }
    assert_eq!(tile.stair_paving(), [0, 1, 2, 3, 4, 5]);
    tile.semantics[1].flags = flag::STAIR_RISER;
    assert_eq!(tile.stair_paving(), [3, 4, 5]);
    tile.semantics.clear();
    assert!(tile.stair_paving().is_empty());
}
