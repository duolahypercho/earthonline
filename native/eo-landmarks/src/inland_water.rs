//! Citywide inland water bodies across all of San Francisco (`public/data/sf/sf-lots-parks.json.gz`).
//!
//! Covers all 72 mapped inland water polygons (`water`, `pond`, `lake`, `reservoir`,
//! `basin`), including Lake Merced, Palace of Fine Arts Lagoon, Mountain Lake,
//! municipal reservoirs, park ponds, civic basins, and Golden Gate Park's 29 lakes
//! (optionally excluded via `exclude_ggp` when Golden Gate Park's own [`crate::park::Park`]
//! module builds them, preventing any duplicate geometry or z-fighting).
//!
//! Each water body receives:
//! - A physically grounded level water plane sampled from interior DEM cells
//!   (respecting inner islands/holes so elevated islands never bias water height).
//! - A watertight, hole-respecting Constrained-Delaunay-refined littoral mesh
//!   encoding normalized horizontal bank distance (`bank_fraction = (d / (15 m * gs)).clamp(0, 1)`)
//!   in vertex red, routed automatically through `eo-render`'s shared `"lake-littoral"`
//!   optical lake shader (SSR/RT reflections, shore clarity, shelter, and `LiquidGpu` wakes).
//! - [`InlandWater::ground_under_water`] lowering hydro-flattened DEM cells beneath
//!   every water surface while preserving islands untouched.
//! - Fast O(1) / O(log E) spatial queries [`InlandWater::inland_water_at`] and
//!   [`InlandWater::inland_bank_sdf_at`] for `eo-render`'s `LiquidBedSource` and `eo-player`.

use crate::geometry::{Frozen, srgb_hex};
use crate::plaza::{Area, Bounds, footprint_bounds};
use crate::set::{Structure, flat_mesh, plain_material};
use crate::waterfront::point_in_ring;
use anyhow::{Context, Result};
use eo_data::ElevationGrid;
use std::collections::HashMap;
use std::path::Path;

/// Golden Gate Park polygon id in `sf-lots-parks.json.gz` (matches `park::PARK`).
pub const GGP_PARK_ID: &str = "osm-green-w158602261";

/// Vertical clearance the terrain bed is lowered below each lake's water plane
/// (matches `park::WATER_CLEARANCE_M`).
pub const WATER_CLEARANCE_M: f64 = 0.26;

/// Horizontal reach (surveyed metres) over which `bank_fraction` ramps from `0.0`
/// at the bank/island shore to `1.0` in deep water (matches `park_lakes.rs` 1500 cm
/// and `park_materials.wgsl` `15.0 * bank_fraction`).
pub const LITTORAL_REACH_M: f64 = 15.0;

/// Structure name shared by citywide littoral water meshes (maps to one GPU material slot).
pub const STRUCTURE_NAME_LITTORAL: &str = "citywide-lakes:littoral";

/// Structure name shared by citywide flat-water fallback meshes (`surface = "inland-water"`).
pub const STRUCTURE_NAME_FLAT: &str = "citywide-lakes:water";

/// Fallback vertex albedo for flat `"inland-water"` meshes (matches `park.rs:186`).
const FLAT_WATER_SRGB: u32 = 0x294043;

/// Coarse citywide spatial grid cell size in world metres.
const GRID_CELL_M: f64 = 128.0;

/// Maximum refinement passes for littoral triangulation.
const MAX_REFINE_PASSES: usize = 6;

/// Maximum vertices per individual water body to bound memory/build time on huge lakes.
const MAX_BODY_VERTS: usize = 24_000;

/// A single 2D boundary segment with precomputed length-squared.
#[derive(Clone, Copy, Debug)]
struct Seg {
    ax: f64,
    az: f64,
    dx: f64,
    dz: f64,
    len2: f64,
    min_x: f64,
    max_x: f64,
    min_z: f64,
    max_z: f64,
}

impl Seg {
    fn new(a: [f64; 2], b: [f64; 2]) -> Self {
        let dx = b[0] - a[0];
        let dz = b[1] - a[1];
        Self {
            ax: a[0],
            az: a[1],
            dx,
            dz,
            len2: dx * dx + dz * dz,
            min_x: a[0].min(b[0]),
            max_x: a[0].max(b[0]),
            min_z: a[1].min(b[1]),
            max_z: a[1].max(b[1]),
        }
    }

    #[inline]
    fn dist_sq(&self, x: f64, z: f64) -> f64 {
        let t = if self.len2 > 1e-18 {
            (((x - self.ax) * self.dx + (z - self.az) * self.dz) / self.len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = x - (self.ax + self.dx * t);
        let pz = z - (self.az + self.dz * t);
        px * px + pz * pz
    }
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    min_x: f64,
    max_x: f64,
    min_z: f64,
    max_z: f64,
    /// For internal nodes: left child index (`right = left + 1`) and `count == 0`.
    /// For leaves: first segment index and `count > 0`.
    first: u32,
    count: u32,
}

impl BvhNode {
    #[inline]
    fn box_dist_sq(&self, x: f64, z: f64) -> f64 {
        let dx = if x < self.min_x {
            self.min_x - x
        } else if x > self.max_x {
            x - self.max_x
        } else {
            0.0
        };
        let dz = if z < self.min_z {
            self.min_z - z
        } else if z > self.max_z {
            z - self.max_z
        } else {
            0.0
        };
        dx * dx + dz * dz
    }
}

/// Compact flat binary BVH over all outer + island shoreline segments of a water body.
#[derive(Clone, Debug)]
struct SegmentBvh {
    segs: Vec<Seg>,
    nodes: Vec<BvhNode>,
}

impl SegmentBvh {
    const LEAF_MAX: usize = 8;

    fn build(outer: &[[f64; 2]], holes: &[Vec<[f64; 2]>]) -> Self {
        let mut segs = Vec::with_capacity(
            outer.len() + holes.iter().map(Vec::len).sum::<usize>(),
        );
        for ring in std::iter::once(outer).chain(holes.iter().map(Vec::as_slice)) {
            if ring.len() < 2 {
                continue;
            }
            for i in 0..ring.len() {
                let a = ring[i];
                let b = ring[(i + 1) % ring.len()];
                if (b[0] - a[0]).hypot(b[1] - a[1]) > 1e-9 {
                    segs.push(Seg::new(a, b));
                }
            }
        }
        let mut nodes = Vec::new();
        if !segs.is_empty() {
            let n = segs.len();
            nodes.reserve((2 * n / Self::LEAF_MAX).max(4));
            nodes.push(BvhNode {
                min_x: 0.0,
                max_x: 0.0,
                min_z: 0.0,
                max_z: 0.0,
                first: 0,
                count: 0,
            });
            Self::build_node(&mut segs, &mut nodes, 0, 0, n);
        }
        Self { segs, nodes }
    }

    fn build_node(
        segs: &mut [Seg],
        nodes: &mut Vec<BvhNode>,
        node_idx: usize,
        start: usize,
        end: usize,
    ) {
        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
        for s in &segs[start..end] {
            min_x = min_x.min(s.min_x);
            max_x = max_x.max(s.max_x);
            min_z = min_z.min(s.min_z);
            max_z = max_z.max(s.max_z);
        }
        let count = end - start;
        if count <= Self::LEAF_MAX {
            nodes[node_idx] = BvhNode {
                min_x,
                max_x,
                min_z,
                max_z,
                first: start as u32,
                count: count as u32,
            };
            return;
        }
        let split_x = (max_x - min_x) >= (max_z - min_z);
        let mid = start + count / 2;
        segs[start..end].select_nth_unstable_by(mid - start, |a, b| {
            let ca = if split_x { a.min_x + a.max_x } else { a.min_z + a.max_z };
            let cb = if split_x { b.min_x + b.max_x } else { b.min_z + b.max_z };
            ca.total_cmp(&cb)
        });
        let left_idx = nodes.len();
        let right_idx = left_idx + 1;
        nodes.push(BvhNode { min_x: 0.0, max_x: 0.0, min_z: 0.0, max_z: 0.0, first: 0, count: 0 });
        nodes.push(BvhNode { min_x: 0.0, max_x: 0.0, min_z: 0.0, max_z: 0.0, first: 0, count: 0 });
        nodes[node_idx] = BvhNode {
            min_x,
            max_x,
            min_z,
            max_z,
            first: left_idx as u32,
            count: 0,
        };
        Self::build_node(segs, nodes, left_idx, start, mid);
        Self::build_node(segs, nodes, right_idx, mid, end);
    }

    /// Exact Euclidean distance from `(x, z)` to the nearest boundary segment.
    /// `limit_sq` is an optional squared upper bound (pass `f64::INFINITY` for exact unbounded).
    fn min_dist_sq(&self, x: f64, z: f64, mut best_sq: f64) -> f64 {
        if self.nodes.is_empty() {
            return best_sq;
        }
        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        if self.nodes[0].box_dist_sq(x, z) < best_sq {
            stack[0] = 0;
            sp = 1;
        }
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp]];
            if node.box_dist_sq(x, z) >= best_sq {
                continue;
            }
            if node.count > 0 {
                let first = node.first as usize;
                let end = first + node.count as usize;
                for s in &self.segs[first..end] {
                    let d2 = s.dist_sq(x, z);
                    if d2 < best_sq {
                        best_sq = d2;
                    }
                }
            } else {
                let l = node.first as usize;
                let r = l + 1;
                let dl = self.nodes[l].box_dist_sq(x, z);
                let dr = self.nodes[r].box_dist_sq(x, z);
                // Push farther child first so nearer child is popped first.
                if dl <= dr {
                    if dr < best_sq && sp < stack.len() {
                        stack[sp] = r;
                        sp += 1;
                    }
                    if dl < best_sq && sp < stack.len() {
                        stack[sp] = l;
                        sp += 1;
                    }
                } else {
                    if dl < best_sq && sp < stack.len() {
                        stack[sp] = l;
                        sp += 1;
                    }
                    if dr < best_sq && sp < stack.len() {
                        stack[sp] = r;
                        sp += 1;
                    }
                }
            }
        }
        best_sq
    }
}

/// Remove consecutive duplicate vertices and any redundant closing vertex.
fn clean_ring(raw: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(raw.len());
    for &p in raw {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if out
            .last()
            .is_some_and(|l| (l[0] - p[0]).hypot(l[1] - p[1]) <= 1e-6)
        {
            continue;
        }
        out.push(p);
    }
    while out.len() > 1
        && (out[0][0] - out[out.len() - 1][0]).hypot(out[0][1] - out[out.len() - 1][1]) <= 1e-6
    {
        out.pop();
    }
    out
}

#[inline]
fn bounds_contains(b: Bounds, x: f64, z: f64, pad: f64) -> bool {
    x >= b.min_x - pad && x <= b.max_x + pad && z >= b.min_z - pad && z <= b.max_z + pad
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn dist_sq(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    dx * dx + dz * dz
}

/// Minimum cosine-based angle proxy (`sin(min_angle)` lower bound: `2 * area / (longest_two_edges)`).
/// Monotone with triangle quality for comparing before/after Lawson edge flips.
#[inline]
fn tri_min_sin(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    let area2 = (-cross2(a, b, c)).max(0.0);
    let e0 = dist_sq(a, b).sqrt();
    let e1 = dist_sq(b, c).sqrt();
    let e2 = dist_sq(c, a).sqrt();
    let p0 = (e0 * e1).max(1e-18);
    let p1 = (e1 * e2).max(1e-18);
    let p2 = (e2 * e0).max(1e-18);
    (area2 / p0).min(area2 / p1).min(area2 / p2)
}

/// True when `d` lies strictly inside the circumcircle of upward-oriented (`cross2(a,b,c) < 0`)
/// triangle `(a, b, c)` and flipping `(a, b)` -> `(c, d)` strictly improves minimum angle.
fn should_flip_edge(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    // Both replacement triangles `(c, a, d)` and `(d, b, c)` must have strictly positive upward area.
    let area_cad = -cross2(c, a, d);
    let area_dbc = -cross2(d, b, c);
    if !(area_cad > 1e-7 && area_dbc > 1e-7) {
        return false;
    }
    // Exact 3x3 incircle determinant shifted by `d`. Because `cross2(a,b,c) < 0`,
    // `det < 0` iff `d` lies strictly inside circumcircle(a, b, c).
    let (ax, az) = (a[0] - d[0], a[1] - d[1]);
    let (bx, bz) = (b[0] - d[0], b[1] - d[1]);
    let (cx, cz) = (c[0] - d[0], c[1] - d[1]);
    let ra2 = ax * ax + az * az;
    let rb2 = bx * bx + bz * bz;
    let rc2 = cx * cx + cz * cz;
    let det = ra2 * (bx * cz - bz * cx)
        - rb2 * (ax * cz - az * cx)
        + rc2 * (ax * bz - az * bx);
    let scale = (ra2.max(rb2).max(rc2)).max(1.0);
    if det >= -1e-6 * scale * scale {
        return false;
    }
    let before = tri_min_sin(a, b, c).min(tri_min_sin(b, a, d));
    let after = tri_min_sin(c, a, d).min(tri_min_sin(d, b, c));
    after > before + 1e-4
}

/// Perform up to `max_sweeps` passes of strictly-improving Lawson Delaunay edge flips
/// on manifold interior edges (never flipping any polygon/island boundary edge).
fn lawson_flip_interior(verts: &[[f64; 2]], tris: &mut [[u32; 3]], max_sweeps: usize) {
    let mut half_edges: HashMap<(u32, u32), (usize, u32)> = HashMap::with_capacity(tris.len() * 3);
    let mut touched = vec![false; tris.len()];
    for _ in 0..max_sweeps {
        half_edges.clear();
        let mut non_manifold: HashMap<(u32, u32), bool> = HashMap::new();
        for (ti, &[a, b, c]) in tris.iter().enumerate() {
            for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                if half_edges.insert((u, v), (ti, opp)).is_some() {
                    non_manifold.insert((u.min(v), u.max(v)), true);
                }
            }
        }
        touched.fill(false);
        let mut flips = 0usize;
        for ti in 0..tris.len() {
            if touched[ti] {
                continue;
            }
            let [a, b, c] = tris[ti];
            for (u, v, opp_c) in [(a, b, c), (b, c, a), (c, a, b)] {
                if u > v || non_manifold.contains_key(&(u, v)) {
                    continue;
                }
                let Some(&(tj, opp_d)) = half_edges.get(&(v, u)) else {
                    continue;
                };
                if tj == ti || touched[tj] || opp_c == opp_d {
                    continue;
                }
                if should_flip_edge(
                    verts[u as usize],
                    verts[v as usize],
                    verts[opp_c as usize],
                    verts[opp_d as usize],
                ) {
                    tris[ti] = [opp_c, u, opp_d];
                    tris[tj] = [opp_d, v, opp_c];
                    touched[ti] = true;
                    touched[tj] = true;
                    flips += 1;
                    break;
                }
            }
        }
        if flips == 0 {
            break;
        }
    }
}

/// One mapped inland water body (lake, lagoon, pond, reservoir, or basin).
#[derive(Clone, Debug)]
pub struct WaterBody {
    pub id: String,
    pub kind: String,
    /// Level water surface elevation in world metres.
    pub level: f64,
    /// Wetted plan area in world square metres, excluding islands.
    pub water_area_m2: f64,
    /// Outer polygon bounding box in scaled world metres.
    pub bounds: Bounds,
    /// True when the water body lies inside Golden Gate Park's footprint.
    pub in_ggp: bool,
    polygon: Vec<[f64; 2]>,
    holes: Vec<Vec<[f64; 2]>>,
    hole_bounds: Vec<Bounds>,
    bvh: SegmentBvh,
}

impl WaterBody {
    fn from_area(
        area: Area,
        in_ggp: bool,
        height_at: &(dyn Fn(f64, f64) -> Option<f64> + Sync),
    ) -> Result<Self> {
        let polygon = clean_ring(&area.polygon);
        anyhow::ensure!(
            polygon.len() >= 3,
            "inland water {} has fewer than 3 valid vertices",
            area.id
        );
        let holes: Vec<Vec<[f64; 2]>> = area
            .holes
            .iter()
            .map(|h| clean_ring(h))
            .filter(|h| h.len() >= 3)
            .collect();
        let bounds = footprint_bounds(&polygon);
        let hole_bounds: Vec<Bounds> = holes.iter().map(|h| footprint_bounds(h)).collect();
        let bvh = SegmentBvh::build(&polygon, &holes);
        let water_area_m2 = crate::geometry::signed_area(&polygon).abs()
            - holes.iter().map(|h| crate::geometry::signed_area(h).abs()).sum::<f64>();

        let mut body = Self {
            id: area.id,
            kind: area.kind,
            level: 0.0,
            water_area_m2: water_area_m2.max(0.0),
            bounds,
            in_ggp,
            polygon,
            holes,
            hole_bounds,
            bvh,
        };
        body.level = body.sample_level(height_at)?;
        Ok(body)
    }

    /// Compute a physically grounded level water plane from interior DEM elevations,
    /// keeping elevated islands and steep perimeter banks from biasing water height.
    fn sample_level(&self, height_at: &(dyn Fn(f64, f64) -> Option<f64> + Sync)) -> Result<f64> {
        let gs = eo_data::groundscale::scale();
        let dem_step = 8.0 * gs;
        let span_x = (self.bounds.max_x - self.bounds.min_x).max(0.0);
        let span_z = (self.bounds.max_z - self.bounds.min_z).max(0.0);
        let span_min = span_x.min(span_z);
        let span_max = span_x.max(span_z);

        // Match DEM cell spacing for normal lakes; refine step for tiny ponds,
        // and cap grid dimension on huge lakes (e.g. 1.5 km Lake Merced) so sampling stays < 0.2 ms.
        let step = if span_min < 24.0 * gs {
            (span_min / 6.0).max(1.0 * gs).min(dem_step)
        } else {
            dem_step.max(span_max / 80.0)
        };
        let core_margin = dem_step;

        let mut core = Vec::new();
        let mut interior = Vec::new();
        let nx = ((span_x / step).ceil() as usize).clamp(1, 96);
        let nz = ((span_z / step).ceil() as usize).clamp(1, 96);
        let dx = if span_x > 0.0 { span_x / nx as f64 } else { step };
        let dz = if span_z > 0.0 { span_z / nz as f64 } else { step };

        for iz in 0..nz {
            let z = self.bounds.min_z + (iz as f64 + 0.5) * dz;
            for ix in 0..nx {
                let x = self.bounds.min_x + (ix as f64 + 0.5) * dx;
                if self.contains(x, z)
                    && let Some(y) = height_at(x, z)
                    && y.is_finite()
                {
                    interior.push(y);
                    if self.edge_distance(x, z) >= core_margin {
                        core.push(y);
                    }
                }
            }
        }

        if !core.is_empty() {
            core.sort_by(f64::total_cmp);
            return Ok(core[core.len() / 2]);
        }
        if !interior.is_empty() {
            interior.sort_by(f64::total_cmp);
            return Ok(interior[interior.len() / 2]);
        }

        // Tiny / narrow pond fallback: sample perimeter vertices and take the lower quartile
        // (avoiding high bank crests) before falling back to centroid.
        let mut perim: Vec<f64> = self
            .polygon
            .iter()
            .filter_map(|&[x, z]| height_at(x, z).filter(|y| y.is_finite()))
            .collect();
        if !perim.is_empty() {
            perim.sort_by(f64::total_cmp);
            return Ok(perim[perim.len() / 4]);
        }
        let [cx, cz] = crate::geometry::ring_centroid(&self.polygon);
        height_at(cx, cz)
            .filter(|y| y.is_finite())
            .with_context(|| format!("no elevation for inland water {}", self.id))
    }

    pub fn polygon(&self) -> &[[f64; 2]] {
        &self.polygon
    }

    pub fn holes(&self) -> &[Vec<[f64; 2]>] {
        &self.holes
    }

    /// True when `(x, z)` lies inside this water body and outside every island hole.
    #[inline]
    pub fn contains(&self, x: f64, z: f64) -> bool {
        if !bounds_contains(self.bounds, x, z, 0.0) {
            return false;
        }
        if !point_in_ring(&self.polygon, x, z) {
            return false;
        }
        for (hole, hb) in self.holes.iter().zip(&self.hole_bounds) {
            if bounds_contains(*hb, x, z, 0.0) && point_in_ring(hole, x, z) {
                return false;
            }
        }
        true
    }

    /// Exact horizontal distance (world metres) from `(x, z)` to the nearest outer bank or island shore.
    #[inline]
    pub fn edge_distance(&self, x: f64, z: f64) -> f64 {
        self.bvh.min_dist_sq(x, z, f64::INFINITY).sqrt()
    }

    /// Exact horizontal distance if strictly closer than `max_dist_m`, else `None`.
    #[inline]
    pub fn edge_distance_within(&self, x: f64, z: f64, max_dist_m: f64) -> Option<f64> {
        if !bounds_contains(self.bounds, x, z, max_dist_m) {
            return None;
        }
        let lim2 = max_dist_m * max_dist_m;
        let d2 = self.bvh.min_dist_sq(x, z, lim2);
        (d2 < lim2).then(|| d2.sqrt())
    }

    /// Build the watertight, hole-respecting littoral mesh with normalized horizontal
    /// bank distance (`bank_fraction` in `[0, 1]`, matching `park_lakes.rs` / `park_littoral`)
    /// encoded in linear vertex red (`[bank_fraction, 0.0, 0.0]`).
    pub fn littoral_mesh(&self) -> Frozen {
        let gs = eo_data::groundscale::scale();
        let reach = LITTORAL_REACH_M * gs;
        let min_edge = 1.5 * gs;
        let max_boundary_edge = 14.0 * gs;
        let err_tol = 0.35 * gs;
        let shallow_target = 4.5 * gs;
        let littoral_target = 9.0 * gs;
        let deep_target = 64.0 * gs;

        // 1. Seed exact boundary triangulation via earcut (outer ring + all island holes).
        let mut verts: Vec<[f64; 2]> = self.polygon.clone();
        let mut hole_offsets = Vec::with_capacity(self.holes.len());
        for hole in &self.holes {
            hole_offsets.push(verts.len() as u32);
            verts.extend_from_slice(hole);
        }
        let mut raw_idx = Vec::new();
        earcut::Earcut::<f64>::new().earcut(verts.iter().copied(), &hole_offsets, &mut raw_idx);

        let mut tris: Vec<[u32; 3]> = Vec::with_capacity(raw_idx.len() / 3);
        for t in raw_idx.chunks_exact(3) {
            let (a, mut b, mut c) = (t[0], t[1], t[2]);
            let cr = cross2(verts[a as usize], verts[b as usize], verts[c as usize]);
            if cr.abs() <= 1e-9 {
                continue;
            }
            if cr > 0.0 {
                std::mem::swap(&mut b, &mut c);
            }
            tris.push([a, b, c]);
        }
        if tris.is_empty() {
            return Frozen {
                name: self.id.clone(),
                min_y: self.level,
                max_y: self.level,
                ..Default::default()
            };
        }

        // Initial vertices all lie on outer or island shorelines -> bank distance is 0.
        let mut dists = vec![0.0f64; verts.len()];

        // Initial Delaunay conditioning before subdivision avoids skinny earcut fans.
        lawson_flip_interior(&verts, &mut tris, 3);

        // 2. Conforming edge-bisection refinement driven by littoral bank-distance error.
        // The edges are visited in the order the triangle list first meets them (`edges`),
        // not in the count map's iteration order, which differs per map and so per launch:
        // the split vertices are numbered, and at the vertex cap chosen, the same every build.
        let mut edge_counts: HashMap<(u32, u32), u8> = HashMap::new();
        let mut edges: Vec<(u32, u32)> = Vec::new();
        let mut split_mid: HashMap<(u32, u32), u32> = HashMap::new();

        for _ in 0..MAX_REFINE_PASSES {
            if verts.len() >= MAX_BODY_VERTS {
                break;
            }
            edge_counts.clear();
            edges.clear();
            for &[a, b, c] in &tris {
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    let key = (u.min(v), u.max(v));
                    let entry = edge_counts.entry(key).or_insert_with(|| {
                        edges.push(key);
                        0
                    });
                    *entry = entry.saturating_add(1);
                }
            }

            split_mid.clear();
            for &(u, v) in &edges {
                let cnt = edge_counts[&(u, v)];
                if verts.len() >= MAX_BODY_VERTS {
                    break;
                }
                let p = verts[u as usize];
                let q = verts[v as usize];
                let len = (q[0] - p[0]).hypot(q[1] - p[1]);
                if len < min_edge {
                    continue;
                }
                let mid = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
                let (do_split, d_m) = if cnt == 1 {
                    (len > max_boundary_edge, 0.0)
                } else {
                    let du = dists[u as usize];
                    let dv = dists[v as usize];
                    let dm = self.edge_distance(mid[0], mid[1]).min(reach);
                    let err = (dm - 0.5 * (du + dv)).abs();
                    let near_shore = du < reach || dv < reach || dm < reach;
                    let target = if dm < 3.0 * gs {
                        shallow_target
                    } else if near_shore {
                        littoral_target
                    } else {
                        deep_target
                    };
                    (err > err_tol || len > target, dm)
                };
                if do_split {
                    let idx = verts.len() as u32;
                    verts.push(mid);
                    dists.push(d_m);
                    split_mid.insert((u, v), idx);
                }
            }

            if split_mid.is_empty() {
                break;
            }

            let mut next_tris = Vec::with_capacity(tris.len() * 2);
            let mid_of = |u: u32, v: u32| -> Option<u32> {
                split_mid.get(&(u.min(v), u.max(v))).copied()
            };
            for &[a, b, c] in &tris {
                let mab = mid_of(a, b);
                let mbc = mid_of(b, c);
                let mca = mid_of(c, a);
                match (mab, mbc, mca) {
                    (None, None, None) => next_tris.push([a, b, c]),
                    (Some(m), None, None) => {
                        next_tris.push([a, m, c]);
                        next_tris.push([m, b, c]);
                    }
                    (None, Some(m), None) => {
                        next_tris.push([b, m, a]);
                        next_tris.push([m, c, a]);
                    }
                    (None, None, Some(m)) => {
                        next_tris.push([c, m, b]);
                        next_tris.push([m, a, b]);
                    }
                    (Some(m0), Some(m1), None) => {
                        next_tris.push([m0, b, m1]);
                        if dist_sq(verts[a as usize], verts[m1 as usize])
                            <= dist_sq(verts[c as usize], verts[m0 as usize])
                        {
                            next_tris.push([a, m0, m1]);
                            next_tris.push([a, m1, c]);
                        } else {
                            next_tris.push([a, m0, c]);
                            next_tris.push([m0, m1, c]);
                        }
                    }
                    (None, Some(m0), Some(m1)) => {
                        next_tris.push([m0, c, m1]);
                        if dist_sq(verts[b as usize], verts[m1 as usize])
                            <= dist_sq(verts[a as usize], verts[m0 as usize])
                        {
                            next_tris.push([b, m0, m1]);
                            next_tris.push([b, m1, a]);
                        } else {
                            next_tris.push([b, m0, a]);
                            next_tris.push([m0, m1, a]);
                        }
                    }
                    (Some(m1), None, Some(m0)) => {
                        next_tris.push([m0, a, m1]);
                        if dist_sq(verts[c as usize], verts[m1 as usize])
                            <= dist_sq(verts[b as usize], verts[m0 as usize])
                        {
                            next_tris.push([c, m0, m1]);
                            next_tris.push([c, m1, b]);
                        } else {
                            next_tris.push([c, m0, b]);
                            next_tris.push([m0, m1, b]);
                        }
                    }
                    (Some(m0), Some(m1), Some(m2)) => {
                        next_tris.push([a, m0, m2]);
                        next_tris.push([m0, b, m1]);
                        next_tris.push([m2, m1, c]);
                        next_tris.push([m0, m1, m2]);
                    }
                }
            }
            tris = next_tris;
            lawson_flip_interior(&verts, &mut tris, 2);
        }

        // 3. Final centroid check for tiny triangles whose 3 edges all lie on the shoreline
        // (e.g. a 3-vertex pond where no interior edge existed to bisect).
        let mut final_tris = Vec::with_capacity(tris.len());
        for [a, b, c] in tris {
            let (va, vb, vc) = (verts[a as usize], verts[b as usize], verts[c as usize]);
            let area = 0.5 * (-cross2(va, vb, vc));
            let avg_d = (dists[a as usize] + dists[b as usize] + dists[c as usize]) / 3.0;
            if verts.len() < MAX_BODY_VERTS && area > 0.25 && avg_d < reach {
                let g = [(va[0] + vb[0] + vc[0]) / 3.0, (va[1] + vb[1] + vc[1]) / 3.0];
                let dg = self.edge_distance(g[0], g[1]).min(reach);
                if (dg - avg_d).abs() > 0.40 * gs && self.contains(g[0], g[1]) {
                    let m = verts.len() as u32;
                    verts.push(g);
                    dists.push(dg);
                    final_tris.push([a, b, m]);
                    final_tris.push([b, c, m]);
                    final_tris.push([c, a, m]);
                    continue;
                }
            }
            final_tris.push([a, b, c]);
        }
        lawson_flip_interior(&verts, &mut final_tris, 3);

        // 4. Freeze to GPU-ready arrays matching `park_lakes::Littoral::mesh`.
        let mut frozen = Frozen {
            name: self.id.clone(),
            min_y: self.level,
            max_y: self.level,
            positions: Vec::with_capacity(verts.len() * 3),
            normals: Vec::with_capacity(verts.len() * 3),
            colors: Vec::with_capacity(verts.len() * 3),
            indices: Vec::with_capacity(final_tris.len() * 3),
            ..Default::default()
        };
        let y = self.level as f32;
        for (p, d) in verts.iter().zip(&dists) {
            frozen.positions.extend([p[0] as f32, y, p[1] as f32]);
            frozen.normals.extend([0.0, 1.0, 0.0]);
            // Matches `park_lakes.rs`: linear red carries normalized bank distance `[0, 1]`.
            let frac = (*d / reach).clamp(0.0, 1.0) as f32;
            frozen.colors.extend([frac, 0.0, 0.0]);
        }
        for [a, b, c] in final_tris {
            if cross2(verts[a as usize], verts[b as usize], verts[c as usize]) < -1e-9 {
                frozen.indices.extend([a, b, c]);
            }
        }
        frozen
    }

    /// Build a simple earcut flat mesh tagged for `"inland-water"` fallback (matches `park.rs:158-187`).
    pub fn flat_mesh(&self) -> Frozen {
        let mut points = self.polygon.clone();
        let mut holes = Vec::with_capacity(self.holes.len());
        for hole in &self.holes {
            holes.push(points.len() as u32);
            points.extend_from_slice(hole);
        }
        let mut indices = Vec::new();
        earcut::Earcut::<f64>::new().earcut(points.iter().copied(), &holes, &mut indices);
        let positions: Vec<_> = points.iter().map(|&[x, z]| [x, self.level, z]).collect();
        let mut clean = Vec::with_capacity(indices.len());
        for t in indices.chunks_exact(3) {
            let [a, b, c] = [points[t[0] as usize], points[t[1] as usize], points[t[2] as usize]];
            let cr = cross2(a, b, c);
            if cr.abs() <= 1e-9 {
                continue;
            }
            if cr > 0.0 {
                clean.extend([t[0], t[2], t[1]]);
            } else {
                clean.extend(t);
            }
        }
        flat_mesh(&self.id, &positions, &clean, srgb_hex(FLAT_WATER_SRGB))
    }

    /// Emit a landmark [`Structure`] routed through `eo-render`'s shared `"lake-littoral"`
    /// (when `littoral == true`) or `"inland-water"` optical lake shader.
    pub fn surface(&self, littoral: bool) -> Structure {
        if littoral {
            Structure {
                name: STRUCTURE_NAME_LITTORAL.into(),
                cast: false,
                footway: false,
                kit: None,
                material: crate::data::Material {
                    surface: Some("lake-littoral".into()),
                    ..plain_material(0.17, 0.0, "sidewalk")
                },
                mesh: self.littoral_mesh(),
            }
        } else {
            Structure {
                name: STRUCTURE_NAME_FLAT.into(),
                cast: false,
                footway: false,
                kit: None,
                material: crate::data::Material {
                    surface: Some("inland-water".into()),
                    ..plain_material(0.17, 0.0, "sidewalk")
                },
                mesh: self.flat_mesh(),
            }
        }
    }
}

/// Flat 2D spatial index over water body bounding boxes for O(1) cell lookup.
#[derive(Clone, Debug)]
struct SpatialGrid {
    origin_x: f64,
    origin_z: f64,
    cell_m: f64,
    cols: usize,
    rows: usize,
    cells: Vec<Vec<u16>>,
}

impl SpatialGrid {
    fn empty() -> Self {
        Self {
            origin_x: 0.0,
            origin_z: 0.0,
            cell_m: GRID_CELL_M,
            cols: 0,
            rows: 0,
            cells: Vec::new(),
        }
    }

    fn build(bodies: &[WaterBody], bounds: Bounds) -> Self {
        if bodies.is_empty() || !bounds.min_x.is_finite() {
            return Self::empty();
        }
        let cell_m = GRID_CELL_M;
        let origin_x = (bounds.min_x / cell_m).floor() * cell_m;
        let origin_z = (bounds.min_z / cell_m).floor() * cell_m;
        let cols = (((bounds.max_x - origin_x) / cell_m).floor() as usize) + 1;
        let rows = (((bounds.max_z - origin_z) / cell_m).floor() as usize) + 1;
        let mut cells = vec![Vec::new(); cols * rows];
        for (idx, body) in bodies.iter().enumerate() {
            let ix0 = (((body.bounds.min_x - origin_x) / cell_m).floor() as isize).clamp(0, cols as isize - 1) as usize;
            let ix1 = (((body.bounds.max_x - origin_x) / cell_m).floor() as isize).clamp(0, cols as isize - 1) as usize;
            let iz0 = (((body.bounds.min_z - origin_z) / cell_m).floor() as isize).clamp(0, rows as isize - 1) as usize;
            let iz1 = (((body.bounds.max_z - origin_z) / cell_m).floor() as isize).clamp(0, rows as isize - 1) as usize;
            for iz in iz0..=iz1 {
                let row = iz * cols;
                for ix in ix0..=ix1 {
                    cells[row + ix].push(idx as u16);
                }
            }
        }
        Self {
            origin_x,
            origin_z,
            cell_m,
            cols,
            rows,
            cells,
        }
    }

    #[inline]
    fn cell_at(&self, x: f64, z: f64) -> &[u16] {
        if self.cols == 0 || self.rows == 0 {
            return &[];
        }
        let ix = ((x - self.origin_x) / self.cell_m).floor() as isize;
        let iz = ((z - self.origin_z) / self.cell_m).floor() as isize;
        if ix < 0 || iz < 0 || ix >= self.cols as isize || iz >= self.rows as isize {
            return &[];
        }
        &self.cells[iz as usize * self.cols + ix as usize]
    }
}

/// Whole-map San Francisco inland water registry, mesh builder, and O(1)/O(log E) spatial index.
#[derive(Clone, Debug)]
pub struct InlandWater {
    bodies: Vec<WaterBody>,
    bounds: Bounds,
    grid: SpatialGrid,
}

impl InlandWater {
    /// Load mapped SF inland water bodies using an [`ElevationGrid`].
    /// Set `exclude_ggp = true` when Golden Gate Park's own [`crate::park::Park`] module
    /// renders the 29 GGP lakes so meshes never duplicate or z-fight.
    pub fn load(repo: &Path, elevation: &ElevationGrid, exclude_ggp: bool) -> Result<Self> {
        Self::load_with(repo, &|x, z| elevation.sample(x, z), exclude_ggp)
    }

    /// Load mapped SF inland water bodies using any thread-safe ground sampler `height_at`.
    pub fn load_with(
        repo: &Path,
        height_at: &(dyn Fn(f64, f64) -> Option<f64> + Sync),
        exclude_ggp: bool,
    ) -> Result<Self> {
        let (greens, water) = crate::plaza::load_areas(repo)?;
        let ggp = greens.iter().find(|g| g.id == GGP_PARK_ID);
        Self::from_areas(water, ggp, height_at, exclude_ggp)
    }

    /// Build from explicit water polygons and an optional Golden Gate Park footprint.
    pub fn from_areas(
        water: Vec<Area>,
        ggp: Option<&Area>,
        height_at: &(dyn Fn(f64, f64) -> Option<f64> + Sync),
        exclude_ggp: bool,
    ) -> Result<Self> {
        let ggp_bounds = ggp.map(|g| footprint_bounds(&g.polygon));
        let is_in_ggp = |poly: &[[f64; 2]]| -> bool {
            let (Some(g), Some(gb)) = (ggp, ggp_bounds) else {
                return false;
            };
            let b = footprint_bounds(poly);
            let cx = (b.min_x + b.max_x) * 0.5;
            let cz = (b.min_z + b.max_z) * 0.5;
            bounds_contains(gb, cx, cz, 0.0)
                && point_in_ring(&g.polygon, cx, cz)
                && !g.holes.iter().any(|h| point_in_ring(h, cx, cz))
        };

        let mut bodies = Vec::with_capacity(water.len());
        for area in water {
            if area.kind == "beach" || area.polygon.len() < 3 {
                continue;
            }
            let in_ggp = is_in_ggp(&area.polygon);
            if exclude_ggp && in_ggp {
                continue;
            }
            bodies.push(WaterBody::from_area(area, in_ggp, height_at)?);
        }

        let mut bounds = Bounds {
            min_x: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            min_z: f64::INFINITY,
            max_z: f64::NEG_INFINITY,
        };
        for b in &bodies {
            bounds.min_x = bounds.min_x.min(b.bounds.min_x);
            bounds.max_x = bounds.max_x.max(b.bounds.max_x);
            bounds.min_z = bounds.min_z.min(b.bounds.min_z);
            bounds.max_z = bounds.max_z.max(b.bounds.max_z);
        }
        let grid = SpatialGrid::build(&bodies, bounds);
        Ok(Self {
            bodies,
            bounds,
            grid,
        })
    }

    pub fn bodies(&self) -> &[WaterBody] {
        &self.bodies
    }

    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    pub fn bounds(&self) -> Bounds {
        self.bounds
    }

    pub fn by_id(&self, id: &str) -> Option<&WaterBody> {
        self.bodies.iter().find(|b| b.id == id)
    }

    /// Lower hydro-flattened DEM cells cleanly beneath every mapped inland water surface
    /// while preserving all islands and dry land outside the water rings.
    pub fn ground_under_water(&self, x: f64, z: f64, y: f64) -> f64 {
        let candidates = self.grid.cell_at(x, z);
        if candidates.is_empty() {
            return y;
        }
        let mut out = y;
        for &idx in candidates {
            let body = &self.bodies[idx as usize];
            if body.contains(x, z) {
                out = out.min(body.level - WATER_CLEARANCE_M);
            }
        }
        out
    }

    /// Water surface elevation (world metres) if `(x, z)` lies inside any mapped inland water body.
    pub fn lake_level_at(&self, x: f64, z: f64) -> Option<f64> {
        for &idx in self.grid.cell_at(x, z) {
            let body = &self.bodies[idx as usize];
            if body.contains(x, z) {
                return Some(body.level);
            }
        }
        None
    }

    /// Fast O(1) / O(log E) spatial query returning `Some((water_y, bank_sdf_m))` when `(x, z)`
    /// lies inside any mapped inland water body (outside all island holes), where `bank_sdf_m >= 0.0`
    /// is the exact distance in metres to the nearest bank or island shore.
    ///
    /// Returns `None` on dry land and on islands.
    pub fn inland_water_at(&self, x: f64, z: f64) -> Option<(f32, f32)> {
        self.inland_body_at(x, z).map(|(body, distance)| (body.level as f32, distance))
    }

    /// The same spatial query, retaining basin identity for local optical properties.
    pub fn inland_body_at(&self, x: f64, z: f64) -> Option<(&WaterBody, f32)> {
        let mut best: Option<(&WaterBody, f32)> = None;
        for &idx in self.grid.cell_at(x, z) {
            let body = &self.bodies[idx as usize];
            if body.contains(x, z) {
                let d = body.edge_distance(x, z) as f32;
                if best.is_none_or(|(_, bd)| d > bd) {
                    best = Some((body, d));
                }
            }
        }
        best
    }

    /// Signed bank distance query within `max_dist_m` of any mapped inland water body:
    /// returns `Some((water_y, +dist))` inside water and `Some((water_y, -dist))` on nearby
    /// dry banks or islands within `max_dist_m` of a shoreline (ideal for `LiquidBedSource`
    /// solid-bank wave reflection). Returns `None` farther than `max_dist_m` from all water.
    pub fn inland_bank_sdf_at(&self, x: f64, z: f64, max_dist_m: f64) -> Option<(f32, f32)> {
        if let Some(hit) = self.inland_water_at(x, z) {
            return Some(hit);
        }
        if !(max_dist_m > 0.0) || self.bodies.is_empty() || !bounds_contains(self.bounds, x, z, max_dist_m) {
            return None;
        }
        let c = self.grid.cell_m;
        let ix0 = (((x - max_dist_m - self.grid.origin_x) / c).floor() as isize).clamp(0, self.grid.cols as isize - 1) as usize;
        let ix1 = (((x + max_dist_m - self.grid.origin_x) / c).floor() as isize).clamp(0, self.grid.cols as isize - 1) as usize;
        let iz0 = (((z - max_dist_m - self.grid.origin_z) / c).floor() as isize).clamp(0, self.grid.rows as isize - 1) as usize;
        let iz1 = (((z + max_dist_m - self.grid.origin_z) / c).floor() as isize).clamp(0, self.grid.rows as isize - 1) as usize;

        let mut best_dist = max_dist_m;
        let mut best_y: Option<f32> = None;
        for iz in iz0..=iz1 {
            let row = iz * self.grid.cols;
            for ix in ix0..=ix1 {
                for &idx in &self.grid.cells[row + ix] {
                    let body = &self.bodies[idx as usize];
                    if let Some(d) = body.edge_distance_within(x, z, best_dist) {
                        best_dist = d;
                        best_y = Some(body.level as f32);
                    }
                }
            }
        }
        best_y.map(|wy| (wy, -(best_dist as f32)))
    }

    /// True when `(x, z)` lies inside or within `margin_m` of any mapped inland water body.
    pub fn near_water(&self, x: f64, z: f64, margin_m: f64) -> bool {
        self.inland_bank_sdf_at(x, z, margin_m).is_some()
    }

    /// Bounding rectangles `[min_x, min_z, max_x, max_z]` of every mapped inland water body,
    /// used to refine 2 m terrain bank patches (`ParkPatches`) so coarse 8 m DEM triangles
    /// never poke through citywide lakes when `--golden-gate-park` is off.
    pub fn lake_bounds(&self) -> impl Iterator<Item = [f64; 4]> + '_ {
        self.bodies.iter().map(|b| [b.bounds.min_x, b.bounds.min_z, b.bounds.max_x, b.bounds.max_z])
    }

    /// Build littoral water surface structures for every water body in this set,
    /// routed through `eo-render`'s shared `"lake-littoral"` optical lake shader.
    pub fn structures(&self) -> Vec<Structure> {
        self.structures_with(true)
    }

    /// Build water surface structures (`littoral = true` for `"lake-littoral"`,
    /// `littoral = false` for `"inland-water"` fallback).
    pub fn structures_with(&self, littoral: bool) -> Vec<Structure> {
        if self.bodies.len() <= 4 {
            return self.bodies.iter().map(|b| b.surface(littoral)).collect();
        }
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 8);
        let chunk = self.bodies.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            let hs: Vec<_> = self
                .bodies
                .chunks(chunk)
                .map(|part| {
                    s.spawn(move || {
                        part.iter()
                            .map(|b| b.surface(littoral))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            hs.into_iter()
                .flat_map(|h| h.join().expect("inland water mesh thread panicked"))
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square_with_island() -> Area {
        // 80 m x 80 m square lake centered at (0, 0) with a 20 m x 20 m island at center.
        Area {
            id: "test-lake-island".into(),
            kind: "lake".into(),
            ground: String::new(),
            surface: String::new(),
            polygon: vec![[-40.0, -40.0], [40.0, -40.0], [40.0, 40.0], [-40.0, 40.0]],
            holes: vec![vec![[-10.0, -10.0], [-10.0, 10.0], [10.0, 10.0], [10.0, -10.0]]],
        }
    }

    #[test]
    fn synthetic_lake_respects_island_hole_and_littoral_gradient() {
        let iw = InlandWater::from_areas(
            vec![square_with_island()],
            None,
            &|x, z| {
                // Island stands 10 m above water; water basin sits at 12.5 m.
                if x.abs() < 10.0 && z.abs() < 10.0 {
                    Some(22.5)
                } else {
                    Some(12.5)
                }
            },
            false,
        )
        .unwrap();
        assert_eq!(iw.len(), 1);
        let body = &iw.bodies()[0];
        assert!((body.level - 12.5).abs() < 1e-9, "island must not bias water level: {}", body.level);

        // Water point at (25, 0) is 15 m from outer wall (x=40) and 15 m from island (x=10).
        let (wy, sdf) = iw.inland_water_at(25.0, 0.0).expect("open water");
        assert!((wy - 12.5).abs() < 1e-5);
        assert!((sdf - 15.0).abs() < 1e-4, "expected 15 m bank distance, got {sdf}");

        // Point on island must return None and keep island terrain elevation untouched.
        assert!(iw.inland_water_at(0.0, 0.0).is_none());
        assert!(iw.inland_body_at(0.0, 0.0).is_none());
        let (basin, bank) = iw.inland_body_at(25.0, 0.0).unwrap();
        assert_eq!(bank, sdf);
        assert_eq!(basin.water_area_m2, 80.0 * 80.0 - 20.0 * 20.0);
        assert!((iw.ground_under_water(0.0, 0.0, 22.5) - 22.5).abs() < 1e-9);
        assert!((iw.ground_under_water(25.0, 0.0, 12.5) - (12.5 - WATER_CLEARANCE_M)).abs() < 1e-9);

        // Signed bank SDF on island near shore (x = 8.0, 2 m inside island edge at x = 10.0).
        let (wy_bank, signed) = iw.inland_bank_sdf_at(8.0, 0.0, 5.0).expect("near island shore");
        assert!((wy_bank - 12.5).abs() < 1e-5);
        assert!((signed + 2.0).abs() < 1e-4, "expected -2 m inside island, got {signed}");

        // Littoral mesh covers both shore (0.0) and open water (1.0) with upward normals and no island triangles.
        let mesh = body.littoral_mesh();
        assert!(!mesh.is_empty());
        assert!(mesh.positions.chunks_exact(3).all(|p| (p[1] - 12.5).abs() < 1e-5));
        assert!(mesh.colors.chunks_exact(3).any(|c| c[0] == 0.0));
        assert!(mesh.colors.chunks_exact(3).any(|c| c[0] > 0.5));
        for tri in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| {
                let k = i as usize * 3;
                [mesh.positions[k] as f64, mesh.positions[k + 2] as f64]
            });
            assert!(cross2(a, b, c) < 0.0, "upward winding required");
            let gx = (a[0] + b[0] + c[0]) / 3.0;
            let gz = (a[1] + b[1] + c[1]) / 3.0;
            assert!(body.contains(gx, gz), "triangle centroid ({gx}, {gz}) must lie in water, outside island");
        }
    }

    /// The littoral mesh is the same, vertex for vertex and index for index, every time
    /// it is built: the refinement once split edges in a hash map's iteration order, which
    /// differs per map, so each launch numbered (and, at the vertex cap, chose) the split
    /// vertices differently, and every cache keyed on the scene (eo-render's lawn blades)
    /// missed on every run.
    #[test]
    fn littoral_mesh_is_the_same_every_build() {
        let iw = InlandWater::from_areas(vec![square_with_island()], None, &|x, z| Some(if x.abs() < 10.0 && z.abs() < 10.0 { 22.5 } else { 12.5 }), false).unwrap();
        let body = &iw.bodies()[0];
        let first = body.littoral_mesh();
        assert!(first.indices.len() > 3 * 64, "the test lake is refined (got {} triangles)", first.indices.len() / 3);
        for build in 1..8 {
            let again = body.littoral_mesh();
            assert!(again.indices == first.indices, "build {build}: other triangles");
            let bits = |m: &Frozen| m.positions.iter().chain(&m.colors).map(|v| v.to_bits()).collect::<Vec<_>>();
            assert!(bits(&again) == bits(&first), "build {build}: other vertices");
        }
    }
}
