//! Whole-map San Francisco street geometry & `eo-streetscape` invariant auditor.
//!
//! Scans 100% of SF street runs, junctions, and 128 m tiles using the `--play`
//! street flags (`--street-tapers --bikeways --survey-parking --midblock-crossings`,
//! with intentional `--bikeways` raised concrete buffer islands excluded).
//!
//! Usage (from `native/`):
//! ```sh
//! cargo run --release -p eo-street --example street_audit -- [--streetscape] [--sample N] [--json PATH] [--skip-streetscape-tiles]
//! ```

use anyhow::Result;
use eo_data::{City, DataPaths, ElevationGrid, geo::GeoFrame};
use eo_street::{BuildingIndex, Layer, StreetCity, StreetOptions, StreetWorld, Terrain, TileMesh};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// Presented vehicle widths in eo-sim (meters):
// taxi = 1.86, sedan = 2.03, truck = 2.44, bus = 2.59.
const SEDAN_WIDTH_M: f64 = 2.03;
const BUS_WIDTH_M: f64 = 2.59;

#[derive(Clone, Debug, Serialize)]
struct StreetRef {
    entry_idx: usize,
    name: String,
    street_id: String,
    seg_id: String,
    highway: String,
    oneway: bool,
    lanes: i32,
    width_m: f64,
    raw_width_m: f64,
    walks_m: [f64; 2],
    length_m: f64,
    x: f64,
    z: f64,
    lat: f64,
    lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct ClippedNarrowBug {
    street: StreetRef,
    min_drawn_width_m: f64,
    clipped_length_m: f64,
    cant_fit_sedan: bool,
    cant_fit_bus: bool,
    at_x: f64,
    at_z: f64,
    at_lat: f64,
    at_lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct NarrowLaneBug {
    street: StreetRef,
    cause: String,
    min_lane_width_m: f64,
    nominal_lane_width_m: f64,
    cant_fit_sedan: bool,
    cant_fit_bus: bool,
    detail: String,
    at_x: f64,
    at_z: f64,
    at_lat: f64,
    at_lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct TaperLineInSidewalkBug {
    street: StreetRef,
    max_overshoot_m: f64,
    min_half_at_m: f64,
    orig_half_m: f64,
    taper_len_m: f64,
    escaping_tris: usize,
    at_x: f64,
    at_z: f64,
    at_lat: f64,
    at_lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct MiterBuckleBug {
    street: StreetRef,
    affected_carriageway: bool,
    affected_paint: bool,
    affected_sidewalk: bool,
    max_miter: f64,
    buckled_spans: usize,
    worst_reversal_m: f64,
    at_x: f64,
    at_z: f64,
    at_lat: f64,
    at_lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct JunctionBug {
    node_idx: usize,
    node_id: String,
    streets: Vec<String>,
    street_ids: Vec<String>,
    approaches: usize,
    pad_folded_tris: usize,
    pad_total_tris: usize,
    overlapping_mouth_pairs: usize,
    failed_fillets: usize,
    corner_in_road_count: usize,
    x: f64,
    z: f64,
    lat: f64,
    lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct MeshMarkingInSidewalkBug {
    street_name: String,
    street_id: String,
    highway: String,
    entry_idx: Option<usize>,
    other_street_name: Option<String>,
    other_street_id: Option<String>,
    sidewalk_layer: String,
    marking_tris_hit: usize,
    marking_area_m2: f64,
    min_dy_m: f64,
    max_dy_m: f64,
    same_street_taper_likely: bool,
    x: f64,
    z: f64,
    lat: f64,
    lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct MeshSidewalkInLaneBug {
    street: StreetRef,
    intruding_layer: String,
    intruding_other_street: Option<String>,
    min_clear_carriageway_m: f64,
    min_clear_lane_m: f64,
    blocked_probes: usize,
    total_probes: usize,
    cant_fit_sedan: bool,
    cant_fit_bus: bool,
    at_x: f64,
    at_z: f64,
    at_lat: f64,
    at_lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct MeshBuildingInLaneBug {
    street: StreetRef,
    min_clear_carriageway_m: f64,
    min_clear_lane_m: f64,
    blocked_probes: usize,
    cant_fit_sedan: bool,
    at_x: f64,
    at_z: f64,
    at_lat: f64,
    at_lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct MeshSurfaceOverlapBug {
    street: StreetRef,
    other_street: Option<String>,
    other_street_id: Option<String>,
    z_fighting_probes: usize,
    carr_stack_probes: usize,
    sw_stack_probes: usize,
    max_stack_dy_m: f64,
    verge_over_paving_probes: usize,
    ground_poking_probes: usize,
    hole_probes: usize,
    steep_carriageway_m2: f64,
    max_slope: f64,
    at_x: f64,
    at_z: f64,
    at_lat: f64,
    at_lon: f64,
}

#[derive(Clone, Debug, Serialize)]
struct StreetscapeTileCheck {
    tile: (i32, i32),
    sample_street: String,
    corridors_total: usize,
    corridors_suppressed_empty: usize,
    dropped_junctions: usize,
    narrow_lanes: usize,
    markings_outside_carriageway: usize,
    inverted_quads: usize,
    min_effective_lane_m: f64,
    clusters_total: usize,
    junctions_emitted: usize,
    validation_errors: usize,
    overlaps: usize,
    sidewalk_in_lane: usize,
    holes: usize,
    unwelded_seams: usize,
    lane_disconnects: usize,
}

#[derive(Clone, Debug, Serialize)]
struct AuditSummary {
    streetscape_mode: bool,
    sample_step: usize,
    total_entries: usize,
    drawn_entries: usize,
    total_nodes: usize,
    total_tiles: usize,
    ground_scale: f64,
    counts: BTreeMap<String, usize>,
    unique_street_names_with_bugs: usize,
    unique_ways_with_bugs: usize,
}

#[derive(Clone, Debug, Serialize)]
struct AuditReport {
    summary: AuditSummary,
    clipped_narrow: Vec<ClippedNarrowBug>,
    narrow_lanes: Vec<NarrowLaneBug>,
    taper_lines_in_sidewalk: Vec<TaperLineInSidewalkBug>,
    miter_buckles: Vec<MiterBuckleBug>,
    junction_bugs: Vec<JunctionBug>,
    mesh_markings_in_sidewalk: Vec<MeshMarkingInSidewalkBug>,
    mesh_sidewalk_in_lanes: Vec<MeshSidewalkInLaneBug>,
    mesh_buildings_in_lanes: Vec<MeshBuildingInLaneBug>,
    mesh_surface_overlaps: Vec<MeshSurfaceOverlapBug>,
    streetscape_checks: Vec<StreetscapeTileCheck>,
}

fn street_ref(w: &StreetWorld, geo: &GeoFrame, ei: usize, scale: f64) -> StreetRef {
    let e = &w.plan.entries[ei];
    let seg = &w.city.segments[e.road];
    let mid = e.frame(e.length * 0.5, false);
    let (lat, lon) = geo.lat_lon(mid.x, mid.z);
    StreetRef {
        entry_idx: ei,
        name: if seg.street_name.is_empty() {
            seg.street_id.clone().unwrap_or_else(|| seg.id.clone())
        } else {
            seg.street_name.clone()
        },
        street_id: seg.street_id.clone().unwrap_or_else(|| seg.id.clone()),
        seg_id: seg.id.clone(),
        highway: e.highway.clone(),
        oneway: e.oneway,
        lanes: e.lanes,
        width_m: e.half * 2.0,
        raw_width_m: (e.half * 2.0) / scale,
        walks_m: e.walks,
        length_m: e.length,
        x: mid.x,
        z: mid.z,
        lat,
        lon,
    }
}

struct SpatialEntryIndex {
    cell: f64,
    buckets: HashMap<(i32, i32), Vec<usize>>,
}

impl SpatialEntryIndex {
    fn build(w: &StreetWorld) -> Self {
        let cell = 32.0;
        let mut buckets: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (ei, e) in w.plan.entries.iter().enumerate() {
            if e.structure_leg.is_some() || e.points.len() < 2 {
                continue;
            }
            let r = e.half + e.walks[0].max(e.walks[1]) + 4.0;
            let (mut x0, mut x1, mut z0, mut z1) =
                (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for p in &e.points {
                x0 = x0.min(p[0]);
                x1 = x1.max(p[0]);
                z0 = z0.min(p[1]);
                z1 = z1.max(p[1]);
            }
            for gz in ((z0 - r) / cell).floor() as i32..=((z1 + r) / cell).floor() as i32 {
                for gx in ((x0 - r) / cell).floor() as i32..=((x1 + r) / cell).floor() as i32 {
                    buckets.entry((gx, gz)).or_default().push(ei);
                }
            }
        }
        Self { cell, buckets }
    }

    fn nearest_entries(&self, w: &StreetWorld, x: f64, z: f64, exclude: Option<usize>) -> Vec<(usize, f64, f64)> {
        let key = ((x / self.cell).floor() as i32, (z / self.cell).floor() as i32);
        let Some(cands) = self.buckets.get(&key) else {
            return vec![];
        };
        let mut best: Vec<(usize, f64, f64)> = vec![];
        for &ei in cands {
            if Some(ei) == exclude {
                continue;
            }
            let e = &w.plan.entries[ei];
            let mut min_d = f64::INFINITY;
            let mut best_s = 0.0;
            for (idx, seg) in e.points.windows(2).enumerate() {
                let (dx, dz) = (seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]);
                let l2 = dx * dx + dz * dz;
                let t = if l2 > 1e-9 {
                    (((x - seg[0][0]) * dx + (z - seg[0][1]) * dz) / l2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let d = (x - (seg[0][0] + dx * t)).hypot(z - (seg[0][1] + dz * t));
                if d < min_d {
                    min_d = d;
                    best_s = e.cum[idx] + t * l2.sqrt();
                }
            }
            let h_drawn = w.half_at(ei, best_s);
            let reach = e.half + e.walks[0].max(e.walks[1]) + 6.0;
            if min_d <= reach {
                best.push((ei, min_d, min_d - h_drawn));
            }
        }
        best.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        best
    }

    /// Project `(x, z)` onto entry `ei` -> `(station_s, abs_lateral_u)`.
    fn project_onto(w: &StreetWorld, ei: usize, x: f64, z: f64) -> Option<(f64, f64)> {
        let e = &w.plan.entries[ei];
        let mut best: Option<(f64, f64)> = None;
        for (idx, seg) in e.points.windows(2).enumerate() {
            let (dx, dz) = (seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]);
            let l2 = dx * dx + dz * dz;
            if l2 < 1e-9 {
                continue;
            }
            let raw_t = ((x - seg[0][0]) * dx + (z - seg[0][1]) * dz) / l2;
            let t = raw_t.clamp(0.0, 1.0);
            let d = (x - (seg[0][0] + dx * t)).hypot(z - (seg[0][1] + dz * t));
            let s = e.cum[idx] + t * l2.sqrt();
            if best.is_none_or(|b| d < b.1) {
                best = Some((s, d));
            }
        }
        best
    }

    fn in_any_bikeway_island(&self, w: &StreetWorld, x: f64, z: f64) -> bool {
        let key = ((x / self.cell).floor() as i32, (z / self.cell).floor() as i32);
        let Some(cands) = self.buckets.get(&key) else {
            return false;
        };
        for &ei in cands {
            if !w.bikeway(ei).is_some_and(|st| st.island) {
                continue;
            }
            let e = &w.plan.entries[ei];
            for (idx, seg) in e.points.windows(2).enumerate() {
                let (dx, dz) = (seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]);
                let l2 = dx * dx + dz * dz;
                if l2 < 1e-9 {
                    continue;
                }
                let t = ((x - seg[0][0]) * dx + (z - seg[0][1]) * dz) / l2;
                if !(-0.05..=1.05).contains(&t) {
                    continue;
                }
                let len = l2.sqrt();
                let s = (e.cum[idx] + t.clamp(0.0, 1.0) * len).clamp(0.0, e.length);
                let delta = (e.half - w.half_at(ei, s)).max(0.0);
                let u = ((x - seg[0][0]) * (-dz / len)) + ((z - seg[0][1]) * (dx / len));
                for l in &w.lines[ei] {
                    if l.role == "cycle-buffer" {
                        let lu = if delta > 1e-4 { l.u - l.u.signum() * delta } else { l.u };
                        if (u - lu).abs() <= l.width * 0.5 + 0.25 {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }
}

struct TriGrid {
    origin: [f64; 2],
    cell: f64,
    nx: usize,
    nz: usize,
    tris: Vec<([f32; 9], Layer, f32)>,
    grid: Vec<Vec<u32>>,
}

impl TriGrid {
    fn from_mesh(m: &TileMesh, key: (i32, i32)) -> Self {
        let cell = 4.0;
        let pad = 32.0;
        let ox = key.0 as f64 * 128.0 - pad;
        let oz = key.1 as f64 * 128.0 - pad;
        let span = 128.0 + 2.0 * pad;
        let n = (span / cell).ceil() as usize;
        let mut tris = Vec::with_capacity(m.triangles());
        let mut grid = vec![Vec::new(); n * n];
        for t in 0..m.triangles() {
            let layer = m.layers[t];
            if layer == Layer::CurbFace || layer == Layer::Ground {
                continue;
            }
            let a = m.positions[m.indices[3 * t] as usize];
            let b = m.positions[m.indices[3 * t + 1] as usize];
            let c = m.positions[m.indices[3 * t + 2] as usize];
            let ux = (b[0] - a[0]) as f64;
            let uy = (b[1] - a[1]) as f64;
            let uz = (b[2] - a[2]) as f64;
            let vx = (c[0] - a[0]) as f64;
            let vy = (c[1] - a[1]) as f64;
            let vz = (c[2] - a[2]) as f64;
            let nx_v = uy * vz - uz * vy;
            let ny_v = uz * vx - ux * vz;
            let nz_v = ux * vy - uy * vx;
            let slope = ((nx_v * nx_v + nz_v * nz_v).sqrt() / ny_v.abs().max(1e-6)) as f32;
            let idx = tris.len() as u32;
            tris.push(([a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]], layer, slope));
            let min_x = a[0].min(b[0]).min(c[0]) as f64;
            let max_x = a[0].max(b[0]).max(c[0]) as f64;
            let min_z = a[2].min(b[2]).min(c[2]) as f64;
            let max_z = a[2].max(b[2]).max(c[2]) as f64;
            let gx0 = (((min_x - ox) / cell).floor() as isize).clamp(0, n as isize - 1) as usize;
            let gx1 = (((max_x - ox) / cell).floor() as isize).clamp(0, n as isize - 1) as usize;
            let gz0 = (((min_z - oz) / cell).floor() as isize).clamp(0, n as isize - 1) as usize;
            let gz1 = (((max_z - oz) / cell).floor() as isize).clamp(0, n as isize - 1) as usize;
            for gz in gz0..=gz1 {
                for gx in gx0..=gx1 {
                    grid[gz * n + gx].push(idx);
                }
            }
        }
        Self { origin: [ox, oz], cell, nx: n, nz: n, tris, grid }
    }

    #[inline]
    fn query_point(&self, x: f64, z: f64, margin: f64, out: &mut Vec<(Layer, f64, f32)>) {
        let gx = ((x - self.origin[0]) / self.cell).floor() as isize;
        let gz = ((z - self.origin[1]) / self.cell).floor() as isize;
        if gx < 0 || gz < 0 || gx >= self.nx as isize || gz >= self.nz as isize {
            return;
        }
        for &id in &self.grid[gz as usize * self.nx + gx as usize] {
            let (p, layer, slope) = self.tris[id as usize];
            let (ax, az, bx, bz, cx, cz) =
                (p[0] as f64, p[2] as f64, p[3] as f64, p[5] as f64, p[6] as f64, p[8] as f64);
            let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
            if det.abs() < 1e-12 {
                continue;
            }
            let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
            let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
            let wc = 1.0 - wa - wb;
            if wa >= margin && wb >= margin && wc >= margin {
                let y = wa * p[1] as f64 + wb * p[4] as f64 + wc * p[7] as f64;
                out.push((layer, y, slope));
            }
        }
    }
}

fn layer_name(l: Layer) -> &'static str {
    match l {
        Layer::Carriageway => "Carriageway",
        Layer::CurbFace => "CurbFace",
        Layer::CurbTop => "CurbTop",
        Layer::Sidewalk => "Sidewalk",
        Layer::Ramp => "Ramp",
        Layer::Verge => "Verge",
        Layer::Marking => "Marking",
        Layer::Ground => "Ground",
    }
}

fn seg_intersect_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let cross = |o: [f64; 2], u: [f64; 2], v: [f64; 2]| {
        (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    };
    let d1 = cross(a, b, c);
    let d2 = cross(a, b, d);
    let d3 = cross(c, d, a);
    let d4 = cross(c, d, b);
    ((d1 > 1e-6 && d2 < -1e-6) || (d1 < -1e-6 && d2 > 1e-6))
        && ((d3 > 1e-6 && d4 < -1e-6) || (d3 < -1e-6 && d4 > 1e-6))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut streetscape_mode = false;
    let mut sample_step: usize = 1;
    let mut json_out: Option<String> = None;
    let mut skip_streetscape_tiles = false;
    let mut check_walk_holes = false;
    let mut probes: Vec<(String, f64, f64)> = Vec::new();
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--streetscape" => streetscape_mode = true,
            "--skip-streetscape-tiles" => skip_streetscape_tiles = true,
            "--walk-holes" => check_walk_holes = true,
            "--probe" => {
                idx += 1;
                if let Some(spec) = args.get(idx) {
                    let parts: Vec<&str> = spec.split(':').collect();
                    if parts.len() == 3 {
                        if let (Ok(x), Ok(z)) = (parts[1].parse::<f64>(), parts[2].parse::<f64>()) {
                            probes.push((parts[0].to_string(), x, z));
                        }
                    }
                }
            }
            "--sample" => {
                idx += 1;
                sample_step = args.get(idx).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
            }
            "--json" => {
                idx += 1;
                json_out = args.get(idx).cloned();
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
        idx += 1;
    }

    let t_start = Instant::now();
    eo_street::options::set_tapers(true);
    eo_street::options::set_bikeways(true);
    eo_street::options::set_survey_parking(true);
    eo_street::options::set_midblock(true);
    eo_street::options::set_streetscape(streetscape_mode);

    let paths = DataPaths::discover()?;
    let city = City::load(&paths)?;
    let geo = GeoFrame::of_city(&city.meta);
    let scale = eo_data::groundscale::scale();
    let grid = Arc::new(ElevationGrid::load(&paths)?);
    let o = StreetOptions::load()?;
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city
        .buildings
        .iter()
        .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
        .collect();
    let sc = StreetCity::load()?;
    let w = StreetWorld::build(
        o,
        sc,
        Terrain { grid: grid.clone(), carpet_lift: lift },
        BuildingIndex::new(rings),
    );
    eprintln!(
        "Built StreetWorld (streetscape={streetscape_mode}, {:.1}s): {} entries, {} nodes, {} tiles",
        t_start.elapsed().as_secs_f64(),
        w.plan.entries.len(),
        w.plan.nodes.len(),
        w.tiles.len()
    );

    if check_walk_holes {
        let mut keys = w.tile_keys();
        keys.sort_unstable();
        let step = sample_step.max(1);
        let (mut wp, mut wh, mut fights) = (0usize, 0usize, 0usize);
        let mut by_hw: BTreeMap<String, usize> = BTreeMap::new();
        for k in keys.into_iter().step_by(step) {
            let _ = w.cached_mesh(k);
            let refs = w.tiles[&k].clone();
            for (ei, i) in refs.spans {
                let (ei, i) = (ei as usize, i as usize);
                let e = &w.plan.entries[ei];
                let g = &w.geoms[ei];
                let s = (g.stations[i].s + g.stations[i + 1].s) / 2.0;
                if s < e.s0() + 1.0 || s > e.s1() - 1.0 || e.in_yield_span(s) {
                    continue;
                }
                let f = e.frame(s, false);
                for kk in -3..=3 {
                    let p = f.at(e.half * 0.9 * kk as f64 / 3.0);
                    let mut hs = w.paved_heights(p[0], p[1]);
                    hs.sort_by(|x, y| x.partial_cmp(y).unwrap());
                    if hs.windows(2).any(|q| q[1] - q[0] > 0.0005 && q[1] - q[0] < 0.008) {
                        if fights < 8 {
                            println!("FIGHT at {:?} tile={:?}: {:?}", p, k, w.paved_layers(p[0], p[1]));
                        }
                        fights += 1;
                    }
                }
                for (kk, side) in [(0usize, 1.0f64), (1, -1.0)] {
                    let walk = e.walks[kk];
                    if walk < w.o.min_sidewalk_width || e.walk_yield_spans[kk].iter().any(|sp| s >= sp[0] && s <= sp[1]) {
                        continue;
                    }
                    let p = f.at(side * (e.half + walk * 0.5));
                    wp += 1;
                    if w.paved_heights(p[0], p[1]).is_empty() {
                        wh += 1;
                        let seg = &w.city.segments[e.road];
                        *by_hw.entry(seg.highway.clone()).or_default() += 1;
                        if wh <= 20 {
                            println!(
                                "WALK_HOLE #{wh}: tile={:?} '{}' hw={} half={:.1} walk={:.1} p=({:.1},{:.1})",
                                k, seg.street_name, seg.highway, e.half, walk, p[0], p[1]
                            );
                        }
                    }
                }
            }
        }
        println!("SUMMARY (step={step}): walk_holes={wh}/{wp} ({:.3}%), fights={fights}, by_hw={by_hw:?}",
            100.0 * wh as f64 / wp.max(1) as f64);
        return Ok(());
    }

    if !probes.is_empty() {
        for (pname, px, pz) in &probes {
            let (px, pz) = (*px, *pz);
            let tk = eo_street::tile_key(px, pz);
            println!("\n==================== PROBE {pname} ({px:.1}, {pz:.1}) tile={tk:?} ====================");
            println!("  tile rect: x=[{:.1}..{:.1}] z=[{:.1}..{:.1}] ground={:.2} carpet={:.2} paved_at={:?} layer={:?}",
                tk.0 as f64 * 128.0, (tk.0 + 1) as f64 * 128.0,
                tk.1 as f64 * 128.0, (tk.1 + 1) as f64 * 128.0,
                w.ground(px, pz), w.carpet_y(px, pz), w.paved_at(px, pz), w.paved_layer_at(px, pz));
            let go = w.ground_overlay(tk);
            let mut go_hits = Vec::new();
            for (ti, &l) in go.layers.iter().enumerate() {
                let a = go.positions[go.indices[3*ti] as usize];
                let b = go.positions[go.indices[3*ti+1] as usize];
                let c = go.positions[go.indices[3*ti+2] as usize];
                let det = (b[2]-c[2])*(a[0]-c[0]) + (c[0]-b[0])*(a[2]-c[2]);
                if det.abs() < 1e-9 { continue; }
                let w0 = ((b[2]-c[2])*(px as f32 - c[0]) + (c[0]-b[0])*(pz as f32 - c[2])) / det;
                let w1 = ((c[2]-a[2])*(px as f32 - c[0]) + (a[0]-c[0])*(pz as f32 - c[2])) / det;
                let w2 = 1.0 - w0 - w1;
                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    go_hits.push((l, w0*a[1] + w1*b[1] + w2*c[1]));
                }
            }
            if !go_hits.is_empty() {
                println!("  GROUND_OVERLAY hits: {:?} (plaza_y={:.2})", go_hits, w.ground(px, pz) + w.o.footway_lift);
            }
            if let Some(sw) = w.streetscape_tile(tk) {
                println!("  StreetscapeWorld: corridors={} clusters={} junctions={} blocks={} ext_strips={} walls={} markings={}",
                    sw.network.corridors.len(), sw.network.clusters.len(),
                    sw.junctions.junctions.len(), sw.blocks.blocks.len(),
                    sw.blocks.exterior_strips.len(), sw.heights.retaining_walls.len(),
                    sw.contract.markings.len());
                for (ci, c) in sw.network.corridors.iter().enumerate() {
                    let bb = eo_streetscape::geom2d::bbox(&c.points);
                    if px >= bb.0[0] - 35.0 && px <= bb.1[0] + 35.0 && pz >= bb.0[1] - 35.0 && pz <= bb.1[1] + 35.0 {
                        let sec = &sw.sections[ci];
                        let tc = &sw.junctions.trimmed_corridors[ci];
                        let p0 = c.points[0];
                        let p1 = *c.points.last().unwrap();
                        let prof = &sw.heights.profiles[ci];
                        let y0 = prof.datums_y.first().copied().unwrap_or(0.0);
                        let y1 = prof.datums_y.last().copied().unwrap_or(0.0);
                        let strips: Vec<String> = sec.strips.iter().map(|s| format!("{:?}({:.1})", s.kind, s.u_hi - s.u_lo)).collect();
                        println!("    CORR[{ci}] '{}' hw={} lvl={} {:?} oneway={:?} half=({:.1},{:.1}) walk=({:.1},{:.1}) trim=({:.1},{:.1}) p0=({:.1},{:.1}) p1=({:.1},{:.1}) y=({:.2},{:.2}) strips=[{}]",
                            c.name, c.highway, c.level_id, c.level_kind, c.oneway,
                            sec.carriage_left_m, sec.carriage_right_m,
                            sec.walk_left_m, sec.walk_right_m, tc.trim_start_m, tc.trim_end_m,
                            p0[0], p0[1], p1[0], p1[1], y0, y1, strips.join(","));
                    }
                }
                for (ji, j) in sw.junctions.junctions.iter().enumerate() {
                    let bb = eo_streetscape::geom2d::bbox(&j.polygon);
                    if px >= bb.0[0] - 35.0 && px <= bb.1[0] + 35.0 && pz >= bb.0[1] - 35.0 && pz <= bb.1[1] + 35.0 {
                        println!("    JUNC[{ji}] cluster={} lvl={} legs={} fillets={} poly_v={} holes={} bbox=({:.1}..{:.1},{:.1}..{:.1})",
                            j.cluster_id, j.level_id, j.leg_mouths.len(), j.corner_fillets.len(),
                            j.polygon.len(), j.holes.len(), bb.0[0], bb.1[0], bb.0[1], bb.1[1]);
                    }
                }
                for (bi, b) in sw.blocks.blocks.iter().enumerate() {
                    let bb = eo_streetscape::geom2d::bbox(&b.kerb_loop);
                    if px >= bb.0[0] - 25.0 && px <= bb.1[0] + 25.0 && pz >= bb.0[1] - 25.0 && pz <= bb.1[1] + 25.0 {
                        println!("    BLOCK[{bi}] area={:.1} solid={} sw_inner={} bbox=({:.1}..{:.1},{:.1}..{:.1})",
                            b.area_m2, b.solid_pedestrian_island, b.sidewalk_inner_loop.is_some(),
                            bb.0[0], bb.1[0], bb.0[1], bb.1[1]);
                    }
                }
                for (ei, ext) in sw.blocks.exterior_strips.iter().enumerate() {
                    let bb = eo_streetscape::geom2d::bbox(&ext.polygon);
                    if px >= bb.0[0] - 25.0 && px <= bb.1[0] + 25.0 && pz >= bb.0[1] - 25.0 && pz <= bb.1[1] + 25.0 {
                        println!("    EXT[{ei}] corr={} side={} kind={:?} area={:.1} bbox=({:.1}..{:.1},{:.1}..{:.1})",
                            ext.corridor_idx, ext.side, ext.kind, eo_streetscape::geom2d::polygon_area(&ext.polygon),
                            bb.0[0], bb.1[0], bb.0[1], bb.1[1]);
                    }
                }
                for (wi, rw) in sw.heights.retaining_walls.iter().enumerate() {
                    if (rw.a_top[0] - px).hypot(rw.a_top[2] - pz) < 35.0 {
                        println!("    WALL[{wi}] corr={} side={} a_top=({:.1},{:.2},{:.1}) b_top=({:.1},{:.2},{:.1}) drop={:.2}m",
                            rw.corridor_idx, rw.side, rw.a_top[0], rw.a_top[1], rw.a_top[2],
                            rw.b_top[0], rw.b_top[1], rw.b_top[2], rw.a_top[1] - rw.a_bot[1]);
                    }
                }
            }
            let mesh = w.tile_mesh(tk);
            let mut layer_counts: BTreeMap<String, usize> = BTreeMap::new();
            for &l in &mesh.layers {
                *layer_counts.entry(format!("{l:?}")).or_default() += 1;
            }
            println!("  TileMesh tris={} layers={:?}", mesh.layers.len(), layer_counts);
        }
        return Ok(());
    }

    let entry_index = SpatialEntryIndex::build(&w);

    // =========================================================================
    // PASS 1: Per-entry geometry, lane width, seam clip, and miter audit
    // =========================================================================
    let mut clipped_narrow: Vec<ClippedNarrowBug> = vec![];
    let mut narrow_lanes: Vec<NarrowLaneBug> = vec![];
    let mut miter_buckles: Vec<MiterBuckleBug> = vec![];
    let mut drawn_entries = 0usize;

    for (ei, e) in w.plan.entries.iter().enumerate() {
        if e.structure_leg.is_some() {
            continue;
        }
        let g = &w.geoms[ei];
        if g.stations.len() < 2 || !g.keep.iter().any(|&k| k) {
            continue;
        }
        drawn_entries += 1;
        let seg = &w.city.segments[e.road];
        let lines = &w.lines[ei];

        // (1a) Clipped carriageway width via seams.rs
        if !g.lo.is_empty() {
            let mut min_w = f64::INFINITY;
            let mut clipped_len = 0.0;
            let mut worst_pt = [0.0, 0.0];
            for i in 0..g.keep.len() {
                if !g.keep[i] {
                    continue;
                }
                let a = g.stations[i];
                let b = g.stations[i + 1];
                let (ha, hb) = (w.half_at(ei, a.s), w.half_at(ei, b.s));
                let ((la, ua), (lb, ub)) = (g.clip(i, e.half), g.clip(i + 1, e.half));
                let wa = (ua.min(ha) - la.max(-ha)).max(0.0);
                let wb = (ub.min(hb) - lb.max(-hb)).max(0.0);
                let w_mid = 0.5 * (wa + wb);
                if w_mid > 0.05 && w_mid < BUS_WIDTH_M {
                    clipped_len += b.s - a.s;
                    if w_mid < min_w {
                        min_w = w_mid;
                        worst_pt = a.at(0.5 * (la + ua));
                    }
                }
            }
            if min_w < BUS_WIDTH_M && clipped_len > 0.5 {
                let (lat, lon) = geo.lat_lon(worst_pt[0], worst_pt[1]);
                clipped_narrow.push(ClippedNarrowBug {
                    street: street_ref(&w, &geo, ei, scale),
                    min_drawn_width_m: min_w,
                    clipped_length_m: clipped_len,
                    cant_fit_sedan: min_w < SEDAN_WIDTH_M,
                    cant_fit_bus: min_w < BUS_WIDTH_M,
                    at_x: worst_pt[0],
                    at_z: worst_pt[1],
                    at_lat: lat,
                    at_lon: lon,
                });
            }
        }

        // (1b) Motor lane clear widths against seams clip & taper
        let motor_lanes: Vec<(f64, f64, &str)> = seg
            .lane_layout
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter(|l| l.motor || l.role == "shared-bidirectional" || l.role == "center-turn")
            .map(|l| (-l.lateral, l.width, l.role.as_str()))
            .collect();

        let mut worst_lane_bug: Option<(f64, f64, String, String, [f64; 2])> = None;
        for i in 0..g.keep.len() {
            if !g.keep[i] {
                continue;
            }
            let a = g.stations[i];
            let b = g.stations[i + 1];
            let smid = 0.5 * (a.s + b.s);
            let h_mid = w.half_at(ei, smid);
            let ((la, ua), (lb, ub)) = (g.clip(i, e.half), g.clip(i + 1, e.half));
            let c_lo = (0.5 * (la + lb)).max(-h_mid);
            let c_hi = (0.5 * (ua + ub)).min(h_mid);
            if c_hi - c_lo <= 0.05 {
                continue;
            }
            for &(lu, lw, role) in &motor_lanes {
                let eff_lo = (lu - lw * 0.5).max(c_lo);
                let eff_hi = (lu + lw * 0.5).min(c_hi);
                let eff_w = (eff_hi - eff_lo).max(0.0);
                if eff_w > 0.10 && eff_w < BUS_WIDTH_M {
                    let is_tapered = (h_mid - e.half).abs() > 0.05;
                    let is_seamed = !g.lo.is_empty()
                        && (0.5 * (la + lb) > -e.half + 0.05 || 0.5 * (ua + ub) < e.half - 0.05);
                    let cause = match (is_tapered, is_seamed) {
                        (true, true) => "taper_and_seam_pinch",
                        (true, false) => "taper_pinches_lane",
                        (false, true) => "seam_clip_pinches_lane",
                        (false, false) => "narrow_section_lane",
                    };
                    let pt = e.frame(smid, false).at(0.5 * (eff_lo + eff_hi));
                    if worst_lane_bug.as_ref().is_none_or(|cur| eff_w < cur.0) {
                        worst_lane_bug = Some((
                            eff_w,
                            lw,
                            cause.to_string(),
                            format!(
                                "role={role} nominal_u={lu:.2} nominal_w={lw:.2} drawn_band=[{c_lo:.2},{c_hi:.2}] half_at={h_mid:.2} orig_half={:.2}",
                                e.half
                            ),
                            pt,
                        ));
                    }
                }
            }
        }
        if let Some((min_w, nom_w, cause, detail, pt)) = worst_lane_bug {
            let (lat, lon) = geo.lat_lon(pt[0], pt[1]);
            narrow_lanes.push(NarrowLaneBug {
                street: street_ref(&w, &geo, ei, scale),
                cause,
                min_lane_width_m: min_w,
                nominal_lane_width_m: nom_w,
                cant_fit_sedan: min_w < SEDAN_WIDTH_M,
                cant_fit_bus: min_w < BUS_WIDTH_M,
                detail,
                at_x: pt[0],
                at_z: pt[1],
                at_lat: lat,
                at_lon: lon,
            });
        }

        // (2a) Miter-folded / self-intersecting / buckled ribbon spans
        let mut buckled_spans = 0usize;
        let mut aff_carr = false;
        let mut aff_paint = false;
        let mut aff_walk = false;
        let mut max_miter = 1.0f64;
        let mut worst_rev = 0.0f64;
        let mut worst_pt = [0.0, 0.0];
        for i in 0..g.keep.len() {
            if !g.keep[i] {
                continue;
            }
            let a = g.stations[i];
            let b = g.stations[i + 1];
            let dx = b.x - a.x;
            let dz = b.z - a.z;
            let span_len = dx.hypot(dz);
            if span_len < 1e-4 {
                continue;
            }
            let (tx, tz) = (dx / span_len, dz / span_len);
            let m_here = a.miter.max(b.miter);
            let mut span_buckled = false;

            let check_u = |ua: f64, ub: f64| -> f64 {
                let pa = a.at(ua);
                let pb = b.at(ub);
                let proj = (pb[0] - pa[0]) * tx + (pb[1] - pa[1]) * tz;
                if proj < -0.02 { -proj } else { 0.0 }
            };

            let (ha, hb) = (w.half_at(ei, a.s), w.half_at(ei, b.s));
            let ((cla, cha), (clb, chb)) = (g.clip(i, e.half), g.clip(i + 1, e.half));
            let (la, ua) = (cla.clamp(-ha, ha), cha.clamp(-ha, ha));
            let (lb, ub) = (clb.clamp(-hb, hb), chb.clamp(-hb, hb));
            for &(u0, u1) in &[(la, lb), (ua, ub)] {
                let rev = check_u(u0, u1);
                if rev > 0.0 {
                    aff_carr = true;
                    span_buckled = true;
                    if rev > worst_rev {
                        worst_rev = rev;
                        worst_pt = a.at(u0);
                    }
                }
            }
            for l in lines {
                if l.paint == eo_street::paint::Paint::None {
                    continue;
                }
                let rev = check_u(l.u, l.u);
                if rev > 0.0 {
                    aff_paint = true;
                    span_buckled = true;
                    if rev > worst_rev {
                        worst_rev = rev;
                        worst_pt = a.at(l.u);
                    }
                }
            }
            for (k, side) in [(0usize, 1.0f64), (1, -1.0)] {
                let walk = e.walks[k];
                if walk < w.o.min_sidewalk_width || g.side_clipped(i, k, e.half) {
                    continue;
                }
                let wwa = g.walk_at(k, i, walk);
                let wwb = g.walk_at(k, i + 1, walk);
                let rev = check_u(side * (e.half + wwa), side * (e.half + wwb));
                if rev > 0.0 {
                    aff_walk = true;
                    span_buckled = true;
                    if rev > worst_rev {
                        worst_rev = rev;
                        worst_pt = a.at(side * (e.half + wwa));
                    }
                }
            }
            if span_buckled {
                buckled_spans += 1;
                max_miter = max_miter.max(m_here);
            }
        }
        if buckled_spans > 0 {
            let (lat, lon) = geo.lat_lon(worst_pt[0], worst_pt[1]);
            miter_buckles.push(MiterBuckleBug {
                street: street_ref(&w, &geo, ei, scale),
                affected_carriageway: aff_carr,
                affected_paint: aff_paint,
                affected_sidewalk: aff_walk,
                max_miter,
                buckled_spans,
                worst_reversal_m: worst_rev,
                at_x: worst_pt[0],
                at_z: worst_pt[1],
                at_lat: lat,
                at_lon: lon,
            });
        }
    }

    // =========================================================================
    // PASS 2: Per-junction audit
    // =========================================================================
    let mut junction_bugs: Vec<JunctionBug> = vec![];
    for (ni, node) in w.plan.nodes.iter().enumerate() {
        if node.approaches.len() < 3 {
            continue;
        }
        let (folded, total) = w.pad_folds(ni);
        let failed_fillets = node.corners.iter().filter(|c| c.is_none()).count();
        let mouths: Vec<([f64; 2], [f64; 2])> = node
            .approaches
            .iter()
            .map(|app| {
                let f = eo_street::plan::approach_end_frame(&w.plan.entries, app);
                let s = if app.at_start { 1.0 } else { -1.0 };
                (f.at(-s * app.half), f.at(s * app.half))
            })
            .collect();
        let mut overlapping_mouths = 0usize;
        for i in 0..mouths.len() {
            for j in (i + 1)..mouths.len() {
                if seg_intersect_2d(mouths[i].0, mouths[i].1, mouths[j].0, mouths[j].1) {
                    overlapping_mouths += 1;
                }
            }
        }
        let mut corner_in_road = 0usize;
        for path in &node.paths {
            for st in &path.stations {
                if st.walk < w.o.min_sidewalk_width {
                    continue;
                }
                let wp = [
                    st.x + st.out[0] * st.walk * 0.6 * st.scale,
                    st.z + st.out[1] * st.walk * 0.6 * st.scale,
                ];
                let own_a = node.approaches[path.a].entry;
                let own_b = node.approaches[path.b].entry;
                for app in &node.approaches {
                    if app.entry == own_a || app.entry == own_b {
                        continue;
                    }
                    let e = &w.plan.entries[app.entry];
                    let mut min_d = f64::INFINITY;
                    for seg in e.points.windows(2) {
                        let (dx, dz) = (seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]);
                        let l2 = dx * dx + dz * dz;
                        let t = if l2 > 1e-9 {
                            (((wp[0] - seg[0][0]) * dx + (wp[1] - seg[0][1]) * dz) / l2).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        min_d = min_d.min((wp[0] - (seg[0][0] + dx * t)).hypot(wp[1] - (seg[0][1] + dz * t)));
                    }
                    if min_d < e.half - 0.3 {
                        corner_in_road += 1;
                        break;
                    }
                }
            }
        }

        if folded > 0 || overlapping_mouths > 0 || corner_in_road > 0 {
            let mut names: Vec<String> = node
                .approaches
                .iter()
                .map(|a| {
                    let seg = &w.city.segments[w.plan.entries[a.entry].road];
                    if seg.street_name.is_empty() {
                        seg.street_id.clone().unwrap_or_else(|| seg.id.clone())
                    } else {
                        seg.street_name.clone()
                    }
                })
                .collect();
            names.sort();
            names.dedup();
            let mut sids: Vec<String> = node
                .approaches
                .iter()
                .map(|a| {
                    let seg = &w.city.segments[w.plan.entries[a.entry].road];
                    seg.street_id.clone().unwrap_or_else(|| seg.id.clone())
                })
                .collect();
            sids.sort();
            sids.dedup();
            let (lat, lon) = geo.lat_lon(node.position[0], node.position[1]);
            junction_bugs.push(JunctionBug {
                node_idx: ni,
                node_id: node.id.clone(),
                streets: names,
                street_ids: sids,
                approaches: node.approaches.len(),
                pad_folded_tris: folded,
                pad_total_tris: total,
                overlapping_mouth_pairs: overlapping_mouths,
                failed_fillets,
                corner_in_road_count: corner_in_road,
                x: node.position[0],
                z: node.position[1],
                lat,
                lon,
            });
        }
    }

    // =========================================================================
    // PASS 3: Full 3D mesh audit (emitted taper paint, markings-in-sidewalk,
    //         sidewalk-in-lane, building-in-lane, surface overlaps)
    // =========================================================================
    let mut keys: Vec<(i32, i32)> = w.tile_keys();
    keys.sort_unstable();
    let active_keys: HashSet<(i32, i32)> = keys.iter().step_by(sample_step).copied().collect();
    let mut rows_map: BTreeMap<i32, Vec<i32>> = BTreeMap::new();
    let mut load_rows_map: BTreeMap<i32, HashSet<i32>> = BTreeMap::new();
    for &(tx, tz) in &active_keys {
        rows_map.entry(tz).or_default().push(tx);
        for dz in -1..=1 {
            for dx in -1..=1 {
                if w.tiles.contains_key(&(tx + dx, tz + dz)) {
                    load_rows_map.entry(tz + dz).or_default().insert(tx + dx);
                }
            }
        }
    }
    for v in rows_map.values_mut() {
        v.sort_unstable();
    }
    let min_tz = *rows_map.keys().next().unwrap_or(&0);
    let max_tz = *rows_map.keys().last().unwrap_or(&-1);
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(6).min(8);

    struct TaperEscAcc {
        max_over: f64,
        min_h: f64,
        tris: usize,
        worst_pt: [f64; 2],
    }

    struct SwInLaneAcc {
        intruding_layer: Layer,
        intruding_other: Option<String>,
        min_clear_carr: f64,
        min_clear_lane: f64,
        blocked_probes: usize,
        total_probes: usize,
        worst_pt: [f64; 2],
    }

    struct BldgInLaneAcc {
        min_clear_carr: f64,
        min_clear_lane: f64,
        blocked_probes: usize,
        worst_pt: [f64; 2],
    }

    struct EntryOverlapAcc {
        other_street: Option<String>,
        other_street_id: Option<String>,
        z_fight: usize,
        carr_stack: usize,
        sw_stack: usize,
        max_stack_dy: f64,
        verge: usize,
        ground: usize,
        hole: usize,
        steep_m2: f64,
        max_slope: f64,
        worst_pt: [f64; 2],
        worst_priority: u8,
    }

    struct MarkingHitAcc {
        street_name: String,
        street_id: String,
        highway: String,
        entry_idx: Option<usize>,
        other_street_name: Option<String>,
        other_street_id: Option<String>,
        sidewalk_layer: String,
        tris: usize,
        area_m2: f64,
        min_dy: f64,
        max_dy: f64,
        taper_likely: bool,
        sample_pt: [f64; 2],
    }

    let taper_esc_acc: Mutex<HashMap<usize, TaperEscAcc>> = Mutex::new(HashMap::new());
    let sw_block_acc: Mutex<HashMap<usize, SwInLaneAcc>> = Mutex::new(HashMap::new());
    let bldg_block_acc: Mutex<HashMap<usize, BldgInLaneAcc>> = Mutex::new(HashMap::new());
    let overlap_acc: Mutex<HashMap<usize, EntryOverlapAcc>> = Mutex::new(HashMap::new());
    let marking_acc: Mutex<HashMap<String, MarkingHitAcc>> = Mutex::new(HashMap::new());

    let build_row = |tz: i32| -> HashMap<i32, (TileMesh, TriGrid)> {
        let Some(xs_set) = load_rows_map.get(&tz) else {
            return HashMap::new();
        };
        let xs: Vec<i32> = xs_set.iter().copied().collect();
        let chunk = xs.len().div_ceil(threads).max(1);
        std::thread::scope(|sc| {
            let hs: Vec<_> = xs
                .chunks(chunk)
                .map(|c| {
                    let w_ref = &w;
                    sc.spawn(move || {
                        c.iter()
                            .map(|&tx| {
                                let m = w_ref.tile_mesh((tx, tz));
                                let g = TriGrid::from_mesh(&m, (tx, tz));
                                (tx, (m, g))
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            let mut out = HashMap::new();
            for h in hs {
                for (tx, pair) in h.join().unwrap() {
                    out.insert(tx, pair);
                }
            }
            out
        })
    };

    let mut row_prev: HashMap<i32, (TileMesh, TriGrid)> = if min_tz <= max_tz { build_row(min_tz - 1) } else { HashMap::new() };
    let mut row_curr: HashMap<i32, (TileMesh, TriGrid)> = if min_tz <= max_tz { build_row(min_tz) } else { HashMap::new() };

    for tz in min_tz..=max_tz {
        let row_next: HashMap<i32, (TileMesh, TriGrid)> = build_row(tz + 1);
        if let Some(xs) = rows_map.get(&tz) {
            let chunk = xs.len().div_ceil(threads).max(1);
            std::thread::scope(|sc| {
                for xchunk in xs.chunks(chunk) {
                    let (rp, rc, rn) = (&row_prev, &row_curr, &row_next);
                    let (w_ref, idx_ref) = (&w, &entry_index);
                    let (tp_m, sw_m, bl_m, ov_m, mk_m) =
                        (&taper_esc_acc, &sw_block_acc, &bldg_block_acc, &overlap_acc, &marking_acc);
                    sc.spawn(move || {
                        let mut local_tp: HashMap<usize, TaperEscAcc> = HashMap::new();
                        let mut local_sw: HashMap<usize, SwInLaneAcc> = HashMap::new();
                        let mut local_bl: HashMap<usize, BldgInLaneAcc> = HashMap::new();
                        let mut local_ov: HashMap<usize, EntryOverlapAcc> = HashMap::new();
                        let mut local_mk: HashMap<String, MarkingHitAcc> = HashMap::new();
                        let mut hits: Vec<(Layer, f64, f32)> = Vec::with_capacity(16);

                        for &tx in xchunk {
                            let Some((mesh, _)) = rc.get(&tx) else { continue };
                            let mut grids: Vec<&TriGrid> = Vec::with_capacity(9);
                            for rmap in [rp, rc, rn] {
                                for dx in -1..=1 {
                                    if let Some((_, g)) = rmap.get(&(tx + dx)) {
                                        grids.push(g);
                                    }
                                }
                            }
                            let query = |x: f64, z: f64, margin: f64, buf: &mut Vec<(Layer, f64, f32)>| {
                                buf.clear();
                                for g in &grids {
                                    g.query_point(x, z, margin, buf);
                                }
                            };

                            // (A) Layer::Marking checks:
                            //   1) Actual emitted marking triangles escaping past `half_at(ei, s)` on tapered runs
                            //   2) Layer::Marking strictly inside Sidewalk / CurbTop / Ramp (excluding bikeway islands)
                            for t in 0..mesh.triangles() {
                                if mesh.layers[t] != Layer::Marking {
                                    continue;
                                }
                                let a = mesh.positions[mesh.indices[3 * t] as usize];
                                let b = mesh.positions[mesh.indices[3 * t + 1] as usize];
                                let c = mesh.positions[mesh.indices[3 * t + 2] as usize];
                                let cx = (a[0] + b[0] + c[0]) as f64 / 3.0;
                                let cy = (a[1] + b[1] + c[1]) as f64 / 3.0;
                                let cz = (a[2] + b[2] + c[2]) as f64 / 3.0;
                                let area = {
                                    let ux = (b[0] - a[0]) as f64;
                                    let uz = (b[2] - a[2]) as f64;
                                    let vx = (c[0] - a[0]) as f64;
                                    let vz = (c[2] - a[2]) as f64;
                                    0.5 * (ux * vz - uz * vx).abs()
                                };
                                if area < 1e-4 {
                                    continue;
                                }
                                query(cx, cz, 0.02, &mut hits);
                                let mut best_sw: Option<(Layer, f64)> = None;
                                for &(l, y, _) in &hits {
                                    if matches!(l, Layer::Sidewalk | Layer::CurbTop | Layer::Ramp) {
                                        if l == Layer::CurbTop && idx_ref.in_any_bikeway_island(w_ref, cx, cz) {
                                            continue;
                                        }
                                        let dy = y - cy;
                                        if dy > -0.45 && dy < 1.5 {
                                            if best_sw.is_none_or(|b| dy.abs() < (b.1 - cy).abs()) {
                                                best_sw = Some((l, y));
                                            }
                                        }
                                    }
                                }
                                let near = if best_sw.is_some() {
                                    idx_ref.nearest_entries(w_ref, cx, cz, None)
                                } else {
                                    vec![]
                                };

                                // Check actual emitted taper escape whenever this marking triangle sits on a sidewalk/curb
                                // adjacent to a tapered entry (and is not on another street's own drawn carriageway).
                                if let Some(&(ei, _, _)) = near.first() {
                                    let on_other_carr = near.iter().any(|&(oi, _, _)| {
                                        if oi == ei {
                                            return false;
                                        }
                                        let oe = &w_ref.plan.entries[oi];
                                        SpatialEntryIndex::project_onto(w_ref, oi, cx, cz).is_some_and(|(os, ou)| {
                                            os >= oe.s0() - 0.5
                                                && os <= oe.s1() + 0.5
                                                && ou <= w_ref.half_at(oi, os) + 0.05
                                        })
                                    });
                                    let taper = w_ref.tapers.get(ei).copied().unwrap_or([(0.0, 0.0); 2]);
                                    if !on_other_carr && (taper[0].0 > 0.01 || taper[1].0 > 0.01) {
                                        let e = &w_ref.plan.entries[ei];
                                        if let Some((s, abs_u)) = SpatialEntryIndex::project_onto(w_ref, ei, cx, cz) {
                                            if s >= e.s0() && s <= e.s1() {
                                                let h = w_ref.half_at(ei, s);
                                                if h < e.half - 0.01 && abs_u > h + 0.04 && abs_u <= e.half + 0.15 {
                                                    let ov = abs_u - h;
                                                    let acc = local_tp.entry(ei).or_insert_with(|| TaperEscAcc {
                                                        max_over: 0.0,
                                                        min_h: h,
                                                        tris: 0,
                                                        worst_pt: [cx, cz],
                                                    });
                                                    acc.tris += 1;
                                                    if ov > acc.max_over {
                                                        acc.max_over = ov;
                                                        acc.min_h = h;
                                                        acc.worst_pt = [cx, cz];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                if let Some((sw_layer, sw_y)) = best_sw {
                                    let primary = near.first().map(|x| x.0);
                                    let secondary = near.get(1).map(|x| x.0);
                                    let (sname, sid, shw, taper_likely) = if let Some(ei) = primary {
                                        let e = &w_ref.plan.entries[ei];
                                        let seg = &w_ref.city.segments[e.road];
                                        let nm = if seg.street_name.is_empty() {
                                            seg.street_id.clone().unwrap_or_else(|| seg.id.clone())
                                        } else {
                                            seg.street_name.clone()
                                        };
                                        let tap = w_ref.tapers.get(ei).is_some_and(|t| t[0].0 > 0.01 || t[1].0 > 0.01);
                                        (nm, seg.street_id.clone().unwrap_or_else(|| seg.id.clone()), e.highway.clone(), tap)
                                    } else {
                                        ("unknown".into(), "unknown".into(), "unknown".into(), false)
                                    };
                                    let (oname, osid) = if let Some(oi) = secondary {
                                        let seg = &w_ref.city.segments[w_ref.plan.entries[oi].road];
                                        let nm = if seg.street_name.is_empty() {
                                            seg.street_id.clone().unwrap_or_else(|| seg.id.clone())
                                        } else {
                                            seg.street_name.clone()
                                        };
                                        (Some(nm), Some(seg.street_id.clone().unwrap_or_else(|| seg.id.clone())))
                                    } else {
                                        (None, None)
                                    };
                                    let dy = sw_y - cy;
                                    let key_str = format!("{}|{}", sid, layer_name(sw_layer));
                                    let acc = local_mk.entry(key_str).or_insert_with(|| MarkingHitAcc {
                                        street_name: sname,
                                        street_id: sid,
                                        highway: shw,
                                        entry_idx: primary,
                                        other_street_name: oname,
                                        other_street_id: osid,
                                        sidewalk_layer: layer_name(sw_layer).to_string(),
                                        tris: 0,
                                        area_m2: 0.0,
                                        min_dy: f64::INFINITY,
                                        max_dy: f64::NEG_INFINITY,
                                        taper_likely,
                                        sample_pt: [cx, cz],
                                    });
                                    acc.tris += 1;
                                    acc.area_m2 += area;
                                    if dy < acc.min_dy {
                                        acc.min_dy = dy;
                                    }
                                    if dy > acc.max_dy {
                                        acc.max_dy = dy;
                                        acc.sample_pt = [cx, cz];
                                    }
                                }
                            }

                            // (B) Per-span carriageway & motor-lane checks
                            let Some(refs) = w_ref.tiles.get(&(tx, tz)) else { continue };
                            for &(ei_u32, i_u32) in &refs.spans {
                                let (ei, i) = (ei_u32 as usize, i_u32 as usize);
                                let e = &w_ref.plan.entries[ei];
                                if e.structure_leg.is_some() {
                                    continue;
                                }
                                let g = &w_ref.geoms[ei];
                                let a = g.stations[i];
                                let b = g.stations[i + 1];
                                let s_mid = 0.5 * (a.s + b.s);
                                if s_mid < e.s0() + 0.5 || s_mid > e.s1() - 0.5 || e.in_yield_span(s_mid) {
                                    continue;
                                }
                                let h_mid = w_ref.half_at(ei, s_mid);
                                let ((la, ua), (lb, ub)) = (g.clip(i, e.half), g.clip(i + 1, e.half));
                                let c_lo = (0.5 * (la + lb)).max(-h_mid);
                                let c_hi = (0.5 * (ua + ub)).min(h_mid);
                                if c_hi - c_lo < 0.25 {
                                    continue;
                                }
                                let f = e.frame(s_mid, false);
                                let datum = 0.5 * (g.datums[i] + g.datums[i + 1]);
                                let seg = &w_ref.city.segments[e.road];
                                let has_island = w_ref.bikeway(ei).is_some_and(|st| st.island);
                                let delta_mid = (e.half - h_mid).max(0.0);
                                let island_buffers: Vec<(f64, f64)> = if has_island {
                                    w_ref.lines[ei]
                                        .iter()
                                        .filter(|l| l.role == "cycle-buffer")
                                        .map(|l| {
                                            let lu = if delta_mid > 1e-4 { l.u - l.u.signum() * delta_mid } else { l.u };
                                            (lu - l.width * 0.5 - 0.20, lu + l.width * 0.5 + 0.20)
                                        })
                                        .collect()
                                } else {
                                    vec![]
                                };

                                let u_start = c_lo + 0.25;
                                let u_end = c_hi - 0.25;
                                if u_end <= u_start {
                                    continue;
                                }
                                let steps = (((u_end - u_start) / 0.35).ceil() as usize).max(3);
                                let du = (u_end - u_start) / steps as f64;

                                let mut clear_sw_run = 0.0f64;
                                let mut max_clear_sw = 0.0f64;
                                let mut sw_blocked_here = 0usize;
                                let mut sw_layer_here: Option<Layer> = None;
                                let mut sw_pt = [f.x, f.z];

                                let mut clear_bl_run = 0.0f64;
                                let mut max_clear_bl = 0.0f64;
                                let mut bl_blocked_here = 0usize;
                                let mut bl_pt = [f.x, f.z];

                                let mut zf_here = 0usize;
                                let mut carr_st_here = 0usize;
                                let mut sw_st_here = 0usize;
                                let mut max_st_dy = 0.0f64;
                                let mut vg_here = 0usize;
                                let mut gr_here = 0usize;
                                let mut hl_here = 0usize;
                                let mut max_sl = 0.0f64;
                                let mut ov_pt = [f.x, f.z];
                                let mut ov_pri = 0u8;

                                for k in 0..=steps {
                                    let u = u_start + k as f64 * du;
                                    let in_bike_island = island_buffers.iter().any(|&(b0, b1)| u >= b0 && u <= b1);
                                    let p = f.at(u);
                                    let want_y = w_ref.o.cross_section_y(datum, u, h_mid);
                                    query(p[0], p[1], -1e-5, &mut hits);

                                    let mut carr_ys: Vec<f64> = vec![];
                                    let mut sw_ys: Vec<f64> = vec![];
                                    let mut non_island_walk_ys: Vec<f64> = vec![];
                                    let mut sw_intrusion: Option<Layer> = None;
                                    let mut verge_over = false;

                                    for &(layer, y, slope) in &hits {
                                        match layer {
                                            Layer::Carriageway => {
                                                carr_ys.push(y);
                                                non_island_walk_ys.push(y);
                                                if (y - want_y).abs() < 1.5 && (slope as f64) > max_sl {
                                                    max_sl = slope as f64;
                                                }
                                            }
                                            Layer::Sidewalk | Layer::CurbTop | Layer::Ramp => {
                                                if layer == Layer::CurbTop
                                                    && (in_bike_island || idx_ref.in_any_bikeway_island(w_ref, p[0], p[1]))
                                                {
                                                    continue;
                                                }
                                                sw_ys.push(y);
                                                non_island_walk_ys.push(y);
                                                if y > want_y - 0.15 && y < want_y + 1.5 {
                                                    sw_intrusion = Some(layer);
                                                }
                                            }
                                            Layer::Verge => {
                                                if y > want_y + 0.02 && y < want_y + 2.0 {
                                                    verge_over = true;
                                                }
                                            }
                                            _ => {}
                                        }
                                    }

                                    if let Some(sl) = sw_intrusion {
                                        sw_blocked_here += 1;
                                        if sw_layer_here.is_none() {
                                            sw_layer_here = Some(sl);
                                            sw_pt = p;
                                        }
                                        clear_sw_run = 0.0;
                                    } else {
                                        clear_sw_run += du;
                                        max_clear_sw = max_clear_sw.max(clear_sw_run);
                                    }

                                    if w_ref.buildings.contains(p[0], p[1]) {
                                        bl_blocked_here += 1;
                                        bl_pt = p;
                                        clear_bl_run = 0.0;
                                    } else {
                                        clear_bl_run += du;
                                        max_clear_bl = max_clear_bl.max(clear_bl_run);
                                    }

                                    if non_island_walk_ys.is_empty() {
                                        hl_here += 1;
                                        if ov_pri < 2 {
                                            ov_pt = p;
                                            ov_pri = 2;
                                        }
                                    } else {
                                        non_island_walk_ys.sort_by(|x, y| x.partial_cmp(y).unwrap());
                                        let mut uniq: Vec<f64> = vec![];
                                        for y in &non_island_walk_ys {
                                            if uniq.last().is_none_or(|&prev| *y - prev > 0.0005) {
                                                uniq.push(*y);
                                            }
                                        }
                                        for pair in uniq.windows(2) {
                                            let dy = pair[1] - pair[0];
                                            if dy > 0.0005 && dy < 0.015 {
                                                zf_here += 1;
                                                if ov_pri < 4 {
                                                    ov_pt = p;
                                                    ov_pri = 4;
                                                }
                                            }
                                        }
                                        carr_ys.sort_by(|x, y| x.partial_cmp(y).unwrap());
                                        let mut cuniq: Vec<f64> = vec![];
                                        for y in &carr_ys {
                                            if cuniq.last().is_none_or(|&prev| *y - prev > 0.001) {
                                                cuniq.push(*y);
                                            }
                                        }
                                        for pair in cuniq.windows(2) {
                                            let dy = pair[1] - pair[0];
                                            if dy >= 0.08 && dy < 3.5 {
                                                carr_st_here += 1;
                                                if dy > max_st_dy {
                                                    max_st_dy = dy;
                                                    ov_pt = p;
                                                    ov_pri = 5;
                                                }
                                            }
                                        }
                                        if let (Some(&c_top), Some(&s_top)) = (
                                            cuniq.last(),
                                            sw_ys.iter().max_by(|a, b| a.partial_cmp(b).unwrap()),
                                        ) {
                                            let dy = (s_top - c_top).abs();
                                            if dy >= 0.08 && dy < 3.5 {
                                                sw_st_here += 1;
                                                if dy > max_st_dy {
                                                    max_st_dy = dy;
                                                    ov_pt = p;
                                                    ov_pri = 5;
                                                }
                                            }
                                        }
                                        let top_y = *uniq.last().unwrap();
                                        if w_ref.carpet_y(p[0], p[1]) > top_y + 0.05 {
                                            gr_here += 1;
                                            if ov_pri < 3 {
                                                ov_pt = p;
                                                ov_pri = 3;
                                            }
                                        }
                                    }
                                    if verge_over {
                                        vg_here += 1;
                                        if ov_pri < 3 {
                                            ov_pt = p;
                                            ov_pri = 3;
                                        }
                                    }
                                }

                                let mut min_sw_lane_clear = f64::INFINITY;
                                let mut sw_lane_blocked = 0usize;
                                let mut sw_lane_total = 0usize;
                                let mut min_bl_lane_clear = f64::INFINITY;
                                let mut bl_lane_blocked = 0usize;

                                for lane in seg
                                    .lane_layout
                                    .as_deref()
                                    .unwrap_or_default()
                                    .iter()
                                    .filter(|l| l.motor || l.role == "shared-bidirectional")
                                {
                                    let lu = -lane.lateral;
                                    let l_lo = (lu - lane.width * 0.5 + 0.15).max(c_lo + 0.1);
                                    let l_hi = (lu + lane.width * 0.5 - 0.15).min(c_hi - 0.1);
                                    if l_hi <= l_lo {
                                        continue;
                                    }
                                    let lsteps = 8usize;
                                    let ldu = (l_hi - l_lo) / lsteps as f64;
                                    let mut cur_sw = 0.0;
                                    let mut best_sw_run = 0.0;
                                    let mut cur_bl = 0.0;
                                    let mut best_bl = 0.0;
                                    let mut this_sw_hits = 0usize;
                                    let mut this_bl_hits = 0usize;
                                    for k in 0..=lsteps {
                                        let u = l_lo + k as f64 * ldu;
                                        let p = f.at(u);
                                        let want_y = w_ref.o.cross_section_y(datum, u, h_mid);
                                        query(p[0], p[1], -1e-5, &mut hits);
                                        let sw_hit = hits.iter().find_map(|&(l, y, _)| {
                                            if matches!(l, Layer::Sidewalk | Layer::CurbTop | Layer::Ramp)
                                                && y > want_y - 0.15
                                                && y < want_y + 1.5
                                                && !(l == Layer::CurbTop && idx_ref.in_any_bikeway_island(w_ref, p[0], p[1]))
                                            {
                                                Some(l)
                                            } else {
                                                None
                                            }
                                        });
                                        sw_lane_total += 1;
                                        if let Some(sl) = sw_hit {
                                            sw_lane_blocked += 1;
                                            this_sw_hits += 1;
                                            if sw_layer_here.is_none() {
                                                sw_layer_here = Some(sl);
                                                sw_pt = p;
                                            }
                                            cur_sw = 0.0;
                                        } else {
                                            cur_sw += ldu;
                                            if cur_sw > best_sw_run {
                                                best_sw_run = cur_sw;
                                            }
                                        }
                                        if w_ref.buildings.contains(p[0], p[1]) {
                                            bl_lane_blocked += 1;
                                            this_bl_hits += 1;
                                            bl_pt = p;
                                            cur_bl = 0.0;
                                        } else {
                                            cur_bl += ldu;
                                            if cur_bl > best_bl {
                                                best_bl = cur_bl;
                                            }
                                        }
                                    }
                                    if this_sw_hits > 0 {
                                        min_sw_lane_clear = min_sw_lane_clear.min(best_sw_run);
                                    }
                                    if this_bl_hits > 0 {
                                        min_bl_lane_clear = min_bl_lane_clear.min(best_bl);
                                    }
                                }

                                if sw_blocked_here > 0 || sw_lane_blocked > 0 {
                                    let sl = sw_layer_here.unwrap_or(Layer::Sidewalk);
                                    let acc = local_sw.entry(ei).or_insert_with(|| SwInLaneAcc {
                                        intruding_layer: sl,
                                        intruding_other: None,
                                        min_clear_carr: f64::INFINITY,
                                        min_clear_lane: f64::INFINITY,
                                        blocked_probes: 0,
                                        total_probes: 0,
                                        worst_pt: sw_pt,
                                    });
                                    acc.blocked_probes += sw_lane_blocked.max(sw_blocked_here);
                                    acc.total_probes += sw_lane_total.max(steps + 1);
                                    if max_clear_sw < acc.min_clear_carr {
                                        acc.min_clear_carr = max_clear_sw;
                                        acc.worst_pt = sw_pt;
                                    }
                                    if min_sw_lane_clear < acc.min_clear_lane {
                                        acc.min_clear_lane = min_sw_lane_clear;
                                        acc.worst_pt = sw_pt;
                                    }
                                    if acc.intruding_other.is_none() {
                                        let near = idx_ref.nearest_entries(w_ref, sw_pt[0], sw_pt[1], Some(ei));
                                        if let Some(&(oi, _, _)) = near.first() {
                                            let oseg = &w_ref.city.segments[w_ref.plan.entries[oi].road];
                                            acc.intruding_other = Some(if oseg.street_name.is_empty() {
                                                oseg.street_id.clone().unwrap_or_else(|| oseg.id.clone())
                                            } else {
                                                oseg.street_name.clone()
                                            });
                                        }
                                    }
                                }

                                if bl_blocked_here > 0 || bl_lane_blocked > 0 {
                                    let acc = local_bl.entry(ei).or_insert_with(|| BldgInLaneAcc {
                                        min_clear_carr: f64::INFINITY,
                                        min_clear_lane: f64::INFINITY,
                                        blocked_probes: 0,
                                        worst_pt: bl_pt,
                                    });
                                    acc.blocked_probes += bl_lane_blocked.max(bl_blocked_here);
                                    if max_clear_bl < acc.min_clear_carr {
                                        acc.min_clear_carr = max_clear_bl;
                                        acc.worst_pt = bl_pt;
                                    }
                                    if min_bl_lane_clear < acc.min_clear_lane {
                                        acc.min_clear_lane = min_bl_lane_clear;
                                        acc.worst_pt = bl_pt;
                                    }
                                }

                                if zf_here > 0 || carr_st_here > 0 || sw_st_here > 0 || vg_here > 0 || gr_here > 0 || hl_here > 0 || max_sl > 0.40 {
                                    let acc = local_ov.entry(ei).or_insert_with(|| EntryOverlapAcc {
                                        other_street: None,
                                        other_street_id: None,
                                        z_fight: 0,
                                        carr_stack: 0,
                                        sw_stack: 0,
                                        max_stack_dy: 0.0,
                                        verge: 0,
                                        ground: 0,
                                        hole: 0,
                                        steep_m2: 0.0,
                                        max_slope: 0.0,
                                        worst_pt: ov_pt,
                                        worst_priority: ov_pri,
                                    });
                                    acc.z_fight += zf_here;
                                    acc.carr_stack += carr_st_here;
                                    acc.sw_stack += sw_st_here;
                                    if max_st_dy > acc.max_stack_dy {
                                        acc.max_stack_dy = max_st_dy;
                                        acc.worst_pt = ov_pt;
                                        acc.worst_priority = 5;
                                    } else if ov_pri > acc.worst_priority {
                                        acc.worst_pt = ov_pt;
                                        acc.worst_priority = ov_pri;
                                    }
                                    acc.verge += vg_here;
                                    acc.ground += gr_here;
                                    acc.hole += hl_here;
                                    if max_sl > 0.40 {
                                        acc.steep_m2 += (b.s - a.s) * (c_hi - c_lo);
                                        if max_sl > acc.max_slope {
                                            acc.max_slope = max_sl;
                                            if acc.worst_priority < 4 {
                                                acc.worst_pt = ov_pt;
                                            }
                                        }
                                    }
                                    if acc.other_street.is_none() && (zf_here > 0 || carr_st_here > 0 || sw_st_here > 0) {
                                        let near = idx_ref.nearest_entries(w_ref, ov_pt[0], ov_pt[1], Some(ei));
                                        if let Some(&(oi, _, _)) = near.first() {
                                            let oseg = &w_ref.city.segments[w_ref.plan.entries[oi].road];
                                            acc.other_street = Some(if oseg.street_name.is_empty() {
                                                oseg.street_id.clone().unwrap_or_else(|| oseg.id.clone())
                                            } else {
                                                oseg.street_name.clone()
                                            });
                                            acc.other_street_id = oseg.street_id.clone();
                                        }
                                    }
                                }
                            }
                        }

                        {
                            let mut g = tp_m.lock().unwrap();
                            for (ei, a) in local_tp {
                                g.entry(ei)
                                    .and_modify(|e| {
                                        e.tris += a.tris;
                                        if a.max_over > e.max_over {
                                            e.max_over = a.max_over;
                                            e.min_h = a.min_h;
                                            e.worst_pt = a.worst_pt;
                                        }
                                    })
                                    .or_insert(a);
                            }
                        }
                        {
                            let mut g = sw_m.lock().unwrap();
                            for (ei, a) in local_sw {
                                g.entry(ei)
                                    .and_modify(|e| {
                                        e.blocked_probes += a.blocked_probes;
                                        e.total_probes += a.total_probes;
                                        if a.min_clear_carr < e.min_clear_carr {
                                            e.min_clear_carr = a.min_clear_carr;
                                            e.worst_pt = a.worst_pt;
                                        }
                                        if a.min_clear_lane < e.min_clear_lane {
                                            e.min_clear_lane = a.min_clear_lane;
                                            e.worst_pt = a.worst_pt;
                                        }
                                        if e.intruding_other.is_none() {
                                            e.intruding_other = a.intruding_other.clone();
                                        }
                                    })
                                    .or_insert(a);
                            }
                        }
                        {
                            let mut g = bl_m.lock().unwrap();
                            for (ei, a) in local_bl {
                                g.entry(ei)
                                    .and_modify(|e| {
                                        e.blocked_probes += a.blocked_probes;
                                        if a.min_clear_carr < e.min_clear_carr {
                                            e.min_clear_carr = a.min_clear_carr;
                                            e.worst_pt = a.worst_pt;
                                        }
                                        if a.min_clear_lane < e.min_clear_lane {
                                            e.min_clear_lane = a.min_clear_lane;
                                            e.worst_pt = a.worst_pt;
                                        }
                                    })
                                    .or_insert(a);
                            }
                        }
                        {
                            let mut g = ov_m.lock().unwrap();
                            for (ei, a) in local_ov {
                                g.entry(ei)
                                    .and_modify(|e| {
                                        e.z_fight += a.z_fight;
                                        e.carr_stack += a.carr_stack;
                                        e.sw_stack += a.sw_stack;
                                        if a.max_stack_dy > e.max_stack_dy {
                                            e.max_stack_dy = a.max_stack_dy;
                                            e.worst_pt = a.worst_pt;
                                            e.worst_priority = 5;
                                        } else if a.worst_priority > e.worst_priority {
                                            e.worst_pt = a.worst_pt;
                                            e.worst_priority = a.worst_priority;
                                        }
                                        e.verge += a.verge;
                                        e.ground += a.ground;
                                        e.hole += a.hole;
                                        e.steep_m2 += a.steep_m2;
                                        if a.max_slope > e.max_slope {
                                            e.max_slope = a.max_slope;
                                        }
                                        if e.other_street.is_none() {
                                            e.other_street = a.other_street.clone();
                                            e.other_street_id = a.other_street_id.clone();
                                        }
                                    })
                                    .or_insert(a);
                            }
                        }
                        {
                            let mut g = mk_m.lock().unwrap();
                            for (k, a) in local_mk {
                                g.entry(k)
                                    .and_modify(|e| {
                                        e.tris += a.tris;
                                        e.area_m2 += a.area_m2;
                                        if a.min_dy < e.min_dy {
                                            e.min_dy = a.min_dy;
                                        }
                                        if a.max_dy > e.max_dy {
                                            e.max_dy = a.max_dy;
                                            e.sample_pt = a.sample_pt;
                                        }
                                    })
                                    .or_insert(a);
                            }
                        }
                    });
                }
            });
        }
        row_prev = row_curr;
        row_curr = row_next;
    }
    eprintln!("Pass 3 done ({:.1}s)", t_start.elapsed().as_secs_f64());

    let mut taper_lines_in_sidewalk: Vec<TaperLineInSidewalkBug> = taper_esc_acc
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|(ei, a)| {
            let e = &w.plan.entries[ei];
            let taper = w.tapers.get(ei).copied().unwrap_or([(0.0, 0.0); 2]);
            let (lat, lon) = geo.lat_lon(a.worst_pt[0], a.worst_pt[1]);
            TaperLineInSidewalkBug {
                street: street_ref(&w, &geo, ei, scale),
                max_overshoot_m: a.max_over,
                min_half_at_m: a.min_h,
                orig_half_m: e.half,
                taper_len_m: taper[0].1.max(taper[1].1),
                escaping_tris: a.tris,
                at_x: a.worst_pt[0],
                at_z: a.worst_pt[1],
                at_lat: lat,
                at_lon: lon,
            }
        })
        .collect();
    taper_lines_in_sidewalk.sort_by(|a, b| b.max_overshoot_m.partial_cmp(&a.max_overshoot_m).unwrap());

    let mut mesh_markings_in_sidewalk: Vec<MeshMarkingInSidewalkBug> = marking_acc
        .into_inner()
        .unwrap()
        .into_values()
        .map(|a| {
            let (lat, lon) = geo.lat_lon(a.sample_pt[0], a.sample_pt[1]);
            MeshMarkingInSidewalkBug {
                street_name: a.street_name,
                street_id: a.street_id,
                highway: a.highway,
                entry_idx: a.entry_idx,
                other_street_name: a.other_street_name,
                other_street_id: a.other_street_id,
                sidewalk_layer: a.sidewalk_layer,
                marking_tris_hit: a.tris,
                marking_area_m2: a.area_m2,
                min_dy_m: a.min_dy,
                max_dy_m: a.max_dy,
                same_street_taper_likely: a.taper_likely,
                x: a.sample_pt[0],
                z: a.sample_pt[1],
                lat,
                lon,
            }
        })
        .collect();
    mesh_markings_in_sidewalk.sort_by(|a, b| b.marking_area_m2.partial_cmp(&a.marking_area_m2).unwrap());

    let mut mesh_sidewalk_in_lanes: Vec<MeshSidewalkInLaneBug> = sw_block_acc
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|(ei, a)| {
            let (lat, lon) = geo.lat_lon(a.worst_pt[0], a.worst_pt[1]);
            let clear_carr = if a.min_clear_carr.is_finite() { a.min_clear_carr } else { 0.0 };
            let clear_lane = if a.min_clear_lane.is_finite() { a.min_clear_lane } else { clear_carr };
            MeshSidewalkInLaneBug {
                street: street_ref(&w, &geo, ei, scale),
                intruding_layer: layer_name(a.intruding_layer).to_string(),
                intruding_other_street: a.intruding_other,
                min_clear_carriageway_m: clear_carr,
                min_clear_lane_m: clear_lane,
                blocked_probes: a.blocked_probes,
                total_probes: a.total_probes,
                cant_fit_sedan: clear_lane < SEDAN_WIDTH_M || clear_carr < SEDAN_WIDTH_M,
                cant_fit_bus: clear_lane < BUS_WIDTH_M || clear_carr < BUS_WIDTH_M,
                at_x: a.worst_pt[0],
                at_z: a.worst_pt[1],
                at_lat: lat,
                at_lon: lon,
            }
        })
        .collect();
    mesh_sidewalk_in_lanes.sort_by(|a, b| a.min_clear_lane_m.partial_cmp(&b.min_clear_lane_m).unwrap());

    let mut mesh_buildings_in_lanes: Vec<MeshBuildingInLaneBug> = bldg_block_acc
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|(ei, a)| {
            let (lat, lon) = geo.lat_lon(a.worst_pt[0], a.worst_pt[1]);
            let clear_carr = if a.min_clear_carr.is_finite() { a.min_clear_carr } else { 0.0 };
            let clear_lane = if a.min_clear_lane.is_finite() { a.min_clear_lane } else { clear_carr };
            MeshBuildingInLaneBug {
                street: street_ref(&w, &geo, ei, scale),
                min_clear_carriageway_m: clear_carr,
                min_clear_lane_m: clear_lane,
                blocked_probes: a.blocked_probes,
                cant_fit_sedan: clear_lane < SEDAN_WIDTH_M || clear_carr < SEDAN_WIDTH_M,
                at_x: a.worst_pt[0],
                at_z: a.worst_pt[1],
                at_lat: lat,
                at_lon: lon,
            }
        })
        .collect();
    mesh_buildings_in_lanes.sort_by(|a, b| a.min_clear_lane_m.partial_cmp(&b.min_clear_lane_m).unwrap());

    let mut mesh_surface_overlaps: Vec<MeshSurfaceOverlapBug> = overlap_acc
        .into_inner()
        .unwrap()
        .into_iter()
        .map(|(ei, a)| {
            let (lat, lon) = geo.lat_lon(a.worst_pt[0], a.worst_pt[1]);
            MeshSurfaceOverlapBug {
                street: street_ref(&w, &geo, ei, scale),
                other_street: a.other_street,
                other_street_id: a.other_street_id,
                z_fighting_probes: a.z_fight,
                carr_stack_probes: a.carr_stack,
                sw_stack_probes: a.sw_stack,
                max_stack_dy_m: a.max_stack_dy,
                verge_over_paving_probes: a.verge,
                ground_poking_probes: a.ground,
                hole_probes: a.hole,
                steep_carriageway_m2: a.steep_m2,
                max_slope: a.max_slope,
                at_x: a.worst_pt[0],
                at_z: a.worst_pt[1],
                at_lat: lat,
                at_lon: lon,
            }
        })
        .collect();
    mesh_surface_overlaps.sort_by(|a, b| {
        (b.z_fighting_probes + b.carr_stack_probes + b.sw_stack_probes)
            .cmp(&(a.z_fighting_probes + a.carr_stack_probes + a.sw_stack_probes))
    });

    clipped_narrow.sort_by(|a, b| a.min_drawn_width_m.partial_cmp(&b.min_drawn_width_m).unwrap());
    narrow_lanes.sort_by(|a, b| a.min_lane_width_m.partial_cmp(&b.min_lane_width_m).unwrap());
    miter_buckles.sort_by(|a, b| b.worst_reversal_m.partial_cmp(&a.worst_reversal_m).unwrap());
    junction_bugs.sort_by(|a, b| {
        (b.pad_folded_tris + b.overlapping_mouth_pairs * 10 + b.corner_in_road_count)
            .cmp(&(a.pad_folded_tris + a.overlapping_mouth_pairs * 10 + a.corner_in_road_count))
    });

    // =========================================================================
    // PASS 4: Evaluate eo-streetscape directly on the 30 worst SF tiles!
    // =========================================================================
    let mut streetscape_checks = vec![];
    let mut w_ss = w;
    if !skip_streetscape_tiles {
        let mut sample_tiles: Vec<((i32, i32), String)> = vec![];
        let mut seen_t: HashSet<(i32, i32)> = HashSet::new();
        for site in eo_streetscape::hardset::SF_HARD_SET.iter().rev().take(15) {
            let [sx, sz] = site.game_xz();
            let tk = eo_street::tile_key(sx, sz);
            if seen_t.insert(tk) {
                sample_tiles.push((tk, format!("hardset: {}", site.id)));
            }
        }
        for x in clipped_narrow.iter().take(10) {
            let tk = eo_street::tile_key(x.at_x, x.at_z);
            if seen_t.insert(tk) {
                sample_tiles.push((tk, format!("clipped: {}", x.street.name)));
            }
        }
        for x in junction_bugs.iter().take(10) {
            let tk = eo_street::tile_key(x.x, x.z);
            if seen_t.insert(tk) {
                sample_tiles.push((tk, format!("junction: {}", x.streets.join(" / "))));
            }
        }
        sample_tiles.truncate(30);

        w_ss.o.streetscape = true;
        for (tk, label) in sample_tiles {
            if let Some(sw) = w_ss.streetscape_tile(tk) {
                let val = eo_streetscape::validate::validate_world(&sw);
                let total_c = sw.junctions.trimmed_corridors.len();
                let min_eff_lane = sw
                    .junctions
                    .trimmed_corridors
                    .iter()
                    .zip(&sw.sections)
                    .filter(|(tc, _)| !tc.carriageway_polygon.is_empty())
                    .flat_map(|(tc, sec)| {
                        sec.strips.iter().filter(|st| st.kind.is_drivable_motor_lane()).map(move |st| {
                            let s_lo = if st.u_lo < 0.0 { tc.left_scale } else { tc.right_scale };
                            let s_hi = if st.u_hi < 0.0 { tc.left_scale } else { tc.right_scale };
                            (st.u_hi * s_hi - st.u_lo * s_lo).abs()
                        })
                    })
                    .fold(f64::INFINITY, f64::min);
                streetscape_checks.push(StreetscapeTileCheck {
                    tile: tk,
                    sample_street: label,
                    corridors_total: total_c,
                    corridors_suppressed_empty: val.suppressed_corridors,
                    dropped_junctions: val.dropped_junctions,
                    narrow_lanes: val.narrow_lanes,
                    markings_outside_carriageway: val.markings_outside_carriageway,
                    inverted_quads: val.inverted_quads,
                    min_effective_lane_m: if min_eff_lane.is_finite() { min_eff_lane } else { 0.0 },
                    clusters_total: sw.network.clusters.iter().filter(|c| c.legs.len() >= 3).count(),
                    junctions_emitted: sw.junctions.junctions.len(),
                    validation_errors: val.total_errors(),
                    overlaps: val.surface_overlaps,
                    sidewalk_in_lane: val.sidewalk_in_lane,
                    holes: val.holes,
                    unwelded_seams: val.unwelded_seams,
                    lane_disconnects: val.lane_disconnects,
                });
            }
        }
        eprintln!(
            "Pass 4 (eo-streetscape check on {} tiles) done ({:.1}s)",
            streetscape_checks.len(),
            t_start.elapsed().as_secs_f64()
        );
    }

    let mut uniq_names: HashSet<String> = HashSet::new();
    let mut uniq_ways: HashSet<String> = HashSet::new();
    let mut record = |name: &str, sid: &str| {
        uniq_names.insert(name.to_string());
        uniq_ways.insert(sid.to_string());
    };
    for x in &clipped_narrow { record(&x.street.name, &x.street.street_id); }
    for x in &narrow_lanes { record(&x.street.name, &x.street.street_id); }
    for x in &taper_lines_in_sidewalk { record(&x.street.name, &x.street.street_id); }
    for x in &miter_buckles { record(&x.street.name, &x.street.street_id); }
    for x in &mesh_markings_in_sidewalk { record(&x.street_name, &x.street_id); }
    for x in &mesh_sidewalk_in_lanes { record(&x.street.name, &x.street.street_id); }
    for x in &mesh_buildings_in_lanes { record(&x.street.name, &x.street.street_id); }
    for x in &mesh_surface_overlaps { record(&x.street.name, &x.street.street_id); }
    for j in &junction_bugs {
        for s in &j.streets { uniq_names.insert(s.clone()); }
        for sid in &j.street_ids { uniq_ways.insert(sid.clone()); }
    }

    let mut counts = BTreeMap::new();
    counts.insert("clipped_narrow_cant_fit_sedan".into(), clipped_narrow.iter().filter(|x| x.cant_fit_sedan).count());
    counts.insert("clipped_narrow_cant_fit_bus".into(), clipped_narrow.len());
    counts.insert("narrow_lanes_cant_fit_sedan".into(), narrow_lanes.iter().filter(|x| x.cant_fit_sedan).count());
    counts.insert("narrow_lanes_seam_clip_sedan".into(), narrow_lanes.iter().filter(|x| x.cant_fit_sedan && x.cause.contains("seam")).count());
    counts.insert("narrow_lanes_cant_fit_bus".into(), narrow_lanes.len());
    counts.insert("taper_lines_in_own_sidewalk".into(), taper_lines_in_sidewalk.len());
    counts.insert("miter_buckled_carriageway".into(), miter_buckles.iter().filter(|x| x.affected_carriageway).count());
    counts.insert("miter_buckled_paint".into(), miter_buckles.iter().filter(|x| x.affected_paint).count());
    counts.insert("miter_buckled_total".into(), miter_buckles.len());
    counts.insert("junction_pad_folded".into(), junction_bugs.iter().filter(|x| x.pad_folded_tris > 0).count());
    counts.insert("junction_overlapping_mouths".into(), junction_bugs.iter().filter(|x| x.overlapping_mouth_pairs > 0).count());
    counts.insert("junction_corner_in_road".into(), junction_bugs.iter().filter(|x| x.corner_in_road_count > 0).count());
    counts.insert("junction_bugs_total".into(), junction_bugs.len());
    counts.insert("mesh_markings_in_sidewalk_total".into(), mesh_markings_in_sidewalk.len());
    counts.insert("mesh_markings_in_strict_sidewalk".into(), mesh_markings_in_sidewalk.iter().filter(|x| x.sidewalk_layer == "Sidewalk").count());
    counts.insert("mesh_markings_in_curbtop".into(), mesh_markings_in_sidewalk.iter().filter(|x| x.sidewalk_layer == "CurbTop").count());
    counts.insert("mesh_markings_in_ramp".into(), mesh_markings_in_sidewalk.iter().filter(|x| x.sidewalk_layer == "Ramp").count());
    counts.insert("mesh_sidewalk_in_lanes_total".into(), mesh_sidewalk_in_lanes.len());
    counts.insert("mesh_sidewalk_in_lanes_cant_fit_sedan".into(), mesh_sidewalk_in_lanes.iter().filter(|x| x.cant_fit_sedan).count());
    counts.insert("mesh_sidewalk_in_lanes_non_service".into(), mesh_sidewalk_in_lanes.iter().filter(|x| x.street.highway != "service").count());
    counts.insert("mesh_buildings_in_lanes_total".into(), mesh_buildings_in_lanes.len());
    counts.insert("mesh_z_fighting_entries".into(), mesh_surface_overlaps.iter().filter(|x| x.z_fighting_probes > 0).count());
    counts.insert("mesh_carr_over_carr_stacked_entries".into(), mesh_surface_overlaps.iter().filter(|x| x.carr_stack_probes > 0).count());
    counts.insert("mesh_sw_over_carr_stacked_entries".into(), mesh_surface_overlaps.iter().filter(|x| x.sw_stack_probes > 0).count());
    counts.insert("mesh_verge_over_paving_entries".into(), mesh_surface_overlaps.iter().filter(|x| x.verge_over_paving_probes > 0).count());
    counts.insert("mesh_ground_poking_entries".into(), mesh_surface_overlaps.iter().filter(|x| x.ground_poking_probes > 0).count());
    counts.insert("mesh_holes_entries".into(), mesh_surface_overlaps.iter().filter(|x| x.hole_probes > 0).count());
    counts.insert("mesh_steep_carriageway_entries".into(), mesh_surface_overlaps.iter().filter(|x| x.steep_carriageway_m2 > 0.0).count());

    let report = AuditReport {
        summary: AuditSummary {
            streetscape_mode,
            sample_step,
            total_entries: w_ss.plan.entries.len(),
            drawn_entries,
            total_nodes: w_ss.plan.nodes.len(),
            total_tiles: active_keys.len(),
            ground_scale: scale,
            counts: counts.clone(),
            unique_street_names_with_bugs: uniq_names.len(),
            unique_ways_with_bugs: uniq_ways.len(),
        },
        clipped_narrow,
        narrow_lanes,
        taper_lines_in_sidewalk,
        miter_buckles,
        junction_bugs,
        mesh_markings_in_sidewalk,
        mesh_sidewalk_in_lanes,
        mesh_buildings_in_lanes,
        mesh_surface_overlaps,
        streetscape_checks,
    };

    if let Some(ref out_path) = json_out {
        let f = std::fs::File::create(out_path)?;
        serde_json::to_writer(std::io::BufWriter::new(f), &report)?;
        println!("Wrote audit report to {out_path} in {:.1}s", t_start.elapsed().as_secs_f64());
    }
    println!("\n=== SF STREET AUDIT SUMMARY (streetscape={streetscape_mode}, sample={sample_step}) ===");
    println!(
        "Drawn runs: {} / {}, Nodes: {}, Tiles scanned: {}",
        drawn_entries, report.summary.total_entries, report.summary.total_nodes, active_keys.len()
    );
    println!(
        "Unique street names with bugs: {}, Unique OSM ways with bugs: {}",
        uniq_names.len(),
        uniq_ways.len()
    );
    for (k, v) in &counts {
        println!("  {k:52} : {v}");
    }
    if !report.streetscape_checks.is_empty() {
        let tot_c: usize = report.streetscape_checks.iter().map(|c| c.corridors_total).sum();
        let tot_sup: usize = report.streetscape_checks.iter().map(|c| c.corridors_suppressed_empty).sum();
        let tot_drop: usize = report.streetscape_checks.iter().map(|c| c.dropped_junctions).sum();
        let tot_nar: usize = report.streetscape_checks.iter().map(|c| c.narrow_lanes).sum();
        let tot_mk: usize = report.streetscape_checks.iter().map(|c| c.markings_outside_carriageway).sum();
        let tot_inv: usize = report.streetscape_checks.iter().map(|c| c.inverted_quads).sum();
        let tot_val: usize = report.streetscape_checks.iter().map(|c| c.validation_errors).sum();
        println!("\n=== EO-STREETSCAPE HARD INVARIANT CHECK ({} WORST SF TILES) ===", report.streetscape_checks.len());
        println!(
            "  Corridors: {tot_c}, suppressed: {tot_sup}, dropped_j: {tot_drop}, narrow_lanes: {tot_nar}, mk_outside: {tot_mk}, inverted: {tot_inv}, total_val_errors: {tot_val}"
        );
    }
    Ok(())
}
