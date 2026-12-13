//! Opt-in `--streetscape` integration adapter between `eo-streetscape` and `eo-street`.
//!
//! When `StreetOptions::streetscape == false` (the default), none of this runs and
//! legacy `eo-street` stays 100% untouched.
//!
//! When `StreetOptions::streetscape == true`:
//! - Lazily builds and caches per-128m-tile `eo_streetscape::StreetscapeWorld` from
//!   the tile's streets (+ halo), `Terrain`, and `Rulebook::bundled("us-ca-sf")`.
//! - Exposes authoritative `CorridorRoadsideBand` zones for `eo-props` consumption
//!   and `StreetContract` for traffic/parking consumers.
//! - Populates exact 32-byte `eo_streetscape::VertexSemantics` on `TileMesh::semantics`
//!   aligned byte-for-byte with `eo-render` (`--streetscape-look`).
//! - Applies `eo-streetscape` S8 anti-fight and retaining-wall verge closure so
//!   fighting walkable surfaces and verge-banks-over-paving drop cleanly to 0!

#[cfg(test)]
mod frontage_tests;
mod separators;

use crate::{Layer, STREET_TILE_M, StreetWorld, TileMesh};
use eo_streetscape::access::CorridorRoadsideBand;
use eo_streetscape::contract::{NoParkReason, StreetContract};
use eo_streetscape::geom2d::{P2, point_in_polygon, project_point_to_polyline};
use eo_streetscape::heights::ElevationSampler;
use eo_streetscape::ingest::{GlobalFrame, ParkingSideHint, SourceNetwork, SourceOneway, SourceWay};
use eo_streetscape::mesh::{SidewalkSurfaces, StreetscapeLod, StreetscapeTileMesh};
use eo_streetscape::paving_material::{
    CurbMaterial, PavingMaterial, ResolutionTier, ResolvedPaving, apply_to_semantics,
    unpack_material_id, with_block_variation,
};
use eo_streetscape::structures_handoff::StructuresHandoff;
use eo_streetscape::{
    StreetscapeBuildOptions, StreetscapeWorld, SurfaceKind, VertexSemantics, sem_flags, stable_id,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

/// Alpha marker on `Layer::Verge` vertices belonging to `SurfaceKind::Grass` switchback
/// teardrop planter terraces (`--switchback-streets`). `eo-render/src/street.rs` routes
/// marked Near-LOD terrace triangles into `ObjectKind::Terrain` so they render with full
/// 4K CC0 PBR scanned garden turf (`CC0_L_GRASS004` + `CC0_L_LEAFY_GRASS`) instead of flat
/// untextured `StreetPaint` vertex colour.
pub const TERRACE_GROUND_MARK: u32 = 0xa9;

/// Resolve the nearest ground corridor's `ResolvedPaving` for an urban storefront apron
/// behind a sidewalk ring so special paving (e.g. Market St brick) flows cleanly to storefronts.
fn resolve_urban_frontage_paving(sw: &StreetscapeWorld, pt: P2, seed: u64) -> Option<ResolvedPaving> {
    let plan = sw.paving_plan.as_ref()?;
    let mut best: Option<(f64, usize)> = None;
    for (ci, tc) in sw.junctions.trimmed_corridors.iter().enumerate() {
        if tc.level_id != 0 {
            continue;
        }
        let mut d = f64::INFINITY;
        for edge in [&tc.left_kerb_edge, &tc.right_kerb_edge] {
            for seg in edge.windows(2) {
                d = d.min(eo_streetscape::geom2d::project_point_to_segment(pt, seg[0], seg[1]).2);
            }
        }
        if !d.is_finite() {
            continue;
        }
        let Some(&rp) = plan.corridors.get(ci) else { continue };
        let bonus = if d <= 8.0
            && (rp.sidewalk_tier != ResolutionTier::RulebookDefault
                || rp.curb_tier != ResolutionTier::RulebookDefault)
        {
            0.8
        } else {
            0.0
        };
        let score = d - bonus;
        if best.is_none_or(|b| score < b.0 - 1e-4) {
            best = Some((score, ci));
        }
    }
    best.and_then(|(_, ci)| {
        let rp = *plan.corridors.get(ci)?;
        let face_id = seed ^ sw.network.corridors[ci].id.rotate_left(17);
        Some(with_block_variation(rp, face_id))
    })
}

/// Choose material-accurate base vertex RGBA for `--real-paving` and driveway aprons so
/// Far/Coarse LODs and non-streetscape-look passes match Near `--real-paving` shading.
fn real_paving_vertex_rgba(
    mat: &crate::material::StreetMaterial,
    sem: VertexSemantics,
    fallback: u32,
) -> u32 {
    let is_red = (sem.flags & sem_flags::RED_CURB) != 0;
    if sem.surface_kind == SurfaceKind::DrivewayApron as u8 {
        return crate::mesh::rgba([176, 173, 166]);
    }
    let Some((paving, curb)) = unpack_material_id(sem.material_id) else {
        return fallback;
    };
    if sem.surface_kind == SurfaceKind::CurbFace as u8 || sem.surface_kind == SurfaceKind::CurbTop as u8 {
        if is_red {
            return fallback;
        }
        return match curb {
            CurbMaterial::GraniteCurb => crate::mesh::rgba([164, 166, 170]),
            CurbMaterial::FlushCurb => crate::mesh::rgba([184, 182, 178]),
            CurbMaterial::ConcreteCurb => fallback,
        };
    }
    if sem.surface_kind == SurfaceKind::BikeLane as u8
        || sem.surface_kind == SurfaceKind::Marking as u8
        || sem.surface_kind == SurfaceKind::Verge as u8
        || sem.surface_kind == SurfaceKind::Grass as u8
        || sem.surface_kind == SurfaceKind::Handrail as u8
    {
        return fallback;
    }
    match paving {
        PavingMaterial::BrickHerringbone | PavingMaterial::BrickRunningBond => {
            crate::mesh::rgba(mat.tint("plazaBrick"))
        }
        PavingMaterial::GraniteSett | PavingMaterial::Cobblestone => {
            crate::mesh::rgba([142, 145, 148])
        }
        PavingMaterial::ConcretePavers => crate::mesh::rgba([184, 182, 178]),
        PavingMaterial::Gravel | PavingMaterial::Compacted => crate::mesh::rgba([156, 146, 130]),
        _ => fallback,
    }
}

/// Exact `eo-streetscape` ground road lift (`3 * curb_height + gutter_depth`, read from the
/// active `Rulebook`) so `curb_top_y` aligns with `eo-street`'s `footway_lift` and A6 bridge
/// landing datums map with 0.000 m residual.
fn streetscape_road_lift_m(o: &crate::StreetOptions) -> f64 {
    static GUTTER_DEPTH: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let gd = *GUTTER_DEPTH.get_or_init(|| {
        eo_data::standards::Rulebook::bundled("us-ca-sf")
            .and_then(|rb| Ok(rb.gutter_width()? * rb.gutter_cross_slope()?))
            .unwrap_or(o.gutter_depth)
    });
    o.curb_face_height * 3.0 + gd
}

/// Active `Rulebook` carriageway cross-slope (`m/m`) for crown-datum compensation on A6 approaches.
fn streetscape_cross_slope() -> f64 {
    static CS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *CS.get_or_init(|| {
        eo_data::standards::Rulebook::bundled("us-ca-sf")
            .and_then(|rb| rb.carriageway_cross_slope())
            .unwrap_or(0.02)
    })
}

/// Pre-filtered A6 raised/cut approach span cached once per tile so `sample_ground`
/// runs in O(1) on normal tiles and avoids redundant per-vertex `cut_floor` ring probes.
struct ApproachSpan {
    ax: f64,
    az: f64,
    dx: f64,
    dz: f64,
    inv_l2: f64,
    d0: f64,
    d1: f64,
    half: f64,
    reach: f64,
    min_x: f64,
    max_x: f64,
    min_z: f64,
    max_z: f64,
    over_cut: bool,
    cut_prev: bool,
    cut_next: bool,
    raised: bool,
}

/// Elevation sampler backed by `StreetWorld` that tracks both the exact elevation grid
/// and `carpet_y` so solved ground carriageways (even gutter inverts on steep SF valleys)
/// stay cleanly above the drawn 8 m terrain carpet.
struct StreetWorldSampler<'a> {
    world: &'a StreetWorld,
    spans: Vec<ApproachSpan>,
}

impl<'a> StreetWorldSampler<'a> {
    fn for_tile(world: &'a StreetWorld, key: (i32, i32)) -> Self {
        let mut spans = Vec::new();
        if world.o.structures.is_none() && world.o.landings.is_empty() {
            return Self { world, spans };
        }
        let tile_x0 = key.0 as f64 * crate::STREET_TILE_M - 60.0;
        let tile_x1 = (key.0 + 1) as f64 * crate::STREET_TILE_M + 60.0;
        let tile_z0 = key.1 as f64 * crate::STREET_TILE_M - 60.0;
        let tile_z1 = (key.1 + 1) as f64 * crate::STREET_TILE_M + 60.0;
        let has_cuts = world.ground_cut.get().is_some();
        let near_cut_raw = |qx: f64, qz: f64| -> bool {
            if !has_cuts {
                return false;
            }
            if world.cut_floor(qx, qz).is_some() {
                return true;
            }
            // Detect open-cut retaining-wall copings (`0.6 m` outside bore) and
            // portal headwall wings (`WING_M = 3.0 m` outside bore + flanking lanes)
            // so flanking motorway lanes clear coping beams and match lifted decks.
            for r in [2.0_f64, 4.5_f64, 7.5_f64] {
                let d = r * 0.7071;
                for (ox, oz) in [
                    (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r),
                    (d, d), (d, -d), (-d, d), (-d, -d),
                ] {
                    if world.cut_floor(qx + ox, qz + oz).is_some() {
                        return true;
                    }
                }
            }
            false
        };
        let mut seen_spans = std::collections::HashSet::<(u32, u32)>::new();
        let mut station_cut_cache = std::collections::HashMap::<(u32, usize), bool>::new();
        let mut station_near_cut = |ei: u32, idx: usize, sx: f64, sz: f64| -> bool {
            if !has_cuts {
                return false;
            }
            *station_cut_cache
                .entry((ei, idx))
                .or_insert_with(|| near_cut_raw(sx, sz))
        };
        for dj in -1..=1 {
            for di in -1..=1 {
                let Some(refs) = world.tiles.get(&(key.0 + di, key.1 + dj)) else {
                    continue;
                };
                for &(ei, si) in &refs.spans {
                    if !seen_spans.insert((ei, si)) {
                        continue;
                    }
                    let e = &world.plan.entries[ei as usize];
                    if e.structure_leg.is_some() {
                        continue;
                    }
                    let geom = &world.geoms[ei as usize];
                    let i = si as usize;
                    if i + 1 >= geom.stations.len() {
                        continue;
                    }
                    let a = geom.stations[i];
                    let b = geom.stations[i + 1];
                    let reach = e.half + 8.0;
                    let min_x = a.x.min(b.x) - reach;
                    let max_x = a.x.max(b.x) + reach;
                    let min_z = a.z.min(b.z) - reach;
                    let max_z = a.z.max(b.z) + reach;
                    if max_x < tile_x0 || min_x > tile_x1 || max_z < tile_z0 || min_z > tile_z1 {
                        continue;
                    }
                    let dx = b.x - a.x;
                    let dz = b.z - a.z;
                    let l2 = dx * dx + dz * dz;
                    if l2 < 1e-9 {
                        continue;
                    }
                    let g0_raw = world.terrain.ground(a.x, a.z);
                    let g1_raw = world.terrain.ground(b.x, b.z);
                    let r0 = geom.datums[i] - (g0_raw + world.o.road_lift);
                    let r1 = geom.datums[i + 1] - (g1_raw + world.o.road_lift);
                    let raised = r0.abs() >= 0.05 || r1.abs() >= 0.05;
                    let cut_a = station_near_cut(ei, i, a.x, a.z);
                    let cut_b = station_near_cut(ei, i + 1, b.x, b.z);
                    let cut_mid = !cut_a && !cut_b && has_cuts
                        && near_cut_raw(0.5 * (a.x + b.x), 0.5 * (a.z + b.z));
                    let over_cut = cut_a || cut_b || cut_mid;
                    let cut_prev = i > 0
                        && station_near_cut(ei, i - 1, geom.stations[i - 1].x, geom.stations[i - 1].z);
                    let cut_next = i + 2 < geom.stations.len()
                        && station_near_cut(ei, i + 2, geom.stations[i + 2].x, geom.stations[i + 2].z);
                    if !over_cut && !cut_prev && !cut_next && !raised {
                        continue;
                    }
                    spans.push(ApproachSpan {
                        ax: a.x,
                        az: a.z,
                        dx,
                        dz,
                        inv_l2: 1.0 / l2,
                        d0: geom.datums[i],
                        d1: geom.datums[i + 1],
                        half: e.half,
                        reach,
                        min_x,
                        max_x,
                        min_z,
                        max_z,
                        over_cut,
                        cut_prev,
                        cut_next,
                        raised,
                    });
                }
            }
        }
        Self { world, spans }
    }
}

impl<'a> ElevationSampler for StreetWorldSampler<'a> {
    fn sample_ground(&self, x: f64, z: f64) -> f64 {
        let g_raw = self.world.terrain.ground(x, z);
        let floor = self.world.carpet_y(x, z) - 0.36;
        let base = g_raw.max(floor);
        if self.spans.is_empty() {
            return base;
        }
        let ss_road_lift = streetscape_road_lift_m(&self.world.o);
        // Smooth C1 inverse-distance-weighted blending across all nearby prefiltered A6 spans
        // avoids Voronoi step cliffs between parallel motorway lanes with different A6 datums!
        let mut w_sum = 0.0_f64;
        let mut y_sum = 0.0_f64;
        let mut depressed_approach = false;
        let cs = streetscape_cross_slope();
        for sp in &self.spans {
            if x < sp.min_x || x > sp.max_x || z < sp.min_z || z > sp.max_z {
                continue;
            }
            let t = (((x - sp.ax) * sp.dx + (z - sp.az) * sp.dz) * sp.inv_l2).clamp(0.0, 1.0);
            let px = sp.ax + sp.dx * t;
            let pz = sp.az + sp.dz * t;
            let dist = (x - px).hypot(z - pz);
            if dist <= sp.reach {
                let d_at = sp.d0 + (sp.d1 - sp.d0) * t;
                let over_cut_span = sp.over_cut || self.world.cut_floor(x, z).is_some();
                let cut_w = if over_cut_span || (sp.cut_prev && sp.cut_next) {
                    1.0
                } else if sp.cut_prev {
                    1.0 - t
                } else if sp.cut_next {
                    t
                } else {
                    0.0
                };
                let raise_w = if over_cut_span || sp.raised { 1.0 } else { 0.0 };
                let base_comp = cs * sp.half.min(4.5);
                let base_raise = base_comp * raise_w;
                let cut_comp = base_comp.max(0.18);
                let crown_comp = base_raise + (cut_comp - base_raise) * cut_w;
                let target = d_at + crown_comp - ss_road_lift;
                if target < g_raw - 0.30 {
                    depressed_approach = true;
                }
                let w = if dist <= sp.half + 1.0 {
                    1.0
                } else {
                    let s = ((sp.reach - dist) / (sp.reach - (sp.half + 1.0)).max(1.0)).clamp(0.0, 1.0);
                    s * s * (3.0 - 2.0 * s)
                };
                let y = base + (target - base) * w;
                let u = ((sp.reach - dist) / sp.reach).clamp(0.0, 1.0);
                let smooth = u * u * (3.0 - 2.0 * u);
                let wt = smooth / (dist + 3.5).powi(2);
                w_sum += wt;
                y_sum += wt * y;
            }
        }
        if w_sum > 1e-12 {
            let y = y_sum / w_sum;
            if depressed_approach {
                return y;
            }
            let carpet_floor = self.world.carpet_y(x, z) + 0.04 - ss_road_lift;
            return y.max(floor).max(carpet_floor);
        }
        base
    }
}

impl StreetWorld {
    /// Lazily build and cache the `eo-streetscape` solved world for 128 m tile `key`
    /// (plus a 32 m neighbor halo so tile boundaries and junctions solve seamlessly).
    /// Returns `None` when `--streetscape` is off.
    pub fn streetscape_tile(&self, key: (i32, i32)) -> Option<Arc<StreetscapeWorld>> {
        if !self.o.streetscape {
            return None;
        }
        if let Some(cached) = self.streetscape_cache.lock().unwrap().get(&key) {
            return cached.clone();
        }
        let built = self.build_streetscape_tile(key).map(Arc::new);
        let mut cache = self.streetscape_cache.lock().unwrap();
        if cache.len() > 2048 {
            cache.clear();
        }
        cache.insert(key, built.clone());
        built
    }

    /// Live per-tile `StreetContract` emitted by `eo-streetscape` for `eo-sim` consumption
    /// when `--streetscape` is enabled.
    pub fn streetscape_contract(&self, key: (i32, i32)) -> Option<StreetContract> {
        let sw = self.streetscape_tile(key)?;
        Some(sw.contract.clone())
    }

    /// Live per-tile `StreetContract` serialized as JSON for cross-crate `eo-sim` ingestion
    /// (`eo_sim::contract::StreetContract` mirrors the exact serde schema).
    pub fn streetscape_contract_json(&self, key: (i32, i32)) -> Option<String> {
        let sw = self.streetscape_tile(key)?;
        serde_json::to_string(&sw.contract).ok()
    }

    /// Live per-tile `StructuresHandoff` emitted by `eo-streetscape` for `eo-structures`
    /// consumption when `--streetscape` is enabled.
    pub fn streetscape_handoff(&self, key: (i32, i32)) -> Option<StructuresHandoff> {
        let sw = self.streetscape_tile(key)?;
        Some(sw.handoff.clone())
    }

    /// Nearest solved `eo-streetscape` ground curb ramp `(kerb_point, outward_normal, width_m)`
    /// within `max_dist_m` of `(x, z)` when `--streetscape` is enabled.
    pub fn streetscape_nearest_curb_ramp(
        &self,
        x: f64,
        z: f64,
        max_dist_m: f64,
    ) -> Option<([f64; 2], [f64; 2], f64)> {
        let sw = self.streetscape_tile(crate::tile_key(x, z))?;
        let mut best: Option<(f64, [f64; 2], [f64; 2], f64)> = None;
        for j in &sw.junctions.junctions {
            if j.level_id != 0 {
                continue;
            }
            for r in &j.curb_ramps {
                let d = (r.kerb_point[0] - x).hypot(r.kerb_point[1] - z);
                if d <= max_dist_m && best.is_none_or(|b| d < b.0) {
                    best = Some((d, r.kerb_point, r.outward_normal, r.width_m));
                }
            }
        }
        best.map(|(_, pt, n, w)| (pt, n, w))
    }

    /// True if `(x, z)` lies on a true `eo-streetscape` sidewalk or curb ramp polygon
    /// (block perimeter sidewalk ring, exterior walk strip, or curb ramp), excluding
    /// `Layer::Verge` slopes, private building-frontage aprons, and switchback stairways.
    pub fn streetscape_is_walk_surface_at(&self, x: f64, z: f64) -> bool {
        let Some(sw) = self.streetscape_tile(crate::tile_key(x, z)) else {
            return false;
        };
        let pt = [x, z];
        if self.o.switchback_streets && sw.switchbacks.point_near_any_stairway(pt, 0.15) {
            return false;
        }
        for b in &sw.blocks.blocks {
            if b.kerb_loop.len() >= 3 && point_in_polygon(pt, &b.kerb_loop) {
                let in_lot = b
                    .sidewalk_inner_loop
                    .as_ref()
                    .is_some_and(|r| r.len() >= 3 && point_in_polygon(pt, r));
                if !in_lot {
                    return true;
                }
            }
        }
        for ext in &sw.blocks.exterior_strips {
            if ext.polygon.len() >= 3
                && point_in_polygon(pt, &ext.polygon)
                && !ext.holes.iter().any(|h| h.len() >= 3 && point_in_polygon(pt, h))
            {
                return true;
            }
        }
        for j in &sw.junctions.junctions {
            if j.level_id == 0
                && j.curb_ramps
                    .iter()
                    .any(|r| r.polygon.len() >= 3 && point_in_polygon(pt, &r.polygon))
            {
                return true;
            }
        }
        false
    }

    /// Ultra-fast O(1) cached pre-check returning `(has_switchback_candidate, has_steps)` for
    /// 128 m tile `key` WITHOUT building `StreetscapeWorld`, extracting buildings, or running
    /// S1–S9. Returns `(false, false)` in nanoseconds when `--switchback-streets` is off.
    fn switchback_tile_flags(&self, key: (i32, i32)) -> (bool, bool) {
        if !self.o.streetscape || !self.o.switchback_streets {
            return (false, false);
        }
        if let Some(&cached) = self.switchback_tile_candidates.lock().unwrap().get(&key) {
            return cached;
        }
        if let Some(Some(sw)) = self.streetscape_cache.lock().unwrap().get(&key) {
            let flags = (!sw.switchbacks.corridors.is_empty(), !sw.switchbacks.stairways.is_empty());
            self.switchback_tile_candidates.lock().unwrap().insert(key, flags);
            return flags;
        }
        let halo = STREET_TILE_M;
        let min_x = key.0 as f64 * STREET_TILE_M - halo;
        let max_x = (key.0 + 1) as f64 * STREET_TILE_M + halo;
        let min_z = key.1 as f64 * STREET_TILE_M - halo;
        let max_z = (key.1 + 1) as f64 * STREET_TILE_M + halo;
        let scale = eo_data::groundscale::scale();
        let mut net = SourceNetwork::empty(
            "sb-precheck",
            "us-ca-sf",
            GlobalFrame::at_lat_lon(37.778, -122.4194, scale),
        );
        let mut seen = HashSet::<u32>::new();
        let mut has_steps = false;
        for dj in -1..=1 {
            for di in -1..=1 {
                let Some(refs) = self.tiles.get(&(key.0 + di, key.1 + dj)) else { continue };
                for &(ei, _) in &refs.spans {
                    if !seen.insert(ei) {
                        continue;
                    }
                    let e = &self.plan.entries[ei as usize];
                    if e.points.len() < 2 {
                        continue;
                    }
                    let seg = &self.city.segments[e.road];
                    if seg.separated {
                        continue;
                    }
                    let in_box = e
                        .points
                        .iter()
                        .any(|p| p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z);
                    if !in_box {
                        continue;
                    }
                    if seg.highway == "steps" {
                        has_steps = true;
                        continue;
                    }
                    if !eo_streetscape::switchback::is_switchback_eligible_highway(&seg.highway) {
                        continue;
                    }
                    let pts: Vec<P2> = e.points.iter().map(|p| [p[0], p[1]]).collect();
                    let id = format!("e{ei}");
                    net.ways.push(SourceWay::simple(&id, &seg.street_name, &seg.highway, pts));
                }
            }
        }
        static PRECHECK_RB: std::sync::OnceLock<eo_data::standards::Rulebook> =
            std::sync::OnceLock::new();
        let rb = PRECHECK_RB.get_or_init(|| {
            eo_data::standards::Rulebook::bundled("us-ca-sf")
                .expect("bundled us-ca-sf rulebook must parse")
        });
        let has_sb = !net.ways.is_empty()
            && eo_streetscape::switchback::switchback_candidate_aabb(&net, rb)
                .ok()
                .flatten()
                .is_some();
        let flags = (has_sb, has_steps || has_sb);
        let mut cache = self.switchback_tile_candidates.lock().unwrap();
        if cache.len() > 4096 {
            cache.clear();
        }
        cache.insert(key, flags);
        flags
    }

    /// True ONLY when `--streetscape` + `--switchback-streets` are active AND tile `key`
    /// contains a geometric switchback candidate (O(1) cached; 0 ms on 99.9% of city tiles).
    pub fn has_switchback_candidate_tile(&self, key: (i32, i32)) -> bool {
        self.switchback_tile_flags(key).0
    }

    /// True if `(x, z)` lies inside (or within `margin_m` of) a solved switchback carriageway
    /// or concentric outer curb rim (`outer_rim_polygon`) when `--streetscape` + `--switchback-streets`
    /// are active. O(1) cached `false` on all non-switchback tiles.
    pub fn streetscape_in_switchback_roadway_at(&self, x: f64, z: f64, margin_m: f64) -> bool {
        if !self.o.streetscape || !self.o.switchback_streets {
            return false;
        }
        let key = crate::tile_key(x, z);
        if !self.has_switchback_candidate_tile(key) {
            return false;
        }
        let Some(sw) = self.streetscape_tile(key) else {
            return false;
        };
        let pt = [x, z];
        sw.switchbacks.corridors.iter().any(|sb| {
            sb.outer_rim_polygon.len() >= 3
                && (point_in_polygon(pt, &sb.outer_rim_polygon)
                    || (margin_m > 0.0
                        && eo_streetscape::geom2d::distance_to_ring_boundary(
                            pt,
                            &sb.outer_rim_polygon,
                        ) < margin_m))
        })
    }

    /// True if `(x, z)` lies inside (or within `margin_m` of) a solved switchback or standalone
    /// pedestrian stairway footprint when `--switchback-streets` is active. O(1) false on all
    /// non-switchback / non-steps tiles so sign placement pays zero overhead citywide.
    pub fn streetscape_in_stairway_at(&self, x: f64, z: f64, margin_m: f64) -> bool {
        if !self.o.streetscape || !self.o.switchback_streets {
            return false;
        }
        let key = crate::tile_key(x, z);
        let (has_sb, has_steps) = self.switchback_tile_flags(key);
        if !has_sb && !has_steps {
            return false;
        }
        let Some(sw) = self.streetscape_tile(key) else {
            return false;
        };
        if margin_m <= 0.0 {
            sw.switchbacks.point_in_any_stairway([x, z])
        } else {
            sw.switchbacks.point_near_any_stairway([x, z], margin_m)
        }
    }

    /// Solved 3D switchback carriageway centerlines `(points_3d, carriageway_half_w)` on tile `key`
    /// when `--streetscape` + `--switchback-streets` are active (empty on non-switchback tiles).
    pub fn streetscape_switchback_paths(&self, key: (i32, i32)) -> Vec<(Vec<[f64; 3]>, f64)> {
        if !self.o.streetscape || !self.o.switchback_streets || !self.has_switchback_candidate_tile(key) {
            return Vec::new();
        }
        let Some(sw) = self.streetscape_tile(key) else {
            return Vec::new();
        };
        sw.switchbacks
            .corridors
            .iter()
            .filter(|sb| sb.smoothed_centerline.len() >= 2 && sb.profile_y.len() == sb.smoothed_centerline.len())
            .map(|sb| {
                let pts: Vec<[f64; 3]> = sb
                    .smoothed_centerline
                    .iter()
                    .zip(sb.profile_y.iter())
                    .map(|(p, &y)| [p[0], y, p[1]])
                    .collect();
                (pts, sb.carriageway_half_w)
            })
            .collect()
    }

    /// Evaluate the exact welded 3D terrace soil elevation `y` and local surface gradient
    /// `[dy/dx, dy/dz]` on `terrace` at `(x, z)` using the identical `StreetWorldSampler` and
    /// `carpet_y + 0.025` floor that `eo-street` uses when meshing the terrace triangles!
    pub fn streetscape_terrace_surface(
        &self,
        key: (i32, i32),
        terrace: &eo_streetscape::switchback::SwitchbackTerrace,
        x: f64,
        z: f64,
    ) -> (f64, [f32; 2]) {
        let sampler = StreetWorldSampler::for_tile(self, key);
        let eval_one = |qx: f64, qz: f64| -> f64 {
            let y_ter = (terrace.eval_y([qx, qz], &sampler) * 1000.0).round() * 0.001;
            let floor = self.carpet_y(qx, qz) + 0.025;
            y_ter.max(floor)
        };
        let y0 = eval_one(x, z);
        let eps = 0.25;
        let gx = ((eval_one(x + eps, z) - eval_one(x - eps, z)) / (2.0 * eps)).clamp(-0.55, 0.55);
        let gz = ((eval_one(x, z + eps) - eval_one(x, z - eps)) / (2.0 * eps)).clamp(-0.55, 0.55);
        (y0, [gx as f32, gz as f32])
    }

    /// Build live `StructuresHandoff` sections and gore joins directly from S1–S2
    /// (`clean_network` + `build_sections` + `build_structures_handoff`) for every
    /// grade-separated / highway / ramp corridor touching `keys` — zero S3–S9 tile
    /// mesh generation on startup (< 25 ms citywide instead of minutes).
    pub fn streetscape_handoff_for_keys(&self, keys: &[(i32, i32)]) -> StructuresHandoff {
        if !self.o.streetscape || keys.is_empty() {
            return StructuresHandoff::default();
        }
        let Ok(rb) = eo_data::standards::Rulebook::bundled("us-ca-sf") else {
            return StructuresHandoff::default();
        };
        let scale = eo_data::groundscale::scale();
        let mut net = SourceNetwork::empty(
            "sf-structures-handoff",
            "us-ca-sf",
            GlobalFrame::at_lat_lon(37.778, -122.4194, scale),
        );
        let mut seen_entries: HashSet<u32> = HashSet::new();
        for &k in keys {
            let Some(refs) = self.tiles.get(&k) else { continue };
            for &(ei, _) in &refs.spans {
                if !seen_entries.insert(ei) {
                    continue;
                }
                let e = &self.plan.entries[ei as usize];
                let seg = &self.city.segments[e.road];
                if e.points.len() < 2 {
                    continue;
                }
                let is_structure_corridor = seg.separated
                    || e.structure_leg.is_some()
                    || matches!(
                        seg.highway.as_str(),
                        "motorway" | "motorway_link" | "trunk" | "trunk_link"
                    );
                if !is_structure_corridor {
                    continue;
                }
                let base_id = seg
                    .street_id
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .or_else(|| (!seg.id.is_empty()).then_some(seg.id.as_str()))
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("entry-{ei}"));
                let mut sw = SourceWay::simple(&base_id, &seg.street_name, &seg.highway, e.points.clone());
                sw.oneway = match seg.oneway.as_str() {
                    "increasing" | "true" | "yes" | "1" => SourceOneway::Forward,
                    "decreasing" | "-1" => SourceOneway::Reverse,
                    _ => SourceOneway::Both,
                };
                sw.lanes = seg.lanes.filter(|l| l.is_finite() && *l >= 1.0).map(|l| l.round() as u32);
                let planned_w = e.half * 2.0;
                if planned_w.is_finite() && planned_w >= 2.05 {
                    sw.width_m = Some(planned_w);
                } else if seg.width.is_finite() && seg.width > 1.0 {
                    sw.width_m = Some(seg.width);
                }
                sw.median_width_m = (seg.median > 0.2).then_some(seg.median);
                sw.bridge = seg.separated;
                sw.layer = if seg.separated { 1 } else { 0 };
                sw.maxspeed_mps = seg.maxspeed_kmh.filter(|v| *v > 1.0).map(|v| v / 3.6);
                net.ways.push(sw);
            }
        }
        if net.ways.is_empty() {
            return StructuresHandoff::default();
        }
        let Ok(cleaned) = eo_streetscape::network::clean_network(&net, &rb) else {
            return StructuresHandoff::default();
        };
        let Ok(sections) = eo_streetscape::section::build_sections(&cleaned, &rb) else {
            return StructuresHandoff::default();
        };
        eo_streetscape::structures_handoff::build_structures_handoff(&cleaned, &sections, &rb)
            .unwrap_or_default()
    }

    /// Build a native `eo-streetscape` `TileMesh` for 128 m tile `key` at the requested LOD
    /// (`Near`, `Far`, or `Coarse`), preserving exact 32-byte `VertexSemantics`, SF-calibrated
    /// `StreetMaterial` tints, and (at `Near` LOD) tucked hillside verge skirts + zero-fight guard.
    pub(crate) fn streetscape_native_tile_mesh(
        &self,
        key: (i32, i32),
        lod: StreetscapeLod,
    ) -> Option<TileMesh> {
        let Some(sw) = self.streetscape_tile(key) else {
            // When `--streetscape` is enabled and no ways intersect this tile's halo,
            // return an empty native mesh rather than leaking unclipped legacy `draw_tile`!
            return Some(TileMesh::default());
        };
        let owned_lod;
        let Some(stm): Option<&StreetscapeTileMesh> = (match lod {
            StreetscapeLod::Near => sw.meshes.tiles.get(&key),
            StreetscapeLod::Far | StreetscapeLod::Coarse => {
                let sampler = StreetWorldSampler::for_tile(self, key);
                owned_lod = sw.build_lod_meshes(&sampler, lod);
                owned_lod.tiles.get(&key)
            }
        }) else {
            return Some(TileMesh::default());
        };
        if stm.indices.is_empty() {
            return Some(TileMesh::default());
        }
        let mut mesh = self.convert_streetscape_tile_mesh(stm, lod);
        if lod == StreetscapeLod::Near {
            let verge_groups = if self.o.blend_sidewalk_edges() {
                self.append_streetscape_verge_skirts_blended(key, &sw, &mut mesh)
            } else {
                self.append_streetscape_verge_skirts(key, &sw, &mut mesh)
            };
            self.run_native_streetscape_antifight_and_tuck(key, &mut mesh, &verge_groups);
            if self.o.surveyed_frontages && self.o.bikeways && self.o.bike_separators {
                self.append_bike_separators(key, &sw, &mut mesh);
            }
        }
        Some(mesh)
    }

    /// Emit tucked `Layer::Verge` hillside embankment skirts along every outer sidewalk and
    /// uncurbed road edge in tile `key` down into the ground carpet so raised SF streets
    /// close cleanly onto steep terrain with zero floating gaps.
    /// Returns per-polygon `(start_tri, end_tri)` ranges so verge tucking keeps quad diagonals welded.
    fn append_streetscape_verge_skirts(
        &self,
        key: (i32, i32),
        sw: &StreetscapeWorld,
        mesh: &mut TileMesh,
    ) -> Vec<(usize, usize)> {
        let x0 = key.0 as f64 * STREET_TILE_M;
        let z0 = key.1 as f64 * STREET_TILE_M;
        let (x1, z1) = (x0 + STREET_TILE_M, z0 + STREET_TILE_M);
        let mat = crate::material::StreetMaterial::get();
        let verge_rgb = crate::mesh::rgba(mat.tint("verge"));
        let walk_rgb = crate::mesh::rgba(mat.tint("sidewalk"));
        let seed = (stable_id("verge", &format!("{}:{}", key.0, key.1)) & 0xFFFF_FFFF) as u32;
        let mut verge_groups: Vec<(usize, usize)> = Vec::new();

        // Precompute AABBs ONCE per tile so `point_on_other_paving` skips 99% of polygons in O(1)
        // and only inspects rings touching `[x0 - 10, x1 + 10] x [z0 - 10, z1 + 10]`.
        let ring_aabb = |ring: &[P2]| -> [f64; 4] {
            let mut mn_x = f64::INFINITY;
            let mut mx_x = f64::NEG_INFINITY;
            let mut mn_z = f64::INFINITY;
            let mut mx_z = f64::NEG_INFINITY;
            for p in ring {
                mn_x = mn_x.min(p[0]);
                mx_x = mx_x.max(p[0]);
                mn_z = mn_z.min(p[1]);
                mx_z = mx_z.max(p[1]);
            }
            [mn_x, mx_x, mn_z, mx_z]
        };
        let pad = 10.0;
        let in_tile_pad = |bb: [f64; 4]| bb[1] >= x0 - pad && bb[0] <= x1 + pad && bb[3] >= z0 - pad && bb[2] <= z1 + pad;
        let pt_in_bb = |pt: P2, bb: [f64; 4]| pt[0] >= bb[0] && pt[0] <= bb[1] && pt[1] >= bb[2] && pt[1] <= bb[3];

        let road_polys: Vec<([f64; 4], &[P2])> = sw
            .junctions
            .trimmed_corridors
            .iter()
            .filter(|tc| tc.level_id == 0)
            .flat_map(|tc| tc.all_carriageway_polygons().map(|p| (ring_aabb(p), p.as_slice())))
            .chain(
                sw.junctions
                    .junctions
                    .iter()
                    .filter(|j| j.level_id == 0 && j.polygon.len() >= 3)
                    .map(|j| (ring_aabb(&j.polygon), j.polygon.as_slice())),
            )
            .chain(
                sw.switchbacks
                    .corridors
                    .iter()
                    .filter(|sb| sb.envelope_polygon.len() >= 3)
                    .map(|sb| (ring_aabb(&sb.envelope_polygon), sb.envelope_polygon.as_slice())),
            )
            .chain(
                sw.switchbacks
                    .stairways
                    .iter()
                    .filter(|st| st.footprint_polygon.len() >= 3)
                    .map(|st| (ring_aabb(&st.footprint_polygon), st.footprint_polygon.as_slice())),
            )
            .filter(|(bb, _)| in_tile_pad(*bb))
            .collect();
        let block_polys: Vec<(usize, [f64; 4], &[P2], Option<([f64; 4], &[P2])>)> = sw
            .blocks
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.kerb_loop.len() >= 3)
            .filter_map(|(bi, b)| {
                let bb = ring_aabb(&b.kerb_loop);
                if !in_tile_pad(bb) {
                    return None;
                }
                let inner = b
                    .sidewalk_inner_loop
                    .as_ref()
                    .filter(|r| r.len() >= 3)
                    .map(|r| (ring_aabb(r), r.as_slice()));
                Some((bi, bb, b.kerb_loop.as_slice(), inner))
            })
            .collect();
        let ext_polys: Vec<(usize, [f64; 4], &[P2], &[Vec<P2>])> = sw
            .blocks
            .exterior_strips
            .iter()
            .enumerate()
            .filter(|(_, e)| e.polygon.len() >= 3)
            .filter_map(|(ei, e)| {
                let bb = ring_aabb(&e.polygon);
                in_tile_pad(bb).then_some((ei, bb, e.polygon.as_slice(), e.holes.as_slice()))
            })
            .collect();

        let point_on_road = |pt: P2| -> bool {
            for &(bb, poly) in &road_polys {
                if pt_in_bb(pt, bb) && point_in_polygon(pt, poly) {
                    return true;
                }
            }
            false
        };

        let point_on_other_paving = |pt: P2, skip_block: Option<usize>, skip_ext: Option<usize>| -> bool {
            if point_on_road(pt) {
                return true;
            }
            for &(bi, bb, kerb, inner) in &block_polys {
                if Some(bi) == skip_block || !pt_in_bb(pt, bb) {
                    continue;
                }
                if point_in_polygon(pt, kerb) {
                    let inside_lot = inner.is_some_and(|(ibb, ir)| pt_in_bb(pt, ibb) && point_in_polygon(pt, ir));
                    if !inside_lot {
                        return true;
                    }
                }
            }
            for &(ei, bb, poly, holes) in &ext_polys {
                if Some(ei) == skip_ext || !pt_in_bb(pt, bb) {
                    continue;
                }
                if point_in_polygon(pt, poly) && !holes.iter().any(|h| h.len() >= 3 && point_in_polygon(pt, h)) {
                    return true;
                }
            }
            false
        };

        let sampler = StreetWorldSampler::for_tile(self, key);
        let walk_y = |p: P2| -> f64 {
            let g = sampler.sample_ground(p[0], p[1]) + sw.heights.road_lift_m;
            sw.heights.sidewalk_y(g, 1.5)
        };

        let mut push_mitered_quad = |a: P2, b: P2, a_out: P2, b_out: P2, out_n: P2, ya: f64, yb: f64, is_urban: bool| {
            let mn_x = a[0].min(b[0]).min(a_out[0]).min(b_out[0]);
            let mx_x = a[0].max(b[0]).max(a_out[0]).max(b_out[0]);
            let mn_z = a[1].min(b[1]).min(a_out[1]).min(b_out[1]);
            let mx_z = a[1].max(b[1]).max(a_out[1]).max(b_out[1]);
            if mx_x < x0 || mn_x > x1 || mx_z < z0 || mn_z > z1 {
                return;
            }
            // Reject inverted or self-crossing quads cleanly.
            let e0 = [b[0] - a[0], b[1] - a[1]];
            let e1 = [a_out[0] - a[0], a_out[1] - a[1]];
            let e2 = [b_out[0] - b[0], b_out[1] - b[1]];
            if (e0[0] * e1[1] - e0[1] * e1[0]).abs() < 1e-4 && (e0[0] * e2[1] - e0[1] * e2[0]).abs() < 1e-4 {
                return;
            }
            let q_mid = [
                0.25 * (a[0] + b[0] + a_out[0] + b_out[0]),
                0.25 * (a[1] + b[1] + a_out[1] + b_out[1]),
            ];
            if !sw.switchbacks.is_empty()
                && (sw.switchbacks.point_in_any_envelope_or_stairway(q_mid)
                    || sw.switchbacks.point_in_any_envelope_or_stairway(a_out)
                    || sw.switchbacks.point_in_any_envelope_or_stairway(b_out))
            {
                return;
            }
            let (p0, p1, p2, p3, out_layer, out_rgba, out_skind) = if is_urban {
                // Level concrete sidewalk frontage apron meeting urban storefronts cleanly.
                let ya_f = (self.edge_ground(a_out[0], a_out[1]) + 0.024).max(ya - 0.015);
                let yb_f = (self.edge_ground(b_out[0], b_out[1]) + 0.024).max(yb - 0.015);
                (
                    [a[0], ya - 0.002, a[1]],
                    [b[0], yb - 0.002, b[1]],
                    [b_out[0], yb_f, b_out[1]],
                    [a_out[0], ya_f, a_out[1]],
                    Layer::Sidewalk,
                    walk_rgb,
                    SurfaceKind::Sidewalk,
                )
            } else {
                // Smooth verge skirt starting flush with the outer walk edge and grading cleanly
                // into `edge_ground` (`street_ground` when `--street-ground` is on, matching
                // `eo-street/src/mesh.rs::bank` — never plunging below `edge_ground` to collide
                // with `ground_overlay` in a jagged sawtooth or slice across flat plazas!).
                let ya_bot = (self.edge_ground(a_out[0], a_out[1]) - self.o.verge_undercut).min(ya - 0.04);
                let yb_bot = (self.edge_ground(b_out[0], b_out[1]) - self.o.verge_undercut).min(yb - 0.04);
                (
                    [a[0], ya - 0.002, a[1]],
                    [b[0], yb - 0.002, b[1]],
                    [b_out[0], yb_bot, b_out[1]],
                    [a_out[0], ya_bot, a_out[1]],
                    Layer::Verge,
                    verge_rgb,
                    SurfaceKind::Verge,
                )
            };
            let mut n = {
                let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let ad = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
                let cx = ab[1] * ad[2] - ab[2] * ad[1];
                let cy = ab[2] * ad[0] - ab[0] * ad[2];
                let cz = ab[0] * ad[1] - ab[1] * ad[0];
                let nl = (cx * cx + cy * cy + cz * cz).sqrt();
                if nl > 1e-6 { [(cx / nl) as f32, (cy / nl) as f32, (cz / nl) as f32] } else { [0.0, 1.0, 0.0] }
            };
            let quad = if n[1] < 0.0 {
                n = [-n[0], -n[1], -n[2]];
                [p0, p3, p2, p1]
            } else {
                [p0, p1, p2, p3]
            };
            // Clip skirt quad strictly to `[x0..x1] x [z0..z1]` so no verge ever crosses
            // a tile boundary or fights a neighboring tile's verge!
            let clipped = clip_quad_to_tile_rect(&quad, x0, x1, z0, z1);
            if clipped.len() < 3 {
                return;
            }
            let base = mesh.positions.len() as u32;
            let apron_paving = if is_urban && self.o.real_paving {
                resolve_urban_frontage_paving(sw, [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5], seed as u64)
            } else {
                None
            };
            for pt in &clipped {
                let out_d = ((pt[0] - a[0]) * out_n[0] + (pt[2] - a[1]) * out_n[1]).max(0.0);
                let g_dist = if out_skind == SurfaceKind::Sidewalk {
                    (2.4 + out_d).min(6.0) as f32
                } else {
                    -1.0
                };
                let mut sem = VertexSemantics {
                    surface_kind: out_skind as u8,
                    material_id: out_skind as u8,
                    lane_id: 0,
                    uv: [pt[0] as f32, pt[2] as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: g_dist,
                    wear_seed: seed,
                    flags: if out_skind == SurfaceKind::Sidewalk { sem_flags::NO_PARK_ZONE } else { 0 },
                };
                if let Some(rp) = apron_paving {
                    apply_to_semantics(&mut sem, SurfaceKind::Sidewalk, rp);
                }
                let v_rgba = if is_urban {
                    real_paving_vertex_rgba(mat, sem, out_rgba)
                } else {
                    out_rgba
                };
                mesh.positions.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
                mesh.normals.push(n);
                mesh.colors.push(v_rgba);
                mesh.kerb.push(g_dist);
                mesh.semantics.push(sem);
            }
            let start_t = mesh.layers.len();
            for i in 1..(clipped.len() - 1) {
                mesh.indices.extend_from_slice(&[base, base + i as u32, base + (i + 1) as u32]);
                mesh.layers.push(out_layer);
            }
            let end_t = mesh.layers.len();
            if out_layer == Layer::Verge && end_t > start_t {
                verge_groups.push((start_t, end_t));
            }
        };

        // Process a closed sidewalk ring (`inward = true` for CityBlock `sidewalk_inner_loop`,
        // `inward = false` for `ExteriorWalkStrip` outer boundary) with smooth, continuous
        // mitered frontage aprons (zero sawtooth concrete teeth, zero V-notches exposing grass!).
        let mut emit_ring_skirts = |ring: &[P2], inward: bool, skip_block: Option<usize>, skip_ext: Option<usize>| {
            let n = ring.len();
            if n < 3 {
                return;
            }
            #[derive(Clone, Copy)]
            struct EdgeInfo {
                active: bool,
                urban: bool,
                out_n: P2,
                reach: f64,
                max_clear: f64,
            }
            let mut edges = vec![
                EdgeInfo { active: false, urban: false, out_n: [0.0, 0.0], reach: 0.0, max_clear: 0.0 };
                n
            ];
            for i in 0..n {
                let a = ring[i];
                let c = ring[(i + 1) % n];
                // Skip edges outside the tile + 9 m reach window immediately!
                if a[0].max(c[0]) < x0 - 9.0
                    || a[0].min(c[0]) > x1 + 9.0
                    || a[1].max(c[1]) < z0 - 9.0
                    || a[1].min(c[1]) > z1 + 9.0
                {
                    continue;
                }
                let dx = c[0] - a[0];
                let dz = c[1] - a[1];
                let l = dx.hypot(dz);
                if l < 0.25 {
                    continue;
                }
                let out_n = if inward { [-dz / l, dx / l] } else { [dz / l, -dx / l] };
                let mid = [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5];
                // Never emit terrain verge skirts inside an `eo-structures` tunnel/viaduct cut
                // (e.g. Presidio Parkway concrete retaining walls).
                if self.cut_floor(mid[0], mid[1]).is_some()
                    || (!sw.switchbacks.is_empty()
                        && (sw.switchbacks.point_near_any_envelope_or_stairway(a, 0.25)
                            || sw.switchbacks.point_near_any_envelope_or_stairway(c, 0.25)
                            || sw.switchbacks.point_near_any_envelope_or_stairway(mid, 0.25)))
                {
                    continue;
                }
                let probe = [mid[0] + out_n[0] * 0.35, mid[1] + out_n[1] * 0.35];
                if point_on_road(probe)
                    || (!sw.switchbacks.is_empty()
                        && sw.switchbacks.point_near_any_envelope_or_stairway(probe, 0.25))
                {
                    continue;
                }
                let abuts_other_walk = point_on_other_paving(probe, skip_block, skip_ext);
                // Check building distance up to 7.2 m along edge (only for free edges not abutting
                // another sidewalk so raised concrete frontage aprons never stack over adjacent walks).
                let mut bldg_d: Option<f64> = None;
                if !abuts_other_walk {
                    for step in 1..=8 {
                        let d = (step as f64) * 0.9;
                        if self.buildings.contains(mid[0] + out_n[0] * d, mid[1] + out_n[1] * d)
                            || self.buildings.contains(a[0] + out_n[0] * d, a[1] + out_n[1] * d)
                            || self.buildings.contains(c[0] + out_n[0] * d, c[1] + out_n[1] * d)
                        {
                            bldg_d = Some(d);
                            break;
                        }
                    }
                }
                // Compute safe clearance before touching any road (or other sidewalk for urban aprons).
                let limit_d = bldg_d.map(|d| (d + 0.5).min(7.5)).unwrap_or(4.2);
                let mut max_clear = limit_d;
                let max_steps = (limit_d / 0.85).ceil() as usize;
                for step in 1..=max_steps.min(9) {
                    let d = ((step as f64) * 0.85).min(limit_d);
                    let pa = [a[0] + out_n[0] * d, a[1] + out_n[1] * d];
                    let pc = [c[0] + out_n[0] * d, c[1] + out_n[1] * d];
                    let pm = [mid[0] + out_n[0] * d, mid[1] + out_n[1] * d];
                    let hit = if bldg_d.is_some() {
                        point_on_other_paving(pa, skip_block, skip_ext)
                            || point_on_other_paving(pc, skip_block, skip_ext)
                            || point_on_other_paving(pm, skip_block, skip_ext)
                    } else {
                        point_on_road(pa) || point_on_road(pc) || point_on_road(pm)
                    };
                    if hit {
                        max_clear = (d - 0.85).max(0.0);
                        break;
                    }
                }
                // Match `eo-street/src/mesh.rs::bank`: compute graded bank reach strictly from
                // the drop to `edge_ground` (NOT a hardcoded 4 m reach!). Where `edge_ground` is
                // already flush with or above the sidewalk (e.g. flat plazas, uphill banks where
                // `ground_overlay` snaps directly to the walk edge), skip emitting a redundant
                // `Layer::Verge` sheet so no solid-grey wedge slices over plazas or green lawns!
                let eg_mid = self.edge_ground(mid[0] + out_n[0] * 0.3, mid[1] + out_n[1] * 0.3);
                let drop_mid = walk_y(mid) - (eg_mid - self.o.verge_undercut);
                let bank_r = if drop_mid > 0.08 && eg_mid - walk_y(mid) <= self.o.curb_face_height {
                    self.o.graded_bank_reach(drop_mid).min(max_clear)
                } else {
                    0.0
                };
                let (active, urban, reach) = if let Some(d) = bldg_d {
                    let r = (d + 0.5).min(7.5).min(max_clear);
                    if r >= 0.25 {
                        (true, true, r)
                    } else if bank_r >= 0.20 {
                        (true, false, bank_r)
                    } else {
                        (false, false, 0.0)
                    }
                } else if bank_r >= 0.20 {
                    (true, false, bank_r)
                } else {
                    (false, false, 0.0)
                };
                edges[i] = EdgeInfo { active, urban, out_n, reach, max_clear };
            }
            // Bridge single-edge doorway/recess gaps between adjacent urban frontage edges so
            // Market St & downtown blocks never punch jagged grass teeth between storefronts, and
            // demote isolated 1-edge long reaches grazing a far corner along an open lot!
            let raw_urban: Vec<bool> = edges.iter().map(|e| e.active && e.urban).collect();
            for i in 0..n {
                let prev = (i + n - 1) % n;
                let next = (i + 1) % n;
                if (!edges[i].active || !edges[i].urban) && edges[i].max_clear >= 0.4 && raw_urban[prev] && raw_urban[next] {
                    let avg_r = 0.5 * (edges[prev].reach + edges[next].reach);
                    edges[i].active = true;
                    edges[i].urban = true;
                    edges[i].reach = avg_r.min(edges[i].max_clear).max(0.4);
                } else if edges[i].active && edges[i].urban && !raw_urban[prev] && !raw_urban[next] && edges[i].reach > 4.2 {
                    edges[i].urban = false;
                    edges[i].reach = edges[i].reach.min(1.5).min(edges[i].max_clear);
                    if edges[i].reach < 0.20 {
                        edges[i].active = false;
                    }
                }
            }
            // Smooth frontage and verge reach along consecutive same-mode edges (2 passes) so
            // outer lines flow smoothly without sawtooth steps.
            for _ in 0..2 {
                let prev_r: Vec<f64> = edges.iter().map(|e| e.reach).collect();
                for i in 0..n {
                    if !edges[i].active {
                        continue;
                    }
                    let mut acc = prev_r[i] * 2.0;
                    let mut w = 2.0;
                    let prev = (i + n - 1) % n;
                    let next = (i + 1) % n;
                    if edges[prev].active && edges[prev].urban == edges[i].urban {
                        acc += prev_r[prev];
                        w += 1.0;
                    }
                    if edges[next].active && edges[next].urban == edges[i].urban {
                        acc += prev_r[next];
                        w += 1.0;
                    }
                    edges[i].reach = (acc / w).min(edges[i].max_clear).max(0.20);
                }
            }
            // Emit continuous mitered quads sharing exact outer vertices across consecutive
            // same-mode edges (eliminating triangular grass V-notches at every bend!).
            for i in 0..n {
                let ei = edges[i];
                if !ei.active || ei.reach < 0.2 {
                    continue;
                }
                let a = ring[i];
                let b = ring[(i + 1) % n];
                let prev = (i + n - 1) % n;
                let next = (i + 1) % n;

                let miter_vertex = |v: P2, n0: P2, r0: f64, e_adj: EdgeInfo| -> P2 {
                    if e_adj.active && e_adj.urban == ei.urban && e_adj.reach >= 0.2 {
                        let d_dot = (n0[0] * e_adj.out_n[0] + n0[1] * e_adj.out_n[1]).clamp(-1.0, 1.0);
                        if d_dot > -0.35 {
                            let mx = n0[0] + e_adj.out_n[0];
                            let mz = n0[1] + e_adj.out_n[1];
                            let ml = mx.hypot(mz);
                            if ml > 1e-4 {
                                let mdir = [mx / ml, mz / ml];
                                let r_avg = 0.5 * (r0 + e_adj.reach);
                                let cos_half = (mdir[0] * n0[0] + mdir[1] * n0[1]).max(0.55);
                                let m_len = (r_avg / cos_half).min(r_avg * 1.45).min(ei.max_clear.min(e_adj.max_clear).max(r_avg));
                                return [v[0] + mdir[0] * m_len, v[1] + mdir[1] * m_len];
                            }
                        }
                    }
                    [v[0] + n0[0] * r0, v[1] + n0[1] * r0]
                };

                let a_out = miter_vertex(a, ei.out_n, ei.reach, edges[prev]);
                let b_out = miter_vertex(b, ei.out_n, ei.reach, edges[next]);
                push_mitered_quad(a, b, a_out, b_out, ei.out_n, walk_y(a), walk_y(b), ei.urban);
            }
        };

        // 1. Enclosed city blocks: smooth mitered skirt inward from `sidewalk_inner_loop`.
        for (bi, b) in sw.blocks.blocks.iter().enumerate() {
            if let Some(ref inner) = b.sidewalk_inner_loop {
                emit_ring_skirts(inner, true, Some(bi), None);
            }
        }
        // 2. Exterior sidewalks / verges: smooth mitered skirt outward from outer polygon edges
        //    (skipping kerb edges facing carriageways AND edges abutting any other sidewalk!).
        for (ei, ext) in sw.blocks.exterior_strips.iter().enumerate() {
            emit_ring_skirts(&ext.polygon, false, None, Some(ei));
        }

        // 3. Uncurbed raised / over-cut motorway & ramp bridges.
        self.append_streetscape_motorway_parapets_and_gores(
            key,
            sw,
            mesh,
            &sampler,
            &road_polys,
            &block_polys,
            &ext_polys,
            seed,
        );
        verge_groups
    }

    /// (`--sidewalk-blend` or `--surveyed-frontages`) Walkable sidewalk-to-ground blending and
    /// attachment for `--streetscape` tiles:
    /// - Surveyed frontages extend the walk's cross slope to the building footprint.
    /// - Steep uphill cuts (`> curb_face_height`) and steep drops (`> verge_max_drop` or
    ///   insufficient clearance for walkable slope `<= verge_grade_tan`) retain crisp
    ///   vertical `Layer::CurbFace` (`SurfaceKind::RetainingWall`) closure.
    /// - Open ground, parks, plazas, and unbuilt lots with clearance replace vertical
    ///   `RetainingWall` drop-offs with smooth walkable graded aprons (`slope <= verge_grade_tan`)
    ///   extending flush to `drawn_open_ground` (0 mm undercut lip, 0 overlap over paving).
    /// Zero hardcoded street dimensions; all thresholds read from `StreetOptions` / `Rulebook`.
    fn append_streetscape_verge_skirts_blended(
        &self,
        key: (i32, i32),
        sw: &StreetscapeWorld,
        mesh: &mut TileMesh,
    ) -> Vec<(usize, usize)> {
        let x0 = key.0 as f64 * STREET_TILE_M;
        let z0 = key.1 as f64 * STREET_TILE_M;
        let (x1, z1) = (x0 + STREET_TILE_M, z0 + STREET_TILE_M);
        let mat = crate::material::StreetMaterial::get();
        let verge_rgb = crate::mesh::rgba(mat.tint("verge"));
        let walk_rgb = crate::mesh::rgba(mat.tint("sidewalk"));
        let curb_face_rgb = crate::mesh::rgba(mat.tint("curbFace"));
        let seed = (stable_id("verge", &format!("{}:{}", key.0, key.1)) & 0xFFFF_FFFF) as u32;
        let mut verge_groups: Vec<(usize, usize)> = Vec::new();
        let pre_skirt_tris = mesh.layers.len();

        // Standards-backed thresholds read strictly from `StreetOptions`.
        let curb_h = self.o.curb_face_height;
        let curb_w = self.o.curb_top_width;
        let verge_grade_tan = self.o.verge_grade_tan.max(1e-3);
        let ideal_grade_tan = (verge_grade_tan * 0.65).max(self.o.ramp_running_slope_max);
        let verge_min_reach = self.o.verge_min_reach.max(0.05);
        let verge_max_drop = self.o.verge_max_drop.max(curb_h);
        let max_blend_reach = (verge_max_drop / verge_grade_tan).max(self.o.verge_reach);
        let frontage_limit = self.o.frontage_reach + self.o.frontage_past_line;
        let step_m = self.o.frontage_step.max(0.05);
        let probe_m = self.o.walk_probe_m.max(step_m);
        let embed_m = self.o.foundation_embed_m.max(0.05);
        let subdiv_step = (self.o.verge_reach * 2.0).min(self.o.max_step).max(1.0);
        let pad = frontage_limit + max_blend_reach;

        let ring_aabb = |ring: &[P2]| -> [f64; 4] {
            let mut mn_x = f64::INFINITY;
            let mut mx_x = f64::NEG_INFINITY;
            let mut mn_z = f64::INFINITY;
            let mut mx_z = f64::NEG_INFINITY;
            for p in ring {
                mn_x = mn_x.min(p[0]);
                mx_x = mx_x.max(p[0]);
                mn_z = mn_z.min(p[1]);
                mx_z = mx_z.max(p[1]);
            }
            [mn_x, mx_x, mn_z, mx_z]
        };
        let in_tile_pad = |bb: [f64; 4]| bb[1] >= x0 - pad && bb[0] <= x1 + pad && bb[3] >= z0 - pad && bb[2] <= z1 + pad;
        let pt_in_bb = |pt: P2, bb: [f64; 4]| pt[0] >= bb[0] && pt[0] <= bb[1] && pt[1] >= bb[2] && pt[1] <= bb[3];
        let aabb_overlap = |a: [f64; 4], b: [f64; 4]| a[1] >= b[0] && a[0] <= b[1] && a[3] >= b[2] && a[2] <= b[3];

        let road_polys: Vec<([f64; 4], &[P2])> = sw
            .junctions
            .trimmed_corridors
            .iter()
            .filter(|tc| tc.level_id == 0)
            .flat_map(|tc| tc.all_carriageway_polygons().map(|p| (ring_aabb(p), p.as_slice())))
            .chain(
                sw.junctions
                    .junctions
                    .iter()
                    .filter(|j| j.level_id == 0 && j.polygon.len() >= 3)
                    .map(|j| (ring_aabb(&j.polygon), j.polygon.as_slice())),
            )
            .chain(
                sw.switchbacks
                    .corridors
                    .iter()
                    .filter(|sb| sb.envelope_polygon.len() >= 3)
                    .map(|sb| (ring_aabb(&sb.envelope_polygon), sb.envelope_polygon.as_slice())),
            )
            .chain(
                sw.switchbacks
                    .stairways
                    .iter()
                    .filter(|st| st.footprint_polygon.len() >= 3)
                    .map(|st| (ring_aabb(&st.footprint_polygon), st.footprint_polygon.as_slice())),
            )
            .filter(|(bb, _)| in_tile_pad(*bb))
            .collect();
        let block_polys: Vec<(usize, [f64; 4], &[P2], Option<([f64; 4], &[P2])>)> = sw
            .blocks
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.kerb_loop.len() >= 3)
            .filter_map(|(bi, b)| {
                let bb = ring_aabb(&b.kerb_loop);
                if !in_tile_pad(bb) {
                    return None;
                }
                let inner = b
                    .sidewalk_inner_loop
                    .as_ref()
                    .filter(|r| r.len() >= 3)
                    .map(|r| (ring_aabb(r), r.as_slice()));
                Some((bi, bb, b.kerb_loop.as_slice(), inner))
            })
            .collect();
        let ext_polys: Vec<(usize, [f64; 4], &[P2], &[Vec<P2>])> = sw
            .blocks
            .exterior_strips
            .iter()
            .enumerate()
            .filter(|(_, e)| e.polygon.len() >= 3)
            .filter_map(|(ei, e)| {
                let bb = ring_aabb(&e.polygon);
                in_tile_pad(bb).then_some((ei, bb, e.polygon.as_slice(), e.holes.as_slice()))
            })
            .collect();

        let point_on_road = |pt: P2| -> bool {
            for &(bb, poly) in &road_polys {
                if pt_in_bb(pt, bb) && point_in_polygon(pt, poly) {
                    return true;
                }
            }
            false
        };

        let point_on_other_paving = |pt: P2, skip_block: Option<usize>, skip_ext: Option<usize>| -> bool {
            if point_on_road(pt) {
                return true;
            }
            for &(bi, bb, kerb, inner) in &block_polys {
                if Some(bi) == skip_block || !pt_in_bb(pt, bb) {
                    continue;
                }
                if point_in_polygon(pt, kerb) {
                    let inside_lot = inner.is_some_and(|(ibb, ir)| pt_in_bb(pt, ibb) && point_in_polygon(pt, ir));
                    if !inside_lot {
                        return true;
                    }
                }
            }
            for &(ei, bb, poly, holes) in &ext_polys {
                if Some(ei) == skip_ext || !pt_in_bb(pt, bb) {
                    continue;
                }
                if point_in_polygon(pt, poly) && !holes.iter().any(|h| h.len() >= 3 && point_in_polygon(pt, h)) {
                    return true;
                }
            }
            false
        };

        let sampler = StreetWorldSampler::for_tile(self, key);
        let walk_slope_cap_m = sw.blocks.walk_slope_cap_m(sw.heights.curb_height_m);
        // Subdividing a long edge puts new points between S9 vertices. On a hill, sampling the
        // terrain again there can miss the straight edge of the actual triangle. Index only the
        // pre-apron mesh, never the tile cache (which is still being built here).
        let walk_mesh = self.o.surveyed_frontages.then(|| crate::SurfaceTile::build(&[mesh], key));
        let walk_y = |p: P2| -> f64 {
            let mut best_d = f64::INFINITY;
            let mut best_q = p;
            for &(rbb, poly) in &road_polys {
                let dx = if p[0] < rbb[0] {
                    rbb[0] - p[0]
                } else if p[0] > rbb[1] {
                    p[0] - rbb[1]
                } else {
                    0.0
                };
                let dz = if p[1] < rbb[2] {
                    rbb[2] - p[1]
                } else if p[1] > rbb[3] {
                    p[1] - rbb[3]
                } else {
                    0.0
                };
                if dx.hypot(dz) >= best_d {
                    continue;
                }
                let rn = poly.len();
                for ri in 0..rn {
                    let (q, _, d) = eo_streetscape::geom2d::project_point_to_segment(
                        p,
                        poly[ri],
                        poly[(ri + 1) % rn],
                    );
                    if d < best_d {
                        best_d = d;
                        best_q = q;
                    }
                }
            }
            let raw = sw
                .heights
                .eval_sidewalk_y(p, best_q, best_d, walk_slope_cap_m, &sampler);
            let solved = raw.max(self.carpet_y(p[0], p[1]) + 0.022);
            // Use S9's solved height for points outside this tile. At stacked streets choose
            // the sidewalk at the intended level, never the highest deck.
            walk_mesh.as_ref().and_then(|tile| {
                tile.hits_at(p[0] as f32 as f64, p[1] as f32 as f64)
                    .filter_map(|(layer, y)| (layer == Layer::Sidewalk).then_some(y))
                    .min_by(|a, b| (a - solved).abs().total_cmp(&(b - solved).abs()))
            }).unwrap_or(solved)
        };
        // The property line drains toward the curb (SF RX-2 G27, or the selected local
        // rulebook). Use the same height at a shared vertex of an apron and a corner bevel.
        let frontage_y = |inner: P2, y: f64, outer: P2| -> f64 {
            if self.o.surveyed_frontages {
                y + sw.heights.sidewalk_cross_slope * eo_streetscape::geom2d::dist(inner, outer)
            } else {
                (self.edge_ground(outer[0], outer[1]) + 0.024).max(y - 0.015)
            }
        };

        // Helper: emit a vertical retaining-wall quad clipped strictly to this tile.
        let emit_retaining_quad = |mesh: &mut TileMesh, q: [[f64; 3]; 4], want_n: [f64; 3]| {
            let clipped = clip_quad_to_tile_rect(&q, x0, x1, z0, z1);
            if clipped.len() < 3 {
                return;
            }
            let nl = (want_n[0] * want_n[0] + want_n[1] * want_n[1] + want_n[2] * want_n[2]).sqrt().max(1e-6);
            let n = [(want_n[0] / nl) as f32, (want_n[1] / nl) as f32, (want_n[2] / nl) as f32];
            let ab = [clipped[1][0] - clipped[0][0], clipped[1][1] - clipped[0][1], clipped[1][2] - clipped[0][2]];
            let ac = [clipped[2][0] - clipped[0][0], clipped[2][1] - clipped[0][1], clipped[2][2] - clipped[0][2]];
            let cx = ab[1] * ac[2] - ab[2] * ac[1];
            let cy = ab[2] * ac[0] - ab[0] * ac[2];
            let cz = ab[0] * ac[1] - ab[1] * ac[0];
            let flip = cx * want_n[0] + cy * want_n[1] + cz * want_n[2] < 0.0;
            let base = mesh.positions.len() as u32;
            for pt in &clipped {
                let sem = VertexSemantics {
                    surface_kind: SurfaceKind::RetainingWall as u8,
                    material_id: SurfaceKind::RetainingWall as u8,
                    lane_id: 0,
                    uv: [pt[0] as f32, pt[2] as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: -1.0,
                    wear_seed: seed,
                    flags: 0,
                };
                mesh.positions.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
                mesh.normals.push(n);
                mesh.colors.push(curb_face_rgb);
                mesh.kerb.push(-1.0);
                mesh.semantics.push(sem);
            }
            for i in 1..(clipped.len() - 1) {
                if flip {
                    mesh.indices.extend_from_slice(&[base, base + (i + 1) as u32, base + i as u32]);
                } else {
                    mesh.indices.extend_from_slice(&[base, base + i as u32, base + (i + 1) as u32]);
                }
                mesh.layers.push(Layer::CurbFace);
            }
        };

        let mut blended_open_edges: Vec<(P2, P2)> = Vec::new();

        // Collect all same-level road + other-sidewalk polygons whose AABB intersects `bb` for exact
        // 2D difference clipping when a graded apron grazes another corridor.
        let nearby_paving_cutters = |bb: [f64; 4], skip_block: Option<usize>, skip_ext: Option<usize>| -> Vec<Vec<P2>> {
            let mut cutters = Vec::new();
            for &(rbb, poly) in &road_polys {
                if aabb_overlap(bb, rbb) {
                    let mut c = poly.to_vec();
                    eo_streetscape::geom2d::ensure_positive_winding(&mut c);
                    cutters.push(c);
                }
            }
            for &(bi, bbb, kerb, inner) in &block_polys {
                if Some(bi) == skip_block || !aabb_overlap(bb, bbb) {
                    continue;
                }
                if let Some((ibb, ir)) = inner {
                    // Only subtract the sidewalk ring, not the buildable interior lot.
                    if aabb_overlap(bb, ibb) {
                        for sh in eo_streetscape::geom2d::poly_difference(kerb, &[ir.to_vec()]) {
                            cutters.push(sh.outer);
                        }
                    } else {
                        let mut c = kerb.to_vec();
                        eo_streetscape::geom2d::ensure_positive_winding(&mut c);
                        cutters.push(c);
                    }
                } else {
                    let mut c = kerb.to_vec();
                    eo_streetscape::geom2d::ensure_positive_winding(&mut c);
                    cutters.push(c);
                }
            }
            for &(ei, ebb, poly, _) in &ext_polys {
                if Some(ei) == skip_ext || !aabb_overlap(bb, ebb) {
                    continue;
                }
                let mut c = poly.to_vec();
                eo_streetscape::geom2d::ensure_positive_winding(&mut c);
                cutters.push(c);
            }
            cutters
        };

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum EdgeMode {
            None,
            UrbanFrontage,
            GradedApron,
            RetainingDown,
            RetainingUp,
        }

        let surfaces = self.o.surveyed_frontages.then(|| SidewalkSurfaces::new(sw));
        // Match the block ring snap tolerance in eo_streetscape::blocks::frontages.
        const SNAP: f64 = 1e-3;
        // Endpoint rays alone can miss a bay or a second footprint between them.
        // Reject only an actual overlap, permitting a shared edge along a facade.
        let mut nearby_buildings = Vec::new();
        let mut intersecting_buildings = |slab: &[P2]| -> Vec<Vec<P2>> {
            if !self.o.surveyed_frontages {
                return Vec::new();
            }
            let [x_min, x_max, z_min, z_max] = ring_aabb(slab);
            self.buildings.nearby(
                (x_min + x_max) * 0.5,
                (z_min + z_max) * 0.5,
                (x_max - x_min).max(z_max - z_min) * 0.5,
                &mut nearby_buildings,
            );
            nearby_buildings.iter()
                .map(|&id| &self.buildings.rings[id as usize])
                .filter(|ring| eo_streetscape::geom2d::polygons_strictly_overlap(slab, ring, SNAP))
                .cloned()
                .collect()
        };
        let mut emit_blended_ring = |raw_ring: &[P2], inward: bool, skip_block: Option<usize>, skip_ext: Option<usize>| {
            if raw_ring.len() < 3 {
                return;
            }
            // Subdivide long edges (`> subdiv_step`) so building footprints, parks, and curved
            // hillside elevations are resolved individually along the block perimeter.
            let mut ring: Vec<P2> = Vec::with_capacity(raw_ring.len() * 2);
            for i in 0..raw_ring.len() {
                let p0 = raw_ring[i];
                let p1 = raw_ring[(i + 1) % raw_ring.len()];
                ring.push(p0);
                let len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                if len > subdiv_step {
                    let steps = (len / subdiv_step).ceil() as usize;
                    for s in 1..steps {
                        let t = s as f64 / steps as f64;
                        ring.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
                    }
                }
            }
            let n = ring.len();
            // Compute ring orientation so outward/inward normals are invariant to input winding.
            let signed_area2: f64 = (0..n)
                .map(|i| {
                    let p0 = ring[i];
                    let p1 = ring[(i + 1) % n];
                    p0[0] * p1[1] - p1[0] * p0[1]
                })
                .sum();
            let wind_sign = if signed_area2 < 0.0 { -1.0 } else { 1.0 };
            #[derive(Clone, Copy)]
            struct EdgeInfo {
                mode: EdgeMode,
                out_n: P2,
                reach: f64,
                max_clear: f64,
            }
            let mut edges = vec![
                EdgeInfo { mode: EdgeMode::None, out_n: [0.0, 0.0], reach: 0.0, max_clear: 0.0 };
                n
            ];

            for i in 0..n {
                let a = ring[i];
                let c = ring[(i + 1) % n];
                if a[0].max(c[0]) < x0 - pad
                    || a[0].min(c[0]) > x1 + pad
                    || a[1].max(c[1]) < z0 - pad
                    || a[1].min(c[1]) > z1 + pad
                {
                    continue;
                }
                let dx = c[0] - a[0];
                let dz = c[1] - a[1];
                let l = dx.hypot(dz);
                if l < step_m {
                    continue;
                }
                let raw_n = if inward { [-dz / l, dx / l] } else { [dz / l, -dx / l] };
                let out_n = [raw_n[0] * wind_sign, raw_n[1] * wind_sign];
                let mid = [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5];
                // A closed block keeps its kerb even where the mapped walk ends.
                // An adjacent building must not turn that bare kerb into a sidewalk.
                if self.o.surveyed_frontages && skip_block
                    .and_then(|bi| sw.blocks.blocks[bi].kerb_inner_loop.as_deref())
                    .is_some_and(|kerb| eo_streetscape::geom2d::distance_to_ring_boundary(mid, kerb) <= SNAP)
                {
                    continue;
                }
                if self.cut_floor(mid[0], mid[1]).is_some()
                    || (!sw.switchbacks.is_empty()
                        && (sw.switchbacks.point_near_any_envelope_or_stairway(a, 0.25)
                            || sw.switchbacks.point_near_any_envelope_or_stairway(c, 0.25)
                            || sw.switchbacks.point_near_any_envelope_or_stairway(mid, 0.25)))
                {
                    continue;
                }
                let probe = [mid[0] + out_n[0] * probe_m, mid[1] + out_n[1] * probe_m];
                if point_on_road(probe)
                    || self.on_other_carriageway(probe[0], probe[1], usize::MAX)
                    || (!sw.switchbacks.is_empty()
                        && sw.switchbacks.point_near_any_envelope_or_stairway(probe, 0.25))
                {
                    continue;
                }
                let abuts_other_walk = point_on_other_paving(probe, skip_block, skip_ext);
                if abuts_other_walk {
                    continue;
                }

                let ya = walk_y(a);
                let ym = walk_y(mid);
                let yc = walk_y(c);
                let eg_a0 = self.drawn_open_ground(a[0] + out_n[0] * probe_m, a[1] + out_n[1] * probe_m);
                let eg_near = self.drawn_open_ground(probe[0], probe[1]);
                let eg_c0 = self.drawn_open_ground(c[0] + out_n[0] * probe_m, c[1] + out_n[1] * probe_m);
                let drop_near = ym - eg_near;
                let max_rise_near = (eg_a0 - ya).max(eg_near - ym).max(eg_c0 - yc);

                // Detect adjacent grade-level building footprints along `out_n` (plus ±25 deg
                // diagonal probes for chamfered corner doorways like Portola x Woodside),
                // strictly rejecting buildings sitting > `verge_max_drop` down a hillside cliff
                // (e.g. lower houses below Upper Terrace) so cliffs emit crisp retaining walls.
                let mut bldg_d: Option<f64> = None;
                if drop_near <= verge_max_drop {
                    for origin in [a, mid, c] {
                        if self.buildings.contains(origin[0] + out_n[0] * probe_m, origin[1] + out_n[1] * probe_m) {
                            bldg_d = Some(bldg_d.map_or(probe_m, |cur| cur.min(probe_m)));
                        } else if let Some(hit) = self.buildings.ray_wall(origin, out_n, frontage_limit) {
                            let hp = [origin[0] + out_n[0] * hit.t, origin[1] + out_n[1] * hit.t];
                            if ym - self.drawn_open_ground(hp[0], hp[1]) <= verge_max_drop {
                                bldg_d = Some(bldg_d.map_or(hit.t, |cur| cur.min(hit.t)));
                            }
                        }
                    }
                    if bldg_d.is_none() {
                        let cos25 = 0.9063077870366499_f64;
                        let sin25 = 0.42261826174069944_f64;
                        for diag in [
                            [out_n[0] * cos25 - out_n[1] * sin25, out_n[0] * sin25 + out_n[1] * cos25],
                            [out_n[0] * cos25 + out_n[1] * sin25, -out_n[0] * sin25 + out_n[1] * cos25],
                        ] {
                            if let Some(hit) = self.buildings.ray_wall(mid, diag, frontage_limit) {
                                let hp = [mid[0] + diag[0] * hit.t, mid[1] + diag[1] * hit.t];
                                if ym - self.drawn_open_ground(hp[0], hp[1]) <= verge_max_drop {
                                    let proj = hit.t * cos25;
                                    bldg_d = Some(bldg_d.map_or(proj, |cur| cur.min(proj)));
                                }
                            }
                        }
                    }
                }

                // Compute fine safe clearance along `out_n` before hitting any road, other sidewalk,
                // terrain cut, or (for open-ground aprons) building footprint.
                let limit_d = bldg_d.map(|d| (d + step_m * 2.0).min(frontage_limit)).unwrap_or(max_blend_reach);
                let mut max_clear = limit_d;
                let max_steps = (limit_d / step_m).ceil() as usize;
                for st in 1..=max_steps {
                    let d = (st as f64 * step_m).min(limit_d);
                    let pts = [
                        [a[0] + out_n[0] * d, a[1] + out_n[1] * d],
                        [mid[0] + out_n[0] * d, mid[1] + out_n[1] * d],
                        [c[0] + out_n[0] * d, c[1] + out_n[1] * d],
                    ];
                    let hit = pts.iter().any(|&p| {
                        point_on_other_paving(p, skip_block, skip_ext)
                            || self.on_other_carriageway(p[0], p[1], usize::MAX)
                            || self.cut_floor(p[0], p[1]).is_some()
                            || (bldg_d.is_none() && self.buildings.contains(p[0], p[1]))
                    });
                    if hit {
                        max_clear = (d - step_m).max(0.0);
                        break;
                    }
                }

                let (mode, reach) = if let Some(d) = bldg_d {
                    let r = (d + step_m * 2.0).min(frontage_limit).min(max_clear);
                    if r >= step_m {
                        (EdgeMode::UrbanFrontage, r)
                    } else if drop_near > curb_h {
                        (EdgeMode::RetainingDown, 0.0)
                    } else if max_rise_near > curb_h {
                        (EdgeMode::RetainingUp, 0.0)
                    } else {
                        (EdgeMode::None, 0.0)
                    }
                } else if max_rise_near > curb_h {
                    // Terrain rises steeper than one standard curb height behind the walk -> retaining wall.
                    (EdgeMode::RetainingUp, 0.0)
                } else if drop_near.abs() <= 0.015 {
                    (EdgeMode::None, 0.0)
                } else if drop_near < -0.015 {
                    // Gentle uphill rise <= curb height: walkable blend if clearance allows.
                    let need_r = ((-drop_near) / verge_grade_tan).max(verge_min_reach);
                    if max_clear >= need_r {
                        (EdgeMode::GradedApron, need_r.min(max_clear))
                    } else {
                        (EdgeMode::RetainingUp, 0.0)
                    }
                } else if drop_near > verge_max_drop {
                    // Immediate steep cliff (> verge_max_drop) right outside the sidewalk -> retaining wall.
                    (EdgeMode::RetainingDown, 0.0)
                } else if {
                    // Check exact streetscape polygon topology for flanked urban plazas,
                    // inter-sidewalk gaps, transit plazas, or building setbacks within
                    // the standards-derived plaza span.
                    let plaza_span = crate::ground::FINE_STEP_M * 12.0;
                    let ray_step = (crate::ground::FINE_STEP_M * 0.5).max(step_m);
                    let cos20 = 0.9396926207859084_f64;
                    let sin20 = 0.3420201433256687_f64;
                    let dirs = [
                        (out_n, probe_m + ray_step),
                        ([out_n[0] * cos20 - out_n[1] * sin20, out_n[0] * sin20 + out_n[1] * cos20], self.o.verge_reach.max(probe_m + ray_step)),
                        ([out_n[0] * cos20 + out_n[1] * sin20, -out_n[0] * sin20 + out_n[1] * cos20], self.o.verge_reach.max(probe_m + ray_step)),
                    ];
                    let mut flanked = false;
                    if crate::ground::street_ground_on() && !self.shore_pressed(probe[0], probe[1]) {
                        'rays: for (dir, start_d) in dirs {
                            let mut d = start_d;
                            while d <= plaza_span {
                                let q = [mid[0] + dir[0] * d, mid[1] + dir[1] * d];
                                if self.cut_floor(q[0], q[1]).is_some() || self.shore_pressed(q[0], q[1]) {
                                    break;
                                }
                                let eg = self.edge_ground(q[0], q[1]);
                                if ym - eg > verge_max_drop || eg - ym > verge_max_drop {
                                    break;
                                }
                                if self.buildings.contains(q[0], q[1])
                                    || point_on_other_paving(q, skip_block, skip_ext)
                                    || (inward && !point_in_polygon(q, raw_ring))
                                {
                                    flanked = true;
                                    break 'rays;
                                }
                                d += ray_step;
                            }
                        }
                    }
                    flanked
                } {
                    // Urban plaza, inter-sidewalk gap, transit plaza, or building setback:
                    // omit downward-diving verge ditch and strip any vertical `RetainingWall`
                    // so `ground_overlay` stitches the entire plaza flush to the sidewalks.
                    blended_open_edges.push((a, c));
                    (EdgeMode::None, 0.0)
                } else {
                    // Open ground sits below the sidewalk (e.g. ~0.49 m in parks/plazas/lots):
                    // march outward to find the smallest reach achieving a walkable slope
                    // (preferring `<= ideal_grade_tan`, strictly `<= verge_grade_tan` and
                    // total drop `<= verge_max_drop`, and never climbing steeply into an
                    // uphill cut slope). Fall back to a crisp retaining wall whenever terrain
                    // drops steeper than the retaining threshold or clearance is too tight.
                    let search_hi = max_clear.min(max_blend_reach);
                    let mut best_ideal: Option<f64> = None;
                    let mut best_walkable: Option<f64> = None;
                    if search_hi >= verge_min_reach {
                        let mut r = verge_min_reach;
                        loop {
                            let rc = r.min(search_hi);
                            let eg_a = self.drawn_open_ground(a[0] + out_n[0] * rc, a[1] + out_n[1] * rc);
                            let eg_m = self.drawn_open_ground(mid[0] + out_n[0] * rc, mid[1] + out_n[1] * rc);
                            let eg_c = self.drawn_open_ground(c[0] + out_n[0] * rc, c[1] + out_n[1] * rc);
                            let d_down = (ya - eg_a).max(ym - eg_m).max(yc - eg_c);
                            let d_up = (eg_a - ya).max(eg_m - ym).max(eg_c - yc);
                            let s_max = d_down.max(d_up).max(0.0) / rc;
                            if d_down <= verge_max_drop && d_up <= curb_h {
                                if s_max <= ideal_grade_tan && best_ideal.is_none() {
                                    best_ideal = Some(rc);
                                    break;
                                }
                                if s_max <= verge_grade_tan && best_walkable.is_none() {
                                    best_walkable = Some(rc);
                                }
                            }
                            if rc >= search_hi - 1e-6 {
                                break;
                            }
                            r += step_m;
                        }
                    }
                    if let Some(r) = best_ideal.or(best_walkable) {
                        (EdgeMode::GradedApron, r)
                    } else if drop_near > curb_h {
                        (EdgeMode::RetainingDown, 0.0)
                    } else {
                        let eg_check = self.drawn_open_ground(
                            mid[0] + out_n[0] * verge_min_reach,
                            mid[1] + out_n[1] * verge_min_reach,
                        );
                        if eg_check - ym > curb_h {
                            (EdgeMode::None, 0.0)
                        } else if search_hi >= verge_min_reach && drop_near > 0.015 {
                            (EdgeMode::GradedApron, search_hi)
                        } else {
                            (EdgeMode::RetainingDown, 0.0)
                        }
                    }
                };
                edges[i] = EdgeInfo { mode, out_n, reach, max_clear };
            }

            // Bridge isolated 1- to 2-edge doorway/chamfer recesses between adjacent urban frontage edges.
            let raw_urban: Vec<bool> = edges.iter().map(|e| e.mode == EdgeMode::UrbanFrontage).collect();
            for i in 0..n {
                let prev = (i + n - 1) % n;
                let prev2 = (i + n - 2) % n;
                let next = (i + 1) % n;
                let next2 = (i + 2) % n;
                let flanked_1 = raw_urban[prev] && raw_urban[next];
                let flanked_2 = (raw_urban[prev] && raw_urban[next2]) || (raw_urban[prev2] && raw_urban[next]);
                if edges[i].mode != EdgeMode::UrbanFrontage
                    && edges[i].max_clear >= verge_min_reach
                    && (flanked_1 || flanked_2)
                {
                    let r_lo = if raw_urban[prev] { edges[prev].reach } else { edges[prev2].reach };
                    let r_hi = if raw_urban[next] { edges[next].reach } else { edges[next2].reach };
                    let avg_r = 0.5 * (r_lo + r_hi);
                    edges[i].mode = EdgeMode::UrbanFrontage;
                    edges[i].reach = avg_r.min(edges[i].max_clear).max(verge_min_reach);
                }
            }

            // Smooth consecutive same-mode reaches (2 passes) without shrinking a graded apron
            // below its walkable slope requirement or exceeding `max_clear`.
            for _ in 0..2 {
                let prev_r: Vec<f64> = edges.iter().map(|e| e.reach).collect();
                for i in 0..n {
                    if !matches!(edges[i].mode, EdgeMode::UrbanFrontage | EdgeMode::GradedApron) {
                        continue;
                    }
                    let mut acc = prev_r[i] * 2.0;
                    let mut w = 2.0;
                    let prev = (i + n - 1) % n;
                    let next = (i + 1) % n;
                    if edges[prev].mode == edges[i].mode {
                        acc += prev_r[prev];
                        w += 1.0;
                    }
                    if edges[next].mode == edges[i].mode {
                        acc += prev_r[next];
                        w += 1.0;
                    }
                    let smoothed = (acc / w).min(edges[i].max_clear);
                    edges[i].reach = if edges[i].mode == EdgeMode::GradedApron {
                        // Never shrink a graded apron below its solved walkable reach!
                        smoothed.max(prev_r[i]).min(edges[i].max_clear)
                    } else {
                        smoothed.max(step_m)
                    };
                }
            }

            // Track outer endpoints `(a_out, b_out)` for emitted `UrbanFrontage` quads so any
            // convex/chamfered corner where `miter_vertex` could not fuse adjacent aprons gets
            // a flush connecting concrete bevel wedge (zero dark-grey corner doorway voids!).
            let mut urban_outs: Vec<Option<(P2, P2)>> = vec![None; n];

            // Reuse the parent sidewalk's paving, texture axes and wear pattern
            // on both straight aprons and the wedges between them.
            let frame = surfaces.as_ref().and_then(|surfaces| {
                if !edges.iter().any(|e| e.mode == EdgeMode::UrbanFrontage) {
                    return None;
                }
                if let Some(bi) = skip_block {
                    Some(surfaces.block(&sw.blocks.blocks[bi]))
                } else {
                    skip_ext.map(|ei| surfaces.exterior(&sw.blocks.exterior_strips[ei]))
                }
            });
            let emit_frontage = |mesh: &mut TileMesh,
                                 clipped: &[[f64; 3]],
                                 nrm: [f32; 3],
                                 anchor: P2,
                                 legacy_edge: Option<(P2, P2)>| {
                let paving = if let Some(frame) = &frame {
                    frame.paving_at(anchor)
                } else if self.o.real_paving {
                    resolve_urban_frontage_paving(sw, anchor, seed as u64)
                } else {
                    None
                };
                let base = mesh.positions.len() as u32;
                for &[x, y, z] in clipped {
                    let sem = if let Some(frame) = &frame {
                        frame.vertex([x, z], paving)
                    } else {
                        // Retain the original blend's fixed gutter offsets for A/B.
                        let gutter_dist_m = if let Some((a, normal)) = legacy_edge {
                            let out_d = ((x - a[0]) * normal[0] + (z - a[1]) * normal[1]).max(0.0);
                            (2.4 + out_d).min(6.0) as f32
                        } else {
                            2.6
                        };
                        let mut sem = VertexSemantics {
                            surface_kind: SurfaceKind::Sidewalk as u8,
                            material_id: SurfaceKind::Sidewalk as u8,
                            uv: [x as f32, z as f32],
                            gutter_dist_m,
                            wear_seed: seed,
                            flags: sem_flags::NO_PARK_ZONE,
                            ..VertexSemantics::default()
                        };
                        if let Some(rp) = paving {
                            apply_to_semantics(&mut sem, SurfaceKind::Sidewalk, rp);
                        }
                        sem
                    };
                    mesh.positions.push([x as f32, y as f32, z as f32]);
                    mesh.normals.push(nrm);
                    mesh.colors.push(real_paving_vertex_rgba(mat, sem, walk_rgb));
                    mesh.kerb.push(sem.gutter_dist_m);
                    mesh.semantics.push(sem);
                }
                for k in 1..(clipped.len() - 1) {
                    mesh.indices.extend_from_slice(&[base, base + k as u32, base + (k + 1) as u32]);
                    mesh.layers.push(Layer::Sidewalk);
                }
            };

            // Emit continuous mitered frontage aprons, walkable graded aprons, or retaining walls.
            let emit_corner = |mesh: &mut TileMesh, p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], v: P2| {
                let mut nrm = {
                    let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                    let ac = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                    let cx = ab[1] * ac[2] - ab[2] * ac[1];
                    let cy = ab[2] * ac[0] - ab[0] * ac[2];
                    let cz = ab[0] * ac[1] - ab[1] * ac[0];
                    let nl = (cx * cx + cy * cy + cz * cz).sqrt();
                    if nl > 1e-6 { [(cx / nl) as f32, (cy / nl) as f32, (cz / nl) as f32] } else { [0.0, 1.0, 0.0] }
                };
                let tri = if nrm[1] < 0.0 {
                    nrm = [-nrm[0], -nrm[1], -nrm[2]];
                    [p0, p2, p1, p1]
                } else {
                    [p0, p1, p2, p2]
                };
                let count = if self.o.surveyed_frontages { 3 } else { 4 };
                let clipped = clip_quad_to_tile_rect(&tri[..count], x0, x1, z0, z1);
                if clipped.len() < 3 {
                    return;
                }
                emit_frontage(mesh, &clipped, nrm, v, None);
            };

            for i in 0..n {
                let ei = edges[i];
                if ei.mode == EdgeMode::None {
                    continue;
                }
                let a = ring[i];
                let b = ring[(i + 1) % n];
                let ya = walk_y(a);
                let yb = walk_y(b);
                let prev = (i + n - 1) % n;
                let next = (i + 1) % n;

                let emit_retaining_down = |mesh: &mut TileMesh| {
                    let ga = self.drawn_open_ground(a[0] + ei.out_n[0] * probe_m, a[1] + ei.out_n[1] * probe_m);
                    let gb = self.drawn_open_ground(b[0] + ei.out_n[0] * probe_m, b[1] + ei.out_n[1] * probe_m);
                    let fa = (ga - embed_m).min(ya - curb_h);
                    let fb = (gb - embed_m).min(yb - curb_h);
                    emit_retaining_quad(
                        mesh,
                        [[a[0], ya, a[1]], [b[0], yb, b[1]], [b[0], fb, b[1]], [a[0], fa, a[1]]],
                        [ei.out_n[0], 0.0, ei.out_n[1]],
                    );
                };
                let emit_retaining_up = |mesh: &mut TileMesh| {
                    let ga = self.drawn_open_ground(a[0] + ei.out_n[0] * probe_m, a[1] + ei.out_n[1] * probe_m).max(ya);
                    let gb = self.drawn_open_ground(b[0] + ei.out_n[0] * probe_m, b[1] + ei.out_n[1] * probe_m).max(yb);
                    emit_retaining_quad(
                        mesh,
                        [[a[0], ya - embed_m, a[1]], [b[0], yb - embed_m, b[1]], [b[0], gb, b[1]], [a[0], ga, a[1]]],
                        [-ei.out_n[0], 0.0, -ei.out_n[1]],
                    );
                };

                match ei.mode {
                    EdgeMode::None => continue,
                    EdgeMode::RetainingDown => {
                        emit_retaining_down(mesh);
                        continue;
                    }
                    EdgeMode::RetainingUp => {
                        emit_retaining_up(mesh);
                        continue;
                    }
                    EdgeMode::UrbanFrontage | EdgeMode::GradedApron => {}
                }

                let is_urban = ei.mode == EdgeMode::UrbanFrontage;
                let miter_vertex = |v: P2, n0: P2, r0: f64, e_adj: EdgeInfo| -> P2 {
                    let fallback = [v[0] + n0[0] * r0, v[1] + n0[1] * r0];
                    if e_adj.mode == ei.mode && e_adj.reach >= step_m {
                        let d_dot = (n0[0] * e_adj.out_n[0] + n0[1] * e_adj.out_n[1]).clamp(-1.0, 1.0);
                        if d_dot > -0.35 {
                            let mx = n0[0] + e_adj.out_n[0];
                            let mz = n0[1] + e_adj.out_n[1];
                            let ml = mx.hypot(mz);
                            if ml > 1e-4 {
                                let mdir = [mx / ml, mz / ml];
                                let r_avg = 0.5 * (r0 + e_adj.reach);
                                let cos_half = (mdir[0] * n0[0] + mdir[1] * n0[1]).max(0.55);
                                let m_len = (r_avg / cos_half)
                                    .min(r_avg * 1.45)
                                    .min(ei.max_clear.min(e_adj.max_clear).max(r_avg));
                                let cand = [v[0] + mdir[0] * m_len, v[1] + mdir[1] * m_len];
                                let blocked = point_on_other_paving(cand, skip_block, skip_ext)
                                    || self.on_other_carriageway(cand[0], cand[1], usize::MAX)
                                    || (!is_urban && self.buildings.contains(cand[0], cand[1]));
                                if !blocked {
                                    return cand;
                                }
                            }
                        }
                    }
                    fallback
                };

                // Smoothing chooses a fallback for gaps and a common miter direction at a
                // turn. Measure each end independently *after* that step so a slanted facade
                // keeps both true intersections, including setbacks shorter than one probe.
                let outer_vertex = |v: P2, y: f64, adj: EdgeInfo| -> (P2, Option<crate::WallHit>) {
                    let fallback = miter_vertex(v, ei.out_n, ei.reach, adj);
                    if !is_urban || !self.o.surveyed_frontages {
                        return (fallback, None);
                    }
                    // An overlapping footprint has no positive setback here. Its
                    // opposite wall cannot be used as a frontage anchor.
                    if self.buildings.contains(v[0], v[1]) {
                        return (v, None);
                    }
                    let dir = [fallback[0] - v[0], fallback[1] - v[1]];
                    let Some(hit) = self.buildings.ray_wall(v, dir, frontage_limit) else {
                        return (fallback, None);
                    };
                    // Do not project the walk across a cut to a lower lot.
                    let [x, z] = hit.point;
                    if dir[0] * hit.normal[0] + dir[1] * hit.normal[1] >= 0.0
                        || y - self.drawn_open_ground(x, z) > verge_max_drop
                    {
                        return (fallback, None);
                    }
                    // A miter ray can be longer than the original three clearance probes or
                    // angled differently. Recheck the full run before accepting the contact.
                    let steps = (hit.t / step_m).ceil() as usize;
                    for s in 1..=steps {
                        let t = s as f64 / steps as f64;
                        let p = [v[0] + t * (x - v[0]), v[1] + t * (z - v[1])];
                        if point_on_other_paving(p, skip_block, skip_ext)
                            || self.on_other_carriageway(p[0], p[1], usize::MAX)
                            || self.cut_floor(p[0], p[1]).is_some()
                            || sw.switchbacks.point_in_any_envelope_or_stairway(p)
                        {
                            return (fallback, None);
                        }
                    }
                    (hit.point, Some(hit))
                };
                let (a_out, a_wall) = outer_vertex(a, ya, edges[prev]);
                let (b_out, b_wall) = outer_vertex(b, yb, edges[next]);

                let mn_x = a[0].min(b[0]).min(a_out[0]).min(b_out[0]);
                let mx_x = a[0].max(b[0]).max(a_out[0]).max(b_out[0]);
                let mn_z = a[1].min(b[1]).min(a_out[1]).min(b_out[1]);
                let mx_z = a[1].max(b[1]).max(a_out[1]).max(b_out[1]);
                if mx_x < x0 || mn_x > x1 || mx_z < z0 || mn_z > z1 {
                    continue;
                }
                if !sw.switchbacks.is_empty() {
                    let q_mid = [
                        0.25 * (a[0] + b[0] + a_out[0] + b_out[0]),
                        0.25 * (a[1] + b[1] + a_out[1] + b_out[1]),
                    ];
                    if sw.switchbacks.point_in_any_envelope_or_stairway(q_mid)
                        || sw.switchbacks.point_in_any_envelope_or_stairway(a_out)
                        || sw.switchbacks.point_in_any_envelope_or_stairway(b_out)
                    {
                        continue;
                    }
                }
                let e0 = [b[0] - a[0], b[1] - a[1]];
                let e1 = [a_out[0] - a[0], a_out[1] - a[1]];
                let e2 = [b_out[0] - b[0], b_out[1] - b[1]];
                if (e0[0] * e1[1] - e0[1] * e1[0]).abs() < 1e-4 && (e0[0] * e2[1] - e0[1] * e2[0]).abs() < 1e-4 {
                    continue;
                }

                if is_urban {
                    let slab = [a, b, b_out, a_out];
                    let walls = intersecting_buildings(&slab);
                    if !walls.is_empty() {
                        // A projecting corner can intersect just one end of a
                        // slab. Keep the pavement connected to the public walk
                        // and trim its far edge to the footprint.
                        use eo_streetscape::geom2d::{poly_difference, project_point_to_segment, triangulate_polygon};
                        let anchor = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                        for piece in poly_difference(&slab, &walls) {
                            if !piece.outer.iter().any(|&p| project_point_to_segment(p, a, b).2 <= SNAP) {
                                continue;
                            }
                            let (vertices, triangles) = triangulate_polygon(&piece.outer, &piece.holes);
                            for tri in triangles {
                                let [p, q, r] = tri.map(|j| {
                                    let v = vertices[j];
                                    let (base, t, _) = project_point_to_segment(v, a, b);
                                    let y = frontage_y(base, ya + (yb - ya) * t, v);
                                    [v[0], y, v[1]]
                                });
                                emit_corner(mesh, p, q, r, anchor);
                            }
                        }
                        continue;
                    }
                    urban_outs[i] = Some((a_out, b_out));
                    let ya_f = frontage_y(a, ya, a_out);
                    let yb_f = frontage_y(b, yb, b_out);
                    let p0 = [a[0], ya, a[1]];
                    let p1 = [b[0], yb, b[1]];
                    let p2 = [b_out[0], yb_f, b_out[1]];
                    let p3 = [a_out[0], ya_f, a_out[1]];
                    let mut nrm = {
                        let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                        let ad = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
                        let cx = ab[1] * ad[2] - ab[2] * ad[1];
                        let cy = ab[2] * ad[0] - ab[0] * ad[2];
                        let cz = ab[0] * ad[1] - ab[1] * ad[0];
                        let nl = (cx * cx + cy * cy + cz * cz).sqrt();
                        if nl > 1e-6 { [(cx / nl) as f32, (cy / nl) as f32, (cz / nl) as f32] } else { [0.0, 1.0, 0.0] }
                    };
                    let quad = if nrm[1] < 0.0 {
                        nrm = [-nrm[0], -nrm[1], -nrm[2]];
                        [p0, p3, p2, p1]
                    } else {
                        [p0, p1, p2, p3]
                    };
                    let clipped = clip_quad_to_tile_rect(&quad, x0, x1, z0, z1);
                    if clipped.len() < 3 {
                        continue;
                    }
                    let anchor = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                    emit_frontage(mesh, &clipped, nrm, anchor, Some((a, ei.out_n)));

                    // Two hits on adjacent walls can straddle a recessed corner.
                    // Only fill the triangle on the far side of the apron chord.
                    let (Some(wa), Some(wb)) = (a_wall, b_wall) else { continue };
                    if wa.building != wb.building || wa.edge == wb.edge {
                        continue;
                    }
                    let tip = if wa.b == wb.a {
                        wa.b
                    } else if wa.a == wb.b {
                        wa.a
                    } else {
                        continue;
                    };
                    use eo_streetscape::geom2d::{orient2d, project_point_to_segment};
                    let (base, t, reach) = project_point_to_segment(tip, a, b);
                    let y_base = ya + t * (yb - ya);
                    if !(0.0 < t && t < 1.0)
                        || orient2d(a_out, b_out, anchor) * orient2d(a_out, b_out, tip) >= 0.0
                        || reach > frontage_limit
                        || y_base - self.drawn_open_ground(tip[0], tip[1]) > verge_max_drop
                        || !intersecting_buildings(&[a_out, b_out, tip]).is_empty()
                        || [tip, [(a_out[0] + b_out[0] + tip[0]) / 3.0,
                                  (a_out[1] + b_out[1] + tip[1]) / 3.0]].into_iter().any(|p| {
                            point_on_other_paving(p, skip_block, skip_ext)
                                || self.on_other_carriageway(p[0], p[1], usize::MAX)
                                || self.cut_floor(p[0], p[1]).is_some()
                                || sw.switchbacks.point_in_any_envelope_or_stairway(p)
                        })
                    {
                        continue;
                    }
                    let corner = [tip[0], frontage_y(base, y_base, tip), tip[1]];
                    emit_corner(mesh, p3, p2, corner, anchor);
                    continue;
                }

                // GradedApron: flush with sidewalk outer edge `(ya, yb)` and flush with
                // `drawn_open_ground` at `(a_out, b_out)` (ZERO `verge_undercut`!).
                let ya_bot = self.drawn_open_ground(a_out[0], a_out[1]);
                let yb_bot = self.drawn_open_ground(b_out[0], b_out[1]);
                let run_a = (a_out[0] - a[0]).hypot(a_out[1] - a[1]).max(1e-3);
                let run_b = (b_out[0] - b[0]).hypot(b_out[1] - b[1]).max(1e-3);
                let drop_a = ya - ya_bot;
                let drop_b = yb - yb_bot;
                if drop_a > verge_max_drop
                    || drop_b > verge_max_drop
                    || drop_a.abs() / run_a > verge_grade_tan * 1.05
                    || drop_b.abs() / run_b > verge_grade_tan * 1.05
                {
                    if drop_a.max(drop_b) > curb_h {
                        emit_retaining_down(mesh);
                    } else if (-drop_a).max(-drop_b) > curb_h {
                        emit_retaining_up(mesh);
                    }
                    continue;
                }

                // Exact 2D anti-overlap check against nearby same-level road/sidewalk polygons.
                let qbb = [mn_x, mx_x, mn_z, mx_z];
                let cutters = nearby_paving_cutters(qbb, skip_block, skip_ext);
                let p0 = [a[0], ya, a[1]];
                let p1 = [b[0], yb, b[1]];
                let p2 = [b_out[0], yb_bot, b_out[1]];
                let p3 = [a_out[0], ya_bot, a_out[1]];

                if cutters.is_empty() {
                    let mut nrm = {
                        let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                        let ad = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
                        let cx = ab[1] * ad[2] - ab[2] * ad[1];
                        let cy = ab[2] * ad[0] - ab[0] * ad[2];
                        let cz = ab[0] * ad[1] - ab[1] * ad[0];
                        let nl = (cx * cx + cy * cy + cz * cz).sqrt();
                        if nl > 1e-6 { [(cx / nl) as f32, (cy / nl) as f32, (cz / nl) as f32] } else { [0.0, 1.0, 0.0] }
                    };
                    let quad = if nrm[1] < 0.0 {
                        nrm = [-nrm[0], -nrm[1], -nrm[2]];
                        [p0, p3, p2, p1]
                    } else {
                        [p0, p1, p2, p3]
                    };
                    let clipped = clip_quad_to_tile_rect(&quad, x0, x1, z0, z1);
                    if clipped.len() < 3 {
                        continue;
                    }
                    let base = mesh.positions.len() as u32;
                    for pt in &clipped {
                        let sem = VertexSemantics {
                            surface_kind: SurfaceKind::Verge as u8,
                            material_id: SurfaceKind::Verge as u8,
                            lane_id: 0,
                            uv: [pt[0] as f32, pt[2] as f32],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: -1.0,
                            wear_seed: seed,
                            flags: 0,
                        };
                        mesh.positions.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
                        mesh.normals.push(nrm);
                        mesh.colors.push(verge_rgb);
                        mesh.kerb.push(-1.0);
                        mesh.semantics.push(sem);
                    }
                    let start_t = mesh.layers.len();
                    for k in 1..(clipped.len() - 1) {
                        mesh.indices.extend_from_slice(&[base, base + k as u32, base + (k + 1) as u32]);
                        mesh.layers.push(Layer::Verge);
                    }
                    let end_t = mesh.layers.len();
                    if end_t > start_t {
                        verge_groups.push((start_t, end_t));
                        blended_open_edges.push((a, b));
                    }
                } else {
                    // Subtract overlapping same-level road/sidewalk polygons exactly so zero
                    // apron triangle ever overlaps paving, interpolating height smoothly from
                    // the apron's two triangles `[p0, p1, p2]` / `[p0, p2, p3]`.
                    let mut quad2 = vec![a, b, b_out, a_out];
                    eo_streetscape::geom2d::ensure_positive_winding(&mut quad2);
                    let eval_apron_y = |q: P2| -> f64 {
                        if let Some(h) = tri_height_at(&[p0, p1, p2], q[0], q[1]) {
                            return h;
                        }
                        if let Some(h) = tri_height_at(&[p0, p2, p3], q[0], q[1]) {
                            return h;
                        }
                        let s_along = (((q[0] - a[0]) * (b[0] - a[0]) + (q[1] - a[1]) * (b[1] - a[1]))
                            / ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).max(1e-9))
                        .clamp(0.0, 1.0);
                        let d_out = ((q[0] - a[0]) * ei.out_n[0] + (q[1] - a[1]) * ei.out_n[1]).max(0.0);
                        let top = ya + (yb - ya) * s_along;
                        let bot = ya_bot + (yb_bot - ya_bot) * s_along;
                        let t_out = (d_out / ei.reach.max(1e-3)).clamp(0.0, 1.0);
                        top + (bot - top) * t_out
                    };
                    let mut emitted_any = false;
                    for tile_sh in eo_streetscape::geom2d::poly_clip_to_rect(&quad2, x0, z0, x1, z1) {
                        for clean in eo_streetscape::geom2d::poly_difference(&tile_sh.outer, &cutters) {
                            if clean.outer.len() < 3 || eo_streetscape::geom2d::polygon_area(&clean.outer) < 1e-3 {
                                continue;
                            }
                            let (verts, tris) = eo_streetscape::geom2d::triangulate_polygon(&clean.outer, &clean.holes);
                            if tris.is_empty() {
                                continue;
                            }
                            let pts3: Vec<[f64; 3]> = verts.iter().map(|&v| [v[0], eval_apron_y(v), v[1]]).collect();
                            let start_t = mesh.layers.len();
                            for tri in tris {
                                let q0 = pts3[tri[0]];
                                let q1 = pts3[tri[1]];
                                let q2 = pts3[tri[2]];
                                let u = [q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]];
                                let v = [q2[0] - q0[0], q2[1] - q0[1], q2[2] - q0[2]];
                                let mut cx = u[1] * v[2] - u[2] * v[1];
                                let mut cy = u[2] * v[0] - u[0] * v[2];
                                let mut cz = u[0] * v[1] - u[1] * v[0];
                                let flip = cy < 0.0;
                                if flip {
                                    cx = -cx;
                                    cy = -cy;
                                    cz = -cz;
                                }
                                let nl = (cx * cx + cy * cy + cz * cz).sqrt();
                                let nrm = if nl > 1e-6 {
                                    [(cx / nl) as f32, (cy / nl) as f32, (cz / nl) as f32]
                                } else {
                                    [0.0, 1.0, 0.0]
                                };
                                let ordered = if flip { [q0, q2, q1] } else { [q0, q1, q2] };
                                let base = mesh.positions.len() as u32;
                                for pt in ordered {
                                    let sem = VertexSemantics {
                                        surface_kind: SurfaceKind::Verge as u8,
                                        material_id: SurfaceKind::Verge as u8,
                                        lane_id: 0,
                                        uv: [pt[0] as f32, pt[2] as f32],
                                        wheel_path_coord: -2.0,
                                        stop_line_dist_m: -1.0,
                                        gutter_dist_m: -1.0,
                                        wear_seed: seed,
                                        flags: 0,
                                    };
                                    mesh.positions.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
                                    mesh.normals.push(nrm);
                                    mesh.colors.push(verge_rgb);
                                    mesh.kerb.push(-1.0);
                                    mesh.semantics.push(sem);
                                }
                                mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
                                mesh.layers.push(Layer::Verge);
                                emitted_any = true;
                            }
                            let end_t = mesh.layers.len();
                            if end_t > start_t {
                                verge_groups.push((start_t, end_t));
                            }
                        }
                    }
                    if emitted_any {
                        blended_open_edges.push((a, b));
                    }
                }
            }

            // Close any un-fused convex/chamfered corner wedges between consecutive `UrbanFrontage`
            // aprons (e.g. corner brick doorway alcove at Portola x Woodside) with a flush concrete
            // sidewalk triangle `[v, prev_b_out, cur_a_out]` clipped strictly clear of roads/paving.
            for i in 0..n {
                let prev = (i + n - 1) % n;
                let (Some((_, pb_out)), Some((ca_out, _))) = (urban_outs[prev], urban_outs[i]) else {
                    continue;
                };
                if (pb_out[0] - ca_out[0]).hypot(pb_out[1] - ca_out[1]) <= 0.05 {
                    continue;
                }
                let v = ring[i];
                let mn_x = v[0].min(pb_out[0]).min(ca_out[0]);
                let mx_x = v[0].max(pb_out[0]).max(ca_out[0]);
                let mn_z = v[1].min(pb_out[1]).min(ca_out[1]);
                let mx_z = v[1].max(pb_out[1]).max(ca_out[1]);
                if mx_x < x0 || mn_x > x1 || mx_z < z0 || mn_z > z1 {
                    continue;
                }
                let mid_out = [0.5 * (pb_out[0] + ca_out[0]), 0.5 * (pb_out[1] + ca_out[1])];
                let tri_cen = [
                    (v[0] + pb_out[0] + ca_out[0]) / 3.0,
                    (v[1] + pb_out[1] + ca_out[1]) / 3.0,
                ];
                if !intersecting_buildings(&[v, pb_out, ca_out]).is_empty()
                    || point_on_other_paving(mid_out, skip_block, skip_ext)
                    || self.on_other_carriageway(mid_out[0], mid_out[1], usize::MAX)
                    || (!sw.switchbacks.is_empty()
                        && (sw.switchbacks.point_in_any_envelope_or_stairway(tri_cen)
                            || sw.switchbacks.point_in_any_envelope_or_stairway(mid_out)
                            || sw.switchbacks.point_in_any_envelope_or_stairway(pb_out)
                            || sw.switchbacks.point_in_any_envelope_or_stairway(ca_out)))
                {
                    continue;
                }
                let yv = walk_y(v);
                let yp = frontage_y(v, yv, pb_out);
                let yc = frontage_y(v, yv, ca_out);
                let p0 = [v[0], yv, v[1]];
                let p1 = [pb_out[0], yp, pb_out[1]];
                let p2 = [ca_out[0], yc, ca_out[1]];
                emit_corner(mesh, p0, p1, p2, v);
            }
        };

        // 1. Enclosed city blocks: smooth blended skirts / frontage / retaining closure inward.
        for (bi, b) in sw.blocks.blocks.iter().enumerate() {
            if let Some(ref inner) = b.sidewalk_inner_loop {
                emit_blended_ring(inner, true, Some(bi), None);
            }
        }
        // 2. Exterior sidewalks: smooth blended skirts / frontage / retaining closure outward.
        for (ei, ext) in sw.blocks.exterior_strips.iter().enumerate() {
            emit_blended_ring(&ext.polygon, false, None, Some(ei));
        }

        // Replace any pre-existing `eo-streetscape` vertical `SurfaceKind::RetainingWall`
        // triangles along open-ground outer sidewalk edges that now have a smooth walkable
        // graded apron (leaving all roadway `SurfaceKind::CurbFace` curbs, bridge/cut walls,
        // steep walls, and building-adjacent walls intact!).
        if !blended_open_edges.is_empty() && !mesh.semantics.is_empty() {
            let match_tol = curb_w * 2.0;
            let mut drop_tri = vec![false; mesh.layers.len()];
            let mut dropped_count = 0usize;
            for t in 0..pre_skirt_tris {
                if mesh.layers[t] != Layer::CurbFace {
                    continue;
                }
                let i0 = mesh.indices[3 * t] as usize;
                if mesh.semantics[i0].surface_kind != SurfaceKind::RetainingWall as u8 {
                    continue;
                }
                let p0 = mesh.positions[i0];
                let p1 = mesh.positions[mesh.indices[3 * t + 1] as usize];
                let p2 = mesh.positions[mesh.indices[3 * t + 2] as usize];
                let mid2 = [
                    (p0[0] as f64 + p1[0] as f64 + p2[0] as f64) / 3.0,
                    (p0[2] as f64 + p1[2] as f64 + p2[2] as f64) / 3.0,
                ];
                if sw.switchbacks.point_near_any_envelope_or_stairway(mid2, 2.0) {
                    continue;
                }
                let replaced = blended_open_edges.iter().any(|&(ea, eb)| {
                    mid2[0] >= ea[0].min(eb[0]) - match_tol
                        && mid2[0] <= ea[0].max(eb[0]) + match_tol
                        && mid2[1] >= ea[1].min(eb[1]) - match_tol
                        && mid2[1] <= ea[1].max(eb[1]) + match_tol
                        && eo_streetscape::geom2d::project_point_to_segment(mid2, ea, eb).2 <= match_tol
                });
                if replaced {
                    drop_tri[t] = true;
                    dropped_count += 1;
                }
            }
            if dropped_count > 0 {
                let mut new_indices = Vec::with_capacity(mesh.indices.len() - dropped_count * 3);
                let mut new_layers = Vec::with_capacity(mesh.layers.len() - dropped_count);
                let mut old_to_new = vec![0usize; mesh.layers.len() + 1];
                for t in 0..mesh.layers.len() {
                    old_to_new[t] = new_layers.len();
                    if !drop_tri[t] {
                        new_indices.extend_from_slice(&mesh.indices[3 * t..3 * t + 3]);
                        new_layers.push(mesh.layers[t]);
                    }
                }
                old_to_new[mesh.layers.len()] = new_layers.len();
                mesh.indices = new_indices;
                mesh.layers = new_layers;
                for g in &mut verge_groups {
                    g.0 = old_to_new[g.0];
                    g.1 = old_to_new[g.1];
                }
                verge_groups.retain(|g| g.1 > g.0);
            }
        }

        // 3. Uncurbed raised / over-cut motorway & ramp bridges.
        self.append_streetscape_motorway_parapets_and_gores(
            key,
            sw,
            mesh,
            &sampler,
            &road_polys,
            &block_polys,
            &ext_polys,
            seed,
        );
        verge_groups
    }

    #[allow(clippy::too_many_arguments)]
    fn append_streetscape_motorway_parapets_and_gores(
        &self,
        key: (i32, i32),
        sw: &StreetscapeWorld,
        mesh: &mut TileMesh,
        sampler: &StreetWorldSampler<'_>,
        road_polys: &[([f64; 4], &[P2])],
        block_polys: &[(usize, [f64; 4], &[P2], Option<([f64; 4], &[P2])>)],
        ext_polys: &[(usize, [f64; 4], &[P2], &[Vec<P2>])],
        seed: u32,
    ) {
        let x0 = key.0 as f64 * STREET_TILE_M;
        let z0 = key.1 as f64 * STREET_TILE_M;
        let (x1, z1) = (x0 + STREET_TILE_M, z0 + STREET_TILE_M);
        let mat = crate::material::StreetMaterial::get();
        let pt_in_bb = |pt: P2, bb: [f64; 4]| pt[0] >= bb[0] && pt[0] <= bb[1] && pt[1] >= bb[2] && pt[1] <= bb[3];
        let point_on_road = |pt: P2| -> bool {
            for &(bb, poly) in road_polys {
                if pt_in_bb(pt, bb) && point_in_polygon(pt, poly) {
                    return true;
                }
            }
            false
        };
        let point_on_other_paving = |pt: P2, skip_block: Option<usize>, skip_ext: Option<usize>| -> bool {
            if point_on_road(pt) {
                return true;
            }
            for &(bi, bb, kerb, inner) in block_polys {
                if Some(bi) == skip_block || !pt_in_bb(pt, bb) {
                    continue;
                }
                if point_in_polygon(pt, kerb) {
                    let inside_lot = inner.is_some_and(|(ibb, ir)| pt_in_bb(pt, ibb) && point_in_polygon(pt, ir));
                    if !inside_lot {
                        return true;
                    }
                }
            }
            for &(ei, bb, poly, holes) in ext_polys {
                if Some(ei) == skip_ext || !pt_in_bb(pt, bb) {
                    continue;
                }
                if point_in_polygon(pt, poly) && !holes.iter().any(|h| h.len() >= 3 && point_in_polygon(pt, h)) {
                    return true;
                }
            }
            false
        };
        // 3. Uncurbed raised / over-cut motorway & ramp bridges (e.g. Presidio Parkway over the
        //    tunnel underpass): emit clean grey concrete edge curbs (`curb_face_height` x
        //    `curb_top_width`) and vertical retaining walls (`SurfaceKind::RetainingWall`, `flags = 0`,
        //    `kerb = -1.0` so no red no-park paint or curb-gutter dark streaks appear!) down to the
        //    cut floor / edge ground strictly outside the carriageway wherever the road stands over
        //    an `eo-structures` cut or steep fill drop (`> verge_max_drop`), matching `eo-street`.
        let curb_h = self.o.curb_face_height;
        let curb_w = self.o.curb_top_width;
        let curb_face_rgb = crate::mesh::rgba(mat.tint("curbFace"));
        let curb_top_rgb = crate::mesh::rgba(mat.tint("curbTop"));
        let asphalt_rgb = crate::mesh::rgba(mat.tint("arterial"));
        let mut parapet_polys: Vec<Vec<P2>> = Vec::new();
        let mut slot_quads: Vec<Vec<P2>> = Vec::new();
        let mut gore_quads: Vec<Vec<P2>> = Vec::new();
        let mut emit_clipped_wall_quad = |q: [[f64; 3]; 4], want_n: [f64; 3], layer: Layer, rgba: u32, skind: SurfaceKind| {
            let clipped = clip_quad_to_tile_rect(&q, x0, x1, z0, z1);
            if clipped.len() < 3 {
                return;
            }
            let nl = (want_n[0] * want_n[0] + want_n[1] * want_n[1] + want_n[2] * want_n[2]).sqrt().max(1e-6);
            let n = [(want_n[0] / nl) as f32, (want_n[1] / nl) as f32, (want_n[2] / nl) as f32];
            // Ensure triangle winding agrees with `want_n`.
            let ab = [clipped[1][0] - clipped[0][0], clipped[1][1] - clipped[0][1], clipped[1][2] - clipped[0][2]];
            let ac = [clipped[2][0] - clipped[0][0], clipped[2][1] - clipped[0][1], clipped[2][2] - clipped[0][2]];
            let cx = ab[1] * ac[2] - ab[2] * ac[1];
            let cy = ab[2] * ac[0] - ab[0] * ac[2];
            let cz = ab[0] * ac[1] - ab[1] * ac[0];
            let flip = cx * want_n[0] + cy * want_n[1] + cz * want_n[2] < 0.0;
            let base = mesh.positions.len() as u32;
            for pt in &clipped {
                let sem = VertexSemantics {
                    surface_kind: skind as u8,
                    material_id: skind as u8,
                    lane_id: 0,
                    uv: [pt[0] as f32, pt[2] as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: -1.0,
                    wear_seed: seed,
                    flags: 0,
                };
                mesh.positions.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
                mesh.normals.push(n);
                mesh.colors.push(rgba);
                mesh.kerb.push(-1.0);
                mesh.semantics.push(sem);
            }
            for i in 1..(clipped.len() - 1) {
                if flip {
                    mesh.indices.extend_from_slice(&[base, base + (i + 1) as u32, base + i as u32]);
                } else {
                    mesh.indices.extend_from_slice(&[base, base + i as u32, base + (i + 1) as u32]);
                }
                mesh.layers.push(layer);
            }
        };
        for tc in &sw.junctions.trimmed_corridors {
            if tc.level_id != 0 {
                continue;
            }
            let sec = &sw.sections[tc.corridor_idx];
            if sec.has_kerb {
                continue;
            }
            for (side_k, raw_kerb_pts) in [(0usize, &tc.left_kerb_edge), (1usize, &tc.right_kerb_edge)] {
                if raw_kerb_pts.len() < 2 {
                    continue;
                }
                // Subdivide long uncurbed motorway/ramp edges (`> 1.5 m`) before evaluating
                // parapet clearance so a concrete bridge parapet terminates cleanly right at a
                // pinching merge nose instead of overshooting 2–3 m past the opposing parapet!
                let mut kerb_pts: Vec<P2> = Vec::with_capacity(raw_kerb_pts.len() * 2);
                for idx in 0..(raw_kerb_pts.len() - 1) {
                    let p0 = raw_kerb_pts[idx];
                    let p1 = raw_kerb_pts[idx + 1];
                    kerb_pts.push(p0);
                    let len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                    if len > 1.5 {
                        let steps = (len / 1.5).ceil() as usize;
                        for s in 1..steps {
                            let t = s as f64 / steps as f64;
                            kerb_pts.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
                        }
                    }
                }
                kerb_pts.push(*raw_kerb_pts.last().unwrap());
                let m = kerb_pts.len() - 1;
                #[derive(Clone, Copy)]
                struct WallSeg {
                    active: bool,
                    parapet: bool,
                    in_cut: bool,
                    out_n: P2,
                    w: f64,
                }
                let mut segs = vec![WallSeg { active: false, parapet: false, in_cut: false, out_n: [0.0, 0.0], w: 0.0 }; m];
                for i in 0..m {
                    let a = kerb_pts[i];
                    let b = kerb_pts[i + 1];
                    if a[0].max(b[0]) < x0 - 4.0
                        || a[0].min(b[0]) > x1 + 4.0
                        || a[1].max(b[1]) < z0 - 4.0
                        || a[1].min(b[1]) > z1 + 4.0
                    {
                        continue;
                    }
                    let dx = b[0] - a[0];
                    let dz = b[1] - a[1];
                    let l = dx.hypot(dz);
                    if l < 0.15 {
                        continue;
                    }
                    let out_n = if side_k == 1 { [-dz / l, dx / l] } else { [dz / l, -dx / l] };
                    let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                    if tc.seam_clipped {
                        let near_bnd = tc.all_carriageway_polygons().any(|poly| {
                            poly.iter().enumerate().any(|(k, &p0)| {
                                let p1 = poly[(k + 1) % poly.len()];
                                eo_streetscape::geom2d::project_point_to_segment(mid, p0, p1).2 <= 0.30
                            })
                        });
                        if !near_bnd {
                            continue;
                        }
                    }
                    // Reject any parapet segment whose start, midpoint, or end encroaches on an
                    // adjacent carriageway/ramp gore (prevents V-shaped double parapet splinters!).
                    let hits_other = [a, mid, b].iter().any(|p| {
                        point_on_other_paving([p[0] + out_n[0] * 0.25, p[1] + out_n[1] * 0.25], None, None)
                    });
                    if hits_other {
                        continue;
                    }
                    let p_probe = [mid[0] + out_n[0] * 0.45, mid[1] + out_n[1] * 0.45];
                    let a_probe = [a[0] + out_n[0] * 0.35, a[1] + out_n[1] * 0.35];
                    let b_probe = [b[0] + out_n[0] * 0.35, b[1] + out_n[1] * 0.35];
                    let in_cut = self.cut_floor(p_probe[0], p_probe[1]).is_some()
                        || self.cut_floor(a_probe[0], a_probe[1]).is_some()
                        || self.cut_floor(b_probe[0], b_probe[1]).is_some();
                    let ya = sampler.sample_ground(a[0], a[1]) + sw.heights.road_lift_m;
                    let yb = sampler.sample_ground(b[0], b[1]) + sw.heights.road_lift_m;
                    let eg = self.edge_ground(p_probe[0], p_probe[1]);
                    let drop = 0.5 * (ya + yb) - eg;
                    if !in_cut && drop <= self.o.verge_max_drop {
                        continue;
                    }
                    // Require barrier width + full Caltrans shy/slot clearance (`curb_w + 0.90 m`)
                    // from any opposing ground carriageway so bridge parapets frame real viaduct
                    // slots (`1.4–2.5 m`) and terminate cleanly side-by-side before pinching merges.
                    let room_w = ![a, mid, b].iter().any(|p| {
                        let probe_d = curb_w + 0.90;
                        point_on_other_paving(
                            [p[0] + out_n[0] * (curb_w + 0.16), p[1] + out_n[1] * (curb_w + 0.16)],
                            None,
                            None,
                        ) || point_on_other_paving(
                            [p[0] + out_n[0] * (curb_w + 0.52), p[1] + out_n[1] * (curb_w + 0.52)],
                            None,
                            None,
                        ) || point_on_other_paving(
                            [p[0] + out_n[0] * probe_d, p[1] + out_n[1] * probe_d],
                            None,
                            None,
                        )
                    });
                    let parapet = room_w && (in_cut || drop > self.o.verge_max_drop);
                    segs[i] = WallSeg { active: true, parapet, in_cut, out_n, w: curb_w };
                }
                // Suppress isolated single-subsegment (`<= 2.2 m`) orphan parapet stubs at merges.
                let orig_parapet: Vec<bool> = segs.iter().map(|s| s.parapet).collect();
                for i in 0..m {
                    if !orig_parapet[i] {
                        continue;
                    }
                    let prev_p = i > 0 && orig_parapet[i - 1];
                    let next_p = i + 1 < m && orig_parapet[i + 1];
                    if !prev_p && !next_p {
                        let l = (kerb_pts[i + 1][0] - kerb_pts[i][0]).hypot(kerb_pts[i + 1][1] - kerb_pts[i][1]);
                        if l <= 2.2 {
                            segs[i].parapet = false;
                            segs[i].active = false;
                        }
                    }
                }
                for i in 0..m {
                    let si = segs[i];
                    if !si.active {
                        continue;
                    }
                    let a = kerb_pts[i];
                    let b = kerb_pts[i + 1];
                    let ya = sampler.sample_ground(a[0], a[1]) + sw.heights.road_lift_m;
                    let yb = sampler.sample_ground(b[0], b[1]) + sw.heights.road_lift_m;
                    let foot_at = |p: P2, y: f64| -> f64 {
                        let eg = self.edge_ground(p[0], p[1]);
                        let cut_min = self.cut_floor(p[0], p[1]).map_or(eg, |f| eg.min(f));
                        (cut_min - self.o.verge_undercut).min(y) - 0.14
                    };
                    if !si.parapet {
                        let fa = foot_at([a[0] + si.out_n[0] * 0.25, a[1] + si.out_n[1] * 0.25], ya);
                        let fb = foot_at([b[0] + si.out_n[0] * 0.25, b[1] + si.out_n[1] * 0.25], yb);
                        emit_clipped_wall_quad(
                            [[a[0], ya, a[1]], [b[0], yb, b[1]], [b[0], fb, b[1]], [a[0], fa, a[1]]],
                            [si.out_n[0], 0.0, si.out_n[1]],
                            Layer::CurbFace,
                            curb_face_rgb,
                            SurfaceKind::RetainingWall,
                        );
                        continue;
                    }
                    let miter_out = |v: P2, adj: Option<WallSeg>| -> P2 {
                        if let Some(aj) = adj.filter(|x| x.active && x.parapet) {
                            let d = (si.out_n[0] * aj.out_n[0] + si.out_n[1] * aj.out_n[1]).clamp(-1.0, 1.0);
                            if d > -0.2 {
                                let mx = si.out_n[0] + aj.out_n[0];
                                let mz = si.out_n[1] + aj.out_n[1];
                                let ml = mx.hypot(mz);
                                if ml > 1e-4 {
                                    let dir = [mx / ml, mz / ml];
                                    let cos_h = (dir[0] * si.out_n[0] + dir[1] * si.out_n[1]).max(0.6);
                                    let w_avg = 0.5 * (si.w + aj.w);
                                    let len = (w_avg / cos_h).min(w_avg * 1.4);
                                    return [v[0] + dir[0] * len, v[1] + dir[1] * len];
                                }
                            }
                        }
                        [v[0] + si.out_n[0] * si.w, v[1] + si.out_n[1] * si.w]
                    };
                    let prev_s = (i > 0).then(|| segs[i - 1]);
                    let next_s = (i + 1 < m).then(|| segs[i + 1]);
                    let a_out = miter_out(a, prev_s);
                    let b_out = miter_out(b, next_s);
                    let ta = ya + curb_h;
                    let tb = yb + curb_h;
                    let fa = foot_at(a_out, ya);
                    let fb = foot_at(b_out, yb);
                    // Inner concrete bridge edge curb face (facing roadway)
                    emit_clipped_wall_quad(
                        [[a[0], ya - 0.04, a[1]], [b[0], yb - 0.04, b[1]], [b[0], tb, b[1]], [a[0], ta, a[1]]],
                        [-si.out_n[0], 0.0, -si.out_n[1]],
                        Layer::CurbFace,
                        curb_face_rgb,
                        SurfaceKind::RetainingWall,
                    );
                    // Concrete bridge edge curb top cap
                    emit_clipped_wall_quad(
                        [[a[0], ta, a[1]], [b[0], tb, b[1]], [b_out[0], tb, b_out[1]], [a_out[0], ta, a_out[1]]],
                        [0.0, 1.0, 0.0],
                        Layer::CurbTop,
                        curb_top_rgb,
                        SurfaceKind::CurbTop,
                    );
                    // Outer vertical concrete retaining wall dropping straight down to cut floor / edge ground
                    emit_clipped_wall_quad(
                        [[a_out[0], ta, a_out[1]], [b_out[0], tb, b_out[1]], [b_out[0], fb, b_out[1]], [a_out[0], fa, a_out[1]]],
                        [si.out_n[0], 0.0, si.out_n[1]],
                        Layer::CurbFace,
                        curb_face_rgb,
                        SurfaceKind::RetainingWall,
                    );
                    let mut p_poly = vec![a, b, b_out, a_out];
                    eo_streetscape::geom2d::ensure_positive_winding(&mut p_poly);
                    if eo_streetscape::geom2d::polygon_area(&p_poly) > 1e-4 {
                        parapet_polys.push(p_poly);
                    }
                    // Where twin raised/over-cut motorway bridge parapets run side-by-side
                    // separated by a narrow concrete-walled viaduct slot (<= 4.25 m across),
                    // collect full-width rectangular slot floor quads from BOTH sides (using
                    // `s_max` across a/mid/b so trapezoids never slash diagonally across the
                    // slot; exact `poly_difference` against `cutters` trims cleanly to roads
                    // and opposing parapet walls!).
                    if si.parapet {
                        let probe_span = |p: P2| -> Option<f64> {
                            for step in 2..=17 {
                                let d = step as f64 * 0.25;
                                let q = [p[0] + si.out_n[0] * d, p[1] + si.out_n[1] * d];
                                if point_on_road(q) {
                                    return Some(d + 0.15);
                                }
                            }
                            None
                        };
                        let mid_out = [(a_out[0] + b_out[0]) * 0.5, (a_out[1] + b_out[1]) * 0.5];
                        let s_max = [probe_span(a_out), probe_span(mid_out), probe_span(b_out)]
                            .into_iter()
                            .flatten()
                            .fold(0.0_f64, f64::max);
                        if s_max > 0.25 {
                            let a_s = [a_out[0] - si.out_n[0] * 0.06, a_out[1] - si.out_n[1] * 0.06];
                            let b_s = [b_out[0] - si.out_n[0] * 0.06, b_out[1] - si.out_n[1] * 0.06];
                            let a_far = [a_s[0] + si.out_n[0] * (s_max + 0.10), a_s[1] + si.out_n[1] * (s_max + 0.10)];
                            let b_far = [b_s[0] + si.out_n[0] * (s_max + 0.10), b_s[1] + si.out_n[1] * (s_max + 0.10)];
                            let mut sq = vec![a_s, b_s, b_far, a_far];
                            eo_streetscape::geom2d::ensure_positive_winding(&mut sq);
                            if eo_streetscape::geom2d::polygon_area(&sq) > 1e-3 {
                                slot_quads.push(sq);
                            }
                        }
                    }
                    // End caps where the bridge curb run starts/ends
                    let tan_len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-6);
                    let tx = (b[0] - a[0]) / tan_len;
                    let tz = (b[1] - a[1]) / tan_len;
                    if !prev_s.is_some_and(|x| x.active && x.parapet) {
                        emit_clipped_wall_quad(
                            [[a[0], fa, a[1]], [a_out[0], fa, a_out[1]], [a_out[0], ta, a_out[1]], [a[0], ta, a[1]]],
                            [-tx, 0.0, -tz],
                            Layer::CurbFace,
                            curb_face_rgb,
                            SurfaceKind::RetainingWall,
                        );
                    }
                    if !next_s.is_some_and(|x| x.active && x.parapet) {
                        emit_clipped_wall_quad(
                            [[b[0], fb, b[1]], [b_out[0], fb, b_out[1]], [b_out[0], tb, b_out[1]], [b[0], tb, b[1]]],
                            [tx, 0.0, tz],
                            Layer::CurbFace,
                            curb_face_rgb,
                            SurfaceKind::RetainingWall,
                        );
                    }
                }
                // Narrow pinching paved motorway gores (Caltrans HDM Topic 504.2): where two
                // converging/diverging uncurbed `motorway`/`motorway_link` carriageways sit
                // <= 1.60 m apart outside parapet walls, collect gore closure quads so no tiny
                // green terrain wedges poke through between parallel freeway decks.
                let is_mw = matches!(
                    sw.network.corridors[tc.corridor_idx].highway.as_str(),
                    "motorway" | "motorway_link"
                );
                if is_mw {
                    for i in 0..m {
                        if segs[i].parapet {
                            continue;
                        }
                        let a = kerb_pts[i];
                        let b = kerb_pts[i + 1];
                        if a[0].max(b[0]) < x0 - 4.0
                            || a[0].min(b[0]) > x1 + 4.0
                            || a[1].max(b[1]) < z0 - 4.0
                            || a[1].min(b[1]) > z1 + 4.0
                        {
                            continue;
                        }
                        let dx = b[0] - a[0];
                        let dz = b[1] - a[1];
                        let l = dx.hypot(dz);
                        if l < 0.15 {
                            continue;
                        }
                        let out_n = if side_k == 1 { [-dz / l, dx / l] } else { [dz / l, -dx / l] };
                        let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                        if tc.seam_clipped {
                            let near_bnd = tc.all_carriageway_polygons().any(|poly| {
                                poly.iter().enumerate().any(|(k, &p0)| {
                                    let p1 = poly[(k + 1) % poly.len()];
                                    eo_streetscape::geom2d::project_point_to_segment(mid, p0, p1).2 <= 0.30
                                })
                            });
                            if !near_bnd {
                                continue;
                            }
                        }
                        let adj_parapet = (i > 0 && segs[i - 1].parapet)
                            || (i + 1 < m && segs[i + 1].parapet);
                        let max_steps = if adj_parapet || segs[i].in_cut { 50 } else { 32 };
                        let probe_gore = |p: P2| -> Option<f64> {
                            for step in 1..=max_steps {
                                let d = step as f64 * 0.05;
                                let q = [p[0] + out_n[0] * d, p[1] + out_n[1] * d];
                                if point_on_road(q) {
                                    return Some(d);
                                }
                            }
                            None
                        };
                        let da = probe_gore(a);
                        let dm = probe_gore(mid);
                        let db = probe_gore(b);
                        let has_open_gap = [da, dm, db].iter().any(|&d| d.is_some_and(|v| v > 0.04));
                        if !has_open_gap {
                            continue;
                        }
                        let reach_a = da.or(dm).or(db);
                        let reach_b = db.or(dm).or(da);
                        if let (Some(ra), Some(rb)) = (reach_a, reach_b) {
                            let a_in = [a[0] - out_n[0] * 0.06, a[1] - out_n[1] * 0.06];
                            let b_in = [b[0] - out_n[0] * 0.06, b[1] - out_n[1] * 0.06];
                            let a_far = [a[0] + out_n[0] * (ra + 0.15), a[1] + out_n[1] * (ra + 0.15)];
                            let b_far = [b[0] + out_n[0] * (rb + 0.15), b[1] + out_n[1] * (rb + 0.15)];
                            let mut gq = vec![a_in, b_in, b_far, a_far];
                            eo_streetscape::geom2d::ensure_positive_winding(&mut gq);
                            if eo_streetscape::geom2d::polygon_area(&gq) > 1e-3 {
                                gore_quads.push(gq);
                            }
                        }
                    }
                }
            }
        }
        // Also close narrow pinching gore pockets (<= 2.5 m) between adjacent flat uncurbed
        // motorway/ramp junctions (e.g. twin parallel 2-leg motorway joints right beyond a
        // viaduct slot tip where trimmed corridors stopped at the junction mouths!).
        for j in &sw.junctions.junctions {
            if j.level_id != 0 || j.polygon.len() < 3 || j.leg_mouths.is_empty() {
                continue;
            }
            let is_flat_mw_j = j.leg_mouths.iter().all(|m| {
                let c = &sw.network.corridors[m.corridor_idx];
                let s = &sw.sections[m.corridor_idx];
                !s.has_kerb && matches!(c.highway.as_str(), "motorway" | "motorway_link")
            });
            if !is_flat_mw_j {
                continue;
            }
            let jn = j.polygon.len();
            for k in 0..jn {
                let a = j.polygon[k];
                let b = j.polygon[(k + 1) % jn];
                if a[0].max(b[0]) < x0 - 4.0
                    || a[0].min(b[0]) > x1 + 4.0
                    || a[1].max(b[1]) < z0 - 4.0
                    || a[1].min(b[1]) > z1 + 4.0
                {
                    continue;
                }
                let dx = b[0] - a[0];
                let dz = b[1] - a[1];
                let l = dx.hypot(dz);
                if l < 0.05 {
                    continue;
                }
                let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                // Skip leg mouth edges
                let on_mouth = j.leg_mouths.iter().any(|m| {
                    eo_streetscape::geom2d::project_point_to_segment(mid, m.left_pt, m.right_pt).2 <= 0.08
                });
                if on_mouth {
                    continue;
                }
                let mut out_n = [dz / l, -dx / l];
                if point_in_polygon([mid[0] + out_n[0] * 0.10, mid[1] + out_n[1] * 0.10], &j.polygon) {
                    out_n = [-out_n[0], -out_n[1]];
                }
                let probe_j_gore = |p: P2| -> Option<f64> {
                    for step in 1..=50 {
                        let d = step as f64 * 0.05;
                        let q = [p[0] + out_n[0] * d, p[1] + out_n[1] * d];
                        if point_on_road(q) {
                            return Some(d);
                        }
                    }
                    None
                };
                let da = probe_j_gore(a);
                let dm = probe_j_gore(mid);
                let db = probe_j_gore(b);
                if ![da, dm, db].iter().any(|&d| d.is_some_and(|v| v > 0.02)) {
                    continue;
                }
                let s_max = [da, dm, db].into_iter().flatten().fold(0.0_f64, f64::max);
                if s_max > 0.02 {
                    let tx = dx / l;
                    let tz = dz / l;
                    let a_in = [a[0] - tx * 0.15 - out_n[0] * 0.08, a[1] - tz * 0.15 - out_n[1] * 0.08];
                    let b_in = [b[0] + tx * 0.15 - out_n[0] * 0.08, b[1] + tz * 0.15 - out_n[1] * 0.08];
                    let a_far = [a_in[0] + out_n[0] * (s_max + 0.25), a_in[1] + out_n[1] * (s_max + 0.25)];
                    let b_far = [b_in[0] + out_n[0] * (s_max + 0.25), b_in[1] + out_n[1] * (s_max + 0.25)];
                    let mut gq = vec![a_in, b_in, b_far, a_far];
                    eo_streetscape::geom2d::ensure_positive_winding(&mut gq);
                    if eo_streetscape::geom2d::polygon_area(&gq) > 1e-4 {
                        gore_quads.push(gq);
                    }
                }
            }
        }
        if !slot_quads.is_empty() || !gore_quads.is_empty() {
            let mut cutters: Vec<Vec<P2>> = road_polys
                .iter()
                .map(|(_, poly)| poly.to_vec())
                .chain(parapet_polys.iter().cloned())
                .chain(block_polys.iter().map(|(_, _, outer, _)| outer.to_vec()))
                .chain(ext_polys.iter().map(|(_, _, outer, _)| outer.to_vec()))
                .collect();
            let sub_ring = |ring: &[P2], max_step: f64| -> Vec<P2> {
                let n = ring.len();
                if n < 3 {
                    return ring.to_vec();
                }
                let mut out = Vec::with_capacity(n * 2);
                for k in 0..n {
                    let p0 = ring[k];
                    let p1 = ring[(k + 1) % n];
                    out.push(p0);
                    let len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                    if len > max_step {
                        let steps = (len / max_step).ceil() as usize;
                        for s in 1..steps {
                            let t = s as f64 / steps as f64;
                            out.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
                        }
                    }
                }
                out
            };
            let mut emit_flat_poly = |outer: &[P2], holes: &[Vec<P2>], y_off: f64, layer: Layer, rgba: u32, skind: SurfaceKind| {
                for clipped in eo_streetscape::geom2d::poly_clip_to_rect(outer, x0, z0, x1, z1) {
                    let final_shapes = if holes.is_empty() {
                        vec![clipped]
                    } else {
                        eo_streetscape::geom2d::poly_difference(&clipped.outer, holes)
                    };
                    for fs in final_shapes {
                        if fs.outer.len() < 3 || eo_streetscape::geom2d::polygon_area(&fs.outer) < 0.002 {
                            continue;
                        }
                        let d_out = sub_ring(&fs.outer, 1.5);
                        let d_h: Vec<Vec<P2>> = fs.holes.iter().map(|h| sub_ring(h, 1.5)).collect();
                        let (verts, mut tris) = eo_streetscape::geom2d::triangulate_polygon(&d_out, &d_h);
                        eo_streetscape::geom2d::delaunay_flip_tris(&verts, &mut tris);
                        if tris.is_empty() {
                            continue;
                        }
                        let pts3: Vec<[f64; 3]> = verts
                            .iter()
                            .map(|&p2| {
                                let raw_y = sampler.sample_ground(p2[0], p2[1]) + sw.heights.road_lift_m + y_off;
                                let y = raw_y.max(self.carpet_y(p2[0], p2[1]) + 0.025);
                                [p2[0], y, p2[1]]
                            })
                            .collect();
                        // Compute smooth shading normals: for paved motorway gore fills, sample the
                        // wide 3 m ground gradient (matching adjacent flat motorway carriageways) so
                        // narrow pinching gores never pick up a steep transverse ramp highlight!
                        let base = mesh.positions.len() as u32;
                        let flags = if skind == SurfaceKind::JunctionPad {
                            sem_flags::JUNCTION | sem_flags::NO_PARK_ZONE
                        } else {
                            0
                        };
                        let mut n_acc = vec![[0.0_f64; 3]; verts.len()];
                        if layer != Layer::Carriageway {
                            for &tri in &tris {
                                let a = pts3[tri[0]];
                                let b = pts3[tri[1]];
                                let c = pts3[tri[2]];
                                let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                                let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
                                let mut nx = e1[1] * e2[2] - e1[2] * e2[1];
                                let mut ny = e1[2] * e2[0] - e1[0] * e2[2];
                                let mut nz = e1[0] * e2[1] - e1[1] * e2[0];
                                if ny < 0.0 {
                                    nx = -nx;
                                    ny = -ny;
                                    nz = -nz;
                                }
                                for vi in tri {
                                    n_acc[vi][0] += nx;
                                    n_acc[vi][1] += ny;
                                    n_acc[vi][2] += nz;
                                }
                            }
                        }
                        for (vi, &p3) in pts3.iter().enumerate() {
                            let n = if layer == Layer::Carriageway {
                                let h = 1.5_f64;
                                let gx = (sampler.sample_ground(p3[0] + h, p3[2])
                                    - sampler.sample_ground(p3[0] - h, p3[2]))
                                    / (2.0 * h);
                                let gz = (sampler.sample_ground(p3[0], p3[2] + h)
                                    - sampler.sample_ground(p3[0], p3[2] - h))
                                    / (2.0 * h);
                                let gx = gx.clamp(-0.08, 0.08);
                                let gz = gz.clamp(-0.08, 0.08);
                                let nl = (gx * gx + 1.0 + gz * gz).sqrt();
                                [(-gx / nl) as f32, (1.0 / nl) as f32, (-gz / nl) as f32]
                            } else {
                                let na = n_acc[vi];
                                let nl = (na[0] * na[0] + na[1] * na[1] + na[2] * na[2]).sqrt();
                                if nl > 1e-9 {
                                    [(na[0] / nl) as f32, (na[1] / nl) as f32, (na[2] / nl) as f32]
                                } else {
                                    [0.0, 1.0, 0.0]
                                }
                            };
                            let sem = VertexSemantics {
                                surface_kind: skind as u8,
                                material_id: skind as u8,
                                lane_id: 0,
                                uv: [p3[0] as f32, p3[2] as f32],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: -1.0,
                                wear_seed: seed,
                                flags,
                            };
                            mesh.positions.push([p3[0] as f32, p3[1] as f32, p3[2] as f32]);
                            mesh.normals.push(n);
                            mesh.colors.push(rgba);
                            mesh.kerb.push(-1.0);
                            mesh.semantics.push(sem);
                        }
                        for tri in tris {
                            // Verify +Y upward winding in right-handed (X east, Y up, Z south) space.
                            let a = verts[tri[0]];
                            let b = verts[tri[1]];
                            let c = verts[tri[2]];
                            let cross_y = (b[1] - a[1]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[1] - a[1]);
                            if cross_y >= 0.0 {
                                mesh.indices.extend_from_slice(&[base + tri[0] as u32, base + tri[1] as u32, base + tri[2] as u32]);
                            } else {
                                mesh.indices.extend_from_slice(&[base + tri[0] as u32, base + tri[2] as u32, base + tri[1] as u32]);
                            }
                            mesh.layers.push(layer);
                        }
                    }
                }
            };
            if !slot_quads.is_empty() {
                for u_shape in eo_streetscape::geom2d::poly_union(&slot_quads) {
                    for diff in eo_streetscape::geom2d::poly_difference(&u_shape.outer, &cutters) {
                        if diff.outer.len() >= 3 && eo_streetscape::geom2d::polygon_area(&diff.outer) > 0.01 {
                            // Sit flush at roadway deck elevation `y_off = 0.0` (still framed
                            // 15 cm below the raised parapet curb tops on both sides!) so the
                            // far tip welds seamlessly at 0.000 m vertical step to the converging
                            // motorway asphalt with zero green slit underneath.
                            emit_flat_poly(&diff.outer, &diff.holes, 0.0, Layer::CurbTop, curb_face_rgb, SurfaceKind::RetainingWall);
                            cutters.push(diff.outer);
                        }
                    }
                }
            }
            if !gore_quads.is_empty() {
                // Exclude `parapet_polys` (whose top sits 15.2 cm above deck datum -> never fights!)
                // when trimming `gore_quads` so paved gores tuck cleanly under parapet end-caps with
                // zero 2 px corner pinholes.
                let mut gore_cutters: Vec<Vec<P2>> = road_polys
                    .iter()
                    .map(|(_, poly)| poly.to_vec())
                    .chain(block_polys.iter().map(|(_, _, outer, _)| outer.to_vec()))
                    .chain(ext_polys.iter().map(|(_, _, outer, _)| outer.to_vec()))
                    .collect();
                for s in cutters.iter().skip(road_polys.len() + parapet_polys.len() + block_polys.len() + ext_polys.len()) {
                    gore_cutters.push(s.clone());
                }
                for u_shape in eo_streetscape::geom2d::poly_union(&gore_quads) {
                    for diff in eo_streetscape::geom2d::poly_difference(&u_shape.outer, &gore_cutters) {
                        if diff.outer.len() >= 3 && eo_streetscape::geom2d::polygon_area(&diff.outer) > 0.002 {
                            emit_flat_poly(&diff.outer, &diff.holes, 0.0, Layer::Carriageway, asphalt_rgb, SurfaceKind::Asphalt);
                        }
                    }
                }
            }
        }
    }

    /// Self-contained tile-local anti-fight and verge tuck guard on a native `eo-streetscape`
    /// tile mesh. Because EVERY paved triangle AND EVERY verge skirt is strictly clipped to
    /// `[x0..x1] x [z0..z1]`, no two neighboring tiles overlap in 2D, so a single local pass
    /// guarantees `fights == 0` and `verge pokes == 0` with zero 3x3 neighbor rebuild cost!
    fn run_native_streetscape_antifight_and_tuck(
        &self,
        key: (i32, i32),
        mesh: &mut TileMesh,
        verge_groups: &[(usize, usize)],
    ) {
        if mesh.indices.is_empty() {
            return;
        }
        let mut isolated_tri: HashSet<usize> = HashSet::new();
        let mut cum_drop: HashMap<usize, f64> = HashMap::new();
        run_local_paved_antifight(key, mesh, &mut isolated_tri, &mut cum_drop, None);

        let verge_tris: Vec<usize> = mesh
            .layers
            .iter()
            .enumerate()
            .filter_map(|(t, &l)| (l == Layer::Verge).then_some(t))
            .collect();

        // Tuck every `Layer::Verge` triangle strictly underneath any overlapping paving in this tile.
        if !verge_tris.is_empty() {
            // Probe strictly interior barycentric points so exact shared boundary vertices on the
            // sidewalk outer edge never falsely trigger a 15 cm drop of the entire verge skirt!
            const VERGE_PROBES: [(f64, f64); 13] = [
                (1.0 / 3.0, 1.0 / 3.0),
                (0.60, 0.20),
                (0.20, 0.60),
                (0.20, 0.20),
                (0.80, 0.10),
                (0.10, 0.80),
                (0.10, 0.10),
                (0.48, 0.48),
                (0.48, 0.04),
                (0.04, 0.48),
                (0.94, 0.03),
                (0.03, 0.94),
                (0.03, 0.03),
            ];
            let mut paved_tris: Vec<([[f64; 3]; 3], [f64; 4])> = Vec::new();
            for (t, layer) in mesh.layers.iter().enumerate() {
                if !matches!(layer, Layer::Carriageway | Layer::CurbTop | Layer::Ramp | Layer::Sidewalk) {
                    continue;
                }
                let p = tri_pts(mesh, t);
                let bb = tri_bbox(&p);
                paved_tris.push((p, bb));
            }
            let mut pgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (ti, (_, bb)) in paved_tris.iter().enumerate() {
                insert_grid(&mut pgrid, ti, bb, 16.0);
            }
            let paved_min_max_at = |x: f64, z: f64, ref_y: f64| -> Option<(f64, f64)> {
                let k = ((x / 16.0).floor() as i32, (z / 16.0).floor() as i32);
                let list = pgrid.get(&k)?;
                let mut best: Option<(f64, f64)> = None;
                for &ti in list {
                    let (p, bb) = &paved_tris[ti];
                    if x < bb[0] - 1e-4 || x > bb[1] + 1e-4 || z < bb[2] - 1e-4 || z > bb[3] + 1e-4 {
                        continue;
                    }
                    if let Some(h) = tri_height_at(p, x, z) {
                        if h - ref_y > 2.0 {
                            continue;
                        }
                        best = Some(best.map_or((h, h), |(lo, hi)| (lo.min(h), hi.max(h))));
                    }
                }
                best
            };

            // Tuck each clipped verge polygon uniformly as one unit so shared quad diagonals
            // stay 0.000 mm welded (never introducing a 2 mm edge-step fight along a diagonal!).
            let mut in_group: HashSet<usize> = HashSet::new();
            for (gi, &(t0, t1)) in verge_groups.iter().enumerate() {
                let stagger = (gi % 6) as f64 * 0.014;
                let mut group_drop = 0.0f64;
                for t in t0..t1 {
                    in_group.insert(t);
                    let p = tri_pts(mesh, t);
                    for &(wa, wb) in &VERGE_PROBES {
                        let wc = 1.0 - wa - wb;
                        let x = p[0][0] * wa + p[1][0] * wb + p[2][0] * wc;
                        let z = p[0][2] * wa + p[1][2] * wb + p[2][2] * wc;
                        let vy = p[0][1] * wa + p[1][1] * wb + p[2][1] * wc;
                        if let Some((py_min, py_max)) = paved_min_max_at(x, z, vy) {
                            if vy > py_max + 0.002 || vy > py_min - 0.06 {
                                group_drop = group_drop.max(vy - (py_min - 0.12 - stagger));
                            }
                        }
                    }
                }
                if group_drop > 1e-4 {
                    for t in t0..t1 {
                        drop_tri_isolated(mesh, &mut isolated_tri, t, group_drop);
                    }
                }
            }
            for &t in &verge_tris {
                if in_group.contains(&t) {
                    continue;
                }
                let p = tri_pts(mesh, t);
                let mut max_drop = 0.0f64;
                for &(wa, wb) in &VERGE_PROBES {
                    let wc = 1.0 - wa - wb;
                    let x = p[0][0] * wa + p[1][0] * wb + p[2][0] * wc;
                    let z = p[0][2] * wa + p[1][2] * wb + p[2][2] * wc;
                    let vy = p[0][1] * wa + p[1][1] * wb + p[2][1] * wc;
                    if let Some((py_min, py_max)) = paved_min_max_at(x, z, vy) {
                        if vy > py_max + 0.002 || vy > py_min - 0.06 {
                            max_drop = max_drop.max(vy - (py_min - 0.12));
                        }
                    }
                }
                if max_drop > 1e-4 {
                    drop_tri_isolated(mesh, &mut isolated_tri, t, max_drop);
                }
            }

            // Local verge-vs-verge and verge-vs-paved anti-fight so no verge sits within (0.5mm..8mm).
            // Use the verge group's canonical start-triangle ID as its strict total-order key so
            // two overlapping verge groups form an acyclic DAG (zero lockstep oscillation!).
            let mut tri_to_group: HashMap<usize, (usize, usize)> = HashMap::new();
            for &(t0, t1) in verge_groups {
                for t in t0..t1 {
                    tri_to_group.insert(t, (t0, t1));
                }
            }
            // Group welded `SurfaceKind::Grass` teardrop terrace triangles by `wear_seed`
            // so adjacent triangles of the same switchback planter terrace never pit against
            // each other in verge-vs-verge anti-fight!
            let mut grass_seed_to_ord: HashMap<u32, usize> = HashMap::new();
            let mut tri_grass_ord: HashMap<usize, usize> = HashMap::new();
            if self.o.switchback_streets && !mesh.semantics.is_empty() {
                for &t in &verge_tris {
                    if tri_to_group.contains_key(&t) {
                        continue;
                    }
                    let vi0 = mesh.indices[3 * t] as usize;
                    if vi0 < mesh.semantics.len()
                        && mesh.semantics[vi0].surface_kind == SurfaceKind::Grass as u8
                    {
                        let seed = mesh.semantics[vi0].wear_seed;
                        let ord = *grass_seed_to_ord.entry(seed).or_insert(t);
                        tri_grass_ord.insert(t, ord);
                    }
                }
            }
            let mut all_walk: Vec<(usize, bool, ((i32, i32), usize), [[f64; 3]; 3], [f64; 4])> = Vec::new();
            let mut vgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (t, &layer) in mesh.layers.iter().enumerate() {
                if !layer.walkable() {
                    continue;
                }
                let pts = tri_pts(mesh, t);
                let bb = tri_bbox(&pts);
                let idx = all_walk.len();
                let ord_id = tri_to_group
                    .get(&t)
                    .map(|&(t0, _)| t0)
                    .or_else(|| tri_grass_ord.get(&t).copied())
                    .unwrap_or(t);
                insert_grid(&mut vgrid, idx, &bb, 8.0);
                all_walk.push((t, layer == Layer::Verge, (key, ord_id), pts, bb));
            }
            let mut pairs = Vec::new();
            let mut seen = Vec::new();
            for wi in 0..all_walk.len() {
                if !all_walk[wi].1 {
                    continue;
                }
                seen.clear();
                let bb = all_walk[wi].4;
                for gz in (bb[2] / 8.0).floor() as i32..=(bb[3] / 8.0).floor() as i32 {
                    for gx in (bb[0] / 8.0).floor() as i32..=(bb[1] / 8.0).floor() as i32 {
                        let Some(b) = vgrid.get(&(gx, gz)) else { continue };
                        for &wj in b {
                            if wj == wi || (all_walk[wj].1 && wj < wi) {
                                continue;
                            }
                            // Never pit two triangles of the exact same welded verge polygon against each other.
                            if all_walk[wj].1 && all_walk[wi].2 == all_walk[wj].2 {
                                continue;
                            }
                            let qbb = all_walk[wj].4;
                            if bb[1] < qbb[0] - 1e-4 || bb[0] > qbb[1] + 1e-4 || bb[3] < qbb[2] - 1e-4 || bb[2] > qbb[3] + 1e-4 {
                                continue;
                            }
                            seen.push(wj);
                        }
                    }
                }
                seen.sort_unstable();
                seen.dedup();
                for &wj in &seen {
                    pairs.push((wi, wj));
                }
            }
            let mut tri_to_wi: HashMap<usize, usize> = HashMap::new();
            for (wi, entry) in all_walk.iter().enumerate() {
                tri_to_wi.insert(entry.0, wi);
            }
            for _ in 0..64 {
                // Gauss-Seidel immediate group drops (never Jacobi lockstep!) so chains of
                // overlapping verge skirts separate monotonically in 1-2 sweeps.
                let mut any_dropped = false;
                for &(wi, wj) in &pairs {
                    if let Some((i_wins, drop_m)) = eval_tri_pair_exact(
                        &all_walk[wi].3, all_walk[wi].2, all_walk[wi].1,
                        &all_walk[wj].3, all_walk[wj].2, all_walk[wj].1,
                    ) {
                        let loser_wi = if i_wins {
                            if all_walk[wj].1 { Some(wj) } else { None }
                        } else {
                            Some(wi)
                        };
                        if let Some(lwi) = loser_wi {
                            let t = all_walk[lwi].0;
                            if let Some(&(t0, t1)) = tri_to_group.get(&t) {
                                for gt in t0..t1 {
                                    if let Some(&gwi) = tri_to_wi.get(&gt) {
                                        drop_tri_isolated(mesh, &mut isolated_tri, gt, drop_m);
                                        all_walk[gwi].3 = tri_pts(mesh, gt);
                                    }
                                }
                            } else {
                                drop_tri_isolated(mesh, &mut isolated_tri, t, drop_m);
                                all_walk[lwi].3 = tri_pts(mesh, t);
                            }
                            any_dropped = true;
                        }
                    }
                }
                if !any_dropped {
                    break;
                }
            }
        }
    }

    /// Roadside furnishing/throughway bands exported by `eo-streetscape` for `eo-props`
    /// consumption when `--streetscape` is enabled.
    pub fn streetscape_bands_for(&self, key: (i32, i32), way_id: &str) -> Vec<CorridorRoadsideBand> {
        let Some(sw) = self.streetscape_tile(key) else {
            return Vec::new();
        };
        let norm = way_id.strip_prefix("sf-street-").unwrap_or(way_id);
        sw.access
            .bands
            .iter()
            .filter(|b| {
                b.source_way_ids.iter().any(|id| {
                    let base = id.split(":e").next().unwrap_or(id);
                    base == way_id || base == norm || base.strip_prefix("sf-street-") == Some(norm)
                })
            })
            .cloned()
            .collect()
    }

    fn streetscape_poi_index(
        &self,
    ) -> &(HashMap<(i32, i32), Vec<[f64; 2]>>, HashMap<(i32, i32), Vec<[f64; 2]>>) {
        self.streetscape_poi.get_or_init(|| {
            let mut signals: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
            for it in &self.city.intersections {
                if it.sig.is_some() {
                    signals.entry(crate::tile_key(it.x, it.z)).or_default().push([it.x, it.z]);
                }
            }
            let mut crossings: HashMap<(i32, i32), Vec<[f64; 2]>> = HashMap::new();
            for &(p, _) in &self.city.crossing_nodes {
                crossings.entry(crate::tile_key(p[0], p[1])).or_default().push(p);
            }
            for &p in &self.city.continental {
                crossings.entry(crate::tile_key(p[0], p[1])).or_default().push(p);
            }
            (signals, crossings)
        })
    }

    fn build_streetscape_tile(&self, key: (i32, i32)) -> Option<StreetscapeWorld> {
        static SF_RULEBOOK: std::sync::OnceLock<eo_data::standards::Rulebook> =
            std::sync::OnceLock::new();
        let rb = SF_RULEBOOK.get_or_init(|| {
            eo_data::standards::Rulebook::bundled("us-ca-sf")
                .expect("bundled us-ca-sf rulebook must parse")
        });
        let x0 = key.0 as f64 * STREET_TILE_M;
        let z0 = key.1 as f64 * STREET_TILE_M;
        // 72 m halo (within the 3x3 fetched 128 m tile neighborhood) so intersections,
        // multi-node clusters, and corridor trims straddling a tile border solve identically
        // on both sides without bloating per-tile cook cost!
        let halo = 72.0;
        let (min_x, max_x) = (x0 - halo, x0 + STREET_TILE_M + halo);
        let (min_z, max_z) = (z0 - halo, z0 + STREET_TILE_M + halo);

        let scale = eo_data::groundscale::scale();
        let mut net = SourceNetwork::empty(
            &format!("sf-tile-{}_{}", key.0, key.1),
            "us-ca-sf",
            GlobalFrame::at_lat_lon(37.778, -122.4194, scale),
        );

        let mut seen_entries = HashSet::new();
        let mut push_entry = |net: &mut SourceNetwork, ei: u32, ax0: f64, ax1: f64, az0: f64, az1: f64| {
            let e = &self.plan.entries[ei as usize];
            let seg = &self.city.segments[e.road];
            // Never duplicate grade-separated structure legs owned by `eo-structures`.
            if e.structure_leg.is_some() || e.points.len() < 2 {
                return;
            }
            if !polyline_intersects_aabb(&e.points, ax0, ax1, az0, az1) {
                return;
            }
            if !seen_entries.insert(ei) {
                return;
            }
            // Subdivide long segments to <= 8 m (matching terrain elevation grid resolution)
            // so corridors hug steep San Francisco hill crests without chord sag!
            let pts = subdivide_polyline_max_step(&e.points, 8.0);
            let base_id = seg
                .street_id
                .as_deref()
                .filter(|s| !s.is_empty())
                .or_else(|| (!seg.id.is_empty()).then_some(seg.id.as_str()))
                .map(str::to_string)
                .unwrap_or_else(|| format!("entry-{ei}"));
            let id = format!("{base_id}:e{ei}");
            let mut sw = SourceWay::simple(&id, &seg.street_name, &seg.highway, pts);
            sw.stairway = self.o.switchback_streets && seg.highway == "steps";
            sw.oneway = match seg.oneway.as_str() {
                "increasing" | "true" | "yes" | "1" => SourceOneway::Forward,
                "decreasing" | "-1" => SourceOneway::Reverse,
                _ => SourceOneway::Both,
            };
            sw.lanes = seg.lanes.filter(|l| l.is_finite() && *l >= 1.0).map(|l| l.round() as u32);
            let planned_w = e.half * 2.0;
            if planned_w.is_finite() && planned_w >= 2.05 {
                sw.width_m = Some(planned_w);
            } else if seg.width.is_finite() && seg.width > 1.0 {
                sw.width_m = Some(seg.width);
            }
            // In `eo-street`, `walks[0]` (`sidewalk_left`) sits on `+n = (-dz, dx)`, which
            // matches `eo-streetscape`'s `+1` (`right_normal`), just like `parking[0]` and `cycle[0]`.
            // Keep unknown and explicitly absent sidewalks distinct. The paired-road
            // merge takes the maximum of the corresponding sides after orientation.
            let is_motorway = matches!(
                seg.highway.as_str(),
                "motorway" | "motorway_link" | "trunk_link"
            );
            if self.o.surveyed_frontages && !is_motorway {
                // A merged run can adopt its longer neighbour's walk independently
                // of the chosen roadway. A raw zero is only unknown if no field exists.
                let width = |walk: f64, side: Option<f64>| {
                    let valid = |w: &f64| w.is_finite() && *w >= 0.0;
                    (walk > 0.0 || side.filter(valid).or_else(|| seg.sidewalk_w.filter(valid)).is_some())
                        .then_some(walk)
                };
                sw.sidewalk_right_m = width(e.walks[0], seg.sidewalk_left);
                sw.sidewalk_left_m = width(e.walks[1], seg.sidewalk_right);
                // The source cycle width already includes both buffer and pan
                // (paint.rs). Keep the entire allocation outside parked cars,
                // as in eo-props::parking. Use the narrow end of the rulebook
                // pan range within this constrained section.
                for (side, track) in sw.kerbside_tracks.iter_mut().enumerate() {
                    if seg.cycle_kerbside[side] && seg.cycle[side] > 0.0 {
                        let gutter = rb.metric_range("gutter-pan-state-highway", "range")
                            .expect("SF gutter pan width range")[0];
                        *track = Some(eo_streetscape::ingest::KerbsideTrack {
                            total_m: seg.cycle[side],
                            buffer_m: seg.cycle_buffer[side],
                            gutter_m: gutter,
                            parking_m: seg.parking[side],
                        });
                    }
                }
            } else if !is_motorway {
                sw.sidewalk_right_m = (e.walks[0] > 0.1)
                    .then_some(e.walks[0])
                    .or_else(|| seg.sidewalk_left.filter(|&w| w > 0.1))
                    .or_else(|| seg.sidewalk_w.filter(|&w| w > 0.1));
                sw.sidewalk_left_m = (e.walks[1] > 0.1)
                    .then_some(e.walks[1])
                    .or_else(|| seg.sidewalk_right.filter(|&w| w > 0.1))
                    .or_else(|| seg.sidewalk_w.filter(|&w| w > 0.1));
            }
            if seg.parking[0] > 0.5 {
                sw.parking_right = ParkingSideHint::Parallel;
            }
            if seg.parking[1] > 0.5 {
                sw.parking_left = ParkingSideHint::Parallel;
            }
            if seg.cycle[0] > 0.5 {
                sw.bike_right = true;
            }
            if seg.cycle[1] > 0.5 {
                sw.bike_left = true;
            }
            // Also honor SF surveyed bikeways joined onto `self.lines[ei]` & `self.bikeway(ei)`
            // (Embarcadero, Polk St, Market St Class II/IV green protected bike lanes + buffers!).
            if let Some(lines) = self.lines.get(ei as usize) {
                for l in lines {
                    if l.role == "cycle-lane" {
                        if l.u >= 0.0 {
                            sw.bike_right = true;
                        } else {
                            sw.bike_left = true;
                        }
                    } else if l.role == "cycle-buffer" && l.width > 0.2 {
                        sw.bike_separated = true;
                    }
                }
            }
            if let Some(st) = self.bikeway(ei as usize) {
                if st.class == 4 || st.island || st.posts {
                    sw.bike_separated = true;
                }
            }
            sw.median_width_m = (seg.median > 0.2).then_some(seg.median);
            sw.bridge = seg.separated;
            let cut_hits = sw
                .points
                .iter()
                .filter(|p| self.cut_floor(p[0], p[1]).is_some())
                .count();
            sw.over_cut = cut_hits >= 2
                || (!sw.points.is_empty() && {
                    let mid = sw.points[sw.points.len() / 2];
                    self.cut_floor(mid[0], mid[1]).is_some()
                });
            sw.layer = if seg.separated { 1 } else { 0 };
            sw.maxspeed_mps = seg.maxspeed_kmh.filter(|v| *v > 1.0).map(|v| v / 3.6);
            net.ways.push(sw);
        };
        for dj in -1..=1 {
            for di in -1..=1 {
                let Some(refs) = self.tiles.get(&(key.0 + di, key.1 + dj)) else { continue };
                for &(ei, _) in &refs.spans {
                    push_entry(&mut net, ei, min_x, max_x, min_z, max_z);
                }
            }
        }

        if net.ways.is_empty() {
            return None;
        }
        let (sig_map, xing_map) = self.streetscape_poi_index();
        for dj in -1..=1 {
            for di in -1..=1 {
                let nk = (key.0 + di, key.1 + dj);
                if let Some(pts) = sig_map.get(&nk) {
                    for &p in pts {
                        if p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z {
                            net.signals.push(p);
                        }
                    }
                }
                if let Some(pts) = xing_map.get(&nk) {
                    for &p in pts {
                        if p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z {
                            net.crossings.push(p);
                        }
                    }
                }
            }
        }
        if self.o.driveway_cuts {
            if let Ok(access) = crate::driveway_cuts::extract_tile_access_default(self, key, halo) {
                net.driveways.extend(access.driveways);
                net.lots.extend(access.lots);
            }
        }
        let sampler = StreetWorldSampler::for_tile(self, key);
        // Ultra-fast O(N) zero-copy pre-check: on 99.9% of city tiles this returns `None`
        // in ~0.02 ms with ZERO building extraction, ZERO cloning, and ZERO i_overlay work!
        let mut sb_aabb = if self.o.switchback_streets {
            eo_streetscape::switchback::switchback_candidate_aabb(&net, rb)
                .ok()
                .flatten()
        } else {
            None
        };
        if let Some((sb_min, sb_max)) = sb_aabb {
            // Pull the complete switchback chain + its cross-streets across tile borders
            // (e.g. Lombard straddling x = 0.0 and Vermont straddling z = 2176.0) so BOTH
            // adjacent tiles build 100% identical switchbacks, flanks, steps, and handrails!
            let pad_sb = 110.0;
            let ex0 = sb_min[0] - pad_sb;
            let ex1 = sb_max[0] + pad_sb;
            let ez0 = sb_min[1] - pad_sb;
            let ez1 = sb_max[1] + pad_sb;
            let tx0 = ((ex0 / STREET_TILE_M).floor() as i32).max(key.0 - 2);
            let tx1 = ((ex1 / STREET_TILE_M).floor() as i32).min(key.0 + 2);
            let tz0 = ((ez0 / STREET_TILE_M).floor() as i32).max(key.1 - 2);
            let tz1 = ((ez1 / STREET_TILE_M).floor() as i32).min(key.1 + 2);
            for tz in tz0..=tz1 {
                for tx in tx0..=tx1 {
                    let Some(refs) = self.tiles.get(&(tx, tz)) else { continue };
                    for &(ei, _) in &refs.spans {
                        push_entry(&mut net, ei, ex0, ex1, ez0, ez1);
                    }
                }
            }
            net.ways.sort_by(|a, b| a.id.cmp(&b.id));
            sb_aabb = eo_streetscape::switchback::switchback_candidate_aabb(&net, rb)
                .ok()
                .flatten()
                .or(sb_aabb);
            if let Some((full_min, full_max)) = sb_aabb {
                net.buildings = self.buildings.rings_in_aabb(
                    full_min[0] - 24.0,
                    full_max[0] + 24.0,
                    full_min[1] - 24.0,
                    full_max[1] + 24.0,
                );
            }
        }
        let has_stairway = self.o.switchback_streets && net.ways.iter().any(|w| w.stairway);
        if self.o.real_paving || self.o.surveyed_frontages || sb_aabb.is_some() || has_stairway {
            let overlay = if self.o.real_paving {
                self.streetscape_paving_overlay
                    .get_or_init(|| {
                        crate::special_paving::build_city_overlay(&self.city, rb)
                            .ok()
                            .map(Arc::new)
                    })
                    .as_deref()
            } else {
                None
            };
            let opts = StreetscapeBuildOptions {
                paving_overlay: overlay,
                real_paving: self.o.real_paving,
                surveyed_frontages: self.o.surveyed_frontages,
                switchback_streets: sb_aabb.is_some() || has_stairway,
            };
            StreetscapeWorld::build_with_build_options(&net, rb, &sampler, opts).ok()
        } else {
            StreetscapeWorld::build_with_rulebook(&net, rb, &sampler).ok()
        }
    }

    /// Apply `--streetscape` S8-S9 post-pass to `mesh` for tile `key`:
    /// 1. Pass A: Convergent anti-fight separation on paved walkable layers (same-tile
    ///    and cross-tile, including multi-sheet stacks and folded quads).
    /// 2. Pass B: Retaining-wall verge closure AFTER paved anti-fight so NO `Layer::Verge`
    ///    triangle rises > 2 mm above any paved triangle in this tile or neighbor tiles.
    /// 3. Pass C: Convergent verge anti-fight dropping ONLY lower `Layer::Verge` triangles
    ///    within `(0.5 mm..8 mm)` below any paved or higher `Verge` triangle.
    /// 4. Populates exact 32-byte `TileMesh::semantics` (`VertexSemantics`) for every vertex
    ///    from the tile's `eo-streetscape` layout (`lane_id`, `uv`, `wheel_path_coord`,
    ///    `stop_line_dist_m`, `gutter_dist_m`, `wear_seed`, `flags`).
    pub(crate) fn apply_streetscape_tile_pass(&self, key: (i32, i32), mesh: &mut TileMesh) {
        if mesh.indices.is_empty() {
            mesh.semantics.clear();
            return;
        }

        let verge_tris: Vec<usize> = mesh
            .layers
            .iter()
            .enumerate()
            .filter_map(|(t, &layer)| (layer == Layer::Verge).then_some(t))
            .collect();

        // Step 1 (Pass A-local): Pure same-tile paved anti-fight using exact 2D convex triangle-
        // triangle clipping. Bounded (`loser_excess <= 50 mm`, cumulative drop `<= 150 mm`) so
        // steeply crossing hill planes never domino-drop into the ground carpet.
        let mut isolated_tri: HashSet<usize> = HashSet::new();
        let mut cum_drop: HashMap<usize, f64> = HashMap::new();
        run_local_paved_antifight(key, mesh, &mut isolated_tri, &mut cum_drop, None);

        // Compute walkable bbox of `mesh` once so we only load overlapping neighbor tiles.
        let (mut wmin_x, mut wmax_x, mut wmin_z, mut wmax_z) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for (t, &layer) in mesh.layers.iter().enumerate() {
            if !layer.walkable() {
                continue;
            }
            for k in 0..3 {
                let p = mesh.positions[mesh.indices[3 * t + k] as usize];
                wmin_x = wmin_x.min(p[0] as f64);
                wmax_x = wmax_x.max(p[0] as f64);
                wmin_z = wmin_z.min(p[2] as f64);
                wmax_z = wmax_z.max(p[2] as f64);
            }
        }

        // Step 2: Load overlapping neighbor tiles once and run their bounded local paved anti-fight
        // ONLY on neighbor triangles overlapping `mesh`'s walkable bbox (+ 16 m margin) so cross-tile
        // anti-fight and verge tucking see neighbors' true post-local border heights with minimal cost!
        let mut neighbor_meshes: Vec<((i32, i32), TileMesh)> = Vec::new();
        if wmin_x.is_finite() {
            let roi = [wmin_x - 16.0, wmax_x + 16.0, wmin_z - 16.0, wmax_z + 16.0];
            for dj in -1..=1 {
                for di in -1..=1 {
                    if di == 0 && dj == 0 {
                        continue;
                    }
                    let nk = (key.0 + di, key.1 + dj);
                    let nx0 = nk.0 as f64 * STREET_TILE_M;
                    let nz0 = nk.1 as f64 * STREET_TILE_M;
                    if wmax_x < nx0 - 24.0
                        || wmin_x > nx0 + STREET_TILE_M + 24.0
                        || wmax_z < nz0 - 24.0
                        || wmin_z > nz0 + STREET_TILE_M + 24.0
                    {
                        continue;
                    }
                    if self.tiles.contains_key(&nk) {
                        let mut nm = self.draw_tile(nk, false);
                        let mut n_iso = HashSet::new();
                        let mut n_cum = HashMap::new();
                        run_local_paved_antifight(nk, &mut nm, &mut n_iso, &mut n_cum, Some(roi));
                        neighbor_meshes.push((nk, nm));
                    }
                }
            }
        }

        // Step 3 (Pass A-cross): Bounded cross-tile paved anti-fight against neighbors' post-local
        // border triangles (only drops the deterministic loser, capped at `<= 150 mm` cumulative).
        if !neighbor_meshes.is_empty() {
            let mut local_paved: Vec<(usize, [[f64; 3]; 3], [f64; 4])> = Vec::new();
            let mut lgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (t, layer) in mesh.layers.iter().enumerate() {
                if !layer.walkable() || *layer == Layer::Verge {
                    continue;
                }
                let pts = tri_pts(mesh, t);
                let bb = tri_bbox(&pts);
                let idx = local_paved.len();
                insert_grid(&mut lgrid, idx, &bb, 8.0);
                local_paved.push((t, pts, bb));
            }
            if !local_paved.is_empty() {
                let mut neigh_paved: Vec<(((i32, i32), usize), [[f64; 3]; 3], [f64; 4])> = Vec::new();
                for (nk, nm) in &neighbor_meshes {
                    for (u, layer) in nm.layers.iter().enumerate() {
                        if !layer.walkable() || *layer == Layer::Verge {
                            continue;
                        }
                        let pts = tri_pts(nm, u);
                        let bb = tri_bbox(&pts);
                        if bb[1] < wmin_x - 1.0 || bb[0] > wmax_x + 1.0 || bb[3] < wmin_z - 1.0 || bb[2] > wmax_z + 1.0 {
                            continue;
                        }
                        neigh_paved.push(((*nk, u), pts, bb));
                    }
                }

                let mut cross_pairs: Vec<(usize, usize)> = Vec::new();
                let mut seen_i: Vec<usize> = Vec::new();
                for (ni, &(_, _, nbb)) in neigh_paved.iter().enumerate() {
                    seen_i.clear();
                    let gx0 = (nbb[0] / 8.0).floor() as i32;
                    let gx1 = (nbb[1] / 8.0).floor() as i32;
                    let gz0 = (nbb[2] / 8.0).floor() as i32;
                    let gz1 = (nbb[3] / 8.0).floor() as i32;
                    for gz in gz0..=gz1 {
                        for gx in gx0..=gx1 {
                            let Some(bucket) = lgrid.get(&(gx, gz)) else { continue };
                            for &li in bucket {
                                let lbb = local_paved[li].2;
                                if lbb[1] < nbb[0] - 1e-4
                                    || lbb[0] > nbb[1] + 1e-4
                                    || lbb[3] < nbb[2] - 1e-4
                                    || lbb[2] > nbb[3] + 1e-4
                                {
                                    continue;
                                }
                                seen_i.push(li);
                            }
                        }
                    }
                    seen_i.sort_unstable();
                    seen_i.dedup();
                    for &li in &seen_i {
                        cross_pairs.push((li, ni));
                    }
                }

                let mut cross_dropped = false;
                for _iter in 0..6 {
                    let mut drops: BTreeMap<usize, f64> = BTreeMap::new();
                    for &(li, ni) in &cross_pairs {
                        let t = local_paved[li].0;
                        if let Some((i_wins, drop_m)) = eval_tri_pair_exact(
                            &local_paved[li].1,
                            (key, t),
                            false,
                            &neigh_paved[ni].1,
                            neigh_paved[ni].0,
                            false,
                        ) {
                            if !i_wins {
                                let used = cum_drop.get(&t).copied().unwrap_or(0.0);
                                let avail = (0.150 - used).max(0.0);
                                if avail >= 0.015 {
                                    let actual = drop_m.min(avail);
                                    drops.entry(li).and_modify(|v| *v = v.max(actual)).or_insert(actual);
                                }
                            }
                        }
                    }
                    if drops.is_empty() {
                        break;
                    }
                    cross_dropped = true;
                    for (li, drop_m) in drops {
                        let t = local_paved[li].0;
                        drop_tri_isolated(mesh, &mut isolated_tri, t, drop_m);
                        *cum_drop.entry(t).or_insert(0.0) += drop_m;
                        local_paved[li].1 = tri_pts(mesh, t);
                    }
                }
                if cross_dropped {
                    run_local_paved_antifight(key, mesh, &mut isolated_tri, &mut cum_drop, None);
                }
            }
        }

        // Step 4 (Pass B): S8 Retaining-wall verge closure AFTER Steps 1-3 so no `Layer::Verge`
        // triangle pokes above or sits flush inside any paved triangle (same-tile or neighbor).
        if !verge_tris.is_empty() {
            const VERGE_INTERIOR: [(f64, f64); 10] = [
                (1.0 / 3.0, 1.0 / 3.0),
                (0.60, 0.20),
                (0.20, 0.60),
                (0.20, 0.20),
                (0.80, 0.10),
                (0.10, 0.80),
                (0.10, 0.10),
                (0.48, 0.48),
                (0.48, 0.04),
                (0.04, 0.48),
            ];
            const VERGE_VERTS: [(f64, f64); 3] = [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)];

            let (mut vmin_x, mut vmax_x, mut vmin_z, mut vmax_z) =
                (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
            for &t in &verge_tris {
                for k in 0..3 {
                    let p = mesh.positions[mesh.indices[3 * t + k] as usize];
                    vmin_x = vmin_x.min(p[0] as f64);
                    vmax_x = vmax_x.max(p[0] as f64);
                    vmin_z = vmin_z.min(p[2] as f64);
                    vmax_z = vmax_z.max(p[2] as f64);
                }
            }

            let mut paved_tris: Vec<([[f64; 3]; 3], [f64; 4])> = Vec::new();
            let collect_paved = |m: &TileMesh, out: &mut Vec<([[f64; 3]; 3], [f64; 4])>| {
                for (t, layer) in m.layers.iter().enumerate() {
                    if !matches!(layer, Layer::Carriageway | Layer::CurbTop | Layer::Ramp | Layer::Sidewalk) {
                        continue;
                    }
                    let p = tri_pts(m, t);
                    let bb = tri_bbox(&p);
                    if bb[1] < vmin_x - 1.0 || bb[0] > vmax_x + 1.0 || bb[3] < vmin_z - 1.0 || bb[2] > vmax_z + 1.0 {
                        continue;
                    }
                    out.push((p, bb));
                }
            };
            collect_paved(mesh, &mut paved_tris);
            for (_, nm) in &neighbor_meshes {
                collect_paved(nm, &mut paved_tris);
            }

            let mut pgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (ti, (_, bb)) in paved_tris.iter().enumerate() {
                insert_grid(&mut pgrid, ti, bb, 16.0);
            }

            let paved_min_max_at = |x: f64, z: f64, ref_y: f64| -> Option<(f64, f64)> {
                let k = ((x / 16.0).floor() as i32, (z / 16.0).floor() as i32);
                let list = pgrid.get(&k)?;
                let mut best: Option<(f64, f64)> = None;
                for &ti in list {
                    let (p, bb) = &paved_tris[ti];
                    if x < bb[0] - 1e-4 || x > bb[1] + 1e-4 || z < bb[2] - 1e-4 || z > bb[3] + 1e-4 {
                        continue;
                    }
                    if let Some(h) = tri_height_at(p, x, z) {
                        // Ignore distant elevated decks (> 2 m above verge) when computing ground tuck.
                        if h - ref_y > 2.0 {
                            continue;
                        }
                        best = Some(best.map_or((h, h), |(lo, hi)| (lo.min(h), hi.max(h))));
                    }
                }
                best
            };

            for &t in &verge_tris {
                let p = tri_pts(mesh, t);
                let mut needs_tuck = false;
                let mut max_drop = 0.0f64;
                // Strictly interior points of a verge overlapping paving (including internal
                // seams between adjacent paved triangles) must sit cleanly underneath paving
                // with full margin for bounded (<= 150 mm) neighbor paved drops.
                for &(wa, wb) in &VERGE_INTERIOR {
                    let wc = 1.0 - wa - wb;
                    let x = p[0][0] * wa + p[1][0] * wb + p[2][0] * wc;
                    let z = p[0][2] * wa + p[1][2] * wb + p[2][2] * wc;
                    let vy = p[0][1] * wa + p[1][1] * wb + p[2][1] * wc;
                    if let Some((py_min, py_max)) = paved_min_max_at(x, z, vy) {
                        if vy > py_max + 0.002 || vy > py_min - 0.155 {
                            needs_tuck = true;
                            max_drop = max_drop.max(vy - (py_min - 0.185));
                        }
                    }
                }
                for &(wa, wb) in &VERGE_VERTS {
                    let wc = 1.0 - wa - wb;
                    let x = p[0][0] * wa + p[1][0] * wb + p[2][0] * wc;
                    let z = p[0][2] * wa + p[1][2] * wb + p[2][2] * wc;
                    let vy = p[0][1] * wa + p[1][1] * wb + p[2][1] * wc;
                    if let Some((py_min, py_max)) = paved_min_max_at(x, z, vy) {
                        if vy > py_max + 0.002 {
                            needs_tuck = true;
                            max_drop = max_drop.max(vy - (py_min - 0.185));
                        }
                    }
                }
                if needs_tuck && max_drop > 0.0 {
                    drop_tri_isolated(mesh, &mut isolated_tri, t, max_drop);
                }
            }

            // Step 3 (Pass C): Exact 2D-clip convergent verge anti-fight (up to 6 iterations):
            // paved ALWAYS beats verge, and between two verges only the loser drops!
            struct AllTri {
                local_t: Option<usize>,
                is_verge: bool,
                sort_key: ((i32, i32), usize),
                pts: [[f64; 3]; 3],
                bb: [f64; 4],
            }
            let mut all_walk: Vec<AllTri> = Vec::new();
            let mut vgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
            for (t, &layer) in mesh.layers.iter().enumerate() {
                if !layer.walkable() {
                    continue;
                }
                let pts = tri_pts(mesh, t);
                let bb = tri_bbox(&pts);
                if layer != Layer::Verge
                    && (bb[1] < vmin_x - 1.0 || bb[0] > vmax_x + 1.0 || bb[3] < vmin_z - 1.0 || bb[2] > vmax_z + 1.0)
                {
                    continue;
                }
                let idx = all_walk.len();
                insert_grid(&mut vgrid, idx, &bb, 8.0);
                all_walk.push(AllTri {
                    local_t: Some(t),
                    is_verge: layer == Layer::Verge,
                    sort_key: (key, t),
                    pts,
                    bb,
                });
            }
            let local_all_count = all_walk.len();
            for (nk, nm) in &neighbor_meshes {
                for (u, &layer) in nm.layers.iter().enumerate() {
                    if !layer.walkable() {
                        continue;
                    }
                    let pts = tri_pts(nm, u);
                    let bb = tri_bbox(&pts);
                    if bb[1] < vmin_x - 1.0 || bb[0] > vmax_x + 1.0 || bb[3] < vmin_z - 1.0 || bb[2] > vmax_z + 1.0 {
                        continue;
                    }
                    let idx = all_walk.len();
                    insert_grid(&mut vgrid, idx, &bb, 8.0);
                    all_walk.push(AllTri {
                        local_t: None,
                        is_verge: layer == Layer::Verge,
                        sort_key: (*nk, u),
                        pts,
                        bb,
                    });
                }
            }

            let mut verge_pairs: Vec<(usize, usize)> = Vec::new();
            let mut seen_j: Vec<usize> = Vec::new();
            for wi in 0..local_all_count {
                if !all_walk[wi].is_verge {
                    continue;
                }
                seen_j.clear();
                let bb = all_walk[wi].bb;
                let gx0 = (bb[0] / 8.0).floor() as i32;
                let gx1 = (bb[1] / 8.0).floor() as i32;
                let gz0 = (bb[2] / 8.0).floor() as i32;
                let gz1 = (bb[3] / 8.0).floor() as i32;
                for gz in gz0..=gz1 {
                    for gx in gx0..=gx1 {
                        let Some(bucket) = vgrid.get(&(gx, gz)) else { continue };
                        for &wj in bucket {
                            if wj == wi {
                                continue;
                            }
                            if all_walk[wj].is_verge && wj < local_all_count && wj < wi {
                                continue;
                            }
                            let qbb = all_walk[wj].bb;
                            if bb[1] < qbb[0] - 1e-4
                                || bb[0] > qbb[1] + 1e-4
                                || bb[3] < qbb[2] - 1e-4
                                || bb[2] > qbb[3] + 1e-4
                            {
                                continue;
                            }
                            seen_j.push(wj);
                        }
                    }
                }
                seen_j.sort_unstable();
                seen_j.dedup();
                for &wj in &seen_j {
                    verge_pairs.push((wi, wj));
                }
            }

            for _iter in 0..6 {
                let mut drops: BTreeMap<usize, f64> = BTreeMap::new();
                for &(wi, wj) in &verge_pairs {
                    if let Some((i_wins, drop_m)) = eval_tri_pair_exact(
                        &all_walk[wi].pts,
                        all_walk[wi].sort_key,
                        all_walk[wi].is_verge,
                        &all_walk[wj].pts,
                        all_walk[wj].sort_key,
                        all_walk[wj].is_verge,
                    ) {
                        if i_wins {
                            if all_walk[wj].is_verge && all_walk[wj].local_t.is_some() {
                                drops.entry(wj).and_modify(|v| *v = v.max(drop_m)).or_insert(drop_m);
                            }
                        } else {
                            drops.entry(wi).and_modify(|v| *v = v.max(drop_m)).or_insert(drop_m);
                        }
                    }
                }
                if drops.is_empty() {
                    break;
                }
                for (wi, drop_m) in drops {
                    let t = all_walk[wi].local_t.unwrap();
                    drop_tri_isolated(mesh, &mut isolated_tri, t, drop_m);
                    all_walk[wi].pts = tri_pts(mesh, t);
                }
            }
        }

        // 3. Populate exact 32-byte `VertexSemantics` for every vertex from `eo-streetscape`!
        let sw = self.streetscape_tile(key);
        let gutter_rgb = crate::mesh::gutter_rgb();
        let pad_rgb = crate::mesh::pad_rgb();
        let mut vlayer = vec![Layer::Carriageway; mesh.positions.len()];
        for (t, &layer) in mesh.layers.iter().enumerate() {
            for k in 0..3 {
                vlayer[mesh.indices[3 * t + k] as usize] = layer;
            }
        }

        // Precompute AABB-indexed lane polylines, red-curb masks, and crosswalk polygons ONCE per tile!
        struct PreLane {
            id: u16,
            pts: Vec<P2>,
            len: f64,
            width_m: f64,
            bb: [f64; 4],
        }
        let mut pre_lanes: Vec<PreLane> = Vec::new();
        let mut pre_red_curbs: Vec<(&[P2], [f64; 4])> = Vec::new();
        let mut pre_crosswalks: Vec<(&[P2], [f64; 4])> = Vec::new();
        if let Some(ref sw) = sw {
            for (li, lane) in sw.contract.traffic_graph.lanes.iter().enumerate() {
                if lane.centerline_3d.len() < 2 {
                    continue;
                }
                let pts: Vec<P2> = lane.centerline_3d.iter().map(|q| [q[0], q[2]]).collect();
                let (mn, mx) = eo_streetscape::geom2d::bbox(&pts);
                let pad = lane.width_m * 0.6 + 0.5;
                pre_lanes.push(PreLane {
                    id: (li as u16).saturating_add(1),
                    len: eo_streetscape::geom2d::polyline_length(&pts),
                    pts,
                    width_m: lane.width_m,
                    bb: [mn[0] - pad, mx[0] + pad, mn[1] - pad, mx[1] + pad],
                });
            }
            for m in &sw.contract.parking_map.no_park_masks {
                if m.reason == NoParkReason::RedCurbDaylighting && m.polygon_2d.len() >= 3 {
                    let (mn, mx) = eo_streetscape::geom2d::bbox(&m.polygon_2d);
                    pre_red_curbs.push((&m.polygon_2d, [mn[0], mx[0], mn[1], mx[1]]));
                }
            }
            for cw in &sw.contract.pedestrian_graph.crosswalks {
                if cw.polygon_2d.len() >= 3 {
                    let (mn, mx) = eo_streetscape::geom2d::bbox(&cw.polygon_2d);
                    pre_crosswalks.push((&cw.polygon_2d, [mn[0], mx[0], mn[1], mx[1]]));
                }
            }
        }

        let mut semantics = Vec::with_capacity(mesh.positions.len());
        let tile_seed = (stable_id("tile", &format!("{}:{}", key.0, key.1)) & 0xFFFF_FFFF) as u32;

        for (vi, &p) in mesh.positions.iter().enumerate() {
            let layer = vlayer[vi];
            let rgb = mesh.colors[vi] & 0x00ff_ffff;
            let skind = match layer {
                Layer::Carriageway => {
                    if rgb == gutter_rgb {
                        SurfaceKind::Gutter
                    } else if rgb == pad_rgb {
                        SurfaceKind::JunctionPad
                    } else {
                        SurfaceKind::Asphalt
                    }
                }
                Layer::CurbFace => SurfaceKind::CurbFace,
                Layer::CurbTop => SurfaceKind::CurbTop,
                Layer::Sidewalk => SurfaceKind::Sidewalk,
                Layer::Ramp => SurfaceKind::CurbRamp,
                Layer::Verge => SurfaceKind::Verge,
                Layer::Marking => SurfaceKind::Marking,
                Layer::Ground => SurfaceKind::Grass,
            };

            let mut lane_id: u16 = 0;
            let mut uv = [p[0], p[2]];
            let mut wheel_path_coord: f32 = -2.0;
            let mut stop_line_dist_m: f32 = -1.0;
            let kerb_val = mesh.kerb.get(vi).copied().unwrap_or(-1.0);
            let gutter_dist_m = if kerb_val >= 0.0 { kerb_val } else { -1.0 };
            let mut flags: u32 = 0;

            if skind == SurfaceKind::JunctionPad {
                flags |= sem_flags::JUNCTION | sem_flags::NO_PARK_ZONE;
            } else if skind == SurfaceKind::CurbRamp {
                flags |= sem_flags::TACTILE_DOME | sem_flags::NO_PARK_ZONE;
            } else if skind == SurfaceKind::Gutter {
                flags |= sem_flags::LOW_SPOT;
            }

            let p2: P2 = [p[0] as f64, p[2] as f64];
            if matches!(skind, SurfaceKind::Asphalt | SurfaceKind::BikeLane) && !pre_lanes.is_empty() {
                // Project onto nearest `eo-streetscape` drivable lane for true lane_id,
                // longitudinal/lateral UV, wheel_path_coord, and stop_line_dist_m!
                let mut best_lane: Option<(u16, f64, f64, f64, f64, f64)> = None;
                for lane in &pre_lanes {
                    if p2[0] < lane.bb[0] || p2[0] > lane.bb[1] || p2[1] < lane.bb[2] || p2[1] > lane.bb[3] {
                        continue;
                    }
                    if let Some((s, signed_off, d, _)) = project_point_to_polyline(p2, &lane.pts) {
                        if d <= lane.width_m * 0.55 && best_lane.is_none_or(|b| d < b.5) {
                            best_lane = Some((lane.id, s, signed_off, lane.width_m, (lane.len - s).max(0.0), d));
                        }
                    }
                }
                if let Some((lid, s, signed_off, lw, d_stop, _)) = best_lane {
                    lane_id = lid;
                    uv = [s as f32, signed_off as f32];
                    wheel_path_coord = (signed_off / (lw * 0.5).max(0.5)).clamp(-1.0, 1.0) as f32;
                    stop_line_dist_m = d_stop as f32;
                }
            }
            // Tag red-curb daylighting and crosswalk flags from `eo-streetscape` masks.
            if matches!(skind, SurfaceKind::CurbFace | SurfaceKind::CurbTop | SurfaceKind::Gutter)
                && pre_red_curbs.iter().any(|(poly, bb)| {
                    p2[0] >= bb[0] && p2[0] <= bb[1] && p2[1] >= bb[2] && p2[1] <= bb[3] && point_in_polygon(p2, poly)
                })
            {
                flags |= sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE;
            }
            if skind == SurfaceKind::Marking
                && pre_crosswalks.iter().any(|(poly, bb)| {
                    p2[0] >= bb[0] && p2[0] <= bb[1] && p2[1] >= bb[2] && p2[1] <= bb[3] && point_in_polygon(p2, poly)
                })
            {
                flags |= sem_flags::CROSSWALK;
            }

            semantics.push(VertexSemantics {
                surface_kind: skind as u8,
                material_id: skind as u8,
                lane_id,
                uv,
                wheel_path_coord,
                stop_line_dist_m,
                gutter_dist_m,
                wear_seed: tile_seed ^ ((skind as u32) << 16),
                flags,
            });
        }
        mesh.semantics = semantics;
    }
    /// Convert a native `eo-streetscape` `StreetscapeTileMesh` into `eo-street`'s `TileMesh`,
    /// mapping `SurfaceKind -> Layer` and SF-calibrated `StreetMaterial` tints while preserving
    /// exact 32-byte `VertexSemantics` verbatim and keeping ground paving cleanly above `carpet_y`.
    fn convert_streetscape_tile_mesh(
        &self,
        stm: &StreetscapeTileMesh,
        lod: StreetscapeLod,
    ) -> TileMesh {
        let mat = crate::material::StreetMaterial::get();
        let asphalt_rgba = crate::mesh::rgba(mat.tint("arterial"));
        let gutter_rgba = crate::mesh::rgba(mat.tint("gutterPan"));
        let curb_face_rgba = crate::mesh::rgba(mat.tint("curbFace"));
        let curb_top_rgba = crate::mesh::rgba(mat.tint("curbTop"));
        let walk_rgba = crate::mesh::rgba(mat.tint("sidewalk"));
        let ramp_rgba = crate::mesh::rgba(mat.tint("ramp"));
        let verge_rgba = crate::mesh::rgba(mat.tint("verge"));
        // Muted hillside garden olive-green turf colour (`HillsideNatural`, `lane_id == 0`)
        // routed to 4K CC0 PBR `CC0_L_GRASS004` + `CC0_L_LEAFY_GRASS` (`cc0_ground_sets`:
        // g > 1.08*r, g > 1.2*b, luma > 0.055), and deep shadowed mossy garden soil/forest-floor
        // (`FormalOrnamental`, `lane_id == 1`, linear luma ~0.040 < 0.055, g > 1.08*r, g > 1.2*b)
        // routed to 4K CC0 PBR `CC0_L_FOREST_FLOOR` / `CC0_L_FOREST_LEAVES_04` + `CC0_L_LEAFY_GRASS`
        // so lush dark boxwood hedges and pastel hydrangea blooms pop over natural dark garden earth!
        let terrace_grass_rgb: u32 = 74u32 | (96u32 << 8) | (56u32 << 16);
        let terrace_garden_soil_rgb: u32 = 48u32 | (60u32 << 8) | (36u32 << 16);
        let terrace_grass_rgba: u32 = if lod == StreetscapeLod::Near {
            terrace_grass_rgb | (TERRACE_GROUND_MARK << 24)
        } else {
            terrace_grass_rgb | (255u32 << 24)
        };
        let terrace_garden_soil_rgba: u32 = if lod == StreetscapeLod::Near {
            terrace_garden_soil_rgb | (TERRACE_GROUND_MARK << 24)
        } else {
            terrace_garden_soil_rgb | (255u32 << 24)
        };
        let bike_rgba = self
            .bike_dims
            .as_ref()
            .filter(|_| self.o.bikeways)
            .map(|d| {
                let green = if self.o.surveyed_frontages && self.o.bike_lane_green {
                    crate::bikeway::srgb_bytes(d.green)
                } else {
                    crate::bikeway::albedo_bytes(d.green)
                };
                crate::mesh::rgba(green)
            })
            .unwrap_or_else(|| crate::mesh::rgba(mat.tint("markingBikeGreen")));

        let layers: Vec<Layer> = stm
            .surface_kinds
            .iter()
            .map(|&sk| match sk {
                SurfaceKind::Asphalt
                | SurfaceKind::Gutter
                | SurfaceKind::JunctionPad
                | SurfaceKind::BikeLane
                | SurfaceKind::ParkingLot
                | SurfaceKind::Plaza => Layer::Carriageway,
                SurfaceKind::CurbFace | SurfaceKind::RetainingWall | SurfaceKind::Handrail => {
                    Layer::CurbFace
                }
                SurfaceKind::CurbTop => Layer::CurbTop,
                SurfaceKind::Sidewalk | SurfaceKind::DrivewayApron | SurfaceKind::Median => Layer::Sidewalk,
                SurfaceKind::CurbRamp => Layer::Ramp,
                SurfaceKind::Verge | SurfaceKind::Grass => Layer::Verge,
                SurfaceKind::Marking => Layer::Marking,
            })
            .collect();

        let n_verts = stm.positions.len();
        let mut positions = stm.positions.clone();
        let mut colors = Vec::with_capacity(n_verts);
        let mut kerb = Vec::with_capacity(n_verts);
        for vi in 0..n_verts {
            let sem = stm.semantics[vi];
            let is_red = (sem.flags & sem_flags::RED_CURB) != 0;
            let is_ground_lvl = (sem.flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND)) == 0;
            let is_switchback_grass =
                self.o.switchback_streets && sem.surface_kind == SurfaceKind::Grass as u8;
            if is_ground_lvl
                && (!matches!(
                    sem.surface_kind,
                    x if x == SurfaceKind::Verge as u8
                        || x == SurfaceKind::Grass as u8
                        || x == SurfaceKind::CurbFace as u8
                        || x == SurfaceKind::RetainingWall as u8
                        || x == SurfaceKind::Handrail as u8
                ) || is_switchback_grass)
            {
                let p = positions[vi];
                let lift = if sem.surface_kind == SurfaceKind::Marking as u8 {
                    0.035
                } else if is_switchback_grass {
                    0.025
                } else {
                    0.022
                };
                let floor = (self.carpet_y(p[0] as f64, p[2] as f64) + lift) as f32;
                if positions[vi][1] < floor {
                    positions[vi][1] = floor;
                }
            }
            let base_c = match sem.surface_kind {
                x if x == SurfaceKind::Asphalt as u8
                    || x == SurfaceKind::JunctionPad as u8
                    || x == SurfaceKind::ParkingLot as u8 => asphalt_rgba,
                x if x == SurfaceKind::Gutter as u8 => gutter_rgba,
                x if x == SurfaceKind::CurbFace as u8 => {
                    if is_red { stm.colors[vi] } else { curb_face_rgba }
                }
                x if x == SurfaceKind::RetainingWall as u8 => curb_face_rgba,
                x if x == SurfaceKind::CurbTop as u8 => {
                    if is_red { stm.colors[vi] } else { curb_top_rgba }
                }
                x if x == SurfaceKind::Sidewalk as u8
                    || x == SurfaceKind::DrivewayApron as u8
                    || x == SurfaceKind::Plaza as u8
                    || x == SurfaceKind::Median as u8 => walk_rgba,
                x if x == SurfaceKind::CurbRamp as u8 => ramp_rgba,
                x if x == SurfaceKind::Grass as u8 && self.o.switchback_streets => {
                    if sem.lane_id == 1 {
                        terrace_garden_soil_rgba
                    } else {
                        terrace_grass_rgba
                    }
                }
                x if x == SurfaceKind::Verge as u8 || x == SurfaceKind::Grass as u8 => verge_rgba,
                x if x == SurfaceKind::BikeLane as u8 => bike_rgba,
                x if x == SurfaceKind::Handrail as u8 => crate::mesh::rgba([31, 35, 40]),
                _ => stm.colors[vi],
            };
            let c = real_paving_vertex_rgba(mat, sem, base_c);
            colors.push(c);
            let k = if sem.surface_kind == SurfaceKind::CurbFace as u8 {
                sem.uv[1].max(0.0)
            } else if sem.surface_kind == SurfaceKind::Marking as u8 {
                0.5
            } else if sem.gutter_dist_m >= 0.0 {
                sem.gutter_dist_m
            } else {
                -1.0
            };
            kerb.push(k);
        }

        let mut mesh = TileMesh {
            positions,
            normals: stm.normals.clone(),
            colors,
            indices: stm.indices.clone(),
            layers,
            kerb,
            semantics: stm.semantics.clone(),
            edge_paving: Vec::new(),
        };
        // Conformal edge-length subdivision (<= 8.0 m, matching the 8 m elevation grid) on
        // ground paving triangles so wide ear-cut junction/sidewalk polygons follow steep SF
        // hill crests without chord-dipping below `carpet_y` — and because each edge split
        // depends ONLY on the edge's own 2D endpoints, adjacent triangles and cross-tile edges
        // split identically with zero T-junctions or cracks!
        self.subdivide_ground_paving_to_terrain(&mut mesh, 4.0);
        Self::lift_ground_markings_over_carriageway(&mut mesh);
        mesh
    }

    /// Ensure every ground-level `Layer::Marking` vertex stays cleanly `>= 14 mm` above the
    /// exact barycentric height of any covering ground `Layer::Carriageway` triangle in this tile
    /// so double-yellow centerlines and lane stripes never dip under longer carriageway chords on
    /// steep SF hill crests or concave sags (e.g. Upper Terrace).
    fn lift_ground_markings_over_carriageway(mesh: &mut TileMesh) {
        let tri_count = mesh.layers.len();
        let mut carr_tris: Vec<([[f64; 3]; 3], [f64; 4])> = Vec::new();
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for t in 0..tri_count {
            if mesh.layers[t] != Layer::Carriageway {
                continue;
            }
            let i0 = mesh.indices[3 * t] as usize;
            if (mesh.semantics[i0].flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND)) != 0 {
                continue;
            }
            let p0 = mesh.positions[i0];
            let p1 = mesh.positions[mesh.indices[3 * t + 1] as usize];
            let p2 = mesh.positions[mesh.indices[3 * t + 2] as usize];
            let pts = [
                [p0[0] as f64, p0[1] as f64, p0[2] as f64],
                [p1[0] as f64, p1[1] as f64, p1[2] as f64],
                [p2[0] as f64, p2[1] as f64, p2[2] as f64],
            ];
            let bb = [
                pts[0][0].min(pts[1][0]).min(pts[2][0]),
                pts[0][0].max(pts[1][0]).max(pts[2][0]),
                pts[0][2].min(pts[1][2]).min(pts[2][2]),
                pts[0][2].max(pts[1][2]).max(pts[2][2]),
            ];
            let idx = carr_tris.len();
            carr_tris.push((pts, bb));
            let gx0 = (bb[0] / 8.0).floor() as i32;
            let gx1 = (bb[1] / 8.0).floor() as i32;
            let gz0 = (bb[2] / 8.0).floor() as i32;
            let gz1 = (bb[3] / 8.0).floor() as i32;
            for gz in gz0..=gz1 {
                for gx in gx0..=gx1 {
                    grid.entry((gx, gz)).or_default().push(idx);
                }
            }
        }
        if carr_tris.is_empty() {
            return;
        }
        let mut touched = vec![false; mesh.positions.len()];
        for t in 0..tri_count {
            if mesh.layers[t] != Layer::Marking {
                continue;
            }
            let i0 = mesh.indices[3 * t] as usize;
            if (mesh.semantics[i0].flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND)) != 0 {
                continue;
            }
            for k in 0..3 {
                let vi = mesh.indices[3 * t + k] as usize;
                if touched[vi] {
                    continue;
                }
                touched[vi] = true;
                let p = mesh.positions[vi];
                let (x, y, z) = (p[0] as f64, p[1] as f64, p[2] as f64);
                let cell = ((x / 8.0).floor() as i32, (z / 8.0).floor() as i32);
                let Some(bucket) = grid.get(&cell) else { continue };
                let mut best_y: Option<f64> = None;
                for &ci in bucket {
                    let (pts, bb) = carr_tris[ci];
                    if x < bb[0] - 0.02 || x > bb[1] + 0.02 || z < bb[2] - 0.02 || z > bb[3] + 0.02 {
                        continue;
                    }
                    let (ax, az) = (pts[0][0], pts[0][2]);
                    let (bx, bz) = (pts[1][0], pts[1][2]);
                    let (cx, cz) = (pts[2][0], pts[2][2]);
                    let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
                    if det.abs() < 1e-10 {
                        continue;
                    }
                    let w0 = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
                    let w1 = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -0.02 && w1 >= -0.02 && w2 >= -0.02 {
                        let cy = w0 * pts[0][1] + w1 * pts[1][1] + w2 * pts[2][1];
                        if (cy - y).abs() < 1.5 {
                            best_y = Some(best_y.map_or(cy, |b| b.max(cy)));
                        }
                    }
                }
                if let Some(cy) = best_y {
                    let min_y = (cy + 0.014) as f32;
                    if mesh.positions[vi][1] < min_y {
                        mesh.positions[vi][1] = min_y;
                    }
                }
            }
        }
    }

    fn subdivide_ground_paving_to_terrain(&self, mesh: &mut TileMesh, max_edge_m: f64) {
        let max_sq = max_edge_m * max_edge_m;
        for _pass in 0..4 {
            let tri_count = mesh.layers.len();
            let mut any_split = false;
            let mut edge_mid: HashMap<(u32, u32), u32> = HashMap::new();
            let mut new_indices: Vec<u32> = Vec::with_capacity(mesh.indices.len());
            let mut new_layers: Vec<Layer> = Vec::with_capacity(tri_count);

            for t in 0..tri_count {
                let layer = mesh.layers[t];
                let i0 = mesh.indices[3 * t];
                let i1 = mesh.indices[3 * t + 1];
                let i2 = mesh.indices[3 * t + 2];
                let is_ground_paving = matches!(
                    layer,
                    Layer::Carriageway | Layer::CurbTop | Layer::Sidewalk | Layer::Ramp | Layer::Marking
                ) && (mesh.semantics[i0 as usize].flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND)) == 0;
                if !is_ground_paving {
                    new_indices.extend_from_slice(&[i0, i1, i2]);
                    new_layers.push(layer);
                    continue;
                }
                let p0 = mesh.positions[i0 as usize];
                let p1 = mesh.positions[i1 as usize];
                let p2 = mesh.positions[i2 as usize];
                let lift = if layer == Layer::Marking { 0.035 } else { 0.022 };
                // Split an edge ONLY when > max_edge_m AND its midpoint actually dips below
                // `carpet_y + lift` (pure function of the two edge endpoints -> 100% conformal,
                // zero T-junctions, and ZERO extra vertices on flat/valley tiles!).
                let edge_needs_split = |a: [f32; 3], b: [f32; 3]| -> bool {
                    let dx = (b[0] - a[0]) as f64;
                    let dz = (b[2] - a[2]) as f64;
                    if dx * dx + dz * dz <= max_sq {
                        return false;
                    }
                    let mx = 0.5 * (a[0] as f64 + b[0] as f64);
                    let mz = 0.5 * (a[2] as f64 + b[2] as f64);
                    let mid_y = 0.5 * (a[1] as f64 + b[1] as f64);
                    self.carpet_y(mx, mz) + lift > mid_y + 0.002
                };
                let s01 = edge_needs_split(p0, p1);
                let s12 = edge_needs_split(p1, p2);
                let s20 = edge_needs_split(p2, p0);
                if !(s01 || s12 || s20) {
                    new_indices.extend_from_slice(&[i0, i1, i2]);
                    new_layers.push(layer);
                    continue;
                }
                any_split = true;
                let mut get_mid = |a: u32, b: u32| -> u32 {
                    let key = if a < b { (a, b) } else { (b, a) };
                    if let Some(&m) = edge_mid.get(&key) {
                        return m;
                    }
                    let pa = mesh.positions[a as usize];
                    let pb = mesh.positions[b as usize];
                    let mx = 0.5 * (pa[0] + pb[0]);
                    let mz = 0.5 * (pa[2] + pb[2]);
                    let floor = (self.carpet_y(mx as f64, mz as f64) + lift) as f32;
                    let my = (0.5 * (pa[1] + pb[1])).max(floor);
                    let na = mesh.normals[a as usize];
                    let nb = mesh.normals[b as usize];
                    let nx = na[0] + nb[0];
                    let ny = na[1] + nb[1];
                    let nz = na[2] + nb[2];
                    let nl = (nx * nx + ny * ny + nz * nz).sqrt();
                    let nm = if nl > 1e-6 { [nx / nl, ny / nl, nz / nl] } else { [0.0, 1.0, 0.0] };
                    let sa = mesh.semantics[a as usize];
                    let sb = mesh.semantics[b as usize];
                    let mut sm = sa;
                    sm.uv = [0.5 * (sa.uv[0] + sb.uv[0]), 0.5 * (sa.uv[1] + sb.uv[1])];
                    sm.wheel_path_coord = 0.5 * (sa.wheel_path_coord + sb.wheel_path_coord);
                    sm.stop_line_dist_m = 0.5 * (sa.stop_line_dist_m + sb.stop_line_dist_m);
                    sm.gutter_dist_m = 0.5 * (sa.gutter_dist_m + sb.gutter_dist_m);
                    let idx = mesh.positions.len() as u32;
                    mesh.positions.push([mx, my, mz]);
                    mesh.normals.push(nm);
                    mesh.colors.push(mesh.colors[a as usize]);
                    mesh.kerb.push(0.5 * (mesh.kerb[a as usize] + mesh.kerb[b as usize]));
                    mesh.semantics.push(sm);
                    edge_mid.insert(key, idx);
                    idx
                };

                match (s01, s12, s20) {
                    (true, true, true) => {
                        let m01 = get_mid(i0, i1);
                        let m12 = get_mid(i1, i2);
                        let m20 = get_mid(i2, i0);
                        for tri in [[i0, m01, m20], [m01, i1, m12], [m20, m12, i2], [m01, m12, m20]] {
                            new_indices.extend_from_slice(&tri);
                            new_layers.push(layer);
                        }
                    }
                    (true, true, false) => {
                        let m01 = get_mid(i0, i1);
                        let m12 = get_mid(i1, i2);
                        for tri in [[i0, m01, i2], [m01, i1, m12], [m01, m12, i2]] {
                            new_indices.extend_from_slice(&tri);
                            new_layers.push(layer);
                        }
                    }
                    (true, false, true) => {
                        let m01 = get_mid(i0, i1);
                        let m20 = get_mid(i2, i0);
                        for tri in [[i0, m01, m20], [m01, i1, i2], [m01, i2, m20]] {
                            new_indices.extend_from_slice(&tri);
                            new_layers.push(layer);
                        }
                    }
                    (false, true, true) => {
                        let m12 = get_mid(i1, i2);
                        let m20 = get_mid(i2, i0);
                        for tri in [[i0, i1, m12], [i0, m12, m20], [m20, m12, i2]] {
                            new_indices.extend_from_slice(&tri);
                            new_layers.push(layer);
                        }
                    }
                    (true, false, false) => {
                        let m01 = get_mid(i0, i1);
                        for tri in [[i0, m01, i2], [m01, i1, i2]] {
                            new_indices.extend_from_slice(&tri);
                            new_layers.push(layer);
                        }
                    }
                    (false, true, false) => {
                        let m12 = get_mid(i1, i2);
                        for tri in [[i0, i1, m12], [i0, m12, i2]] {
                            new_indices.extend_from_slice(&tri);
                            new_layers.push(layer);
                        }
                    }
                    (false, false, true) => {
                        let m20 = get_mid(i2, i0);
                        for tri in [[i0, i1, m20], [m20, i1, i2]] {
                            new_indices.extend_from_slice(&tri);
                            new_layers.push(layer);
                        }
                    }
                    (false, false, false) => unreachable!(),
                }
            }
            mesh.indices = new_indices;
            mesh.layers = new_layers;
            if !any_split {
                break;
            }
        }
    }
}

fn drop_tri_isolated(mesh: &mut TileMesh, isolated: &mut HashSet<usize>, t: usize, drop_m: f64) {
    let ids = [
        mesh.indices[3 * t] as usize,
        mesh.indices[3 * t + 1] as usize,
        mesh.indices[3 * t + 2] as usize,
    ];
    if isolated.insert(t) {
        let base = mesh.positions.len() as u32;
        for (k, &vi) in ids.iter().enumerate() {
            let mut pos = mesh.positions[vi];
            pos[1] -= drop_m as f32;
            mesh.positions.push(pos);
            mesh.normals.push(mesh.normals[vi]);
            mesh.colors.push(mesh.colors[vi]);
            mesh.kerb.push(mesh.kerb[vi]);
            if !mesh.semantics.is_empty() {
                mesh.semantics.push(mesh.semantics[vi]);
            }
            mesh.indices[3 * t + k] = base + k as u32;
        }
    } else {
        for &vi in &ids {
            mesh.positions[vi][1] -= drop_m as f32;
        }
    }
}

/// Pure same-tile convergent paved anti-fight using exact 2D triangle-triangle clipping.
/// When `roi` (`[min_x, max_x, min_z, max_z]`) is `Some`, only processes triangles intersecting
/// `roi` (fast border-band pass for neighbor tiles).
fn run_local_paved_antifight(
    key: (i32, i32),
    mesh: &mut TileMesh,
    isolated: &mut HashSet<usize>,
    cum_drop: &mut HashMap<usize, f64>,
    roi: Option<[f64; 4]>,
) {
    let mut walk_tris: Vec<(usize, [[f64; 3]; 3], [f64; 4])> = Vec::new();
    let mut wgrid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (t, layer) in mesh.layers.iter().enumerate() {
        if !layer.walkable() || *layer == Layer::Verge {
            continue;
        }
        let pts = tri_pts(mesh, t);
        let bb = tri_bbox(&pts);
        if let Some(r) = roi {
            if bb[1] < r[0] || bb[0] > r[1] || bb[3] < r[2] || bb[2] > r[3] {
                continue;
            }
        }
        let wi = walk_tris.len();
        insert_grid(&mut wgrid, wi, &bb, 8.0);
        walk_tris.push((t, pts, bb));
    }
    let n = walk_tris.len();
    if n < 2 {
        return;
    }

    let mut cand_pairs: Vec<(usize, usize)> = Vec::new();
    let mut seen_j: Vec<usize> = Vec::new();
    for wi in 0..n {
        seen_j.clear();
        let bb = walk_tris[wi].2;
        let gx0 = (bb[0] / 8.0).floor() as i32;
        let gx1 = (bb[1] / 8.0).floor() as i32;
        let gz0 = (bb[2] / 8.0).floor() as i32;
        let gz1 = (bb[3] / 8.0).floor() as i32;
        for gz in gz0..=gz1 {
            for gx in gx0..=gx1 {
                let Some(bucket) = wgrid.get(&(gx, gz)) else { continue };
                for &wj in bucket {
                    if wj <= wi {
                        continue;
                    }
                    let qbb = walk_tris[wj].2;
                    if bb[1] < qbb[0] - 1e-4
                        || bb[0] > qbb[1] + 1e-4
                        || bb[3] < qbb[2] - 1e-4
                        || bb[2] > qbb[3] + 1e-4
                    {
                        continue;
                    }
                    seen_j.push(wj);
                }
            }
        }
        seen_j.sort_unstable();
        seen_j.dedup();
        for &wj in &seen_j {
            cand_pairs.push((wi, wj));
        }
    }

    // Pass 0 (Watertight T-junction vertex weld): before dropping any overlapping sheet, detect
    // thin shared-edge / T-junction grazes (`2 * area / perim < 3 mm`) where a midpoint vertex
    // sits 0.4..15 mm off its neighbor's spanning edge over curved terrain. Snapping that vertex
    // in-place onto the spanning edge plane welds both sides to 0.000 mm with ZERO 25 mm stair-
    // step cracks and ZERO fighting-surface misses!
    let mut vert_to_wis: HashMap<u32, Vec<usize>> = HashMap::new();
    for (wi, &(t, _, _)) in walk_tris.iter().enumerate() {
        for k in 0..3 {
            vert_to_wis.entry(mesh.indices[3 * t + k]).or_default().push(wi);
        }
    }
    let plane_y_tri = |tri: &[[f64; 3]; 3], x: f64, z: f64| -> Option<f64> {
        let (ax, az, bx, bz, cx0, cz0) = (tri[0][0], tri[0][2], tri[1][0], tri[1][2], tri[2][0], tri[2][2]);
        let det = (bz - cz0) * (ax - cx0) + (cx0 - bx) * (az - cz0);
        if det.abs() < 1e-12 {
            return None;
        }
        let wa = ((bz - cz0) * (x - cx0) + (cx0 - bx) * (z - cz0)) / det;
        let wb = ((cz0 - az) * (x - cx0) + (ax - cx0) * (z - cz0)) / det;
        let wc = 1.0 - wa - wb;
        Some(wa * tri[0][1] + wb * tri[1][1] + wc * tri[2][1])
    };
    let pt_on_tri_edge_interior = |pt: [f64; 2], tri: &[[f64; 3]; 3]| -> bool {
        for e in 0..3 {
            let a = [tri[e][0], tri[e][2]];
            let b = [tri[(e + 1) % 3][0], tri[(e + 1) % 3][2]];
            let dx = b[0] - a[0];
            let dz = b[1] - a[1];
            let l2 = dx * dx + dz * dz;
            if l2 < 1e-6 {
                continue;
            }
            let t = ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dz) / l2;
            if t > 0.005 && t < 0.995 {
                let px = a[0] + dx * t;
                let pz = a[1] + dz * t;
                if (pt[0] - px).hypot(pt[1] - pz) <= 0.025 {
                    return true;
                }
            }
        }
        false
    };
    for _witer in 0..4 {
        let mut snaps: BTreeMap<u32, f32> = BTreeMap::new();
        for &(wi, wj) in &cand_pairs {
            let ti = walk_tris[wi].0;
            let tj = walk_tris[wj].0;
            // Fast reject: two triangles that already share 2 vertex indices share a watertight
            // edge; also skip triangles whose vertical spans are separated by > 30 mm.
            let ia = [mesh.indices[3 * ti], mesh.indices[3 * ti + 1], mesh.indices[3 * ti + 2]];
            let ib = [mesh.indices[3 * tj], mesh.indices[3 * tj + 1], mesh.indices[3 * tj + 2]];
            let shared_v = ia.iter().filter(|&&v| ib.contains(&v)).count();
            if shared_v >= 2 {
                continue;
            }
            let p = &walk_tris[wi].1;
            let q = &walk_tris[wj].1;
            let p_lo = p[0][1].min(p[1][1]).min(p[2][1]);
            let p_hi = p[0][1].max(p[1][1]).max(p[2][1]);
            let q_lo = q[0][1].min(q[1][1]).min(q[2][1]);
            let q_hi = q[0][1].max(q[1][1]).max(q[2][1]);
            if p_hi < q_lo - 0.03 || q_hi < p_lo - 0.03 {
                continue;
            }
            // 1. Pure T-junction weld (even when 2D overlap == 0, e.g. a midpoint vertex sitting
            //    0.1 mm along a neighbor's edge over curved terrain): snap the T-junction vertex
            //    directly onto the spanning edge plane.
            let mut snapped_any = false;
            for (src_t, dst_pts) in [(ti, q), (tj, p)] {
                for k in 0..3 {
                    let vi = mesh.indices[3 * src_t + k];
                    let vp = mesh.positions[vi as usize];
                    let pt2 = [vp[0] as f64, vp[2] as f64];
                    if pt_on_tri_edge_interior(pt2, dst_pts) {
                        if let Some(ty) = plane_y_tri(dst_pts, pt2[0], pt2[1]) {
                            let dy = (ty - vp[1] as f64).abs();
                            if dy > 0.0002 && dy <= 0.025 {
                                snaps.entry(vi).or_insert(ty as f32);
                                snapped_any = true;
                            }
                        }
                    }
                }
            }
            if snapped_any || !is_thin_paved_graze_fight(p, q) {
                continue;
            }
            // 2. Thin shared-edge graze fallback (< 3 mm thick): snap any grazing vertex of
            //    either triangle (higher-ID first) within 35 mm of the neighbor's boundary.
            for (src_t, dst_pts) in [(tj, p), (ti, q)] {
                let mut did_side = false;
                for k in 0..3 {
                    let vi = mesh.indices[3 * src_t + k];
                    let vp = mesh.positions[vi as usize];
                    let pt2 = [vp[0] as f64, vp[2] as f64];
                    let near_dst = (0..3).any(|e| {
                        let a = [dst_pts[e][0], dst_pts[e][2]];
                        let b = [dst_pts[(e + 1) % 3][0], dst_pts[(e + 1) % 3][2]];
                        eo_streetscape::geom2d::project_point_to_segment(pt2, a, b).2 <= 0.035
                    });
                    if near_dst {
                        if let Some(ty) = plane_y_tri(dst_pts, pt2[0], pt2[1]) {
                            let dy = (ty - vp[1] as f64).abs();
                            if dy > 0.0002 && dy <= 0.025 {
                                snaps.entry(vi).or_insert(ty as f32);
                                did_side = true;
                            }
                        }
                    }
                }
                if did_side {
                    break;
                }
            }
        }
        if snaps.is_empty() {
            break;
        }
        for (vi, ny) in snaps {
            mesh.positions[vi as usize][1] = ny;
            if let Some(wis) = vert_to_wis.get(&vi) {
                for &wi in wis {
                    let t = walk_tris[wi].0;
                    walk_tris[wi].1 = tri_pts(mesh, t);
                }
            }
        }
    }

    for _iter in 0..24 {
        let mut drops: BTreeMap<usize, f64> = BTreeMap::new();
        for &(wi, wj) in &cand_pairs {
            let ti = walk_tris[wi].0;
            let tj = walk_tris[wj].0;
            if let Some((i_wins, drop_m)) = eval_tri_pair_exact(
                &walk_tris[wi].1,
                (key, ti),
                false,
                &walk_tris[wj].1,
                (key, tj),
                false,
            ) {
                let loser = if i_wins { wj } else { wi };
                let t_loser = walk_tris[loser].0;
                let used = cum_drop.get(&t_loser).copied().unwrap_or(0.0);
                let avail = (0.350 - used).max(0.0);
                if avail >= 0.015 {
                    let actual = drop_m.min(avail);
                    drops.entry(loser).and_modify(|v| *v = v.max(actual)).or_insert(actual);
                }
            }
        }
        if drops.is_empty() {
            break;
        }
        for (wi, drop_m) in drops {
            let t = walk_tris[wi].0;
            drop_tri_isolated(mesh, isolated, t, drop_m);
            *cum_drop.entry(t).or_insert(0.0) += drop_m;
            walk_tris[wi].1 = tri_pts(mesh, t);
        }
    }
}

/// Exact 2D convex triangle-triangle overlap + affine vertical-difference evaluation.
/// Uses stack-allocated Sutherland-Hodgman clipping so thin overlap slivers and folded quads
/// are always caught while edge/vertex-sharing non-overlapping neighbors (`area == 0`) never
/// false-trigger. Returns `Some((p_wins, loser_drop_m))` iff the 2D overlap has any point with
/// `0.5 mm < |y_p - y_q| < 8 mm`.
fn eval_tri_pair_exact(
    p: &[[f64; 3]; 3],
    p_key: ((i32, i32), usize),
    p_is_verge: bool,
    q: &[[f64; 3]; 3],
    q_key: ((i32, i32), usize),
    q_is_verge: bool,
) -> Option<(bool, f64)> {
    // Orient `p` and `q` CCW in 2D (x, z).
    let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let mut poly = [[p[0][0], p[0][2]], [p[1][0], p[1][2]], [p[2][0], p[2][2]], [0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]];
    let mut n = 3usize;
    let p_area = cross2(poly[0], poly[1], poly[2]);
    if p_area.abs() < 1e-12 {
        return None;
    }
    if p_area < 0.0 {
        poly.swap(1, 2);
    }

    let mut q2 = [[q[0][0], q[0][2]], [q[1][0], q[1][2]], [q[2][0], q[2][2]]];
    let q_area = cross2(q2[0], q2[1], q2[2]);
    if q_area.abs() < 1e-12 {
        return None;
    }
    if q_area < 0.0 {
        q2.swap(1, 2);
    }

    // Sutherland-Hodgman clip `poly` against the 3 CCW half-planes of `q2`.
    // For verge-vs-verge pairs, include a 0.1 mm collinear-edge halo (wider than
    // `SurfaceTile::hits_at`'s `1e-6` barycentric tolerance) so opposite-facing skirts
    // meeting along a collinear edge still separate cleanly!
    let mut tmp = [[0.0f64; 2]; 8];
    let eps_scale = if p_is_verge && q_is_verge { 1e-4 } else { 1e-10 };
    for e in 0..3 {
        let a = q2[e];
        let b = q2[(e + 1) % 3];
        let edge_tol = eps_scale * (b[0] - a[0]).hypot(b[1] - a[1]).max(1.0);
        let mut out_n = 0usize;
        if n == 0 {
            return None;
        }
        let mut prev = poly[n - 1];
        let mut prev_in = cross2(a, b, prev) >= -edge_tol;
        for i in 0..n {
            let cur = poly[i];
            let cur_in = cross2(a, b, cur) >= -edge_tol;
            if cur_in != prev_in {
                let d_prev = cross2(a, b, prev);
                let d_cur = cross2(a, b, cur);
                let denom = d_prev - d_cur;
                if denom.abs() > 1e-14 && out_n < 8 {
                    let t = (d_prev / denom).clamp(0.0, 1.0);
                    tmp[out_n] = [prev[0] + (cur[0] - prev[0]) * t, prev[1] + (cur[1] - prev[1]) * t];
                    out_n += 1;
                }
            }
            if cur_in && out_n < 8 {
                tmp[out_n] = cur;
                out_n += 1;
            }
            prev = cur;
            prev_in = cur_in;
        }
        n = out_n;
        poly[..n].copy_from_slice(&tmp[..n]);
    }

    if n < 2 || (n < 3 && !(p_is_verge && q_is_verge)) {
        return None;
    }
    let mut area2 = 0.0f64;
    let (mut cx, mut cz) = (0.0f64, 0.0f64);
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
        cx += a[0];
        cz += a[1];
    }
    let overlap_area = area2.abs() * 0.5;
    if overlap_area < 1e-6 && !(p_is_verge && q_is_verge) {
        return None;
    }
    if !(p_is_verge || q_is_verge) {
        let mut perim = 0.0f64;
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            perim += (b[0] - a[0]).hypot(b[1] - a[1]);
        }
        // After Pass 0 welds T-junction vertices, any remaining sub-0.6mm `f32`-ULP shared-edge
        // graze is pure float rounding and must not rip a 25 mm stair-step crack across a flat lane.
        if perim > 1e-6 && (2.0 * overlap_area / perim) < 0.0006 {
            return None;
        }
    }
    cx /= n as f64;
    cz /= n as f64;

    // Evaluate affine plane heights `y_p(x, z)` and `y_q(x, z)` at all clip vertices + centroid.
    let plane_y = |tri: &[[f64; 3]; 3], x: f64, z: f64| -> f64 {
        let (ax, az, bx, bz, cx0, cz0) = (tri[0][0], tri[0][2], tri[1][0], tri[1][2], tri[2][0], tri[2][2]);
        let det = (bz - cz0) * (ax - cx0) + (cx0 - bx) * (az - cz0);
        let wa = ((bz - cz0) * (x - cx0) + (cx0 - bx) * (z - cz0)) / det;
        let wb = ((cz0 - az) * (x - cx0) + (ax - cx0) * (z - cz0)) / det;
        let wc = 1.0 - wa - wb;
        wa * tri[0][1] + wb * tri[1][1] + wc * tri[2][1]
    };

    let mut min_d = f64::INFINITY; // min(y_p - y_q)
    let mut max_d = f64::NEG_INFINITY; // max(y_p - y_q)
    for pt in &poly[..n] {
        let d = plane_y(p, pt[0], pt[1]) - plane_y(q, pt[0], pt[1]);
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    let d_cent = plane_y(p, cx, cz) - plane_y(q, cx, cz);
    min_d = min_d.min(d_cent);
    max_d = max_d.max(d_cent);

    // Since `y_p - y_q` is affine over convex `poly`, `[min_d, max_d]` is its exact range.
    // A fighting point (`0.5 mm < |y_p - y_q| < 8 mm`) exists iff `[min_d, max_d]` overlaps
    // `(0.0004, 0.010)` or `(-0.010, -0.0004)` (extra margin covers f32 vertex rounding!).
    let fights_pos = max_d > 0.0004 && min_d < 0.010;
    let fights_neg = min_d < -0.0004 && max_d > -0.010;
    if !(fights_pos || fights_neg) {
        return None;
    }

    let p_wins = if p_is_verge != q_is_verge {
        !p_is_verge
    } else if p_is_verge && q_is_verge {
        // Strict total order over verge groups prevents mutual drop oscillation!
        p_key > q_key
    } else if d_cent.abs() > 1e-5 {
        d_cent > 0.0
    } else {
        p_key > q_key
    };
    // Only separate genuinely parallel/co-planar fighting sheets (never domino-drop steeply
    // crossing hill sheets whose endpoints diverge by > 180 mm over the overlap).
    let loser_excess = if p_wins { -min_d } else { max_d };
    if !(p_is_verge || q_is_verge) && loser_excess > 0.300 {
        return None;
    }
    let drop_m = if p_is_verge || q_is_verge {
        (loser_excess.max(0.0) + 0.030).clamp(0.030, 3.00)
    } else {
        (loser_excess.max(0.0) + 0.025).clamp(0.025, 0.350)
    };
    Some((p_wins, drop_m))
}

/// True iff two paved triangles share a thin (< 3 mm thick) edge/T-junction overlap whose
/// vertical separation sits in the fighting band `(0.4 mm..10 mm)` and stays within 18 mm.
fn is_thin_paved_graze_fight(p: &[[f64; 3]; 3], q: &[[f64; 3]; 3]) -> bool {
    let cross2 = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let mut poly = [[p[0][0], p[0][2]], [p[1][0], p[1][2]], [p[2][0], p[2][2]], [0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]];
    let mut n = 3usize;
    let p_area = cross2(poly[0], poly[1], poly[2]);
    if p_area.abs() < 1e-12 {
        return false;
    }
    if p_area < 0.0 {
        poly.swap(1, 2);
    }
    let mut q2 = [[q[0][0], q[0][2]], [q[1][0], q[1][2]], [q[2][0], q[2][2]]];
    let q_area = cross2(q2[0], q2[1], q2[2]);
    if q_area.abs() < 1e-12 {
        return false;
    }
    if q_area < 0.0 {
        q2.swap(1, 2);
    }
    let mut tmp = [[0.0f64; 2]; 8];
    for e in 0..3 {
        let a = q2[e];
        let b = q2[(e + 1) % 3];
        let edge_tol = 1e-10 * (b[0] - a[0]).hypot(b[1] - a[1]).max(1.0);
        let mut out_n = 0usize;
        if n == 0 {
            return false;
        }
        let mut prev = poly[n - 1];
        let mut prev_in = cross2(a, b, prev) >= -edge_tol;
        for i in 0..n {
            let cur = poly[i];
            let cur_in = cross2(a, b, cur) >= -edge_tol;
            if cur_in != prev_in {
                let d_prev = cross2(a, b, prev);
                let d_cur = cross2(a, b, cur);
                let denom = d_prev - d_cur;
                if denom.abs() > 1e-14 && out_n < 8 {
                    let t = (d_prev / denom).clamp(0.0, 1.0);
                    tmp[out_n] = [prev[0] + (cur[0] - prev[0]) * t, prev[1] + (cur[1] - prev[1]) * t];
                    out_n += 1;
                }
            }
            if cur_in && out_n < 8 {
                tmp[out_n] = cur;
                out_n += 1;
            }
            prev = cur;
            prev_in = cur_in;
        }
        n = out_n;
        poly[..n].copy_from_slice(&tmp[..n]);
    }
    if n < 3 {
        return false;
    }
    let mut area2 = 0.0f64;
    let mut perim = 0.0f64;
    let (mut cx, mut cz) = (0.0f64, 0.0f64);
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        area2 += a[0] * b[1] - b[0] * a[1];
        perim += (b[0] - a[0]).hypot(b[1] - a[1]);
        cx += a[0];
        cz += a[1];
    }
    let overlap_area = area2.abs() * 0.5;
    if overlap_area < 1e-6 || perim <= 1e-6 || (2.0 * overlap_area / perim) >= 0.003 {
        return false;
    }
    cx /= n as f64;
    cz /= n as f64;
    let plane_y = |tri: &[[f64; 3]; 3], x: f64, z: f64| -> f64 {
        let (ax, az, bx, bz, cx0, cz0) = (tri[0][0], tri[0][2], tri[1][0], tri[1][2], tri[2][0], tri[2][2]);
        let det = (bz - cz0) * (ax - cx0) + (cx0 - bx) * (az - cz0);
        let wa = ((bz - cz0) * (x - cx0) + (cx0 - bx) * (z - cz0)) / det;
        let wb = ((cz0 - az) * (x - cx0) + (ax - cx0) * (z - cz0)) / det;
        let wc = 1.0 - wa - wb;
        wa * tri[0][1] + wb * tri[1][1] + wc * tri[2][1]
    };
    let mut min_d = f64::INFINITY;
    let mut max_d = f64::NEG_INFINITY;
    for pt in &poly[..n] {
        let d = plane_y(p, pt[0], pt[1]) - plane_y(q, pt[0], pt[1]);
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    let d_cent = plane_y(p, cx, cz) - plane_y(q, cx, cz);
    min_d = min_d.min(d_cent);
    max_d = max_d.max(d_cent);
    let fights_pos = max_d > 0.0004 && min_d < 0.010;
    let fights_neg = min_d < -0.0004 && max_d > -0.010;
    (fights_pos || fights_neg) && max_d.abs().max(min_d.abs()) <= 0.020
}

fn clip_quad_to_tile_rect(quad: &[[f64; 3]], x0: f64, x1: f64, z0: f64, z1: f64) -> Vec<[f64; 3]> {
    let clip_hp = |poly: &[[f64; 3]], eval: &dyn Fn([f64; 3]) -> f64| -> Vec<[f64; 3]> {
        if poly.len() < 3 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(poly.len() + 2);
        let mut prev = *poly.last().unwrap();
        let mut dp = eval(prev);
        for &cur in poly {
            let dc = eval(cur);
            let in_p = dp >= -1e-9;
            let in_c = dc >= -1e-9;
            if in_c {
                if !in_p {
                    let denom = dp - dc;
                    let t = if denom.abs() > 1e-12 { (dp / denom).clamp(0.0, 1.0) } else { 0.5 };
                    out.push([
                        prev[0] + (cur[0] - prev[0]) * t,
                        prev[1] + (cur[1] - prev[1]) * t,
                        prev[2] + (cur[2] - prev[2]) * t,
                    ]);
                }
                out.push(cur);
            } else if in_p {
                let denom = dp - dc;
                let t = if denom.abs() > 1e-12 { (dp / denom).clamp(0.0, 1.0) } else { 0.5 };
                out.push([
                    prev[0] + (cur[0] - prev[0]) * t,
                    prev[1] + (cur[1] - prev[1]) * t,
                    prev[2] + (cur[2] - prev[2]) * t,
                ]);
            }
            prev = cur;
            dp = dc;
        }
        out
    };
    let p = clip_hp(quad, &|v| v[0] - x0);
    let p = clip_hp(&p, &|v| x1 - v[0]);
    let p = clip_hp(&p, &|v| v[2] - z0);
    clip_hp(&p, &|v| z1 - v[2])
}

fn subdivide_polyline_max_step(pts: &[P2], max_step_m: f64) -> Vec<P2> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 2);
    out.push(pts[0]);
    for w in pts.windows(2) {
        let dx = w[1][0] - w[0][0];
        let dz = w[1][1] - w[0][1];
        let d = dx.hypot(dz);
        if d > max_step_m {
            let n = (d / max_step_m).ceil() as usize;
            for k in 1..n {
                let t = k as f64 / n as f64;
                out.push([w[0][0] + dx * t, w[0][1] + dz * t]);
            }
        }
        out.push(w[1]);
    }
    out
}

fn polyline_intersects_aabb(pts: &[[f64; 2]], min_x: f64, max_x: f64, min_z: f64, max_z: f64) -> bool {
    for p in pts {
        if p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z {
            return true;
        }
    }
    for w in pts.windows(2) {
        if segment_intersects_aabb(w[0], w[1], min_x, max_x, min_z, max_z) {
            return true;
        }
    }
    false
}

/// Exact Liang-Barsky 2D segment-vs-AABB intersection.
fn segment_intersects_aabb(a: [f64; 2], b: [f64; 2], min_x: f64, max_x: f64, min_z: f64, max_z: f64) -> bool {
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    let dx = b[0] - a[0];
    let dz = b[1] - a[1];
    for (p, q) in [
        (-dx, a[0] - min_x),
        (dx, max_x - a[0]),
        (-dz, a[1] - min_z),
        (dz, max_z - a[1]),
    ] {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return false;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return false;
                }
                t1 = t1.min(r);
            }
        }
    }
    t0 <= t1
}

#[inline]
fn tri_pts(m: &TileMesh, t: usize) -> [[f64; 3]; 3] {
    [
        m.positions[m.indices[3 * t] as usize].map(f64::from),
        m.positions[m.indices[3 * t + 1] as usize].map(f64::from),
        m.positions[m.indices[3 * t + 2] as usize].map(f64::from),
    ]
}

#[inline]
fn tri_bbox(p: &[[f64; 3]; 3]) -> [f64; 4] {
    [
        p[0][0].min(p[1][0]).min(p[2][0]),
        p[0][0].max(p[1][0]).max(p[2][0]),
        p[0][2].min(p[1][2]).min(p[2][2]),
        p[0][2].max(p[1][2]).max(p[2][2]),
    ]
}

#[inline]
fn insert_grid(grid: &mut HashMap<(i32, i32), Vec<usize>>, idx: usize, bb: &[f64; 4], cell_m: f64) {
    let gx0 = (bb[0] / cell_m).floor() as i32;
    let gx1 = (bb[1] / cell_m).floor() as i32;
    let gz0 = (bb[2] / cell_m).floor() as i32;
    let gz1 = (bb[3] / cell_m).floor() as i32;
    for gz in gz0..=gz1 {
        for gx in gx0..=gx1 {
            grid.entry((gx, gz)).or_default().push(idx);
        }
    }
}

fn tri_height_at(p: &[[f64; 3]; 3], x: f64, z: f64) -> Option<f64> {
    let (ax, az, bx, bz, cx, cz) = (p[0][0], p[0][2], p[1][0], p[1][2], p[2][0], p[2][2]);
    let det = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
    if det.abs() < 1e-12 {
        return None;
    }
    let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / det;
    let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / det;
    let wc = 1.0 - wa - wb;
    if wa < -1e-6 || wb < -1e-6 || wc < -1e-6 {
        return None;
    }
    Some(wa * p[0][1] + wb * p[1][1] + wc * p[2][1])
}
