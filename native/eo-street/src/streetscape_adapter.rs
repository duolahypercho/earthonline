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
    CityStreetTopology, StreetscapeBuildOptions, StreetscapeWorld, SurfaceKind, VertexSemantics,
    sem_flags, stable_id,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

/// Alpha marker on `Layer::Verge` vertices belonging to `SurfaceKind::Grass` switchback
/// teardrop planter terraces (`--switchback-streets`). `eo-render/src/street.rs` routes
/// marked Near-LOD terrace triangles into `ObjectKind::Terrain` so they render with full
/// 4K CC0 PBR scanned garden turf (`CC0_L_GRASS004` + `CC0_L_LEAFY_GRASS`) instead of flat
/// untextured `StreetPaint` vertex colour.
pub const TERRACE_GROUND_MARK: u32 = 0xa9;

/// `VertexSemantics::flags` of the surfaces `eo-streetscape` solves on a grade-separated
/// level (`level_id > 0`: bridges, viaducts, freeway ramps; `< 0`: tunnels).
const GRADE_SEPARATED_FLAGS: u32 = sem_flags::ELEVATED | sem_flags::UNDERGROUND;

/// How far (m) over (or under) the drawn ground carpet an unflagged triangle along a
/// grade-separated run must sit to be that run's (its kerbs, walks, walls) rather than the
/// ground street's. A rendering margin, not a street dimension: ground paving is held within
/// centimetres of the carpet (`convert_streetscape_tile_mesh`), a deck over a street at
/// least a vehicle clearance above it. INFERRED.
const GRADE_SEPARATED_CLEAR_M: f64 = 2.0;

/// The heap of a solved tile's layout besides its meshes (network slice, sections, junctions,
/// blocks, access, `StreetContract`, heights), per corridor of its slice. Measured over 76
/// tiles sampled across the city (2026-12-08), each kept with its own mesh only: 0.9 MB of
/// resident memory a tile, 0.43 MB of it the mesh, 41 corridors a tile (11 KB a corridor;
/// rounded up, the cache errs on holding fewer tiles).
const STREETSCAPE_LAYOUT_BYTES_PER_CORRIDOR: usize = 16 << 10;

impl crate::tile_cache::HeapBytes for StreetscapeWorld {
    fn heap_bytes(&self) -> usize {
        use crate::tile_cache::vec_bytes;
        let meshes: usize = self
            .meshes
            .tiles
            .values()
            .map(|m| {
                vec_bytes(&m.positions)
                    + vec_bytes(&m.normals)
                    + vec_bytes(&m.colors)
                    + vec_bytes(&m.indices)
                    + vec_bytes(&m.surface_kinds)
                    + vec_bytes(&m.semantics)
            })
            .sum();
        std::mem::size_of::<Self>() + meshes + self.network.corridors.len() * STREETSCAPE_LAYOUT_BYTES_PER_CORRIDOR
    }
}

/// Global Phase I corridor footprint of grade-separated (`level_id != 0`) and ground-level
/// (`level_id == 0`) runs, built once per `StreetWorld` from `CityStreetTopology` so every
/// 128 m tile makes a 100% deterministic, tile-border-invariant retain/drop decision (e.g.
/// `RinconI80 (22,-9)/(22,-8)` along `z = -1024`) independent of per-tile halo clipping.
/// A ground street's reach (`GlobalGradeFootprint::ground_runs`) runs this far past its
/// carriageway, kerb and widest walk, game metres.
const GROUND_RUN_REACH_PAST_WALK_M: f64 = 1.5;

pub(crate) struct GlobalGradeFootprint {
    /// Global grade-separated runs paved by the default builder (`paved_ways`):
    /// `(centerline, length, carriage_reach, aabb)`.
    paved_runs: Vec<(Vec<P2>, f64, f64, [f64; 4])>,
    /// Global grade-separated runs NOT paved by the default builder:
    /// `(centerline, length, section_reach, aabb, is_tunnel)`.
    unpaved_runs: Vec<(Vec<P2>, f64, f64, [f64; 4], bool)>,
    /// Global ground-level (`level_id == 0`) runs bucketed by 128 m tile key for O(1)
    /// embankment curb-stub vs genuine ground-street disambiguation:
    /// `(centerline, section_reach, aabb)`.
    ground_runs: Vec<(Vec<P2>, f64, [f64; 4])>,
    ground_by_tile: HashMap<(i32, i32), Vec<usize>>,
}

impl GlobalGradeFootprint {
    fn from_topology(world: &StreetWorld, topo: &CityStreetTopology) -> Self {
        let paved_ways = world.streetscape_paved_separated_ways();
        let mut paved_runs = Vec::new();
        let mut unpaved_runs = Vec::new();
        let mut ground_runs = Vec::new();
        let mut ground_by_tile: HashMap<(i32, i32), Vec<usize>> = HashMap::new();

        for (ci, c) in topo.network.corridors.iter().enumerate() {
            if c.points.len() < 2 {
                continue;
            }
            let Some(sec) = topo.sections.get(ci) else { continue };
            let (mn, mx) = eo_streetscape::geom2d::bbox(&c.points);
            if c.level_id == 0 {
                let reach = sec.max_carriage_half()
                    + sec.walk_left_m.max(sec.walk_right_m)
                    + sec.kerb_width_left_m.max(sec.kerb_width_right_m)
                    + GROUND_RUN_REACH_PAST_WALK_M;
                let bb = [mn[0] - reach, mx[0] + reach, mn[1] - reach, mx[1] + reach];
                let idx = ground_runs.len();
                ground_runs.push((c.points.clone(), reach, bb));
                let tx0 = (bb[0] / STREET_TILE_M).floor() as i32;
                let tx1 = (bb[1] / STREET_TILE_M).floor() as i32;
                let tz0 = (bb[2] / STREET_TILE_M).floor() as i32;
                let tz1 = (bb[3] / STREET_TILE_M).floor() as i32;
                for tz in tz0..=tz1 {
                    for tx in tx0..=tx1 {
                        ground_by_tile.entry((tx, tz)).or_default().push(idx);
                    }
                }
                continue;
            }
            let paved = !paved_ways.is_empty()
                && c.source_way_ids.iter().any(|id| {
                    let base = id.split(":e").next().unwrap_or(id);
                    paved_ways.contains(base.strip_prefix("sf-street-").unwrap_or(base))
                });
            let len = eo_streetscape::geom2d::polyline_length(&c.points);
            if paved {
                let reach = sec.max_carriage_half()
                    + sec.kerb_width_left_m.max(sec.kerb_width_right_m)
                    + 2.0;
                let bb = [mn[0] - reach, mx[0] + reach, mn[1] - reach, mx[1] + reach];
                paved_runs.push((c.points.clone(), len, reach, bb));
            } else {
                let reach = sec.max_carriage_half()
                    + sec.walk_left_m.max(sec.walk_right_m)
                    + sec.verge_left_m.max(sec.verge_right_m)
                    + 1.0;
                let bb = [mn[0] - reach, mx[0] + reach, mn[1] - reach, mx[1] + reach];
                unpaved_runs.push((c.points.clone(), len, reach, bb, c.level_id < 0));
            }
        }
        Self {
            paved_runs,
            unpaved_runs,
            ground_runs,
            ground_by_tile,
        }
    }
}

/// The grade-separated runs (`level_id != 0`) relevant to one tile, for keeping their decks
/// and orphaned embankment curb stubs out of the ground street tile mesh while guaranteeing
/// 100% border symmetry across adjacent 128 m tiles.
struct GradeSeparatedFootprint {
    /// True when backed by Phase I global `CityStreetTopology` (tile-border invariant).
    is_global: bool,
    /// Global paved grade-separated centerlines intersecting this tile (`is_global == true`).
    paved_runs: Vec<(Vec<P2>, f64, f64, [f64; 4])>,
    /// Local fallback paved carriageway polygons (synthetic tests without global topology).
    paved_polys: Vec<([f64; 4], Vec<P2>)>,
    /// Unpaved grade-separated runs: `(centerline, length, reach, aabb, is_tunnel)`.
    runs: Vec<(Vec<P2>, f64, f64, [f64; 4], bool)>,
    /// Ground-level (`level_id == 0`) runs intersecting this tile (`(centerline, reach, aabb)`).
    ground_runs: Vec<(Vec<P2>, f64, [f64; 4])>,
}

impl GradeSeparatedFootprint {
    fn for_tile(world: &StreetWorld, sw: &StreetscapeWorld, key: (i32, i32)) -> Self {
        let x0 = key.0 as f64 * STREET_TILE_M;
        let z0 = key.1 as f64 * STREET_TILE_M;
        let (x1, z1) = (x0 + STREET_TILE_M, z0 + STREET_TILE_M);
        let pad = 4.0;
        let overlaps = |bb: &[f64; 4]| {
            bb[1] >= x0 - pad && bb[0] <= x1 + pad && bb[3] >= z0 - pad && bb[2] <= z1 + pad
        };

        if let Some(global) = world.streetscape_global_grade_footprint() {
            let paved_runs: Vec<_> = global
                .paved_runs
                .iter()
                .filter(|r| overlaps(&r.3))
                .cloned()
                .collect();
            let runs: Vec<_> = global
                .unpaved_runs
                .iter()
                .filter(|r| overlaps(&r.3))
                .cloned()
                .collect();
            let mut ground_runs = Vec::new();
            let mut seen_g: HashSet<usize> = HashSet::new();
            for dj in -1..=1 {
                for di in -1..=1 {
                    if let Some(idxs) = global.ground_by_tile.get(&(key.0 + di, key.1 + dj)) {
                        for &gi in idxs {
                            if seen_g.insert(gi) && overlaps(&global.ground_runs[gi].2) {
                                ground_runs.push(global.ground_runs[gi].clone());
                            }
                        }
                    }
                }
            }
            return Self {
                is_global: true,
                paved_runs,
                paved_polys: Vec::new(),
                runs,
                ground_runs,
            };
        }

        let mut out = Self {
            is_global: false,
            paved_runs: Vec::new(),
            paved_polys: Vec::new(),
            runs: Vec::new(),
            ground_runs: Vec::new(),
        };
        let paved_ways = world.streetscape_paved_separated_ways();
        for tc in &sw.junctions.trimmed_corridors {
            let Some(sec) = sw.sections.get(tc.corridor_idx) else { continue };
            if tc.centerline.len() < 2 {
                continue;
            }
            if tc.level_id == 0 {
                let reach = sec.max_carriage_half()
                    + sec.walk_left_m.max(sec.walk_right_m)
                    + sec.kerb_width_left_m.max(sec.kerb_width_right_m)
                    + GROUND_RUN_REACH_PAST_WALK_M;
                let (mn, mx) = eo_streetscape::geom2d::bbox(&tc.centerline);
                let bb = [mn[0] - reach, mx[0] + reach, mn[1] - reach, mx[1] + reach];
                if overlaps(&bb) {
                    out.ground_runs.push((tc.centerline.clone(), reach, bb));
                }
                continue;
            }
            let Some(c) = sw.network.corridors.get(tc.corridor_idx) else { continue };
            let paved = !paved_ways.is_empty()
                && c.source_way_ids.iter().any(|id| {
                    let base = id.split(":e").next().unwrap_or(id);
                    paved_ways.contains(base.strip_prefix("sf-street-").unwrap_or(base))
                });
            if paved {
                for poly in tc.all_carriageway_polygons().filter(|p| p.len() >= 3) {
                    let (mn, mx) = eo_streetscape::geom2d::bbox(poly);
                    out.paved_polys.push(([mn[0], mx[0], mn[1], mx[1]], poly.clone()));
                }
                continue;
            }
            let reach = sec.max_carriage_half()
                + sec.walk_left_m.max(sec.walk_right_m)
                + sec.verge_left_m.max(sec.verge_right_m)
                + 1.0;
            let (mn, mx) = eo_streetscape::geom2d::bbox(&tc.centerline);
            let bb = [mn[0] - reach, mx[0] + reach, mn[1] - reach, mx[1] + reach];
            if !overlaps(&bb) {
                continue;
            }
            let len = eo_streetscape::geom2d::polyline_length(&tc.centerline);
            out.runs.push((tc.centerline.clone(), len, reach, bb, tc.level_id < 0));
        }
        out
    }

    /// True if 2D point `c` lies inside any ground-level (`level_id == 0`) street corridor.
    fn near_ground_run(&self, c: P2) -> bool {
        for (line, reach, bb) in &self.ground_runs {
            if c[0] < bb[0] || c[0] > bb[1] || c[1] < bb[2] || c[1] > bb[3] {
                continue;
            }
            if let Some((_, _, d, _)) = project_point_to_polyline(c, line) {
                if d <= *reach {
                    return true;
                }
            }
        }
        false
    }

    /// Whether a converted triangle `p` of kind `sk` stays in the ground street tile mesh:
    /// - A triangle `eo-streetscape` flagged grade-separated stays ONLY on a global paved run
    ///   (ensuring adjacent tiles across `z = -1024` at `RinconI80` agree 100%).
    /// - An unflagged triangle is dropped when it lies along an unpaved grade-separated run and
    ///   either sits clear of the drawn ground (`>= 2.0 m`) OR is an orphaned curb/wall/verge
    ///   fragment along that filtered embankment outside every ground-level street corridor
    ///   (`bayshore_hairball` Pin ④).
    fn keeps(
        &self,
        p: [[f32; 3]; 3],
        sk: SurfaceKind,
        flagged: bool,
        carpet: impl Fn(f64, f64) -> f64,
    ) -> bool {
        let c = [
            (p[0][0] as f64 + p[1][0] as f64 + p[2][0] as f64) / 3.0,
            (p[0][2] as f64 + p[1][2] as f64 + p[2][2] as f64) / 3.0,
        ];
        let in_bb = |bb: &[f64; 4]| c[0] >= bb[0] && c[0] <= bb[1] && c[1] >= bb[2] && c[1] <= bb[3];
        if flagged {
            if self.is_global {
                return self.paved_runs.iter().any(|(line, _len, reach, bb)| {
                    in_bb(bb)
                        && project_point_to_polyline(c, line)
                            .is_some_and(|(_, _, d, _)| d <= *reach)
                });
            }
            return self
                .paved_polys
                .iter()
                .any(|(bb, poly)| in_bb(bb) && point_in_polygon(c, poly));
        }
        if self.runs.is_empty() {
            return true;
        }
        let y_min = p[0][1].min(p[1][1]).min(p[2][1]) as f64;
        let y_max = p[0][1].max(p[1][1]).max(p[2][1]) as f64;
        let is_edge_stub_kind = matches!(
            sk,
            SurfaceKind::CurbTop
                | SurfaceKind::CurbFace
                | SurfaceKind::RetainingWall
                | SurfaceKind::Verge
        );
        let mut ground: Option<f64> = None;
        let mut on_ground_street: Option<bool> = None;
        for (line, len, reach, bb, below) in &self.runs {
            if !in_bb(bb) {
                continue;
            }
            let Some((s, _, d, _)) = project_point_to_polyline(c, line) else { continue };
            // Past either end the triangle belongs to whatever meets the run there (a ground
            // approach graded up to its touchdown): kept.
            if d > *reach || s <= 0.25 || s >= len - 0.25 {
                continue;
            }
            let g = *ground.get_or_insert_with(|| carpet(c[0], c[1]));
            if (!below && y_min > g + GRADE_SEPARATED_CLEAR_M)
                || (*below && y_max < g - GRADE_SEPARATED_CLEAR_M)
            {
                return false;
            }
            // Drop disjoint/orphaned curb/wall/verge fragments clinging to a filtered
            // grade-separated embankment where no ground-level street runs.
            if is_edge_stub_kind && !*on_ground_street.get_or_insert_with(|| self.near_ground_run(c)) {
                return false;
            }
        }
        true
    }
}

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
/// Plaza/sidewalk brick (`BrickHerringbone`/`BrickRunningBond`) is strictly restricted to
/// curbed pedestrian areas and explicitly brick carriageways — never overwriting junction
/// asphalt pads or gutters (`octavia_fell` Pin ②).
fn real_paving_vertex_rgba(
    mat: &crate::material::StreetMaterial,
    sem: VertexSemantics,
    fallback: u32,
) -> u32 {
    let is_red = (sem.flags & sem_flags::RED_CURB) != 0;
    if sem.surface_kind == SurfaceKind::DrivewayApron as u8 {
        return crate::mesh::rgba([176, 173, 166]);
    }
    if sem.surface_kind == SurfaceKind::CurbFace as u8 || sem.surface_kind == SurfaceKind::CurbTop as u8 {
        if is_red {
            // Weathered SFMTA red no-parking curb paint (`sem_flags::RED_CURB`).
            return crate::mesh::rgba([178, 44, 38]);
        }
        if let Some((_, curb)) = unpack_material_id(sem.material_id) {
            return match curb {
                CurbMaterial::GraniteCurb => crate::mesh::rgba([164, 166, 170]),
                CurbMaterial::FlushCurb => crate::mesh::rgba([184, 182, 178]),
                CurbMaterial::ConcreteCurb => fallback,
            };
        }
        return fallback;
    }
    let Some((paving, _curb)) = unpack_material_id(sem.material_id) else {
        return fallback;
    };
    if sem.surface_kind == SurfaceKind::BikeLane as u8
        || sem.surface_kind == SurfaceKind::Marking as u8
        || sem.surface_kind == SurfaceKind::Verge as u8
        || sem.surface_kind == SurfaceKind::Grass as u8
        || sem.surface_kind == SurfaceKind::Handrail as u8
    {
        return fallback;
    }
    let is_junction_or_gutter = sem.surface_kind == SurfaceKind::JunctionPad as u8
        || sem.surface_kind == SurfaceKind::Gutter as u8
        || sem.surface_kind == SurfaceKind::ParkingLot as u8;
    match paving {
        PavingMaterial::BrickHerringbone | PavingMaterial::BrickRunningBond => {
            if is_junction_or_gutter {
                fallback
            } else {
                crate::mesh::rgba(mat.tint("plazaBrick"))
            }
        }
        PavingMaterial::GraniteSett | PavingMaterial::Cobblestone => {
            if is_junction_or_gutter {
                fallback
            } else {
                crate::mesh::rgba([142, 145, 148])
            }
        }
        PavingMaterial::ConcretePavers => crate::mesh::rgba([184, 182, 178]),
        PavingMaterial::ConcreteCommercial => crate::mesh::rgba([194, 191, 186]),
        PavingMaterial::ConcreteBroom => {
            if sem.surface_kind == SurfaceKind::Sidewalk as u8
                || sem.surface_kind == SurfaceKind::Plaza as u8
                || sem.surface_kind == SurfaceKind::Median as u8
            {
                crate::mesh::rgba([206, 204, 199])
            } else {
                fallback
            }
        }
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
    /// (`--streetscape-level-sections`) the ground streets reaching this tile, for
    /// `sample_street_datum`; empty with it off or without the citywide topology.
    datum_runs: Vec<DatumRun>,
    /// `datum_runs` by `DATUM_CELL_M` cell of the tile's window: the runs whose reach
    /// touches each cell.
    datum_cells: HashMap<(i32, i32), Vec<u32>>,
}

/// The street datum field's cell, game metres.
const DATUM_CELL_M: f64 = 16.0;
/// How far past a street's reach (carriageway, kerb and walk, `GlobalGradeFootprint`'s
/// ground reach) its centreline still levels the datum, fading out, game metres: past
/// the walk's back edge, so its outer edge is still laid level with the kerb (the bank or
/// wall behind it takes up the side slope).
const DATUM_REACH_PAST_M: f64 = 3.0;
/// The centreline ground is sampled this often along a run (then read linearly), game metres.
const DATUM_STATION_M: f64 = 1.0;
/// A street reaching a point past its paving weighs in the datum blend as this power of its
/// fade (1 on its paving, 0 at its reach): next to another street's paving it barely counts.
const DATUM_FADE_POWER: i32 = 4;

/// One ground-level street of the datum field: its centreline from the citywide topology,
/// its paving's half width (`core`: carriageway, kerb and widest walk) and how far past it
/// it still levels the datum (`reach`), and its centreline ground by station (sampled on
/// demand).
struct DatumRun {
    pts: Vec<P2>,
    cum: Vec<f64>,
    core: f64,
    reach: f64,
    stations: Vec<std::sync::OnceLock<f64>>,
}

impl<'a> StreetWorldSampler<'a> {
    fn for_tile(world: &'a StreetWorld, key: (i32, i32)) -> Self {
        let mut spans = Vec::new();
        if world.o.structures.is_none() && world.o.landings.is_empty() {
            return Self::with_datum_runs(world, spans, key);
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
        Self::with_datum_runs(world, spans, key)
    }

    /// The sampler with its street datum field (`--streetscape-level-sections`): the
    /// citywide topology's ground streets whose reach touches the tile's 60 m window.
    fn with_datum_runs(world: &'a StreetWorld, spans: Vec<ApproachSpan>, key: (i32, i32)) -> Self {
        let mut out = Self { world, spans, datum_runs: Vec::new(), datum_cells: HashMap::new() };
        if !crate::options::streetscape_level_sections() {
            return out;
        }
        let Some(global) = world.streetscape_global_grade_footprint() else { return out };
        let pad = 60.0 + DATUM_REACH_PAST_M;
        let (x0, x1) = (key.0 as f64 * crate::STREET_TILE_M - pad, (key.0 + 1) as f64 * crate::STREET_TILE_M + pad);
        let (z0, z1) = (key.1 as f64 * crate::STREET_TILE_M - pad, (key.1 + 1) as f64 * crate::STREET_TILE_M + pad);
        let mut seen: HashSet<usize> = HashSet::new();
        let cell = |v: f64| (v / DATUM_CELL_M).floor() as i32;
        for dj in -1..=1 {
            for di in -1..=1 {
                let Some(idxs) = global.ground_by_tile.get(&(key.0 + di, key.1 + dj)) else { continue };
                for &gi in idxs {
                    if !seen.insert(gi) {
                        continue;
                    }
                    let (pts, reach, bb) = &global.ground_runs[gi];
                    if pts.len() < 2 || bb[1] < x0 || bb[0] > x1 || bb[3] < z0 || bb[2] > z1 {
                        continue;
                    }
                    let core = (reach - GROUND_RUN_REACH_PAST_WALK_M).max(0.5);
                    let reach = reach + DATUM_REACH_PAST_M;
                    let cum = eo_streetscape::geom2d::arc_lengths(pts);
                    let n = (cum.last().copied().unwrap_or(0.0) / DATUM_STATION_M).ceil() as usize + 1;
                    let ri = out.datum_runs.len() as u32;
                    // the cells each piece's reach touches, inside the window
                    for q in pts.windows(2) {
                        let (lx, hx) = (q[0][0].min(q[1][0]) - reach, q[0][0].max(q[1][0]) + reach);
                        let (lz, hz) = (q[0][1].min(q[1][1]) - reach, q[0][1].max(q[1][1]) + reach);
                        if hx < x0 || lx > x1 || hz < z0 || lz > z1 {
                            continue;
                        }
                        for cz in cell(lz.max(z0))..=cell(hz.min(z1)) {
                            for cx in cell(lx.max(x0))..=cell(hx.min(x1)) {
                                let list = out.datum_cells.entry((cx, cz)).or_default();
                                if list.last() != Some(&ri) {
                                    list.push(ri);
                                }
                            }
                        }
                    }
                    out.datum_runs.push(DatumRun { pts: pts.clone(), cum, core, reach, stations: (0..n).map(|_| std::sync::OnceLock::new()).collect() });
                }
            }
        }
        for list in out.datum_cells.values_mut() {
            list.sort_unstable();
            list.dedup();
        }
        out
    }

    /// A run's centreline ground at station `s` (its stations' samples, read linearly).
    fn run_ground_at(&self, run: &DatumRun, s: f64) -> f64 {
        let last = run.stations.len() - 1;
        let f = (s / DATUM_STATION_M).clamp(0.0, last as f64);
        let i = (f.floor() as usize).min(last.saturating_sub(1));
        let at = |k: usize| {
            *run.stations[k].get_or_init(|| {
                let p = eo_streetscape::geom2d::sample_polyline(&run.pts, &run.cum, (k as f64 * DATUM_STATION_M).min(*run.cum.last().unwrap())).0;
                self.sample_ground(p[0], p[1])
            })
        };
        if last == 0 {
            return at(0);
        }
        let t = (f - i as f64).clamp(0.0, 1.0);
        at(i) + (at(i + 1) - at(i)) * t
    }
}

impl<'a> ElevationSampler for StreetWorldSampler<'a> {
    /// (`--streetscape-level-sections`) The ground where the streets reaching (x, z) run:
    /// each one's centreline ground at the point's station, blended by nearness; a street
    /// whose paving holds the point outweighs one only reaching it (past its paving its
    /// weight falls as `DATUM_FADE_POWER` of the fade, so a divided road's two carriageways
    /// are each laid from their own centreline). Past every street's paving the datum fades
    /// to the ground itself, gone at the last one's reach. A street is so laid level across,
    /// its crown and walk cross slope its only fall.
    fn sample_street_datum(&self, x: f64, z: f64) -> f64 {
        if self.datum_runs.is_empty() {
            return self.sample_ground(x, z);
        }
        let key = ((x / DATUM_CELL_M).floor() as i32, (z / DATUM_CELL_M).floor() as i32);
        let Some(list) = self.datum_cells.get(&key) else { return self.sample_ground(x, z) };
        let (mut w_sum, mut y_sum, mut held) = (0.0_f64, 0.0_f64, 0.0_f64);
        for &ri in list {
            let run = &self.datum_runs[ri as usize];
            let Some((s, _, d, _)) = eo_streetscape::geom2d::project_point_to_polyline([x, z], &run.pts) else { continue };
            if d >= run.reach {
                continue;
            }
            // 1 on its paving, easing to 0 at its reach
            let fade = if d <= run.core {
                1.0
            } else {
                let u = ((run.reach - d) / (run.reach - run.core).max(1e-6)).clamp(0.0, 1.0);
                u * u * (3.0 - 2.0 * u)
            };
            held = held.max(fade);
            let w = fade.powi(DATUM_FADE_POWER) / (d + 3.5).powi(2);
            w_sum += w;
            y_sum += w * self.run_ground_at(run, s);
        }
        let own = self.sample_ground(x, z);
        if w_sum <= 0.0 {
            return own;
        }
        own + (y_sum / w_sum - own) * held
    }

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

/// Global terrain elevation sampler backed by `StreetWorld` for Phase I citywide
/// `CityStreetTopology` construction (runs off-thread once per world load).
struct StreetWorldGlobalSampler<'a>(&'a StreetWorld);

impl ElevationSampler for StreetWorldGlobalSampler<'_> {
    fn sample_ground(&self, x: f64, z: f64) -> f64 {
        let g_raw = self.0.terrain.ground(x, z);
        let floor = self.0.carpet_y(x, z) - 0.36;
        g_raw.max(floor)
    }
}

/// Bundled `us-ca-sf` rulebook cached once per process.
fn sf_rulebook() -> &'static eo_data::standards::Rulebook {
    static SF_RULEBOOK: std::sync::OnceLock<eo_data::standards::Rulebook> =
        std::sync::OnceLock::new();
    SF_RULEBOOK.get_or_init(|| {
        eo_data::standards::Rulebook::bundled("us-ca-sf")
            .expect("bundled us-ca-sf rulebook must parse")
    })
}

/// Threshold distinguishing the real San Francisco `StreetCity` (~96,657 segments) from small
/// synthetic unit-test cities constructed in-memory.
const REAL_SF_MIN_SEGMENTS: usize = 10_000;

impl StreetWorld {
    /// Prebuild and cache Phase I citywide `CityStreetTopology` + `SourceNetwork` from
    /// `SfSurveyBundle` off-thread (e.g. inside `eo-app/src/streets.rs::spawn`). No-op when
    /// `--streetscape` is off or already populated.
    pub fn prebuild_streetscape_topology(&self, city: Option<&eo_data::City>) {
        if !self.o.streetscape {
            return;
        }
        {
            let guard = self.streetscape_topology.lock().unwrap();
            if guard.is_some() {
                return;
            }
        }
        let _build = self.streetscape_topology_build_lock.lock().unwrap();
        {
            let guard = self.streetscape_topology.lock().unwrap();
            if guard.is_some() {
                return;
            }
        }
        let built = self.build_citywide_streetscape_topology(city);
        let mut guard = self.streetscape_topology.lock().unwrap();
        if guard.is_none() {
            *guard = Some(built);
        }
    }

    /// Install a prebuilt Phase I `(CityStreetTopology, SourceNetwork)` pair explicitly
    /// (for tests or shared builds).
    pub fn install_streetscape_topology(
        &self,
        topo: Arc<CityStreetTopology>,
        source: Arc<SourceNetwork>,
    ) {
        *self.streetscape_topology.lock().unwrap() = Some(Some((topo, source)));
        *self.streetscape_grade_global.lock().unwrap() = None;
        self.streetscape_cache.clear();
    }

    /// Share an already-built Phase I `CityStreetTopology` + `SourceNetwork` from `other`
    /// (e.g. during stage-A6 `eo-structures::build_joined` street rebuilds) without re-running
    /// Phase I S0-S2.
    pub fn copy_streetscape_topology_from(&self, other: &StreetWorld) {
        let existing = other.streetscape_topology.lock().unwrap().clone();
        if let Some(val) = existing {
            *self.streetscape_topology.lock().unwrap() = Some(val);
            *self.streetscape_grade_global.lock().unwrap() = None;
        }
    }

    /// Cached global Phase I grade-separated + ground corridor footprint for deterministic,
    /// tile-border-invariant ground-tile deck and embankment-curb filtering.
    pub(crate) fn streetscape_global_grade_footprint(&self) -> Option<Arc<GlobalGradeFootprint>> {
        if !self.o.streetscape {
            return None;
        }
        {
            let guard = self.streetscape_grade_global.lock().unwrap();
            if let Some(cached) = guard.as_ref() {
                return cached.clone();
            }
        }
        let built = self
            .streetscape_topology()
            .map(|(topo, _)| Arc::new(GlobalGradeFootprint::from_topology(self, &topo)));
        let mut guard = self.streetscape_grade_global.lock().unwrap();
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        *guard = Some(built.clone());
        built
    }

    /// Access the cached Phase I citywide `(CityStreetTopology, SourceNetwork)` when
    /// `--streetscape` is active, lazily building it once for real SF worlds if not already
    /// prebuilt off-thread. Returns `None` when `--streetscape` is off or on synthetic
    /// non-SF unit-test worlds.
    pub fn streetscape_topology(
        &self,
    ) -> Option<(Arc<CityStreetTopology>, Arc<SourceNetwork>)> {
        if !self.o.streetscape {
            return None;
        }
        {
            let guard = self.streetscape_topology.lock().unwrap();
            if let Some(cached) = guard.as_ref() {
                return cached.clone();
            }
        }
        let _build = self.streetscape_topology_build_lock.lock().unwrap();
        {
            let guard = self.streetscape_topology.lock().unwrap();
            if let Some(cached) = guard.as_ref() {
                return cached.clone();
            }
        }
        let built = self.build_citywide_streetscape_topology(None);
        let mut guard = self.streetscape_topology.lock().unwrap();
        if let Some(cached) = guard.as_ref() {
            return cached.clone();
        }
        *guard = Some(built.clone());
        built
    }

    fn build_citywide_streetscape_topology(
        &self,
        city: Option<&eo_data::City>,
    ) -> Option<(Arc<CityStreetTopology>, Arc<SourceNetwork>)> {
        if self.city.segments.len() < REAL_SF_MIN_SEGMENTS {
            return None;
        }
        let t0 = std::time::Instant::now();
        let paths = eo_data::DataPaths::discover().ok()?;
        let bundle = eo_data::sf_surveys::SfSurveyBundle::load(&paths).ok()?;
        let mut source = SourceNetwork::from_sf_bundle("sf-citywide", &bundle, city, None);
        if source.buildings.is_empty() && !self.buildings.rings.is_empty() {
            source.buildings = self.buildings.rings.clone();
        }
        // Enrich `SourceNetwork` ways with San Francisco's surveyed `StreetCity` centerlines,
        // per-block carriageway widths (`e.half * 2.0`), per-side sidewalk widths (`e.walks`),
        // and median widths keyed by OSM way ID:
        // - Ground non-motorway ways covered by `self.plan.entries` adopt `StreetCity`'s exact
        //   building-cleared polylines and per-block widths/sidewalks while retaining ALL
        //   `SfSurveyBundle` attributes (`sf-bikeways`, `sf-parking-osm`, `sf-street-survey`,
        //   `sf-traffic-turns`, transit, speed limits) so `eo-props` and `City.buildings` align
        //   to the millimetre across the entire city!
        // - Grade-separated ways (`bridge`, `tunnel`, `layer != 0`, motorways/ramps, or any way
        //   owning a `structure_leg`) stay intact from `SourceNetwork::from_sf_bundle` so ZERO
        //   elevated/tunnel/ramp ways are ever dropped before Phase I `StructuresHandoff`!
        let mut seg_by_way: HashMap<&str, &crate::city::Segment> =
            HashMap::with_capacity(self.city.segments.len());
        for seg in &self.city.segments {
            if let Some(sid) = seg.street_id.as_deref() {
                let norm = sid.strip_prefix("sf-street-").unwrap_or(sid);
                if !norm.is_empty() {
                    seg_by_way.entry(norm).or_insert(seg);
                }
            }
        }
        let mut entries_by_way: HashMap<&str, (bool, Vec<usize>)> = HashMap::new();
        for (ei, e) in self.plan.entries.iter().enumerate() {
            let seg = &self.city.segments[e.road];
            let Some(sid) = seg.street_id.as_deref() else {
                continue;
            };
            let norm = sid.strip_prefix("sf-street-").unwrap_or(sid);
            if norm.is_empty() {
                continue;
            }
            let slot = entries_by_way.entry(norm).or_insert_with(|| (false, Vec::new()));
            if e.structure_leg.is_some() || seg.separated {
                slot.0 = true;
            } else if e.points.len() >= 2 {
                slot.1.push(ei);
            }
        }
        let poly_len = |pts: &[[f64; 2]]| -> f64 {
            pts.windows(2)
                .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
                .sum()
        };
        let project_s_and_dir = |pts: &[[f64; 2]], q: [f64; 2]| -> (f64, [f64; 2]) {
            let mut best_d2 = f64::INFINITY;
            let mut best_s = 0.0;
            let mut best_dir = [
                pts.last().unwrap()[0] - pts[0][0],
                pts.last().unwrap()[1] - pts[0][1],
            ];
            let mut acc = 0.0;
            for w in pts.windows(2) {
                let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
                let seg_len = dx.hypot(dz);
                let l2 = seg_len * seg_len;
                if l2 >= 1e-12 {
                    let t = (((q[0] - w[0][0]) * dx + (q[1] - w[0][1]) * dz) / l2).clamp(0.0, 1.0);
                    let px = w[0][0] + dx * t;
                    let pz = w[0][1] + dz * t;
                    let d2 = (q[0] - px).powi(2) + (q[1] - pz).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_s = acc + t * seg_len;
                        best_dir = [dx, dz];
                    }
                }
                acc += seg_len;
            }
            (best_s, best_dir)
        };
        for w in &mut source.ways {
            if w.points.len() < 2 {
                continue;
            }
            let norm = w.id.strip_prefix("sf-street-").unwrap_or(&w.id);
            let is_motorway = matches!(
                w.highway.as_str(),
                "motorway" | "motorway_link" | "trunk_link"
            );
            let mut aligned_ground = false;
            if !is_motorway && !w.bridge && !w.tunnel && w.layer == 0 {
                if let Some((false, eis)) = entries_by_way.get(norm) {
                    if !eis.is_empty() {
                        let w_len = poly_len(&w.points);
                        let e_len: f64 = eis.iter().map(|&ei| self.plan.entries[ei].length).sum();
                        if w_len > 0.5 && e_len >= w_len * 0.70 && e_len <= w_len * 1.35 {
                            // Orient each `Entry` along `w`'s forward direction and chain them
                            // back into ONE continuous polyline matching `w` (zero artificial
                            // degree-2 splits, zero shifted carriageways vs `eo-props`).
                            let mut pieces: Vec<(f64, Vec<[f64; 2]>, f64, f64, f64, usize)> =
                                Vec::with_capacity(eis.len());
                            for &ei in eis {
                                let e = &self.plan.entries[ei];
                                let mut pts = e.points.clone();
                                let e_mid = e.points[e.points.len() / 2];
                                let e_dir = [
                                    e.points.last().unwrap()[0] - e.points[0][0],
                                    e.points.last().unwrap()[1] - e.points[0][1],
                                ];
                                let (s_mid, w_dir) = project_s_and_dir(&w.points, e_mid);
                                let same_dir = e_dir[0] * w_dir[0] + e_dir[1] * w_dir[1] >= 0.0;
                                if !same_dir {
                                    pts.reverse();
                                }
                                let (wr, wl) = if same_dir {
                                    (e.walks[0], e.walks[1])
                                } else {
                                    (e.walks[1], e.walks[0])
                                };
                                pieces.push((s_mid, pts, e.half * 2.0, wr, wl, ei));
                            }
                            pieces.sort_by(|a, b| a.0.total_cmp(&b.0));
                            let mut chained: Vec<[f64; 2]> = Vec::new();
                            let mut contiguous = true;
                            for (_, pts, _, _, _, _) in &pieces {
                                if chained.is_empty() {
                                    chained.extend_from_slice(pts);
                                } else {
                                    let last = *chained.last().unwrap();
                                    let first = pts[0];
                                    let gap = (last[0] - first[0]).hypot(last[1] - first[1]);
                                    if gap <= 0.5 {
                                        chained.extend_from_slice(&pts[1..]);
                                    } else if gap <= 2.5 {
                                        chained.extend_from_slice(pts);
                                    } else {
                                        contiguous = false;
                                        break;
                                    }
                                }
                            }
                            if contiguous && chained.len() >= 2 {
                                let d0 = (chained[0][0] - w.points[0][0])
                                    .hypot(chained[0][1] - w.points[0][1]);
                                let d1 = (chained.last().unwrap()[0] - w.points.last().unwrap()[0])
                                    .hypot(chained.last().unwrap()[1] - w.points.last().unwrap()[1]);
                                if d0 <= 4.0 && d1 <= 4.0 {
                                    w.points = chained;
                                    aligned_ground = true;
                                }
                            }
                            // Apply per-way surveyed width (minimum valid `e.half * 2.0` so
                            // narrower blocks never encroach onto `eo-props` sidewalks) and
                            // per-side sidewalk widths from `StreetCity`.
                            let min_w = pieces
                                .iter()
                                .map(|p| p.2)
                                .filter(|&v| v.is_finite() && v >= 2.05)
                                .fold(f64::INFINITY, f64::min);
                            if min_w.is_finite() {
                                w.width_m = Some(min_w);
                            }
                            let min_wr = pieces
                                .iter()
                                .map(|p| p.3)
                                .filter(|&v| v > 0.1)
                                .fold(f64::INFINITY, f64::min);
                            let min_wl = pieces
                                .iter()
                                .map(|p| p.4)
                                .filter(|&v| v > 0.1)
                                .fold(f64::INFINITY, f64::min);
                            if w.sidewalk_right_m.is_none_or(|v| v <= 0.1) && min_wr.is_finite() {
                                w.sidewalk_right_m = Some(min_wr);
                            }
                            if w.sidewalk_left_m.is_none_or(|v| v <= 0.1) && min_wl.is_finite() {
                                w.sidewalk_left_m = Some(min_wl);
                            }
                        }
                    }
                }
            }
            if !aligned_ground {
                let w_dir = [
                    w.points.last().unwrap()[0] - w.points[0][0],
                    w.points.last().unwrap()[1] - w.points[0][1],
                ];
                if let Some(seg) = seg_by_way.get(norm) {
                    if w.width_m.is_none() && seg.width.is_finite() && seg.width >= 2.05 {
                        w.width_m = Some(seg.width);
                    }
                    if w.median_width_m.is_none() && seg.median > 0.2 {
                        w.median_width_m = Some(seg.median);
                    }
                    if !is_motorway && !w.bridge && !w.tunnel {
                        let s_dir = if seg.points.len() >= 2 {
                            [
                                seg.points.last().unwrap()[0] - seg.points[0][0],
                                seg.points.last().unwrap()[1] - seg.points[0][1],
                            ]
                        } else {
                            w_dir
                        };
                        let same_dir = w_dir[0] * s_dir[0] + w_dir[1] * s_dir[1] >= 0.0;
                        let (sr, sl) = if same_dir {
                            (seg.sidewalk_left, seg.sidewalk_right)
                        } else {
                            (seg.sidewalk_right, seg.sidewalk_left)
                        };
                        if w.sidewalk_right_m.is_none_or(|v| v <= 0.1) {
                            if let Some(v) = sr
                                .filter(|&v| v > 0.1)
                                .or_else(|| seg.sidewalk_w.filter(|&v| v > 0.1))
                            {
                                w.sidewalk_right_m = Some(v);
                            }
                        }
                        if w.sidewalk_left_m.is_none_or(|v| v <= 0.1) {
                            if let Some(v) = sl
                                .filter(|&v| v > 0.1)
                                .or_else(|| seg.sidewalk_w.filter(|&v| v > 0.1))
                            {
                                w.sidewalk_left_m = Some(v);
                            }
                        }
                    }
                }
            } else if let Some(seg) = seg_by_way.get(norm) {
                if w.median_width_m.is_none() && seg.median > 0.2 {
                    w.median_width_m = Some(seg.median);
                }
            }
        }
        // Subdivide long straight ways to <= 8.0 m (matching terrain elevation grid resolution)
        // so corridors hug steep San Francisco hill crests without chord sag. Endpoints remain
        // untouched so tile-invariant `corridor_stable_id` is unaffected.
        for w in &mut source.ways {
            if w.points.len() >= 2 {
                w.points = subdivide_polyline_max_step(&w.points, 8.0);
            }
        }
        // Merge any surveyed city crossing points missing from `sf-street-survey` midblock records.
        let mut xing_cells: HashSet<(i32, i32)> = source
            .crossings
            .iter()
            .map(|p| ((p[0] / 4.0).floor() as i32, (p[1] / 4.0).floor() as i32))
            .collect();
        for &(p, _) in &self.city.crossing_nodes {
            if xing_cells.insert(((p[0] / 4.0).floor() as i32, (p[1] / 4.0).floor() as i32)) {
                source.crossings.push(p);
            }
        }
        for &p in &self.city.continental {
            if xing_cells.insert(((p[0] / 4.0).floor() as i32, (p[1] / 4.0).floor() as i32)) {
                source.crossings.push(p);
            }
        }
        let rb = sf_rulebook();
        // When `--driveway-cuts` is active, also include installed kit/Blender garage doors.
        if self.o.driveway_cuts {
            if let Ok(kit_driveways) = crate::driveway_cuts::extract_kit_garage_driveways(self, rb) {
                source.driveways.extend(kit_driveways);
            }
        }
        let sampler = StreetWorldGlobalSampler(self);
        let topo = StreetscapeWorld::build_topology(&source, rb, &sampler, self.o.auto_merge_gaps)
            .ok()?;
        eprintln!(
            "startup: streetscape Phase I CityStreetTopology: {} corridors, {} clusters, {} level seams, {} auto-merged gaps, {} handoff corridors in {:.0} ms",
            topo.network.corridors.len(),
            topo.network.clusters.len(),
            topo.network.level_seams.len(),
            topo.network.auto_merged_gaps,
            topo.handoff.corridors.len(),
            t0.elapsed().as_secs_f64() * 1e3
        );
        Some((Arc::new(topo), Arc::new(source)))
    }

    /// True when serpentine switchbacks are active either via full `--streetscape --switchback-streets`
    /// or localized `--real-switchbacks`.
    pub fn switchbacks_active(&self) -> bool {
        (self.o.streetscape && self.o.switchback_streets) || self.o.real_switchbacks
    }

    /// True when tile `key` uses the native `eo-streetscape` builder — either citywide
    /// under `--streetscape` or strictly on switchback tiles under `--real-switchbacks`.
    pub fn uses_streetscape_for_tile(&self, key: (i32, i32)) -> bool {
        self.o.streetscape || (self.o.real_switchbacks && self.switchback_tile_flags(key).2)
    }

    /// True when tile `key` resolves 3-tier 4K real paving materials (either citywide under
    /// `--real-paving` or locally on switchback tiles under `--real-switchbacks`).
    pub fn real_paving_for_tile(&self, key: (i32, i32)) -> bool {
        self.o.real_paving || (!self.o.streetscape && self.o.real_switchbacks && self.switchback_tile_flags(key).2)
    }

    /// True when tile `key` uses terrain-blended sidewalk edge skirts (`--sidewalk-blend` citywide
    /// or localized `--real-switchbacks` on switchback tiles so steep cross-street corners blend
    /// flush into Russian Hill slopes with zero projecting concrete shelves).
    pub(crate) fn blend_sidewalk_edges_for_tile(&self, key: (i32, i32)) -> bool {
        self.o.blend_sidewalk_edges()
            || (!self.o.streetscape && self.o.real_switchbacks && self.switchback_tile_flags(key).2)
    }

    /// Pure geometric switchback centerline smoothing for `eo-sim` traffic lanes (< 0.5 ms citywide):
    /// when switchbacks are active and `(pts, highway)` matches a geometric serpentine switchback
    /// (e.g. Lombard St 1000 block, Vermont St), returns the exact smoothed centerline used to mesh
    /// the curved brick/concrete carriageway so vehicles round every hairpin dead-center without
    /// cutting across flanking brick stairways or retaining walls. Preserves exact endpoints.
    pub fn smooth_switchback_road_points(&self, pts: &[[f64; 2]], highway: &str) -> Option<Vec<[f64; 2]>> {
        if !self.switchbacks_active()
            || pts.len() < 6
            || !eo_streetscape::switchback::is_switchback_eligible_highway(highway)
        {
            return None;
        }
        static SB_CFG: std::sync::OnceLock<eo_streetscape::switchback::SwitchbackDetectConfig> =
            std::sync::OnceLock::new();
        let cfg = SB_CFG.get_or_init(|| {
            let rb = sf_rulebook();
            eo_streetscape::switchback::SwitchbackDetectConfig::from_rulebook(rb)
                .expect("bundled us-ca-sf rulebook must provide switchback detect config")
        });
        eo_streetscape::switchback::detect_switchback_polyline(pts, None, cfg)?;
        let (mut mn_x, mut mx_x, mut mn_z, mut mx_z) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for p in pts {
            mn_x = mn_x.min(p[0]);
            mx_x = mx_x.max(p[0]);
            mn_z = mn_z.min(p[1]);
            mx_z = mx_z.max(p[1]);
        }
        let local_bldgs = self.buildings.rings_in_aabb(mn_x - 24.0, mx_x + 24.0, mn_z - 24.0, mx_z + 24.0);
        let smoothed = eo_streetscape::switchback::smooth_switchback_centerline(pts, cfg, &local_bldgs);
        (smoothed.len() >= 2).then_some(smoothed)
    }

    /// Lazily build and cache the `eo-streetscape` solved world for 128 m tile `key`
    /// using Phase I `CityStreetTopology` + Phase II `build_tile_from_topology` (falling back
    /// to tile-local build on switchback tiles or synthetic unit-test worlds).
    /// Returns `None` when neither `--streetscape` nor localized `--real-switchbacks` applies.
    pub fn streetscape_tile(&self, key: (i32, i32)) -> Option<Arc<StreetscapeWorld>> {
        if !self.uses_streetscape_for_tile(key) {
            return None;
        }
        if let Some(cached) = self.streetscape_cache.get(key) {
            return cached;
        }
        // One solve a tile however many threads ask for it at once (the load's sweeps and the
        // 3 x 3 walking surfaces ask for neighbouring tiles side by side).
        let solve = self.streetscape_inflight.lock().unwrap().entry(key).or_default().clone();
        let built = solve
            .get_or_init(|| {
                // Keep only this tile's own mesh: the solve meshes every tile its halo reaches
                // (~18), which `streetscape_native_tile_mesh` never reads, and those were most
                // of its bytes.
                self.build_streetscape_tile(key).map(|mut sw| {
                    sw.meshes.tiles.retain(|k, _| *k == key);
                    if sw.meshes.tiles.get(&key).is_none_or(|m| m.indices.is_empty()) {
                        if let Some(borrowed) = self.borrow_border_lot_mesh_from_neighbor(key) {
                            sw.meshes.tiles.insert(key, borrowed);
                        }
                    }
                    Arc::new(sw)
                })
            })
            .clone();
        let out = self.streetscape_cache.insert(key, built);
        let mut inflight = self.streetscape_inflight.lock().unwrap();
        if inflight.get(&key).is_some_and(|s| Arc::ptr_eq(s, &solve)) {
            inflight.remove(&key);
        }
        out
    }

    /// (`--streetscape`) What the solved-tile cache holds now and how its reads went.
    pub fn streetscape_cache_held(&self) -> crate::tile_cache::Held {
        self.streetscape_cache.held()
    }

    /// The ways (without `sf-street-`) of the grade-separated segments this world's plan
    /// paves all the same (`plan::prepare`: the measured span, `paveGradeSeparated`).
    pub(crate) fn streetscape_paved_separated_ways(&self) -> &HashSet<String> {
        self.streetscape_paved_separated.get_or_init(|| {
            self.plan
                .entries
                .iter()
                .filter(|e| self.city.segments.get(e.road).is_some_and(|s| s.separated))
                .filter_map(|e| self.city.segments[e.road].street_id.as_deref())
                .map(|sid| sid.strip_prefix("sf-street-").unwrap_or(sid).to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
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

    /// Authoritative procedural `SignSpec`s owned by 128 m tile `key` when `--streetscape`
    /// and `procedural_signs` (`--no-procedural-signs` off) are enabled.
    pub fn streetscape_signs(&self, key: (i32, i32)) -> Vec<eo_data::street_contract::SignSpec> {
        if !self.o.streetscape || !self.o.procedural_signs {
            return Vec::new();
        }
        let Some(sw) = self.streetscape_tile(key) else {
            return Vec::new();
        };
        let mut seen = HashSet::new();
        sw.contract
            .signs
            .iter()
            .filter(|s| {
                crate::tile_key(s.pos_3d[0], s.pos_3d[2]) == key && seen.insert(s.id)
            })
            .cloned()
            .collect()
    }

    /// Authoritative regional `SignalHeadSpec`s whose pole stands in 128 m tile `key` when
    /// `--streetscape` is enabled.
    pub fn streetscape_signal_heads(
        &self,
        key: (i32, i32),
    ) -> Vec<eo_data::street_contract::SignalHeadSpec> {
        if !self.o.streetscape {
            return Vec::new();
        }
        let Some(sw) = self.streetscape_tile(key) else {
            return Vec::new();
        };
        let mut seen = HashSet::new();
        sw.contract
            .signal_heads
            .iter()
            .filter(|h| {
                crate::tile_key(h.pole_pos_3d[0], h.pole_pos_3d[2]) == key && seen.insert(h.id)
            })
            .cloned()
            .collect()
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

    /// True if `(x, z)` falls on or within `margin_m` of a solved `eo-streetscape` ground
    /// curb ramp (`SurfaceKind::CurbRamp` / `TACTILE_DOME` pad) or crosswalk apron mouth,
    /// where vertical street signs and posts must NEVER stand (`embarcadero_mission` Pin ⑥).
    pub fn streetscape_on_curb_ramp_or_crosswalk_apron_at(
        &self,
        x: f64,
        z: f64,
        margin_m: f64,
    ) -> bool {
        let Some(sw) = self.streetscape_tile(crate::tile_key(x, z)) else {
            return false;
        };
        let pt = [x, z];
        let pad = margin_m.max(0.0);
        // Standard detectable-warning tactile dome depth from `CaStandards` (`detectable-warning-size`).
        static TACTILE_DEPTH: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        let tactile_depth = *TACTILE_DEPTH.get_or_init(|| {
            eo_data::CaStandards::bundled()
                .ok()
                .and_then(|ca| ca.metric_key("detectable-warning-size", "depth").ok())
                .unwrap_or_else(|| self.o.ramp_run.min(0.914))
        });
        for j in &sw.junctions.junctions {
            if j.level_id != 0 {
                continue;
            }
            for r in &j.curb_ramps {
                if r.polygon.len() >= 3 {
                    if point_in_polygon(pt, &r.polygon) {
                        return true;
                    }
                    if pad > 0.0 {
                        let rn = r.polygon.len();
                        for i in 0..rn {
                            let d = eo_streetscape::geom2d::project_point_to_segment(
                                pt,
                                r.polygon[i],
                                r.polygon[(i + 1) % rn],
                            )
                            .2;
                            if d <= pad {
                                return true;
                            }
                        }
                    }
                }
                // Explicit tactile-dome pad + curb-ramp landing rectangle anchored at `kerb_point`.
                let nl = r.outward_normal[0].hypot(r.outward_normal[1]);
                if nl > 1e-6 {
                    let nx = r.outward_normal[0] / nl;
                    let nz = r.outward_normal[1] / nl;
                    let tx = -nz;
                    let tz = nx;
                    let dx = pt[0] - r.kerb_point[0];
                    let dz = pt[1] - r.kerb_point[1];
                    let along_n = dx * nx + dz * nz;
                    let along_t = (dx * tx + dz * tz).abs();
                    let run_reach = r.run_m.max(tactile_depth) + pad;
                    let half_w = 0.5 * r.width_m.max(self.o.ramp_width) + pad;
                    if along_n >= -pad && along_n <= run_reach && along_t <= half_w {
                        return true;
                    }
                }
            }
            // Crosswalk mouth aprons: pedestrians step off both ends of every crossing mouth.
            let apron_r = tactile_depth + pad;
            for lm in &j.leg_mouths {
                for corner in [lm.left_pt, lm.right_pt] {
                    if (pt[0] - corner[0]).hypot(pt[1] - corner[1]) <= apron_r {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// True if `(x, z)` lies on a true `eo-streetscape` pedestrian sidewalk polygon
    /// (block perimeter sidewalk ring or exterior walk strip), explicitly excluding
    /// curb ramps / tactile-dome pads, crosswalk aprons, `Layer::Verge` slopes,
    /// private building-frontage aprons, and switchback stairways.
    pub fn streetscape_is_walk_surface_at(&self, x: f64, z: f64) -> bool {
        if self.streetscape_on_curb_ramp_or_crosswalk_apron_at(x, z, 0.25) {
            return false;
        }
        let Some(sw) = self.streetscape_tile(crate::tile_key(x, z)) else {
            return false;
        };
        let pt = [x, z];
        if self.switchbacks_active() && sw.switchbacks.point_near_any_stairway(pt, 0.15) {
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
        false
    }

    /// Exact outer sidewalk and kerb boundary segments from solved `eo-streetscape` tiles
    /// intersecting `[min_x, max_x] x [min_z, max_z]`, so `eo-landmarks` plazas (e.g.
    /// Patricia's Green at Octavia & Fell) clip strictly to curbed pedestrian areas and never
    /// bleed into intersection asphalt or crosswalks (`octavia_fell` Pin ②).
    pub(crate) fn streetscape_outer_paving_segments_in_bbox(
        &self,
        min_x: f64,
        min_z: f64,
        max_x: f64,
        max_z: f64,
    ) -> Vec<([f64; 2], [f64; 2])> {
        let margin = 12.0;
        let (tx0, tz0) = crate::tile_key(min_x - margin, min_z - margin);
        let (tx1, tz1) = crate::tile_key(max_x + margin, max_z + margin);
        let mut keys = Vec::new();
        for tz in tz0..=tz1 {
            for tx in tx0..=tx1 {
                keys.push((tx, tz));
            }
        }
        let meshes_and_worlds: Vec<(Arc<TileMesh>, Option<Arc<StreetscapeWorld>>)> = if keys.len() > 1 {
            std::thread::scope(|s| {
                let hs: Vec<_> = keys
                    .iter()
                    .copied()
                    .map(|k| s.spawn(move || (self.cached_mesh(k), self.streetscape_tile(k))))
                    .collect();
                hs.into_iter().filter_map(|h| h.join().ok()).collect()
            })
        } else {
            keys.iter()
                .copied()
                .map(|k| (self.cached_mesh(k), self.streetscape_tile(k)))
                .collect()
        };

        // Extract exact 2D outer boundary edges of rendered hard-paving triangles
        // (`Sidewalk`, `CurbTop`, `Ramp`, `Carriageway`) across all covering tiles, merged
        // with block/exterior sidewalk loops. Pooling across tiles lets shared interior and
        // 128 m tile-seam edges cancel out, guaranteeing 100% geometric agreement with
        // `paved_hard_at` so plazas (e.g. Patricia's Green at Octavia & Fell) slice cleanly
        // along every sidewalk edge without staircase steps or exposed terrain slivers.
        type QKey = (i64, i64);
        let quant = |x: f64, z: f64| -> QKey {
            ((x * 500.0).round() as i64, (z * 500.0).round() as i64)
        };
        let norm_key = |a: QKey, b: QKey| -> (QKey, QKey) {
            if a < b { (a, b) } else { (b, a) }
        };
        let mut edge_counts: HashMap<(QKey, QKey), (u32, [f64; 2], [f64; 2])> = HashMap::new();
        let pad = 2.0;
        for (mesh, _) in &meshes_and_worlds {
            let tri_count = mesh.layers.len().min(mesh.indices.len() / 3);
            for t in 0..tri_count {
                if !matches!(
                    mesh.layers[t],
                    Layer::Carriageway | Layer::CurbTop | Layer::Sidewalk | Layer::Ramp
                ) {
                    continue;
                }
                let p0 = mesh.positions[mesh.indices[3 * t] as usize];
                let p1 = mesh.positions[mesh.indices[3 * t + 1] as usize];
                let p2 = mesh.positions[mesh.indices[3 * t + 2] as usize];
                let (x0, z0) = (p0[0] as f64, p0[2] as f64);
                let (x1, z1) = (p1[0] as f64, p1[2] as f64);
                let (x2, z2) = (p2[0] as f64, p2[2] as f64);
                if x0.max(x1).max(x2) < min_x - pad
                    || x0.min(x1).min(x2) > max_x + pad
                    || z0.max(z1).max(z2) < min_z - pad
                    || z0.min(z1).min(z2) > max_z + pad
                {
                    continue;
                }
                let verts = [
                    ([x0, z0], quant(x0, z0)),
                    ([x1, z1], quant(x1, z1)),
                    ([x2, z2], quant(x2, z2)),
                ];
                for e in 0..3 {
                    let (pa, qa) = verts[e];
                    let (pb, qb) = verts[(e + 1) % 3];
                    if qa == qb {
                        continue;
                    }
                    let key = norm_key(qa, qb);
                    edge_counts
                        .entry(key)
                        .and_modify(|entry| entry.0 += 1)
                        .or_insert((1, pa, pb));
                }
            }
        }
        let on_tile_seam = |a: [f64; 2], b: [f64; 2]| -> bool {
            let seam_x = (a[0] - b[0]).abs() < 2e-3
                && (a[0] / STREET_TILE_M - (a[0] / STREET_TILE_M).round()).abs() < 2e-5;
            let seam_z = (a[1] - b[1]).abs() < 2e-3
                && (a[1] / STREET_TILE_M - (a[1] / STREET_TILE_M).round()).abs() < 2e-5;
            seam_x || seam_z
        };
        let mut seen: HashSet<(QKey, QKey)> = HashSet::new();
        let mut out = Vec::new();
        let mut try_push = |p0: [f64; 2], p1: [f64; 2]| {
            if (p1[0] - p0[0]).hypot(p1[1] - p0[1]) <= 1e-3 {
                return;
            }
            if p0[0].max(p1[0]) < min_x
                || p0[0].min(p1[0]) > max_x
                || p0[1].max(p1[1]) < min_z
                || p0[1].min(p1[1]) > max_z
            {
                return;
            }
            if on_tile_seam(p0, p1) {
                return;
            }
            let key = norm_key(quant(p0[0], p0[1]), quant(p1[0], p1[1]));
            if seen.insert(key) {
                out.push((p0, p1));
            }
        };
        for (_, (count, p0, p1)) in edge_counts {
            if count == 1 {
                try_push(p0, p1);
            }
        }
        let mut push_ring = |ring: &[P2]| {
            if ring.len() < 3 {
                return;
            }
            for i in 0..ring.len() {
                try_push(ring[i], ring[(i + 1) % ring.len()]);
            }
        };
        for (_, sw_opt) in meshes_and_worlds {
            let Some(sw) = sw_opt else { continue };
            for b in &sw.blocks.blocks {
                push_ring(&b.kerb_loop);
                if let Some(ref inner) = b.sidewalk_inner_loop {
                    push_ring(inner);
                }
            }
            for ext in &sw.blocks.exterior_strips {
                push_ring(&ext.polygon);
                for h in &ext.holes {
                    push_ring(h);
                }
            }
        }
        out.sort_by(|(a0, a1), (b0, b1)| {
            a0[0]
                .total_cmp(&b0[0])
                .then_with(|| a0[1].total_cmp(&b0[1]))
                .then_with(|| a1[0].total_cmp(&b1[0]))
                .then_with(|| a1[1].total_cmp(&b1[1]))
        });
        out
    }

    /// Ultra-fast O(1) cached pre-check returning `(has_switchback_in_halo, has_steps, intersects_sb_tile)`
    /// for 128 m tile `key` WITHOUT building `StreetscapeWorld`, extracting buildings, or running
    /// S1–S9. Returns `(false, false, false)` in nanoseconds when switchbacks are off.
    fn switchback_tile_flags(&self, key: (i32, i32)) -> (bool, bool, bool) {
        if !self.switchbacks_active() {
            return (false, false, false);
        }
        if let Some(&cached) = self.switchback_tile_candidates.lock().unwrap().get(&key) {
            return cached;
        }
        if let Some(Some(sw)) = self.streetscape_cache.get(key) {
            let x0 = key.0 as f64 * STREET_TILE_M;
            let z0 = key.1 as f64 * STREET_TILE_M;
            let pad = 18.0;
            let hits_tile = sw.switchbacks.corridors.iter().any(|sb| {
                if sb.envelope_polygon.len() < 3 {
                    return false;
                }
                let (mn, mx) = eo_streetscape::geom2d::bbox(&sb.envelope_polygon);
                mx[0] + pad >= x0
                    && mn[0] - pad <= x0 + STREET_TILE_M
                    && mx[1] + pad >= z0
                    && mn[1] - pad <= z0 + STREET_TILE_M
            });
            let flags = (!sw.switchbacks.corridors.is_empty(), !sw.switchbacks.stairways.is_empty(), hits_tile);
            self.switchback_tile_candidates.lock().unwrap().insert(key, flags);
            return flags;
        }
        let halo = STREET_TILE_M;
        let tile_x0 = key.0 as f64 * STREET_TILE_M;
        let tile_x1 = (key.0 + 1) as f64 * STREET_TILE_M;
        let tile_z0 = key.1 as f64 * STREET_TILE_M;
        let tile_z1 = (key.1 + 1) as f64 * STREET_TILE_M;
        let min_x = tile_x0 - halo;
        let max_x = tile_x1 + halo;
        let min_z = tile_z0 - halo;
        let max_z = tile_z1 + halo;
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
                    if e.structure_leg.is_some() || e.points.len() < 2 {
                        continue;
                    }
                    let seg = &self.city.segments[e.road];
                    if seg.separated {
                        continue;
                    }
                    if !polyline_intersects_aabb(&e.points, min_x, max_x, min_z, max_z) {
                        continue;
                    }
                    if seg.highway == "steps" {
                        has_steps = true;
                        continue;
                    }
                    if !eo_streetscape::switchback::is_switchback_eligible_highway(&seg.highway) {
                        continue;
                    }
                    let pts = subdivide_polyline_max_step(&e.points, 8.0);
                    let id = format!("e{ei}");
                    let mut sw = SourceWay::simple(&id, &seg.street_name, &seg.highway, pts);
                    sw.oneway = match seg.oneway.as_str() {
                        "increasing" | "true" | "yes" | "1" => SourceOneway::Forward,
                        "decreasing" | "-1" => SourceOneway::Reverse,
                        _ => SourceOneway::Both,
                    };
                    sw.lanes = seg
                        .lanes
                        .filter(|l| l.is_finite() && *l >= 1.0)
                        .map(|l| l.round() as u32);
                    let planned_w = e.half * 2.0;
                    if planned_w.is_finite() && planned_w >= 2.05 {
                        sw.width_m = Some(planned_w);
                    } else if seg.width.is_finite() && seg.width > 1.0 {
                        sw.width_m = Some(seg.width);
                    }
                    net.ways.push(sw);
                }
            }
        }
        net.ways.sort_by(|a, b| a.id.cmp(&b.id));
        static PRECHECK_RB: std::sync::OnceLock<eo_data::standards::Rulebook> =
            std::sync::OnceLock::new();
        let rb = PRECHECK_RB.get_or_init(|| {
            eo_data::standards::Rulebook::bundled("us-ca-sf")
                .expect("bundled us-ca-sf rulebook must parse")
        });
        let sb_aabb = if !net.ways.is_empty() {
            eo_streetscape::switchback::switchback_candidate_aabb(&net, rb)
                .ok()
                .flatten()
        } else {
            None
        };
        let has_sb = sb_aabb.is_some();
        let pad = 18.0;
        let hits_tile = sb_aabb.is_some_and(|(mn, mx)| {
            mx[0] + pad >= tile_x0
                && mn[0] - pad <= tile_x1
                && mx[1] + pad >= tile_z0
                && mn[1] - pad <= tile_z1
        });
        let flags = (has_sb, has_steps || has_sb, hits_tile);
        let mut cache = self.switchback_tile_candidates.lock().unwrap();
        if cache.len() > 4096 {
            cache.clear();
        }
        cache.insert(key, flags);
        flags
    }

    /// True ONLY when switchbacks are active AND tile `key` contains or borders a geometric
    /// switchback candidate (O(1) cached; 0 ms on 99.9% of city tiles).
    pub fn has_switchback_candidate_tile(&self, key: (i32, i32)) -> bool {
        let f = self.switchback_tile_flags(key);
        if self.o.streetscape { f.0 } else { f.2 }
    }

    /// True if `(x, z)` lies inside (or within `margin_m` of) a solved switchback carriageway
    /// or concentric outer curb rim (`outer_rim_polygon`) when switchbacks are active.
    /// O(1) cached `false` on all non-switchback tiles.
    pub fn streetscape_in_switchback_roadway_at(&self, x: f64, z: f64, margin_m: f64) -> bool {
        if !self.switchbacks_active() {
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

    /// True if `(x, z)` lies inside (or within `margin_m` of) a solved switchback landscaped
    /// garden terrace (`ter.polygon`). Keeps traffic signs, street furniture, and light poles
    /// strictly out of curved hydrangea flowerbeds and onto concrete sidewalks.
    pub fn streetscape_in_switchback_terrace_at(&self, x: f64, z: f64, margin_m: f64) -> bool {
        if !self.switchbacks_active() {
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
            sb.terraces.iter().any(|ter| {
                ter.polygon.len() >= 3
                    && (point_in_polygon(pt, &ter.polygon)
                        || (margin_m > 0.0
                            && eo_streetscape::geom2d::distance_to_ring_boundary(pt, &ter.polygon)
                                < margin_m))
            })
        })
    }

    /// True if `(x, z)` lies inside (or within `margin_m` of) a solved switchback outer
    /// envelope (`sb.envelope_polygon`, encompassing roadway, curbs, retaining walls, and
    /// teardrop terraces). Keeps parked cars out of no-parking switchback blocks.
    pub fn streetscape_in_switchback_envelope_at(&self, x: f64, z: f64, margin_m: f64) -> bool {
        if !self.switchbacks_active() {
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
            sb.envelope_polygon.len() >= 3
                && (point_in_polygon(pt, &sb.envelope_polygon)
                    || (margin_m > 0.0
                        && eo_streetscape::geom2d::distance_to_ring_boundary(
                            pt,
                            &sb.envelope_polygon,
                        ) < margin_m))
        })
    }

    /// True if `(x, z)` lies inside (or within `margin_m` of) a solved switchback or standalone
    /// pedestrian stairway footprint when switchbacks are active. O(1) false on all
    /// non-switchback / non-steps tiles so sign placement pays zero overhead citywide.
    pub fn streetscape_in_stairway_at(&self, x: f64, z: f64, margin_m: f64) -> bool {
        if !self.switchbacks_active() {
            return false;
        }
        let key = crate::tile_key(x, z);
        let (has_sb, has_steps, hits_tile) = self.switchback_tile_flags(key);
        if self.o.streetscape {
            if !has_sb && !has_steps {
                return false;
            }
        } else if !hits_tile {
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
    /// when switchbacks are active (empty on non-switchback tiles).
    pub fn streetscape_switchback_paths(&self, key: (i32, i32)) -> Vec<(Vec<[f64; 3]>, f64)> {
        if !self.switchbacks_active() || !self.has_switchback_candidate_tile(key) {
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

    /// Return the authoritative Phase I global `StructuresHandoff` (sections, merge/diverge
    /// gores, `LevelSeam` touchdown heights, and lower-clearance zones) when Phase I
    /// `CityStreetTopology` is active, falling back to S1-S2 synthesis over `keys` on
    /// synthetic non-SF worlds.
    pub fn streetscape_handoff_for_keys(&self, keys: &[(i32, i32)]) -> StructuresHandoff {
        if !self.o.streetscape {
            return StructuresHandoff::default();
        }
        if let Some((topo, _)) = self.streetscape_topology() {
            return topo.handoff.clone();
        }
        if keys.is_empty() {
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
        let grade = GradeSeparatedFootprint::for_tile(self, &sw, key);
        let mut mesh = self.convert_streetscape_tile_mesh(&sw, stm, lod, &grade);
        if mesh.indices.is_empty() {
            return Some(TileMesh::default());
        }
        if lod == StreetscapeLod::Near {
            let verge_groups = if self.blend_sidewalk_edges_for_tile(key) {
                self.append_streetscape_verge_skirts_blended(key, &sw, &mut mesh)
            } else {
                self.append_streetscape_verge_skirts(key, &sw, &mut mesh)
            };
            self.run_native_streetscape_antifight_and_tuck(key, &mut mesh, &verge_groups);
            if crate::options::streetscape_close_kerbs() {
                close_open_kerb_edges(&mut mesh, sw.heights.curb_height_m);
            }
            self.append_streetscape_surface_hardware(key, &sw, &mut mesh);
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
        let walk_rgb = crate::mesh::rgba([206, 204, 199]);
        let curb_face_rgb = crate::mesh::rgba(mat.tint("curbFace"));
        let curb_top_rgb = crate::mesh::rgba(mat.tint("curbTop"));
        let curb_h = self.o.curb_face_height;
        let curb_w = self.o.curb_top_width.max(0.08);
        let embed_m = self.o.foundation_embed_m.max(0.05);
        let frontage_limit = self.o.frontage_reach + self.o.frontage_past_line;
        let step_m = self.o.frontage_step.max(0.05);
        let probe_m = self.o.walk_probe_m.max(step_m);
        let subdiv_step = (self.o.frontage_reach * 0.5).clamp(1.5, 3.0);
        let verge_min_reach = self.o.verge_min_reach.max(0.15);
        let verge_max_reach = self.o.verge_reach.max(verge_min_reach);
        let verge_max_drop = self.o.verge_max_drop.max(curb_h);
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

        // (`--streetscape-apron-ownership`) Every ring the skirts start from (the blocks'
        // `sidewalk_inner_loop`s, the exterior strips' outlines) as raw segments, by cell: a
        // skirt point belongs to the ring edge nearest it, so two skirts never cover one point.
        let n_blocks = sw.blocks.blocks.len();
        let own_pad = pad + frontage_limit.max(verge_max_reach);
        let mut skirt_segs: Vec<(usize, usize, usize, P2, P2, P2)> = Vec::new();
        let mut skirt_seg_cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        if crate::options::streetscape_apron_ownership() {
            let rings = sw
                .blocks
                .blocks
                .iter()
                .enumerate()
                .filter_map(|(bi, b)| b.sidewalk_inner_loop.as_deref().map(|r| (bi, true, r)))
                .chain(sw.blocks.exterior_strips.iter().enumerate().map(|(ei, e)| (n_blocks + ei, false, e.polygon.as_slice())));
            for (rid, inward, ring) in rings {
                if ring.len() < 3 {
                    continue;
                }
                let bb = ring_aabb(ring);
                if bb[1] < x0 - own_pad || bb[0] > x1 + own_pad || bb[3] < z0 - own_pad || bb[2] > z1 + own_pad {
                    continue;
                }
                // each edge's skirt direction, as `emit_ring_skirts` takes it
                let area2: f64 = (0..ring.len()).map(|k| ring[k][0] * ring[(k + 1) % ring.len()][1] - ring[(k + 1) % ring.len()][0] * ring[k][1]).sum();
                let wind = if area2 < 0.0 { -1.0 } else { 1.0 };
                for k in 0..ring.len() {
                    let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
                    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                    let l = dx.hypot(dz).max(1e-9);
                    let raw_n = if inward { [-dz / l, dx / l] } else { [dz / l, -dx / l] };
                    let si = skirt_segs.len();
                    skirt_segs.push((rid, k, ring.len(), a, b, [raw_n[0] * wind, raw_n[1] * wind]));
                    let cell = |v: f64| (v / SKIRT_OWNER_CELL_M).floor() as i32;
                    for cz in cell(a[1].min(b[1]))..=cell(a[1].max(b[1])) {
                        for cx in cell(a[0].min(b[0]))..=cell(a[0].max(b[0])) {
                            skirt_seg_cells.entry((cx, cz)).or_default().push(si);
                        }
                    }
                }
            }
        }
        // The ring edges facing raw edge `raw` of ring `rid` (skirt directions more than
        // `SKIRT_OWNER_FACING_COS` apart: across a lot or a gap, not round a corner), other
        // than it and its two neighbours, passing within `reach` of the box `bb`.
        let skirt_rivals = |rid: usize, raw: usize, own_n: P2, bb: [f64; 4], reach: f64| -> Vec<(P2, P2)> {
            let mut out: Vec<usize> = Vec::new();
            let cell = |v: f64| (v / SKIRT_OWNER_CELL_M).floor() as i32;
            for cz in cell(bb[2] - reach)..=cell(bb[3] + reach) {
                for cx in cell(bb[0] - reach)..=cell(bb[1] + reach) {
                    if let Some(list) = skirt_seg_cells.get(&(cx, cz)) {
                        out.extend(list.iter().copied());
                    }
                }
            }
            out.sort_unstable();
            out.dedup();
            out.into_iter()
                .filter_map(|si| {
                    let (r, k, n, a, b, sn) = skirt_segs[si];
                    let own = r == rid && (k == raw || k == (raw + 1) % n || (k + 1) % n == raw);
                    let facing = sn[0] * own_n[0] + sn[1] * own_n[1] < SKIRT_OWNER_FACING_COS;
                    (!own && facing).then_some((a, b))
                })
                .collect()
        };
        // (`--streetscape-apron-ownership`) the hard paving the tile already draws (carriageway,
        // lots, kerb tops, walks, junction corners and ramps), by cell: a skirt stops where it
        // would run under any of it, not only under the rings and roads above.
        let mut paved_tris: Vec<[P2; 3]> = Vec::new();
        let mut paved_cells: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        if crate::options::streetscape_apron_ownership() {
            let cell = |v: f64| (v / SKIRT_OWNER_CELL_M).floor() as i32;
            for (t, l) in mesh.layers.iter().enumerate() {
                if !l.is_hard_paving() {
                    continue;
                }
                let v = [0, 1, 2].map(|q| {
                    let p = mesh.positions[mesh.indices[3 * t + q] as usize];
                    [p[0] as f64, p[2] as f64]
                });
                let ti = paved_tris.len();
                paved_tris.push(v);
                let (mnx, mxx) = (v[0][0].min(v[1][0]).min(v[2][0]), v[0][0].max(v[1][0]).max(v[2][0]));
                let (mnz, mxz) = (v[0][1].min(v[1][1]).min(v[2][1]), v[0][1].max(v[1][1]).max(v[2][1]));
                for cz in cell(mnz)..=cell(mxz) {
                    for cx in cell(mnx)..=cell(mxx) {
                        paved_cells.entry((cx, cz)).or_default().push(ti);
                    }
                }
            }
        }
        // a point inside a drawn paving triangle by more than `SKIRT_PAVED_INSET_M`
        let on_drawn_paving = |p: P2| -> bool {
            let key = ((p[0] / SKIRT_OWNER_CELL_M).floor() as i32, (p[1] / SKIRT_OWNER_CELL_M).floor() as i32);
            paved_cells.get(&key).is_some_and(|list| {
                list.iter().any(|&ti| {
                    let v = paved_tris[ti];
                    let edge = |a: P2, b: P2| {
                        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                        ((p[0] - a[0]) * dz - (p[1] - a[1]) * dx) / dx.hypot(dz).max(1e-9)
                    };
                    let e = [edge(v[0], v[1]), edge(v[1], v[2]), edge(v[2], v[0])];
                    e.iter().all(|&d| d > SKIRT_PAVED_INSET_M) || e.iter().all(|&d| d < -SKIRT_PAVED_INSET_M)
                })
            })
        };

        let sampler = StreetWorldSampler::for_tile(self, key);
        let walk_slope_cap_m = sw.blocks.walk_slope_cap_m(sw.heights.curb_height_m);
        // Match `eo-streetscape/src/mesh.rs::eval_walk_y` + `convert_streetscape_tile_mesh`
        // to 0.000 mm so urban frontages, curb coping caps, and retaining walls attach flush.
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
            raw.max(self.carpet_y(p[0], p[1]) + 0.022)
        };

        // Emit a vertical concrete retaining/cheek wall quad clipped strictly to this tile.
        let emit_retaining_wall = |mesh: &mut TileMesh, p0: P2, y0_top: f64, y0_bot: f64, p1: P2, y1_top: f64, y1_bot: f64, want_n: [f64; 3]| {
            if (p1[0] - p0[0]).hypot(p1[1] - p0[1]) < 0.02 {
                return;
            }
            if (y0_top - y0_bot).abs() < 0.01 && (y1_top - y1_bot).abs() < 0.01 {
                return;
            }
            let q = [
                [p0[0], y0_top, p0[1]],
                [p1[0], y1_top, p1[1]],
                [p1[0], y1_bot, p1[1]],
                [p0[0], y0_bot, p0[1]],
            ];
            let clipped = clip_quad_to_tile_rect(&q, x0, x1, z0, z1);
            if clipped.len() < 3 {
                return;
            }
            let nl = (want_n[0] * want_n[0] + want_n[1] * want_n[1] + want_n[2] * want_n[2]).sqrt().max(1e-6);
            let n_f32 = [(want_n[0] / nl) as f32, (want_n[1] / nl) as f32, (want_n[2] / nl) as f32];
            let ab = [clipped[1][0] - clipped[0][0], clipped[1][1] - clipped[0][1], clipped[1][2] - clipped[0][2]];
            let ac = [clipped[2][0] - clipped[0][0], clipped[2][1] - clipped[0][1], clipped[2][2] - clipped[0][2]];
            let cx = ab[1] * ac[2] - ab[2] * ac[1];
            let cy = ab[2] * ac[0] - ab[0] * ac[2];
            let cz = ab[0] * ac[1] - ab[1] * ac[0];
            let flip = cx * want_n[0] + cy * want_n[1] + cz * want_n[2] < 0.0;
            let base = mesh.positions.len() as u32;
            let (dx_w, dz_w) = (p1[0] - p0[0], p1[1] - p0[1]);
            let hlen_w = dx_w.hypot(dz_w).max(1e-6);
            let (tx_w, tz_w) = (dx_w / hlen_w, dz_w / hlen_w);
            for pt in &clipped {
                let u_along = pt[0] * tx_w + pt[2] * tz_w;
                let t_seg = (((pt[0] - p0[0]) * tx_w + (pt[2] - p0[1]) * tz_w) / hlen_w).clamp(0.0, 1.0);
                let top_y = y0_top + (y1_top - y0_top) * t_seg;
                let sem = VertexSemantics {
                    surface_kind: SurfaceKind::RetainingWall as u8,
                    material_id: SurfaceKind::RetainingWall as u8,
                    lane_id: 0,
                    uv: [u_along as f32, pt[1] as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: (top_y - pt[1]).max(0.0) as f32,
                    wear_seed: seed,
                    flags: 0,
                };
                mesh.positions.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
                mesh.normals.push(n_f32);
                mesh.colors.push(curb_face_rgb);
                mesh.kerb.push(-1.0);
                mesh.semantics.push(sem);
            }
            for ci in 1..(clipped.len() - 1) {
                if flip {
                    mesh.indices.extend_from_slice(&[base, base + (ci + 1) as u32, base + ci as u32]);
                } else {
                    mesh.indices.extend_from_slice(&[base, base + ci as u32, base + (ci + 1) as u32]);
                }
                mesh.layers.push(Layer::CurbFace);
            }
        };

        // Emit a horizontal concrete mow-strip / retaining-wall coping cap (`Layer::CurbTop`,
        // `SurfaceKind::CurbTop`, width `curb_w`) clipped strictly to this tile.
        let emit_curb_coping_cap = |mesh: &mut TileMesh, a: P2, b: P2, a_cap: P2, b_cap: P2, ya: f64, yb: f64| {
            let mn_x = a[0].min(b[0]).min(a_cap[0]).min(b_cap[0]);
            let mx_x = a[0].max(b[0]).max(a_cap[0]).max(b_cap[0]);
            let mn_z = a[1].min(b[1]).min(a_cap[1]).min(b_cap[1]);
            let mx_z = a[1].max(b[1]).max(a_cap[1]).max(b_cap[1]);
            if mx_x < x0 || mn_x > x1 || mx_z < z0 || mn_z > z1 {
                return;
            }
            let p0 = [a[0], ya, a[1]];
            let p1 = [b[0], yb, b[1]];
            let p2 = [b_cap[0], yb, b_cap[1]];
            let p3 = [a_cap[0], ya, a_cap[1]];
            let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let ad = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
            let cx = ab[1] * ad[2] - ab[2] * ad[1];
            let cy = ab[2] * ad[0] - ab[0] * ad[2];
            let cz = ab[0] * ad[1] - ab[1] * ad[0];
            let nl = (cx * cx + cy * cy + cz * cz).sqrt();
            if nl < 1e-6 {
                return;
            }
            let (n_f32, quad) = if cy < 0.0 {
                ([(-cx / nl) as f32, (-cy / nl) as f32, (-cz / nl) as f32], [p0, p3, p2, p1])
            } else {
                ([(cx / nl) as f32, (cy / nl) as f32, (cz / nl) as f32], [p0, p1, p2, p3])
            };
            let clipped = clip_quad_to_tile_rect(&quad, x0, x1, z0, z1);
            if clipped.len() < 3 {
                return;
            }
            let base = mesh.positions.len() as u32;
            let coping_mat_id = eo_streetscape::paving_material::pack_material_id(
                PavingMaterial::ConcreteBroom,
                CurbMaterial::ConcreteCurb,
            );
            for pt in &clipped {
                let sem = VertexSemantics {
                    surface_kind: SurfaceKind::CurbTop as u8,
                    material_id: coping_mat_id,
                    lane_id: 0,
                    uv: [pt[0] as f32, pt[2] as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: -1.0,
                    wear_seed: seed,
                    flags: 0,
                };
                mesh.positions.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
                mesh.normals.push(n_f32);
                mesh.colors.push(curb_top_rgb);
                mesh.kerb.push(-1.0);
                mesh.semantics.push(sem);
            }
            for ci in 1..(clipped.len() - 1) {
                mesh.indices.extend_from_slice(&[base, base + ci as u32, base + (ci + 1) as u32]);
                mesh.layers.push(Layer::CurbTop);
            }
        };

        // Close an exposed vertical cheek/edge of an `UrbanFrontage` apron `[p0 -> p1]` solidly
        // down below `drawn_open_ground` whenever it sits outside buildings/paving above grade
        // (eliminates dark corner sinkholes under wedge-building aprons like Market & Van Ness).
        let close_apron_exposed_edge = |mesh: &mut TileMesh, p0: P2, y0: f64, p1: P2, y1: f64, out_side: P2| {
            let l = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
            if l < 0.04 {
                return;
            }
            let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            let pr = [mid[0] + out_side[0] * (probe_m * 0.5), mid[1] + out_side[1] * (probe_m * 0.5)];
            if self.buildings.contains(pr[0], pr[1]) || point_on_road(pr) {
                return;
            }
            let g0 = self.drawn_open_ground(p0[0] + out_side[0] * (probe_m * 0.5), p0[1] + out_side[1] * (probe_m * 0.5));
            let g1 = self.drawn_open_ground(p1[0] + out_side[0] * (probe_m * 0.5), p1[1] + out_side[1] * (probe_m * 0.5));
            if (y0 - g0).max(y1 - g1) <= 0.025 {
                return;
            }
            let b0 = (g0 - embed_m).min(y0 - curb_h);
            let b1 = (g1 - embed_m).min(y1 - curb_h);
            emit_retaining_wall(mesh, p0, y0, b0, p1, y1, b1, [out_side[0], 0.0, out_side[1]]);
        };

        let push_mitered_quad = |mesh: &mut TileMesh, verge_groups: &mut Vec<(usize, usize)>, a: P2, b: P2, a_out: P2, b_out: P2, out_n: P2, ya: f64, yb: f64, is_urban: bool| {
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
                // Level sidewalk frontage apron welded flush to the sidewalk outer edge `(ya, yb)`.
                let ya_f = (self.edge_ground(a_out[0], a_out[1]) + 0.024).max(ya - 0.015);
                let yb_f = (self.edge_ground(b_out[0], b_out[1]) + 0.024).max(yb - 0.015);
                (
                    [a[0], ya, a[1]],
                    [b[0], yb, b[1]],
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
            let apron_paving = if is_urban && self.real_paving_for_tile(key) {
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
        // mitered frontage aprons, cheek-closed apron ends, and grounded concrete mow-strip
        // coping caps + retaining walls along empty urban parcels, parks, and steep hillsides!
        let mut emit_ring_skirts = |raw_ring: &[P2], inward: bool, skip_block: Option<usize>, skip_ext: Option<usize>| {
            if raw_ring.len() < 3 {
                return;
            }
            // Subdivide long edges (`> subdiv_step`) so buildings, empty lots, park lawns, and
            // hillside grade changes resolve individually along every block perimeter.
            let mut ring: Vec<P2> = Vec::with_capacity(raw_ring.len() * 2);
            // each subdivided vertex's raw edge (the edge it starts a piece of)
            let mut raw_of: Vec<usize> = Vec::with_capacity(raw_ring.len() * 2);
            for i in 0..raw_ring.len() {
                let p0 = raw_ring[i];
                let p1 = raw_ring[(i + 1) % raw_ring.len()];
                ring.push(p0);
                raw_of.push(i);
                let len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                if len > subdiv_step {
                    let steps = (len / subdiv_step).ceil() as usize;
                    for s in 1..steps {
                        let t = s as f64 / steps as f64;
                        ring.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
                        raw_of.push(i);
                    }
                }
            }
            let own_ring = skip_block.or(skip_ext.map(|e| n_blocks + e));
            let n = ring.len();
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
                active: bool,
                urban: bool,
                uphill: bool,
                out_n: P2,
                reach: f64,
                max_clear: f64,
            }
            let mut edges = vec![
                EdgeInfo { active: false, urban: false, uphill: false, out_n: [0.0, 0.0], reach: 0.0, max_clear: 0.0 };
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
                if l < step_m {
                    continue;
                }
                let raw_n = if inward { [-dz / l, dx / l] } else { [dz / l, -dx / l] };
                let out_n = [raw_n[0] * wind_sign, raw_n[1] * wind_sign];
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
                // Detect adjacent grade-level building walls via exact ray_wall (+ ±25° diagonal
                // corner rays) so recessed storefronts and corners next to buildings never leave
                // dark corner holes (`market_vanness` Pin ②).
                let ya = walk_y(a);
                let ym = walk_y(mid);
                let yc = walk_y(c);
                let eg_a = self.drawn_open_ground(a[0] + out_n[0] * probe_m, a[1] + out_n[1] * probe_m);
                let eg_mid = self.drawn_open_ground(probe[0], probe[1]);
                let eg_c = self.drawn_open_ground(c[0] + out_n[0] * probe_m, c[1] + out_n[1] * probe_m);
                let drop_near = (ya - eg_a).max(ym - eg_mid).max(yc - eg_c);
                let rise_near = (eg_a - ya).max(eg_mid - ym).max(eg_c - yc);
                // Also probe uphill bank elevation `bank_d` behind the sidewalk (`~2.0..4.0 m`,
                // standards-derived from `frontage_reach`) so rising SF park lawns & hillsides
                // (e.g. Alamo Square Fulton & Steiner, where natural terrain climbs behind the
                // sidewalk even when `street_ground` dips right at `probe_m`) emit a proper
                // SF concrete park retaining curb wall + coping cap!
                let bank_d = (self.o.frontage_reach * 0.65).clamp(2.0, 4.0);
                let bank_ground = |p: P2| -> f64 {
                    let q = [p[0] + out_n[0] * bank_d, p[1] + out_n[1] * bank_d];
                    let nat = self.terrain.grid.ground(q[0], q[1]) + self.terrain.carpet_lift;
                    self.drawn_open_ground(q[0], q[1]).max(nat)
                };
                let bank_mid_p = [mid[0] + out_n[0] * bank_d, mid[1] + out_n[1] * bank_d];
                let bank_clear = !point_on_other_paving(bank_mid_p, skip_block, skip_ext)
                    && !self.on_other_carriageway(bank_mid_p[0], bank_mid_p[1], usize::MAX)
                    && !self.buildings.contains(bank_mid_p[0], bank_mid_p[1])
                    && self.cut_floor(bank_mid_p[0], bank_mid_p[1]).is_none();
                let rise_bank = if bank_clear {
                    (bank_ground(a) - ya)
                        .max(bank_ground(mid) - ym)
                        .max(bank_ground(c) - yc)
                } else {
                    0.0
                };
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
                // Compute safe clearance before touching any road (or other sidewalk for urban aprons).
                let limit_d = bldg_d
                    .map(|d| (d + step_m * 2.0).min(frontage_limit))
                    .unwrap_or(verge_max_reach);
                let mut max_clear = limit_d;
                let max_steps = (limit_d / step_m).ceil() as usize;
                // (`--streetscape-apron-ownership`) the other ring edges near this one, and each
                // probe's lead over them (its distance to the nearest one less its own depth)
                let rivals = match own_ring {
                    Some(rid) if !skirt_segs.is_empty() => {
                        skirt_rivals(rid, raw_of[i], out_n, [a[0].min(c[0]), a[0].max(c[0]), a[1].min(c[1]), a[1].max(c[1])], limit_d + step_m)
                    }
                    _ => Vec::new(),
                };
                let lead = |p: P2, d: f64| -> f64 {
                    rivals
                        .iter()
                        .map(|&(sa, sb)| eo_streetscape::geom2d::project_point_to_segment(p, sa, sb).2)
                        .fold(f64::INFINITY, f64::min)
                        - d
                };
                let mut prev_lead = [f64::INFINITY; 3];
                for step in 1..=max_steps.min(64) {
                    let d = ((step as f64) * step_m).min(limit_d);
                    let pa = [a[0] + out_n[0] * d, a[1] + out_n[1] * d];
                    let pc = [c[0] + out_n[0] * d, c[1] + out_n[1] * d];
                    let pm = [mid[0] + out_n[0] * d, mid[1] + out_n[1] * d];
                    if !rivals.is_empty() {
                        // the depth where a probe's lead runs out: the line two edges share
                        let d_prev = d - step_m;
                        let mut owned_to = f64::INFINITY;
                        for (k, p) in [pa, pm, pc].into_iter().enumerate() {
                            let l = lead(p, d);
                            if l < SKIRT_OWNER_TOL_M {
                                let l0 = prev_lead[k].min(step_m);
                                let t = if l0 - l > 1e-9 { ((l0 - SKIRT_OWNER_TOL_M) / (l0 - l)).clamp(0.0, 1.0) } else { 0.0 };
                                owned_to = owned_to.min(d_prev.max(0.0) + (d - d_prev.max(0.0)) * t);
                            }
                            prev_lead[k] = l;
                        }
                        if owned_to.is_finite() {
                            max_clear = owned_to.max(0.0);
                            break;
                        }
                    }
                    // (`--streetscape-apron-ownership`) the edge's middle and its ends drawn
                    // in by a step (clear of a sharp corner's own walk) against drawn paving
                    let pull = step_m.min(0.25 * (c[0] - a[0]).hypot(c[1] - a[1]));
                    let along = {
                        let l = (c[0] - a[0]).hypot(c[1] - a[1]).max(1e-9);
                        [(c[0] - a[0]) / l, (c[1] - a[1]) / l]
                    };
                    let hit = point_on_other_paving(pa, skip_block, skip_ext)
                        || point_on_other_paving(pc, skip_block, skip_ext)
                        || point_on_other_paving(pm, skip_block, skip_ext)
                        || on_drawn_paving(pm)
                        || on_drawn_paving([pa[0] + along[0] * pull, pa[1] + along[1] * pull])
                        || on_drawn_paving([pc[0] - along[0] * pull, pc[1] - along[1] * pull])
                        || self.on_other_carriageway(pa[0], pa[1], usize::MAX)
                        || self.on_other_carriageway(pc[0], pc[1], usize::MAX)
                        || self.on_other_carriageway(pm[0], pm[1], usize::MAX)
                        || self.cut_floor(pm[0], pm[1]).is_some()
                        || (bldg_d.is_none()
                            && (self.buildings.contains(pa[0], pa[1])
                                || self.buildings.contains(pc[0], pc[1])
                                || self.buildings.contains(pm[0], pm[1])));
                    if hit {
                        max_clear = (d - step_m).max(0.0);
                        break;
                    }
                }
                // Classify back-of-sidewalk edge cleanly:
                // - Building-adjacent -> flush `UrbanFrontage` apron (`urban = true`)
                // - Uphill park/hillside slope (`rise_near > 0.03`) -> concrete retaining wall + coping cap (`uphill = true`)
                // - Downhill or empty urban lot / park / hillside -> grounded concrete mow-strip coping cap
                //   + continuous vertical concrete retaining wall (`reach = -1.0`), eliminating both
                //   floating sidewalk slabs AND giant flat bare-grey mud ramps across parks & lots!
                let (active, urban, uphill, reach) = if let Some(d) = bldg_d {
                    let r = (d + step_m * 2.0).min(frontage_limit).min(max_clear);
                    if r >= step_m {
                        (true, true, false, r)
                    } else if rise_near > 0.03 {
                        (true, false, true, -1.0)
                    } else if drop_near > 0.02 {
                        (true, false, false, -1.0)
                    } else {
                        (false, false, false, 0.0)
                    }
                } else if rise_near > 0.03 || rise_bank >= curb_h {
                    (true, false, true, -1.0)
                } else if drop_near > 0.02 || inward {
                    // (`--streetscape-verge-banks`) ground falling away behind the walk, no
                    // further than a bank may fall, with room for the bank at the verge
                    // grade: an earth bank down to it, as the default builder's `bank`; else
                    // the coping cap and wall
                    let bank = self.o.graded_bank_reach(drop_near + self.o.verge_undercut).max(step_m);
                    if crate::options::streetscape_verge_banks() && drop_near > 0.02 && drop_near <= verge_max_drop && max_clear >= bank {
                        (true, false, false, bank)
                    } else {
                        (true, false, false, -1.0)
                    }
                } else {
                    (false, false, false, 0.0)
                };
                edges[i] = EdgeInfo { active, urban, uphill, out_n, reach, max_clear };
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
                    edges[i].uphill = false;
                    edges[i].reach = avg_r.min(edges[i].max_clear).max(0.4);
                } else if edges[i].active && edges[i].urban && !raw_urban[prev] && !raw_urban[next] && edges[i].reach > 4.2 {
                    edges[i].urban = false;
                    edges[i].reach = -1.0;
                }
            }
            // Smooth frontage reach along consecutive same-mode edges (2 passes) so
            // outer lines flow smoothly without sawtooth steps.
            for _ in 0..2 {
                let prev_r: Vec<f64> = edges.iter().map(|e| e.reach).collect();
                for i in 0..n {
                    if !edges[i].active || edges[i].reach < 0.0 {
                        continue;
                    }
                    let mut acc = prev_r[i] * 2.0;
                    let mut w = 2.0;
                    let prev = (i + n - 1) % n;
                    let next = (i + 1) % n;
                    if edges[prev].active && edges[prev].urban == edges[i].urban && prev_r[prev] >= 0.0 {
                        acc += prev_r[prev];
                        w += 1.0;
                    }
                    if edges[next].active && edges[next].urban == edges[i].urban && prev_r[next] >= 0.0 {
                        acc += prev_r[next];
                        w += 1.0;
                    }
                    edges[i].reach = (acc / w).min(edges[i].max_clear).max(step_m);
                }
            }
            // Emit continuous mitered frontage aprons, grounded concrete mow-strip coping caps +
            // retaining walls (both uphill and downhill) on empty lots/parks/hillsides, and flush
            // corner bevel triangles + vertical cheek/return closure on every exposed apron side!
            let mut urban_outs: Vec<Option<(P2, P2, f64, f64, f64, f64)>> = vec![None; n];
            for i in 0..n {
                let ei = edges[i];
                if !ei.active {
                    continue;
                }
                let a = ring[i];
                let b = ring[(i + 1) % n];
                let ya = walk_y(a);
                let yb = walk_y(b);
                if ei.reach < 0.0 {
                    let ga = self.drawn_open_ground(a[0] + ei.out_n[0] * probe_m, a[1] + ei.out_n[1] * probe_m);
                    let gb = self.drawn_open_ground(b[0] + ei.out_n[0] * probe_m, b[1] + ei.out_n[1] * probe_m);
                    let cap_w = curb_w.min(ei.max_clear);
                    let a_cap = [a[0] + ei.out_n[0] * cap_w, a[1] + ei.out_n[1] * cap_w];
                    let b_cap = [b[0] + ei.out_n[0] * cap_w, b[1] + ei.out_n[1] * cap_w];
                    if ei.uphill {
                        // Uphill park/hillside concrete retaining curb wall (~0.45..0.90 m,
                        // derived from `curb_h`) + concrete coping cap (`flags: 0`, neutral
                        // concrete) matching real SF park/hillside edge construction (Alamo Square).
                        let bank_d = (self.o.frontage_reach * 0.65).clamp(2.0, 4.0);
                        let bank_y = |p: P2, g_near: f64| -> f64 {
                            let q = [p[0] + ei.out_n[0] * bank_d, p[1] + ei.out_n[1] * bank_d];
                            let nat = self.terrain.grid.ground(q[0], q[1]) + self.terrain.carpet_lift;
                            self.drawn_open_ground(q[0], q[1]).max(nat).max(g_near)
                        };
                        let wall_h_min = curb_h * 3.0;
                        let wall_h_max = (curb_h * 6.0).max(verge_max_drop);
                        let crest_y = |p: P2, y_w: f64, g_near: f64| -> f64 {
                            let rise = (bank_y(p, g_near) - y_w).max(g_near - y_w).max(0.0);
                            let h = if rise >= curb_h {
                                (curb_h + rise * 0.55).clamp(wall_h_min, wall_h_max)
                            } else {
                                (g_near - y_w).max(curb_h)
                            };
                            (y_w + h).max(g_near + curb_h * 0.5)
                        };
                        let top_a = crest_y(a, ya, ga);
                        let top_b = crest_y(b, yb, gb);
                        let up_cap_w = (curb_w * 1.5).min(ei.max_clear);
                        let a_up = [a[0] + ei.out_n[0] * up_cap_w, a[1] + ei.out_n[1] * up_cap_w];
                        let b_up = [b[0] + ei.out_n[0] * up_cap_w, b[1] + ei.out_n[1] * up_cap_w];
                        emit_retaining_wall(
                            mesh,
                            a,
                            top_a,
                            ya - embed_m,
                            b,
                            top_b,
                            yb - embed_m,
                            [-ei.out_n[0], 0.0, -ei.out_n[1]],
                        );
                        if up_cap_w >= 0.05 {
                            emit_curb_coping_cap(mesh, a, b, a_up, b_up, top_a, top_b);
                            // Close outer back face of the coping cap solidly below terrain so
                            // sloped park lawns meet the concrete retaining curb with 0 air gap.
                            let back_a = (ga - embed_m).min(ya - embed_m);
                            let back_b = (gb - embed_m).min(yb - embed_m);
                            emit_retaining_wall(
                                mesh,
                                a_up,
                                top_a,
                                back_a,
                                b_up,
                                top_b,
                                back_b,
                                [ei.out_n[0], 0.0, ei.out_n[1]],
                            );
                            // Close end cheeks cleanly where an uphill retaining wall terminates.
                            let prev = (i + n - 1) % n;
                            let next = (i + 1) % n;
                            if !(edges[prev].active && edges[prev].uphill) {
                                let ed = [a[0] - b[0], a[1] - b[1]];
                                let el = ed[0].hypot(ed[1]).max(1e-6);
                                emit_retaining_wall(
                                    mesh,
                                    a,
                                    top_a,
                                    back_a,
                                    a_up,
                                    top_a,
                                    back_a,
                                    [ed[0] / el, 0.0, ed[1] / el],
                                );
                            }
                            if !(edges[next].active && edges[next].uphill) {
                                let ed = [b[0] - a[0], b[1] - a[1]];
                                let el = ed[0].hypot(ed[1]).max(1e-6);
                                emit_retaining_wall(
                                    mesh,
                                    b,
                                    top_b,
                                    back_b,
                                    b_up,
                                    top_b,
                                    back_b,
                                    [ed[0] / el, 0.0, ed[1] / el],
                                );
                            }
                        }
                    } else {
                        // Downhill / level empty urban parcel or park back-of-sidewalk:
                        // crisp concrete mow-strip coping cap welded flush to `[a, b]` + vertical
                        // concrete retaining wall embedded solidly below `drawn_open_ground`.
                        let fa = (ga - embed_m).min(ya - curb_h);
                        let fb = (gb - embed_m).min(yb - curb_h);
                        if cap_w >= 0.05 {
                            emit_curb_coping_cap(mesh, a, b, a_cap, b_cap, ya, yb);
                            emit_retaining_wall(
                                mesh,
                                a_cap,
                                ya,
                                fa,
                                b_cap,
                                yb,
                                fb,
                                [ei.out_n[0], 0.0, ei.out_n[1]],
                            );
                        } else {
                            emit_retaining_wall(
                                mesh,
                                a,
                                ya,
                                fa,
                                b,
                                yb,
                                fb,
                                [ei.out_n[0], 0.0, ei.out_n[1]],
                            );
                        }
                    }
                    continue;
                }
                if ei.reach < step_m {
                    continue;
                }
                let prev = (i + n - 1) % n;
                let next = (i + 1) % n;

                let miter_vertex = |v: P2, n0: P2, r0: f64, e_adj: EdgeInfo| -> P2 {
                    if e_adj.active && e_adj.urban == ei.urban && e_adj.reach >= step_m {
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
                push_mitered_quad(mesh, &mut verge_groups, a, b, a_out, b_out, ei.out_n, ya, yb, ei.urban);
                if ei.urban {
                    let ya_f = (self.edge_ground(a_out[0], a_out[1]) + 0.024).max(ya - 0.015);
                    let yb_f = (self.edge_ground(b_out[0], b_out[1]) + 0.024).max(yb - 0.015);
                    urban_outs[i] = Some((a_out, b_out, ya, yb, ya_f, yb_f));
                    // Seal outer edge `[a_out, b_out]` if it extends past a building corner into open lot.
                    close_apron_exposed_edge(mesh, a_out, ya_f, b_out, yb_f, ei.out_n);
                }
            }
            // Close convex/chamfered urban building corners where adjacent frontage aprons met at
            // a sharp angle without sharing an outer miter vertex, AND emit vertical concrete
            // cheek/return walls on EVERY open side edge where an `UrbanFrontage` apron terminates
            // beside an empty parcel or park (eliminates the wedge-building dark sinkhole in
            // `market_vanness.png` and citywide!).
            for i in 0..n {
                let prev = (i + n - 1) % n;
                let next = (i + 1) % n;
                let v = ring[i];
                let v_next = ring[next];
                if let Some((a_out, b_out, ya, yb, ya_f, yb_f)) = urban_outs[i] {
                    // Leading side cheek `[v -> a_out]` when `prev` is NOT an `UrbanFrontage` apron.
                    if urban_outs[prev].is_none() {
                        let e_dir = [v[0] - v_next[0], v[1] - v_next[1]];
                        let el = e_dir[0].hypot(e_dir[1]).max(1e-6);
                        let cheek_n = [e_dir[0] / el, e_dir[1] / el];
                        close_apron_exposed_edge(mesh, v, ya, a_out, ya_f, cheek_n);
                    }
                    // Trailing side cheek `[v_next -> b_out]` when `next` is NOT an `UrbanFrontage` apron.
                    if urban_outs[next].is_none() {
                        let e_dir = [v_next[0] - v[0], v_next[1] - v[1]];
                        let el = e_dir[0].hypot(e_dir[1]).max(1e-6);
                        let cheek_n = [e_dir[0] / el, e_dir[1] / el];
                        close_apron_exposed_edge(mesh, v_next, yb, b_out, yb_f, cheek_n);
                    }
                }
                let (Some((_, p_end, _, _, _, yp_f)), Some((c_start, _, yv, _, yc_f, _))) = (urban_outs[prev], urban_outs[i]) else {
                    continue;
                };
                if (p_end[0] - c_start[0]).hypot(p_end[1] - c_start[1]) < 0.05 {
                    continue;
                }
                let mid_out = [0.5 * (p_end[0] + c_start[0]), 0.5 * (p_end[1] + c_start[1])];
                if point_on_other_paving(mid_out, skip_block, skip_ext)
                    || self.on_other_carriageway(mid_out[0], mid_out[1], usize::MAX)
                {
                    continue;
                }
                let p0 = [v[0], yv, v[1]];
                let p1 = [p_end[0], yp_f, p_end[1]];
                let p2 = [c_start[0], yc_f, c_start[1]];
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
                let clipped = clip_quad_to_tile_rect(&tri, x0, x1, z0, z1);
                if clipped.len() >= 3 {
                    let apron_paving = if self.real_paving_for_tile(key) {
                        resolve_urban_frontage_paving(sw, v, seed as u64)
                    } else {
                        None
                    };
                    let base = mesh.positions.len() as u32;
                    for pt in &clipped {
                        let mut sem = VertexSemantics {
                            surface_kind: SurfaceKind::Sidewalk as u8,
                            material_id: SurfaceKind::Sidewalk as u8,
                            lane_id: 0,
                            uv: [pt[0] as f32, pt[2] as f32],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: 2.6,
                            wear_seed: seed,
                            flags: sem_flags::NO_PARK_ZONE,
                        };
                        if let Some(rp) = apron_paving {
                            apply_to_semantics(&mut sem, SurfaceKind::Sidewalk, rp);
                        }
                        let v_rgba = real_paving_vertex_rgba(mat, sem, walk_rgb);
                        mesh.positions.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
                        mesh.normals.push(nrm);
                        mesh.colors.push(v_rgba);
                        mesh.kerb.push(2.6);
                        mesh.semantics.push(sem);
                    }
                    for k in 1..(clipped.len() - 1) {
                        mesh.indices.extend_from_slice(&[base, base + k as u32, base + (k + 1) as u32]);
                        mesh.layers.push(Layer::Sidewalk);
                    }
                    // Seal exposed outer chord `[p_end -> c_start]` of the corner bevel if outside buildings.
                    let out_avg = [
                        0.5 * (edges[prev].out_n[0] + edges[i].out_n[0]),
                        0.5 * (edges[prev].out_n[1] + edges[i].out_n[1]),
                    ];
                    let ol = out_avg[0].hypot(out_avg[1]);
                    let chord_n = if ol > 1e-4 { [out_avg[0] / ol, out_avg[1] / ol] } else { edges[i].out_n };
                    close_apron_exposed_edge(mesh, p_end, yp_f, c_start, yc_f, chord_n);
                }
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
            let is_top_cap = want_n[1].abs() > 0.5;
            let (dx_q, dz_q) = (q[1][0] - q[0][0], q[1][2] - q[0][2]);
            let hlen_q = dx_q.hypot(dz_q).max(1e-6);
            let (tx_q, tz_q) = (dx_q / hlen_q, dz_q / hlen_q);
            let y0_top = q[0][1].max(q[3][1]);
            let y1_top = q[1][1].max(q[2][1]);
            for pt in &clipped {
                let (uv, depth) = if is_top_cap {
                    ([pt[0] as f32, pt[2] as f32], 0.0_f32)
                } else {
                    let u_along = pt[0] * tx_q + pt[2] * tz_q;
                    let t_seg = (((pt[0] - q[0][0]) * tx_q + (pt[2] - q[0][2]) * tz_q) / hlen_q).clamp(0.0, 1.0);
                    let top_y = y0_top + (y1_top - y0_top) * t_seg;
                    ([u_along as f32, pt[1] as f32], (top_y - pt[1]).max(0.0) as f32)
                };
                let sem = VertexSemantics {
                    surface_kind: SurfaceKind::RetainingWall as u8,
                    material_id: SurfaceKind::RetainingWall as u8,
                    lane_id: 0,
                    uv,
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: depth,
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

                let has_uphill_cut_wall = sw.heights.retaining_walls.iter().any(|rw| {
                    let top_y = 0.5 * (rw.a_top[1] + rw.b_top[1]);
                    if top_y <= ym + curb_h * 1.2 {
                        return false;
                    }
                    let ra = [rw.a_bot[0], rw.a_bot[2]];
                    let rb = [rw.b_bot[0], rw.b_bot[2]];
                    eo_streetscape::geom2d::project_point_to_segment(mid, ra, rb).2 <= 0.60
                });
                let (mode, reach) = if has_uphill_cut_wall {
                    // An uphill cut retaining wall from `heights.retaining_walls` already holds back
                    // the hillside behind this walk edge — never replace it with a downward verge!
                    (EdgeMode::None, 0.0)
                } else if let Some(d) = bldg_d {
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
                } else if self.real_paving_for_tile(key) {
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
                    if self.switchbacks_active() && (ga - ya).max(gb - yb) > curb_h * 0.5 {
                        let cap_d = 0.28;
                        let a_cap = [a[0] + ei.out_n[0] * cap_d, a[1] + ei.out_n[1] * cap_d];
                        let b_cap = [b[0] + ei.out_n[0] * cap_d, b[1] + ei.out_n[1] * cap_d];
                        let ga_top = ga.max(self.drawn_open_ground(a_cap[0], a_cap[1])) + 0.08;
                        let gb_top = gb.max(self.drawn_open_ground(b_cap[0], b_cap[1])) + 0.08;
                        emit_retaining_quad(
                            mesh,
                            [[a[0], ya - embed_m, a[1]], [b[0], yb - embed_m, b[1]], [b[0], gb_top, b[1]], [a[0], ga_top, a[1]]],
                            [-ei.out_n[0], 0.0, -ei.out_n[1]],
                        );
                        emit_retaining_quad(
                            mesh,
                            [[a[0], ga_top, a[1]], [b[0], gb_top, b[1]], [b_cap[0], gb_top, b_cap[1]], [a_cap[0], ga_top, a_cap[1]]],
                            [0.0, 1.0, 0.0],
                        );
                        emit_retaining_quad(
                            mesh,
                            [[a_cap[0], ga_top, a_cap[1]], [b_cap[0], gb_top, b_cap[1]], [b_cap[0], gb_top - 0.18, b_cap[1]], [a_cap[0], ga_top - 0.18, a_cap[1]]],
                            [ei.out_n[0], 0.0, ei.out_n[1]],
                        );
                    } else {
                        emit_retaining_quad(
                            mesh,
                            [[a[0], ya - embed_m, a[1]], [b[0], yb - embed_m, b[1]], [b[0], gb, b[1]], [a[0], ga, a[1]]],
                            [-ei.out_n[0], 0.0, -ei.out_n[1]],
                        );
                    }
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

                    // Seal exposed vertical side cheeks where prev/next is a retaining drop
                    // (NOT a flush-stitched `EdgeMode::None` inter-sidewalk plaza, where
                    // `ground_overlay` already stitches flush to the apron edge!).
                    let close_blended_cheek = |mesh: &mut TileMesh, c0: P2, cy0: f64, c1: P2, cy1: f64, cn: P2| {
                        if (c1[0] - c0[0]).hypot(c1[1] - c0[1]) < 0.04 {
                            return;
                        }
                        let cm = [0.5 * (c0[0] + c1[0]) + cn[0] * (probe_m * 0.5), 0.5 * (c0[1] + c1[1]) + cn[1] * (probe_m * 0.5)];
                        if self.buildings.contains(cm[0], cm[1]) || point_on_road(cm) {
                            return;
                        }
                        let g0 = self.drawn_open_ground(c0[0] + cn[0] * (probe_m * 0.5), c0[1] + cn[1] * (probe_m * 0.5));
                        let g1 = self.drawn_open_ground(c1[0] + cn[0] * (probe_m * 0.5), c1[1] + cn[1] * (probe_m * 0.5));
                        if (cy0 - g0).max(cy1 - g1) <= 0.025 {
                            return;
                        }
                        let f0 = (g0 - embed_m).min(cy0 - curb_h);
                        let f1 = (g1 - embed_m).min(cy1 - curb_h);
                        emit_retaining_quad(
                            mesh,
                            [[c0[0], cy0, c0[1]], [c1[0], cy1, c1[1]], [c1[0], f1, c1[1]], [c0[0], f0, c0[1]]],
                            [cn[0], 0.0, cn[1]],
                        );
                    };
                    if matches!(edges[prev].mode, EdgeMode::RetainingDown | EdgeMode::GradedApron) {
                        let e_dir = [a[0] - b[0], a[1] - b[1]];
                        let el = e_dir[0].hypot(e_dir[1]).max(1e-6);
                        close_blended_cheek(mesh, a, ya, a_out, ya_f, [e_dir[0] / el, e_dir[1] / el]);
                    }
                    if matches!(edges[next].mode, EdgeMode::RetainingDown | EdgeMode::GradedApron) {
                        let e_dir = [b[0] - a[0], b[1] - a[1]];
                        let el = e_dir[0].hypot(e_dir[1]).max(1e-6);
                        close_blended_cheek(mesh, b, yb, b_out, yb_f, [e_dir[0] / el, e_dir[1] / el]);
                    }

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
                    let ya = sampler.sample_street_datum(a[0], a[1]) + sw.heights.road_lift_m;
                    let yb = sampler.sample_street_datum(b[0], b[1]) + sw.heights.road_lift_m;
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
                    let ya = sampler.sample_street_datum(a[0], a[1]) + sw.heights.road_lift_m;
                    let yb = sampler.sample_street_datum(b[0], b[1]) + sw.heights.road_lift_m;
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
                                let raw_y = sampler.sample_street_datum(p2[0], p2[1]) + sw.heights.road_lift_m + y_off;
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
                                let gx = (sampler.sample_street_datum(p3[0] + h, p3[2])
                                    - sampler.sample_street_datum(p3[0] - h, p3[2]))
                                    / (2.0 * h);
                                let gz = (sampler.sample_street_datum(p3[0], p3[2] + h)
                                    - sampler.sample_street_datum(p3[0], p3[2] - h))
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

    /// Self-contained tile-local hillside verge tuck guard on a native `eo-streetscape`
    /// tile mesh. Native `eo-streetscape` paved walkable triangles are already overlap-free
    /// and cross-tile vertex-welded (`0.000 mm` seam step), so paved anti-fight triangle drops
    /// (`run_local_paved_antifight` / `drop_tri_isolated`) MUST NOT run on them — only hillside
    /// `Layer::Verge` skirts are tucked strictly underneath overlapping paving.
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
            if self.switchbacks_active() && !mesh.semantics.is_empty() {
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
        let rb = sf_rulebook();
        let use_real_paving = self.real_paving_for_tile(key);
        let overlay = if use_real_paving {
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

        // Phase II cook from authoritative Phase I `CityStreetTopology`:
        // adjacent 128 m tiles inherit mathematically identical frozen cluster centers,
        // tile-invariant `corridor.id`/`lane.id`, `corridor_enclosed_sides`, and `LevelSeam` welds!
        // Switchback/stairway tiles (`--switchback-streets` / localized `--real-switchbacks`) and
        // `--surveyed-frontages` fall through to `build_streetscape_tile_local`.
        let use_switchback_local = (!self.o.streetscape && self.o.real_switchbacks)
            || (self.o.switchback_streets && {
                let (has_sb, has_steps, _) = self.switchback_tile_flags(key);
                has_sb || has_steps
            });
        if !use_switchback_local && !self.o.surveyed_frontages {
            if let Some((topo, source)) = self.streetscape_topology() {
                let has_corr = topo
                    .tile_corridors
                    .get(&key)
                    .is_some_and(|v| !v.is_empty());
                let has_cl = topo
                    .tile_clusters
                    .get(&key)
                    .is_some_and(|v| !v.is_empty());
                let has_lot = if !has_corr && !has_cl {
                    let x0 = key.0 as f64 * STREET_TILE_M;
                    let z0 = key.1 as f64 * STREET_TILE_M;
                    let (x1, z1) = (x0 + STREET_TILE_M, z0 + STREET_TILE_M);
                    source.lots.iter().any(|lot| {
                        if lot.polygon.len() < 3 {
                            return false;
                        }
                        let (mn, mx) = eo_streetscape::geom2d::bbox(&lot.polygon);
                        mx[0] >= x0 && mn[0] <= x1 && mx[1] >= z0 && mn[1] <= z1
                    })
                } else {
                    false
                };
                if !has_corr && !has_cl && !has_lot {
                    return self.build_streetscape_tile_local(key, rb, overlay);
                }
                let sampler = StreetWorldSampler::for_tile(self, key);
                let opts = StreetscapeBuildOptions {
                    paving_overlay: overlay,
                    real_paving: use_real_paving,
                    surveyed_frontages: self.o.surveyed_frontages,
                    switchback_streets: false,
                    auto_merge_gaps: self.o.auto_merge_gaps,
                    procedural_signs: self.o.procedural_signs,
                };
                // A tile that does not solve draws no street at all: say why (the solve is
                // cached per tile, so this prints once a tile).
                return StreetscapeWorld::build_tile_from_topology(
                    &topo, &source, key, rb, &sampler, opts,
                )
                .map_err(|e| eprintln!("streetscape: tile {key:?} did not solve: {e:#}"))
                .ok();
            }
        }

        self.build_streetscape_tile_local(key, rb, overlay)
    }

    /// When tile `key` itself has zero street corridors (`stm.indices.is_empty()`) yet a
    /// surveyed surface parking lot (e.g. Rincon / Pier 30–32 `w831444005` crossing `z = -1024`
    /// from `(22,-8)` into `(22,-9)`) extends across the tile border into `key`, extract the
    /// exact solved lot shapes from the adjacent corridor-bearing neighbor tile and clip/mesh
    /// them to `key` at the exact `eo-streetscape` `sample_ground + road_lift_m` datum.
    fn borrow_border_lot_mesh_from_neighbor(&self, key: (i32, i32)) -> Option<StreetscapeTileMesh> {
        let (topo, source) = self.streetscape_topology()?;
        let x0 = key.0 as f64 * STREET_TILE_M;
        let z0 = key.1 as f64 * STREET_TILE_M;
        let (x1, z1) = (x0 + STREET_TILE_M, z0 + STREET_TILE_M);
        let overlaps_lot = source.lots.iter().any(|lot| {
            if lot.polygon.len() < 3 {
                return false;
            }
            let (mn, mx) = eo_streetscape::geom2d::bbox(&lot.polygon);
            mx[0] >= x0 && mn[0] <= x1 && mx[1] >= z0 && mn[1] <= z1
        });
        if !overlaps_lot {
            return None;
        }
        let sampler = StreetWorldSampler::for_tile(self, key);
        let lot_mat_id = eo_streetscape::paving_material::pack_material_id(
            PavingMaterial::AsphaltWorn,
            CurbMaterial::ConcreteCurb,
        );
        let lot_rgba = crate::mesh::rgba([88, 92, 98]);
        let mut out = StreetscapeTileMesh {
            key,
            positions: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
            indices: Vec::new(),
            surface_kinds: Vec::new(),
            semantics: Vec::new(),
        };
        let mut seen_lot_ids: HashSet<u64> = HashSet::new();
        for nb in [
            (key.0, key.1 + 1),
            (key.0, key.1 - 1),
            (key.0 + 1, key.1),
            (key.0 - 1, key.1),
        ] {
            let nb_has_corr = topo.tile_corridors.get(&nb).is_some_and(|v| !v.is_empty());
            if !nb_has_corr {
                continue;
            }
            let Some(sw_nb) = self.build_streetscape_tile(nb) else { continue };
            let road_lift = sw_nb.heights.road_lift_m;
            for lot in &sw_nb.access.parking_lots {
                if !seen_lot_ids.insert(lot.id) {
                    continue;
                }
                let (mn, mx) = eo_streetscape::geom2d::bbox(&lot.polygon);
                if mx[0] < x0 || mn[0] > x1 || mx[1] < z0 || mn[1] > z1 {
                    continue;
                }
                let seed = (lot.id & 0xFFFF_FFFF) as u32;
                let fallback_shape;
                let shapes: &[(Vec<P2>, Vec<Vec<P2>>)] = if !lot.clipped_shapes.is_empty() {
                    &lot.clipped_shapes
                } else {
                    fallback_shape = [(lot.polygon.clone(), Vec::new())];
                    &fallback_shape
                };
                // Mirror `eo-streetscape/src/mesh.rs` (`clip_poly_per_tile` + `subdivide_ring_edges(8.0)` +
                // `triangulate_polygon`) so the shared edge along the tile border splits at bit-identical
                // stations on both tiles (`0.00 mm` seam step across `RinconI80 z = -1024.0`).
                let clip_poly_2d = |ring: &[P2]| -> Vec<P2> {
                    let clip_hp = |poly: &[P2], eval: &dyn Fn(P2) -> f64| -> Vec<P2> {
                        if poly.len() < 3 {
                            return Vec::new();
                        }
                        let mut res = Vec::with_capacity(poly.len() + 2);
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
                                    res.push([prev[0] + (cur[0] - prev[0]) * t, prev[1] + (cur[1] - prev[1]) * t]);
                                }
                                res.push(cur);
                            } else if in_p {
                                let denom = dp - dc;
                                let t = if denom.abs() > 1e-12 { (dp / denom).clamp(0.0, 1.0) } else { 0.5 };
                                res.push([prev[0] + (cur[0] - prev[0]) * t, prev[1] + (cur[1] - prev[1]) * t]);
                            }
                            prev = cur;
                            dp = dc;
                        }
                        res
                    };
                    let p = clip_hp(ring, &|v| v[0] - x0);
                    let p = clip_hp(&p, &|v| x1 - v[0]);
                    let p = clip_hp(&p, &|v| v[1] - z0);
                    clip_hp(&p, &|v| z1 - v[1])
                };
                let subdiv_ring = |ring: &[P2], max_step: f64| -> Vec<P2> {
                    let mut dense = Vec::with_capacity(ring.len() * 2);
                    for i in 0..ring.len() {
                        let p0 = ring[i];
                        let p1 = ring[(i + 1) % ring.len()];
                        dense.push(p0);
                        let d = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
                        if d > max_step {
                            let n_sub = (d / max_step).ceil() as usize;
                            for k in 1..n_sub {
                                let t = k as f64 / n_sub as f64;
                                dense.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
                            }
                        }
                    }
                    dense
                };
                for (outer, holes) in shapes {
                    let po = clip_poly_2d(outer);
                    if po.len() < 3 {
                        continue;
                    }
                    let d_po = subdiv_ring(&po, 8.0);
                    let mut pts: Vec<[f64; 2]> = d_po;
                    let mut hole_starts: Vec<usize> = Vec::with_capacity(holes.len());
                    for h in holes {
                        let ch = clip_poly_2d(h);
                        if ch.len() >= 3 {
                            hole_starts.push(pts.len());
                            pts.extend(subdiv_ring(&ch, 8.0));
                        }
                    }
                    let mut ear = earcut::Earcut::<f64>::new();
                    let mut idx: Vec<usize> = Vec::new();
                    ear.earcut(pts.iter().copied(), &hole_starts, &mut idx);
                    if idx.is_empty() {
                        continue;
                    }
                    let base = out.positions.len() as u32;
                    for p in &pts {
                        let y = sampler.sample_street_datum(p[0], p[1]) + road_lift;
                        out.positions.push([p[0] as f32, y as f32, p[1] as f32]);
                        out.normals.push([0.0, 1.0, 0.0]);
                        out.colors.push(lot_rgba);
                        out.semantics.push(VertexSemantics {
                            surface_kind: SurfaceKind::ParkingLot as u8,
                            material_id: lot_mat_id,
                            lane_id: 0,
                            uv: [p[0] as f32, p[1] as f32],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: -1.0,
                            wear_seed: seed,
                            flags: 0,
                        });
                    }
                    for tri in idx.chunks_exact(3) {
                        let (a, b, c) = (pts[tri[0]], pts[tri[1]], pts[tri[2]]);
                        // Enforce +Y upward winding in right-handed XZ (`(b-a) x (c-a)` has `y > 0`
                        // iff `(b.z - a.z)*(c.x - a.x) - (b.x - a.x)*(c.z - a.z) > 0`).
                        let ny = (b[1] - a[1]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[1] - a[1]);
                        if ny.abs() < 1e-8 {
                            continue;
                        }
                        if ny > 0.0 {
                            out.indices.extend_from_slice(&[
                                base + tri[0] as u32,
                                base + tri[1] as u32,
                                base + tri[2] as u32,
                            ]);
                        } else {
                            out.indices.extend_from_slice(&[
                                base + tri[0] as u32,
                                base + tri[2] as u32,
                                base + tri[1] as u32,
                            ]);
                        }
                        out.surface_kinds.push(SurfaceKind::ParkingLot);
                    }
                }
            }
        }
        (!out.indices.is_empty()).then_some(out)
    }

    /// Fallback tile-local builder used only when a unit test constructs a synthetic `StreetWorld`
    /// without a Phase I `CityStreetTopology`, or for `--switchback-streets` tiles requiring
    /// chain-wide `prepare_switchback_source` geometry.
    fn build_streetscape_tile_local(
        &self,
        key: (i32, i32),
        rb: &eo_data::standards::Rulebook,
        overlay: Option<&eo_streetscape::paving_material::PavingOverlay>,
    ) -> Option<StreetscapeWorld> {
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
            sw.stairway = self.switchbacks_active() && seg.highway == "steps";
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
        // Canonical sorted way-ID order so even fallback tile-local builds never drift by scan order.
        net.ways.sort_by(|a, b| a.id.cmp(&b.id));
        // Ultra-fast O(N) zero-copy pre-check: on 99.9% of city tiles this returns `None`
        // in ~0.02 ms with ZERO building extraction, ZERO cloning, and ZERO i_overlay work!
        let sb_active = self.switchbacks_active();
        let mut sb_aabb = if sb_active {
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
        let has_stairway = sb_active && net.ways.iter().any(|w| w.stairway);
        let opts = StreetscapeBuildOptions {
            paving_overlay: overlay,
            real_paving: self.real_paving_for_tile(key),
            surveyed_frontages: self.o.surveyed_frontages,
            switchback_streets: sb_aabb.is_some() || has_stairway,
            auto_merge_gaps: self.o.auto_merge_gaps,
            procedural_signs: self.o.procedural_signs,
        };
        StreetscapeWorld::build_with_build_options(&net, rb, &sampler, opts).ok()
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
        sw: &StreetscapeWorld,
        stm: &StreetscapeTileMesh,
        lod: StreetscapeLod,
        grade: &GradeSeparatedFootprint,
    ) -> TileMesh {
        let mat = crate::material::StreetMaterial::get();
        let asphalt_rgba = crate::mesh::rgba(mat.tint("arterial"));
        let gutter_rgba = crate::mesh::rgba(mat.tint("gutterPan"));
        let curb_face_rgba = crate::mesh::rgba(mat.tint("curbFace"));
        let curb_top_rgba = crate::mesh::rgba(mat.tint("curbTop"));
        // Calibrated warm-neutral SF broom concrete and promenade concrete albedos so
        // Embarcadero promenades and sunny sidewalks never blow out overly pale (`#eceeef`).
        let walk_rgba = crate::mesh::rgba([206, 204, 199]);
        let plaza_rgba = crate::mesh::rgba([194, 191, 186]);
        let red_curb_rgba = crate::mesh::rgba([178, 44, 38]);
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
        // Authentic SFMTA mineral-green bikeway tone (sRGB-encoded per `bikeway::srgb_bytes`
        // when `bike_dims` is present, avoiding double-gamma darkening from `albedo_bytes`).
        let bike_rgba = self
            .bike_dims
            .as_ref()
            .filter(|_| self.o.bikeways)
            .map(|d| crate::mesh::rgba(crate::bikeway::srgb_bytes(d.green)))
            .unwrap_or_else(|| crate::mesh::rgba([86, 152, 102]));

        // Grade-separated decks (`level_id != 0`: bridges, viaducts, freeway ramps, tunnels)
        // stay in the Phase I topology, the `StreetContract` and the `eo-structures` handoff,
        // but are not ground street surface: `eo-structures` draws them (`--structures`) and
        // the default builder never paves them (`plan::prepare` skips `separated` segments).
        // Keep only ground triangles and global paved approaches (`RinconI80` border-symmetric),
        // dropping both floating elevated decks and orphaned embankment curb stubs (`bayshore_hairball` Pin ④).
        let n_tris = stm.indices.len() / 3;
        let mut kept_tris: Vec<usize> = Vec::with_capacity(n_tris);
        let mut dropped_grade = 0usize;
        for t in 0..n_tris {
            let tri = [stm.indices[3 * t] as usize, stm.indices[3 * t + 1] as usize, stm.indices[3 * t + 2] as usize];
            let p = tri.map(|vi| stm.positions[vi]);
            let sk = stm.surface_kinds[t];
            let flagged = tri.iter().any(|&vi| stm.semantics[vi].flags & GRADE_SEPARATED_FLAGS != 0);
            if !grade.keeps(p, sk, flagged, |x, z| self.carpet_y(x, z)) {
                dropped_grade += 1;
                continue;
            }
            kept_tris.push(t);
        }

        // If any grade-separated triangle was dropped in this tile, prune remaining disjoint
        // curb/wall stubs that stand isolated > 1.2 m from every kept carriageway/sidewalk/ramp
        // AND outside every global ground-level corridor (`bayshore_hairball` Pin ④).
        if dropped_grade > 0 && !kept_tris.is_empty() {
            let mut paved_grid: HashMap<(i32, i32), Vec<P2>> = HashMap::new();
            for &t in &kept_tris {
                let sk = stm.surface_kinds[t];
                if !matches!(
                    sk,
                    SurfaceKind::Asphalt
                        | SurfaceKind::Gutter
                        | SurfaceKind::JunctionPad
                        | SurfaceKind::BikeLane
                        | SurfaceKind::Sidewalk
                        | SurfaceKind::DrivewayApron
                        | SurfaceKind::CurbRamp
                        | SurfaceKind::Median
                        | SurfaceKind::Plaza
                ) {
                    continue;
                }
                let tri = [stm.indices[3 * t] as usize, stm.indices[3 * t + 1] as usize, stm.indices[3 * t + 2] as usize];
                for vi in tri {
                    let v = stm.positions[vi];
                    let pt = [v[0] as f64, v[2] as f64];
                    let cell = ((pt[0] / 2.0).floor() as i32, (pt[1] / 2.0).floor() as i32);
                    paved_grid.entry(cell).or_default().push(pt);
                }
            }
            let near_kept_paved = |c: P2| -> bool {
                let cx = (c[0] / 2.0).floor() as i32;
                let cz = (c[1] / 2.0).floor() as i32;
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(pts) = paved_grid.get(&(cx + dx, cz + dz)) {
                            if pts.iter().any(|q| (q[0] - c[0]).hypot(q[1] - c[1]) <= 1.5) {
                                return true;
                            }
                        }
                    }
                }
                false
            };
            kept_tris.retain(|&t| {
                let sk = stm.surface_kinds[t];
                if !matches!(
                    sk,
                    SurfaceKind::CurbTop | SurfaceKind::CurbFace | SurfaceKind::RetainingWall
                ) {
                    return true;
                }
                let tri = [stm.indices[3 * t] as usize, stm.indices[3 * t + 1] as usize, stm.indices[3 * t + 2] as usize];
                let c = [
                    (stm.positions[tri[0]][0] as f64
                        + stm.positions[tri[1]][0] as f64
                        + stm.positions[tri[2]][0] as f64)
                        / 3.0,
                    (stm.positions[tri[0]][2] as f64
                        + stm.positions[tri[1]][2] as f64
                        + stm.positions[tri[2]][2] as f64)
                        / 3.0,
                ];
                grade.near_ground_run(c) || near_kept_paved(c)
            });
        }

        let mut remap = vec![u32::MAX; stm.positions.len()];
        let mut src_verts: Vec<usize> = Vec::with_capacity(stm.positions.len());
        let mut src_indices: Vec<u32> = Vec::with_capacity(kept_tris.len() * 3);
        let mut layers: Vec<Layer> = Vec::with_capacity(kept_tris.len());
        let paint_over = crate::options::streetscape_paint_over();
        for t in kept_tris {
            let tri = [stm.indices[3 * t] as usize, stm.indices[3 * t + 1] as usize, stm.indices[3 * t + 2] as usize];
            let sk = stm.surface_kinds[t];
            let is_junction = (stm.semantics[tri[0]].flags & sem_flags::JUNCTION) != 0;
            for vi in tri {
                if remap[vi] == u32::MAX {
                    remap[vi] = src_verts.len() as u32;
                    src_verts.push(vi);
                }
                src_indices.push(remap[vi]);
            }
            layers.push(match sk {
                // (`--streetscape-paint-over`) a green bike crossing band (`CrossbikeBand`, the
                // only bike-lane surface flagged as a crossing) is coloured pavement painted on
                // the junction's asphalt: a marking (CA MUTCD Part 3, Section 3H.06), not a
                // second carriageway sheet millimetres off the first
                SurfaceKind::BikeLane if paint_over && (stm.semantics[tri[0]].flags & sem_flags::CROSSWALK) != 0 => {
                    Layer::Marking
                }
                SurfaceKind::Asphalt
                | SurfaceKind::Gutter
                | SurfaceKind::JunctionPad
                | SurfaceKind::BikeLane
                | SurfaceKind::ParkingLot => Layer::Carriageway,
                // Pedestrian plazas belong to `Layer::Sidewalk` (never overwriting carriageway
                // asphalt); only roundabout truck aprons inside junctions stay `Layer::Carriageway`.
                SurfaceKind::Plaza => {
                    if is_junction {
                        Layer::Carriageway
                    } else {
                        Layer::Sidewalk
                    }
                }
                SurfaceKind::CurbFace | SurfaceKind::RetainingWall | SurfaceKind::Handrail => {
                    Layer::CurbFace
                }
                SurfaceKind::CurbTop => Layer::CurbTop,
                SurfaceKind::Sidewalk | SurfaceKind::DrivewayApron | SurfaceKind::Median => Layer::Sidewalk,
                SurfaceKind::CurbRamp => Layer::Ramp,
                SurfaceKind::Verge | SurfaceKind::Grass => Layer::Verge,
                SurfaceKind::Marking => Layer::Marking,
            });
        }

        // Collect Embarcadero corridor centerlines in this tile so Embarcadero's historic
        // palm median and median curbs carry `PavingMaterial::GraniteSett` + `CurbMaterial::GraniteCurb`.
        let embarcadero_runs: Vec<(&[P2], f64)> = sw
            .junctions
            .trimmed_corridors
            .iter()
            .filter_map(|tc| {
                if tc.level_id != 0 || tc.centerline.len() < 2 {
                    return None;
                }
                let c = sw.network.corridors.get(tc.corridor_idx)?;
                if !c.name.eq_ignore_ascii_case("The Embarcadero") {
                    return None;
                }
                let sec = sw.sections.get(tc.corridor_idx)?;
                Some((tc.centerline.as_slice(), sec.max_carriage_half() + 4.0))
            })
            .collect();
        let near_embarcadero = |p: P2| -> bool {
            !embarcadero_runs.is_empty()
                && embarcadero_runs
                    .iter()
                    .any(|(pts, r)| project_point_to_polyline(p, pts).is_some_and(|(_, _, d, _)| d <= *r))
        };

        let n_verts = src_verts.len();
        let mut positions: Vec<[f32; 3]> = src_verts.iter().map(|&vi| stm.positions[vi]).collect();
        let normals: Vec<[f32; 3]> = src_verts.iter().map(|&vi| stm.normals[vi]).collect();
        let mut semantics: Vec<VertexSemantics> = src_verts.iter().map(|&vi| stm.semantics[vi]).collect();
        let mut colors = Vec::with_capacity(n_verts);
        let mut kerb = Vec::with_capacity(n_verts);
        for (vi, &src) in src_verts.iter().enumerate() {
            let mut sem = semantics[vi];
            let p_xz = [positions[vi][0] as f64, positions[vi][2] as f64];
            // Strip sidewalk/plaza brick or granite-sett paving tags from intersection pads,
            // gutters, parking lots, and junction-flagged plaza aprons so neither vertex color
            // nor `SF_REAL_PAVING` shader routing bleeds terracotta brick over asphalt junctions
            // (`octavia_fell` Pin ②).
            let is_junction_surface = sem.surface_kind == SurfaceKind::JunctionPad as u8
                || sem.surface_kind == SurfaceKind::Gutter as u8
                || sem.surface_kind == SurfaceKind::ParkingLot as u8
                || (sem.surface_kind == SurfaceKind::Plaza as u8
                    && (sem.flags & sem_flags::JUNCTION) != 0);
            if is_junction_surface {
                if let Some((paving, curb)) = unpack_material_id(sem.material_id) {
                    if matches!(
                        paving,
                        PavingMaterial::BrickHerringbone
                            | PavingMaterial::BrickRunningBond
                            | PavingMaterial::GraniteSett
                            | PavingMaterial::Cobblestone
                    ) {
                        sem.material_id = eo_streetscape::paving_material::pack_material_id(
                            PavingMaterial::AsphaltWorn,
                            curb,
                        );
                    }
                }
            }
            // Tag The Embarcadero's palm median and median curbs with `GraniteSett` + `GraniteCurb`.
            if !embarcadero_runs.is_empty() && near_embarcadero(p_xz) {
                if sem.surface_kind == SurfaceKind::Median as u8 {
                    sem.material_id = eo_streetscape::paving_material::pack_material_id(
                        PavingMaterial::GraniteSett,
                        CurbMaterial::GraniteCurb,
                    );
                } else if (sem.surface_kind == SurfaceKind::CurbTop as u8
                    || sem.surface_kind == SurfaceKind::CurbFace as u8)
                    && (sem.flags & sem_flags::RED_CURB) == 0
                {
                    let paving = unpack_material_id(sem.material_id)
                        .map(|(p, _)| p)
                        .unwrap_or(PavingMaterial::ConcreteCommercial);
                    sem.material_id = eo_streetscape::paving_material::pack_material_id(
                        paving,
                        CurbMaterial::GraniteCurb,
                    );
                }
            }
            semantics[vi] = sem;
            let is_red = (sem.flags & sem_flags::RED_CURB) != 0;
            let is_ground_lvl = (sem.flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND)) == 0;
            let is_switchback_grass =
                self.switchbacks_active() && sem.surface_kind == SurfaceKind::Grass as u8;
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
                    if is_red { red_curb_rgba } else { curb_face_rgba }
                }
                x if x == SurfaceKind::RetainingWall as u8 => crate::mesh::rgba([172, 171, 168]),
                x if x == SurfaceKind::CurbTop as u8 => {
                    if is_red { red_curb_rgba } else { curb_top_rgba }
                }
                x if x == SurfaceKind::Plaza as u8 => plaza_rgba,
                x if x == SurfaceKind::Sidewalk as u8
                    || x == SurfaceKind::DrivewayApron as u8
                    || x == SurfaceKind::Median as u8 => walk_rgba,
                x if x == SurfaceKind::CurbRamp as u8 => ramp_rgba,
                x if x == SurfaceKind::Grass as u8 && self.switchbacks_active() => {
                    if sem.lane_id == 1 {
                        terrace_garden_soil_rgba
                    } else {
                        terrace_grass_rgba
                    }
                }
                x if x == SurfaceKind::Verge as u8 || x == SurfaceKind::Grass as u8 => verge_rgba,
                x if x == SurfaceKind::BikeLane as u8 => bike_rgba,
                x if x == SurfaceKind::Handrail as u8 => crate::mesh::rgba([31, 35, 40]),
                _ => stm.colors[src],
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
            normals,
            colors,
            indices: src_indices,
            layers,
            kerb,
            semantics,
            edge_paving: Vec::new(),
        };
        // Conformal edge-length subdivision (<= 8.0 m, matching the 8 m elevation grid) on
        // ground paving triangles so wide ear-cut junction/sidewalk polygons follow steep SF
        // hill crests without chord-dipping below `carpet_y` — and because each edge split
        // depends ONLY on the edge's own 2D endpoints, adjacent triangles and cross-tile edges
        // split identically with zero T-junctions or cracks!
        self.subdivide_ground_paving_to_terrain(&mut mesh, 4.0);
        Self::lift_ground_markings_over_carriageway(&mut mesh, crate::options::streetscape_paint_over());
        mesh
    }

    /// Return the Class IV flexible tubular delineator post positions `(pos_xz, corridor_id)`
    /// for 128 m tile `key`, reading all dimensions and spacing strictly from `CaStandards`
    /// (`tubular-marker`, `separated-bike-lane-buffer`) and `Rulebook`.
    pub fn streetscape_class4_delineator_posts(&self, key: (i32, i32)) -> Vec<([f64; 2], u64)> {
        let Some(sw) = self.streetscape_tile(key) else {
            return Vec::new();
        };
        self.collect_streetscape_class4_posts(key, &sw)
            .into_iter()
            .map(|(pt, cid, _, _)| (pt, cid))
            .collect()
    }

    fn collect_streetscape_class4_posts(
        &self,
        key: (i32, i32),
        sw: &StreetscapeWorld,
    ) -> Vec<(P2, u64, f64, f64)> {
        use eo_streetscape::section::StripKind;
        let x0 = key.0 as f64 * STREET_TILE_M;
        let z0 = key.1 as f64 * STREET_TILE_M;
        let (x1, z1) = (x0 + STREET_TILE_M, z0 + STREET_TILE_M);
        let Some(dims) = streetscape_bike_dims(&self.o) else {
            return Vec::new();
        };
        // CA MUTCD Sections 3I.02 & 3B.16: tubular markers along a Class IV buffer spaced at
        // `N / 2` (half the broken-line module `segment + gap`, never tighter than the standard
        // minimum chevron spacing `separated-bike-lane-buffer.chevronSpacingMin`).
        let (line_seg, line_gap) = (self.o.dash_mark, self.o.dash_gap);
        let step = ((line_seg + line_gap) * 0.5).max(dims.chevron_spacing);
        let end_clear = dims.chevron_spacing;
        let mut out = Vec::new();

        for tc in &sw.junctions.trimmed_corridors {
            if tc.level_id != 0 || tc.centerline.len() < 2 {
                continue;
            }
            let Some(c) = sw.network.corridors.get(tc.corridor_idx) else { continue };
            let Some(sec) = sw.sections.get(tc.corridor_idx) else { continue };

            // Collect lateral offsets `u` along this corridor where Class IV delineator posts stand:
            // 1. Every explicit `StripKind::BikeBuffer` strip's centerline (`strip.center_u()`).
            // 2. Fallback for surveyed SF Class IV parking-protected corridors (e.g. Valencia Street
            //    between Market & Cesar Chavez) where `BikeOnly` runs beside traffic/parking even
            //    if the buffer strip is merged into the lane boundary.
            let mut post_us: Vec<f64> = sec
                .strips
                .iter()
                .filter(|st| st.kind == StripKind::BikeBuffer)
                .map(|st| st.center_u())
                .collect();

            if post_us.is_empty() {
                let is_valencia_class4 = c.name.eq_ignore_ascii_case("Valencia Street");
                let has_surveyed_posts = self.bikeways_for_way_ids(&c.source_way_ids);
                if is_valencia_class4 || has_surveyed_posts {
                    for st in sec.strips.iter().filter(|st| st.kind == StripKind::BikeOnly) {
                        // Place posts along the traffic-facing boundary of the bike lane.
                        let u_edge = if st.center_u() >= 0.0 { st.u_lo } else { st.u_hi };
                        post_us.push(u_edge);
                    }
                }
            }
            if post_us.is_empty() {
                continue;
            }

            let total_len = eo_streetscape::geom2d::polyline_length(&tc.centerline);
            if total_len < end_clear * 2.0 + 0.5 {
                continue;
            }
            // Collect driveway apron points along this corridor so posts never block a driveway cut.
            let driveways: Vec<P2> = sw
                .access
                .driveways
                .iter()
                .filter(|d| d.corridor_idx == Some(tc.corridor_idx))
                .map(|d| d.curb_point)
                .collect();

            let cum = eo_streetscape::geom2d::arc_lengths(&tc.centerline);
            let mut s = end_clear;
            while s <= total_len - end_clear {
                let (pt, tang) = eo_streetscape::geom2d::sample_polyline(&tc.centerline, &cum, s);
                // Right normal matches `eo-streetscape` `+u` (`[-tz, tx]`).
                let rn = [-tang[1], tang[0]];
                for &u in &post_us {
                    let scale = if u < 0.0 { tc.left_scale } else { tc.right_scale };
                    let pos = [pt[0] + rn[0] * (u * scale), pt[1] + rn[1] * (u * scale)];
                    if pos[0] < x0 || pos[0] >= x1 || pos[1] < z0 || pos[1] >= z1 {
                        continue;
                    }
                    if driveways.iter().any(|d| (d[0] - pos[0]).hypot(d[1] - pos[1]) < dims.chevron_spacing) {
                        continue;
                    }
                    out.push((pos, c.id, dims.post_width * 0.5, dims.post_height));
                }
                s += step;
            }
        }
        out
    }

    /// True if any source way ID in `source_way_ids` maps to a surveyed Class IV post-protected
    /// bikeway in `self.bikeways`.
    fn bikeways_for_way_ids(&self, source_way_ids: &[String]) -> bool {
        if self.bikeways.is_empty() {
            return false;
        }
        for (ei, e) in self.plan.entries.iter().enumerate() {
            let Some(Some(st)) = self.bikeways.get(ei) else { continue };
            if !(st.class == 4 && st.posts) {
                continue;
            }
            let Some(sid) = self.city.segments[e.road].street_id.as_deref() else { continue };
            let norm = sid.strip_prefix("sf-street-").unwrap_or(sid);
            if source_way_ids.iter().any(|w| {
                let b = w.split(":e").next().unwrap_or(w);
                b.strip_prefix("sf-street-").unwrap_or(b) == norm
            }) {
                return true;
            }
        }
        false
    }

    /// Emit flush `--streetscape` street-surface hardware at `Near` LOD:
    /// 1. White flexible tubular delineator posts with dual silver retroreflective bands along
    ///    SF Class IV parking-protected bikeway buffers (`valencia_18th` Pin ①).
    /// 2. Round cast-iron utility/sewer manhole covers along SF arterial/collector corridors
    ///    & bikeways (`market_vanness` Pin ③).
    /// 3. Slotted cast-iron gutter storm-drain catch-basin grates at surveyed SFPUC inlets
    ///    (`public/data/sf/sf-storm-drains.json.gz`, `market_vanness` Pin ③, `valencia_18th`).
    fn append_streetscape_surface_hardware(
        &self,
        key: (i32, i32),
        sw: &StreetscapeWorld,
        mesh: &mut TileMesh,
    ) {
        let x0 = key.0 as f64 * STREET_TILE_M;
        let z0 = key.1 as f64 * STREET_TILE_M;
        let (x1, z1) = (x0 + STREET_TILE_M, z0 + STREET_TILE_M);
        let seed = (stable_id("hw", &format!("{}:{}", key.0, key.1)) & 0xFFFF_FFFF) as u32;

        // Build a fast 4 m grid over ground carriageway triangles in `mesh` so every post,
        // manhole, and gutter grate seats to the exact barycentric paved elevation!
        let mut carr_tris: Vec<[[f64; 3]; 3]> = Vec::new();
        let mut carr_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
        for (t, &layer) in mesh.layers.iter().enumerate() {
            if layer != Layer::Carriageway {
                continue;
            }
            let i0 = mesh.indices[3 * t] as usize;
            if (mesh.semantics[i0].flags & GRADE_SEPARATED_FLAGS) != 0 {
                continue;
            }
            let p = tri_pts(mesh, t);
            let bb = tri_bbox(&p);
            let idx = carr_tris.len();
            carr_tris.push(p);
            insert_grid(&mut carr_grid, idx, &bb, 4.0);
        }
        let sample_carr_y = |x: f64, z: f64| -> Option<f64> {
            let cell = ((x / 4.0).floor() as i32, (z / 4.0).floor() as i32);
            let list = carr_grid.get(&cell)?;
            let mut best: Option<f64> = None;
            for &ti in list {
                if let Some(h) = tri_height_at(&carr_tris[ti], x, z) {
                    if best.is_none_or(|b| h > b) {
                        best = Some(h);
                    }
                }
            }
            best
        };

        let push_hw_quad = |mesh: &mut TileMesh,
                            q: [[f64; 3]; 4],
                            n: [f32; 3],
                            rgba: u32,
                            layer: Layer,
                            sk: SurfaceKind| {
            let base = mesh.positions.len() as u32;
            for pt in &q {
                mesh.positions.push([pt[0] as f32, pt[1] as f32, pt[2] as f32]);
                mesh.normals.push(n);
                mesh.colors.push(rgba);
                mesh.kerb.push(if layer == Layer::Marking { 0.5 } else { -1.0 });
                mesh.semantics.push(VertexSemantics {
                    surface_kind: sk as u8,
                    material_id: sk as u8,
                    lane_id: 0,
                    uv: [pt[0] as f32, pt[2] as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: if layer == Layer::Marking { 0.5 } else { 0.0 },
                    wear_seed: seed,
                    flags: 0,
                });
            }
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            mesh.layers.push(layer);
            mesh.layers.push(layer);
        };

        // 1. Class IV White Flexible Tubular Delineator Posts with Dual Silver Reflective Bands.
        let posts = self.collect_streetscape_class4_posts(key, sw);
        let white_post = crate::mesh::rgba([234, 236, 238]);
        let silver_band = crate::mesh::rgba([252, 254, 255]);
        let band_edge = crate::mesh::rgba([172, 178, 186]);
        let rubber_base = crate::mesh::rgba([36, 38, 42]);
        let rubber_top = crate::mesh::rgba([48, 51, 56]);

        for (pt, _cid, r_std, h_std) in posts {
            let Some(y0) = sample_carr_y(pt[0], pt[1]) else { continue };
            // Scale from CA MUTCD `tubular-marker` minimum width/height (`minWidth`, `minHeight`):
            // SF SFMTA Safe-Hit posts are 3-in wide (1.5x 2-in min) and 36-in tall (1.28x 28-in min).
            let r = r_std * 1.45;
            let h = h_std * 1.28;
            let r_base = r * 3.2;
            let r_collar = r * 1.55;
            let y_tuck = -0.015;
            let y_flange = r * 0.65;
            let y_collar = (r * 2.2).min(h * 0.22);
            // Dual 3-inch (~0.076 m) silver retroreflective bands near the top (CA MUTCD 3I.02).
            let band_h = (h * 0.105).clamp(0.065, 0.085);
            let gap_h = band_h * 0.85;
            let b2_hi = h - 0.04;
            let b2_lo = b2_hi - band_h;
            let b1_hi = b2_lo - gap_h;
            let b1_lo = b1_hi - band_h;
            let n_sides = 8usize;
            let ring = |rad: f64, k: usize, y: f64| -> [f64; 3] {
                let t = k as f64 / n_sides as f64 * std::f64::consts::TAU;
                [pt[0] + rad * t.cos(), y0 + y, pt[1] + rad * t.sin()]
            };
            // Vertical bands along the cylindrical white shaft.
            let segs: [(f64, f64, u32); 7] = [
                (y_collar, b1_lo - 0.008, white_post),
                (b1_lo - 0.008, b1_lo, band_edge),
                (b1_lo, b1_hi, silver_band),
                (b1_hi, b2_lo, white_post),
                (b2_lo, b2_hi, silver_band),
                (b2_hi, b2_hi + 0.008, band_edge),
                (b2_hi + 0.008, h, white_post),
            ];
            for k in 0..n_sides {
                let mid_a = (k as f64 + 0.5) / n_sides as f64 * std::f64::consts::TAU;
                let side_n = [mid_a.cos() as f32, 0.0_f32, mid_a.sin() as f32];
                // Surface-mount dark rubber base plate & flex collar.
                push_hw_quad(
                    mesh,
                    [
                        ring(r_base, k, y_tuck),
                        ring(r_base, k + 1, y_tuck),
                        ring(r_base, k + 1, y_flange),
                        ring(r_base, k, y_flange),
                    ],
                    side_n,
                    rubber_base,
                    Layer::Marking,
                    SurfaceKind::Marking,
                );
                push_hw_quad(
                    mesh,
                    [
                        ring(r_base, k + 1, y_flange),
                        ring(r_base, k, y_flange),
                        ring(r_collar, k, y_collar),
                        ring(r_collar, k + 1, y_collar),
                    ],
                    [mid_a.cos() as f32 * 0.5, 0.866, mid_a.sin() as f32 * 0.5],
                    rubber_top,
                    Layer::Marking,
                    SurfaceKind::Marking,
                );
                // White shaft + dual silver reflective bands.
                for &(ya, yb, col) in &segs {
                    if yb > ya + 1e-4 {
                        push_hw_quad(
                            mesh,
                            [
                                ring(r, k, ya),
                                ring(r, k + 1, ya),
                                ring(r, k + 1, yb),
                                ring(r, k, yb),
                            ],
                            side_n,
                            col,
                            Layer::Marking,
                            SurfaceKind::Marking,
                        );
                    }
                }
                // Top cap triangle.
                let base = mesh.positions.len() as u32;
                let cap_pts = [[pt[0], y0 + h, pt[1]], ring(r, k + 1, h), ring(r, k, h)];
                for cp in &cap_pts {
                    mesh.positions.push([cp[0] as f32, cp[1] as f32, cp[2] as f32]);
                    mesh.normals.push([0.0, 1.0, 0.0]);
                    mesh.colors.push(white_post);
                    mesh.kerb.push(0.5);
                    mesh.semantics.push(VertexSemantics {
                        surface_kind: SurfaceKind::Marking as u8,
                        material_id: SurfaceKind::Marking as u8,
                        lane_id: 0,
                        uv: [cp[0] as f32, cp[2] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: 0.5,
                        wear_seed: seed,
                        flags: 0,
                    });
                }
                mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
                mesh.layers.push(Layer::Marking);
            }
        }

        // 2. Round Cast-Iron Manhole Covers (sized from `Rulebook::gutter_width()` & broken-line module).
        // Skip switchback envelopes (e.g. Lombard brick hairpins) and conform every vertex to
        // local sloped carriageway elevation so manholes never float horizontally on steep SF hills.
        let in_switchback_env = |px: f64, pz: f64| -> bool {
            let pt = [px, pz];
            sw.switchbacks.corridors.iter().any(|sb| {
                sb.envelope_polygon.len() >= 3
                    && (point_in_polygon(pt, &sb.envelope_polygon)
                        || eo_streetscape::geom2d::distance_to_ring_boundary(
                            pt,
                            &sb.envelope_polygon,
                        ) < 2.0)
            })
        };
        let gutter_w = sf_rulebook().gutter_width().unwrap_or(self.o.curb_top_width * 3.0);
        let manhole_radius_m = (gutter_w * 0.54).clamp(0.28, 0.36);
        let manhole_spacing_m = (self.o.dash_mark + self.o.dash_gap) * 3.0;
        let iron_rim = crate::mesh::rgba([38, 40, 44]);
        let iron_lid = crate::mesh::rgba([64, 58, 54]);
        let iron_ring = crate::mesh::rgba([46, 44, 42]);
        let mut emit_manhole = |cx: f64, cz: f64| {
            if cx < x0 + 0.4 || cx > x1 - 0.4 || cz < z0 + 0.4 || cz > z1 - 0.4 {
                return;
            }
            if in_switchback_env(cx, cz) {
                return;
            }
            let Some(yc) = sample_carr_y(cx, cz) else { return };
            // Estimate local road plane `(yc, gx, gz)` from 4 edge samples so the manhole sits
            // flush along sloped San Francisco hills instead of floating horizontally.
            let y_px = sample_carr_y(cx + manhole_radius_m, cz).unwrap_or(yc);
            let y_nx = sample_carr_y(cx - manhole_radius_m, cz).unwrap_or(yc);
            let y_pz = sample_carr_y(cx, cz + manhole_radius_m).unwrap_or(yc);
            let y_nz = sample_carr_y(cx, cz - manhole_radius_m).unwrap_or(yc);
            let gx = (y_px - y_nx) / (2.0 * manhole_radius_m);
            let gz = (y_pz - y_nz) / (2.0 * manhole_radius_m);
            let y_at = |x: f64, z: f64, lift: f64| yc + gx * (x - cx) + gz * (z - cz) + lift;
            let n_seg = 12usize;
            let r_outer = manhole_radius_m;
            let r_mid = manhole_radius_m * 0.84;
            let r_inner = manhole_radius_m * 0.56;
            for k in 0..n_seg {
                let a0 = k as f64 / n_seg as f64 * std::f64::consts::TAU;
                let a1 = (k + 1) as f64 / n_seg as f64 * std::f64::consts::TAU;
                let p = |r: f64, a: f64, lift: f64| {
                    let x = cx + r * a.cos();
                    let z = cz + r * a.sin();
                    [x, y_at(x, z, lift), z]
                };
                // Outer dark cast-iron frame ring.
                push_hw_quad(
                    mesh,
                    [p(r_outer, a0, 0.008), p(r_outer, a1, 0.008), p(r_mid, a1, 0.010), p(r_mid, a0, 0.010)],
                    [0.0, 1.0, 0.0],
                    iron_rim,
                    Layer::Marking,
                    SurfaceKind::Handrail,
                );
                // Middle weathered iron annulus.
                push_hw_quad(
                    mesh,
                    [p(r_mid, a0, 0.010), p(r_mid, a1, 0.010), p(r_inner, a1, 0.010), p(r_inner, a0, 0.010)],
                    [0.0, 1.0, 0.0],
                    iron_lid,
                    Layer::Marking,
                    SurfaceKind::Handrail,
                );
                // Inner cast-iron pattern disc.
                let base = mesh.positions.len() as u32;
                let tri_p = [[cx, yc + 0.011, cz], p(r_inner, a1, 0.010), p(r_inner, a0, 0.010)];
                for tp in &tri_p {
                    mesh.positions.push([tp[0] as f32, tp[1] as f32, tp[2] as f32]);
                    mesh.normals.push([0.0, 1.0, 0.0]);
                    mesh.colors.push(if k % 2 == 0 { iron_ring } else { iron_lid });
                    mesh.kerb.push(-1.0);
                    mesh.semantics.push(VertexSemantics {
                        surface_kind: SurfaceKind::Handrail as u8,
                        material_id: SurfaceKind::Handrail as u8,
                        lane_id: 0,
                        uv: [tp[0] as f32, tp[2] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: 0.0,
                        wear_seed: seed,
                        flags: 0,
                    });
                }
                mesh.indices.extend_from_slice(&[base, base + 1, base + 2]);
                mesh.layers.push(Layer::Marking);
            }
        };

        for tc in &sw.junctions.trimmed_corridors {
            if tc.level_id != 0 || tc.centerline.len() < 2 {
                continue;
            }
            if sw.switchbacks.is_switchback_corridor(tc.corridor_idx) {
                continue;
            }
            let Some(c) = sw.network.corridors.get(tc.corridor_idx) else { continue };
            let Some(sec) = sw.sections.get(tc.corridor_idx) else { continue };
            if !sec.has_kerb {
                continue;
            }
            let total_len = eo_streetscape::geom2d::polyline_length(&tc.centerline);
            if total_len < 12.0 {
                continue;
            }
            let is_major = matches!(
                c.highway.as_str(),
                "primary" | "secondary" | "tertiary" | "trunk"
            );
            let spacing = if is_major { manhole_spacing_m } else { manhole_spacing_m * 1.4 };
            // Place a manhole near major-arterial corners (including inside outer bike/curb lanes
            // as at Market & Van Ness Pin ③) and deterministically along each block.
            let mut stations: Vec<(f64, f64)> = Vec::new();
            let h_u = ((c.id ^ (c.id >> 17)) % 100) as f64 / 100.0;
            let mut s = 6.0 + h_u * 10.0;
            while s <= total_len - 5.0 {
                let side_sign = if ((s as u64 ^ c.id) & 1) == 0 { 1.0 } else { -1.0 };
                let u_off = side_sign * (sec.max_carriage_half() - gutter_w * 2.0).max(0.0);
                stations.push((s, u_off));
                s += spacing;
            }
            // Guarantee a corner utility manhole on curbed arterials with bike lanes near intersection mouths.
            if is_major && total_len >= 14.0 {
                for st in sec
                    .strips
                    .iter()
                    .filter(|st| st.kind == eo_streetscape::section::StripKind::BikeOnly)
                {
                    stations.push((4.5, st.center_u()));
                    if total_len >= 28.0 {
                        stations.push((total_len - 4.5, st.center_u()));
                    }
                }
            }
            let cum = eo_streetscape::geom2d::arc_lengths(&tc.centerline);
            for (st_s, u_raw) in stations {
                let (pt, tang) = eo_streetscape::geom2d::sample_polyline(&tc.centerline, &cum, st_s);
                let rn = [-tang[1], tang[0]];
                let sc = if u_raw < 0.0 { tc.left_scale } else { tc.right_scale };
                emit_manhole(pt[0] + rn[0] * u_raw * sc, pt[1] + rn[1] * u_raw * sc);
            }
        }

        // 3. Slotted Cast-Iron Gutter Storm-Drain Catch-Basin Grates (DataSF `sf-storm-drains.json.gz`
        //    snapped to `eo-streetscape` curbed gutters using `Rulebook::gutter_width()`).
        let grate_w = (gutter_w * 0.85).clamp(0.32, 0.52);
        let grate_l = grate_w * 1.48;
        let iron_frame = crate::mesh::rgba([42, 44, 48]);
        let iron_bar = crate::mesh::rgba([60, 62, 66]);
        let cavity = crate::mesh::rgba([12, 13, 16]);

        let mut emit_catch_basin_grate = |cx: f64, cz: f64, tx: f64, tz: f64| {
            if cx < x0 + 0.5 || cx > x1 - 0.5 || cz < z0 + 0.5 || cz > z1 - 0.5 {
                return;
            }
            if in_switchback_env(cx, cz) {
                return;
            }
            let Some(yc) = sample_carr_y(cx, cz) else { return };
            let (nx, nz) = (-tz, tx);
            let hl = grate_l * 0.5;
            let hw = grate_w * 0.5;
            // Conform catch-basin grate vertices to the local sloped road plane (zero uphill/downhill floating).
            let y_pu = sample_carr_y(cx + tx * hl, cz + tz * hl).unwrap_or(yc);
            let y_nu = sample_carr_y(cx - tx * hl, cz - tz * hl).unwrap_or(yc);
            let y_pv = sample_carr_y(cx + nx * hw, cz + nz * hw).unwrap_or(yc);
            let y_nv = sample_carr_y(cx - nx * hw, cz - nz * hw).unwrap_or(yc);
            let gu = (y_pu - y_nu) / (2.0 * hl);
            let gv = (y_pv - y_nv) / (2.0 * hw);
            let rect = |u0: f64, u1: f64, v0: f64, v1: f64, lift: f64| -> [[f64; 3]; 4] {
                let p = |u: f64, v: f64| {
                    [cx + tx * u + nx * v, yc + gu * u + gv * v + lift, cz + tz * u + nz * v]
                };
                [p(u0, v0), p(u1, v0), p(u1, v1), p(u0, v1)]
            };
            // Cast-iron outer frame.
            push_hw_quad(mesh, rect(-hl, hl, -hw, hw, 0.007), [0.0, 1.0, 0.0], iron_frame, Layer::Marking, SurfaceKind::Handrail);
            // Dark recessed catch-basin cavity inside frame.
            let in_l = hl - 0.045;
            let in_w = hw - 0.045;
            push_hw_quad(mesh, rect(-in_l, in_l, -in_w, in_w, 0.009), [0.0, 1.0, 0.0], cavity, Layer::Marking, SurfaceKind::Handrail);
            // 5 longitudinal cast-iron slotted grate bars across the cavity.
            let n_bars = 5usize;
            for bi in 0..n_bars {
                let frac = (bi as f64 + 0.5) / n_bars as f64;
                let vc = -in_w + frac * (2.0 * in_w);
                let bw = (in_w / n_bars as f64) * 0.42;
                push_hw_quad(
                    mesh,
                    rect(-in_l, in_l, vc - bw, vc + bw, 0.011),
                    [0.0, 1.0, 0.0],
                    iron_bar,
                    Layer::Marking,
                    SurfaceKind::Handrail,
                );
            }
        };

        // Gather curbed kerb edges in this tile for snapping surveyed storm drains.
        let mut kerb_edges: Vec<(&[P2], f64)> = Vec::new();
        for tc in &sw.junctions.trimmed_corridors {
            if tc.level_id != 0 {
                continue;
            }
            if sw.switchbacks.is_switchback_corridor(tc.corridor_idx) {
                continue;
            }
            let Some(sec) = sw.sections.get(tc.corridor_idx) else { continue };
            if !sec.has_kerb {
                continue;
            }
            if tc.left_kerb_edge.len() >= 2 {
                kerb_edges.push((&tc.left_kerb_edge, 1.0)); // +right_normal points into carriageway
            }
            if tc.right_kerb_edge.len() >= 2 {
                kerb_edges.push((&tc.right_kerb_edge, -1.0)); // -right_normal points into carriageway
            }
        }
        let mut placed_grates: Vec<P2> = Vec::new();
        if !kerb_edges.is_empty() {
            if let Some(drains) = sf_storm_drains_index().get(&key) {
                for &dp in drains {
                    let mut best: Option<(f64, P2, P2)> = None;
                    for &(edge, inward_sign) in &kerb_edges {
                        for seg in edge.windows(2) {
                            let (q, _t, d) =
                                eo_streetscape::geom2d::project_point_to_segment(dp, seg[0], seg[1]);
                            if d <= 4.5 && best.is_none_or(|b| d < b.0) {
                                let dx = seg[1][0] - seg[0][0];
                                let dz = seg[1][1] - seg[0][1];
                                let l = dx.hypot(dz);
                                if l > 1e-4 {
                                    let tang = [dx / l, dz / l];
                                    let rn = [-tang[1], tang[0]];
                                    let inset = gutter_w * 0.52;
                                    let center = [
                                        q[0] + rn[0] * inward_sign * inset,
                                        q[1] + rn[1] * inward_sign * inset,
                                    ];
                                    best = Some((d, center, tang));
                                }
                            }
                        }
                    }
                    if let Some((_, center, tang)) = best {
                        if placed_grates.iter().any(|g| (g[0] - center[0]).hypot(g[1] - center[1]) < 2.2) {
                            continue;
                        }
                        emit_catch_basin_grate(center[0], center[1], tang[0], tang[1]);
                        placed_grates.push(center);
                    }
                }
            }
            // Also ensure major curbed corner approaches have a gutter catch-basin grate upstream
            // of curb ramps when no surveyed drain sits within 10 m.
            for j in &sw.junctions.junctions {
                if j.level_id != 0 {
                    continue;
                }
                for r in &j.curb_ramps {
                    let kp = r.kerb_point;
                    if kp[0] < x0 || kp[0] >= x1 || kp[1] < z0 || kp[1] >= z1 {
                        continue;
                    }
                    if placed_grates.iter().any(|g| (g[0] - kp[0]).hypot(g[1] - kp[1]) < 10.0) {
                        continue;
                    }
                    let nl = r.outward_normal[0].hypot(r.outward_normal[1]);
                    if nl < 1e-4 {
                        continue;
                    }
                    let nx = r.outward_normal[0] / nl;
                    let nz = r.outward_normal[1] / nl;
                    let tx = -nz;
                    let tz = nx;
                    // Just upstream of the curb ramp wing in the gutter pan (`-outward_normal` = street side).
                    let gx = kp[0] + tx * (r.width_m * 0.5 + 1.1) - nx * (gutter_w * 0.55);
                    let gz = kp[1] + tz * (r.width_m * 0.5 + 1.1) - nz * (gutter_w * 0.55);
                    emit_catch_basin_grate(gx, gz, tx, tz);
                    placed_grates.push([gx, gz]);
                }
            }
        }
    }

    /// Ensure every ground-level `Layer::Marking` vertex stays cleanly `>= 14 mm` above the
    /// exact barycentric height of any covering ground `Layer::Carriageway` triangle in this tile
    /// so double-yellow centerlines and lane stripes never dip under longer carriageway chords on
    /// steep SF hill crests or concave sags (e.g. Upper Terrace). With `whole_face`
    /// (`--streetscape-paint-over`) each marking triangle also clears the carriageway inside it.
    fn lift_ground_markings_over_carriageway(mesh: &mut TileMesh, whole_face: bool) {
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
                        if (cy - y).abs() < MARKING_LEVEL_BAND_M {
                            best_y = Some(best_y.map_or(cy, |b| b.max(cy)));
                        }
                    }
                }
                if let Some(cy) = best_y {
                    let min_y = (cy + MARKING_CLEARANCE_M) as f32;
                    if mesh.positions[vi][1] < min_y {
                        mesh.positions[vi][1] = min_y;
                    }
                }
            }
        }
        if !whole_face {
            return;
        }
        // (`--streetscape-paint-over`) the whole face: between its corners a marking is a plane
        // and the asphalt under it is not (a crown, a junction pad's fold), so a wide marking
        // (a green bike crossing, a crosswalk bar) can still dip under the asphalt inside it.
        // Both are piecewise linear, so the paint clears the asphalt everywhere once it clears
        // it at the asphalt's corners inside the paint and where the asphalt's edges cross the
        // paint's edges: raise each paint triangle whole by the most it falls short there.
        let height_in = |m: &[[f64; 3]; 3], x: f64, z: f64| -> Option<f64> {
            let det = (m[1][2] - m[2][2]) * (m[0][0] - m[2][0]) + (m[2][0] - m[1][0]) * (m[0][2] - m[2][2]);
            if det.abs() < 1e-10 {
                return None;
            }
            let w0 = ((m[1][2] - m[2][2]) * (x - m[2][0]) + (m[2][0] - m[1][0]) * (z - m[2][2])) / det;
            let w1 = ((m[2][2] - m[0][2]) * (x - m[2][0]) + (m[0][0] - m[2][0]) * (z - m[2][2])) / det;
            let w2 = 1.0 - w0 - w1;
            (w0 >= -1e-9 && w1 >= -1e-9 && w2 >= -1e-9).then(|| w0 * m[0][1] + w1 * m[1][1] + w2 * m[2][1])
        };
        // where segments p-r and a-b cross in plan: (t along p-r, u along a-b)
        let cross = |p: [f64; 3], r: [f64; 3], a: [f64; 3], b: [f64; 3]| -> Option<(f64, f64)> {
            let (dx, dz) = (r[0] - p[0], r[2] - p[2]);
            let (ex, ez) = (b[0] - a[0], b[2] - a[2]);
            let den = dx * ez - dz * ex;
            if den.abs() < 1e-12 {
                return None;
            }
            let (fx, fz) = (a[0] - p[0], a[2] - p[2]);
            let t = (fx * ez - fz * ex) / den;
            let u = (fx * dz - fz * dx) / den;
            ((0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)).then_some((t, u))
        };
        let mut raise = vec![0.0f64; mesh.positions.len()];
        let mut seen: Vec<usize> = Vec::new();
        for t in 0..tri_count {
            if mesh.layers[t] != Layer::Marking {
                continue;
            }
            let ix = [0, 1, 2].map(|k| mesh.indices[3 * t + k] as usize);
            if (mesh.semantics[ix[0]].flags & (sem_flags::ELEVATED | sem_flags::UNDERGROUND)) != 0 {
                continue;
            }
            let m = ix.map(|i| mesh.positions[i].map(|c| c as f64));
            let mbb = [
                m[0][0].min(m[1][0]).min(m[2][0]),
                m[0][0].max(m[1][0]).max(m[2][0]),
                m[0][2].min(m[1][2]).min(m[2][2]),
                m[0][2].max(m[1][2]).max(m[2][2]),
            ];
            let mut short = 0.0f64;
            let mut note = |paint_y: f64, asphalt_y: f64| {
                if (asphalt_y - paint_y).abs() < MARKING_LEVEL_BAND_M {
                    short = short.max(asphalt_y + MARKING_CLEARANCE_M - paint_y);
                }
            };
            seen.clear();
            for gz in (mbb[2] / 8.0).floor() as i32..=(mbb[3] / 8.0).floor() as i32 {
                for gx in (mbb[0] / 8.0).floor() as i32..=(mbb[1] / 8.0).floor() as i32 {
                    let Some(bucket) = grid.get(&(gx, gz)) else { continue };
                    for &ci in bucket {
                        if seen.contains(&ci) {
                            continue;
                        }
                        seen.push(ci);
                        let (pts, bb) = carr_tris[ci];
                        if bb[1] < mbb[0] || bb[0] > mbb[1] || bb[3] < mbb[2] || bb[2] > mbb[3] {
                            continue;
                        }
                        for q in pts {
                            if let Some(paint_y) = height_in(&m, q[0], q[2]) {
                                note(paint_y, q[1]);
                            }
                        }
                        for e in 0..3 {
                            let (p, r) = (m[e], m[(e + 1) % 3]);
                            for f in 0..3 {
                                let (a, b) = (pts[f], pts[(f + 1) % 3]);
                                if let Some((tp, ua)) = cross(p, r, a, b) {
                                    note(p[1] + (r[1] - p[1]) * tp, a[1] + (b[1] - a[1]) * ua);
                                }
                            }
                        }
                    }
                }
            }
            if short > 0.0 && short <= PAINT_FACE_RAISE_MAX_M {
                for &i in &ix {
                    raise[i] = raise[i].max(short);
                }
            }
        }
        for (p, r) in mesh.positions.iter_mut().zip(raise) {
            if r > 0.0 {
                p[1] += r as f32;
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

/// The cell of the skirt rings' segment index (`--streetscape-apron-ownership`), game metres.
const SKIRT_OWNER_CELL_M: f64 = 8.0;
/// Two ring edges' skirts can meet when their directions are further apart than this cosine
/// (120 degrees: facing across a lot or a gap; round a corner the miters part them).
const SKIRT_OWNER_FACING_COS: f64 = -0.5;
/// A skirt stops where another ring edge is nearer its point than its own edge by this,
/// game metres (the two skirts then meet on the line between the edges, within a millimetre).
const SKIRT_OWNER_TOL_M: f64 = 0.001;
/// A skirt probe counts as on drawn paving only this far inside one of its triangles, game
/// metres (`--streetscape-apron-ownership`): a probe on a shared edge or a vertex is off it.
const SKIRT_PAVED_INSET_M: f64 = 0.01;

/// A kerb face is added under an open kerb edge stepping down this many kerb heights at most
/// (a deeper drop is a wall's, `RetainingWall`, not a kerb's).
const KERB_CLOSE_MAX_CURBS: f64 = 3.0;
/// How far past an open kerb or walk edge the paving under it is looked for, game metres
/// (the scorecard's seam probe: past f32 crumbs and a clip's gap, inside the narrowest strip).
const KERB_CLOSE_PROBE_M: f64 = 0.3;
/// A kerb face's foot is read this far out from its edge, game metres (on the paving below,
/// not the edge's own triangle).
const KERB_CLOSE_FOOT_M: f64 = 0.02;
/// An existing face closes an edge when it passes within this of the edge's midpoint in plan,
/// game metres.
const KERB_CLOSE_TOUCH_M: f64 = 0.06;
/// Plan positions are matched to this, game metres, to pair two triangles' shared edges.
const KERB_CLOSE_WELD_M: f64 = 0.001;

/// How far a ground marking is kept over the carriageway it is painted on, metres: a depth
/// margin past the depth buffer's resolution at street range (the corner lift's value since
/// the global creator's merge), not paint's thickness.
const MARKING_CLEARANCE_M: f64 = 0.014;
/// A carriageway further than this above or below a marking is another level's (a deck, a
/// ramp, the street over a cut), not the paving the marking is painted on, metres.
const MARKING_LEVEL_BAND_M: f64 = 1.5;
/// (`--streetscape-paint-over`) A paint triangle short of its clearance by more than this
/// spans a step between two carriageway sheets (a seam), not a crown or a fold: raised whole it
/// would stand that far over the lower one, so it keeps the corner lift only, metres (the
/// crown's rise over a 2 m paint triangle at the urban emax of 6 % is 0.12 m).
const PAINT_FACE_RAISE_MAX_M: f64 = 0.12;

/// The step a level change may make with no face (a door threshold's height,
/// `door-threshold-height-max`): past it an open kerb edge gets its face.
fn kerb_close_min_step_m() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| eo_data::CaStandards::bundled().and_then(|ca| ca.metric("door-threshold-height-max")).unwrap_or(0.0127))
}

/// (`--streetscape-close-kerbs`) Every kerb top or walk edge left open over the carriageway
/// (no other kerb top, walk or ramp beyond it, the carriageway under it by more than a
/// threshold and at most `KERB_CLOSE_MAX_CURBS` kerbs) gets a kerb face down to the paving,
/// unless one already spans the step there: a junction's corner returns and a ramp's
/// flanks were drawn as kerb tops standing open over the pad, a 10-15 cm lip with nothing
/// under it.
fn close_open_kerb_edges(mesh: &mut TileMesh, curb_height_m: f64) {
    let q = |v: f64| (v / KERB_CLOSE_WELD_M).round() as i64;
    let n_tris = mesh.indices.len() / 3;
    let mut carr_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    let mut face_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    let mut ramp_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    let mut edges: HashMap<((i64, i64), (i64, i64)), u32> = HashMap::new();
    let mut tris: Vec<[[f64; 3]; 3]> = Vec::with_capacity(n_tris);
    for t in 0..n_tris {
        let p = tri_pts(mesh, t);
        tris.push(p);
        match mesh.layers[t] {
            Layer::Carriageway => insert_grid(&mut carr_grid, t, &tri_bbox(&p), 4.0),
            Layer::CurbFace => insert_grid(&mut face_grid, t, &tri_bbox(&p), 4.0),
            Layer::CurbTop | Layer::Sidewalk | Layer::Ramp => {
                if mesh.layers[t] == Layer::Ramp {
                    insert_grid(&mut ramp_grid, t, &tri_bbox(&p), 4.0);
                }
                for e in 0..3 {
                    let (a, b) = ((q(p[e][0]), q(p[e][2])), (q(p[(e + 1) % 3][0]), q(p[(e + 1) % 3][2])));
                    *edges.entry(if a <= b { (a, b) } else { (b, a) }).or_default() += 1;
                }
            }
            _ => {}
        }
    }
    let carr_y = |x: f64, z: f64| -> Option<f64> {
        let list = carr_grid.get(&((x / 4.0).floor() as i32, (z / 4.0).floor() as i32))?;
        list.iter().filter_map(|&ti| tri_height_at(&tris[ti], x, z)).reduce(f64::max)
    };
    let near_ramp = |x: f64, z: f64, tol: f64| -> bool {
        let gx = (x / 4.0).floor() as i32;
        let gz = (z / 4.0).floor() as i32;
        for dz in -1..=1 {
            for dx in -1..=1 {
                let Some(list) = ramp_grid.get(&(gx + dx, gz + dz)) else { continue };
                for &ti in list {
                    let p = &tris[ti];
                    if tri_height_at(p, x, z).is_some() {
                        return true;
                    }
                    for e in 0..3 {
                        let (a, b) = (p[e], p[(e + 1) % 3]);
                        let (ex, ez) = (b[0] - a[0], b[2] - a[2]);
                        let l2 = ex * ex + ez * ez;
                        let s = if l2 < 1e-12 { 0.0 } else { (((x - a[0]) * ex + (z - a[2]) * ez) / l2).clamp(0.0, 1.0) };
                        if (a[0] + s * ex - x).hypot(a[2] + s * ez - z) <= tol {
                            return true;
                        }
                    }
                }
            }
        }
        false
    };
    // whether a kerb face passing the point spans [lo, hi] (within `tol`)
    let faced = |x: f64, z: f64, lo: f64, hi: f64, tol: f64| -> bool {
        let Some(list) = face_grid.get(&((x / 4.0).floor() as i32, (z / 4.0).floor() as i32)) else { return false };
        let (mut flo, mut fhi) = (f64::MAX, f64::MIN);
        for &ti in list {
            let p = &tris[ti];
            for e in 0..3 {
                let (a, b) = (p[e], p[(e + 1) % 3]);
                let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
                let l2 = dx * dx + dz * dz;
                let s = if l2 < 1e-12 { 0.0 } else { (((x - a[0]) * dx + (z - a[2]) * dz) / l2).clamp(0.0, 1.0) };
                if (a[0] + s * dx - x).hypot(a[2] + s * dz - z) > KERB_CLOSE_TOUCH_M {
                    continue;
                }
                let h = if l2 < 1e-12 { [a[1], b[1]] } else { [a[1] + s * (b[1] - a[1]); 2] };
                flo = flo.min(h[0].min(h[1]));
                fhi = fhi.max(h[0].max(h[1]));
            }
        }
        flo <= lo + tol && fhi >= hi - tol
    };
    let (min_step, max_step) = (kerb_close_min_step_m(), KERB_CLOSE_MAX_CURBS * curb_height_m);
    let mat = crate::material::StreetMaterial::get();
    let face_rgba = crate::mesh::rgba(mat.tint("curbFace"));
    let mut quads: Vec<([[f64; 3]; 4], [f32; 3], u32, u32)> = vec![];
    for t in 0..n_tris {
        if !matches!(mesh.layers[t], Layer::CurbTop | Layer::Sidewalk) {
            continue;
        }
        let parent_vi = mesh.indices[3 * t] as usize;
        let parent_flags = mesh
            .semantics
            .get(parent_vi)
            .map_or(0, |s| s.flags & (sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE));
        let quad_rgba = if parent_flags & sem_flags::RED_CURB != 0 {
            mesh.colors[parent_vi]
        } else {
            face_rgba
        };
        let p = &tris[t];
        for e in 0..3 {
            let (a, b, c) = (p[e], p[(e + 1) % 3], p[(e + 2) % 3]);
            let (ka, kb) = ((q(a[0]), q(a[2])), (q(b[0]), q(b[2])));
            if edges.get(&if ka <= kb { (ka, kb) } else { (kb, ka) }).copied().unwrap_or(0) != 1 {
                continue;
            }
            let (dx, dz) = (b[0] - a[0], b[2] - a[2]);
            let len = dx.hypot(dz);
            if len < 0.05 {
                continue;
            }
            // outward: away from the triangle's third corner
            let mut n = [-dz / len, dx / len];
            let mid = [(a[0] + b[0]) * 0.5, (a[2] + b[2]) * 0.5];
            if (c[0] - mid[0]) * n[0] + (c[2] - mid[1]) * n[1] > 0.0 {
                n = [-n[0], -n[1]];
            }
            if near_ramp(mid[0], mid[1], 0.08) {
                continue;
            }
            let probe = [mid[0] + n[0] * KERB_CLOSE_PROBE_M, mid[1] + n[1] * KERB_CLOSE_PROBE_M];
            let Some(below) = carr_y(probe[0], probe[1]) else { continue };
            let top = (a[1] + b[1]) * 0.5;
            let step = top - below;
            if step <= min_step || step > max_step {
                continue;
            }
            if faced(mid[0], mid[1], below, top, min_step) {
                continue;
            }
            let foot = |v: [f64; 3]| carr_y(v[0] + n[0] * KERB_CLOSE_FOOT_M, v[2] + n[1] * KERB_CLOSE_FOOT_M).unwrap_or(below).min(v[1]);
            let (fa, fb) = (foot(a), foot(b));
            quads.push(([[a[0], fa, a[2]], [b[0], fb, b[2]], b, a], [n[0] as f32, 0.0, n[1] as f32], parent_flags, quad_rgba));
        }
    }
    for (quad, nrm, q_flags, q_rgba) in quads {
        let base = mesh.positions.len() as u32;
        let along = [0.0, (quad[1][0] - quad[0][0]).hypot(quad[1][2] - quad[0][2])];
        for (k, v) in quad.iter().enumerate() {
            let h = if k >= 2 { v[1] - quad[3 - k][1] } else { 0.0 };
            let sem = VertexSemantics {
                surface_kind: SurfaceKind::CurbFace as u8,
                material_id: SurfaceKind::CurbFace as u8,
                lane_id: 0,
                uv: [if k == 1 || k == 2 { along[1] } else { along[0] } as f32, h as f32],
                wheel_path_coord: -2.0,
                stop_line_dist_m: -1.0,
                gutter_dist_m: h as f32,
                wear_seed: 0,
                flags: q_flags,
            };
            mesh.positions.push([v[0] as f32, v[1] as f32, v[2] as f32]);
            mesh.normals.push(nrm);
            mesh.colors.push(if q_flags & sem_flags::RED_CURB != 0 { q_rgba } else { real_paving_vertex_rgba(mat, sem, q_rgba) });
            mesh.kerb.push(h as f32);
            mesh.semantics.push(sem);
        }
        // front face outward: (foot a, foot b, top b) winds to (b - a) x +Y, the edge's right
        let (d, nn) = ([quad[1][0] - quad[0][0], quad[1][2] - quad[0][2]], [nrm[0] as f64, nrm[2] as f64]);
        let right = -d[1] * nn[0] + d[0] * nn[1] > 0.0;
        let tri = |i: [u32; 3]| if right { i } else { [i[0], i[2], i[1]] };
        for t in [tri([base, base + 1, base + 2]), tri([base, base + 2, base + 3])] {
            mesh.indices.extend_from_slice(&t);
            mesh.layers.push(Layer::CurbFace);
        }
    }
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

fn streetscape_bike_dims(o: &crate::StreetOptions) -> Option<crate::bikeway::BikeDims> {
    static DIMS: std::sync::OnceLock<Option<crate::bikeway::BikeDims>> = std::sync::OnceLock::new();
    *DIMS.get_or_init(|| {
        eo_data::CaStandards::bundled()
            .ok()
            .and_then(|ca| crate::bikeway::BikeDims::load(&ca, o).ok())
    })
}

/// Lazily loaded spatial tile index of surveyed SFPUC catch-basin inlets from
/// `public/data/sf/sf-storm-drains.json.gz` (DataSF `d5k7-722c`), projected into the
/// current SF world frame (`eo_data::Frame::sf()` * `groundscale::scale()`).
fn sf_storm_drains_index() -> &'static HashMap<(i32, i32), Vec<P2>> {
    static DRAINS: std::sync::OnceLock<HashMap<(i32, i32), Vec<P2>>> = std::sync::OnceLock::new();
    DRAINS.get_or_init(|| {
        let mut by_tile: HashMap<(i32, i32), Vec<P2>> = HashMap::new();
        let Ok(paths) = eo_data::DataPaths::discover() else {
            return by_tile;
        };
        let Ok(bytes) = eo_data::read_maybe_gzip(&paths.sf("sf-storm-drains.json.gz")) else {
            return by_tile;
        };
        let Ok(root) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            return by_tile;
        };
        let Some(arr) = root.get("drains").and_then(|v| v.as_array()) else {
            return by_tile;
        };
        let frame = eo_data::Frame::sf();
        let scale = eo_data::groundscale::scale();
        for item in arr {
            let Some(tuple) = item.as_array() else { continue };
            let (Some(lat), Some(lon)) = (
                tuple.first().and_then(|v| v.as_f64()),
                tuple.get(1).and_then(|v| v.as_f64()),
            ) else {
                continue;
            };
            let x = (lon - frame.center_lon) * frame.m_per_deg_lon * scale;
            let z = (frame.center_lat - lat) * frame.m_per_deg_lat * scale;
            if x.is_finite() && z.is_finite() {
                by_tile.entry(crate::tile_key(x, z)).or_default().push([x, z]);
            }
        }
        by_tile
    })
}

#[cfg(test)]
mod paint_over_tests {
    use super::*;

    /// A carriageway crowned along x = 0 (rising 0.06 m to the crown from each edge 3 m out,
    /// the urban emax), and one marking triangle 3 m wide across the crown whose corners sit on
    /// the two gutters: (paint's lowest clearance over the asphalt, metres).
    fn crown_and_paint(whole_face: bool) -> f64 {
        let mut m = TileMesh::default();
        let crown: f32 = 0.06;
        let mut tri = |layer: Layer, pts: [[f32; 3]; 3]| {
            let base = m.positions.len() as u32;
            for p in pts {
                m.positions.push(p);
                m.normals.push([0.0, 1.0, 0.0]);
                m.colors.push(0);
                m.kerb.push(-1.0);
                m.semantics.push(eo_streetscape::VertexSemantics::default());
            }
            m.indices.extend_from_slice(&[base, base + 1, base + 2]);
            m.layers.push(layer);
        };
        // asphalt: two planes meeting at the crown x = 0, z in -4..4
        tri(Layer::Carriageway, [[-3.0, 0.0, -4.0], [0.0, crown, -4.0], [0.0, crown, 4.0]]);
        tri(Layer::Carriageway, [[-3.0, 0.0, -4.0], [0.0, crown, 4.0], [-3.0, 0.0, 4.0]]);
        tri(Layer::Carriageway, [[0.0, crown, -4.0], [3.0, 0.0, -4.0], [3.0, 0.0, 4.0]]);
        tri(Layer::Carriageway, [[0.0, crown, -4.0], [3.0, 0.0, 4.0], [0.0, crown, 4.0]]);
        // paint: corners off the crown, its middle over it
        tri(Layer::Marking, [[-1.5, 0.03, -1.0], [1.5, 0.03, -1.0], [0.0, 0.03, 1.0]]);
        StreetWorld::lift_ground_markings_over_carriageway(&mut m, whole_face);
        // the paint is the fifth triangle
        let p = [12, 13, 14].map(|k| m.positions[m.indices[k] as usize].map(f64::from));
        // the paint's height over the crown line x = 0 (the asphalt's highest), z where the paint is
        let at = |z: f64| -> f64 {
            // paint plane through p: y = a x + b z + c
            let (u, v) = ([p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]], [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]]);
            let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            p[0][1] - (n[0] * (0.0 - p[0][0]) + n[2] * (z - p[0][2])) / n[1]
        };
        // the crown runs through the paint from z = -1 (its long edge) to z = 1 (its apex)
        [-1.0, -0.5, 0.0, 0.5, 1.0].iter().map(|&z| at(z) - f64::from(crown)).fold(f64::INFINITY, f64::min)
    }

    #[test]
    fn paint_clears_a_crown_across_its_whole_face() {
        let corners_only = crown_and_paint(false);
        let whole = crown_and_paint(true);
        assert!(corners_only < 0.0, "the corner lift alone leaves the paint under the crown ({corners_only:.3} m)");
        assert!(
            whole >= MARKING_CLEARANCE_M - 1e-4,
            "the whole-face lift keeps the paint {MARKING_CLEARANCE_M} m over the crown, got {whole:.4} m"
        );
        assert!(whole <= MARKING_CLEARANCE_M + 0.005, "and raises it no further than it must ({whole:.4} m)");
    }
}
