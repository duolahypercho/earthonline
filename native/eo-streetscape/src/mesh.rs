//! S9 Welded 128 m Tile Meshes & Per-Vertex Layout Semantics.
//!
//! Emits per-128m-tile meshes from S1–S8 with:
//! - Deterministic 1 mm vertex welding inside tiles and across 128 m tile seams.
//! - Smooth carriageway normals computed via `glam::Vec3`.
//! - Exact 32-byte `VertexSemantics` (`surface_kind`, `material_id`, `lane_id`,
//!   continuous `uv: [long_m, lat_m]` never wrapped mid-triangle, `wheel_path_coord`,
//!   `stop_line_dist_m`, `gutter_dist_m`, `wear_seed`, `flags`) aligned with `@render-look`.

use crate::access::AccessAndRoadsideLayout;
use crate::blocks::BlockLayout;
use crate::contract::{NoParkReason, StreetContract};
use crate::geom2d::{
    P2, arc_lengths, dist, normalize, point_in_polygon,
    project_point_to_polyline, right_normal, scale, sub, triangulate_polygon, add,
};
use crate::heights::{ElevationSampler, HeightSolution};
use crate::junction::JunctionLayout;
use crate::network::CleanedNetwork;
use crate::paving_material::{
    CurbMaterial, PavingMaterial, ResolutionTier, ResolvedPaving, ResolvedPavingPlan,
    apply_to_semantics, pack_material_id, with_block_variation,
};
use crate::section::{CorridorSection, StripKind};
use crate::structures_handoff::{LowerClearanceZone, StructuresHandoff};
use crate::{SurfaceKind, VertexSemantics, sem_flags, stable_id};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Tile grid size matching `eo_street::STREET_TILE_M` (128 m).
pub const TILE_M: f64 = 128.0;

#[derive(Clone, Copy, Debug)]
struct MeshRuleMetrics {
    broken_line_m: f64,
    broken_gap_m: f64,
    dotted_line_m: f64,
    dotted_gap_m: f64,
    conflict_zone_m: f64,
}

fn mesh_rule_metrics(rulebook_id: &str) -> MeshRuleMetrics {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<String, MeshRuleMetrics>>> =
        std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&m) = guard.get(rulebook_id) {
            return m;
        }
    }
    let rb = eo_data::standards::Rulebook::bundled(rulebook_id)
        .or_else(|_| eo_data::standards::Rulebook::bundled("us-ca-sf"))
        .expect("bundled rulebook must parse");
    let (broken_line_m, broken_gap_m) = rb.broken_line_urban().expect("broken-line-pattern-le40mph");
    let (dotted_line_m, dotted_gap_m) = rb.dotted_drop_line().expect("dotted-line-pattern");
    let conflict_zone_m = rb
        .no_park_crosswalk_daylighting()
        .expect("no-parking-crosswalk-daylighting");
    let m = MeshRuleMetrics {
        broken_line_m,
        broken_gap_m,
        dotted_line_m,
        dotted_gap_m,
        conflict_zone_m,
    };
    if let Ok(mut guard) = cache.lock() {
        guard.insert(rulebook_id.to_string(), m);
    }
    m
}

pub fn tile_key(x: f64, z: f64) -> (i32, i32) {
    ((x / TILE_M).floor() as i32, (z / TILE_M).floor() as i32)
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StreetscapeTileMesh {
    pub key: (i32, i32),
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<u32>,
    pub indices: Vec<u32>,
    pub surface_kinds: Vec<SurfaceKind>,
    pub semantics: Vec<VertexSemantics>,
}

impl StreetscapeTileMesh {
    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Collection of all welded 128 m tile meshes.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MeshWorld {
    pub tiles: BTreeMap<(i32, i32), StreetscapeTileMesh>,
}

#[derive(Default)]
struct TileBuilder {
    key: (i32, i32),
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    colors: Vec<u32>,
    indices: Vec<u32>,
    surface_kinds: Vec<SurfaceKind>,
    semantics: Vec<VertexSemantics>,
    /// Deterministic 1 mm welding map keyed by `(qx, qy, qz, surface_kind, material_id, lane_id)` so
    /// vertices of the same surface and paving material weld cleanly while crisp kerb edges and
    /// block-corner material transitions keep distinct normals and flat `material_id` attributes.
    weld: HashMap<(i64, i64, i64, u8, u8, u16), u32>,
}

impl TileBuilder {
    fn new(key: (i32, i32)) -> Self {
        Self { key, ..Default::default() }
    }

    fn push_vert(&mut self, p: [f64; 3], n: Vec3, rgba: u32, sem: VertexSemantics) -> u32 {
        let qk = (
            (p[0] * 1000.0).round() as i64,
            (p[1] * 1000.0).round() as i64,
            (p[2] * 1000.0).round() as i64,
            sem.surface_kind,
            sem.material_id,
            sem.lane_id,
        );
        if let Some(&idx) = self.weld.get(&qk) {
            return idx;
        }
        let idx = self.positions.len() as u32;
        self.positions.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        self.normals.push([n.x, n.y, n.z]);
        self.colors.push(rgba);
        self.semantics.push(sem);
        self.weld.insert(qk, idx);
        idx
    }

    fn push_tri(
        &mut self,
        pts: [[f64; 3]; 3],
        rgba: u32,
        kind: SurfaceKind,
        sems: [VertexSemantics; 3],
    ) {
        let a = Vec3::new(pts[0][0] as f32, pts[0][1] as f32, pts[0][2] as f32);
        let b = Vec3::new(pts[1][0] as f32, pts[1][1] as f32, pts[1][2] as f32);
        let c = Vec3::new(pts[2][0] as f32, pts[2][1] as f32, pts[2][2] as f32);
        let mut n = (b - a).cross(c - a);
        let len = n.length();
        if len < 1e-7 {
            return;
        }
        n /= len;
        let is_vertical = matches!(
            kind,
            SurfaceKind::CurbFace | SurfaceKind::RetainingWall | SurfaceKind::Handrail
        );
        let flip = if is_vertical { false } else { n.y < 0.0 };
        let (ord, n_final) = if flip { ([0, 2, 1], -n) } else { ([0, 1, 2], n) };
        let i0 = self.push_vert(pts[ord[0]], n_final, rgba, sems[ord[0]]);
        let mut i1 = self.push_vert(pts[ord[1]], n_final, rgba, sems[ord[1]]);
        let mut i2 = self.push_vert(pts[ord[2]], n_final, rgba, sems[ord[2]]);
        if i0 == i1 || i1 == i2 || i2 == i0 {
            return;
        }
        if !is_vertical {
            let p0 = Vec3::from_array(self.positions[i0 as usize]);
            let p1 = Vec3::from_array(self.positions[i1 as usize]);
            let p2 = Vec3::from_array(self.positions[i2 as usize]);
            let wn = (p1 - p0).cross(p2 - p0);
            if wn.length_squared() < 1e-12 {
                return;
            }
            if wn.y < 0.0 {
                std::mem::swap(&mut i1, &mut i2);
            }
        }
        self.indices.extend_from_slice(&[i0, i1, i2]);
        self.surface_kinds.push(kind);
    }

    fn finish(mut self) -> StreetscapeTileMesh {
        // Smooth area-weighted vertex normals across welded `Sidewalk`, `Grass` (sloped
        // switchback teardrop terraces), vertical `RetainingWall` faces (`lane_id == 0`, keeping
        // cheek-wall coping caps `lane_id == 1` and end-caps `lane_id == 2` razor-sharp!), and
        // cylindrical `Handrail` barrels (`lane_id == 1 | 2`) so tubular rails shade smoothly.
        let mut accum: Vec<Vec3> = vec![Vec3::ZERO; self.positions.len()];
        let mut is_smooth = vec![false; self.positions.len()];
        for (ti, &sk) in self.surface_kinds.iter().enumerate() {
            if !matches!(
                sk,
                SurfaceKind::Sidewalk
                    | SurfaceKind::Grass
                    | SurfaceKind::RetainingWall
                    | SurfaceKind::Handrail
            ) {
                continue;
            }
            let i0 = self.indices[ti * 3] as usize;
            let i1 = self.indices[ti * 3 + 1] as usize;
            let i2 = self.indices[ti * 3 + 2] as usize;
            if sk == SurfaceKind::RetainingWall && self.semantics[i0].lane_id != 0 {
                continue;
            }
            if sk == SurfaceKind::Handrail
                && !matches!(self.semantics[i0].lane_id, 1 | 2)
            {
                continue;
            }
            let p0 = Vec3::from_array(self.positions[i0]);
            let p1 = Vec3::from_array(self.positions[i1]);
            let p2 = Vec3::from_array(self.positions[i2]);
            let mut fnrm = (p1 - p0).cross(p2 - p0);
            if sk == SurfaceKind::RetainingWall {
                fnrm.y = 0.0;
            } else if sk == SurfaceKind::Handrail {
                // Keep exact outward 3D tube normal without flipping `fnrm.y < 0`.
            } else if fnrm.y < 0.0 {
                fnrm = -fnrm;
            }
            if fnrm.length_squared() > 1e-12 {
                accum[i0] += fnrm;
                accum[i1] += fnrm;
                accum[i2] += fnrm;
                is_smooth[i0] = true;
                is_smooth[i1] = true;
                is_smooth[i2] = true;
            }
        }
        for (vi, sum) in accum.into_iter().enumerate() {
            if is_smooth[vi] && sum.length_squared() > 1e-12 {
                let n = sum.normalize();
                self.normals[vi] = [n.x, n.y, n.z];
            }
        }
        StreetscapeTileMesh {
            key: self.key,
            positions: self.positions,
            normals: self.normals,
            colors: self.colors,
            indices: self.indices,
            surface_kinds: self.surface_kinds,
            semantics: self.semantics,
        }
    }
}

fn pack_rgba(rgb: [u8; 3]) -> u32 {
    (rgb[0] as u32) | ((rgb[1] as u32) << 8) | ((rgb[2] as u32) << 16) | (255u32 << 24)
}

fn color_for_surface(kind: SurfaceKind) -> u32 {
    let rgb = match kind {
        SurfaceKind::Asphalt => [78, 82, 88],
        SurfaceKind::Gutter => [118, 122, 128],
        SurfaceKind::JunctionPad => [74, 78, 84],
        SurfaceKind::CurbFace => [156, 158, 162],
        SurfaceKind::CurbTop => [170, 172, 174],
        SurfaceKind::Sidewalk => [194, 190, 182],
        SurfaceKind::CurbRamp => [216, 184, 88],
        SurfaceKind::Marking => [242, 242, 242],
        SurfaceKind::Verge | SurfaceKind::Grass => [114, 146, 92],
        SurfaceKind::DrivewayApron => [172, 168, 160],
        SurfaceKind::ParkingLot => [88, 92, 98],
        SurfaceKind::RetainingWall => [138, 132, 124],
        SurfaceKind::Plaza => [204, 194, 176],
        SurfaceKind::BikeLane => [62, 148, 98],
        SurfaceKind::Median => [124, 138, 114],
        SurfaceKind::Handrail => [31, 35, 40],
    };
    pack_rgba(rgb)
}

fn material_id_for(kind: SurfaceKind) -> u8 {
    kind as u8
}

/// Geometric level of detail emitted by S9 mesh generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreetscapeLod {
    /// Full detail: per-strip carriageways, gutters, curb faces, block/exterior sidewalks,
    /// curb ramps, driveways, parking lots, retaining walls, and cambered road markings.
    Near,
    /// Mid-range detail: flat carriageway polygons, junction pads, and flat sidewalks/blocks
    /// (no vertical curb faces, ramps, driveways, or markings).
    Far,
    /// Horizon detail: simplified carriageway + junction polygons only.
    Coarse,
}

#[derive(Clone, Copy)]
struct ClipVert {
    pos: [f64; 3],
    sem: VertexSemantics,
}

fn lerp_clip_vert(a: ClipVert, b: ClipVert, t: f64) -> ClipVert {
    let tf = t as f32;
    let mut sem = a.sem;
    sem.uv = [
        a.sem.uv[0] + (b.sem.uv[0] - a.sem.uv[0]) * tf,
        a.sem.uv[1] + (b.sem.uv[1] - a.sem.uv[1]) * tf,
    ];
    sem.wheel_path_coord = a.sem.wheel_path_coord + (b.sem.wheel_path_coord - a.sem.wheel_path_coord) * tf;
    sem.stop_line_dist_m = a.sem.stop_line_dist_m + (b.sem.stop_line_dist_m - a.sem.stop_line_dist_m) * tf;
    sem.gutter_dist_m = a.sem.gutter_dist_m + (b.sem.gutter_dist_m - a.sem.gutter_dist_m) * tf;
    ClipVert {
        pos: [
            a.pos[0] + (b.pos[0] - a.pos[0]) * t,
            a.pos[1] + (b.pos[1] - a.pos[1]) * t,
            a.pos[2] + (b.pos[2] - a.pos[2]) * t,
        ],
        sem,
    }
}

/// Exact Sutherland-Hodgman 2D polygon clip against half-plane `eval(v) >= 0`.
fn clip_poly_halfplane(poly: &[ClipVert], eval: impl Fn(ClipVert) -> f64) -> Vec<ClipVert> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n + 2);
    let mut prev = poly[n - 1];
    let mut d_prev = eval(prev);
    for &curr in poly {
        let d_curr = eval(curr);
        let in_prev = d_prev >= -1e-9;
        let in_curr = d_curr >= -1e-9;
        if in_curr {
            if !in_prev {
                let denom = d_prev - d_curr;
                let t = if denom.abs() > 1e-12 { (d_prev / denom).clamp(0.0, 1.0) } else { 0.5 };
                out.push(lerp_clip_vert(prev, curr, t));
            }
            out.push(curr);
        } else if in_prev {
            let denom = d_prev - d_curr;
            let t = if denom.abs() > 1e-12 { (d_prev / denom).clamp(0.0, 1.0) } else { 0.5 };
            out.push(lerp_clip_vert(prev, curr, t));
        }
        prev = curr;
        d_prev = d_curr;
    }
    out
}

/// Clip a 3D triangle strictly to the 128 m tile rectangle `[x0..x1] x [z0..z1]`,
/// snapping border coordinates cleanly to 1 mm precision so neighboring tiles weld with 0 gap.
/// When `target_tile` is `Some(tk)`, triangles outside `tk` are skipped immediately and only
/// tile `tk` is emitted (0 wasted halo work / 0 wasted RAM during Phase II per-tile cooks).
fn emit_clipped_tri_to_tiles(
    builders: &mut BTreeMap<(i32, i32), TileBuilder>,
    pts: [[f64; 3]; 3],
    rgba: u32,
    kind: SurfaceKind,
    sems: [VertexSemantics; 3],
    target_tile: Option<(i32, i32)>,
) {
    let min_x = pts[0][0].min(pts[1][0]).min(pts[2][0]);
    let max_x = pts[0][0].max(pts[1][0]).max(pts[2][0]);
    let min_z = pts[0][2].min(pts[1][2]).min(pts[2][2]);
    let max_z = pts[0][2].max(pts[1][2]).max(pts[2][2]);
    let tx0 = (min_x / TILE_M).floor() as i32;
    let tx1 = ((max_x - 1e-7) / TILE_M).floor() as i32;
    let tz0 = (min_z / TILE_M).floor() as i32;
    let tz1 = ((max_z - 1e-7) / TILE_M).floor() as i32;

    if let Some((kx, kz)) = target_tile {
        if kx < tx0 || kx > tx1 || kz < tz0 || kz > tz1 {
            return;
        }
    }

    // Fast path: triangle lies completely inside a single 128 m tile.
    if tx0 == tx1 && tz0 == tz1 {
        let key = (tx0, tz0);
        builders
            .entry(key)
            .or_insert_with(|| TileBuilder::new(key))
            .push_tri(pts, rgba, kind, sems);
        return;
    }

    let base = [
        ClipVert { pos: pts[0], sem: sems[0] },
        ClipVert { pos: pts[1], sem: sems[1] },
        ClipVert { pos: pts[2], sem: sems[2] },
    ];
    let (rz0, rz1, rx0, rx1) = if let Some((kx, kz)) = target_tile {
        (kz, kz, kx, kx)
    } else {
        (tz0, tz1, tx0, tx1)
    };
    for tz in rz0..=rz1 {
        let z0 = tz as f64 * TILE_M;
        let z1 = z0 + TILE_M;
        for tx in rx0..=rx1 {
            let x0 = tx as f64 * TILE_M;
            let x1 = x0 + TILE_M;
            let p = clip_poly_halfplane(&base, |v| v.pos[0] - x0);
            let p = clip_poly_halfplane(&p, |v| x1 - v.pos[0]);
            let p = clip_poly_halfplane(&p, |v| v.pos[2] - z0);
            let mut p = clip_poly_halfplane(&p, |v| z1 - v.pos[2]);
            if p.len() < 3 {
                continue;
            }
            // Snap exact border vertices to 1 mm grid so adjacent tile edges weld bit-for-bit.
            for v in &mut p {
                if (v.pos[0] - x0).abs() < 1e-5 { v.pos[0] = x0; }
                if (v.pos[0] - x1).abs() < 1e-5 { v.pos[0] = x1; }
                if (v.pos[2] - z0).abs() < 1e-5 { v.pos[2] = z0; }
                if (v.pos[2] - z1).abs() < 1e-5 { v.pos[2] = z1; }
                v.pos[1] = (v.pos[1] * 1000.0).round() * 0.001;
            }
            let key = (tx, tz);
            let b = builders.entry(key).or_insert_with(|| TileBuilder::new(key));
            for i in 1..(p.len() - 1) {
                b.push_tri(
                    [p[0].pos, p[i].pos, p[i + 1].pos],
                    rgba,
                    kind,
                    [p[0].sem, p[i].sem, p[i + 1].sem],
                );
            }
        }
    }
}

/// Build S9 welded 128 m tile meshes at Near detail + `VertexSemantics` + `LowerClearanceZone`s.
pub fn build_meshes(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    access: &AccessAndRoadsideLayout,
    contract: &StreetContract,
    heights: &HeightSolution,
    terrain: &dyn ElevationSampler,
    handoff: &mut StructuresHandoff,
) -> MeshWorld {
    build_meshes_lod(
        net,
        sections,
        jlayout,
        blocks,
        access,
        contract,
        heights,
        terrain,
        handoff,
        StreetscapeLod::Near,
    )
}

/// Build S9 welded 128 m tile-clipped meshes at the requested `StreetscapeLod` (`Near`, `Far`, `Coarse`).
pub fn build_meshes_lod(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    access: &AccessAndRoadsideLayout,
    contract: &StreetContract,
    heights: &HeightSolution,
    terrain: &dyn ElevationSampler,
    handoff: &mut StructuresHandoff,
    lod: StreetscapeLod,
) -> MeshWorld {
    build_meshes_lod_with_paving(
        net, sections, jlayout, blocks, access, contract, heights, terrain, handoff, lod, None,
    )
}

/// Build S9 welded 128 m tile-clipped meshes at `lod`, optionally packing resolved 3-tier
/// `--real-paving` materials and per-block slab variation into `VertexSemantics`.
#[allow(clippy::too_many_arguments)]
pub fn build_meshes_lod_with_paving(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    access: &AccessAndRoadsideLayout,
    contract: &StreetContract,
    heights: &HeightSolution,
    terrain: &dyn ElevationSampler,
    handoff: &mut StructuresHandoff,
    lod: StreetscapeLod,
    paving: Option<&ResolvedPavingPlan>,
) -> MeshWorld {
    build_meshes_lod_full(
        net,
        sections,
        jlayout,
        blocks,
        access,
        contract,
        heights,
        terrain,
        handoff,
        lod,
        paving,
        &crate::switchback::SwitchbackLayout::default(),
    )
}

/// Build S9 welded 128 m tile-clipped meshes at `lod` with resolved `--real-paving` materials
/// and optional universal Z-style switchback shells, curved retaining walls & teardrop terraces.
#[allow(clippy::too_many_arguments)]
pub fn build_meshes_lod_full(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    access: &AccessAndRoadsideLayout,
    contract: &StreetContract,
    heights: &HeightSolution,
    terrain: &dyn ElevationSampler,
    handoff: &mut StructuresHandoff,
    lod: StreetscapeLod,
    paving: Option<&ResolvedPavingPlan>,
    switchbacks: &crate::switchback::SwitchbackLayout,
) -> MeshWorld {
    build_meshes_lod_full_for_tile(
        net,
        sections,
        jlayout,
        blocks,
        access,
        contract,
        heights,
        terrain,
        handoff,
        lod,
        paving,
        switchbacks,
        None,
    )
}

/// Internal S9 entry point supporting optional `target_tile` culling for Phase II per-tile cooks:
/// when `target_tile` is `Some(tk)`, only elements intersecting `tk` (+ seam margin) are meshed
/// and only `tk`'s `StreetscapeTileMesh` is emitted — bit-identical to full-halo meshing on `tk`
/// while avoiding ~85–95% wasted halo triangulation and RAM!
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_meshes_lod_full_for_tile(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    access: &AccessAndRoadsideLayout,
    contract: &StreetContract,
    heights: &HeightSolution,
    terrain: &dyn ElevationSampler,
    handoff: &mut StructuresHandoff,
    lod: StreetscapeLod,
    paving: Option<&ResolvedPavingPlan>,
    switchbacks: &crate::switchback::SwitchbackLayout,
    target_tile: Option<(i32, i32)>,
) -> MeshWorld {
    let mut builders: BTreeMap<(i32, i32), TileBuilder> = BTreeMap::new();
    let target_rect: Option<(P2, P2)> = target_tile.map(|(kx, kz)| {
        let x0 = kx as f64 * TILE_M;
        let z0 = kz as f64 * TILE_M;
        ([x0, z0], [x0 + TILE_M, z0 + TILE_M])
    });
    let hits_target = |bb: (P2, P2), margin: f64| -> bool {
        target_rect.is_none_or(|tr| crate::geom2d::bboxes_overlap(bb, tr, margin))
    };
    let corridor_paving = |ci: usize| -> Option<ResolvedPaving> {
        paving.and_then(|plan| plan.corridors.get(ci).copied())
    };
    let junction_paving = |ji: usize| -> Option<ResolvedPaving> {
        paving.and_then(|plan| plan.junctions.get(ji).copied())
    };
    let stamp_paving = |sem: &mut VertexSemantics, kind: SurfaceKind, rp_opt: Option<ResolvedPaving>| {
        if let Some(rp) = rp_opt {
            apply_to_semantics(sem, kind, rp);
        }
    };
    macro_rules! emit_tri {
        ($pts:expr, $rgba:expr, $kind:expr, $sems:expr) => {
            emit_clipped_tri_to_tiles(&mut builders, $pts, $rgba, $kind, $sems, target_tile);
        };
    }

    let rule_metrics = mesh_rule_metrics(&contract.rulebook_id);

    // Pre-collect red-curb daylighting/no-stopping kerb segments and no-park polygons with AABBs
    // (filtered to target tile) so BOTH `CurbFace` and `CurbTop` shade crisply across the full
    // AB 413 20 ft (6.096 m) corner daylighting zone and surveyed red-curb zones!
    let red_curb_polys: Vec<((P2, P2), &[P2])> = contract
        .parking_map
        .no_park_masks
        .iter()
        .filter(|m| m.reason == NoParkReason::RedCurbDaylighting)
        .filter_map(|m| {
            let bb = crate::geom2d::bbox(&m.polygon_2d);
            hits_target(bb, 1.0).then_some((bb, m.polygon_2d.as_slice()))
        })
        .collect();
    let red_curb_segs: Vec<((P2, P2), &[P2])> = contract
        .markings
        .iter()
        .filter(|m| m.kind == crate::contract::MarkingKind::RedCurbPaint && m.points.len() >= 2)
        .filter_map(|m| {
            let bb = crate::geom2d::bbox(&m.points);
            hits_target(bb, 1.0).then_some((bb, m.points.as_slice()))
        })
        .collect();
    let red_curb_tol = (heights.curb_height_m * 1.45).max(0.18);
    let is_red_curb_pt = |p: P2| -> bool {
        let pbb = (p, p);
        if red_curb_segs.iter().any(|&(sbb, sp)| {
            crate::geom2d::bboxes_overlap(pbb, sbb, red_curb_tol)
                && sp
                    .windows(2)
                    .any(|w| crate::geom2d::project_point_to_segment(p, w[0], w[1]).2 <= red_curb_tol)
        }) {
            return true;
        }
        red_curb_polys.iter().any(|&(rbb, rp)| {
            crate::geom2d::bboxes_overlap(pbb, rbb, 0.0) && point_in_polygon(p, rp)
        })
    };
    // Collect emitted `SurfaceKind::Median` polygons (per level) so Step 5 pavement markings
    // clip cleanly against raised medians instead of painting crosswalks/stripes across them.
    let mut median_polys: Vec<(i8, (P2, P2), Vec<P2>)> = Vec::new();

    // Precompute exact 3D curb-cut geometry for every carved ground driveway (Near LOD only)
    // so `CurbFace`, `CurbTop`, `Sidewalk`, and `DrivewayApron` share bit-identical stations,
    // cutter footprints, and welded vertices with zero overlaps or cracks!
    struct CarvedDrivewayGeom {
        d_idx: usize,
        s_tip_lo: f64,
        s_wing_lo: f64,
        s_throat_lo: f64,
        s_throat_hi: f64,
        s_wing_hi: f64,
        s_tip_hi: f64,
        stations: Vec<f64>,
        idx_tl: usize,
        idx_th: usize,
        front_pts: Vec<P2>,
        mid_pts: Vec<P2>,
        back_pts: Vec<P2>,
        cutter_poly: Vec<P2>,
        cutter_bbox: (P2, P2),
        tip_lo: Option<(Vec<P2>, [P2; 4])>,
        tip_hi: Option<(Vec<P2>, [P2; 4])>,
    }
    let mut carved_geoms: Vec<CarvedDrivewayGeom> = Vec::new();
    let mut carved_by_edge: HashMap<(usize, i8), Vec<usize>> = HashMap::new();
    if lod == StreetscapeLod::Near {
        let mut by_edge_raw: BTreeMap<(usize, i8), Vec<usize>> = BTreeMap::new();
        for (di, d) in access.driveways.iter().enumerate() {
            if !d.carved {
                continue;
            }
            let Some(ci) = d.corridor_idx else { continue };
            if ci >= jlayout.trimmed_corridors.len() || ci >= sections.len() || d.side == 0 {
                continue;
            }
            by_edge_raw.entry((ci, d.side)).or_default().push(di);
        }
        for ((ci, side), mut d_indices) in by_edge_raw {
            d_indices.sort_by(|&a, &b| {
                access.driveways[a]
                    .s_wing_lo
                    .total_cmp(&access.driveways[b].s_wing_lo)
            });
            let tc = &jlayout.trimmed_corridors[ci];
            let sec = &sections[ci];
            let kerb_edge = if side > 0 { &tc.right_kerb_edge } else { &tc.left_kerb_edge };
            if kerb_edge.len() < 2 || !hits_target(crate::geom2d::bbox(kerb_edge), 8.0) {
                continue;
            }
            let cum = arc_lengths(kerb_edge);
            let kerb_len = *cum.last().unwrap_or(&0.0);
            let kerb_w = if side > 0 { sec.kerb_width_right_m } else { sec.kerb_width_left_m };
            let mut edge_cg_ids = Vec::with_capacity(d_indices.len());
            for (pos, &di) in d_indices.iter().enumerate() {
                let d = &access.driveways[di];
                let prev_hi = if pos > 0 {
                    access.driveways[d_indices[pos - 1]].s_wing_hi
                } else {
                    0.0
                };
                let next_lo = if pos + 1 < d_indices.len() {
                    access.driveways[d_indices[pos + 1]].s_wing_lo
                } else {
                    kerb_len
                };
                let s_tip_lo = (d.s_wing_lo - d.red_tip_m).max(prev_hi).max(0.0);
                let s_tip_hi = (d.s_wing_hi + d.red_tip_m).min(next_lo).min(kerb_len);
                let stations = crate::access::driveway_kerb_stations(
                    &cum,
                    d.s_wing_lo,
                    d.s_throat_lo,
                    d.s_throat_hi,
                    d.s_wing_hi,
                    1.5,
                );
                let idx_tl = stations
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        (**a - d.s_throat_lo).abs().total_cmp(&(**b - d.s_throat_lo).abs())
                    })
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let idx_th = stations
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        (**a - d.s_throat_hi).abs().total_cmp(&(**b - d.s_throat_hi).abs())
                    })
                    .map(|(i, _)| i)
                    .unwrap_or(stations.len().saturating_sub(1));
                if stations.len() < 3 || idx_tl == 0 || idx_th <= idx_tl || idx_th >= stations.len() - 1 {
                    continue;
                }
                let sample_out_n = |s_val: f64| -> (P2, P2) {
                    let (kpt, tan) = crate::geom2d::sample_polyline(kerb_edge, &cum, s_val);
                    let mut on = if side > 0 { right_normal(tan) } else { crate::geom2d::left_normal(tan) };
                    if crate::geom2d::dot(on, d.outward_normal) < 0.0 {
                        on = [-on[0], -on[1]];
                    }
                    (kpt, on)
                };
                let mut front_pts = Vec::with_capacity(stations.len());
                let mut mid_pts = Vec::with_capacity(stations.len());
                let mut back_pts = Vec::with_capacity(stations.len());
                let mut front_pad = Vec::with_capacity(stations.len());
                for &sv in &stations {
                    let (kpt, on) = sample_out_n(sv);
                    front_pts.push(kpt);
                    mid_pts.push(add(kpt, scale(on, kerb_w)));
                    back_pts.push(add(kpt, scale(on, d.apron_depth_m)));
                    front_pad.push(add(kpt, scale(on, -0.02)));
                }
                let m = stations.len();
                let mut cutter_poly = Vec::with_capacity(m * 2 + 2);
                cutter_poly.extend_from_slice(&front_pad);
                cutter_poly.push(mid_pts[m - 1]);
                cutter_poly.extend(back_pts.iter().rev().copied());
                cutter_poly.push(mid_pts[0]);
                crate::geom2d::ensure_positive_winding(&mut cutter_poly);
                let mut cutter_bbox = crate::geom2d::bbox(&cutter_poly);

                let make_tip = |s_a: f64, s_b: f64| -> Option<(Vec<P2>, [P2; 4])> {
                    if s_b - s_a < 0.05 || kerb_w <= 0.02 {
                        return None;
                    }
                    let (fa, na) = sample_out_n(s_a);
                    let (fb, nb) = sample_out_n(s_b);
                    let ma = add(fa, scale(na, kerb_w));
                    let mb = add(fb, scale(nb, kerb_w));
                    let mut cpoly = vec![
                        add(fa, scale(na, -0.02)),
                        add(fb, scale(nb, -0.02)),
                        add(fb, scale(nb, kerb_w + 0.01)),
                        add(fa, scale(na, kerb_w + 0.01)),
                    ];
                    crate::geom2d::ensure_positive_winding(&mut cpoly);
                    Some((cpoly, [fa, fb, mb, ma]))
                };
                let tip_lo = make_tip(s_tip_lo, d.s_wing_lo);
                let tip_hi = make_tip(d.s_wing_hi, s_tip_hi);
                for t_opt in [&tip_lo, &tip_hi] {
                    if let Some((tp, _)) = t_opt {
                        let (tmn, tmx) = crate::geom2d::bbox(tp);
                        cutter_bbox.0[0] = cutter_bbox.0[0].min(tmn[0]);
                        cutter_bbox.0[1] = cutter_bbox.0[1].min(tmn[1]);
                        cutter_bbox.1[0] = cutter_bbox.1[0].max(tmx[0]);
                        cutter_bbox.1[1] = cutter_bbox.1[1].max(tmx[1]);
                    }
                }
                let cg_id = carved_geoms.len();
                carved_geoms.push(CarvedDrivewayGeom {
                    d_idx: di,
                    s_tip_lo,
                    s_wing_lo: d.s_wing_lo,
                    s_throat_lo: d.s_throat_lo,
                    s_throat_hi: d.s_throat_hi,
                    s_wing_hi: d.s_wing_hi,
                    s_tip_hi,
                    stations,
                    idx_tl,
                    idx_th,
                    front_pts,
                    mid_pts,
                    back_pts,
                    cutter_poly,
                    cutter_bbox,
                    tip_lo,
                    tip_hi,
                });
                edge_cg_ids.push(cg_id);
            }
            if !edge_cg_ids.is_empty() {
                carved_by_edge.insert((ci, side), edge_cg_ids);
            }
        }
    }

    // Precompute road polygon AABBs and deterministic priority ranks matching S3 seam clipping:
    //   1. 3+-leg junctions (descending by leg count, then polygon area)
    //   2. Corridors (descending by total carriageway polygon area)
    //   3. <=2-leg joints (descending by polygon area; already pinned bit-identically to their
    //      2 incident corridors along both leg mouths).
    // This strict acyclic order lets every seam-clipped corridor or junction pin boundary
    // vertices to its host's exact elevation (0.000 mm step) and blend smoothly inward!
    let corr_bboxes: Vec<(P2, P2)> = jlayout
        .trimmed_corridors
        .iter()
        .map(|tc| {
            let mut mn = [f64::INFINITY, f64::INFINITY];
            let mut mx = [f64::NEG_INFINITY, f64::NEG_INFINITY];
            for poly in tc.all_carriageway_polygons() {
                let (a, b) = crate::geom2d::bbox(poly);
                mn[0] = mn[0].min(a[0]);
                mn[1] = mn[1].min(a[1]);
                mx[0] = mx[0].max(b[0]);
                mx[1] = mx[1].max(b[1]);
            }
            (mn, mx)
        })
        .collect();
    let j_bboxes: Vec<(P2, P2)> = jlayout
        .junctions
        .iter()
        .map(|j| crate::geom2d::bbox(&j.polygon))
        .collect();

    let mut corr_order: Vec<usize> = (0..jlayout.trimmed_corridors.len()).collect();
    let corr_areas: Vec<f64> = jlayout
        .trimmed_corridors
        .iter()
        .map(|tc| {
            tc.all_carriageway_polygons()
                .map(|p| crate::geom2d::polygon_area(p))
                .sum()
        })
        .collect();
    corr_order.sort_by(|&a, &b| {
        corr_areas[b]
            .total_cmp(&corr_areas[a])
            .then_with(|| net.corridors[a].id.cmp(&net.corridors[b].id))
    });
    let mut corr_rank = vec![0usize; jlayout.trimmed_corridors.len()];
    for (r, &ci) in corr_order.iter().enumerate() {
        corr_rank[ci] = r;
    }

    let mut j_order: Vec<usize> = (0..jlayout.junctions.len()).collect();
    let j_areas: Vec<f64> = jlayout
        .junctions
        .iter()
        .map(|j| crate::geom2d::polygon_area(&j.polygon))
        .collect();
    j_order.sort_by(|&a, &b| {
        jlayout.junctions[b]
            .leg_mouths
            .len()
            .cmp(&jlayout.junctions[a].leg_mouths.len())
            .then_with(|| j_areas[b].total_cmp(&j_areas[a]))
            .then_with(|| {
                jlayout.junctions[a]
                    .cluster_id
                    .cmp(&jlayout.junctions[b].cluster_id)
            })
    });
    let mut j_rank = vec![0usize; jlayout.junctions.len()];
    for (r, &ji) in j_order.iter().enumerate() {
        j_rank[ji] = r;
    }

    // Precompute surviving curbed exterior corner fillet polylines for every ground junction
    // once (subdivided <= 1.5 m, pruned against ALL ground roads including `j.polygon` itself
    // and verified against `j.polygon`'s surviving boundary) so Step 1 seam pinning and Step 2
    // junction surface / curb emission evaluate the EXACT same geometry and heights!
    let seam_blend_dist = (heights.gutter_width_m * 3.0).max(heights.curb_height_m * 10.0);
    let curbed_fillet_polylines_by_j: Vec<Vec<Vec<P2>>> = jlayout
        .junctions
        .iter()
        .enumerate()
        .map(|(ji, j)| {
            let mut out: Vec<Vec<P2>> = Vec::new();
            if j.level_id != 0
                || j.polygon.len() < 3
                || heights.gutter_width_m <= 0.05
                || !hits_target(j_bboxes[ji], seam_blend_dist + 4.0)
            {
                return out;
            }
            let pt_on_any_ground_road = |p: P2, include_self: bool| -> bool {
                let pbb = (p, p);
                for (oji, oj) in jlayout.junctions.iter().enumerate() {
                    if (!include_self && oji == ji) || oj.level_id != 0 || oj.polygon.len() < 3 {
                        continue;
                    }
                    if crate::geom2d::bboxes_overlap(pbb, j_bboxes[oji], 0.05)
                        && point_in_polygon(p, &oj.polygon)
                    {
                        return true;
                    }
                }
                for (oci, otc) in jlayout.trimmed_corridors.iter().enumerate() {
                    if otc.level_id != 0 {
                        continue;
                    }
                    if crate::geom2d::bboxes_overlap(pbb, corr_bboxes[oci], 0.05)
                        && otc.all_carriageway_polygons().any(|poly| point_in_polygon(p, poly))
                    {
                        return true;
                    }
                }
                false
            };
            for fillet in &j.corner_fillets {
                if fillet.kerb_points.len() < 2
                    || fillet.leg_a >= j.leg_mouths.len()
                    || fillet.leg_b >= j.leg_mouths.len()
                {
                    continue;
                }
                let sa = &sections[j.leg_mouths[fillet.leg_a].corridor_idx];
                let sb = &sections[j.leg_mouths[fillet.leg_b].corridor_idx];
                if !sa.has_kerb || !sb.has_kerb {
                    continue;
                }
                let dense_pts = subdivide_polyline_edges(&fillet.kerb_points, 1.5);
                let mut run: Vec<P2> = Vec::new();
                for seg in dense_pts.windows(2) {
                    let (a, b) = (seg[0], seg[1]);
                    if crate::geom2d::dist(a, b) < 0.02 {
                        continue;
                    }
                    let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                    let q1 = [a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25];
                    let q3 = [a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75];
                    let on_bnd = crate::geom2d::distance_to_ring_boundary(mid, &j.polygon) <= 0.15
                        && crate::geom2d::distance_to_ring_boundary(q1, &j.polygon) <= 0.18
                        && crate::geom2d::distance_to_ring_boundary(q3, &j.polygon) <= 0.18;
                    if !on_bnd {
                        if run.len() >= 2 {
                            out.push(std::mem::take(&mut run));
                        } else {
                            run.clear();
                        }
                        continue;
                    }
                    let dir = normalize(sub(b, a));
                    let mut in_n = crate::geom2d::left_normal(dir);
                    if !point_in_polygon(add(mid, scale(in_n, 0.15)), &j.polygon) {
                        in_n = [-in_n[0], -in_n[1]];
                    }
                    let out_n = [-in_n[0], -in_n[1]];
                    let blocked = [q1, mid, q3].iter().any(|&pt| {
                        pt_on_any_ground_road(pt, false)
                            || [0.15, 0.35, 0.65].iter().any(|&off| {
                                pt_on_any_ground_road(add(pt, scale(out_n, off)), true)
                            })
                    });
                    if blocked {
                        if run.len() >= 2 {
                            out.push(std::mem::take(&mut run));
                        } else {
                            run.clear();
                        }
                    } else {
                        if run.is_empty() {
                            run.push(a);
                        }
                        run.push(b);
                    }
                }
                if run.len() >= 2 {
                    out.push(run);
                }
            }
            out
        })
        .collect();

    let eval_junction_raw_y = |ji: usize, p2: P2| -> f64 {
        let j = &jlayout.junctions[ji];
        for m in &j.leg_mouths {
            let (_, f, d) = crate::geom2d::project_point_to_segment(p2, m.left_pt, m.right_pt);
            if d <= 0.025 {
                let mc = &net.corridors[m.corridor_idx];
                let sec = &sections[m.corridor_idx];
                let tc = &jlayout.trimmed_corridors[m.corridor_idx];
                let s_pos = if m.at_start {
                    tc.trim_start_m
                } else {
                    (mc.length() - tc.trim_end_m).max(0.0)
                };
                let hl = (sec.carriageway_half_left_at(s_pos) * tc.left_scale).max(0.1);
                let hr = (sec.carriageway_half_right_at(s_pos) * tc.right_scale).max(0.1);
                let (base_l, base_r) = strip_carriageway_extents(sec);
                let flat_mw = !sec.has_kerb
                    && matches!(mc.highway.as_str(), "motorway" | "motorway_link");
                let eval_mouth_at_f = |f_val: f64| -> f64 {
                    let pt = [
                        m.left_pt[0] + (m.right_pt[0] - m.left_pt[0]) * f_val,
                        m.left_pt[1] + (m.right_pt[1] - m.left_pt[1]) * f_val,
                    ];
                    let u_val = if m.at_start {
                        f_val * (hl + hr) - hl
                    } else {
                        hr - f_val * (hl + hr)
                    };
                    let datum = if j.level_id == 0 {
                        terrain.sample_street_datum(pt[0], pt[1]) + heights.road_lift_m
                    } else {
                        let prof = &heights.profiles[m.corridor_idx];
                        let sm = if m.at_start {
                            prof.stations_s.first().copied().unwrap_or(0.0)
                        } else {
                            prof.stations_s.last().copied().unwrap_or(0.0)
                        };
                        prof.datum_at_s(sm)
                    };
                    if flat_mw {
                        datum
                    } else {
                        heights.cross_section_y_asym(datum, u_val, hl, hr, sec.has_kerb)
                    }
                };
                // On unclipped corridors, linearly interpolate between the enclosing strip
                // boundary endpoints (including crown `u = 0`) so even tile-border vertices
                // created on nonlinear terrain match the corridor's clipped edge to 0.000 mm!
                if !tc.seam_clipped {
                    let mut fs: Vec<f64> = vec![0.0, 1.0];
                    let map_f = |u_raw: f64| -> f64 {
                        let us = if u_raw >= 0.0 {
                            u_raw * (hr / base_r)
                        } else {
                            u_raw * (hl / base_l)
                        };
                        if m.at_start {
                            ((us + hl) / (hl + hr)).clamp(0.0, 1.0)
                        } else {
                            ((hr - us) / (hl + hr)).clamp(0.0, 1.0)
                        }
                    };
                    fs.push(map_f(0.0));
                    for st in &sec.strips {
                        if st.kind.is_carriageway() {
                            fs.push(map_f(st.u_lo));
                            fs.push(map_f(st.u_hi));
                        }
                    }
                    fs.sort_by(|a, b| a.total_cmp(b));
                    let mut fa = 0.0;
                    let mut fb = 1.0;
                    for w in fs.windows(2) {
                        if f >= w[0] - 1e-6 && f <= w[1] + 1e-6 && w[1] > w[0] + 1e-6 {
                            fa = w[0];
                            fb = w[1];
                            break;
                        }
                    }
                    let t = ((f - fa) / (fb - fa).max(1e-9)).clamp(0.0, 1.0);
                    let ya = eval_mouth_at_f(fa);
                    let yb = eval_mouth_at_f(fb);
                    return ya + (yb - ya) * t;
                }
                return eval_mouth_at_f(f);
            }
        }
        let is_all_flat_mw = j.level_id == 0
            && !j.leg_mouths.is_empty()
            && j.leg_mouths.iter().all(|m| {
                let c = &net.corridors[m.corridor_idx];
                let s = &sections[m.corridor_idx];
                !s.has_kerb && matches!(c.highway.as_str(), "motorway" | "motorway_link")
            });
        if is_all_flat_mw {
            return terrain.sample_street_datum(p2[0], p2[1]) + heights.road_lift_m;
        }
        let base_y = heights.junction_surface_y_exact(j, p2, terrain, net, sections, jlayout);
        let fillets = &curbed_fillet_polylines_by_j[ji];
        if j.level_id == 0 && !fillets.is_empty() {
            let mut d_f = f64::INFINITY;
            for fpts in fillets {
                for seg in fpts.windows(2) {
                    d_f = d_f.min(crate::geom2d::project_point_to_segment(p2, seg[0], seg[1]).2);
                }
            }
            if d_f < heights.gutter_width_m {
                let t = (d_f / heights.gutter_width_m.max(1e-4)).clamp(0.0, 1.0);
                let g_invert =
                    terrain.sample_street_datum(p2[0], p2[1]) + heights.road_lift_m - heights.gutter_depth_m;
                return g_invert + (base_y - g_invert) * t;
            }
        }
        base_y
    };

    let eval_corridor_raw_y = |ci: usize, p2: P2| -> f64 {
        if let Some(sb) = switchbacks.for_corridor(ci) {
            let (sp, up) = sb.station_and_offset(p2);
            let d_v = sb.datum_at(p2, sp, terrain, heights.road_lift_m);
            return heights.cross_section_y(d_v, up, sb.carriageway_half_w, true);
        }
        let tc = &jlayout.trimmed_corridors[ci];
        let c = &net.corridors[ci];
        let sec = &sections[ci];
        let prof = &heights.profiles[ci];
        let flat_mw = !sec.has_kerb && matches!(c.highway.as_str(), "motorway" | "motorway_link");
        let s0 = tc.trim_start_m;
        // When `tc` is unclipped and `p2` lies directly on its emitted outer kerb span `(a, b)`,
        // linearly interpolate `(y_a, y_b)` along that exact emitted edge so even long spans on
        // curved terrain match `tc`'s triangle edge to 0.000 mm!
        if !tc.seam_clipped && tc.centerline.len() >= 2 {
            let cum_h = arc_lengths(&tc.centerline);
            for (is_right, edge) in [(false, &tc.left_kerb_edge), (true, &tc.right_kerb_edge)] {
                if edge.len() != tc.centerline.len() {
                    continue;
                }
                for i in 0..edge.len() - 1 {
                    let (_, t, d) = crate::geom2d::project_point_to_segment(p2, edge[i], edge[i + 1]);
                    if d <= 0.06 {
                        let eval_end = |idx: usize| -> f64 {
                            let pt = edge[idx];
                            let d_v = if c.level_id == 0 {
                                terrain.sample_street_datum(pt[0], pt[1]) + heights.road_lift_m
                            } else {
                                prof.datum_at_s(cum_h[idx])
                            };
                            if flat_mw {
                                d_v
                            } else {
                                let hl = (sec.carriageway_half_left_at(s0 + cum_h[idx]) * tc.left_scale).max(0.1);
                                let hr = (sec.carriageway_half_right_at(s0 + cum_h[idx]) * tc.right_scale).max(0.1);
                                heights.cross_section_y_asym(d_v, if is_right { hr } else { -hl }, hl, hr, sec.has_kerb)
                            }
                        };
                        let ya = eval_end(i);
                        let yb = eval_end(i + 1);
                        return ya + (yb - ya) * t;
                    }
                }
            }
        }
        let (sp, up) = project_point_to_polyline(p2, &tc.centerline)
            .map(|(s, u, _, _)| (s, u))
            .unwrap_or((0.0, 0.0));
        let d_v = if c.level_id == 0 {
            terrain.sample_street_datum(p2[0], p2[1]) + heights.road_lift_m
        } else {
            prof.datum_at_s(sp)
        };
        if flat_mw {
            d_v
        } else {
            let hl = (sec.carriageway_half_left_at(s0 + sp) * tc.left_scale).max(0.1);
            let hr = (sec.carriageway_half_right_at(s0 + sp) * tc.right_scale).max(0.1);
            heights.cross_section_y_asym(d_v, up, hl, hr, sec.has_kerb)
        }
    };

    // Unified smooth seam blender: pins vertices within 4 cm of a higher-priority host road
    // boundary to `y_host` (0.000 mm step!) and smoothly transitions back to `y_own` over
    // `seam_blend_dist` so clipped seams never create steep carriageway triangles either.
    let blend_to_host = |level_id: i8, p2: P2, y_own: f64, host_opt: Option<(P2, f64, f64)>| -> f64 {
        let Some((q_host, d_host, y_host)) = host_opt else {
            return y_own;
        };
        if d_host >= seam_blend_dist {
            return y_own;
        }
        let y_host_rel = if level_id == 0 {
            y_host + (terrain.sample_street_datum(p2[0], p2[1]) - terrain.sample_street_datum(q_host[0], q_host[1]))
        } else {
            y_host
        };
        if d_host <= 0.04 {
            return y_host_rel;
        }
        let u = ((d_host - 0.04) / (seam_blend_dist - 0.04).max(0.1)).clamp(0.0, 1.0);
        let smooth = u * u * (3.0 - 2.0 * u);
        y_host_rel + (y_own - y_host_rel) * smooth
    };

    let find_best_corridor_host = |ci: usize, p2: P2, local_js: &[usize], local_cs: &[usize]| -> Option<(P2, f64, f64)> {
        let mut best: Option<(P2, f64, f64)> = None;
        for &ji in local_js {
            let (q, d) = closest_point_on_ring(p2, &jlayout.junctions[ji].polygon);
            if d < seam_blend_dist && best.is_none_or(|b| d < b.1 - 1e-4) {
                best = Some((q, d, eval_junction_raw_y(ji, q)));
            }
        }
        for &hci in local_cs {
            for poly in jlayout.trimmed_corridors[hci].all_carriageway_polygons() {
                let (q, d) = closest_point_on_ring(p2, poly);
                if d < seam_blend_dist && best.is_none_or(|b| d < b.1 - 1e-4) {
                    best = Some((q, d, eval_corridor_raw_y(hci, q)));
                }
            }
        }
        let _ = ci;
        best
    };

    // 1. Trimmed corridor carriageways (emitted per S2 strip so lane_id, UV, wheel_path_coord,
    //    gutter_dist_m, and stop_line_dist_m are 100% exact per vertex!).
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if tc.centerline.len() < 2
            || tc.carriageway_polygon.len() < 3
            || !hits_target(corr_bboxes[tc.corridor_idx], 2.0)
        {
            continue;
        }
        let prof = &heights.profiles[tc.corridor_idx];
        let cum = arc_lengths(&tc.centerline);
        let total_len = *cum.last().unwrap_or(&0.0);
        let seed_base = (c.id & 0xFFFF_FFFF) as u32;
        let c_paving = corridor_paving(tc.corridor_idx);

        // Populate LowerClearanceZone for ground corridors (Near LOD only; avoids duplicates).
        if lod == StreetscapeLod::Near && c.level_id == 0 {
            let mid_y = prof.datum_at_s(total_len * 0.5);
            for poly in tc.all_carriageway_polygons() {
                handoff.lower_clearance_zones.push(LowerClearanceZone {
                    level_id: 0,
                    polygon_xz: poly.clone(),
                    surface_y: mid_y,
                    required_headroom_m: heights.headroom_local_m,
                    forbid_columns: true,
                });
            }
        }

        // Universal Z-style switchback corridors are emitted in Step 1b below from exact
        // concentric `i_overlay` rounded shells, curved retaining walls & teardrop terraces;
        // standalone `highway=steps` corridors are emitted as 3D stepped stairways in Step 1c.
        if switchbacks.for_corridor(tc.corridor_idx).is_some()
            || switchbacks.is_stairway_corridor(tc.corridor_idx)
        {
            continue;
        }

        if lod != StreetscapeLod::Near {
            // Far/Coarse LOD: single clean triangulated carriageway polygon(s) per corridor.
            let rgba = color_for_surface(SurfaceKind::Asphalt);
            for poly in tc.all_carriageway_polygons() {
                let (verts, tris) = triangulate_polygon(poly, &[]);
                for tri in tris {
                    let pts = tri.map(|vi| {
                        let p = verts[vi];
                        let y = if let Some((s_proj, _, _, _)) = project_point_to_polyline(p, &tc.centerline) {
                            prof.datum_at_s(s_proj)
                        } else {
                            terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m
                        };
                        [p[0], y, p[1]]
                    });
                    let lvl_flag = if c.level_id > 0 {
                        sem_flags::ELEVATED
                    } else if c.level_id < 0 {
                        sem_flags::UNDERGROUND
                    } else {
                        0
                    };
                    let sems = tri.map(|vi| {
                        let mut sem = VertexSemantics {
                            surface_kind: SurfaceKind::Asphalt as u8,
                            material_id: material_id_for(SurfaceKind::Asphalt),
                            lane_id: 0,
                            uv: [verts[vi][0] as f32, verts[vi][1] as f32],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: -1.0,
                            wear_seed: seed_base,
                            flags: lvl_flag,
                        };
                        stamp_paving(&mut sem, SurfaceKind::Asphalt, c_paving);
                        sem
                    });
                    emit_tri!(pts, rgba, SurfaceKind::Asphalt, sems);
                }
            }
            continue;
        }

        // Compute shared clamped station vectors once per corridor so every strip quad
        // stays strictly collinear and convex inside `[left_kerb_edge, right_kerb_edge]`.
        let s0 = tc.trim_start_m;
        let station_vecs = crate::geom2d::offset_station_vecs(
            &tc.centerline,
            |ds| sec.carriageway_half_left_at(s0 + ds) * tc.left_scale,
            |ds| sec.carriageway_half_right_at(s0 + ds) * tc.right_scale,
        );
        // Pre-filter higher-priority same-level road hosts once for any seam-clipped corridor
        // (3+-leg junctions + higher-area corridors) so seam vertices weld to 0.000 mm!
        let (local_host_js, local_host_cs): (Vec<usize>, Vec<usize>) = if tc.seam_clipped {
            let cbb = corr_bboxes[tc.corridor_idx];
            let ljs: Vec<usize> = jlayout
                .junctions
                .iter()
                .enumerate()
                .filter(|&(ji, j)| {
                    let is_own_j = j.leg_mouths.iter().any(|m| m.corridor_idx == tc.corridor_idx);
                    j.level_id == c.level_id
                        && j.polygon.len() >= 3
                        && (j.leg_mouths.len() >= 3 || is_own_j)
                        && crate::geom2d::bboxes_overlap(cbb, j_bboxes[ji], seam_blend_dist + 0.1)
                })
                .map(|(ji, _)| ji)
                .collect();
            let my_rank = corr_rank[tc.corridor_idx];
            let lcs: Vec<usize> = jlayout
                .trimmed_corridors
                .iter()
                .enumerate()
                .filter(|&(oci, otc)| {
                    oci != tc.corridor_idx
                        && otc.level_id == c.level_id
                        && corr_rank[oci] < my_rank
                        && otc.carriageway_polygon.len() >= 3
                        && crate::geom2d::bboxes_overlap(cbb, corr_bboxes[oci], seam_blend_dist + 0.1)
                })
                .map(|(oci, _)| oci)
                .collect();
            (ljs, lcs)
        } else {
            (Vec::new(), Vec::new())
        };
        let (base_l, base_r) = strip_carriageway_extents(sec);

        // Precompute shared longitudinal `s`-breaks across ALL carriageway strips of an unclipped
        // corridor (from dashed bikeway conflict zones + raised median bullnoses) so adjacent
        // `Gutter`, `BikeLane`, `Asphalt`, and `Median` strips split at identical stations with
        // ZERO T-junction hairline seams on curved SF terrain!
        let mut corr_shared_breaks: Vec<f64> = Vec::new();
        if !tc.seam_clipped {
            let cz_len = rule_metrics.conflict_zone_m;
            let dash_m = rule_metrics.dotted_line_m.max(0.5);
            let gap_m = rule_metrics.dotted_gap_m.max(0.5);
            let period = dash_m + gap_m;
            let n_segs_c = tc.centerline.len().saturating_sub(1);
            for st in sec.strips.iter().filter(|s| s.kind.is_carriageway()) {
                if st.kind == StripKind::BikeOnly
                    && c.level_id == 0
                    && total_len >= cz_len * 1.65
                {
                    let mut ranges = Vec::new();
                    if st.direction >= 0 && tc.trim_end_m > 0.1 {
                        ranges.push(((total_len - cz_len).max(0.0), total_len));
                    }
                    if st.direction <= 0 && tc.trim_start_m > 0.1 {
                        ranges.push((0.0, cz_len.min(total_len)));
                    }
                    for (z0, z1) in ranges {
                        corr_shared_breaks.push(z0);
                        corr_shared_breaks.push(z1);
                        let n_p = ((z1 - z0).max(0.0) / period).ceil() as usize;
                        for k in 0..=n_p {
                            let base = z0 + (k as f64) * period;
                            for cand in [base, base + dash_m] {
                                if cand > z0 + 1e-3 && cand < z1 - 1e-3 {
                                    corr_shared_breaks.push(cand);
                                }
                            }
                        }
                    }
                }
                let is_med = matches!(
                    st.kind,
                    StripKind::Median | StripKind::RefugeIsland | StripKind::TransitPlatform
                );
                if is_med && sec.has_kerb && n_segs_c > 0 {
                    let s0_span = cum[1] - cum[0];
                    let nl0 = (heights.curb_height_m * 0.6).min(0.25 * s0_span);
                    if nl0 > 1e-3 && cum[0] + nl0 < cum[1] - 1e-3 {
                        corr_shared_breaks.push(cum[0] + nl0);
                    }
                    let last_span = cum[n_segs_c] - cum[n_segs_c - 1];
                    let nl1 = (heights.curb_height_m * 0.6).min(0.25 * last_span);
                    if nl1 > 1e-3 && cum[n_segs_c] - nl1 > cum[n_segs_c - 1] + 1e-3 {
                        corr_shared_breaks.push(cum[n_segs_c] - nl1);
                    }
                }
            }
            corr_shared_breaks.sort_by(|x, y| x.total_cmp(y));
            corr_shared_breaks.dedup_by(|x, y| (*x - *y).abs() < 1e-3);
        }

        // For seam-clipped corridors, precompute clipped strip boundary vertices so adjacent
        // `Gutter`, `BikeLane`, and `Asphalt` strips weld vertex-for-vertex with zero T-junctions.
        let mut seam_clip_pins: Vec<P2> = Vec::new();
        if tc.seam_clipped {
            let n_segs_c = tc.centerline.len().saturating_sub(1);
            for st in sec.strips.iter().filter(|s| s.kind.is_carriageway()) {
                let scale_u_p = |u: f64, ds: f64| -> f64 {
                    if u >= 0.0 {
                        u * (sec.carriageway_half_right_at(s0 + ds) * tc.right_scale / base_r)
                    } else {
                        u * (sec.carriageway_half_left_at(s0 + ds) * tc.left_scale / base_l)
                    }
                };
                let spans_p: Vec<(f64, f64)> = if st.u_lo < -0.05 && st.u_hi > 0.05 {
                    vec![(st.u_lo, 0.0), (0.0, st.u_hi)]
                } else {
                    vec![(st.u_lo, st.u_hi)]
                };
                for (su_lo, su_hi) in spans_p {
                    let elo: Vec<P2> = tc
                        .centerline
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| add(p, scale(station_vecs[i], scale_u_p(su_lo, cum[i]))))
                        .collect();
                    let ehi: Vec<P2> = tc
                        .centerline
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| add(p, scale(station_vecs[i], scale_u_p(su_hi, cum[i]))))
                        .collect();
                    for i in 0..n_segs_c {
                        let mut q2 = vec![elo[i], elo[i + 1], ehi[i + 1], ehi[i]];
                        crate::geom2d::ensure_positive_winding(&mut q2);
                        for clip_poly in tc.all_carriageway_polygons() {
                            for cl in crate::geom2d::poly_intersection(&q2, clip_poly) {
                                seam_clip_pins.extend_from_slice(&cl.outer);
                                for h in &cl.holes {
                                    seam_clip_pins.extend_from_slice(h);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Emit carriageway strips between `[-carriage_left, +carriage_right]`.
        let mut lane_counter: u16 = 0;
        for strip in sec.strips.iter().filter(|s| s.kind.is_carriageway()) {
            let is_lane = strip.kind.is_drivable_motor_lane();
            let lane_id = if is_lane {
                lane_counter += 1;
                lane_counter
            } else {
                0
            };
            let skind = match strip.kind {
                StripKind::Gutter => SurfaceKind::Gutter,
                StripKind::BikeOnly => SurfaceKind::BikeLane,
                StripKind::Median | StripKind::RefugeIsland => SurfaceKind::Median,
                StripKind::TransitPlatform => SurfaceKind::Sidewalk,
                StripKind::SpiralDivider => SurfaceKind::CurbTop,
                StripKind::SharedStreet => SurfaceKind::Plaza,
                _ => SurfaceKind::Asphalt,
            };
            let is_raised_median = matches!(
                strip.kind,
                StripKind::Median | StripKind::RefugeIsland | StripKind::TransitPlatform
            );
            let median_lift = if is_raised_median && sec.has_kerb {
                heights.curb_height_m
            } else {
                0.0
            };
            let strip_paving = if is_raised_median {
                c_paving.map(|mut rp| {
                    if let Some((mp, mc)) = crate::paving_material::median_paving_override(
                        &c.name,
                        &contract.rulebook_id,
                    ) {
                        rp.sidewalk = mp;
                        rp.curb = mc;
                        rp.sidewalk_tier = ResolutionTier::RegionalOverlay;
                        rp.curb_tier = ResolutionTier::RegionalOverlay;
                    }
                    rp
                })
            } else {
                c_paving
            };
            let rgba = color_for_surface(skind);
            let strip_seed = seed_base ^ (strip.ordinal as u32).wrapping_mul(0x9e3779b9);

            // Compute left/right edges scaled smoothly with any S2 taper along `s`!
            // Normalise against actual carriageway strip extents `(base_l, base_r)` rather than
            // `sec.carriage_left_m / right_m` (which S2 `WidthChange` tapers decrement while
            // leaving strip coordinates at full width!).
            let scale_u = |u: f64, ds: f64| -> f64 {
                if u >= 0.0 {
                    u * (sec.carriageway_half_right_at(s0 + ds) * tc.right_scale / base_r)
                } else {
                    u * (sec.carriageway_half_left_at(s0 + ds) * tc.left_scale / base_l)
                }
            };
            // Split any carriageway strip straddling the crown `u = 0` (1-, 3-, 5-lane roads!)
            // into left and right halves `[u_lo, 0.0]` and `[0.0, u_hi]` so corridor quads follow
            // the exact V-shaped carriageway crown instead of cutting a flat chord below it!
            let sub_spans: Vec<(f64, f64, f32, f32)> = if strip.u_lo < -0.05 && strip.u_hi > 0.05 {
                let w_tot = (strip.u_hi - strip.u_lo).max(1e-4);
                let w_mid = (-1.0 + 2.0 * (0.0 - strip.u_lo) / w_tot) as f32;
                vec![(strip.u_lo, 0.0, -1.0, w_mid), (0.0, strip.u_hi, w_mid, 1.0)]
            } else {
                vec![(strip.u_lo, strip.u_hi, -1.0, 1.0)]
            };
            let has_taper = !sec.tapers.is_empty();
            // Dashed green bikeway conflict zone intervals along `s` near intersections
            // (CA MUTCD Sec. 9E.02 / SF SFMTA: dashed green paint over daylighting approach).
            let conflict_ranges: Vec<(f64, f64)> = if strip.kind == StripKind::BikeOnly
                && c.level_id == 0
                && !tc.seam_clipped
                && total_len >= rule_metrics.conflict_zone_m * 1.65
            {
                let cz = rule_metrics.conflict_zone_m;
                let mut r = Vec::new();
                if strip.direction >= 0 && tc.trim_end_m > 0.1 {
                    r.push(((total_len - cz).max(0.0), total_len));
                }
                if strip.direction <= 0 && tc.trim_start_m > 0.1 {
                    r.push((0.0, cz.min(total_len)));
                }
                r
            } else {
                Vec::new()
            };
            let n_segs = tc.centerline.len().saturating_sub(1);
            for (su_lo, su_hi, wheel_lo, wheel_hi) in sub_spans {
                let edge_lo: Vec<P2> = tc
                    .centerline
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| add(p, scale(station_vecs[i], scale_u(su_lo, cum[i]))))
                    .collect();
                let edge_hi: Vec<P2> = tc
                    .centerline
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| add(p, scale(station_vecs[i], scale_u(su_hi, cum[i]))))
                    .collect();
                let is_outer_lo = (su_lo - strip.u_lo).abs() < 1e-6;
                let is_outer_hi = (su_hi - strip.u_hi).abs() < 1e-6;
                // Real Caltrans Type A2-6 battered concrete curb profile (`~1.5 in` = `0.25 * curb_h`
                // lateral batter) for raised medians/islands: single-valued height field across
                // 128 m tile seams, watertight to adjacent asphalt and junction mouths, strictly `ny > 0`!
                let med_batter_u = if median_lift > 0.01 && !tc.seam_clipped {
                    (heights.curb_height_m * 0.25).min((su_hi - su_lo) * 0.15)
                } else {
                    0.0
                };
                let top_su_lo = if is_outer_lo { su_lo + med_batter_u } else { su_lo };
                let top_su_hi = if is_outer_hi { su_hi - med_batter_u } else { su_hi };
                let top_edge_lo: Vec<P2> = if med_batter_u > 1e-4 {
                    tc.centerline
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| add(p, scale(station_vecs[i], scale_u(top_su_lo, cum[i]))))
                        .collect()
                } else {
                    Vec::new()
                };
                let top_edge_hi: Vec<P2> = if med_batter_u > 1e-4 {
                    tc.centerline
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| add(p, scale(station_vecs[i], scale_u(top_su_hi, cum[i]))))
                        .collect()
                } else {
                    Vec::new()
                };

                for i in 0..n_segs {
                    let sa = cum[i];
                    let sb = cum[i + 1];
                    let da = prof.datum_at_s(sa);
                    let db = prof.datum_at_s(sb);
                    let u_lo_a = scale_u(su_lo, sa);
                    let u_hi_a = scale_u(su_hi, sa);
                    let u_lo_b = scale_u(su_lo, sb);
                    let u_hi_b = scale_u(su_hi, sb);
                    let hl_a = sec.carriageway_half_left_at(s0 + sa) * tc.left_scale;
                    let hr_a = sec.carriageway_half_right_at(s0 + sa) * tc.right_scale;
                    let hl_b = sec.carriageway_half_left_at(s0 + sb) * tc.left_scale;
                    let hr_b = sec.carriageway_half_right_at(s0 + sb) * tc.right_scale;

                    let half_for = |u: f64, hl: f64, hr: f64| if u >= 0.0 { hr } else { hl };
                    let gutter_dist = |u: f64, hl: f64, hr: f64| -> f32 {
                        let h = half_for(u, hl, hr);
                        (h - u.abs()).max(0.0) as f32
                    };

                    let datum_at = |p2: P2, fallback_d: f64| -> f64 {
                        if c.level_id == 0 {
                            terrain.sample_street_datum(p2[0], p2[1]) + heights.road_lift_m
                        } else {
                            fallback_d
                        }
                    };
                    let flat_motorway = !sec.has_kerb && matches!(c.highway.as_str(), "motorway" | "motorway_link");
                    let eval_y = |p2: P2, fallback_d: f64, u_val: f64, hl: f64, hr: f64| -> f64 {
                        let d = datum_at(p2, fallback_d);
                        if flat_motorway {
                            d
                        } else {
                            heights.cross_section_y_asym(d, u_val, hl, hr, sec.has_kerb)
                        }
                    };
                    let y00_base = eval_y(edge_lo[i], da, u_lo_a, hl_a, hr_a);
                    let y01_base = eval_y(edge_hi[i], da, u_hi_a, hl_a, hr_a);
                    let y10_base = eval_y(edge_lo[i + 1], db, u_lo_b, hl_b, hr_b);
                    let y11_base = eval_y(edge_hi[i + 1], db, u_hi_b, hl_b, hr_b);
                    let p00 = [edge_lo[i][0], y00_base + median_lift, edge_lo[i][1]];
                    let p01 = [edge_hi[i][0], y01_base + median_lift, edge_hi[i][1]];
                    let p10 = [edge_lo[i + 1][0], y10_base + median_lift, edge_lo[i + 1][1]];
                    let p11 = [edge_hi[i + 1][0], y11_base + median_lift, edge_hi[i + 1][1]];

                    let stop_dist = |s_val: f64| -> f32 {
                        if !is_lane {
                            return -1.0;
                        }
                        let d_end = if strip.direction >= 0 { total_len - s_val } else { s_val };
                        d_end.max(0.0) as f32
                    };

                    let lvl_flag = if c.level_id > 0 {
                        sem_flags::ELEVATED
                    } else if c.level_id < 0 {
                        sem_flags::UNDERGROUND
                    } else {
                        0
                    };
                    let base_flags = lvl_flag
                        | (if has_taper || strip.kind == StripKind::AccelerationLane {
                            sem_flags::TAPER
                        } else {
                            0
                        })
                        | (if strip.kind == StripKind::TransitPlatform {
                            sem_flags::BUS_STOP
                        } else {
                            0
                        })
                        | (if skind == SurfaceKind::Gutter { sem_flags::LOW_SPOT } else { 0 })
                        | (if strip.kind != StripKind::Parking { sem_flags::NO_PARK_ZONE } else { 0 });

                    let make_sem_for = |kind_val: SurfaceKind, s_val: f64, u_val: f64, wheel: f32, g_dist: f32| {
                        let mut sem = VertexSemantics {
                            surface_kind: kind_val as u8,
                            material_id: material_id_for(kind_val),
                            lane_id,
                            uv: [s_val as f32, u_val as f32],
                            wheel_path_coord: if is_lane { wheel } else { -2.0 },
                            stop_line_dist_m: stop_dist(s_val),
                            gutter_dist_m: g_dist,
                            wear_seed: strip_seed,
                            flags: base_flags,
                        };
                        stamp_paving(&mut sem, kind_val, strip_paving);
                        sem
                    };
                    let make_sem = |s_val: f64, u_val: f64, wheel: f32, g_dist: f32| {
                        make_sem_for(skind, s_val, u_val, wheel, g_dist)
                    };

                    let s00 = make_sem(sa, u_lo_a, wheel_lo, gutter_dist(u_lo_a, hl_a, hr_a));
                    let s01 = make_sem(sa, u_hi_a, wheel_hi, gutter_dist(u_hi_a, hl_a, hr_a));
                    let s10 = make_sem(sb, u_lo_b, wheel_lo, gutter_dist(u_lo_b, hl_b, hr_b));
                    let s11 = make_sem(sb, u_hi_b, wheel_hi, gutter_dist(u_hi_b, hl_b, hr_b));

                    if tc.seam_clipped {
                        let start_mouth = (
                            tc.left_kerb_edge.first().copied(),
                            tc.right_kerb_edge.first().copied(),
                        );
                        let end_mouth = (
                            tc.left_kerb_edge.last().copied(),
                            tc.right_kerb_edge.last().copied(),
                        );
                        let on_corridor_mouth = |a: P2, b: P2| -> bool {
                            for (ma, mb) in [start_mouth, end_mouth] {
                                if let (Some(p0), Some(p1)) = (ma, mb) {
                                    if crate::geom2d::project_point_to_segment(a, p0, p1).2 <= 0.03
                                        && crate::geom2d::project_point_to_segment(b, p0, p1).2 <= 0.03
                                    {
                                        return true;
                                    }
                                }
                            }
                            false
                        };
                        let mut quad2d = vec![edge_lo[i], edge_lo[i + 1], edge_hi[i + 1], edge_hi[i]];
                        crate::geom2d::ensure_positive_winding(&mut quad2d);
                        for clip_poly in tc.all_carriageway_polygons() {
                            for clipped in crate::geom2d::poly_intersection(&quad2d, clip_poly) {
                                if matches!(
                                    strip.kind,
                                    StripKind::Median
                                        | StripKind::RefugeIsland
                                        | StripKind::TransitPlatform
                                        | StripKind::SpiralDivider
                                ) && clipped.outer.len() >= 3
                                {
                                    median_polys.push((
                                        c.level_id,
                                        crate::geom2d::bbox(&clipped.outer),
                                        clipped.outer.clone(),
                                    ));
                                }
                                // Never insert midpoint T-junction vertices on start/end junction mouths:
                                // `subdivide_j_ring` pins junction mouths strictly at strip boundaries
                                // (`u_lo`/`u_hi`/`u=0`), so skipping mouth subdivision keeps seam-clipped
                                // corridors watertight to 0.000 mm with adjacent junction pads!
                                let mut sub_outer = Vec::with_capacity(clipped.outer.len() * 2);
                                let cn = clipped.outer.len();
                                for k in 0..cn {
                                    let a = clipped.outer[k];
                                    let b = clipped.outer[(k + 1) % cn];
                                    let is_mouth = on_corridor_mouth(a, b);
                                    if is_mouth {
                                        sub_outer.push(a);
                                        continue;
                                    }
                                    let mut on_edge: Vec<(f64, P2)> = Vec::new();
                                    for &pin in &seam_clip_pins {
                                        let (q, t, d) = crate::geom2d::project_point_to_segment(pin, a, b);
                                        if d <= 0.004 && t > 1e-4 && t < 1.0 - 1e-4 {
                                            on_edge.push((t, q));
                                        }
                                    }
                                    on_edge.sort_by(|x, y| x.0.total_cmp(&y.0));
                                    let mut chain = Vec::with_capacity(on_edge.len() + 2);
                                    chain.push(a);
                                    for (_, pt) in on_edge {
                                        if dist(*chain.last().unwrap(), pt) > 1e-3 && dist(pt, b) > 1e-3 {
                                            chain.push(pt);
                                        }
                                    }
                                    chain.push(b);
                                    for span in chain.windows(2) {
                                        let (p0, p1) = (span[0], span[1]);
                                        sub_outer.push(p0);
                                        let elen = dist(p0, p1);
                                        if elen > 2.5 {
                                            let steps = (elen / 2.5).ceil() as usize;
                                            for s in 1..steps {
                                                let t = s as f64 / steps as f64;
                                                sub_outer.push([
                                                    p0[0] + (p1[0] - p0[0]) * t,
                                                    p0[1] + (p1[1] - p0[1]) * t,
                                                ]);
                                            }
                                        }
                                    }
                                }
                                let sub_holes: Vec<Vec<P2>> = clipped
                                    .holes
                                    .iter()
                                    .map(|h| subdivide_ring_with_pins(h, 2.5, &seam_clip_pins))
                                    .collect();
                                let (cv, ct) = triangulate_polygon(&sub_outer, &sub_holes);
                                for tri in ct {
                                    let pts = tri.map(|vi| {
                                        let p2 = cv[vi];
                                        let (sp, up) = project_point_to_polyline(p2, &tc.centerline)
                                            .map(|(s, u, _, _)| (s, u))
                                            .unwrap_or((sa, u_lo_a));
                                        let d_v = if c.level_id == 0 {
                                            terrain.sample_street_datum(p2[0], p2[1]) + heights.road_lift_m
                                        } else {
                                            prof.datum_at_s(sp)
                                        };
                                        let y_own = if flat_motorway {
                                            d_v
                                        } else {
                                            let hl_v = (sec.carriageway_half_left_at(s0 + sp) * tc.left_scale).max(0.1);
                                            let hr_v = (sec.carriageway_half_right_at(s0 + sp) * tc.right_scale).max(0.1);
                                            heights.cross_section_y_asym(d_v, up, hl_v, hr_v, sec.has_kerb)
                                        };
                                        let host = find_best_corridor_host(
                                            tc.corridor_idx,
                                            p2,
                                            &local_host_js,
                                            &local_host_cs,
                                        );
                                        let y_v = blend_to_host(c.level_id, p2, y_own, host) + median_lift;
                                        [p2[0], y_v, p2[1]]
                                    });
                                    let sems = tri.map(|vi| {
                                        let p2 = cv[vi];
                                        let (sp, up) = project_point_to_polyline(p2, &tc.centerline)
                                            .map(|(s, u, _, _)| (s, u))
                                            .unwrap_or((sa, u_lo_a));
                                        let h_v = if up >= 0.0 {
                                            sec.carriageway_half_right_at(s0 + sp)
                                        } else {
                                            sec.carriageway_half_left_at(s0 + sp)
                                        };
                                        let w_mid = (strip.u_lo + strip.u_hi) * 0.5;
                                        let w_half = ((strip.u_hi - strip.u_lo) * 0.5).max(0.1);
                                        let wheel = ((up - w_mid) / w_half).clamp(-1.0, 1.0) as f32;
                                        make_sem(sp, up, wheel, (h_v - up.abs()).max(0.0) as f32)
                                    });
                                    emit_tri!(pts, rgba, skind, sems);
                                }
                            }
                        }
                    } else {
                        if matches!(
                            strip.kind,
                            StripKind::Median
                                | StripKind::RefugeIsland
                                | StripKind::TransitPlatform
                                | StripKind::SpiralDivider
                        ) {
                            let mut mq = vec![edge_lo[i], edge_lo[i + 1], edge_hi[i + 1], edge_hi[i]];
                            crate::geom2d::ensure_positive_winding(&mut mq);
                            median_polys.push((c.level_id, crate::geom2d::bbox(&mq), mq));
                        }
                        // Dashed green bikeway conflict zone near intersections: alternate green
                        // `BikeLane` and dark `Asphalt` spans using Rulebook dotted-line cadence!
                        let active_cz = conflict_ranges
                            .iter()
                            .copied()
                            .find(|&(z0, z1)| sb > z0 + 1e-3 && sa < z1 - 1e-3);
                        if let Some((z0, z1)) = active_cz {
                            let dash_m = rule_metrics.dotted_line_m.max(0.5);
                            let gap_m = rule_metrics.dotted_gap_m.max(0.5);
                            let period = dash_m + gap_m;
                            let mut breaks = vec![sa, sb];
                            if z0 > sa + 1e-3 && z0 < sb - 1e-3 {
                                breaks.push(z0);
                            }
                            if z1 > sa + 1e-3 && z1 < sb - 1e-3 {
                                breaks.push(z1);
                            }
                            let k_start = (((sa - z0).max(0.0)) / period).floor() as i64;
                            let k_end = (((sb - z0).min(z1 - z0).max(0.0)) / period).ceil() as i64;
                            for k in k_start..=k_end {
                                let base = z0 + (k as f64) * period;
                                for cand in [base, base + dash_m] {
                                    if cand > sa + 1e-3 && cand < sb - 1e-3 && cand >= z0 && cand <= z1 {
                                        breaks.push(cand);
                                    }
                                }
                            }
                            for &sb_extra in &corr_shared_breaks {
                                if sb_extra > sa + 1e-3 && sb_extra < sb - 1e-3 {
                                    breaks.push(sb_extra);
                                }
                            }
                            breaks.sort_by(|x, y| x.total_cmp(y));
                            breaks.dedup_by(|x, y| (*x - *y).abs() < 1e-3);
                            let span_s = (sb - sa).max(1e-6);
                            for sw in breaks.windows(2) {
                                let (s_a, s_b) = (sw[0], sw[1]);
                                let s_mid = 0.5 * (s_a + s_b);
                                let in_cz = s_mid >= z0 && s_mid <= z1;
                                let is_green = if in_cz {
                                    ((s_mid - z0).rem_euclid(period)) < dash_m
                                } else {
                                    true
                                };
                                let seg_kind = if is_green { SurfaceKind::BikeLane } else { SurfaceKind::Asphalt };
                                let seg_rgba = color_for_surface(seg_kind);
                                let ta = ((s_a - sa) / span_s).clamp(0.0, 1.0);
                                let tb = ((s_b - sa) / span_s).clamp(0.0, 1.0);
                                let lerp2 = |a: P2, b: P2, t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                                let elo_a = lerp2(edge_lo[i], edge_lo[i + 1], ta);
                                let ehi_a = lerp2(edge_hi[i], edge_hi[i + 1], ta);
                                let elo_b = lerp2(edge_lo[i], edge_lo[i + 1], tb);
                                let ehi_b = lerp2(edge_hi[i], edge_hi[i + 1], tb);
                                let ula = u_lo_a + (u_lo_b - u_lo_a) * ta;
                                let uha = u_hi_a + (u_hi_b - u_hi_a) * ta;
                                let ulb = u_lo_a + (u_lo_b - u_lo_a) * tb;
                                let uhb = u_hi_a + (u_hi_b - u_hi_a) * tb;
                                let hla = hl_a + (hl_b - hl_a) * ta;
                                let hra = hr_a + (hr_b - hr_a) * ta;
                                let hlb = hl_a + (hl_b - hl_a) * tb;
                                let hrb = hr_a + (hr_b - hr_a) * tb;
                                let da_i = da + (db - da) * ta;
                                let db_i = da + (db - da) * tb;
                                let q00 = [elo_a[0], eval_y(elo_a, da_i, ula, hla, hra), elo_a[1]];
                                let q01 = [ehi_a[0], eval_y(ehi_a, da_i, uha, hla, hra), ehi_a[1]];
                                let q10 = [elo_b[0], eval_y(elo_b, db_i, ulb, hlb, hrb), elo_b[1]];
                                let q11 = [ehi_b[0], eval_y(ehi_b, db_i, uhb, hlb, hrb), ehi_b[1]];
                                let qs00 = make_sem_for(seg_kind, s_a, ula, wheel_lo, gutter_dist(ula, hla, hra));
                                let qs01 = make_sem_for(seg_kind, s_a, uha, wheel_hi, gutter_dist(uha, hla, hra));
                                let qs10 = make_sem_for(seg_kind, s_b, ulb, wheel_lo, gutter_dist(ulb, hlb, hrb));
                                let qs11 = make_sem_for(seg_kind, s_b, uhb, wheel_hi, gutter_dist(uhb, hlb, hrb));
                                emit_tri!([q00, q10, q11], seg_rgba, seg_kind, [qs00, qs10, qs11]);
                                emit_tri!([q00, q11, q01], seg_rgba, seg_kind, [qs00, qs11, qs01]);
                            }
                        } else if med_batter_u > 1e-4 {
                            // Raised concrete median/island with Caltrans Type A2-6 battered curb
                            // sides and beveled start/end bullnoses (welded 0.000 mm to adjacent
                            // asphalt and junction mouths, single-valued height across tile seams!).
                            let nose_len = (heights.curb_height_m * 0.6).min(0.25 * (sb - sa));
                            let u_tlo_a = scale_u(top_su_lo, sa);
                            let u_thi_a = scale_u(top_su_hi, sa);
                            let u_tlo_b = scale_u(top_su_lo, sb);
                            let u_thi_b = scale_u(top_su_hi, sb);
                            let lift_at = |s_val: f64| -> f64 {
                                let d_start = s_val;
                                let d_end = (total_len - s_val).max(0.0);
                                let f_s = if nose_len > 1e-3 { (d_start / nose_len).clamp(0.0, 1.0) } else { 1.0 };
                                let f_e = if nose_len > 1e-3 { (d_end / nose_len).clamp(0.0, 1.0) } else { 1.0 };
                                median_lift * f_s.min(f_e)
                            };
                            let mut s_cuts = vec![sa, sb];
                            if i == 0 && nose_len > 1e-3 && sa + nose_len < sb - 1e-3 {
                                s_cuts.push(sa + nose_len);
                            }
                            if i + 1 == n_segs && nose_len > 1e-3 && sb - nose_len > sa + 1e-3 {
                                s_cuts.push(sb - nose_len);
                            }
                            for &sb_extra in &corr_shared_breaks {
                                if sb_extra > sa + 1e-3 && sb_extra < sb - 1e-3 {
                                    s_cuts.push(sb_extra);
                                }
                            }
                            s_cuts.sort_by(|x, y| x.total_cmp(y));
                            s_cuts.dedup_by(|x, y| (*x - *y).abs() < 1e-4);
                            let span_s = (sb - sa).max(1e-6);
                            let lerp2 = |a: P2, b: P2, t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                            for sw in s_cuts.windows(2) {
                                let (s_a, s_b) = (sw[0], sw[1]);
                                let ta = ((s_a - sa) / span_s).clamp(0.0, 1.0);
                                let tb = ((s_b - sa) / span_s).clamp(0.0, 1.0);
                                let la = lift_at(s_a);
                                let lb = lift_at(s_b);
                                let da_i = da + (db - da) * ta;
                                let db_i = da + (db - da) * tb;
                                let hla = hl_a + (hl_b - hl_a) * ta;
                                let hra = hr_a + (hr_b - hr_a) * ta;
                                let hlb = hl_a + (hl_b - hl_a) * tb;
                                let hrb = hr_a + (hr_b - hr_a) * tb;

                                let blo_a = lerp2(edge_lo[i], edge_lo[i + 1], ta);
                                let blo_b = lerp2(edge_lo[i], edge_lo[i + 1], tb);
                                let bhi_a = lerp2(edge_hi[i], edge_hi[i + 1], ta);
                                let bhi_b = lerp2(edge_hi[i], edge_hi[i + 1], tb);
                                let tlo_a = lerp2(top_edge_lo[i], top_edge_lo[i + 1], ta);
                                let tlo_b = lerp2(top_edge_lo[i], top_edge_lo[i + 1], tb);
                                let thi_a = lerp2(top_edge_hi[i], top_edge_hi[i + 1], ta);
                                let thi_b = lerp2(top_edge_hi[i], top_edge_hi[i + 1], tb);

                                let ula = u_lo_a + (u_lo_b - u_lo_a) * ta;
                                let ulb = u_lo_a + (u_lo_b - u_lo_a) * tb;
                                let uha = u_hi_a + (u_hi_b - u_hi_a) * ta;
                                let uhb = u_hi_a + (u_hi_b - u_hi_a) * tb;
                                let utla = u_tlo_a + (u_tlo_b - u_tlo_a) * ta;
                                let utlb = u_tlo_a + (u_tlo_b - u_tlo_a) * tb;
                                let utha = u_thi_a + (u_thi_b - u_thi_a) * ta;
                                let uthb = u_thi_a + (u_thi_b - u_thi_a) * tb;

                                let qt00 = [tlo_a[0], eval_y(tlo_a, da_i, utla, hla, hra) + la, tlo_a[1]];
                                let qt10 = [tlo_b[0], eval_y(tlo_b, db_i, utlb, hlb, hrb) + lb, tlo_b[1]];
                                let qt11 = [thi_b[0], eval_y(thi_b, db_i, uthb, hlb, hrb) + lb, thi_b[1]];
                                let qt01 = [thi_a[0], eval_y(thi_a, da_i, utha, hla, hra) + la, thi_a[1]];
                                let st00 = make_sem(s_a, utla, wheel_lo, gutter_dist(utla, hla, hra));
                                let st10 = make_sem(s_b, utlb, wheel_lo, gutter_dist(utlb, hlb, hrb));
                                let st11 = make_sem(s_b, uthb, wheel_hi, gutter_dist(uthb, hlb, hrb));
                                let st01 = make_sem(s_a, utha, wheel_hi, gutter_dist(utha, hla, hra));
                                emit_tri!([qt00, qt10, qt11], rgba, skind, [st00, st10, st11]);
                                emit_tri!([qt00, qt11, qt01], rgba, skind, [st00, st11, st01]);

                                if is_outer_lo {
                                    let qb00 = [blo_a[0], eval_y(blo_a, da_i, ula, hla, hra), blo_a[1]];
                                    let qb10 = [blo_b[0], eval_y(blo_b, db_i, ulb, hlb, hrb), blo_b[1]];
                                    let sb00 = make_sem(s_a, ula, wheel_lo, gutter_dist(ula, hla, hra));
                                    let sb10 = make_sem(s_b, ulb, wheel_lo, gutter_dist(ulb, hlb, hrb));
                                    emit_tri!([qb00, qb10, qt10], rgba, skind, [sb00, sb10, st10]);
                                    emit_tri!([qb00, qt10, qt00], rgba, skind, [sb00, st10, st00]);
                                }
                                if is_outer_hi {
                                    let qb01 = [bhi_a[0], eval_y(bhi_a, da_i, uha, hla, hra), bhi_a[1]];
                                    let qb11 = [bhi_b[0], eval_y(bhi_b, db_i, uhb, hlb, hrb), bhi_b[1]];
                                    let sb01 = make_sem(s_a, uha, wheel_hi, gutter_dist(uha, hla, hra));
                                    let sb11 = make_sem(s_b, uhb, wheel_hi, gutter_dist(uhb, hlb, hrb));
                                    emit_tri!([qt01, qt11, qb11], rgba, skind, [st01, st11, sb11]);
                                    emit_tri!([qt01, qb11, qb01], rgba, skind, [st01, sb11, sb01]);
                                }
                            }
                        } else {
                            let seg_breaks: Vec<f64> = corr_shared_breaks
                                .iter()
                                .copied()
                                .filter(|&sv| sv > sa + 1e-3 && sv < sb - 1e-3)
                                .collect();
                            if seg_breaks.is_empty() {
                                emit_tri!([p00, p10, p11], rgba, skind, [s00, s10, s11]);
                                emit_tri!([p00, p11, p01], rgba, skind, [s00, s11, s01]);
                            } else {
                                let mut cuts = Vec::with_capacity(seg_breaks.len() + 2);
                                cuts.push(sa);
                                cuts.extend(seg_breaks);
                                cuts.push(sb);
                                let span_s = (sb - sa).max(1e-6);
                                let lerp2 = |a: P2, b: P2, t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                                for sw in cuts.windows(2) {
                                    let (s_a, s_b) = (sw[0], sw[1]);
                                    let ta = ((s_a - sa) / span_s).clamp(0.0, 1.0);
                                    let tb = ((s_b - sa) / span_s).clamp(0.0, 1.0);
                                    let elo_a = lerp2(edge_lo[i], edge_lo[i + 1], ta);
                                    let ehi_a = lerp2(edge_hi[i], edge_hi[i + 1], ta);
                                    let elo_b = lerp2(edge_lo[i], edge_lo[i + 1], tb);
                                    let ehi_b = lerp2(edge_hi[i], edge_hi[i + 1], tb);
                                    let ula = u_lo_a + (u_lo_b - u_lo_a) * ta;
                                    let uha = u_hi_a + (u_hi_b - u_hi_a) * ta;
                                    let ulb = u_lo_a + (u_lo_b - u_lo_a) * tb;
                                    let uhb = u_hi_a + (u_hi_b - u_hi_a) * tb;
                                    let hla = hl_a + (hl_b - hl_a) * ta;
                                    let hra = hr_a + (hr_b - hr_a) * ta;
                                    let hlb = hl_a + (hl_b - hl_a) * tb;
                                    let hrb = hr_a + (hr_b - hr_a) * tb;
                                    let da_i = da + (db - da) * ta;
                                    let db_i = da + (db - da) * tb;
                                    let q00 = [elo_a[0], eval_y(elo_a, da_i, ula, hla, hra) + median_lift, elo_a[1]];
                                    let q01 = [ehi_a[0], eval_y(ehi_a, da_i, uha, hla, hra) + median_lift, ehi_a[1]];
                                    let q10 = [elo_b[0], eval_y(elo_b, db_i, ulb, hlb, hrb) + median_lift, elo_b[1]];
                                    let q11 = [ehi_b[0], eval_y(ehi_b, db_i, uhb, hlb, hrb) + median_lift, ehi_b[1]];
                                    let qs00 = make_sem(s_a, ula, wheel_lo, gutter_dist(ula, hla, hra));
                                    let qs01 = make_sem(s_a, uha, wheel_hi, gutter_dist(uha, hla, hra));
                                    let qs10 = make_sem(s_b, ulb, wheel_lo, gutter_dist(ulb, hlb, hrb));
                                    let qs11 = make_sem(s_b, uhb, wheel_hi, gutter_dist(uhb, hlb, hrb));
                                    emit_tri!([q00, q10, q11], rgba, skind, [qs00, qs10, qs11]);
                                    emit_tri!([q00, q11, q01], rgba, skind, [qs00, qs11, qs01]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Emit vertical kerb faces along left & right kerb edges on curbed ground corridors,
        // skipping any subdivided segment overlapping a junction, another ground carriageway,
        // a crosswalk, or (when seam-clipped) interior to a clipped-away edge.
        if sec.has_kerb && c.level_id == 0 {
            let kf_rgba = color_for_surface(SurfaceKind::CurbFace);
            let pt_in_or_near_road = |p: P2, margin: f64, include_self: bool| -> bool {
                let pbb = (p, p);
                for (ji, j) in jlayout.junctions.iter().enumerate() {
                    if j.level_id == 0
                        && j.polygon.len() >= 3
                        && crate::geom2d::bboxes_overlap(pbb, j_bboxes[ji], margin + 0.05)
                        && (point_in_polygon(p, &j.polygon)
                            || (margin > 0.0 && crate::geom2d::distance_to_ring_boundary(p, &j.polygon) <= margin))
                    {
                        return true;
                    }
                }
                for (oci, otc) in jlayout.trimmed_corridors.iter().enumerate() {
                    if (!include_self && otc.corridor_id == tc.corridor_id) || otc.level_id != 0 {
                        continue;
                    }
                    if !crate::geom2d::bboxes_overlap(pbb, corr_bboxes[oci], margin + 0.05) {
                        continue;
                    }
                    for poly in otc.all_carriageway_polygons() {
                        if point_in_polygon(p, poly)
                            || (margin > 0.0 && crate::geom2d::distance_to_ring_boundary(p, poly) <= margin)
                        {
                            return true;
                        }
                    }
                }
                for cw in &contract.pedestrian_graph.crosswalks {
                    if cw.level_id == 0 && cw.polygon_2d.len() >= 3 && point_in_polygon(p, &cw.polygon_2d) {
                        return true;
                    }
                }
                false
            };
            let seg_is_blocked = |a: P2, b: P2, side_k: usize| -> bool {
                let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                let q1 = [a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25];
                let q3 = [a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75];
                // Reject any curb face whose interior crosses/grazes another ground road,
                // junction mouth, or crosswalk (do NOT test mouth endpoints `a`/`b` because a
                // corridor's kerb naturally terminates on the adjacent junction's mouth corner!).
                if pt_in_or_near_road(mid, 0.25, false)
                    || pt_in_or_near_road(q1, 0.18, false)
                    || pt_in_or_near_road(q3, 0.18, false)
                {
                    return true;
                }
                let dir = normalize(sub(b, a));
                let in_n = if side_k == 1 { crate::geom2d::left_normal(dir) } else { right_normal(dir) };
                let out_n = if side_k == 1 { right_normal(dir) } else { crate::geom2d::left_normal(dir) };
                // Suppress tight 180-deg hairpin inner-kerb self-folds (e.g. Lombard St switchbacks)
                // where the offset polyline folds backward inside its own carriageway and flips
                // normals into the planter/hill.
                if tc.all_carriageway_polygons().any(|poly| {
                    (point_in_polygon(mid, poly)
                        && crate::geom2d::distance_to_ring_boundary(mid, poly) > 0.15)
                        || (point_in_polygon(add(mid, scale(out_n, 0.20)), poly)
                            && !point_in_polygon(add(mid, scale(in_n, 0.20)), poly))
                }) {
                    return true;
                }
                if [q1, mid, q3].iter().any(|&pt| {
                    [0.15, 0.35, 0.65].iter().any(|&off| {
                        pt_in_or_near_road(add(pt, scale(out_n, off)), 0.0, true)
                    })
                }) {
                    return true;
                }
                if tc.seam_clipped {
                    let near_bnd = |pt: P2| -> bool {
                        tc.all_carriageway_polygons()
                            .any(|poly| crate::geom2d::distance_to_ring_boundary(pt, poly) <= 0.15)
                    };
                    if !near_bnd(mid) || !near_bnd(q1) || !near_bnd(q3) {
                        return true;
                    }
                }
                false
            };
            for (side_k, kerb_pts) in [(0usize, &tc.left_kerb_edge), (1usize, &tc.right_kerb_edge)] {
                let side_i8: i8 = if side_k == 1 { 1 } else { -1 };
                let edge_cuts = carved_by_edge.get(&(tc.corridor_idx, side_i8));
                let kerb_cum = arc_lengths(kerb_pts);
                let dense_stations: Vec<f64> = if let Some(cut_ids) = edge_cuts {
                    let mut raw_s = kerb_cum.clone();
                    for &cg_id in cut_ids {
                        let cg = &carved_geoms[cg_id];
                        raw_s.extend_from_slice(&[
                            cg.s_tip_lo,
                            cg.s_wing_lo,
                            cg.s_throat_lo,
                            cg.s_throat_hi,
                            cg.s_wing_hi,
                            cg.s_tip_hi,
                        ]);
                    }
                    raw_s.sort_by(|x, y| x.total_cmp(y));
                    raw_s.dedup_by(|x, y| (*x - *y).abs() < 1e-4);
                    let mut out_s = Vec::with_capacity(raw_s.len() * 2);
                    for w in raw_s.windows(2) {
                        out_s.push(w[0]);
                        let span = w[1] - w[0];
                        if span > 1.5 {
                            let steps = (span / 1.5).ceil() as usize;
                            for k in 1..steps {
                                out_s.push(w[0] + span * (k as f64 / steps as f64));
                            }
                        }
                    }
                    if let Some(&last) = raw_s.last() {
                        out_s.push(last);
                    }
                    out_s
                } else {
                    let mut out_s = Vec::with_capacity(kerb_cum.len() * 2);
                    for w in kerb_cum.windows(2) {
                        out_s.push(w[0]);
                        let span = w[1] - w[0];
                        if span > 1.5 {
                            let steps = (span / 1.5).ceil() as usize;
                            for k in 1..steps {
                                out_s.push(w[0] + span * (k as f64 / steps as f64));
                            }
                        }
                    }
                    if let Some(&last) = kerb_cum.last() {
                        out_s.push(last);
                    }
                    out_s
                };
                let dense_kerb: Vec<P2> = dense_stations
                    .iter()
                    .map(|&sv| crate::geom2d::sample_polyline(kerb_pts, &kerb_cum, sv).0)
                    .collect();
                for wi in 0..dense_kerb.len().saturating_sub(1) {
                    let (mut a, mut b) = (dense_kerb[wi], dense_kerb[wi + 1]);
                    let (mut s_a, mut s_b) = (dense_stations[wi], dense_stations[wi + 1]);
                    let seg_len = crate::geom2d::dist(a, b);
                    if seg_len < 0.04 {
                        continue;
                    }
                    if seg_is_blocked(a, b, side_k) {
                        continue;
                    }
                    let s_mid = 0.5 * (s_a + s_b);
                    // Ensure vertical curb face normal `(b - a) x (+Y) = (-dz, dx)` points INTO
                    // the roadway on BOTH left and right sides of the corridor!
                    let dir = normalize(sub(b, a));
                    let in_n = if side_k == 1 { crate::geom2d::left_normal(dir) } else { right_normal(dir) };
                    let d = sub(b, a);
                    if (-d[1] * in_n[0] + d[0] * in_n[1]) < 0.0 {
                        std::mem::swap(&mut a, &mut b);
                        std::mem::swap(&mut s_a, &mut s_b);
                    }
                    let da = terrain.sample_street_datum(a[0], a[1]) + heights.road_lift_m;
                    let db = terrain.sample_street_datum(b[0], b[1]) + heights.road_lift_m;
                    let ya_bot = if tc.seam_clipped {
                        let host_a = find_best_corridor_host(tc.corridor_idx, a, &local_host_js, &local_host_cs);
                        blend_to_host(c.level_id, a, da - heights.gutter_depth_m, host_a)
                    } else {
                        da - heights.gutter_depth_m
                    };
                    let yb_bot = if tc.seam_clipped {
                        let host_b = find_best_corridor_host(tc.corridor_idx, b, &local_host_js, &local_host_cs);
                        blend_to_host(c.level_id, b, db - heights.gutter_depth_m, host_b)
                    } else {
                        db - heights.gutter_depth_m
                    };
                    let eval_cut_h = |s_val: f64| -> f64 {
                        if let Some(cut_ids) = edge_cuts {
                            for &cg_id in cut_ids {
                                let cg = &carved_geoms[cg_id];
                                if s_val >= cg.s_wing_lo - 1e-4 && s_val <= cg.s_wing_hi + 1e-4 {
                                    let drv = &access.driveways[cg.d_idx];
                                    let dep = if s_val <= cg.s_throat_lo {
                                        ((s_val - cg.s_wing_lo) / (cg.s_throat_lo - cg.s_wing_lo).max(1e-6))
                                            .clamp(0.0, 1.0)
                                    } else if s_val >= cg.s_throat_hi {
                                        ((cg.s_wing_hi - s_val) / (cg.s_wing_hi - cg.s_throat_hi).max(1e-6))
                                            .clamp(0.0, 1.0)
                                    } else {
                                        1.0
                                    };
                                    return drv.lip_height_m
                                        + (1.0 - dep) * (heights.curb_height_m - drv.lip_height_m).max(0.0);
                                }
                            }
                        }
                        heights.curb_height_m
                    };
                    let ha = eval_cut_h(s_a);
                    let hb = eval_cut_h(s_b);
                    let ya_top = (da - heights.gutter_depth_m) + ha;
                    let yb_top = (db - heights.gutter_depth_m) + hb;
                    let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                    let in_drv_red_tip = edge_cuts.is_some_and(|cut_ids| {
                        cut_ids.iter().any(|&cg_id| {
                            let cg = &carved_geoms[cg_id];
                            (s_mid >= cg.s_tip_lo - 1e-4 && s_mid <= cg.s_wing_lo - 1e-4)
                                || (s_mid >= cg.s_wing_hi + 1e-4 && s_mid <= cg.s_tip_hi + 1e-4)
                        })
                    });
                    let is_red = in_drv_red_tip || is_red_curb_pt(mid);
                    let flags = if is_red { sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE } else { 0 };
                    let rgba = if is_red { pack_rgba([206, 46, 42]) } else { kf_rgba };
                    let mut kf_paving = c_paving;
                    if let (Some(rp), Some((_, mc))) = (
                        kf_paving.as_mut(),
                        crate::paving_material::median_paving_override(&c.name, &contract.rulebook_id),
                    ) {
                        // Historic waterfront granite curbs along Embarcadero palm medians & bayfront.
                        rp.curb = mc;
                        rp.curb_tier = ResolutionTier::RegionalOverlay;
                    }
                    let sem_for = |s_val: f64, h: f32| {
                        let mut sem = VertexSemantics {
                            surface_kind: SurfaceKind::CurbFace as u8,
                            material_id: material_id_for(SurfaceKind::CurbFace),
                            lane_id: 0,
                            uv: [s_val as f32, h],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: 0.0,
                            wear_seed: seed_base ^ (side_k as u32),
                            flags,
                        };
                        stamp_paving(&mut sem, SurfaceKind::CurbFace, kf_paving);
                        sem
                    };
                    let pa_b = [a[0], ya_bot, a[1]];
                    let pb_b = [b[0], yb_bot, b[1]];
                    let pa_t = [a[0], ya_top, a[1]];
                    let pb_t = [b[0], yb_top, b[1]];
                    let sa_b = sem_for(s_a, 0.0);
                    let sb_b = sem_for(s_b, 0.0);
                    let sa_t = sem_for(s_a, ha as f32);
                    let sb_t = sem_for(s_b, hb as f32);
                    emit_tri!([pa_b, pb_b, pb_t], rgba, SurfaceKind::CurbFace, [sa_b, sb_b, sb_t]);
                    emit_tri!([pa_b, pb_t, pa_t], rgba, SurfaceKind::CurbFace, [sa_b, sb_t, sa_t]);
                }
            }
        }
    }

    // Helper: clip a polygon (with optional holes) against a `cell_m` grid (where `cell_m` divides
    // `TILE_M = 128 m`, e.g. `8.0 m` matching the 8 m DEM) BEFORE earcut triangulation.
    // For narrow `CurbTop` rings (~0.15 m wide × 100 m long), clipping into 8 m sub-cells makes
    // long cross-block chords mathematically impossible while keeping every vertex on exact tile
    // borders identical across tiles (0.000 m seam step!).
    let clip_poly_per_subcell =
        |outer: &[P2], holes: &[Vec<P2>], cell_m: f64| -> Vec<((i32, i32), Vec<P2>, Vec<Vec<P2>>)> {
            if outer.len() < 3 {
                return Vec::new();
            }
            let (mn, mx) = crate::geom2d::bbox(outer);
            if !hits_target((mn, mx), 1e-4) {
                return Vec::new();
            }
            let mut cx0 = (mn[0] / cell_m).floor() as i32;
            let mut cx1 = ((mx[0] - 1e-7) / cell_m).floor() as i32;
            let mut cz0 = (mn[1] / cell_m).floor() as i32;
            let mut cz1 = ((mx[1] - 1e-7) / cell_m).floor() as i32;
            if let Some((kx, kz)) = target_tile {
                let subs_per_tile = (TILE_M / cell_m).round().max(1.0) as i32;
                let tx_lo = kx * subs_per_tile;
                let tx_hi = (kx + 1) * subs_per_tile - 1;
                let tz_lo = kz * subs_per_tile;
                let tz_hi = (kz + 1) * subs_per_tile - 1;
                cx0 = cx0.max(tx_lo);
                cx1 = cx1.min(tx_hi);
                cz0 = cz0.max(tz_lo);
                cz1 = cz1.min(tz_hi);
                if cx0 > cx1 || cz0 > cz1 {
                    return Vec::new();
                }
            }
            if target_tile.is_none() && cx0 == cx1 && cz0 == cz1 {
                let tx = (((cx0 as f64 + 0.5) * cell_m) / TILE_M).floor() as i32;
                let tz = (((cz0 as f64 + 0.5) * cell_m) / TILE_M).floor() as i32;
                return vec![((tx, tz), outer.to_vec(), holes.to_vec())];
            }
            if target_tile.is_some()
                && cx0 == cx1
                && cz0 == cz1
                && mn[0] >= cx0 as f64 * cell_m
                && mx[0] <= (cx0 + 1) as f64 * cell_m
                && mn[1] >= cz0 as f64 * cell_m
                && mx[1] <= (cz0 + 1) as f64 * cell_m
            {
                let tx = (((cx0 as f64 + 0.5) * cell_m) / TILE_M).floor() as i32;
                let tz = (((cz0 as f64 + 0.5) * cell_m) / TILE_M).floor() as i32;
                return vec![((tx, tz), outer.to_vec(), holes.to_vec())];
            }
            let mut seg_boxes: Vec<[f64; 4]> = Vec::new();
            let push_ring_segs = |ring: &[P2], dst: &mut Vec<[f64; 4]>| {
                let n = ring.len();
                for i in 0..n {
                    let a = ring[i];
                    let b = ring[(i + 1) % n];
                    dst.push([a[0].min(b[0]), a[0].max(b[0]), a[1].min(b[1]), a[1].max(b[1])]);
                }
            };
            push_ring_segs(outer, &mut seg_boxes);
            let hole_boxes: Vec<([f64; 2], [f64; 2])> = holes
                .iter()
                .map(|h| {
                    push_ring_segs(h, &mut seg_boxes);
                    crate::geom2d::bbox(h)
                })
                .collect();
            let mut out = Vec::new();
            for cz in cz0..=cz1 {
                let z0 = cz as f64 * cell_m;
                let z1 = z0 + cell_m;
                let tz = ((z0 + z1) * 0.5 / TILE_M).floor() as i32;
                for cx in cx0..=cx1 {
                    let x0 = cx as f64 * cell_m;
                    let x1 = x0 + cell_m;
                    let tx = ((x0 + x1) * 0.5 / TILE_M).floor() as i32;
                    let touches_edge = seg_boxes.iter().any(|bb| {
                        bb[1] >= x0 - 1e-6 && bb[0] <= x1 + 1e-6 && bb[3] >= z0 - 1e-6 && bb[2] <= z1 + 1e-6
                    });
                    if !touches_edge {
                        let mid = [0.5 * (x0 + x1), 0.5 * (z0 + z1)];
                        if point_in_polygon(mid, outer) && !holes.iter().any(|h| point_in_polygon(mid, h)) {
                            out.push(((tx, tz), vec![[x0, z0], [x1, z0], [x1, z1], [x0, z1]], Vec::new()));
                        }
                        continue;
                    }
                    let clipped_outer = crate::geom2d::poly_clip_to_rect(outer, x0, z0, x1, z1);
                    if clipped_outer.is_empty() {
                        continue;
                    }
                    let cell_holes: Vec<Vec<P2>> = holes
                        .iter()
                        .zip(hole_boxes.iter())
                        .filter(|&(_, (hmn, hmx))| {
                            hmx[0] >= x0 - 1e-6
                                && hmn[0] <= x1 + 1e-6
                                && hmx[1] >= z0 - 1e-6
                                && hmn[1] <= z1 + 1e-6
                        })
                        .map(|(h, _)| h.clone())
                        .collect();
                    for shape in clipped_outer {
                        let final_shapes = if cell_holes.is_empty() {
                            vec![shape]
                        } else {
                            crate::geom2d::poly_difference(&shape.outer, &cell_holes)
                        };
                        for fs in final_shapes {
                            if fs.outer.len() >= 3 {
                                out.push(((tx, tz), fs.outer, fs.holes));
                            }
                        }
                    }
                }
            }
            out
        };

    // Helper: clip a polygon (with optional holes) against every overlapping 128 m tile BEFORE
    // earcut triangulation so vertices created on tile borders evaluate exact continuous elevation
    // (`junction_surface_y` / `eval_walk_y`) identically on both adjacent tiles (0.000 m seam step!).
    let clip_poly_per_tile = |outer: &[P2], holes: &[Vec<P2>]| -> Vec<((i32, i32), Vec<P2>, Vec<Vec<P2>>)> {
        if outer.len() < 3 {
            return Vec::new();
        }
        let (mn, mx) = crate::geom2d::bbox(outer);
        if !hits_target((mn, mx), 1e-4) {
            return Vec::new();
        }
        let tx0 = (mn[0] / TILE_M).floor() as i32;
        let tx1 = ((mx[0] - 1e-7) / TILE_M).floor() as i32;
        let tz0 = (mn[1] / TILE_M).floor() as i32;
        let tz1 = ((mx[1] - 1e-7) / TILE_M).floor() as i32;
        if let Some((kx, kz)) = target_tile {
            if kx < tx0 || kx > tx1 || kz < tz0 || kz > tz1 {
                return Vec::new();
            }
        }
        if tx0 == tx1 && tz0 == tz1 {
            return vec![((tx0, tz0), outer.to_vec(), holes.to_vec())];
        }
        let (rz0, rz1, rx0, rx1) = if let Some((kx, kz)) = target_tile {
            (kz, kz, kx, kx)
        } else {
            (tz0, tz1, tx0, tx1)
        };
        let mut out = Vec::new();
        for tz in rz0..=rz1 {
            let z0 = tz as f64 * TILE_M;
            let z1 = z0 + TILE_M;
            for tx in rx0..=rx1 {
                let x0 = tx as f64 * TILE_M;
                let x1 = x0 + TILE_M;
                let clipped_outer = crate::geom2d::poly_clip_to_rect(outer, x0, z0, x1, z1);
                for shape in clipped_outer {
                    let final_shapes = if holes.is_empty() {
                        vec![shape]
                    } else {
                        crate::geom2d::poly_difference(&shape.outer, holes)
                    };
                    for fs in final_shapes {
                        if fs.outer.len() >= 3 {
                            out.push(((tx, tz), fs.outer, fs.holes));
                        }
                    }
                }
            }
        }
        out
    };

    // 1b. Universal Z-style switchback carriageways, concentric curb rims, curved retaining walls,
    //     and watertight enclosed teardrop planter terraces.
    for sb in &switchbacks.corridors {
        let ci = sb.corridor_idx;
        if ci >= jlayout.trimmed_corridors.len() || ci >= net.corridors.len() {
            continue;
        }
        let tc = &jlayout.trimmed_corridors[ci];
        let c = &net.corridors[ci];
        let seed_base = (c.id & 0xFFFF_FFFF) as u32;
        let c_paving = corridor_paving(ci);
        let total_len = sb.stations_s.last().copied().unwrap_or(0.0);
        let asphalt_rgba = color_for_surface(SurfaceKind::Asphalt);
        let grass_rgba = color_for_surface(SurfaceKind::Grass);

        if lod != StreetscapeLod::Near {
            // Far / Coarse LOD: rounded switchback carriageway (+ terraces at Far LOD).
            for (tkey, po, ph) in clip_poly_per_subcell(&sb.carriageway_polygon, &[], 8.0) {
                let (verts, mut tris) = triangulate_polygon(&po, &ph);
                crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
                let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                for tri in tris {
                    let su = tri.map(|vi| sb.station_and_offset(verts[vi]));
                    let pts = [0, 1, 2].map(|k| {
                        let p = verts[tri[k]];
                        let (s_v, u_v) = su[k];
                        let d_v = sb.datum_at(p, s_v, terrain, heights.road_lift_m);
                        let y = heights.cross_section_y(d_v, u_v, sb.carriageway_half_w, true);
                        [p[0], (y * 1000.0).round() * 0.001, p[1]]
                    });
                    let sems = [0, 1, 2].map(|k| {
                        let (s_v, u_v) = su[k];
                        let mut sem = VertexSemantics {
                            surface_kind: SurfaceKind::Asphalt as u8,
                            material_id: material_id_for(SurfaceKind::Asphalt),
                            lane_id: 1,
                            uv: [s_v as f32, u_v as f32],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: -1.0,
                            wear_seed: seed_base,
                            flags: 0,
                        };
                        stamp_paving(&mut sem, SurfaceKind::Asphalt, c_paving);
                        sem
                    });
                    tb.push_tri(pts, asphalt_rgba, SurfaceKind::Asphalt, sems);
                }
            }
            if lod == StreetscapeLod::Far {
                for ter in &sb.terraces {
                    let ter_seed = (ter.id & 0xFFFF_FFFF) as u32;
                    for (tkey, po, ph) in clip_poly_per_subcell(&ter.polygon, &ter.holes, 8.0) {
                        let (verts, mut tris) = triangulate_polygon(&po, &ph);
                        crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
                        let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                        for tri in tris {
                            let pts = tri.map(|vi| {
                                let p = verts[vi];
                                let y = (ter.eval_y(p, terrain) * 1000.0).round() * 0.001;
                                [p[0], y, p[1]]
                            });
                            let sems = tri.map(|vi| VertexSemantics {
                                surface_kind: SurfaceKind::Grass as u8,
                                material_id: material_id_for(SurfaceKind::Grass),
                                lane_id: 0,
                                uv: [verts[vi][0] as f32, verts[vi][1] as f32],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: -1.0,
                                wear_seed: ter_seed,
                                flags: sem_flags::NO_PARK_ZONE,
                            });
                            tb.push_tri(pts, grass_rgba, SurfaceKind::Grass, sems);
                        }
                    }
                }
            }
            continue;
        }

        // Near LOD A: Concentric rounded single-lane Z-style carriageway (pinning crown midpoint
        // on start/end mouths so top & bottom junctions weld at 0.000 mm!).
        let start_mid = [
            0.5 * (tc.start_mouth[0][0] + tc.start_mouth[1][0]),
            0.5 * (tc.start_mouth[0][1] + tc.start_mouth[1][1]),
        ];
        let end_mid = [
            0.5 * (tc.end_mouth[0][0] + tc.end_mouth[1][0]),
            0.5 * (tc.end_mouth[0][1] + tc.end_mouth[1][1]),
        ];
        let mouth_pins = [
            tc.start_mouth[0],
            start_mid,
            tc.start_mouth[1],
            tc.end_mouth[0],
            end_mid,
            tc.end_mouth[1],
        ];
        let on_sw_mouth = |a: P2, b: P2| -> bool {
            for [m0, m1] in [tc.start_mouth, tc.end_mouth] {
                if crate::geom2d::project_point_to_segment(a, m0, m1).2 <= 0.03
                    && crate::geom2d::project_point_to_segment(b, m0, m1).2 <= 0.03
                {
                    return true;
                }
            }
            false
        };
        for (tkey, po, ph) in clip_poly_per_subcell(&sb.carriageway_polygon, &[], 4.0) {
            let mut d_po = Vec::with_capacity(po.len() * 2);
            let pn = po.len();
            for k in 0..pn {
                let a = po[k];
                let b = po[(k + 1) % pn];
                if on_sw_mouth(a, b) {
                    // Insert exact crown midpoint pin if lying on this mouth edge, without extra
                    // subdivision that would introduce T-junctions against the adjacent junction pad.
                    let mut on_edge: Vec<(f64, P2)> = Vec::new();
                    for &mp in &mouth_pins {
                        let (_, t, d) = crate::geom2d::project_point_to_segment(mp, a, b);
                        if d <= 0.015 && t > 1e-4 && t < 1.0 - 1e-4 {
                            on_edge.push((t, mp));
                        }
                    }
                    on_edge.sort_by(|x, y| x.0.total_cmp(&y.0));
                    d_po.push(a);
                    for (_, mp) in on_edge {
                        if dist(*d_po.last().unwrap(), mp) > 1e-3 && dist(mp, b) > 1e-3 {
                            d_po.push(mp);
                        }
                    }
                } else {
                    d_po.push(a);
                    let elen = dist(a, b);
                    if elen > 1.0 {
                        let steps = (elen / 1.0).ceil() as usize;
                        for s_i in 1..steps {
                            let t = s_i as f64 / steps as f64;
                            d_po.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
                        }
                    }
                }
            }
            let d_ph: Vec<Vec<P2>> = ph.iter().map(|h| subdivide_ring_edges(h, 1.0)).collect();
            let (verts, mut tris) = triangulate_polygon(&d_po, &d_ph);
            crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
            let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
            for tri in tris {
                let su = tri.map(|vi| sb.station_and_offset(verts[vi]));
                let pts = [0, 1, 2].map(|k| {
                    let p = verts[tri[k]];
                    let (s_v, u_v) = su[k];
                    let d_v = sb.datum_at(p, s_v, terrain, heights.road_lift_m);
                    let y = heights.cross_section_y(d_v, u_v, sb.carriageway_half_w, true);
                    [p[0], (y * 1000.0).round() * 0.001, p[1]]
                });
                let sems = [0, 1, 2].map(|k| {
                    let (s_v, u_v) = su[k];
                    let wheel = (u_v / sb.carriageway_half_w.max(0.1)).clamp(-1.0, 1.0) as f32;
                    let g_dist = (sb.carriageway_half_w - u_v.abs()).max(0.0) as f32;
                    let mut sem = VertexSemantics {
                        surface_kind: SurfaceKind::Asphalt as u8,
                        material_id: material_id_for(SurfaceKind::Asphalt),
                        lane_id: 1,
                        uv: [s_v as f32, u_v as f32],
                        wheel_path_coord: wheel,
                        stop_line_dist_m: (total_len - s_v).max(0.0) as f32,
                        gutter_dist_m: g_dist,
                        wear_seed: seed_base,
                        flags: sem_flags::NO_PARK_ZONE,
                    };
                    stamp_paving(&mut sem, SurfaceKind::Asphalt, c_paving);
                    sem
                });
                tb.push_tri(pts, asphalt_rgba, SurfaceKind::Asphalt, sems);
            }
        }

        // Near LOD B: Crisp inner vertical `CurbFace` along `sb.carriageway_polygon` (skipping
        // start/end junction mouths and any segment abutting another ground road/junction).
        let kf_rgba = color_for_surface(SurfaceKind::CurbFace);
        let sw_pt_on_other_road = |p: P2| -> bool {
            let pbb = (p, p);
            for (ji, j) in jlayout.junctions.iter().enumerate() {
                if j.level_id == 0
                    && j.polygon.len() >= 3
                    && crate::geom2d::bboxes_overlap(pbb, j_bboxes[ji], 0.20)
                    && (point_in_polygon(p, &j.polygon)
                        || crate::geom2d::distance_to_ring_boundary(p, &j.polygon) <= 0.12)
                {
                    return true;
                }
            }
            for (oci, otc) in jlayout.trimmed_corridors.iter().enumerate() {
                if oci == ci || otc.level_id != 0 {
                    continue;
                }
                if crate::geom2d::bboxes_overlap(pbb, corr_bboxes[oci], 0.20)
                    && otc.all_carriageway_polygons().any(|poly| {
                        point_in_polygon(p, poly)
                            || crate::geom2d::distance_to_ring_boundary(p, poly) <= 0.12
                    })
                {
                    return true;
                }
            }
            false
        };
        let dense_carr = subdivide_ring_edges(&sb.carriageway_polygon, 0.90);
        let dcn = dense_carr.len();
        for k in 0..dcn {
            let mut a = dense_carr[k];
            let mut b = dense_carr[(k + 1) % dcn];
            if dist(a, b) < 0.02 || on_sw_mouth(a, b) {
                continue;
            }
            let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
            if sw_pt_on_other_road(mid) {
                continue;
            }
            let dir = normalize(sub(b, a));
            let mut in_n = crate::geom2d::left_normal(dir);
            if !point_in_polygon(add(mid, scale(in_n, 0.12)), &sb.carriageway_polygon) {
                in_n = [-in_n[0], -in_n[1]];
            }
            let d = sub(b, a);
            if (-d[1] * in_n[0] + d[0] * in_n[1]) < 0.0 {
                std::mem::swap(&mut a, &mut b);
            }
            let sa = sb.station_and_offset(a).0;
            let sb_s = sb.station_and_offset(b).0;
            let da = sb.datum_at(a, sa, terrain, heights.road_lift_m);
            let db = sb.datum_at(b, sb_s, terrain, heights.road_lift_m);
            let ya_bot = ((da - heights.gutter_depth_m) * 1000.0).round() * 0.001;
            let yb_bot = ((db - heights.gutter_depth_m) * 1000.0).round() * 0.001;
            let ya_top = (heights.curb_top_y(da) * 1000.0).round() * 0.001;
            let yb_top = (heights.curb_top_y(db) * 1000.0).round() * 0.001;
            let sem_kf = |s_val: f64, h: f32| {
                let mut sem = VertexSemantics {
                    surface_kind: SurfaceKind::CurbFace as u8,
                    material_id: material_id_for(SurfaceKind::CurbFace),
                    lane_id: 0,
                    uv: [s_val as f32, h],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: 0.0,
                    wear_seed: seed_base,
                    flags: 0,
                };
                stamp_paving(&mut sem, SurfaceKind::CurbFace, c_paving);
                sem
            };
            let pa_b = [a[0], ya_bot, a[1]];
            let pb_b = [b[0], yb_bot, b[1]];
            let pa_t = [a[0], ya_top, a[1]];
            let pb_t = [b[0], yb_top, b[1]];
            let sa_b = sem_kf(sa, 0.0);
            let sb_b = sem_kf(sb_s, 0.0);
            let sa_t = sem_kf(sa, heights.curb_height_m as f32);
            let sb_t = sem_kf(sb_s, heights.curb_height_m as f32);
            emit_tri!([pa_b, pb_b, pb_t], kf_rgba, SurfaceKind::CurbFace, [sa_b, sb_b, sb_t]);
            emit_tri!([pa_b, pb_t, pa_t], kf_rgba, SurfaceKind::CurbFace, [sa_b, sb_t, sa_t]);
        }

        // Near LOD C: Exact concentric `CurbTop` rim (`outer_rim \ carriageway`), pinning EVERY
        // curved retaining-wall top vertex so `CurbTop <-> RetainingWall` welds within < 1 mm!
        let ct_rgba = color_for_surface(SurfaceKind::CurbTop);
        let mut rim_pins: Vec<P2> = sb.carriageway_polygon.clone();
        for rw in &sb.retaining_walls {
            for pt in &rw.points_top {
                rim_pins.push([pt[0], pt[2]]);
            }
        }
        for rim in &sb.curb_rim_shapes {
            for (tkey, po, ph) in clip_poly_per_subcell(&rim.outer, &rim.holes, 8.0) {
                let d_po = subdivide_ring_with_pins(&po, 0.80, &rim_pins);
                let d_ph: Vec<Vec<P2>> = ph
                    .iter()
                    .map(|h| subdivide_ring_with_pins(h, 0.80, &rim_pins))
                    .collect();
                let (verts, mut tris) = triangulate_polygon(&d_po, &d_ph);
                crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
                let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                for tri in tris {
                    let su = tri.map(|vi| sb.station_and_offset(verts[vi]));
                    let pts = [0, 1, 2].map(|k| {
                        let p = verts[tri[k]];
                        let (s_v, _) = su[k];
                        let d_v = sb.datum_at(p, s_v, terrain, heights.road_lift_m);
                        let y = (heights.curb_top_y(d_v) * 1000.0).round() * 0.001;
                        [p[0], y, p[1]]
                    });
                    let sems = [0, 1, 2].map(|k| {
                        let (s_v, u_v) = su[k];
                        let mut sem = VertexSemantics {
                            surface_kind: SurfaceKind::CurbTop as u8,
                            material_id: material_id_for(SurfaceKind::CurbTop),
                            lane_id: 0,
                            uv: [s_v as f32, u_v as f32],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: 0.0,
                            wear_seed: seed_base,
                            flags: 0,
                        };
                        stamp_paving(&mut sem, SurfaceKind::CurbTop, c_paving);
                        sem
                    });
                    tb.push_tri(pts, ct_rgba, SurfaceKind::CurbTop, sems);
                }
            }
        }

        // Near LOD D: Smooth curved vertical retaining walls (`SurfaceKind::RetainingWall`)
        // capping the outer rim and dropping watertightly into the teardrop terraces / hill.
        let rw_rgba = color_for_surface(SurfaceKind::RetainingWall);
        for rw in &sb.retaining_walls {
            let rw_seed = (rw.id & 0xFFFF_FFFF) as u32;
            let mut s_run = 0.0f64;
            for k in 0..rw.points_top.len().saturating_sub(1) {
                let mut t0 = rw.points_top[k];
                let mut t1 = rw.points_top[k + 1];
                let mut b0 = rw.points_bot[k];
                let mut b1 = rw.points_bot[k + 1];
                t0[1] = (t0[1] * 1000.0).round() * 0.001;
                t1[1] = (t1[1] * 1000.0).round() * 0.001;
                b0[1] = (b0[1] * 1000.0).round() * 0.001;
                b1[1] = (b1[1] * 1000.0).round() * 0.001;
                let seg_len = dist([t0[0], t0[2]], [t1[0], t1[2]]);
                if seg_len < 1e-4 {
                    continue;
                }
                let out_n = rw.outward_normals[k];
                let d = [t1[0] - t0[0], t1[2] - t0[2]];
                let mut s0_u = s_run as f32;
                let mut s1_u = (s_run + seg_len) as f32;
                if (-d[1] * out_n[0] + d[0] * out_n[1]) < 0.0 {
                    std::mem::swap(&mut t0, &mut t1);
                    std::mem::swap(&mut b0, &mut b1);
                    std::mem::swap(&mut s0_u, &mut s1_u);
                }
                let h0 = (t0[1] - b0[1]).max(0.0) as f32;
                let h1 = (t1[1] - b1[1]).max(0.0) as f32;
                let sem_rw = |su_v: f32, h_v: f32| VertexSemantics {
                    surface_kind: SurfaceKind::RetainingWall as u8,
                    material_id: material_id_for(SurfaceKind::RetainingWall),
                    lane_id: 0,
                    uv: [su_v, h_v],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: -1.0,
                    wear_seed: rw_seed,
                    flags: 0,
                };
                let sb0 = sem_rw(s0_u, -h0);
                let sb1 = sem_rw(s1_u, -h1);
                let st0 = sem_rw(s0_u, 0.0);
                let st1 = sem_rw(s1_u, 0.0);
                emit_tri!([b0, b1, t1], rw_rgba, SurfaceKind::RetainingWall, [sb0, sb1, st1]);
                emit_tri!([b0, t1, t0], rw_rgba, SurfaceKind::RetainingWall, [sb0, st1, st0]);
                s_run += seg_len;
            }
        }

        // Near LOD E: Watertight enclosed teardrop planter terraces (`SurfaceKind::Grass`).
        // Tag `lane_id = 1` for `FormalOrnamental` garden beds so `eo-street` routes them
        // to shadowed mossy garden soil/forest-floor CC0 PBR under the dense flowering bushes,
        // while `HillsideNatural` beds keep `lane_id = 0` muted hillside olive turf.
        let ter_lane_id = u16::from(
            sb.garden_style == crate::switchback::SwitchbackGardenStyle::FormalOrnamental,
        );
        for ter in &sb.terraces {
            let ter_seed = (ter.id & 0xFFFF_FFFF) as u32;
            for (tkey, po, ph) in clip_poly_per_subcell(&ter.polygon, &ter.holes, 4.0) {
                let d_po = subdivide_ring_edges(&po, 1.2);
                let d_ph: Vec<Vec<P2>> = ph.iter().map(|h| subdivide_ring_edges(h, 1.2)).collect();
                let (verts, mut tris) = triangulate_polygon(&d_po, &d_ph);
                crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
                let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                for tri in tris {
                    let pts = tri.map(|vi| {
                        let p = verts[vi];
                        let y = (ter.eval_y(p, terrain) * 1000.0).round() * 0.001;
                        [p[0], y, p[1]]
                    });
                    let sems = tri.map(|vi| VertexSemantics {
                        surface_kind: SurfaceKind::Grass as u8,
                        material_id: material_id_for(SurfaceKind::Grass),
                        lane_id: ter_lane_id,
                        uv: [verts[vi][0] as f32, verts[vi][1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: -1.0,
                        wear_seed: ter_seed,
                        flags: sem_flags::NO_PARK_ZONE,
                    });
                    tb.push_tri(pts, grass_rgba, SurfaceKind::Grass, sems);
                }
            }
        }
    }

    // 1c. Universal 3D Stepped Pedestrian Stairways, Landings, Concrete Cheek-Walls, and
    //     Continuous Dark-Painted Tubular Steel Handrails (switchback flanks + `highway=steps`).
    if !switchbacks.stairways.is_empty() && lod != StreetscapeLod::Coarse {
        let round_mm = |v: f64| (v * 1000.0).round() * 0.001;
        let emit_oriented_tri = |builders: &mut BTreeMap<(i32, i32), TileBuilder>,
                                 mut pts: [[f64; 3]; 3],
                                 want_n: [f64; 3],
                                 rgba: u32,
                                 kind: SurfaceKind,
                                 mut sems: [VertexSemantics; 3]| {
            let ab = [
                pts[1][0] - pts[0][0],
                pts[1][1] - pts[0][1],
                pts[1][2] - pts[0][2],
            ];
            let ac = [
                pts[2][0] - pts[0][0],
                pts[2][1] - pts[0][1],
                pts[2][2] - pts[0][2],
            ];
            let cx = ab[1] * ac[2] - ab[2] * ac[1];
            let cy = ab[2] * ac[0] - ab[0] * ac[2];
            let cz = ab[0] * ac[1] - ab[1] * ac[0];
            if cx * want_n[0] + cy * want_n[1] + cz * want_n[2] < 0.0 {
                pts.swap(1, 2);
                sems.swap(1, 2);
            }
            emit_clipped_tri_to_tiles(builders, pts, rgba, kind, sems, target_tile);
        };
        let emit_oriented_quad = |builders: &mut BTreeMap<(i32, i32), TileBuilder>,
                                  q: [[f64; 3]; 4],
                                  want_n: [f64; 3],
                                  rgba: u32,
                                  kind: SurfaceKind,
                                  sems: [VertexSemantics; 4]| {
            emit_oriented_tri(builders, [q[0], q[1], q[2]], want_n, rgba, kind, [sems[0], sems[1], sems[2]]);
            emit_oriented_tri(builders, [q[0], q[2], q[3]], want_n, rgba, kind, [sems[0], sems[2], sems[3]]);
        };

        let walk_rgba_st = color_for_surface(SurfaceKind::Sidewalk);
        let riser_rgba_st = color_for_surface(SurfaceKind::CurbFace);
        let cheek_rgba_st = color_for_surface(SurfaceKind::RetainingWall);
        let rail_rgba_st = color_for_surface(SurfaceKind::Handrail);

        for st_run in &switchbacks.stairways {
            let st_seed = (st_run.id & 0xFFFF_FFFF) as u32;
            let st_paving = corridor_paving(st_run.paving_corridor_idx);

            let make_tread_sem = |s_val: f64,
                                  u_val: f64,
                                  u_norm: f32,
                                  d_nosing: f32,
                                  step_meta: u16,
                                  extra_flags: u32|
             -> VertexSemantics {
                let mut sem = VertexSemantics {
                    surface_kind: SurfaceKind::Sidewalk as u8,
                    material_id: material_id_for(SurfaceKind::Sidewalk),
                    lane_id: step_meta,
                    uv: [s_val as f32, u_val as f32],
                    wheel_path_coord: u_norm,
                    stop_line_dist_m: d_nosing,
                    gutter_dist_m: -1.0,
                    wear_seed: st_seed,
                    flags: sem_flags::NO_PARK_ZONE | extra_flags,
                };
                stamp_paving(&mut sem, SurfaceKind::Sidewalk, st_paving);
                sem
            };

            if lod == StreetscapeLod::Far {
                // Far LOD: smooth stepped ribbon covering the stairway clear corridor.
                let n_seg = (st_run.total_length_m / 2.5).ceil().max(2.0) as usize;
                for k in 0..n_seg {
                    let s0 = st_run.total_length_m * (k as f64 / n_seg as f64);
                    let s1 = st_run.total_length_m * ((k + 1) as f64 / n_seg as f64);
                    let (c0, _, rn0, tw0) = st_run.sample_frame(s0);
                    let (c1, _, rn1, tw1) = st_run.sample_frame(s1);
                    let (_, hw0) = st_run.half_widths_at(tw0);
                    let (_, hw1) = st_run.half_widths_at(tw1);
                    let y0 = round_mm(st_run.walk_y_at(s0));
                    let y1 = round_mm(st_run.walk_y_at(s1));
                    let pl0 = add(c0, scale(rn0, -hw0));
                    let pr0 = add(c0, scale(rn0, hw0));
                    let pl1 = add(c1, scale(rn1, -hw1));
                    let pr1 = add(c1, scale(rn1, hw1));
                    let q = [
                        [pl0[0], y0, pl0[1]],
                        [pr0[0], y0, pr0[1]],
                        [pr1[0], y1, pr1[1]],
                        [pl1[0], y1, pl1[1]],
                    ];
                    let sems = [
                        make_tread_sem(s0, -hw0, 0.0, -1.0, 0, sem_flags::STAIR_LANDING),
                        make_tread_sem(s0, hw0, 1.0, -1.0, 0, sem_flags::STAIR_LANDING),
                        make_tread_sem(s1, hw1, 1.0, -1.0, 0, sem_flags::STAIR_LANDING),
                        make_tread_sem(s1, -hw1, 0.0, -1.0, 0, sem_flags::STAIR_LANDING),
                    ];
                    emit_oriented_quad(&mut builders, q, [0.0, 1.0, 0.0], walk_rgba_st, SurfaceKind::Sidewalk, sems);
                }
                continue;
            }

            let make_riser_sem =
                |u_val: f64, h_val: f64, u_norm: f32, step_meta: u16, extra_flags: u32| -> VertexSemantics {
                    let mut sem = VertexSemantics {
                        surface_kind: SurfaceKind::CurbFace as u8,
                        material_id: material_id_for(SurfaceKind::CurbFace),
                        lane_id: step_meta,
                        uv: [u_val as f32, h_val as f32],
                        wheel_path_coord: u_norm,
                        stop_line_dist_m: h_val as f32,
                        gutter_dist_m: 0.0,
                        wear_seed: st_seed,
                        flags: extra_flags,
                    };
                    stamp_paving(&mut sem, SurfaceKind::CurbFace, st_paving);
                    sem
                };
            let make_cheek_sem = |lane_id: u16, u: f64, v: f64| -> VertexSemantics {
                VertexSemantics {
                    surface_kind: SurfaceKind::RetainingWall as u8,
                    material_id: material_id_for(SurfaceKind::RetainingWall),
                    lane_id,
                    uv: [u as f32, v as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: -1.0,
                    wear_seed: st_seed,
                    flags: 0,
                }
            };
            let make_rail_sem = |lane_id: u16, u: f64, v: f64| -> VertexSemantics {
                VertexSemantics {
                    surface_kind: SurfaceKind::Handrail as u8,
                    material_id: material_id_for(SurfaceKind::Handrail),
                    lane_id,
                    uv: [u as f32, v as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: -1.0,
                    wear_seed: st_seed,
                    flags: 0,
                }
            };

            // A. Level landings (bottom, intermediate, and top transitions).
            for l in &st_run.landings {
                let span = l.s_end - l.s_start;
                if span < 1e-3 {
                    continue;
                }
                let y_l = round_mm(l.elevation_y);
                let segs = (span / 0.90).ceil().max(1.0) as usize;
                for k in 0..segs {
                    let s0 = l.s_start + span * (k as f64 / segs as f64);
                    let s1 = l.s_start + span * ((k + 1) as f64 / segs as f64);
                    let (c0, _, rn0, tw0) = st_run.sample_frame(s0);
                    let (c1, _, rn1, tw1) = st_run.sample_frame(s1);
                    let (hw0, _) = st_run.half_widths_at(tw0);
                    let (hw1, _) = st_run.half_widths_at(tw1);
                    let pl0 = add(c0, scale(rn0, -hw0));
                    let pr0 = add(c0, scale(rn0, hw0));
                    let pl1 = add(c1, scale(rn1, -hw1));
                    let pr1 = add(c1, scale(rn1, hw1));
                    let q = [
                        [pl0[0], y_l, pl0[1]],
                        [pr0[0], y_l, pr0[1]],
                        [pr1[0], y_l, pr1[1]],
                        [pl1[0], y_l, pl1[1]],
                    ];
                    let d_edge0 = (s0 - l.s_start).min(l.s_end - s0).max(0.0) as f32;
                    let d_edge1 = (s1 - l.s_start).min(l.s_end - s1).max(0.0) as f32;
                    let sems = [
                        make_tread_sem(s0, -hw0, 0.0, d_edge0, k as u16, sem_flags::STAIR_LANDING),
                        make_tread_sem(s0, hw0, 1.0, d_edge0, k as u16, sem_flags::STAIR_LANDING),
                        make_tread_sem(s1, hw1, 1.0, d_edge1, k as u16, sem_flags::STAIR_LANDING),
                        make_tread_sem(s1, -hw1, 0.0, d_edge1, k as u16, sem_flags::STAIR_LANDING),
                    ];
                    emit_oriented_quad(&mut builders, q, [0.0, 1.0, 0.0], walk_rgba_st, SurfaceKind::Sidewalk, sems);
                }
            }
            // Buried transition closure skirts at bottom (s = 0) & top (s = L) landing ends so
            // cross-sloped cross-street sidewalks never expose a sliver gap beneath a landing edge.
            for &(s_end_edge, n_sign) in &[(0.0, -1.0), (st_run.total_length_m, 1.0)] {
                let (c, tan, rn, tw) = st_run.sample_frame(s_end_edge);
                let (hw_clr, _) = st_run.half_widths_at(tw);
                let pl = add(c, scale(rn, -hw_clr));
                let pr = add(c, scale(rn, hw_clr));
                let y_top = round_mm(st_run.walk_y_at(s_end_edge));
                let y_bot = round_mm(y_top - 0.35);
                let want_n = [tan[0] * n_sign, 0.0, tan[1] * n_sign];
                let q = [
                    [pl[0], y_bot, pl[1]],
                    [pr[0], y_bot, pr[1]],
                    [pr[0], y_top, pr[1]],
                    [pl[0], y_top, pl[1]],
                ];
                let sems = [
                    make_riser_sem(-hw_clr, 0.0, 0.0, 0, 0),
                    make_riser_sem(hw_clr, 0.0, 1.0, 0, 0),
                    make_riser_sem(hw_clr, 0.35, 1.0, 0, 0),
                    make_riser_sem(-hw_clr, 0.35, 0.0, 0, 0),
                ];
                emit_oriented_quad(&mut builders, q, want_n, riser_rgba_st, SurfaceKind::CurbFace, sems);
            }

            // B. Crisp 3D flights: vertical risers + horizontal treads.
            let mut global_step_idx: u16 = 0;
            for f in &st_run.flights {
                for st in &f.steps {
                    let step_id = global_step_idx & 0x3FF;
                    global_step_idx = global_step_idx.wrapping_add(1);
                    let y_bot = round_mm(st.y_bottom);
                    let y_top = round_mm(st.y_top);
                    let (c0, tan0, rn0, tw0) = st_run.sample_frame(st.s_riser);
                    let (hw0, _) = st_run.half_widths_at(tw0);
                    let pl0 = add(c0, scale(rn0, -hw0));
                    let pr0 = add(c0, scale(rn0, hw0));

                    // Vertical riser face (facing downhill `-tan0`).
                    if y_top > y_bot + 1e-4 {
                        let rise_h = y_top - y_bot;
                        let rise_cm = ((rise_h * 100.0).round() as u16).min(63);
                        let riser_meta = step_id | (rise_cm << 10);
                        let q_riser = [
                            [pl0[0], y_bot, pl0[1]],
                            [pr0[0], y_bot, pr0[1]],
                            [pr0[0], y_top, pr0[1]],
                            [pl0[0], y_top, pl0[1]],
                        ];
                        let sems_r = [
                            make_riser_sem(-hw0, 0.0, 0.0, riser_meta, sem_flags::STAIR_RISER),
                            make_riser_sem(hw0, 0.0, 1.0, riser_meta, sem_flags::STAIR_RISER),
                            make_riser_sem(hw0, rise_h, 1.0, riser_meta, sem_flags::STAIR_RISER),
                            make_riser_sem(-hw0, rise_h, 0.0, riser_meta, sem_flags::STAIR_RISER),
                        ];
                        emit_oriented_quad(
                            &mut builders,
                            q_riser,
                            [-tan0[0], 0.0, -tan0[1]],
                            riser_rgba_st,
                            SurfaceKind::CurbFace,
                            sems_r,
                        );
                    }

                    // Horizontal tread surface over `[s_riser, s_tread_end]`.
                    if st.s_tread_end > st.s_riser + 1e-4 {
                        let tread_d = (st.s_tread_end - st.s_riser) as f32;
                        let tread_cm = ((tread_d * 100.0).round() as u16).min(63);
                        let tread_meta = step_id | (tread_cm << 10);
                        let (c1, _, rn1, tw1) = st_run.sample_frame(st.s_tread_end);
                        let (hw1, _) = st_run.half_widths_at(tw1);
                        let pl1 = add(c1, scale(rn1, -hw1));
                        let pr1 = add(c1, scale(rn1, hw1));
                        let q_tread = [
                            [pl0[0], y_top, pl0[1]],
                            [pr0[0], y_top, pr0[1]],
                            [pr1[0], y_top, pr1[1]],
                            [pl1[0], y_top, pl1[1]],
                        ];
                        let sems_t = [
                            make_tread_sem(st.s_riser, -hw0, 0.0, 0.0, tread_meta, sem_flags::STAIR_TREAD),
                            make_tread_sem(st.s_riser, hw0, 1.0, 0.0, tread_meta, sem_flags::STAIR_TREAD),
                            make_tread_sem(st.s_tread_end, hw1, 1.0, tread_d, tread_meta, sem_flags::STAIR_TREAD),
                            make_tread_sem(st.s_tread_end, -hw1, 0.0, tread_d, tread_meta, sem_flags::STAIR_TREAD),
                        ];
                        emit_oriented_quad(
                            &mut builders,
                            q_tread,
                            [0.0, 1.0, 0.0],
                            walk_rgba_st,
                            SurfaceKind::Sidewalk,
                            sems_t,
                        );
                    }
                }
            }

            // C. Continuous solid concrete cheek-walls / stair stringers along BOTH sides,
            //    coping proud above step nosings & footings buried -0.45 m into ground/terrace.
            let mut cheek_s: Vec<f64> = st_run.spine_s.clone();
            for (fi, f) in st_run.flights.iter().enumerate() {
                let prev_end = if fi == 0 { 0.0 } else { st_run.flights[fi - 1].s_end };
                let s_ramp_start = (f.s_start - f.tread_d).max(prev_end);
                cheek_s.push(s_ramp_start);
                cheek_s.push(f.s_end);
            }
            cheek_s.sort_by(|a, b| a.total_cmp(b));
            cheek_s.dedup_by(|a, b| (*a - *b).abs() < 0.02);
            let mut dense_cheek_s: Vec<f64> = Vec::with_capacity(cheek_s.len() * 2);
            dense_cheek_s.push(cheek_s[0]);
            for w in cheek_s.windows(2) {
                let span = w[1] - w[0];
                let segs = (span / 0.90).ceil().max(1.0) as usize;
                for k in 1..=segs {
                    dense_cheek_s.push(w[0] + span * (k as f64 / segs as f64));
                }
            }

            for side in [-1i8, 1i8] {
                let s_sign = side as f64;
                let cn = dense_cheek_s.len();
                let mut in_top = Vec::with_capacity(cn);
                let mut in_bot = Vec::with_capacity(cn);
                let mut out_top = Vec::with_capacity(cn);
                let mut out_bot = Vec::with_capacity(cn);
                let mut out_n_xz = Vec::with_capacity(cn);
                let mut tan_xz = Vec::with_capacity(cn);

                for &sv in &dense_cheek_s {
                    let (c, tan, rn, tw) = st_run.sample_frame(sv);
                    let (hw_clr, hw_tot) = st_run.half_widths_at(tw);
                    let pi = add(c, scale(rn, s_sign * hw_clr));
                    let po = add(c, scale(rn, s_sign * hw_tot));
                    let yt = round_mm(st_run.coping_y_at(sv));
                    let g_min = terrain
                        .sample_ground(pi[0], pi[1])
                        .min(terrain.sample_ground(po[0], po[1]));
                    let y_step = st_run.walk_y_at(sv);
                    let yb = round_mm(g_min.min(y_step) - 0.45);
                    in_top.push([pi[0], yt, pi[1]]);
                    in_bot.push([pi[0], yb, pi[1]]);
                    out_top.push([po[0], yt, po[1]]);
                    out_bot.push([po[0], yb, po[1]]);
                    out_n_xz.push([rn[0] * s_sign, rn[1] * s_sign]);
                    tan_xz.push(tan);
                }

                for k in 0..cn.saturating_sub(1) {
                    let s0 = dense_cheek_s[k];
                    let s1 = dense_cheek_s[k + 1];
                    let on = out_n_xz[k];
                    let h0 = (out_top[k][1] - out_bot[k][1]).max(0.0);
                    let h1 = (out_top[k + 1][1] - out_bot[k + 1][1]).max(0.0);

                    // Outer cheek-wall vertical face (facing garden terraces / buildings).
                    emit_oriented_quad(
                        &mut builders,
                        [out_bot[k], out_bot[k + 1], out_top[k + 1], out_top[k]],
                        [on[0], 0.0, on[1]],
                        cheek_rgba_st,
                        SurfaceKind::RetainingWall,
                        [
                            make_cheek_sem(0, s0, -h0),
                            make_cheek_sem(0, s1, -h1),
                            make_cheek_sem(0, s1, 0.0),
                            make_cheek_sem(0, s0, 0.0),
                        ],
                    );
                    // Inner cheek-wall vertical face (facing stair treads).
                    emit_oriented_quad(
                        &mut builders,
                        [in_bot[k], in_bot[k + 1], in_top[k + 1], in_top[k]],
                        [-on[0], 0.0, -on[1]],
                        cheek_rgba_st,
                        SurfaceKind::RetainingWall,
                        [
                            make_cheek_sem(0, s0, -h0),
                            make_cheek_sem(0, s1, -h1),
                            make_cheek_sem(0, s1, 0.0),
                            make_cheek_sem(0, s0, 0.0),
                        ],
                    );
                    // Top concrete coping cap (`lane_id = 1`, crisp upward/sloped normal).
                    emit_oriented_quad(
                        &mut builders,
                        [in_top[k], out_top[k], out_top[k + 1], in_top[k + 1]],
                        [0.0, 1.0, 0.0],
                        cheek_rgba_st,
                        SurfaceKind::RetainingWall,
                        [
                            make_cheek_sem(1, s0, 0.0),
                            make_cheek_sem(1, s0, st_run.cheek_width_m),
                            make_cheek_sem(1, s1, st_run.cheek_width_m),
                            make_cheek_sem(1, s1, 0.0),
                        ],
                    );
                }
                // Closed vertical concrete end-caps at bottom (`k = 0`) and top (`k = cn - 1`).
                if cn >= 2 {
                    let last = cn - 1;
                    let h_b = (out_top[0][1] - out_bot[0][1]).max(0.0);
                    emit_oriented_quad(
                        &mut builders,
                        [in_bot[0], out_bot[0], out_top[0], in_top[0]],
                        [-tan_xz[0][0], 0.0, -tan_xz[0][1]],
                        cheek_rgba_st,
                        SurfaceKind::RetainingWall,
                        [
                            make_cheek_sem(2, 0.0, -h_b),
                            make_cheek_sem(2, st_run.cheek_width_m, -h_b),
                            make_cheek_sem(2, st_run.cheek_width_m, 0.0),
                            make_cheek_sem(2, 0.0, 0.0),
                        ],
                    );
                    let h_t = (out_top[last][1] - out_bot[last][1]).max(0.0);
                    emit_oriented_quad(
                        &mut builders,
                        [in_bot[last], out_bot[last], out_top[last], in_top[last]],
                        [tan_xz[last][0], 0.0, tan_xz[last][1]],
                        cheek_rgba_st,
                        SurfaceKind::RetainingWall,
                        [
                            make_cheek_sem(2, 0.0, -h_t),
                            make_cheek_sem(2, st_run.cheek_width_m, -h_t),
                            make_cheek_sem(2, st_run.cheek_width_m, 0.0),
                            make_cheek_sem(2, 0.0, 0.0),
                        ],
                    );
                }
            }

            // D. Continuous dark-painted tubular steel handrails + mid-rails + vertical stanchion
            //    posts (`SurfaceKind::Handrail`, 6-sided smooth tubular geometry, 0 extra draw calls).
            const TUBE_SIDES: usize = 6;
            let emit_tube_polyline = |builders: &mut BTreeMap<(i32, i32), TileBuilder>,
                                      pts: &[[f64; 3]],
                                      side_ns: &[P2],
                                      radius: f64,
                                      barrel_lane: u16| {
                let m = pts.len();
                if m < 2 || side_ns.len() != m || radius <= 1e-4 {
                    return;
                }
                let mut rings: Vec<[[f64; 3]; TUBE_SIDES]> = Vec::with_capacity(m);
                let mut r_nrms: Vec<[[f64; 3]; TUBE_SIDES]> = Vec::with_capacity(m);
                let mut s_acc = Vec::with_capacity(m);
                let mut acc = 0.0f64;
                let norm3 = |v: [f64; 3]| -> [f64; 3] {
                    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                    if l > 1e-9 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 1.0, 0.0] }
                };
                let cross3 = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
                    [
                        a[1] * b[2] - a[2] * b[1],
                        a[2] * b[0] - a[0] * b[2],
                        a[0] * b[1] - a[1] * b[0],
                    ]
                };
                for i in 0..m {
                    if i > 0 {
                        let dx = pts[i][0] - pts[i - 1][0];
                        let dy = pts[i][1] - pts[i - 1][1];
                        let dz = pts[i][2] - pts[i - 1][2];
                        acc += (dx * dx + dy * dy + dz * dz).sqrt();
                    }
                    s_acc.push(acc);
                    let tan = if i == 0 {
                        norm3([pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2]])
                    } else if i + 1 == m {
                        norm3([
                            pts[m - 1][0] - pts[m - 2][0],
                            pts[m - 1][1] - pts[m - 2][1],
                            pts[m - 1][2] - pts[m - 2][2],
                        ])
                    } else {
                        let t0 = norm3([pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]]);
                        let t1 = norm3([pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1], pts[i + 1][2] - pts[i][2]]);
                        norm3([t0[0] + t1[0], t0[1] + t1[1], t0[2] + t1[2]])
                    };
                    // Twist-free analytical Bishop frame: `u_axis` horizontal transverse, `v_axis = u x tan`.
                    let u_raw = [side_ns[i][0], 0.0, side_ns[i][1]];
                    let dot_ut = u_raw[0] * tan[0] + u_raw[1] * tan[1] + u_raw[2] * tan[2];
                    let u_axis = norm3([
                        u_raw[0] - tan[0] * dot_ut,
                        u_raw[1] - tan[1] * dot_ut,
                        u_raw[2] - tan[2] * dot_ut,
                    ]);
                    let v_axis = norm3(cross3(u_axis, tan));
                    let mut ring = [[0.0; 3]; TUBE_SIDES];
                    let mut nrms = [[0.0; 3]; TUBE_SIDES];
                    for j in 0..TUBE_SIDES {
                        let ang = (j as f64) * std::f64::consts::TAU / (TUBE_SIDES as f64);
                        let ca = ang.cos();
                        let sa = ang.sin();
                        let rn = [
                            u_axis[0] * ca + v_axis[0] * sa,
                            u_axis[1] * ca + v_axis[1] * sa,
                            u_axis[2] * ca + v_axis[2] * sa,
                        ];
                        nrms[j] = rn;
                        ring[j] = [
                            pts[i][0] + rn[0] * radius,
                            pts[i][1] + rn[1] * radius,
                            pts[i][2] + rn[2] * radius,
                        ];
                    }
                    rings.push(ring);
                    r_nrms.push(nrms);
                }
                for i in 0..m - 1 {
                    for j in 0..TUBE_SIDES {
                        let jn = (j + 1) % TUBE_SIDES;
                        let n0 = r_nrms[i][j];
                        let n1 = r_nrms[i][jn];
                        let want_n = [n0[0] + n1[0], n0[1] + n1[1], n0[2] + n1[2]];
                        let v0 = j as f64 / TUBE_SIDES as f64;
                        let v1 = (j + 1) as f64 / TUBE_SIDES as f64;
                        emit_oriented_quad(
                            builders,
                            [rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]],
                            want_n,
                            rail_rgba_st,
                            SurfaceKind::Handrail,
                            [
                                make_rail_sem(barrel_lane, s_acc[i], v0),
                                make_rail_sem(barrel_lane, s_acc[i], v1),
                                make_rail_sem(barrel_lane, s_acc[i + 1], v1),
                                make_rail_sem(barrel_lane, s_acc[i + 1], v0),
                            ],
                        );
                    }
                }
                // Closed end-caps (`lane_id = 3`).
                let t_start = norm3([pts[0][0] - pts[1][0], pts[0][1] - pts[1][1], pts[0][2] - pts[1][2]]);
                let t_end = norm3([
                    pts[m - 1][0] - pts[m - 2][0],
                    pts[m - 1][1] - pts[m - 2][1],
                    pts[m - 1][2] - pts[m - 2][2],
                ]);
                let c_sem = make_rail_sem(3, 0.0, 0.0);
                for j in 0..TUBE_SIDES {
                    let jn = (j + 1) % TUBE_SIDES;
                    emit_oriented_tri(
                        builders,
                        [pts[0], rings[0][j], rings[0][jn]],
                        t_start,
                        rail_rgba_st,
                        SurfaceKind::Handrail,
                        [c_sem; 3],
                    );
                    emit_oriented_tri(
                        builders,
                        [pts[m - 1], rings[m - 1][j], rings[m - 1][jn]],
                        t_end,
                        rail_rgba_st,
                        SurfaceKind::Handrail,
                        [c_sem; 3],
                    );
                }
            };

            for hr in &st_run.handrails {
                emit_tube_polyline(
                    &mut builders,
                    &hr.top_rail_pts,
                    &hr.rail_normals_xz,
                    hr.top_radius_m,
                    1,
                );
                emit_tube_polyline(
                    &mut builders,
                    &hr.mid_rail_pts,
                    &hr.rail_normals_xz,
                    hr.mid_radius_m,
                    1,
                );
                for &(base_p, _coping_y, top_p) in &hr.posts {
                    let pr = hr.post_radius_m;
                    let mut bot_r = [[0.0; 3]; TUBE_SIDES];
                    let mut top_r = [[0.0; 3]; TUBE_SIDES];
                    let mut rad_n = [[0.0; 3]; TUBE_SIDES];
                    for j in 0..TUBE_SIDES {
                        let ang = (j as f64) * std::f64::consts::TAU / (TUBE_SIDES as f64);
                        let (ca, sa) = (ang.cos(), ang.sin());
                        rad_n[j] = [ca, 0.0, sa];
                        bot_r[j] = [base_p[0] + ca * pr, base_p[1], base_p[2] + sa * pr];
                        top_r[j] = [top_p[0] + ca * pr, top_p[1], top_p[2] + sa * pr];
                    }
                    let h_post = (top_p[1] - base_p[1]).max(0.05);
                    for j in 0..TUBE_SIDES {
                        let jn = (j + 1) % TUBE_SIDES;
                        let want_n = [rad_n[j][0] + rad_n[jn][0], 0.0, rad_n[j][2] + rad_n[jn][2]];
                        let v0 = j as f64 / TUBE_SIDES as f64;
                        let v1 = (j + 1) as f64 / TUBE_SIDES as f64;
                        emit_oriented_quad(
                            &mut builders,
                            [bot_r[j], bot_r[jn], top_r[jn], top_r[j]],
                            want_n,
                            rail_rgba_st,
                            SurfaceKind::Handrail,
                            [
                                make_rail_sem(2, 0.0, v0),
                                make_rail_sem(2, 0.0, v1),
                                make_rail_sem(2, h_post, v1),
                                make_rail_sem(2, h_post, v0),
                            ],
                        );
                        emit_oriented_tri(
                            &mut builders,
                            [top_p, top_r[j], top_r[jn]],
                            [0.0, 1.0, 0.0],
                            rail_rgba_st,
                            SurfaceKind::Handrail,
                            [make_rail_sem(3, h_post, 0.0); 3],
                        );
                    }
                }
            }
        }
    }

    // Precompute padded switchback envelope & stairway clip polygons ONCE (empty = zero cost
    // on 99.9% of city tiles) so flanking `CityBlock` sidewalks/curbs, `ExteriorWalkStrip`s,
    // `CurbRamp`s, and legacy retaining walls stay 100% strictly clear of every switchback garden
    // envelope AND stepped stairway!
    let pad_ring = |ring: &[P2], margin: f64| -> Vec<P2> {
        crate::geom2d::poly_offset(ring, margin)
            .into_iter()
            .max_by(|a, b| {
                crate::geom2d::polygon_area(&a.outer)
                    .total_cmp(&crate::geom2d::polygon_area(&b.outer))
            })
            .map(|s| s.outer)
            .unwrap_or_else(|| ring.to_vec())
    };
    let mut sb_envelopes: Vec<((P2, P2), Vec<P2>)> = switchbacks
        .corridors
        .iter()
        .filter(|sb| sb.envelope_polygon.len() >= 3)
        .map(|sb| {
            let padded = pad_ring(&sb.envelope_polygon, 0.06);
            (crate::geom2d::bbox(&padded), padded)
        })
        .collect();
    let mut stair_footprints: Vec<((P2, P2), Vec<P2>)> = Vec::new();
    for st_run in &switchbacks.stairways {
        if st_run.footprint_polygon.len() >= 3 {
            let fp_pad = pad_ring(&st_run.footprint_polygon, 0.06);
            let bb = crate::geom2d::bbox(&fp_pad);
            stair_footprints.push((bb, fp_pad.clone()));
            sb_envelopes.push((bb, fp_pad));
        }
        if st_run.flank_clip_polygon.len() >= 3 {
            let fc_pad = pad_ring(&st_run.flank_clip_polygon, 0.04);
            sb_envelopes.push((crate::geom2d::bbox(&fc_pad), fc_pad));
        }
    }
    let pt_in_sb_env = |p: P2, pad: f64| -> bool {
        if sb_envelopes.is_empty() {
            return false;
        }
        let pbb = (p, p);
        sb_envelopes.iter().any(|(ebb, ep)| {
            crate::geom2d::bboxes_overlap(pbb, *ebb, pad + 0.05)
                && (point_in_polygon(p, ep)
                    || (pad > 0.0 && crate::geom2d::distance_to_ring_boundary(p, ep) <= pad))
        })
    };
    let pt_near_stair = |p: P2, pad: f64| -> bool {
        if stair_footprints.is_empty() {
            return false;
        }
        let pbb = (p, p);
        stair_footprints.iter().any(|(sbb, sp)| {
            crate::geom2d::bboxes_overlap(pbb, *sbb, pad + 0.05)
                && (point_in_polygon(p, sp)
                    || (pad > 0.0 && crate::geom2d::distance_to_ring_boundary(p, sp) <= pad))
        })
    };

    // 2. Single-Polygon Junction Areas (clipped per 128 m tile before earcut for exact 0 mm seams!).
    for (ji, j) in jlayout.junctions.iter().enumerate() {
        if !hits_target(j_bboxes[ji], 2.0) {
            continue;
        }
        let j_seed = (j.cluster_id & 0xFFFF_FFFF) as u32;
        let j_paving = junction_paving(ji);
        let nearest_leg_paving = |pt: P2| -> Option<ResolvedPaving> {
            paving?;
            let mut best: Option<(f64, ResolvedPaving)> = None;
            for m in &j.leg_mouths {
                let Some(rp) = corridor_paving(m.corridor_idx) else { continue };
                let d = crate::geom2d::project_point_to_segment(pt, m.left_pt, m.right_pt).2;
                let bonus = if rp.curb_tier != ResolutionTier::RulebookDefault
                    || rp.sidewalk_tier != ResolutionTier::RulebookDefault
                {
                    0.8
                } else {
                    0.0
                };
                let score = if d <= 6.0 { d - bonus } else { d };
                if best.is_none_or(|b| score < b.0 - 1e-4) {
                    best = Some((score, rp));
                }
            }
            best.map(|(_, rp)| rp).or(j_paving)
        };
        let j_lvl_flag = if j.level_id > 0 {
            sem_flags::ELEVATED
        } else if j.level_id < 0 {
            sem_flags::UNDERGROUND
        } else {
            0
        };

        // On collinear 2-leg through joints, bridge matching `BikeOnly` & `Median` strips across
        // the joint and boolean-subtract them from `JunctionPad` so emerald bike lanes (e.g.
        // The Embarcadero) continue seamlessly with zero coplanar overlap!
        let mut bridged_strips: Vec<(SurfaceKind, Vec<P2>)> = Vec::new();
        if j.leg_mouths.len() == 2 && j.polygon.len() >= 3 {
            let m0 = &j.leg_mouths[0];
            let m1 = &j.leg_mouths[1];
            if crate::geom2d::dot(m0.out_dir, m1.out_dir) <= -0.75 {
                let s0 = &sections[m0.corridor_idx];
                let s1 = &sections[m1.corridor_idx];
                let tc0 = &jlayout.trimmed_corridors[m0.corridor_idx];
                let tc1 = &jlayout.trimmed_corridors[m1.corridor_idx];
                let mouth_fracs = |m: &crate::junction::LegMouth, sec: &CorridorSection, tc: &crate::junction::TrimmedCorridor, u_lo: f64, u_hi: f64, flip: bool| -> (f64, f64) {
                    let s_pos = if m.at_start {
                        tc.trim_start_m
                    } else {
                        (net.corridors[m.corridor_idx].length() - tc.trim_end_m).max(0.0)
                    };
                    let hl = (sec.carriageway_half_left_at(s_pos) * tc.left_scale).max(0.1);
                    let hr = (sec.carriageway_half_right_at(s_pos) * tc.right_scale).max(0.1);
                    let (base_l, base_r) = strip_carriageway_extents(sec);
                    let map_f = |u: f64| {
                        let us = if u >= 0.0 { u * (hr / base_r) } else { u * (hl / base_l) };
                        let f = if m.at_start {
                            ((us + hl) / (hl + hr)).clamp(0.0, 1.0)
                        } else {
                            ((hr - us) / (hl + hr)).clamp(0.0, 1.0)
                        };
                        if flip { 1.0 - f } else { f }
                    };
                    let a = map_f(u_lo);
                    let b = map_f(u_hi);
                    (a.min(b), a.max(b))
                };
                let b0: Vec<(SurfaceKind, f64, f64)> = s0
                    .strips
                    .iter()
                    .filter_map(|st| {
                        let sk = match st.kind {
                            StripKind::BikeOnly => SurfaceKind::BikeLane,
                            StripKind::Median | StripKind::RefugeIsland => SurfaceKind::Median,
                            StripKind::TransitPlatform => SurfaceKind::Sidewalk,
                            _ => return None,
                        };
                        let (a, b) = mouth_fracs(m0, s0, tc0, st.u_lo, st.u_hi, false);
                        Some((sk, a, b))
                    })
                    .collect();
                let b1: Vec<(SurfaceKind, f64, f64)> = s1
                    .strips
                    .iter()
                    .filter_map(|st| {
                        let sk = match st.kind {
                            StripKind::BikeOnly => SurfaceKind::BikeLane,
                            StripKind::Median | StripKind::RefugeIsland => SurfaceKind::Median,
                            StripKind::TransitPlatform => SurfaceKind::Sidewalk,
                            _ => return None,
                        };
                        let (a, b) = mouth_fracs(m1, s1, tc1, st.u_lo, st.u_hi, true);
                        Some((sk, a, b))
                    })
                    .collect();
                let mut used_b1 = vec![false; b1.len()];
                for &(sk0, a0, c0) in &b0 {
                    let mid0 = 0.5 * (a0 + c0);
                    let mut best: Option<(usize, f64)> = None;
                    for (j_idx, &(sk1, a1, c1)) in b1.iter().enumerate() {
                        if used_b1[j_idx] || sk1 != sk0 {
                            continue;
                        }
                        let dm = (mid0 - 0.5 * (a1 + c1)).abs();
                        if dm <= 0.18 && best.is_none_or(|b| dm < b.1) {
                            best = Some((j_idx, dm));
                        }
                    }
                    if let Some((j_idx, _)) = best {
                        used_b1[j_idx] = true;
                        let (_, a1, c1) = b1[j_idx];
                        let lerp_p = |p: P2, q: P2, t: f64| [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
                        let p0_lo = lerp_p(m0.left_pt, m0.right_pt, a0);
                        let p0_hi = lerp_p(m0.left_pt, m0.right_pt, c0);
                        let p1_lo = lerp_p(m1.right_pt, m1.left_pt, a1);
                        let p1_hi = lerp_p(m1.right_pt, m1.left_pt, c1);
                        let mut quad = vec![p0_lo, p0_hi, p1_hi, p1_lo];
                        crate::geom2d::ensure_positive_winding(&mut quad);
                        for clipped in crate::geom2d::poly_intersection(&quad, &j.polygon) {
                            if clipped.outer.len() >= 3 && crate::geom2d::polygon_area(&clipped.outer) > 0.05 {
                                bridged_strips.push((sk0, clipped.outer));
                            }
                        }
                    }
                }
            }
        }

        // Reuse the precomputed curbed exterior corner fillet polylines for this junction
        // (guaranteed identical to Step 1's seam-pinned heights!) and build matching gutter ribbons.
        let curbed_fillet_polylines = &curbed_fillet_polylines_by_j[ji];
        if j.level_id == 0 && j.polygon.len() >= 3 && heights.gutter_width_m > 0.05 {
            if !curbed_fillet_polylines.is_empty() {
                // Extend ribbon quads slightly outside `j.polygon` (outer_pad_m = 0.02 m) so
                // `poly_difference(&j.polygon, &gutter_cutters)` slices cleanly past the outer
                // boundary without leaving zero-width folded boundary hairpins along leg mouths!
                let mut gutter_quads: Vec<Vec<P2>> = Vec::new();
                for fpts in curbed_fillet_polylines {
                    gutter_quads.extend(build_inward_ribbon_quads(
                        fpts,
                        heights.gutter_width_m,
                        0.02,
                        &j.polygon,
                    ));
                }
                if !gutter_quads.is_empty() {
                    let existing_bridged: Vec<Vec<P2>> =
                        bridged_strips.iter().map(|(_, p)| p.clone()).collect();
                    for u_shape in crate::geom2d::poly_union(&gutter_quads) {
                        for clipped in crate::geom2d::poly_intersection(&u_shape.outer, &j.polygon) {
                            let pieces = if existing_bridged.is_empty() {
                                vec![clipped]
                            } else {
                                crate::geom2d::poly_difference(&clipped.outer, &existing_bridged)
                            };
                            for gp in pieces {
                                if gp.outer.len() >= 3 && crate::geom2d::polygon_area(&gp.outer) > 0.04 {
                                    bridged_strips.push((SurfaceKind::Gutter, gp.outer));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pre-filter higher-priority road hosts for clipped junctions (higher-priority junctions,
        // plus foreign corridors for <= 2-leg joints that can be clipped against larger corridors).
        let jbb = j_bboxes[ji];
        let my_j_rank = j_rank[ji];
        let j_host_js: Vec<usize> = jlayout
            .junctions
            .iter()
            .enumerate()
            .filter(|&(oji, oj)| {
                oji != ji
                    && oj.level_id == j.level_id
                    && oj.polygon.len() >= 3
                    && j_rank[oji] < my_j_rank
                    && crate::geom2d::bboxes_overlap(jbb, j_bboxes[oji], seam_blend_dist + 0.1)
            })
            .map(|(oji, _)| oji)
            .collect();
        let j_host_cs: Vec<usize> = if j.leg_mouths.len() <= 2 {
            jlayout
                .trimmed_corridors
                .iter()
                .enumerate()
                .filter(|&(oci, otc)| {
                    otc.level_id == j.level_id
                        && otc.carriageway_polygon.len() >= 3
                        && !j.leg_mouths.iter().any(|m| m.corridor_idx == oci)
                        && crate::geom2d::bboxes_overlap(jbb, corr_bboxes[oci], seam_blend_dist + 0.1)
                })
                .map(|(oci, _)| oci)
                .collect()
        } else {
            Vec::new()
        };

        let min_dist_to_curbed_fillets = |p: P2| -> f64 {
            let mut best = f64::INFINITY;
            for fpts in curbed_fillet_polylines {
                for seg in fpts.windows(2) {
                    best = best.min(crate::geom2d::project_point_to_segment(p, seg[0], seg[1]).2);
                }
            }
            best
        };

        // Subdivide every junction perimeter edge (especially wide arterial leg mouths,
        // `JunctionPad <-> Gutter / BikeLane` boundaries, and 128 m tile border cuts!) at exact
        // shared boundary pins + corridor strip boundaries + <= 2.0 m steps so adjacent surfaces
        // weld vertex-for-vertex with ZERO T-junction hairline cracks across the gutter lip kink!
        let subdivide_j_ring = |ring: &[P2], match_mouths: bool, extra_pins: &[P2]| -> Vec<P2> {
            let n = ring.len();
            if n < 3 {
                return ring.to_vec();
            }
            let mut out = Vec::with_capacity(n * 4);
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                let ab = [b[0] - a[0], b[1] - a[1]];
                let ab_len = ab[0].hypot(ab[1]);
                if ab_len < 0.05 {
                    out.push(a);
                    continue;
                }
                let ab_len2 = ab_len * ab_len;
                let mut ts: Vec<f64> = Vec::new();
                let mut on_mouth = false;
                if match_mouths {
                    for m in &j.leg_mouths {
                        let (_, _, d_a) = crate::geom2d::project_point_to_segment(a, m.left_pt, m.right_pt);
                        let (_, _, d_b) = crate::geom2d::project_point_to_segment(b, m.left_pt, m.right_pt);
                        if d_a > 0.05 || d_b > 0.05 {
                            continue;
                        }
                        on_mouth = true;
                        let sec = &sections[m.corridor_idx];
                        let tc = &jlayout.trimmed_corridors[m.corridor_idx];
                        let s_pos = if m.at_start {
                            tc.trim_start_m
                        } else {
                            (net.corridors[m.corridor_idx].length() - tc.trim_end_m).max(0.0)
                        };
                        let hl = (sec.carriageway_half_left_at(s_pos) * tc.left_scale).max(0.1);
                        let hr = (sec.carriageway_half_right_at(s_pos) * tc.right_scale).max(0.1);
                        let (base_l, base_r) = strip_carriageway_extents(sec);
                        let map_u = |u: f64| -> P2 {
                            let us = if u >= 0.0 { u * (hr / base_r) } else { u * (hl / base_l) };
                            let f = if m.at_start {
                                ((us + hl) / (hl + hr)).clamp(0.0, 1.0)
                            } else {
                                ((hr - us) / (hl + hr)).clamp(0.0, 1.0)
                            };
                            [
                                m.left_pt[0] + (m.right_pt[0] - m.left_pt[0]) * f,
                                m.left_pt[1] + (m.right_pt[1] - m.left_pt[1]) * f,
                            ]
                        };
                        {
                            let p0 = map_u(0.0);
                            let t0 = ((p0[0] - a[0]) * ab[0] + (p0[1] - a[1]) * ab[1]) / ab_len2;
                            if t0 > 1e-4 && t0 < 1.0 - 1e-4 {
                                ts.push(t0);
                            }
                        }
                        for st in &sec.strips {
                            if !st.kind.is_carriageway() {
                                continue;
                            }
                            for u in [st.u_lo, st.u_hi] {
                                let p = map_u(u);
                                let t = ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / ab_len2;
                                if t > 1e-4 && t < 1.0 - 1e-4 {
                                    ts.push(t);
                                }
                            }
                        }
                    }
                }
                if on_mouth {
                    out.push(a);
                    if !ts.is_empty() {
                        ts.sort_by(|x, y| x.total_cmp(y));
                        let min_dt = 0.02 / ab_len;
                        let mut last_t = 0.0;
                        for t in ts {
                            if t - last_t >= min_dt && 1.0 - t >= min_dt {
                                out.push([a[0] + ab[0] * t, a[1] + ab[1] * t]);
                                last_t = t;
                            }
                        }
                    }
                } else {
                    // Collect shared pins on `(a, b)` first, then subdivide each pinned sub-span
                    // uniformly at <= 2.0 m so both polygons sharing a boundary edge emit identical
                    // intermediate vertices (0 T-junctions across `JunctionPad <-> Gutter / BikeLane`!).
                    let mut on_edge: Vec<(f64, P2)> = Vec::new();
                    for &pin in extra_pins {
                        let (q, t, d) = crate::geom2d::project_point_to_segment(pin, a, b);
                        if d <= 0.004 && t > 1e-4 && t < 1.0 - 1e-4 {
                            on_edge.push((t, q));
                        }
                    }
                    on_edge.sort_by(|x, y| x.0.total_cmp(&y.0));
                    let mut chain = Vec::with_capacity(on_edge.len() + 2);
                    chain.push(a);
                    for (_, pt) in on_edge {
                        if dist(*chain.last().unwrap(), pt) > 0.01 && dist(pt, b) > 0.01 {
                            chain.push(pt);
                        }
                    }
                    chain.push(b);
                    for span in chain.windows(2) {
                        let (p0, p1) = (span[0], span[1]);
                        out.push(p0);
                        subdivide_span_tile_invariant(p0, p1, 2.0, &mut out);
                    }
                }
            }
            out
        };

        let mut emit_j_surface = |outer: &[P2], holes: &[Vec<P2>], skind: SurfaceKind, extra_pins: &[P2]| {
            let rgba = color_for_surface(skind);
            let flags = j_lvl_flag
                | (if skind == SurfaceKind::JunctionPad { sem_flags::JUNCTION } else { 0 })
                | (if skind == SurfaceKind::Gutter { sem_flags::LOW_SPOT } else { 0 })
                | sem_flags::NO_PARK_ZONE;
            for (tkey, poly_outer, poly_holes) in clip_poly_per_tile(outer, holes) {
                let dense_outer = subdivide_j_ring(&poly_outer, true, extra_pins);
                let dense_holes: Vec<Vec<P2>> = poly_holes
                    .iter()
                    .map(|h| subdivide_j_ring(h, false, extra_pins))
                    .collect();
                let (verts, mut tris) = triangulate_polygon(&dense_outer, &dense_holes);
                crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
                let vert_pts: Vec<[f64; 3]> = verts
                    .iter()
                    .map(|&p2| {
                        let y_own = eval_junction_raw_y(ji, p2);
                        let on_own_mouth = j.leg_mouths.iter().any(|m| {
                            crate::geom2d::project_point_to_segment(p2, m.left_pt, m.right_pt).2 <= 0.025
                        });
                        let y = if on_own_mouth || (j_host_js.is_empty() && j_host_cs.is_empty()) {
                            y_own
                        } else {
                            let mut best: Option<(P2, f64, f64)> = None;
                            for &oji in &j_host_js {
                                let (q, d) = closest_point_on_ring(p2, &jlayout.junctions[oji].polygon);
                                if d < seam_blend_dist && best.is_none_or(|b| d < b.1 - 1e-4) {
                                    best = Some((q, d, eval_junction_raw_y(oji, q)));
                                }
                            }
                            for &oci in &j_host_cs {
                                for poly in jlayout.trimmed_corridors[oci].all_carriageway_polygons() {
                                    let (q, d) = closest_point_on_ring(p2, poly);
                                    if d < seam_blend_dist && best.is_none_or(|b| d < b.1 - 1e-4) {
                                        best = Some((q, d, eval_corridor_raw_y(oci, q)));
                                    }
                                }
                            }
                            blend_to_host(j.level_id, p2, y_own, best)
                        };
                        [p2[0], y, p2[1]]
                    })
                    .collect();
                let vert_gdists: Vec<f32> = if skind == SurfaceKind::Gutter && !curbed_fillet_polylines.is_empty() {
                    verts
                        .iter()
                        .map(|&p2| min_dist_to_curbed_fillets(p2).clamp(0.0, heights.gutter_width_m) as f32)
                        .collect()
                } else {
                    Vec::new()
                };
                let b = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                for tri in tris {
                    let pts = tri.map(|vi| vert_pts[vi]);
                    let sems = tri.map(|vi| {
                        let p2 = verts[vi];
                        let g_dist = vert_gdists.get(vi).copied().unwrap_or(-1.0);
                        let mut sem = VertexSemantics {
                            surface_kind: skind as u8,
                            material_id: material_id_for(skind),
                            lane_id: 0,
                            uv: [(p2[0] - j.center[0]) as f32, (p2[1] - j.center[1]) as f32],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: 0.0,
                            gutter_dist_m: g_dist,
                            wear_seed: j_seed,
                            flags,
                        };
                        stamp_paving(&mut sem, skind, j_paving);
                        sem
                    });
                    b.push_tri(pts, rgba, skind, sems);
                }
            }
        };

        if bridged_strips.is_empty() {
            emit_j_surface(&j.polygon, &j.holes, SurfaceKind::JunctionPad, &[]);
        } else {
            // For `Gutter` ribbons, subtract their unclipped outward-padded union (extended 2 cm
            // outside `j.polygon`) from `j.polygon` so `poly_difference` never leaves zero-width
            // boundary hairpins along wide crowned leg mouths!
            let mut sub_polys: Vec<Vec<P2>> = bridged_strips
                .iter()
                .filter(|(sk, _)| *sk != SurfaceKind::Gutter)
                .map(|(_, p)| p.clone())
                .collect();
            if !curbed_fillet_polylines.is_empty() {
                let mut cut_quads: Vec<Vec<P2>> = Vec::new();
                for fpts in curbed_fillet_polylines {
                    cut_quads.extend(build_inward_ribbon_quads(
                        fpts,
                        heights.gutter_width_m,
                        0.02,
                        &j.polygon,
                    ));
                }
                for u_shape in crate::geom2d::poly_union(&cut_quads) {
                    sub_polys.push(u_shape.outer);
                }
            }
            let pad_shapes = crate::geom2d::poly_difference(&j.polygon, &sub_polys);
            let mut j_shared_pins: Vec<P2> = Vec::new();
            for sh in &pad_shapes {
                j_shared_pins.extend_from_slice(&sh.outer);
                for h in &sh.holes {
                    j_shared_pins.extend_from_slice(h);
                }
            }
            for (_, bpoly) in &bridged_strips {
                j_shared_pins.extend_from_slice(bpoly);
            }
            for shape in pad_shapes {
                let mut all_holes = shape.holes;
                all_holes.extend(j.holes.iter().cloned());
                emit_j_surface(&shape.outer, &all_holes, SurfaceKind::JunctionPad, &j_shared_pins);
            }
            for (skind, bpoly) in &bridged_strips {
                if *skind == SurfaceKind::Median && bpoly.len() >= 3 {
                    median_polys.push((j.level_id, crate::geom2d::bbox(bpoly), bpoly.clone()));
                }
                emit_j_surface(bpoly, &[], *skind, &j_shared_pins);
            }
        }

        // Emit vertical kerb faces along every curbed ground junction corner fillet (skipping
        // curb ramp openings, crosswalks, and overlaps with adjacent roads).
        if !curbed_fillet_polylines.is_empty() {
            let kf_rgba = color_for_surface(SurfaceKind::CurbFace);
            for (fi, fpts) in curbed_fillet_polylines.iter().enumerate() {
                let dense_f = subdivide_polyline_edges(fpts, 1.5);
                let mut s_acc = 0.0;
                for seg in dense_f.windows(2) {
                    let (mut a, mut b) = (seg[0], seg[1]);
                    let seg_len = crate::geom2d::dist(a, b);
                    if seg_len < 0.05 {
                        s_acc += seg_len;
                        continue;
                    }
                    let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                    let q1 = [a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25];
                    let q3 = [a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75];
                    let in_ramp = j.curb_ramps.iter().any(|r| {
                        r.polygon.len() >= 3
                            && (point_in_polygon(mid, &r.polygon)
                                || crate::geom2d::dist(mid, r.kerb_point) <= r.width_m * 0.55)
                    });
                    let in_cw = contract.pedestrian_graph.crosswalks.iter().any(|cw| {
                        cw.level_id == 0 && cw.polygon_2d.len() >= 3 && point_in_polygon(mid, &cw.polygon_2d)
                    });
                    if in_ramp || in_cw || pt_in_sb_env(mid, 0.15) {
                        s_acc += seg_len;
                        continue;
                    }
                    let dir = normalize(sub(b, a));
                    let mut in_n = crate::geom2d::left_normal(dir);
                    if !point_in_polygon(add(mid, scale(in_n, 0.15)), &j.polygon) {
                        in_n = [-in_n[0], -in_n[1]];
                    }
                    // Ensure face normal `(b - a) x (+Y) = (-dz, dx)` points INTO the roadway (`in_n`).
                    let d = sub(b, a);
                    if (-d[1] * in_n[0] + d[0] * in_n[1]) < 0.0 {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let out_n = [-in_n[0], -in_n[1]];
                    // Suppress tight 180-deg hairpin fillet self-folds (e.g. Lombard St switchbacks)
                    // where the fillet curves strictly inside `j.polygon` or flips outward into it.
                    if (point_in_polygon(mid, &j.polygon)
                        && crate::geom2d::distance_to_ring_boundary(mid, &j.polygon) > 0.15)
                        || point_in_polygon(add(mid, scale(out_n, 0.20)), &j.polygon)
                    {
                        s_acc += seg_len;
                        continue;
                    }
                    let out_is_road = [q1, mid, q3].iter().any(|&pt| {
                        [0.15, 0.35, 0.65].iter().any(|&off| {
                            let op = add(pt, scale(out_n, off));
                            let op_bb = (op, op);
                            jlayout.junctions.iter().enumerate().any(|(oji, oj)| {
                                oj.level_id == 0
                                    && oj.polygon.len() >= 3
                                    && crate::geom2d::bboxes_overlap(op_bb, j_bboxes[oji], 0.05)
                                    && point_in_polygon(op, &oj.polygon)
                            }) || jlayout.trimmed_corridors.iter().enumerate().any(|(oci, otc)| {
                                otc.level_id == 0
                                    && crate::geom2d::bboxes_overlap(op_bb, corr_bboxes[oci], 0.05)
                                    && otc.all_carriageway_polygons().any(|p| point_in_polygon(op, p))
                            })
                        })
                    });
                    if out_is_road {
                        s_acc += seg_len;
                        continue;
                    }
                    let da = terrain.sample_street_datum(a[0], a[1]) + heights.road_lift_m;
                    let db = terrain.sample_street_datum(b[0], b[1]) + heights.road_lift_m;
                    let ya_bot = da - heights.gutter_depth_m;
                    let yb_bot = db - heights.gutter_depth_m;
                    let ya_top = heights.curb_top_y(da);
                    let yb_top = heights.curb_top_y(db);
                    let is_red = is_red_curb_pt(mid);
                    let flags = if is_red { sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE } else { 0 };
                    let rgba = if is_red { pack_rgba([206, 46, 42]) } else { kf_rgba };
                    let fillet_paving = nearest_leg_paving(mid);
                    let sem_for = |s_val: f64, h: f32| {
                        let mut sem = VertexSemantics {
                            surface_kind: SurfaceKind::CurbFace as u8,
                            material_id: material_id_for(SurfaceKind::CurbFace),
                            lane_id: 0,
                            uv: [s_val as f32, h],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: 0.0,
                            wear_seed: j_seed ^ (fi as u32),
                            flags,
                        };
                        stamp_paving(&mut sem, SurfaceKind::CurbFace, fillet_paving);
                        sem
                    };
                    let pa_b = [a[0], ya_bot, a[1]];
                    let pb_b = [b[0], yb_bot, b[1]];
                    let pa_t = [a[0], ya_top, a[1]];
                    let pb_t = [b[0], yb_top, b[1]];
                    let sa_b = sem_for(s_acc, 0.0);
                    let sb_b = sem_for(s_acc + seg_len, 0.0);
                    let sa_t = sem_for(s_acc, heights.curb_height_m as f32);
                    let sb_t = sem_for(s_acc + seg_len, heights.curb_height_m as f32);
                    emit_tri!([pa_b, pb_b, pb_t], rgba, SurfaceKind::CurbFace, [sa_b, sb_b, sb_t]);
                    emit_tri!([pa_b, pb_t, pa_t], rgba, SurfaceKind::CurbFace, [sa_b, sb_t, sa_t]);
                    s_acc += seg_len;
                }
            }
        }

        // Curb ramps (with tactile warning dome flag!) — Near LOD only.
        if lod != StreetscapeLod::Near {
            continue;
        }

        // Multimodal S3 junction islands (Near LOD): raised corner refuge islands, pork-chop /
        // splitter / DDI islands, Turbo spiral curbs, and mountable roundabout truck aprons / Mini domes.
        // Elevated cleanly above `JunctionPad` with perimeter `CurbFace` skirts (zero z-fighting!)
        // and added to `median_polys` so Step 5 markings never paint across raised islands.
        let mut emit_raised_j_island = |poly: &[P2], holes: &[Vec<P2>], lift_m: f64, top_kind: SurfaceKind, seed_salt: u32| {
            if poly.len() < 3 || crate::geom2d::polygon_area(poly) < 0.05 {
                return;
            }
            if lift_m >= heights.curb_height_m * 0.45 {
                median_polys.push((j.level_id, crate::geom2d::bbox(poly), poly.to_vec()));
            }
            let top_rgba = color_for_surface(top_kind);
            let face_rgba = color_for_surface(SurfaceKind::CurbFace);
            for (tkey, po, ph) in clip_poly_per_tile(poly, holes) {
                let d_po = subdivide_ring_edges(&po, 2.0);
                let d_ph: Vec<Vec<P2>> = ph.iter().map(|h| subdivide_ring_edges(h, 2.0)).collect();
                let (iv, it) = triangulate_polygon(&d_po, &d_ph);
                let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                for tri in it {
                    let pts = tri.map(|vi| {
                        let p2 = iv[vi];
                        let y = eval_junction_raw_y(ji, p2) + lift_m;
                        [p2[0], y, p2[1]]
                    });
                    let sems = tri.map(|vi| {
                        let p2 = iv[vi];
                        let mut sem = VertexSemantics {
                            surface_kind: top_kind as u8,
                            material_id: material_id_for(top_kind),
                            lane_id: 0,
                            uv: [(p2[0] - j.center[0]) as f32, (p2[1] - j.center[1]) as f32],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: 0.0,
                            wear_seed: j_seed ^ seed_salt,
                            flags: j_lvl_flag | sem_flags::NO_PARK_ZONE,
                        };
                        stamp_paving(&mut sem, top_kind, j_paving);
                        sem
                    });
                    tb.push_tri(pts, top_rgba, top_kind, sems);
                }
            }
            if lift_m >= 0.03 {
                let dense_rim = subdivide_ring_edges(poly, 2.0);
                let rn_len = dense_rim.len();
                let mut s_acc = 0.0;
                for k in 0..rn_len {
                    let a = dense_rim[k];
                    let b = dense_rim[(k + 1) % rn_len];
                    let sl = dist(a, b);
                    if sl < 0.03 {
                        continue;
                    }
                    let ya_b = eval_junction_raw_y(ji, a);
                    let yb_b = eval_junction_raw_y(ji, b);
                    let sem_f = |s_v: f64, h_v: f32| {
                        let mut sem = VertexSemantics {
                            surface_kind: SurfaceKind::RetainingWall as u8,
                            material_id: material_id_for(SurfaceKind::CurbFace),
                            lane_id: 0,
                            uv: [s_v as f32, h_v],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: 0.0,
                            wear_seed: j_seed ^ seed_salt,
                            flags: j_lvl_flag | sem_flags::NO_PARK_ZONE,
                        };
                        stamp_paving(&mut sem, SurfaceKind::CurbFace, j_paving);
                        sem
                    };
                    let pa_b = [a[0], ya_b, a[1]];
                    let pb_b = [b[0], yb_b, b[1]];
                    let pa_t = [a[0], ya_b + lift_m, a[1]];
                    let pb_t = [b[0], yb_b + lift_m, b[1]];
                    let sa_b = sem_f(s_acc, 0.0);
                    let sb_b = sem_f(s_acc + sl, 0.0);
                    let sa_t = sem_f(s_acc, lift_m as f32);
                    let sb_t = sem_f(s_acc + sl, lift_m as f32);
                    emit_tri!([pa_b, pb_b, pb_t], face_rgba, SurfaceKind::RetainingWall, [sa_b, sb_b, sb_t]);
                    emit_tri!([pa_b, pb_t, pa_t], face_rgba, SurfaceKind::RetainingWall, [sa_b, sb_t, sa_t]);
                    s_acc += sl;
                }
            }
        };

        for (ii, isl) in j.corner_refuge_islands.iter().enumerate() {
            emit_raised_j_island(isl, &[], heights.curb_height_m, SurfaceKind::Sidewalk, 0x1100 ^ ii as u32);
        }
        for (ii, isl) in j.splitter_islands.iter().enumerate() {
            emit_raised_j_island(isl, &[], heights.curb_height_m, SurfaceKind::Median, 0x2200 ^ ii as u32);
        }
        for (ii, curb) in j.spiral_curbs.iter().enumerate() {
            emit_raised_j_island(curb, &[], heights.curb_height_m * 0.55, SurfaceKind::CurbTop, 0x3300 ^ ii as u32);
        }
        if let Some(ref apron) = j.truck_apron_ring {
            if j.holes.is_empty() {
                emit_raised_j_island(apron, &[], 0.035, SurfaceKind::Plaza, 0x4400);
            } else {
                for sh in crate::geom2d::poly_difference(apron, &j.holes) {
                    emit_raised_j_island(&sh.outer, &sh.holes, 0.04, SurfaceKind::Plaza, 0x4401);
                }
            }
        }
        let ramp_rgba = color_for_surface(SurfaceKind::CurbRamp);
        for r in &j.curb_ramps {
            if j.level_id == 0 {
                // Verify the ramp apron actually seats onto a ground sidewalk (never floats over
                // open air, planters, or hairpin bends).
                let r_mid = crate::geom2d::polygon_centroid(&r.polygon);
                if pt_in_sb_env(r_mid, 0.15)
                    || pt_in_sb_env(r.kerb_point, 0.15)
                    || r.polygon.iter().any(|&p| pt_in_sb_env(p, 0.05))
                    || pt_near_stair(r_mid, 2.2)
                    || pt_near_stair(r.kerb_point, 2.2)
                {
                    continue;
                }
                let on_walk = blocks.blocks.iter().any(|b| {
                    b.kerb_loop.len() >= 3
                        && point_in_polygon(r_mid, &b.kerb_loop)
                        && !b.sidewalk_inner_loop.as_ref().is_some_and(|in_r| {
                            in_r.len() >= 3 && point_in_polygon(r_mid, in_r)
                        })
                }) || blocks.exterior_strips.iter().any(|e| {
                    e.kind != StripKind::Verge
                        && e.polygon.len() >= 3
                        && point_in_polygon(r_mid, &e.polygon)
                        && !e.holes.iter().any(|h| h.len() >= 3 && point_in_polygon(r_mid, h))
                });
                if !on_walk {
                    continue;
                }
            }
            let (rv, rt) = triangulate_polygon(&r.polygon, &[]);
            let r_seed = (r.id & 0xFFFF_FFFF) as u32;
            let r_paving = nearest_leg_paving(r.kerb_point);
            let elev_base_y = eval_junction_raw_y(ji, r.kerb_point);
            for tri in rt {
                let pts = tri.map(|vi| {
                    let p2 = rv[vi];
                    let d_back = ((p2[0] - r.kerb_point[0]) * r.outward_normal[0]
                        + (p2[1] - r.kerb_point[1]) * r.outward_normal[1])
                        .clamp(0.0, r.run_m);
                    let frac = d_back / r.run_m.max(0.1);
                    // Sample per-vertex terrain on ground ramps so steep SF hills (27% grade)
                    // never project a flat horizontal yellow triangle 50 cm into mid-air, and
                    // match the gutter invert at `frac == 0` cleanly!
                    let y = if j.level_id == 0 {
                        let base_y = terrain.sample_street_datum(p2[0], p2[1]) + heights.road_lift_m;
                        (base_y - heights.gutter_depth_m) + frac * heights.curb_height_m + 0.004
                    } else {
                        elev_base_y + frac * heights.curb_height_m + 0.004
                    };
                    [p2[0], y, p2[1]]
                });
                let sems = tri.map(|vi| {
                    let p2 = rv[vi];
                    let mut sem = VertexSemantics {
                        surface_kind: SurfaceKind::CurbRamp as u8,
                        material_id: material_id_for(SurfaceKind::CurbRamp),
                        lane_id: 0,
                        uv: [(p2[0] - r.kerb_point[0]) as f32, (p2[1] - r.kerb_point[1]) as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: 0.0,
                        wear_seed: r_seed,
                        flags: sem_flags::TACTILE_DOME | sem_flags::NO_PARK_ZONE,
                    };
                    stamp_paving(&mut sem, SurfaceKind::CurbRamp, r_paving);
                    sem
                });
                emit_tri!(pts, ramp_rgba, SurfaceKind::CurbRamp, sems);
            }
        }
    }

    // 3. Enclosed City Block Perimeter Sidewalks (Near & Far LOD; Coarse keeps carriageways + junctions only).
    if lod == StreetscapeLod::Coarse {
        let tiles = builders.into_iter().map(|(k, b)| (k, b.finish())).collect();
        return MeshWorld { tiles };
    }
    let walk_rgba = color_for_surface(SurfaceKind::Sidewalk);
    let curb_top_rgba = color_for_surface(SurfaceKind::CurbTop);

    // Pre-index all ground road polygon AABBs once so EVERY `CurbTop`, `CityBlock` sidewalk, and
    // `ExteriorWalkStrip` evaluates the EXACT same continuous cross-sloped height field
    // `sidewalk_y(terrain + road_lift_m, min_dist_to_roads(p).min(walk_slope_cap_m))` ->
    // 0.000 mm continuity across `CurbFace <-> CurbTop <-> Sidewalk <-> ExteriorWalkStrip` and
    // across 128 m tile borders!
    let ground_road_refs: Vec<((P2, P2), &[P2])> = jlayout
        .trimmed_corridors
        .iter()
        .filter(|tc| tc.level_id == 0)
        .flat_map(|tc| tc.all_carriageway_polygons())
        .map(|p| (crate::geom2d::bbox(p), p.as_slice()))
        .chain(
            jlayout
                .junctions
                .iter()
                .filter(|j| j.level_id == 0 && j.polygon.len() >= 3)
                .map(|j| (crate::geom2d::bbox(&j.polygon), j.polygon.as_slice())),
        )
        .collect();
    let walk_slope_cap_m = heights.curb_height_m * 10.0;

    // Helper for per-face sidewalk & curb paving resolution when `--real-paving` is active:
    // finds the nearest bordering ground corridor kerb edge (with a modest corner preference for
    // explicit OSM/overlay corridors like Market St so brick + granite curb wraps corners cleanly)
    // and mixes a deterministic per-block-face `BlockSlabVariation`.
    let resolve_face_paving = |pt: P2,
                               owner_id: u64,
                               local_corrs: &[usize],
                               fallback_ci: Option<usize>|
     -> Option<ResolvedPaving> {
        let plan = paving?;
        let mut best: Option<(f64, usize)> = None;
        for &ci in local_corrs {
            let tc = &jlayout.trimmed_corridors[ci];
            let mut d = f64::INFINITY;
            for edge in [&tc.left_kerb_edge, &tc.right_kerb_edge] {
                for seg in edge.windows(2) {
                    d = d.min(crate::geom2d::project_point_to_segment(pt, seg[0], seg[1]).2);
                }
            }
            if !d.is_finite() {
                continue;
            }
            let Some(&rp) = plan.corridors.get(ci) else { continue };
            let bonus = if d <= 5.0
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
        let chosen_ci = best.map(|(_, ci)| ci).or(fallback_ci);
        if let Some(ci) = chosen_ci {
            if let Some(&rp) = plan.corridors.get(ci) {
                let face_id = owner_id ^ net.corridors[ci].id.rotate_left(17);
                return Some(with_block_variation(rp, face_id));
            }
        }
        // Rare isolated pedestrian island touching only junctions: fall back to nearest junction.
        let mut best_j: Option<(f64, usize)> = None;
        for (ji, j) in jlayout.junctions.iter().enumerate() {
            if j.level_id != 0 {
                continue;
            }
            let d = dist(pt, j.center);
            if best_j.is_none_or(|b| d < b.0) {
                best_j = Some((d, ji));
            }
        }
        best_j
            .and_then(|(_, ji)| plan.junctions.get(ji).copied())
            .map(|rp| with_block_variation(rp, owner_id))
    };

    for b in &blocks.blocks {
        let b_seed = (b.id & 0xFFFF_FFFF) as u32;
        let bbb = crate::geom2d::bbox(&b.kerb_loop);
        if !hits_target(bbb, 0.5) {
            continue;
        }
        let block_paving_corrs: Vec<usize> = if paving.is_some() {
            jlayout
                .trimmed_corridors
                .iter()
                .enumerate()
                .filter(|&(ci, tc)| {
                    tc.level_id == 0
                        && crate::geom2d::bboxes_overlap(bbb, corr_bboxes[ci], 8.0)
                })
                .map(|(ci, _)| ci)
                .collect()
        } else {
            Vec::new()
        };
        // Detect enclosed planted/palm median blocks sandwiched between opposing one-way
        // carriageways of a boulevard with a special median paving rule (e.g., The Embarcadero
        // palm medians -> `PavingMaterial::GraniteSett` + `CurbMaterial::GraniteCurb`).
        let block_median_override: Option<(PavingMaterial, CurbMaterial)> =
            if paving.is_some() && b.area_m2 < 4000.0 && block_paving_corrs.len() >= 2 {
                let mut med_sides: Vec<(PavingMaterial, CurbMaterial, P2)> = Vec::new();
                for &ci in &block_paving_corrs {
                    let mc = &net.corridors[ci];
                    let Some((mp, mcp)) = crate::paving_material::median_paving_override(
                        &mc.name,
                        &contract.rulebook_id,
                    ) else {
                        continue;
                    };
                    let tc = &jlayout.trimmed_corridors[ci];
                    if tc.centerline.len() < 2 {
                        continue;
                    }
                    let touches = [&tc.left_kerb_edge, &tc.right_kerb_edge].iter().any(|edge| {
                        edge.iter().any(|&p| {
                            crate::geom2d::distance_to_ring_boundary(p, &b.kerb_loop) <= 2.0
                        })
                    });
                    if !touches {
                        continue;
                    }
                    let d_raw = sub(*tc.centerline.last().unwrap(), tc.centerline[0]);
                    if d_raw[0].hypot(d_raw[1]) < 0.5 {
                        continue;
                    }
                    let mut dir = normalize(d_raw);
                    if mc.oneway == crate::ingest::SourceOneway::Reverse {
                        dir = scale(dir, -1.0);
                    }
                    med_sides.push((mp, mcp, dir));
                }
                let mut found = None;
                'med_pair: for a in 0..med_sides.len() {
                    for b_i in (a + 1)..med_sides.len() {
                        if med_sides[a].0 == med_sides[b_i].0
                            && (med_sides[a].2[0] * med_sides[b_i].2[0]
                                + med_sides[a].2[1] * med_sides[b_i].2[1])
                                < -0.5
                        {
                            found = Some((med_sides[a].0, med_sides[a].1));
                            break 'med_pair;
                        }
                    }
                }
                found
            } else {
                None
            };
        let apply_block_med_override = |rp: Option<ResolvedPaving>| -> Option<ResolvedPaving> {
            match (rp, block_median_override) {
                (Some(mut r), Some((mp, mcp))) => {
                    r.sidewalk = mp;
                    r.curb = mcp;
                    r.sidewalk_tier = ResolutionTier::RegionalOverlay;
                    r.curb_tier = ResolutionTier::RegionalOverlay;
                    Some(r)
                }
                (other, _) => other,
            }
        };
        let local_roads: Vec<((P2, P2), &[P2])> = ground_road_refs
            .iter()
            .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(bbb, *rbb, walk_slope_cap_m + 2.0))
            .copied()
            .collect();
        let eval_walk_y = |p: P2| -> f64 {
            let (d_kerb, q_kerb) = min_dist_and_pt_to_roads(p, &local_roads);
            heights.eval_sidewalk_y(p, q_kerb, d_kerb, walk_slope_cap_m, terrain)
        };
        let block_cgs: Vec<&CarvedDrivewayGeom> = carved_geoms
            .iter()
            .filter(|cg| crate::geom2d::bboxes_overlap(bbb, cg.cutter_bbox, 0.1))
            .collect();
        let mut block_sw_cutters: Vec<Vec<P2>> = Vec::new();
        let mut block_ct_cutters: Vec<Vec<P2>> = Vec::new();
        let mut block_pins: Vec<P2> = Vec::new();
        for (ebb, ep) in &sb_envelopes {
            if crate::geom2d::bboxes_overlap(bbb, *ebb, 0.25) {
                block_sw_cutters.push(ep.clone());
                block_ct_cutters.push(ep.clone());
            }
        }
        for cg in &block_cgs {
            block_sw_cutters.push(cg.cutter_poly.clone());
            block_ct_cutters.push(cg.cutter_poly.clone());
            block_pins.extend_from_slice(&cg.back_pts);
            block_pins.push(cg.mid_pts[0]);
            block_pins.push(*cg.mid_pts.last().unwrap());
            block_pins.push(cg.front_pts[0]);
            block_pins.push(*cg.front_pts.last().unwrap());
            for tip in [&cg.tip_lo, &cg.tip_hi] {
                if let Some((tpoly, tquad)) = tip {
                    block_ct_cutters.push(tpoly.clone());
                    block_pins.extend_from_slice(tquad);
                }
            }
        }
        // Pin AB 413 red-curb endpoints onto `b.kerb_loop` and `k_in` so `CurbTop` splits crisply
        // at the exact 20 ft (6.096 m) corner daylighting boundary!
        for &(sbb, sp) in &red_curb_segs {
            if !crate::geom2d::bboxes_overlap(bbb, sbb, 0.4) {
                continue;
            }
            for &ep in [sp.first(), sp.last()].into_iter().flatten() {
                let (q_out, d_out) = closest_point_on_ring(ep, &b.kerb_loop);
                if d_out <= 0.30 {
                    block_pins.push(q_out);
                }
                if let Some(ref k_in) = b.kerb_inner_loop {
                    let (q_in, d_in) = closest_point_on_ring(ep, k_in);
                    if d_in <= 0.45 {
                        block_pins.push(q_in);
                    }
                }
            }
        }
        // Kerb top ring (between kerb_loop and kerb_inner_loop), clipped per 128 m tile before earcut.
        if let Some(ref k_in) = b.kerb_inner_loop {
            // Snap driveway red-curb-return inner corners onto `k_in` (when within 8 cm) so
            // `CurbTop`, red tips, and `Sidewalk` share bit-identical boundary vertices along
            // `k_in` with zero 1-2 cm curved-block or T-junction gaps on SF hills!
            let mut snapped_tips: Vec<([P2; 4], Option<ResolvedPaving>)> = Vec::new();
            for cg in &block_cgs {
                let tip_paving = access.driveways[cg.d_idx]
                    .corridor_idx
                    .and_then(&corridor_paving);
                for tip in [&cg.tip_lo, &cg.tip_hi] {
                    if let Some((_, tq_raw)) = tip {
                        let mid = [
                            (tq_raw[0][0] + tq_raw[1][0] + tq_raw[2][0] + tq_raw[3][0]) * 0.25,
                            (tq_raw[0][1] + tq_raw[1][1] + tq_raw[2][1] + tq_raw[3][1]) * 0.25,
                        ];
                        if !point_in_polygon(mid, &b.kerb_loop) || pt_in_sb_env(mid, 0.10) {
                            continue;
                        }
                        let mut tq = *tq_raw;
                        for idx in [2usize, 3] {
                            let (q_snap, d_snap) = closest_point_on_ring(tq[idx], k_in);
                            if d_snap <= 0.08 {
                                tq[idx] = q_snap;
                            }
                        }
                        block_pins.extend_from_slice(&tq);
                        snapped_tips.push((tq, tip_paving));
                    }
                }
            }
            let ct_shapes = if block_ct_cutters.is_empty() {
                vec![crate::geom2d::PolyShape {
                    outer: b.kerb_loop.clone(),
                    holes: vec![k_in.clone()],
                }]
            } else {
                let mut ct_holes = Vec::with_capacity(1 + block_ct_cutters.len());
                ct_holes.push(k_in.clone());
                ct_holes.extend(block_ct_cutters.iter().cloned());
                crate::geom2d::poly_difference(&b.kerb_loop, &ct_holes)
            };
            let mut sw_pins = block_pins.clone();
            for ct_shape in &ct_shapes {
                for (tkey, po, ph) in clip_poly_per_subcell(&ct_shape.outer, &ct_shape.holes, 8.0) {
                    let d_po = subdivide_ring_with_pins(&po, 3.0, &block_pins);
                    let d_ph: Vec<Vec<P2>> = ph
                        .iter()
                        .map(|h| subdivide_ring_with_pins(h, 3.0, &block_pins))
                        .collect();
                    // Share every emitted `CurbTop` vertex along `k_in` with `Sidewalk` so
                    // `CurbTop <-> Sidewalk` welds vertex-to-vertex with zero T-junction slits!
                    for &p in &d_po {
                        if crate::geom2d::distance_to_ring_boundary(p, k_in) <= 0.015 {
                            sw_pins.push(p);
                        }
                    }
                    for h in &d_ph {
                        for &p in h {
                            if crate::geom2d::distance_to_ring_boundary(p, k_in) <= 0.015 {
                                sw_pins.push(p);
                            }
                        }
                    }
                    let (verts, mut tris) = triangulate_polygon(&d_po, &d_ph);
                    crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
                    let sub_bb = crate::geom2d::bbox(&d_po);
                    let sub_roads: Vec<((P2, P2), &[P2])> = local_roads
                        .iter()
                        .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(sub_bb, *rbb, walk_slope_cap_m + 2.0))
                        .copied()
                        .collect();
                    let vert_ys: Vec<f64> = verts
                        .iter()
                        .map(|&p| {
                            let (d_kerb, q_kerb) = min_dist_and_pt_to_roads(p, &sub_roads);
                            heights.eval_sidewalk_y(p, q_kerb, d_kerb, walk_slope_cap_m, terrain)
                        })
                        .collect();
                    let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                    for tri in tris {
                        let pts = tri.map(|vi| [verts[vi][0], vert_ys[vi], verts[vi][1]]);
                        let c2 = [
                            (verts[tri[0]][0] + verts[tri[1]][0] + verts[tri[2]][0]) / 3.0,
                            (verts[tri[0]][1] + verts[tri[1]][1] + verts[tri[2]][1]) / 3.0,
                        ];
                        let is_red = is_red_curb_pt(c2);
                        let ct_flags = if is_red { sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE } else { 0 };
                        let ct_rgba = if is_red { pack_rgba([206, 46, 42]) } else { curb_top_rgba };
                        let ct_paving = apply_block_med_override(resolve_face_paving(c2, b.id, &block_paving_corrs, None));
                        let sems = tri.map(|vi| {
                            let mut sem = VertexSemantics {
                                surface_kind: SurfaceKind::CurbTop as u8,
                                material_id: material_id_for(SurfaceKind::CurbTop),
                                lane_id: 0,
                                uv: [verts[vi][0] as f32, verts[vi][1] as f32],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: 0.0,
                                wear_seed: b_seed,
                                flags: ct_flags,
                            };
                            stamp_paving(&mut sem, SurfaceKind::CurbTop, ct_paving);
                            sem
                        });
                        tb.push_tri(pts, ct_rgba, SurfaceKind::CurbTop, sems);
                    }
                }
            }
            // Emit exact crisp `RED_CURB | NO_PARK_ZONE` curb-return tips on this block's kerb top.
            for (tq, tip_paving) in snapped_tips {
                let q3 = tq.map(|p| [p[0], eval_walk_y(p), p[1]]);
                let qsem = tq.map(|p| {
                    let mut sem = VertexSemantics {
                        surface_kind: SurfaceKind::CurbTop as u8,
                        material_id: material_id_for(SurfaceKind::CurbTop),
                        lane_id: 0,
                        uv: [p[0] as f32, p[1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: 0.0,
                        wear_seed: b_seed,
                        flags: sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE,
                    };
                    stamp_paving(&mut sem, SurfaceKind::CurbTop, tip_paving);
                    sem
                });
                let red_rgba = pack_rgba([206, 46, 42]);
                emit_tri!([q3[0], q3[1], q3[2]], red_rgba, SurfaceKind::CurbTop, [qsem[0], qsem[1], qsem[2]]);
                emit_tri!([q3[0], q3[2], q3[3]], red_rgba, SurfaceKind::CurbTop, [qsem[0], qsem[2], qsem[3]]);
            }
            // Sidewalk throughway + furnishing ring (between kerb_inner_loop and sidewalk_inner_loop),
            // carved cleanly around any driveway aprons (and planted boulevard median beds) while
            // keeping the inner ADA clear path flat. Enclosed granite-sett boulevard medians (e.g.
            // The Embarcadero) fill solidly as `SurfaceKind::Median` instead of punching a building hole!
            let planted_bed: Option<&[P2]> = if block_median_override.is_none() {
                b.planted_median_bed.as_deref()
            } else {
                None
            };
            if let Some(bed) = planted_bed {
                sw_pins.extend_from_slice(bed);
            }
            let sw_top_kind = if block_median_override.is_some() {
                SurfaceKind::Median
            } else {
                SurfaceKind::Sidewalk
            };
            let sw_top_rgba = if block_median_override.is_some() {
                color_for_surface(SurfaceKind::Median)
            } else {
                walk_rgba
            };
            let mut sw_holes: Vec<Vec<P2>> = if block_median_override.is_some() {
                Vec::new()
            } else {
                b.sidewalk_inner_loop.iter().cloned().collect()
            };
            if let Some(bed) = planted_bed {
                sw_holes.push(bed.to_vec());
            }
            let sw_shapes = if block_sw_cutters.is_empty() && planted_bed.is_none() {
                vec![crate::geom2d::PolyShape {
                    outer: k_in.clone(),
                    holes: sw_holes,
                }]
            } else {
                sw_holes.extend(block_sw_cutters.iter().cloned());
                crate::geom2d::poly_difference(k_in, &sw_holes)
            };
            for sw_shape in &sw_shapes {
                for (tkey, po, ph) in clip_poly_per_subcell(&sw_shape.outer, &sw_shape.holes, 8.0) {
                    let d_po = subdivide_ring_with_pins(&po, 3.0, &sw_pins);
                    let d_ph: Vec<Vec<P2>> = ph
                        .iter()
                        .map(|h| subdivide_ring_with_pins(h, 3.0, &sw_pins))
                        .collect();
                    let (sv, mut st) = triangulate_polygon(&d_po, &d_ph);
                    crate::geom2d::delaunay_flip_tris(&sv, &mut st);
                    let sub_bb = crate::geom2d::bbox(&d_po);
                    let sub_roads: Vec<((P2, P2), &[P2])> = local_roads
                        .iter()
                        .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(sub_bb, *rbb, walk_slope_cap_m + 2.0))
                        .copied()
                        .collect();
                    let vert_ys: Vec<f64> = sv
                        .iter()
                        .map(|&p| {
                            let (d_kerb, q_kerb) = min_dist_and_pt_to_roads(p, &sub_roads);
                            heights.eval_sidewalk_y(p, q_kerb, d_kerb, walk_slope_cap_m, terrain)
                        })
                        .collect();
                    let vert_dkerbs: Vec<f32> = sv
                        .iter()
                        .map(|&p| crate::geom2d::distance_to_ring_boundary(p, &b.kerb_loop).clamp(0.0, 6.0) as f32)
                        .collect();
                    let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                    for tri in st {
                        let d_kerbs = tri.map(|vi| vert_dkerbs[vi]);
                        let pts = tri.map(|vi| [sv[vi][0], vert_ys[vi], sv[vi][1]]);
                        let c2 = [
                            (sv[tri[0]][0] + sv[tri[1]][0] + sv[tri[2]][0]) / 3.0,
                            (sv[tri[0]][1] + sv[tri[1]][1] + sv[tri[2]][1]) / 3.0,
                        ];
                        let sw_paving = apply_block_med_override(resolve_face_paving(c2, b.id, &block_paving_corrs, None));
                        let sems = [0, 1, 2].map(|k| {
                            let p = sv[tri[k]];
                            let mut sem = VertexSemantics {
                                surface_kind: sw_top_kind as u8,
                                material_id: material_id_for(sw_top_kind),
                                lane_id: 0,
                                uv: [p[0] as f32, p[1] as f32],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: d_kerbs[k],
                                wear_seed: b_seed,
                                flags: sem_flags::NO_PARK_ZONE,
                            };
                            stamp_paving(&mut sem, sw_top_kind, sw_paving);
                            sem
                        });
                        tb.push_tri(pts, sw_top_rgba, sw_top_kind, sems);
                    }
                }
            }
            // Emit raised planted landscape bed (`SurfaceKind::Verge`) inside elongated boulevard
            // side medians, welded vertex-for-vertex along `bed` to the surrounding concrete apron!
            if let Some(bed) = planted_bed {
                let bed_shapes = if block_sw_cutters.is_empty() {
                    vec![crate::geom2d::PolyShape {
                        outer: bed.to_vec(),
                        holes: Vec::new(),
                    }]
                } else {
                    crate::geom2d::poly_difference(bed, &block_sw_cutters)
                };
                let bed_rgba = color_for_surface(SurfaceKind::Verge);
                for bed_shape in &bed_shapes {
                    for (tkey, po, ph) in clip_poly_per_subcell(&bed_shape.outer, &bed_shape.holes, 8.0) {
                        let d_po = subdivide_ring_with_pins(&po, 3.0, &sw_pins);
                        let d_ph: Vec<Vec<P2>> = ph
                            .iter()
                            .map(|h| subdivide_ring_with_pins(h, 3.0, &sw_pins))
                            .collect();
                        let (sv, mut st) = triangulate_polygon(&d_po, &d_ph);
                        crate::geom2d::delaunay_flip_tris(&sv, &mut st);
                        let sub_bb = crate::geom2d::bbox(&d_po);
                        let sub_roads: Vec<((P2, P2), &[P2])> = local_roads
                            .iter()
                            .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(sub_bb, *rbb, walk_slope_cap_m + 0.5))
                            .copied()
                            .collect();
                        let vert_ys: Vec<f64> = sv
                            .iter()
                            .map(|&p| {
                                let (d_kerb, q_kerb) = min_dist_and_pt_to_roads(p, &sub_roads);
                                heights.eval_sidewalk_y(p, q_kerb, d_kerb, walk_slope_cap_m, terrain)
                            })
                            .collect();
                        let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                        for tri in st {
                            let pts = tri.map(|vi| [sv[vi][0], vert_ys[vi], sv[vi][1]]);
                            let sems = [0, 1, 2].map(|k| {
                                let p = sv[tri[k]];
                                let mut sem = VertexSemantics {
                                    surface_kind: SurfaceKind::Verge as u8,
                                    material_id: material_id_for(SurfaceKind::Verge),
                                    lane_id: 0,
                                    uv: [p[0] as f32, p[1] as f32],
                                    wheel_path_coord: -2.0,
                                    stop_line_dist_m: -1.0,
                                    gutter_dist_m: -1.0,
                                    wear_seed: b_seed ^ 0x51A7,
                                    flags: sem_flags::NO_PARK_ZONE,
                                };
                                if let Some(rp) = resolve_face_paving(p, b.id, &block_paving_corrs, None) {
                                    stamp_paving(&mut sem, SurfaceKind::Verge, Some(rp));
                                }
                                sem
                            });
                            tb.push_tri(pts, bed_rgba, SurfaceKind::Verge, sems);
                        }
                    }
                }
            }
        } else {
            // Solid pedestrian island.
            let isl_shapes = if block_sw_cutters.is_empty() {
                vec![crate::geom2d::PolyShape {
                    outer: b.kerb_loop.clone(),
                    holes: Vec::new(),
                }]
            } else {
                crate::geom2d::poly_difference(&b.kerb_loop, &block_sw_cutters)
            };
            for isl_shape in &isl_shapes {
                for (tkey, po, ph) in clip_poly_per_subcell(&isl_shape.outer, &isl_shape.holes, 8.0) {
                    let d_po = subdivide_ring_with_pins(&po, 6.0, &block_pins);
                    let d_ph: Vec<Vec<P2>> = ph
                        .iter()
                        .map(|h| subdivide_ring_with_pins(h, 6.0, &block_pins))
                        .collect();
                    let (sv, mut st) = triangulate_polygon(&d_po, &d_ph);
                    crate::geom2d::delaunay_flip_tris(&sv, &mut st);
                    let sub_bb = crate::geom2d::bbox(&d_po);
                    let sub_roads: Vec<((P2, P2), &[P2])> = local_roads
                        .iter()
                        .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(sub_bb, *rbb, walk_slope_cap_m + 2.0))
                        .copied()
                        .collect();
                    let vert_ys: Vec<f64> = sv
                        .iter()
                        .map(|&p| {
                            let (d_kerb, q_kerb) = min_dist_and_pt_to_roads(p, &sub_roads);
                            heights.eval_sidewalk_y(p, q_kerb, d_kerb, walk_slope_cap_m, terrain)
                        })
                        .collect();
                    let vert_dkerbs: Vec<f32> = sv
                        .iter()
                        .map(|&p| crate::geom2d::distance_to_ring_boundary(p, &b.kerb_loop).clamp(0.0, 6.0) as f32)
                        .collect();
                    let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                    for tri in st {
                        let d_kerbs = tri.map(|vi| vert_dkerbs[vi]);
                        let pts = tri.map(|vi| [sv[vi][0], vert_ys[vi], sv[vi][1]]);
                        let c2 = [
                            (sv[tri[0]][0] + sv[tri[1]][0] + sv[tri[2]][0]) / 3.0,
                            (sv[tri[0]][1] + sv[tri[1]][1] + sv[tri[2]][1]) / 3.0,
                        ];
                        let isl_paving = apply_block_med_override(resolve_face_paving(c2, b.id, &block_paving_corrs, None));
                        let sems = [0, 1, 2].map(|k| {
                            let p = sv[tri[k]];
                            let mut sem = VertexSemantics {
                                surface_kind: SurfaceKind::Sidewalk as u8,
                                material_id: material_id_for(SurfaceKind::Sidewalk),
                                lane_id: 0,
                                uv: [p[0] as f32, p[1] as f32],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: d_kerbs[k],
                                wear_seed: b_seed,
                                flags: sem_flags::NO_PARK_ZONE,
                            };
                            stamp_paving(&mut sem, SurfaceKind::Sidewalk, isl_paving);
                            sem
                        });
                        tb.push_tri(pts, walk_rgba, SurfaceKind::Sidewalk, sems);
                    }
                }
            }
        }
    }

    // Exterior open-boundary sidewalks & rural grass verges (clipped per 128 m tile before earcut!).
    for ext in &blocks.exterior_strips {
        let ext_check_bb = crate::geom2d::bbox(&ext.polygon);
        if !hits_target(ext_check_bb, 0.5) {
            continue;
        }
        let skind = if ext.kind == StripKind::Verge { SurfaceKind::Grass } else { SurfaceKind::Sidewalk };
        let rgba = color_for_surface(skind);
        let seed = (ext.id & 0xFFFF_FFFF) as u32;
        let tc = &jlayout.trimmed_corridors[ext.corridor_idx];
        let sec_ext = &sections[ext.corridor_idx];
        let prof = &heights.profiles[ext.corridor_idx];

        if skind == SurfaceKind::Sidewalk && tc.level_id == 0 {
            let ebb = crate::geom2d::bbox(&ext.polygon);
            let ext_paving_corrs: Vec<usize> = if paving.is_some() {
                jlayout
                    .trimmed_corridors
                    .iter()
                    .enumerate()
                    .filter(|&(ci, otc)| {
                        otc.level_id == 0
                            && crate::geom2d::bboxes_overlap(ebb, corr_bboxes[ci], 8.0)
                    })
                    .map(|(ci, _)| ci)
                    .collect()
            } else {
                Vec::new()
            };
            let local_roads: Vec<((P2, P2), &[P2])> = ground_road_refs
                .iter()
                .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(ebb, *rbb, walk_slope_cap_m + 2.0))
                .copied()
                .collect();
            let mut kerb_segs: Vec<[P2; 2]> = Vec::new();
            let collect_kerb_edges = |ring: &[P2], out: &mut Vec<[P2; 2]>| {
                let rn = ring.len();
                for i in 0..rn {
                    let a = ring[i];
                    let b = ring[(i + 1) % rn];
                    if crate::geom2d::dist(a, b) < 0.05 {
                        continue;
                    }
                    let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                    let mbb = (mid, mid);
                    let near_road = local_roads.iter().any(|&(rbb, r)| {
                        crate::geom2d::bboxes_overlap(mbb, rbb, 0.35)
                            && crate::geom2d::distance_to_ring_boundary(mid, r) <= 0.30
                    });
                    if near_road {
                        out.push([a, b]);
                    }
                }
            };
            collect_kerb_edges(&ext.polygon, &mut kerb_segs);
            for h in &ext.holes {
                collect_kerb_edges(h, &mut kerb_segs);
            }

            let curb_top_w = sec_ext
                .kerb_width_left_m
                .max(sec_ext.kerb_width_right_m);
            let mut curb_top_polys: Vec<Vec<P2>> = Vec::new();
            let mut curb_top_cutters: Vec<Vec<P2>> = Vec::new();
            if curb_top_w > 0.02 && !kerb_segs.is_empty() {
                let mut ct_quads: Vec<Vec<P2>> = Vec::new();
                for &[a, b] in &kerb_segs {
                    ct_quads.extend(build_inward_ribbon_quads(&[a, b], curb_top_w, 0.02, &ext.polygon));
                }
                if !ct_quads.is_empty() {
                    for u_shape in crate::geom2d::poly_union(&ct_quads) {
                        curb_top_cutters.push(u_shape.outer.clone());
                        for clipped in crate::geom2d::poly_intersection(&u_shape.outer, &ext.polygon) {
                            let final_ct = if ext.holes.is_empty() {
                                vec![clipped]
                            } else {
                                crate::geom2d::poly_difference(&clipped.outer, &ext.holes)
                            };
                            for ct in final_ct {
                                if ct.outer.len() >= 3 && crate::geom2d::polygon_area(&ct.outer) > 0.01 {
                                    curb_top_polys.push(ct.outer);
                                }
                            }
                        }
                    }
                }
            }

            let eval_walk_y = |p: P2| -> f64 {
                let (d_kerb, q_kerb) = min_dist_and_pt_to_roads(p, &local_roads);
                heights.eval_sidewalk_y(p, q_kerb, d_kerb, walk_slope_cap_m, terrain)
            };
            let ext_cgs: Vec<&CarvedDrivewayGeom> = carved_geoms
                .iter()
                .filter(|cg| crate::geom2d::bboxes_overlap(ebb, cg.cutter_bbox, 0.1))
                .collect();
            let mut ext_sw_cutters: Vec<Vec<P2>> = Vec::new();
            let mut ext_ct_cutters: Vec<Vec<P2>> = Vec::new();
            let mut ext_pins: Vec<P2> = Vec::new();
            for (ebb_sb, ep) in &sb_envelopes {
                if crate::geom2d::bboxes_overlap(ebb, *ebb_sb, 0.25) {
                    ext_sw_cutters.push(ep.clone());
                    ext_ct_cutters.push(ep.clone());
                }
            }
            for cg in &ext_cgs {
                ext_sw_cutters.push(cg.cutter_poly.clone());
                ext_ct_cutters.push(cg.cutter_poly.clone());
                ext_pins.extend_from_slice(&cg.back_pts);
                ext_pins.push(cg.mid_pts[0]);
                ext_pins.push(*cg.mid_pts.last().unwrap());
                ext_pins.push(cg.front_pts[0]);
                ext_pins.push(*cg.front_pts.last().unwrap());
                for tip in [&cg.tip_lo, &cg.tip_hi] {
                    if let Some((tpoly, tquad)) = tip {
                        ext_ct_cutters.push(tpoly.clone());
                        ext_pins.extend_from_slice(tquad);
                    }
                }
            }
            for &(sbb, sp) in &red_curb_segs {
                if !crate::geom2d::bboxes_overlap(ebb, sbb, 0.4) {
                    continue;
                }
                for &ep in [sp.first(), sp.last()].into_iter().flatten() {
                    for ct_poly in &curb_top_polys {
                        let (q_snap, d_snap) = closest_point_on_ring(ep, ct_poly);
                        if d_snap <= 0.35 {
                            ext_pins.push(q_snap);
                        }
                    }
                }
            }
            // 1. Emit `CurbTop` border along all kerb-facing edges of the exterior sidewalk,
            //    carved cleanly around any driveway aprons & red curb return tips, and collect
            //    all emitted `CurbTop` vertices into `ext_sw_pins` so `CurbTop <-> Sidewalk`
            //    welds vertex-to-vertex with zero T-junction slits!
            let mut ext_sw_pins = ext_pins.clone();
            for ct_poly in &curb_top_polys {
                let ct_shapes = if ext_ct_cutters.is_empty() {
                    vec![crate::geom2d::PolyShape {
                        outer: ct_poly.clone(),
                        holes: Vec::new(),
                    }]
                } else {
                    crate::geom2d::poly_difference(ct_poly, &ext_ct_cutters)
                };
                for ct_shape in &ct_shapes {
                    for (tkey, po, ph) in clip_poly_per_subcell(&ct_shape.outer, &ct_shape.holes, 8.0) {
                        let d_po = subdivide_ring_with_pins(&po, 3.0, &ext_pins);
                        let d_ph: Vec<Vec<P2>> = ph
                            .iter()
                            .map(|h| subdivide_ring_with_pins(h, 3.0, &ext_pins))
                            .collect();
                        ext_sw_pins.extend_from_slice(&d_po);
                        for h in &d_ph {
                            ext_sw_pins.extend_from_slice(h);
                        }
                        let (verts, mut tris) = triangulate_polygon(&d_po, &d_ph);
                        crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
                        let sub_bb = crate::geom2d::bbox(&d_po);
                        let sub_roads: Vec<((P2, P2), &[P2])> = local_roads
                            .iter()
                            .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(sub_bb, *rbb, walk_slope_cap_m + 0.5))
                            .copied()
                            .collect();
                        let vert_ys: Vec<f64> = verts
                            .iter()
                            .map(|&p| {
                                let (d_kerb, q_kerb) = min_dist_and_pt_to_roads(p, &sub_roads);
                                heights.eval_sidewalk_y(p, q_kerb, d_kerb, walk_slope_cap_m, terrain)
                            })
                            .collect();
                        let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                        for tri in tris {
                            let pts = tri.map(|vi| [verts[vi][0], vert_ys[vi], verts[vi][1]]);
                            let c2 = [
                                (verts[tri[0]][0] + verts[tri[1]][0] + verts[tri[2]][0]) / 3.0,
                                (verts[tri[0]][1] + verts[tri[1]][1] + verts[tri[2]][1]) / 3.0,
                            ];
                            let is_red = is_red_curb_pt(c2);
                            let ct_flags = if is_red { sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE } else { 0 };
                            let ct_rgba = if is_red { pack_rgba([206, 46, 42]) } else { curb_top_rgba };
                            let ct_paving = resolve_face_paving(
                                c2,
                                ext.id,
                                &ext_paving_corrs,
                                Some(ext.corridor_idx),
                            );
                            let sems = tri.map(|vi| {
                                let mut sem = VertexSemantics {
                                    surface_kind: SurfaceKind::CurbTop as u8,
                                    material_id: material_id_for(SurfaceKind::CurbTop),
                                    lane_id: 0,
                                    uv: [verts[vi][0] as f32, verts[vi][1] as f32],
                                    wheel_path_coord: -2.0,
                                    stop_line_dist_m: -1.0,
                                    gutter_dist_m: 0.0,
                                    wear_seed: seed,
                                    flags: ct_flags,
                                };
                                stamp_paving(&mut sem, SurfaceKind::CurbTop, ct_paving);
                                sem
                            });
                            tb.push_tri(pts, ct_rgba, SurfaceKind::CurbTop, sems);
                        }
                    }
                }
            }
            for cg in &ext_cgs {
                let tip_paving = access.driveways[cg.d_idx]
                    .corridor_idx
                    .and_then(&corridor_paving);
                for tip in [&cg.tip_lo, &cg.tip_hi] {
                    if let Some((_, tq)) = tip {
                        let mid = [
                            (tq[0][0] + tq[1][0] + tq[2][0] + tq[3][0]) * 0.25,
                            (tq[0][1] + tq[1][1] + tq[2][1] + tq[3][1]) * 0.25,
                        ];
                        if !point_in_polygon(mid, &ext.polygon) || pt_in_sb_env(mid, 0.10) {
                            continue;
                        }
                        let q3 = tq.map(|p| [p[0], eval_walk_y(p), p[1]]);
                        let qsem = tq.map(|p| {
                            let mut sem = VertexSemantics {
                                surface_kind: SurfaceKind::CurbTop as u8,
                                material_id: material_id_for(SurfaceKind::CurbTop),
                                lane_id: 0,
                                uv: [p[0] as f32, p[1] as f32],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: 0.0,
                                wear_seed: seed,
                                flags: sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE,
                            };
                            stamp_paving(&mut sem, SurfaceKind::CurbTop, tip_paving);
                            sem
                        });
                        let red_rgba = pack_rgba([206, 46, 42]);
                        emit_tri!([q3[0], q3[1], q3[2]], red_rgba, SurfaceKind::CurbTop, [qsem[0], qsem[1], qsem[2]]);
                        emit_tri!([q3[0], q3[2], q3[3]], red_rgba, SurfaceKind::CurbTop, [qsem[0], qsem[2], qsem[3]]);
                    }
                }
            }

            // 2. Subtract outward-padded `CurbTop` and driveway apron cutters from the exterior
            //    sidewalk body and triangulate cleanly with welded driveway clear-path seams.
            let mut sub_all = ext.holes.clone();
            sub_all.extend(curb_top_cutters);
            sub_all.extend(ext_sw_cutters);
            let walk_bodies = if sub_all.is_empty() {
                vec![crate::geom2d::PolyShape { outer: ext.polygon.clone(), holes: Vec::new() }]
            } else {
                crate::geom2d::poly_difference(&ext.polygon, &sub_all)
            };
            // Dominant street tangent for kerb-aligned sidewalk slab scoring even on wide (> 6 m)
            // diagonal sidewalks where `gutter_dist_m` clamps.
            let dom_tan = kerb_segs
                .iter()
                .max_by(|a, b| dist(a[0], a[1]).total_cmp(&dist(b[0], b[1])))
                .map(|&[a, b]| normalize(sub(b, a)))
                .filter(|&t| crate::geom2d::len(t) > 0.5)
                .unwrap_or_else(|| {
                    if tc.centerline.len() >= 2 {
                        normalize(sub(*tc.centerline.last().unwrap(), tc.centerline[0]))
                    } else {
                        [1.0, 0.0]
                    }
                });
            let dom_nrm = [-dom_tan[1], dom_tan[0]];
            let dist_to_kerb_segs = |p: P2| -> f64 {
                if kerb_segs.is_empty() {
                    return 0.5;
                }
                let mut best = f64::INFINITY;
                for &[a, b] in &kerb_segs {
                    best = best.min(crate::geom2d::project_point_to_segment(p, a, b).2);
                }
                best.clamp(0.0, 6.0)
            };
            for wb in &walk_bodies {
                if wb.outer.len() < 3 || crate::geom2d::polygon_area(&wb.outer) < 0.02 {
                    continue;
                }
                for (tkey, po, ph) in clip_poly_per_subcell(&wb.outer, &wb.holes, 8.0) {
                    let d_po = subdivide_ring_with_pins(&po, 3.0, &ext_sw_pins);
                    let d_ph: Vec<Vec<P2>> = ph
                        .iter()
                        .map(|h| subdivide_ring_with_pins(h, 3.0, &ext_sw_pins))
                        .collect();
                    let (verts, mut tris) = triangulate_polygon(&d_po, &d_ph);
                    crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
                    let sub_bb = crate::geom2d::bbox(&d_po);
                    let sub_roads: Vec<((P2, P2), &[P2])> = local_roads
                        .iter()
                        .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(sub_bb, *rbb, walk_slope_cap_m + 2.0))
                        .copied()
                        .collect();
                    let vert_ys: Vec<f64> = verts
                        .iter()
                        .map(|&p| {
                            let (d_kerb, q_kerb) = min_dist_and_pt_to_roads(p, &sub_roads);
                            heights.eval_sidewalk_y(p, q_kerb, d_kerb, walk_slope_cap_m, terrain)
                        })
                        .collect();
                    let vert_dkerbs: Vec<f32> = verts
                        .iter()
                        .map(|&p| dist_to_kerb_segs(p) as f32)
                        .collect();
                    let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                    for tri in tris {
                        let d_kerbs = tri.map(|vi| vert_dkerbs[vi]);
                        let pts = tri.map(|vi| [verts[vi][0], vert_ys[vi], verts[vi][1]]);
                        let c2 = [
                            (verts[tri[0]][0] + verts[tri[1]][0] + verts[tri[2]][0]) / 3.0,
                            (verts[tri[0]][1] + verts[tri[1]][1] + verts[tri[2]][1]) / 3.0,
                        ];
                        let sw_paving = resolve_face_paving(
                            c2,
                            ext.id,
                            &ext_paving_corrs,
                            Some(ext.corridor_idx),
                        );
                        let sems = [0, 1, 2].map(|k| {
                            let p = verts[tri[k]];
                            let u_along = (p[0] * dom_tan[0] + p[1] * dom_tan[1]) as f32;
                            let v_across = (p[0] * dom_nrm[0] + p[1] * dom_nrm[1]) as f32;
                            let mut sem = VertexSemantics {
                                surface_kind: SurfaceKind::Sidewalk as u8,
                                material_id: material_id_for(SurfaceKind::Sidewalk),
                                lane_id: 0,
                                uv: [u_along, v_across],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: d_kerbs[k],
                                wear_seed: seed,
                                flags: sem_flags::NO_PARK_ZONE,
                            };
                            stamp_paving(&mut sem, SurfaceKind::Sidewalk, sw_paving);
                            sem
                        });
                        tb.push_tri(pts, rgba, SurfaceKind::Sidewalk, sems);
                    }
                }
            }
            continue;
        }

        let kerb_dist_ext = |p: P2| -> f64 {
            if let Some((s_proj, u_signed, _, _)) = project_point_to_polyline(p, &tc.centerline) {
                let half_c = if u_signed >= 0.0 {
                    sec_ext.carriageway_half_right_at(tc.trim_start_m + s_proj)
                } else {
                    sec_ext.carriageway_half_left_at(tc.trim_start_m + s_proj)
                };
                (u_signed.abs() - half_c).clamp(0.0, 6.0)
            } else {
                0.5
            }
        };
        let ext_fallback_paving = corridor_paving(ext.corridor_idx)
            .map(|rp| with_block_variation(rp, ext.id));
        let ext_bb = crate::geom2d::bbox(&ext.polygon);
        let ext_sb_clips: Vec<Vec<P2>> = sb_envelopes
            .iter()
            .filter(|(ebb_sb, _)| crate::geom2d::bboxes_overlap(ext_bb, *ebb_sb, 0.25))
            .map(|(_, ep)| ep.clone())
            .collect();
        let ext_fallback_shapes: Vec<crate::geom2d::PolyShape> = if ext_sb_clips.is_empty() {
            vec![crate::geom2d::PolyShape {
                outer: ext.polygon.clone(),
                holes: ext.holes.clone(),
            }]
        } else {
            let mut sub_all = ext.holes.clone();
            sub_all.extend(ext_sb_clips);
            crate::geom2d::poly_difference(&ext.polygon, &sub_all)
        };
        let verge_local_roads: Vec<((P2, P2), &[P2])> = if tc.level_id == 0 {
            ground_road_refs
                .iter()
                .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(ext_bb, *rbb, walk_slope_cap_m + 4.0))
                .copied()
                .collect()
        } else {
            Vec::new()
        };
        // Collect boundary pins from adjacent sidewalks, blocks, and roads so `StripKind::Verge`
        // / `SurfaceKind::Grass` strips weld vertex-for-vertex (0 mm gap, continuous heights) to
        // adjacent curb backs, sidewalks, and uncurbed roadway edges!
        let mut verge_pins: Vec<P2> = Vec::new();
        let mut adj_walk_rings: Vec<((P2, P2), &[P2])> = Vec::new();
        if skind == SurfaceKind::Grass && tc.level_id == 0 {
            for b in &blocks.blocks {
                let bbb = crate::geom2d::bbox(&b.kerb_loop);
                if crate::geom2d::bboxes_overlap(ext_bb, bbb, 0.30) {
                    adj_walk_rings.push((bbb, &b.kerb_loop));
                    for &v in &b.kerb_loop {
                        if crate::geom2d::distance_to_ring_boundary(v, &ext.polygon) <= 0.10 {
                            verge_pins.push(v);
                        }
                    }
                    if let Some(ref inner) = b.sidewalk_inner_loop {
                        let ibb = crate::geom2d::bbox(inner);
                        adj_walk_rings.push((ibb, inner));
                        for &v in inner {
                            if crate::geom2d::distance_to_ring_boundary(v, &ext.polygon) <= 0.10 {
                                verge_pins.push(v);
                            }
                        }
                    }
                }
            }
            for oext in &blocks.exterior_strips {
                if oext.id == ext.id || oext.kind == StripKind::Verge {
                    continue;
                }
                let obb = crate::geom2d::bbox(&oext.polygon);
                if crate::geom2d::bboxes_overlap(ext_bb, obb, 0.30) {
                    adj_walk_rings.push((obb, &oext.polygon));
                    for &v in &oext.polygon {
                        if crate::geom2d::distance_to_ring_boundary(v, &ext.polygon) <= 0.10 {
                            verge_pins.push(v);
                        }
                    }
                }
            }
            for &(_, rpoly) in &verge_local_roads {
                for &v in rpoly {
                    if crate::geom2d::distance_to_ring_boundary(v, &ext.polygon) <= 0.10 {
                        verge_pins.push(v);
                    }
                }
            }
        }
        let verge_span_m = sec_ext
            .verge_left_m
            .max(sec_ext.verge_right_m)
            .max(heights.curb_height_m * 10.0);
        for ef in &ext_fallback_shapes {
            if ef.outer.len() < 3 || crate::geom2d::polygon_area(&ef.outer) < 0.02 {
                continue;
            }
            for (tkey, po, ph) in clip_poly_per_subcell(&ef.outer, &ef.holes, 8.0) {
            let max_edge = if skind == SurfaceKind::Grass { 3.0 } else { 8.0 };
            let d_po = subdivide_ring_with_pins(&po, max_edge, &verge_pins);
            let d_ph: Vec<Vec<P2>> = ph
                .iter()
                .map(|h| subdivide_ring_with_pins(h, max_edge, &verge_pins))
                .collect();
            let (verts, mut tris) = triangulate_polygon(&d_po, &d_ph);
            if skind == SurfaceKind::Grass {
                crate::geom2d::delaunay_flip_tris(&verts, &mut tris);
            }
            let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
            for tri in tris {
                let d_kerbs = tri.map(|vi| if skind == SurfaceKind::Sidewalk { kerb_dist_ext(verts[vi]) } else { 0.0 });
                let pts = tri.map(|vi| {
                    let p = verts[vi];
                    let raw_y = if skind == SurfaceKind::Sidewalk {
                        let d = project_point_to_polyline(p, &tc.centerline)
                            .map(|(s, _, _, _)| prof.datum_at_s(s))
                            .unwrap_or_else(|| terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m);
                        heights.sidewalk_y(d, 1.0)
                    } else if tc.level_id == 0 {
                        // Weld verge/grass strips smoothly to adjacent curb backs, sidewalks, and
                        // uncurbed roadway shoulders (0 mm vertical cliff) and grade smoothly into
                        // surrounding terrain across `verge_span_m`.
                        let g_terr = terrain.sample_ground(p[0], p[1]);
                        let (d_road, q_road) = min_dist_and_pt_to_roads(p, &verge_local_roads);
                        let near_walk = adj_walk_rings.iter().any(|&(wbb, wring)| {
                            p[0] >= wbb.0[0] - 0.15
                                && p[0] <= wbb.1[0] + 0.15
                                && p[1] >= wbb.0[1] - 0.15
                                && p[1] <= wbb.1[1] + 0.15
                                && crate::geom2d::distance_to_ring_boundary(p, wring) <= 0.15
                        });
                        if near_walk {
                            heights.eval_sidewalk_y(p, q_road, d_road, walk_slope_cap_m, terrain)
                        } else if d_road < verge_span_m {
                            let edge_y = if sec_ext.has_kerb {
                                heights.eval_sidewalk_y(p, q_road, d_road, walk_slope_cap_m, terrain)
                            } else {
                                g_terr + heights.road_lift_m
                            };
                            let u = (d_road / verge_span_m.max(0.5)).clamp(0.0, 1.0);
                            let smooth = u * u * (3.0 - 2.0 * u);
                            edge_y + (g_terr - edge_y) * smooth
                        } else {
                            g_terr
                        }
                    } else {
                        terrain.sample_ground(p[0], p[1])
                    };
                    let y = (raw_y * 1000.0).round() * 0.001;
                    [p[0], y, p[1]]
                });
                let sems = [0, 1, 2].map(|k| {
                    let p = verts[tri[k]];
                    let mut sem = VertexSemantics {
                        surface_kind: skind as u8,
                        material_id: material_id_for(skind),
                        lane_id: 0,
                        uv: [p[0] as f32, p[1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: if skind == SurfaceKind::Sidewalk { d_kerbs[k] as f32 } else { -1.0 },
                        wear_seed: seed,
                        flags: sem_flags::NO_PARK_ZONE,
                    };
                    stamp_paving(&mut sem, skind, ext_fallback_paving);
                    sem
                });
                tb.push_tri(pts, rgba, skind, sems);
            }
        }
        }
    }

    // 4. Driveways, Surface Parking Lots, Retaining Walls & Pavement Markings (Near LOD only).
    if lod != StreetscapeLod::Near {
        let tiles = builders.into_iter().map(|(k, b)| (k, b.finish())).collect();
        return MeshWorld { tiles };
    }
    let drv_rgba = color_for_surface(SurfaceKind::DrivewayApron);
    let mut carved_done = vec![false; access.driveways.len()];
    for cg in &carved_geoms {
        let d = &access.driveways[cg.d_idx];
        carved_done[cg.d_idx] = true;
        if !hits_target(cg.cutter_bbox, 1.0)
            || pt_in_sb_env(d.curb_point, 0.15)
            || pt_in_sb_env(d.inner_point, 0.15)
        {
            continue;
        }
        let seed = (d.id & 0xFFFF_FFFF) as u32;
        let d_paving = d.corridor_idx.and_then(&corridor_paving);
        let local_roads: Vec<((P2, P2), &[P2])> = ground_road_refs
            .iter()
            .filter(|(rbb, _)| crate::geom2d::bboxes_overlap(cg.cutter_bbox, *rbb, walk_slope_cap_m + 2.0))
            .copied()
            .collect();
        let eval_walk_y = |p: P2| -> f64 {
            let (d_kerb, q_kerb) = min_dist_and_pt_to_roads(p, &local_roads);
            heights.eval_sidewalk_y(p, q_kerb, d_kerb, walk_slope_cap_m, terrain)
        };
        let m = cg.stations.len();
        let kerb_w = cg
            .front_pts
            .first()
            .zip(cg.mid_pts.first())
            .map(|(&f, &m0)| dist(f, m0))
            .unwrap_or(heights.curb_height_m);

        let mut f3: Vec<[f64; 3]> = Vec::with_capacity(m);
        let mut m3: Vec<[f64; 3]> = Vec::with_capacity(m);
        let mut b3: Vec<[f64; 3]> = Vec::with_capacity(m);
        let mut f_sem: Vec<VertexSemantics> = Vec::with_capacity(m);
        let mut m_sem: Vec<VertexSemantics> = Vec::with_capacity(m);
        let mut b_sem: Vec<VertexSemantics> = Vec::with_capacity(m);

        for k in 0..m {
            let sv = cg.stations[k];
            let s_loc = sv - cg.s_wing_lo;
            let dep = if sv <= cg.s_throat_lo {
                ((sv - cg.s_wing_lo) / (cg.s_throat_lo - cg.s_wing_lo).max(1e-6)).clamp(0.0, 1.0)
            } else if sv >= cg.s_throat_hi {
                ((cg.s_wing_hi - sv) / (cg.s_wing_hi - cg.s_throat_hi).max(1e-6)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let fp = cg.front_pts[k];
            let gf = terrain.sample_street_datum(fp[0], fp[1]) + heights.road_lift_m;
            let h_front = d.lip_height_m + (1.0 - dep) * (heights.curb_height_m - d.lip_height_m).max(0.0);
            let yf = (gf - heights.gutter_depth_m) + h_front;
            let mp = cg.mid_pts[k];
            let ym = eval_walk_y(mp);
            let bp = cg.back_pts[k];
            let yb = eval_walk_y(bp);

            let make_sem = |u: f64, v: f64| {
                let mut sem = VertexSemantics {
                    surface_kind: SurfaceKind::DrivewayApron as u8,
                    material_id: material_id_for(SurfaceKind::DrivewayApron),
                    lane_id: 0,
                    uv: [u as f32, v as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: v as f32,
                    wear_seed: seed,
                    flags: sem_flags::NO_PARK_ZONE,
                };
                stamp_paving(&mut sem, SurfaceKind::DrivewayApron, d_paving);
                sem
            };
            f3.push([fp[0], yf, fp[1]]);
            m3.push([mp[0], ym, mp[1]]);
            b3.push([bp[0], yb, bp[1]]);
            f_sem.push(make_sem(s_loc, 0.0));
            m_sem.push(make_sem(s_loc, kerb_w));
            b_sem.push(make_sem(s_loc, d.apron_depth_m));
        }

        // Left flare wing `[0 .. idx_tl]`: planar triangular sloped wing + flush outer wedges
        // welded to `CurbTop` (`F[0]--M[0]`), `Sidewalk` (`M[0]--B[0]`), and back clear path.
        emit_tri!([f3[0], f3[1], b3[1]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[0], f_sem[1], b_sem[1]]);
        emit_tri!([f3[0], m3[0], b3[1]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[0], m_sem[0], b_sem[1]]);
        emit_tri!([m3[0], b3[0], b3[1]], drv_rgba, SurfaceKind::DrivewayApron, [m_sem[0], b_sem[0], b_sem[1]]);
        for k in 1..cg.idx_tl {
            emit_tri!([f3[k], f3[k + 1], b3[k + 1]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[k], f_sem[k + 1], b_sem[k + 1]]);
            emit_tri!([f3[k], b3[k + 1], b3[k]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[k], b_sem[k + 1], b_sem[k]]);
        }

        // Depressed throat `[idx_tl .. idx_th]`: smooth planar grade from `lip_height_m` at
        // the gutter up to full sidewalk elevation at the ADA pedestrian clear-path edge.
        for k in cg.idx_tl..cg.idx_th {
            emit_tri!([f3[k], f3[k + 1], b3[k + 1]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[k], f_sem[k + 1], b_sem[k + 1]]);
            emit_tri!([f3[k], b3[k + 1], b3[k]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[k], b_sem[k + 1], b_sem[k]]);
        }

        // Right flare wing `[idx_th .. m - 1]`: mirror planar triangular sloped wing + flush wedges.
        let last = m - 1;
        for k in cg.idx_th..(last - 1) {
            emit_tri!([f3[k], f3[k + 1], b3[k]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[k], f_sem[k + 1], b_sem[k]]);
            emit_tri!([f3[k + 1], b3[k + 1], b3[k]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[k + 1], b_sem[k + 1], b_sem[k]]);
        }
        let k_r = last - 1;
        emit_tri!([f3[k_r], f3[last], b3[k_r]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[k_r], f_sem[last], b_sem[k_r]]);
        emit_tri!([f3[last], m3[last], b3[k_r]], drv_rgba, SurfaceKind::DrivewayApron, [f_sem[last], m_sem[last], b_sem[k_r]]);
        emit_tri!([m3[last], b3[last], b3[k_r]], drv_rgba, SurfaceKind::DrivewayApron, [m_sem[last], b_sem[last], b_sem[k_r]]);

        // Optional private setback pad strictly behind the sidewalk back edge (`d_in >= host_walk_total_m`).
        if d.pad_polygon.len() >= 3 {
            let max_inner_d = crate::geom2d::dot(sub(d.inner_point, d.curb_point), d.outward_normal)
                .max(d.host_walk_total_m + 0.1);
            let (verts, tris) = triangulate_polygon(&d.pad_polygon, &[]);
            for tri in tris {
                let pts = tri.map(|vi| {
                    let p = verts[vi];
                    let g = terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m;
                    let y_sw = heights.sidewalk_y(g, d.host_walk_total_m.min(walk_slope_cap_m));
                    let y = if matches!(
                        d.archetype,
                        crate::access::DrivewayArchetype::ParkingLotEntry
                            | crate::access::DrivewayArchetype::CommercialDriveThrough
                    ) {
                        let d_in = crate::geom2d::dot(sub(p, d.curb_point), d.outward_normal);
                        let t = ((d_in - d.host_walk_total_m) / (max_inner_d - d.host_walk_total_m).max(0.1))
                            .clamp(0.0, 1.0);
                        y_sw + (g - y_sw) * t
                    } else {
                        y_sw
                    };
                    [p[0], y, p[1]]
                });
                let sems = tri.map(|vi| {
                    let p = verts[vi];
                    let d_in = crate::geom2d::dot(sub(p, d.curb_point), d.outward_normal).max(0.0);
                    let mut sem = VertexSemantics {
                        surface_kind: SurfaceKind::DrivewayApron as u8,
                        material_id: material_id_for(SurfaceKind::DrivewayApron),
                        lane_id: 0,
                        uv: [p[0] as f32, p[1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: d_in as f32,
                        wear_seed: seed,
                        flags: sem_flags::NO_PARK_ZONE,
                    };
                    stamp_paving(&mut sem, SurfaceKind::DrivewayApron, d_paving);
                    sem
                });
                emit_tri!(pts, drv_rgba, SurfaceKind::DrivewayApron, sems);
            }
        }
    }
    for (di, d) in access.driveways.iter().enumerate() {
        if carved_done[di] || pt_in_sb_env(d.curb_point, 0.15) || pt_in_sb_env(d.inner_point, 0.15) {
            continue;
        }
        let d_bb = (
            [d.curb_point[0].min(d.inner_point[0]), d.curb_point[1].min(d.inner_point[1])],
            [d.curb_point[0].max(d.inner_point[0]), d.curb_point[1].max(d.inner_point[1])],
        );
        if !hits_target(d_bb, 6.0) {
            continue;
        }
        let seed = (d.id & 0xFFFF_FFFF) as u32;
        let d_paving = d.corridor_idx.and_then(&corridor_paving);
        for poly in [&d.apron_polygon, &d.pad_polygon] {
            if poly.len() < 3 {
                continue;
            }
            let (verts, tris) = triangulate_polygon(poly, &[]);
            for tri in tris {
                let pts = tri.map(|vi| {
                    let p = verts[vi];
                    let y = terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m + d.lip_height_m;
                    [p[0], y, p[1]]
                });
                let sems = tri.map(|vi| {
                    let mut sem = VertexSemantics {
                        surface_kind: SurfaceKind::DrivewayApron as u8,
                        material_id: material_id_for(SurfaceKind::DrivewayApron),
                        lane_id: 0,
                        uv: [verts[vi][0] as f32, verts[vi][1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: -1.0,
                        wear_seed: seed,
                        flags: sem_flags::NO_PARK_ZONE,
                    };
                    stamp_paving(&mut sem, SurfaceKind::DrivewayApron, d_paving);
                    sem
                });
                emit_tri!(pts, drv_rgba, SurfaceKind::DrivewayApron, sems);
            }
        }
    }

    let lot_rgba = color_for_surface(SurfaceKind::ParkingLot);
    for lot in &access.parking_lots {
        if !hits_target(crate::geom2d::bbox(&lot.polygon), 1.0) {
            continue;
        }
        let seed = (lot.id & 0xFFFF_FFFF) as u32;
        let lot_mat_id = if paving.is_some() {
            pack_material_id(PavingMaterial::AsphaltWorn, CurbMaterial::ConcreteCurb)
        } else {
            material_id_for(SurfaceKind::ParkingLot)
        };
        let fallback_shape;
        let shapes: &[(Vec<P2>, Vec<Vec<P2>>)] = if !lot.clipped_shapes.is_empty() {
            &lot.clipped_shapes
        } else {
            fallback_shape = [(lot.polygon.clone(), Vec::new())];
            &fallback_shape
        };
        for (outer, holes) in shapes {
            if outer.len() < 3 {
                continue;
            }
            for (tkey, po, ph) in clip_poly_per_tile(outer, holes) {
                let d_po = subdivide_ring_edges(&po, 8.0);
                let d_ph: Vec<Vec<P2>> = ph.iter().map(|h| subdivide_ring_edges(h, 8.0)).collect();
                let (verts, tris) = triangulate_polygon(&d_po, &d_ph);
                let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                for tri in tris {
                    let pts = tri.map(|vi| {
                        let p = verts[vi];
                        let y = terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m;
                        [p[0], y, p[1]]
                    });
                    let sems = tri.map(|vi| VertexSemantics {
                        surface_kind: SurfaceKind::ParkingLot as u8,
                        material_id: lot_mat_id,
                        lane_id: 0,
                        uv: [verts[vi][0] as f32, verts[vi][1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: -1.0,
                        wear_seed: seed,
                        flags: 0,
                    });
                    tb.push_tri(pts, lot_rgba, SurfaceKind::ParkingLot, sems);
                }
            }
        }
        // Landscaped curbed end islands inside parking lots (raised +curb_h, zero z-fighting!).
        let med_rgba = color_for_surface(SurfaceKind::Median);
        let cf_rgba = color_for_surface(SurfaceKind::CurbFace);
        for (ei, isl) in lot.end_islands.iter().enumerate() {
            if isl.len() < 3 {
                continue;
            }
            for (tkey, po, ph) in clip_poly_per_tile(isl, &[]) {
                let (iv, it) = triangulate_polygon(&po, &ph);
                let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                for tri in it {
                    let pts = tri.map(|vi| {
                        let p = iv[vi];
                        [p[0], terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m + heights.curb_height_m, p[1]]
                    });
                    let sems = tri.map(|vi| VertexSemantics {
                        surface_kind: SurfaceKind::Median as u8,
                        material_id: material_id_for(SurfaceKind::Median),
                        lane_id: 0,
                        uv: [iv[vi][0] as f32, iv[vi][1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: 0.0,
                        wear_seed: seed ^ (ei as u32),
                        flags: sem_flags::NO_PARK_ZONE,
                    });
                    tb.push_tri(pts, med_rgba, SurfaceKind::Median, sems);
                }
            }
            let n = isl.len();
            for k in 0..n {
                let a = isl[k];
                let b = isl[(k + 1) % n];
                let ya = terrain.sample_street_datum(a[0], a[1]) + heights.road_lift_m;
                let yb = terrain.sample_street_datum(b[0], b[1]) + heights.road_lift_m;
                let sem = VertexSemantics {
                    surface_kind: SurfaceKind::CurbFace as u8,
                    material_id: material_id_for(SurfaceKind::CurbFace),
                    lane_id: 0,
                    uv: [0.0, 0.0],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: 0.0,
                    wear_seed: seed ^ (ei as u32),
                    flags: sem_flags::NO_PARK_ZONE,
                };
                emit_tri!(
                    [[a[0], ya, a[1]], [b[0], yb, b[1]], [b[0], yb + heights.curb_height_m, b[1]]],
                    cf_rgba,
                    SurfaceKind::CurbFace,
                    [sem; 3]
                );
                emit_tri!(
                    [[a[0], ya, a[1]], [b[0], yb + heights.curb_height_m, b[1]], [a[0], ya + heights.curb_height_m, a[1]]],
                    cf_rgba,
                    SurfaceKind::CurbFace,
                    [sem; 3]
                );
            }
        }
    }

    // 4b. Garage Portals (retaining cheek walls, center gate islands, overhead MAX HT bars)
    //     and Commercial Drive-Throughs (stacking loops & behind-walk exit stop bars).
    let rw_gp_rgba = color_for_surface(SurfaceKind::RetainingWall);
    let ct_gp_rgba = color_for_surface(SurfaceKind::CurbTop);
    let bar_gp_rgba = pack_rgba([236, 188, 36]);
    for gp in &access.garage_portals {
        let seed = (gp.id & 0xFFFF_FFFF) as u32;
        let wall_h = 1.05;
        for (wi, cheek) in gp.cheek_wall_polygons.iter().enumerate() {
            if cheek.len() < 3 {
                continue;
            }
            for (tkey, po, ph) in clip_poly_per_tile(cheek, &[]) {
                let (cv, ct) = triangulate_polygon(&po, &ph);
                let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                for tri in ct {
                    let pts = tri.map(|vi| {
                        let p = cv[vi];
                        [p[0], terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m + wall_h, p[1]]
                    });
                    let sems = tri.map(|vi| VertexSemantics {
                        surface_kind: SurfaceKind::RetainingWall as u8,
                        material_id: material_id_for(SurfaceKind::RetainingWall),
                        lane_id: 1,
                        uv: [cv[vi][0] as f32, cv[vi][1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: -1.0,
                        wear_seed: seed ^ (wi as u32),
                        flags: sem_flags::NO_PARK_ZONE,
                    });
                    tb.push_tri(pts, rw_gp_rgba, SurfaceKind::RetainingWall, sems);
                }
            }
            let cn = cheek.len();
            let sem_w = VertexSemantics {
                surface_kind: SurfaceKind::RetainingWall as u8,
                material_id: material_id_for(SurfaceKind::RetainingWall),
                lane_id: 0,
                uv: [0.0, 0.0],
                wheel_path_coord: -2.0,
                stop_line_dist_m: -1.0,
                gutter_dist_m: -1.0,
                wear_seed: seed ^ (wi as u32),
                flags: sem_flags::NO_PARK_ZONE,
            };
            for k in 0..cn {
                let a = cheek[k];
                let b = cheek[(k + 1) % cn];
                let ya = terrain.sample_street_datum(a[0], a[1]) + heights.road_lift_m;
                let yb = terrain.sample_street_datum(b[0], b[1]) + heights.road_lift_m;
                emit_tri!([[a[0], ya, a[1]], [b[0], yb, b[1]], [b[0], yb + wall_h, b[1]]], rw_gp_rgba, SurfaceKind::RetainingWall, [sem_w; 3]);
                emit_tri!([[a[0], ya, a[1]], [b[0], yb + wall_h, b[1]], [a[0], ya + wall_h, a[1]]], rw_gp_rgba, SurfaceKind::RetainingWall, [sem_w; 3]);
            }
        }
        if let Some(ref isl) = gp.center_gate_island {
            if isl.len() >= 3 {
                for (tkey, po, ph) in clip_poly_per_tile(isl, &[]) {
                    let (iv, it) = triangulate_polygon(&po, &ph);
                    let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                    for tri in it {
                        let pts = tri.map(|vi| {
                            let p = iv[vi];
                            [p[0], terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m + heights.curb_height_m, p[1]]
                        });
                        let sems = tri.map(|vi| VertexSemantics {
                            surface_kind: SurfaceKind::CurbTop as u8,
                            material_id: material_id_for(SurfaceKind::CurbTop),
                            lane_id: 0,
                            uv: [iv[vi][0] as f32, iv[vi][1] as f32],
                            wheel_path_coord: -2.0,
                            stop_line_dist_m: -1.0,
                            gutter_dist_m: 0.0,
                            wear_seed: seed,
                            flags: sem_flags::NO_PARK_ZONE,
                        });
                        tb.push_tri(pts, ct_gp_rgba, SurfaceKind::CurbTop, sems);
                    }
                }
            }
        }
        // Overhead MAX HT horizontal clearance bar beam across portal throat.
        let [ba, bb] = gp.clearance_bar_line;
        if dist(ba, bb) >= 0.5 {
            let y_bar = terrain.sample_street_datum(gp.portal_center[0], gp.portal_center[1])
                + heights.road_lift_m
                + gp.max_height_m;
            let bar_h = 0.20;
            let sem_b = VertexSemantics {
                surface_kind: SurfaceKind::Handrail as u8,
                material_id: material_id_for(SurfaceKind::Handrail),
                lane_id: 3,
                uv: [0.0, 0.0],
                wheel_path_coord: -2.0,
                stop_line_dist_m: -1.0,
                gutter_dist_m: -1.0,
                wear_seed: seed,
                flags: sem_flags::NO_PARK_ZONE,
            };
            emit_tri!(
                [[ba[0], y_bar, ba[1]], [bb[0], y_bar, bb[1]], [bb[0], y_bar + bar_h, bb[1]]],
                bar_gp_rgba,
                SurfaceKind::Handrail,
                [sem_b; 3]
            );
            emit_tri!(
                [[ba[0], y_bar, ba[1]], [bb[0], y_bar + bar_h, bb[1]], [ba[0], y_bar + bar_h, ba[1]]],
                bar_gp_rgba,
                SurfaceKind::Handrail,
                [sem_b; 3]
            );
        }
    }
    for dt in &access.drive_throughs {
        let seed = (dt.id & 0xFFFF_FFFF) as u32;
        if dt.stacking_polygon.len() >= 3 {
            for (tkey, po, ph) in clip_poly_per_tile(&dt.stacking_polygon, &[]) {
                let d_po = subdivide_ring_edges(&po, 4.0);
                let (dv, dt_tris) = triangulate_polygon(&d_po, &ph);
                let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
                for tri in dt_tris {
                    let pts = tri.map(|vi| {
                        let p = dv[vi];
                        [p[0], terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m, p[1]]
                    });
                    let sems = tri.map(|vi| VertexSemantics {
                        surface_kind: SurfaceKind::ParkingLot as u8,
                        material_id: material_id_for(SurfaceKind::ParkingLot),
                        lane_id: 0,
                        uv: [dv[vi][0] as f32, dv[vi][1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: -1.0,
                        wear_seed: seed,
                        flags: sem_flags::NO_PARK_ZONE,
                    });
                    tb.push_tri(pts, lot_rgba, SurfaceKind::ParkingLot, sems);
                }
            }
        }
        // Behind-walk exit stop bar marking.
        let [sa, sb] = dt.exit_stop_bar;
        if dist(sa, sb) >= 0.5 {
            let d = normalize(sub(sb, sa));
            let rn = right_normal(d);
            let hw = 0.18;
            let q = [
                add(sa, scale(rn, -hw)),
                add(sb, scale(rn, -hw)),
                add(sb, scale(rn, hw)),
                add(sa, scale(rn, hw)),
            ];
            let pts = q.map(|p| [p[0], terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m + 0.012, p[1]]);
            let sem = VertexSemantics {
                surface_kind: SurfaceKind::Marking as u8,
                material_id: material_id_for(SurfaceKind::Marking),
                lane_id: 0,
                uv: [0.0, 0.5],
                wheel_path_coord: -2.0,
                stop_line_dist_m: 0.0,
                gutter_dist_m: -1.0,
                wear_seed: seed,
                flags: sem_flags::NO_PARK_ZONE,
            };
            let white = pack_rgba([242, 242, 242]);
            emit_tri!([pts[0], pts[1], pts[2]], white, SurfaceKind::Marking, [sem; 3]);
            emit_tri!([pts[0], pts[2], pts[3]], white, SurfaceKind::Marking, [sem; 3]);
        }
    }

    // Shared road-surface datum evaluator used by BOTH `CrossbikeBand` (+6 mm) and pavement
    // markings (+12 mm) so green crossbike lanes conform strictly to crowned/cross-sloped
    // carriageways & junctions and sit 6 mm strictly below white crosswalk bars (zero z-fight!).
    let eval_road_marking_datum_y = |p: P2, level_id: i8| -> f64 {
        let pbb = (p, p);
        for (ci, (tc, sec)) in jlayout.trimmed_corridors.iter().zip(sections.iter()).enumerate() {
            if tc.level_id != level_id || tc.centerline.len() < 2 {
                continue;
            }
            if !crate::geom2d::bboxes_overlap(pbb, corr_bboxes[ci], 0.05) {
                continue;
            }
            if tc.all_carriageway_polygons().any(|poly| point_in_polygon(p, poly)) {
                if let Some((s_proj, u_signed, _, _)) = project_point_to_polyline(p, &tc.centerline) {
                    let datum = if level_id == 0 {
                        terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m
                    } else {
                        heights.profiles[tc.corridor_idx].datum_at_s(s_proj)
                    };
                    let hl = (sec.carriageway_half_left_at(tc.trim_start_m + s_proj) * tc.left_scale).max(0.1);
                    let hr = (sec.carriageway_half_right_at(tc.trim_start_m + s_proj) * tc.right_scale).max(0.1);
                    let mc = &net.corridors[ci];
                    let flat_mw = !sec.has_kerb && matches!(mc.highway.as_str(), "motorway" | "motorway_link");
                    return if flat_mw {
                        datum
                    } else {
                        heights.cross_section_y_asym(datum, u_signed, hl, hr, sec.has_kerb)
                    };
                }
            }
        }
        for (ji, j) in jlayout.junctions.iter().enumerate() {
            if j.level_id == level_id
                && j.polygon.len() >= 3
                && crate::geom2d::bboxes_overlap(pbb, j_bboxes[ji], 0.05)
                && point_in_polygon(p, &j.polygon)
            {
                return eval_junction_raw_y(ji, p);
            }
        }
        // Fallback within 0.6 m of a same-level corridor edge (handles quad corners offset by ±hw
        // that sit right on the carriageway polygon boundary) so steep hills never snap to raw terrain.
        let mut best_y: Option<(f64, f64)> = None;
        for (ci, (tc, sec)) in jlayout.trimmed_corridors.iter().zip(sections.iter()).enumerate() {
            if tc.level_id != level_id || tc.centerline.len() < 2 {
                continue;
            }
            if !crate::geom2d::bboxes_overlap(pbb, corr_bboxes[ci], 0.65) {
                continue;
            }
            if let Some((s_proj, u_signed, _, _)) = project_point_to_polyline(p, &tc.centerline) {
                let hl = (sec.carriageway_half_left_at(tc.trim_start_m + s_proj) * tc.left_scale).max(0.1);
                let hr = (sec.carriageway_half_right_at(tc.trim_start_m + s_proj) * tc.right_scale).max(0.1);
                let half = if u_signed >= 0.0 { hr } else { hl };
                let excess = (u_signed.abs() - half).max(0.0);
                if excess <= 0.6 {
                    let datum = if level_id == 0 {
                        terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m
                    } else {
                        heights.profiles[tc.corridor_idx].datum_at_s(s_proj)
                    };
                    let mc = &net.corridors[tc.corridor_idx];
                    let flat_mw = !sec.has_kerb
                        && matches!(mc.highway.as_str(), "motorway" | "motorway_link");
                    let y = if flat_mw {
                        datum
                    } else {
                        heights.cross_section_y_asym(datum, u_signed.clamp(-hl, hr), hl, hr, sec.has_kerb)
                    };
                    if best_y.map_or(true, |(bd, _)| excess < bd) {
                        best_y = Some((excess, y));
                    }
                }
            }
        }
        if let Some((_, y)) = best_y {
            return y;
        }
        if level_id == 0
            && access
                .parking_lots
                .iter()
                .any(|lot| lot.polygon.len() >= 3 && point_in_polygon(p, &lot.polygon))
        {
            return terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m;
        }
        terrain.sample_street_datum(p[0], p[1]) + heights.road_lift_m + heights.cross_slope * 2.0
    };

    // 4c. Protected-intersection green `CrossbikeBand` surfaces: evaluated on the EXACT solved
    //     carriageway/junction cross-fall datum at `+6 mm`, strictly 6 mm below `+12 mm` white
    //     crosswalk bars — zero sawtooth z-fighting across crowned roads and hills!
    let cb_rgba = color_for_surface(SurfaceKind::BikeLane);
    for cb in &contract.pedestrian_graph.crossbikes {
        if cb.polygon_2d.len() < 3 {
            continue;
        }
        if !hits_target(crate::geom2d::bbox(&cb.polygon_2d), 0.5) {
            continue;
        }
        let seed = (cb.id & 0xFFFF_FFFF) as u32;
        for (tkey, po, ph) in clip_poly_per_tile(&cb.polygon_2d, &[]) {
            let sub_po = subdivide_ring_edges(&po, 2.0);
            let sub_ph: Vec<Vec<P2>> = ph.iter().map(|h| subdivide_ring_edges(h, 2.0)).collect();
            let (cv, ct) = triangulate_polygon(&sub_po, &sub_ph);
            let tb = builders.entry(tkey).or_insert_with(|| TileBuilder::new(tkey));
            for tri in ct {
                let pts = tri.map(|vi| {
                    let p = cv[vi];
                    let y = eval_road_marking_datum_y(p, cb.level_id) + 0.006;
                    [p[0], y, p[1]]
                });
                let sems = tri.map(|vi| VertexSemantics {
                    surface_kind: SurfaceKind::BikeLane as u8,
                    material_id: material_id_for(SurfaceKind::BikeLane),
                    lane_id: 0,
                    uv: [cv[vi][0] as f32, cv[vi][1] as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: -1.0,
                    wear_seed: seed,
                    flags: sem_flags::CROSSWALK | sem_flags::NO_PARK_ZONE,
                });
                tb.push_tri(pts, cb_rgba, SurfaceKind::BikeLane, sems);
            }
        }
    }

    let rw_rgba = color_for_surface(SurfaceKind::RetainingWall);
    let rw_mat_id = if paving.is_some() {
        pack_material_id(PavingMaterial::ConcreteCommercial, CurbMaterial::ConcreteCurb)
    } else {
        material_id_for(SurfaceKind::RetainingWall)
    };
    for rw in &heights.retaining_walls {
        let rw_bb = (
            [rw.a_top[0].min(rw.b_top[0]), rw.a_top[2].min(rw.b_top[2])],
            [rw.a_top[0].max(rw.b_top[0]), rw.a_top[2].max(rw.b_top[2])],
        );
        if !hits_target(rw_bb, 0.5) {
            continue;
        }
        let mid2 = [0.5 * (rw.a_top[0] + rw.b_top[0]), 0.5 * (rw.a_top[2] + rw.b_top[2])];
        if pt_in_sb_env(mid2, 0.25) {
            continue;
        }
        let seed = (rw.id & 0xFFFF_FFFF) as u32;
        let seg_len = (rw.b_bot[0] - rw.a_bot[0]).hypot(rw.b_bot[2] - rw.a_bot[2]) as f32;
        let ha = (rw.a_top[1] - rw.a_bot[1]).max(0.0) as f32;
        let hb = (rw.b_top[1] - rw.b_bot[1]).max(0.0) as f32;
        let mk_rw_sem = |u_m: f32, v_m: f32| VertexSemantics {
            surface_kind: SurfaceKind::RetainingWall as u8,
            material_id: rw_mat_id,
            lane_id: 0,
            uv: [u_m, v_m],
            wheel_path_coord: -2.0,
            stop_line_dist_m: -1.0,
            gutter_dist_m: -1.0,
            wear_seed: seed,
            flags: 0,
        };
        let sa_b = mk_rw_sem(0.0, 0.0);
        let sb_b = mk_rw_sem(seg_len, 0.0);
        let sb_t = mk_rw_sem(seg_len, hb);
        let sa_t = mk_rw_sem(0.0, ha);
        emit_tri!([rw.a_bot, rw.b_bot, rw.b_top], rw_rgba, SurfaceKind::RetainingWall, [sa_b, sb_b, sb_t]);
        emit_tri!([rw.a_bot, rw.b_top, rw.a_top], rw_rgba, SurfaceKind::RetainingWall, [sa_b, sb_t, sa_t]);
    }

    // 5. Pavement markings lifted cleanly 12 mm above exact solved carriageway elevation,
    //    clipped cleanly against raised medians and sidewalks so paint never crosses a median
    //    or climbs onto a sidewalk slab.
    let walk_clip_polys: Vec<((P2, P2), &[P2])> = blocks
        .blocks
        .iter()
        .filter(|b| b.kerb_loop.len() >= 3)
        .map(|b| (crate::geom2d::bbox(&b.kerb_loop), b.kerb_loop.as_slice()))
        .chain(
            blocks
                .exterior_strips
                .iter()
                .filter(|e| e.kind != StripKind::Verge && e.polygon.len() >= 3)
                .map(|e| (crate::geom2d::bbox(&e.polygon), e.polygon.as_slice())),
        )
        .collect();
    let eval_marking_y = |p: P2, level_id: i8| -> f64 {
        eval_road_marking_datum_y(p, level_id) + 0.012
    };
    for m in &contract.markings {
        if matches!(
            m.kind,
            crate::contract::MarkingKind::RedCurbPaint | crate::contract::MarkingKind::YellowLoadingCurb
        ) || m.points.len() < 2
        {
            continue;
        }
        if !hits_target(crate::geom2d::bbox(&m.points), m.width_m.max(1.0)) {
            continue;
        }
        if m.kind == crate::contract::MarkingKind::BlueAccessibleCurb {
            // Render blue ADA access-aisle hatches inside parking lots; skip street-curb edge paint
            // (curb paint belongs to curb-face/top shading, not flat asphalt quads).
            let mid0 = m.points[0];
            let in_lot = access
                .parking_lots
                .iter()
                .any(|lot| lot.polygon.len() >= 3 && point_in_polygon(mid0, &lot.polygon));
            if !in_lot {
                continue;
            }
        }
        let rgba = pack_rgba(m.color_rgb);
        let seed = (m.id & 0xFFFF_FFFF) as u32;
        let hw = (m.width_m * 0.5).max(0.05);
        let is_cw = matches!(
            m.kind,
            crate::contract::MarkingKind::CrosswalkBar
                | crate::contract::MarkingKind::ScrambleDiagonal
                | crate::contract::MarkingKind::RaisedCrosswalkRamp
        );
        let lvl_flag = if m.level_id > 0 {
            sem_flags::ELEVATED
        } else if m.level_id < 0 {
            sem_flags::UNDERGROUND
        } else {
            0
        };
        let flags = lvl_flag | (if is_cw { sem_flags::CROSSWALK } else { 0 });
        let sem = VertexSemantics {
            surface_kind: SurfaceKind::Marking as u8,
            material_id: material_id_for(SurfaceKind::Marking),
            lane_id: 0,
            uv: [0.0, 0.5],
            wheel_path_coord: -2.0,
            stop_line_dist_m: -1.0,
            gutter_dist_m: -1.0,
            wear_seed: seed,
            flags,
        };
        // Slice `m.dashed == true` markings into discrete Rulebook dash/gap strokes
        // (`broken-line-pattern-le40mph` for broken lane dividers, `dotted-line-pattern` for
        // lane drops / bike mixing approaches / gore extensions) so white skip lines render as
        // real crisp dashes instead of solid stripes!
        let stroke_polylines: Vec<Vec<P2>> = if m.dashed {
            let (dash_len, gap_len) = match m.kind {
                crate::contract::MarkingKind::LaneDividerBroken
                | crate::contract::MarkingKind::TwltlCenterLine => {
                    (rule_metrics.broken_line_m, rule_metrics.broken_gap_m)
                }
                _ => (rule_metrics.dotted_line_m, rule_metrics.dotted_gap_m),
            };
            let total_m = crate::geom2d::polyline_length(&m.points);
            if total_m <= dash_len * 1.15 || dash_len <= 0.1 || gap_len <= 0.1 {
                vec![m.points.clone()]
            } else {
                let mut strokes = Vec::new();
                let step = dash_len + gap_len;
                let mut s = 0.0;
                while s < total_m - 0.15 {
                    let s_end = (s + dash_len).min(total_m);
                    if s_end - s >= 0.15 {
                        let sub = crate::geom2d::slice_polyline(&m.points, s, s_end);
                        if sub.len() >= 2 {
                            strokes.push(sub);
                        }
                    }
                    s += step;
                }
                strokes
            }
        } else {
            vec![m.points.clone()]
        };
        // Subdivide long marking polylines (<= 2.0 m) so double-yellow centerlines and lane
        // stripes follow steep SF hill crests smoothly without chord-dipping beneath the asphalt.
        for stroke_pts in &stroke_polylines {
            let dense_marking_pts = subdivide_polyline_edges(stroke_pts, 2.0);
            for pair in dense_marking_pts.windows(2) {
                if dist(pair[0], pair[1]) < 0.05 {
                    continue;
                }
                let d = normalize(sub(pair[1], pair[0]));
                let rn = right_normal(d);
                let q = [
                    add(pair[0], scale(rn, -hw)),
                    add(pair[1], scale(rn, -hw)),
                    add(pair[1], scale(rn, hw)),
                    add(pair[0], scale(rn, hw)),
                ];
                let qbb = crate::geom2d::bbox(&q);
                let q_mid = [(pair[0][0] + pair[1][0]) * 0.5, (pair[0][1] + pair[1][1]) * 0.5];
                let quad_may_touch = |poly: &[P2]| -> bool {
                    if point_in_polygon(q_mid, poly) || q.iter().any(|&pt| point_in_polygon(pt, poly)) {
                        return true;
                    }
                    let pn = poly.len();
                    for k in 0..pn {
                        let a = poly[k];
                        let b = poly[(k + 1) % pn];
                        let ebb = ([a[0].min(b[0]), a[1].min(b[1])], [a[0].max(b[0]), a[1].max(b[1])]);
                        if crate::geom2d::bboxes_overlap(qbb, ebb, 0.02) {
                            return true;
                        }
                    }
                    false
                };
                let mut blockers: Vec<Vec<P2>> = Vec::new();
                for (mlvl, mbb, mpoly) in &median_polys {
                    if *mlvl == m.level_id
                        && crate::geom2d::bboxes_overlap(qbb, *mbb, 0.02)
                        && quad_may_touch(mpoly)
                    {
                        blockers.push(mpoly.clone());
                    }
                }
                if m.level_id == 0 {
                    for &(wbb, wpoly) in &walk_clip_polys {
                        if crate::geom2d::bboxes_overlap(qbb, wbb, 0.02) && quad_may_touch(wpoly) {
                            blockers.push(wpoly.to_vec());
                        }
                    }
                    for sb in &switchbacks.corridors {
                        if sb.envelope_polygon.len() >= 3
                            && crate::geom2d::bboxes_overlap(qbb, crate::geom2d::bbox(&sb.envelope_polygon), 0.02)
                            && quad_may_touch(&sb.envelope_polygon)
                        {
                            blockers.push(sb.envelope_polygon.clone());
                        }
                    }
                    for (sbb, sp) in &stair_footprints {
                        if crate::geom2d::bboxes_overlap(qbb, *sbb, 0.02) && quad_may_touch(sp) {
                            blockers.push(sp.clone());
                        }
                    }
                }
                if blockers.is_empty() {
                    let pts = q.map(|p| [p[0], eval_marking_y(p, m.level_id), p[1]]);
                    emit_tri!([pts[0], pts[1], pts[2]], rgba, SurfaceKind::Marking, [sem; 3]);
                    emit_tri!([pts[0], pts[2], pts[3]], rgba, SurfaceKind::Marking, [sem; 3]);
                } else {
                    let mut qpoly = q.to_vec();
                    crate::geom2d::ensure_positive_winding(&mut qpoly);
                    for shape in crate::geom2d::poly_difference(&qpoly, &blockers) {
                        if shape.outer.len() < 3 || crate::geom2d::polygon_area(&shape.outer) < 1e-3 {
                            continue;
                        }
                        let (mv, mt) = triangulate_polygon(&shape.outer, &shape.holes);
                        for tri in mt {
                            let pts = tri.map(|vi| {
                                let p = mv[vi];
                                [p[0], eval_marking_y(p, m.level_id), p[1]]
                            });
                            emit_tri!(pts, rgba, SurfaceKind::Marking, [sem; 3]);
                        }
                    }
                }
            }
        }
    }

    let _ = stable_id;
    let tiles = builders.into_iter().map(|(k, b)| (k, b.finish())).collect();
    MeshWorld { tiles }
}

/// Subdivide span `(p0, p1)` (exclusive of both endpoints, which the caller pushes):
/// whenever `(p0, p1)` lies on a 128 m tile border (`x = k * TILE_M` or `z = k * TILE_M`),
/// emit deterministic world-grid stations at exact 2.0 m multiples strictly between `p0` and `p1`
/// so both adjacent tiles emit identical border vertex coordinates regardless of clip endpoints!
fn subdivide_span_tile_invariant(p0: P2, p1: P2, max_step_m: f64, out: &mut Vec<P2>) {
    let sl = dist(p0, p1);
    if max_step_m <= 0.1 || sl <= 0.02 {
        return;
    }
    const BORDER_GRID_M: f64 = 2.0;
    let snap_border = max_step_m <= 4.0;
    let on_x_border = snap_border
        && (p0[0] - p1[0]).abs() < 1e-3
        && (p0[0] - (p0[0] / TILE_M).round() * TILE_M).abs() < 1e-3;
    let on_z_border = snap_border
        && (p0[1] - p1[1]).abs() < 1e-3
        && (p0[1] - (p0[1] / TILE_M).round() * TILE_M).abs() < 1e-3;
    if on_x_border {
        let bx = (p0[0] / TILE_M).round() * TILE_M;
        let z0 = p0[1];
        let z1 = p1[1];
        let step = BORDER_GRID_M.min(max_step_m);
        if z1 > z0 {
            let k0 = ((z0 + 0.01) / step).ceil() as i64;
            let k1 = ((z1 - 0.01) / step).floor() as i64;
            for k in k0..=k1 {
                out.push([bx, k as f64 * step]);
            }
        } else {
            let k0 = ((z0 - 0.01) / step).floor() as i64;
            let k1 = ((z1 + 0.01) / step).ceil() as i64;
            for k in (k1..=k0).rev() {
                out.push([bx, k as f64 * step]);
            }
        }
        return;
    }
    if on_z_border {
        let bz = (p0[1] / TILE_M).round() * TILE_M;
        let x0 = p0[0];
        let x1 = p1[0];
        let step = BORDER_GRID_M.min(max_step_m);
        if x1 > x0 {
            let k0 = ((x0 + 0.01) / step).ceil() as i64;
            let k1 = ((x1 - 0.01) / step).floor() as i64;
            for k in k0..=k1 {
                out.push([k as f64 * step, bz]);
            }
        } else {
            let k0 = ((x0 - 0.01) / step).floor() as i64;
            let k1 = ((x1 + 0.01) / step).ceil() as i64;
            for k in (k1..=k0).rev() {
                out.push([k as f64 * step, bz]);
            }
        }
        return;
    }
    if sl > max_step_m {
        let steps = (sl / max_step_m).ceil() as usize;
        for k in 1..steps {
            let t = k as f64 / steps as f64;
            out.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
        }
    }
}

/// Subdivide every edge of a closed polygon ring longer than `max_step_m` while preserving
/// exact boundary pin vertices (e.g. carved driveway apron corners) so adjacent surfaces weld
/// vertex-to-vertex with zero T-junction cracks even after `i_overlay` collinear simplification.
fn subdivide_ring_with_pins(ring: &[P2], max_step_m: f64, pins: &[P2]) -> Vec<P2> {
    if pins.is_empty() {
        return subdivide_ring_edges(ring, max_step_m);
    }
    let n = ring.len();
    if n < 3 {
        return ring.to_vec();
    }
    let mut out = Vec::with_capacity(n * 2 + pins.len());
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let l = dist(a, b);
        if l < 1e-6 {
            out.push(a);
            continue;
        }
        let mut on_edge: Vec<(f64, P2)> = Vec::new();
        for &p in pins {
            let (q, t, d) = crate::geom2d::project_point_to_segment(p, a, b);
            if d <= 0.003 && t > 1e-4 && t < 1.0 - 1e-4 {
                on_edge.push((t, q));
            }
        }
        on_edge.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut chain: Vec<P2> = Vec::with_capacity(on_edge.len() + 2);
        chain.push(a);
        for (_, p) in on_edge {
            if dist(*chain.last().unwrap(), p) > 1e-3 && dist(p, b) > 1e-3 {
                chain.push(p);
            }
        }
        chain.push(b);
        for span in chain.windows(2) {
            let (p0, p1) = (span[0], span[1]);
            out.push(p0);
            subdivide_span_tile_invariant(p0, p1, max_step_m, &mut out);
        }
    }
    out
}

/// Subdivide every edge of a closed polygon ring longer than `max_step_m` so triangulation
/// follows terrain relief smoothly and avoids stretched needle triangles across sidewalks/seams.
fn subdivide_ring_edges(ring: &[P2], max_step_m: f64) -> Vec<P2> {
    let n = ring.len();
    if n < 3 || max_step_m <= 0.1 {
        return ring.to_vec();
    }
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        out.push(a);
        subdivide_span_tile_invariant(a, b, max_step_m, &mut out);
    }
    out
}

/// Subdivide every segment of an open polyline longer than `max_step_m`.
fn subdivide_polyline_edges(pts: &[P2], max_step_m: f64) -> Vec<P2> {
    if pts.len() < 2 || max_step_m <= 0.1 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(pts.len() * 2);
    for seg in pts.windows(2) {
        let (a, b) = (seg[0], seg[1]);
        out.push(a);
        let l = dist(a, b);
        if l > max_step_m {
            let steps = (l / max_step_m).ceil() as usize;
            for k in 1..steps {
                let t = k as f64 / steps as f64;
                out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            }
        }
    }
    if let Some(&last) = pts.last() {
        out.push(last);
    }
    out
}

/// Build an inward-offset ribbon of quads + convex corner bevel triangles of width `width_m`
/// along boundary polyline `pts`, oriented strictly inside `host_poly`. Optional `outer_pad_m`
/// pushes the outer boundary slightly past `host_poly` so `poly_difference` slices cleanly
/// without leaving zero-width folded boundary hairpins.
fn build_inward_ribbon_quads(
    pts: &[P2],
    width_m: f64,
    outer_pad_m: f64,
    host_poly: &[P2],
) -> Vec<Vec<P2>> {
    if pts.len() < 2 || width_m <= 1e-4 || host_poly.len() < 3 {
        return Vec::new();
    }
    let mut quads: Vec<Vec<P2>> = Vec::new();
    let mut in_dirs: Vec<P2> = Vec::with_capacity(pts.len() - 1);
    let probe_d = (width_m * 0.45).clamp(0.04, 0.25);
    for seg in pts.windows(2) {
        let d = sub(seg[1], seg[0]);
        let l = crate::geom2d::len(d);
        if l < 1e-4 {
            in_dirs.push([0.0, 0.0]);
            continue;
        }
        let unit = [d[0] / l, d[1] / l];
        let mut in_n = crate::geom2d::left_normal(unit);
        let mid = [(seg[0][0] + seg[1][0]) * 0.5, (seg[0][1] + seg[1][1]) * 0.5];
        if !point_in_polygon(add(mid, scale(in_n, probe_d)), host_poly) {
            let alt = [-in_n[0], -in_n[1]];
            if point_in_polygon(add(mid, scale(alt, probe_d)), host_poly) {
                in_n = alt;
            } else {
                in_dirs.push([0.0, 0.0]);
                continue;
            }
        }
        in_dirs.push(in_n);
        let s0 = if outer_pad_m > 0.0 {
            add(seg[0], scale(in_n, -outer_pad_m))
        } else {
            seg[0]
        };
        let s1 = if outer_pad_m > 0.0 {
            add(seg[1], scale(in_n, -outer_pad_m))
        } else {
            seg[1]
        };
        let o0 = add(seg[0], scale(in_n, width_m));
        let o1 = add(seg[1], scale(in_n, width_m));
        let mut q = vec![s0, s1, o1, o0];
        crate::geom2d::ensure_positive_winding(&mut q);
        if crate::geom2d::polygon_area(&q) > 1e-4 {
            quads.push(q);
        }
    }
    for k in 0..in_dirs.len().saturating_sub(1) {
        let n0 = in_dirs[k];
        let n1 = in_dirs[k + 1];
        if crate::geom2d::len(n0) > 0.5 && crate::geom2d::len(n1) > 0.5 {
            let v = pts[k + 1];
            let p0 = add(v, scale(n0, width_m));
            let p1 = add(v, scale(n1, width_m));
            let mut tri = vec![v, p0, p1];
            crate::geom2d::ensure_positive_winding(&mut tri);
            if crate::geom2d::polygon_area(&tri) > 1e-4 {
                quads.push(tri);
            }
            if outer_pad_m > 0.0 {
                let q0 = add(v, scale(n0, -outer_pad_m));
                let q1 = add(v, scale(n1, -outer_pad_m));
                let mut otri = vec![v, q0, q1];
                crate::geom2d::ensure_positive_winding(&mut otri);
                if crate::geom2d::polygon_area(&otri) > 1e-5 {
                    quads.push(otri);
                }
            }
        }
    }
    quads
}

/// Actual outer lateral extents `(max_left, max_right)` of carriageway strips in `sec.strips`.
/// Using these instead of `sec.carriage_left_m / right_m` prevents `WidthChange` / `Drop2To1`
/// tapers (which decrement `carriage_left_m / right_m` while leaving `sec.strips` at full width)
/// from over-scaling carriageway strip quads past the outer kerb!
fn strip_carriageway_extents(sec: &CorridorSection) -> (f64, f64) {
    let mut max_l = 0.0f64;
    let mut max_r = 0.0f64;
    for st in &sec.strips {
        if st.kind.is_carriageway() {
            if st.u_lo < 0.0 {
                max_l = max_l.max(-st.u_lo);
            }
            if st.u_hi < 0.0 {
                max_l = max_l.max(-st.u_hi);
            }
            if st.u_lo > 0.0 {
                max_r = max_r.max(st.u_lo);
            }
            if st.u_hi > 0.0 {
                max_r = max_r.max(st.u_hi);
            }
        }
    }
    (
        if max_l > 0.05 { max_l } else { sec.carriage_left_m.max(0.1) },
        if max_r > 0.05 { max_r } else { sec.carriage_right_m.max(0.1) },
    )
}

/// Closest boundary point and Euclidean distance from `p` to closed polygon `ring`.
fn closest_point_on_ring(p: P2, ring: &[P2]) -> (P2, f64) {
    let n = ring.len();
    if n < 2 {
        return (p, f64::INFINITY);
    }
    let mut best_q = ring[0];
    let mut best_d = f64::INFINITY;
    for i in 0..n {
        let (q, _, d) = crate::geom2d::project_point_to_segment(p, ring[i], ring[(i + 1) % n]);
        if d < best_d {
            best_d = d;
            best_q = q;
        }
    }
    (best_q, best_d)
}

/// Minimum Euclidean distance from `p` to any nearby ground road boundary in `local_roads`.
fn min_dist_and_pt_to_roads(p: P2, local_roads: &[((P2, P2), &[P2])]) -> (f64, P2) {
    let mut best_d = f64::INFINITY;
    let mut best_q = p;
    for &((mn, mx), ring) in local_roads {
        let dx = if p[0] < mn[0] {
            mn[0] - p[0]
        } else if p[0] > mx[0] {
            p[0] - mx[0]
        } else {
            0.0
        };
        let dz = if p[1] < mn[1] {
            mn[1] - p[1]
        } else if p[1] > mx[1] {
            p[1] - mx[1]
        } else {
            0.0
        };
        if dx.hypot(dz) >= best_d {
            continue;
        }
        let (q, d) = closest_point_on_ring(p, ring);
        if d < best_d {
            best_d = d;
            best_q = q;
        }
    }
    (best_d, best_q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StreetscapeWorld;
    use crate::heights::FlatElevation;
    use crate::ingest::{GlobalFrame, SourceNetwork, SourceWay};
    use eo_data::standards::Rulebook;

    #[test]
    fn tile_border_clipping_welds_exact_128m_seams_and_lods_reduce_triangles() {
        // Road running cleanly across x = 128.0 m tile border.
        let mut src = SourceNetwork::empty("tile-seam", "us-ca-sf", GlobalFrame::at_lat_lon(37.778, -122.4194, 1.0));
        src.ways.push(SourceWay::simple("seam-way", "Seam Ave", "secondary", vec![[80.0, 64.0], [180.0, 64.0]]));
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let terrain = FlatElevation(10.0);
        let world = StreetscapeWorld::build_with_rulebook(&src, &rb, &terrain).unwrap();

        let left = world.meshes.tiles.get(&(0, 0)).expect("tile (0,0) emitted");
        let right = world.meshes.tiles.get(&(1, 0)).expect("tile (1,0) emitted");
        // Every vertex in tile (0,0) must have x <= 128.001 and every vertex in tile (1,0) x >= 127.999!
        assert!(left.positions.iter().all(|p| p[0] <= 128.001 && p[0] >= -0.001));
        assert!(right.positions.iter().all(|p| p[0] >= 127.999 && p[0] <= 256.001));
        // Border vertices at x == 128.0 must exist on BOTH tiles with matching heights (<= 1 mm).
        let lb: Vec<[f32; 3]> = left.positions.iter().copied().filter(|p| (p[0] - 128.0).abs() < 0.002).collect();
        let rb_pts: Vec<[f32; 3]> = right.positions.iter().copied().filter(|p| (p[0] - 128.0).abs() < 0.002).collect();
        assert!(!lb.is_empty() && !rb_pts.is_empty(), "expected welded vertices right on x=128 border");
        for lp in &lb {
            let best_d = rb_pts
                .iter()
                .map(|rp| ((lp[0] - rp[0]).powi(2) + (lp[1] - rp[1]).powi(2) + (lp[2] - rp[2]).powi(2)).sqrt())
                .fold(f32::INFINITY, f32::min);
            assert!(best_d <= 0.002, "unwelded border vertex {:?}, nearest gap {:.4}m", lp, best_d);
        }

        let mut handoff_far = world.handoff.clone();
        let far = build_meshes_lod(
            &world.network,
            &world.sections,
            &world.junctions,
            &world.blocks,
            &world.access,
            &world.contract,
            &world.heights,
            &terrain,
            &mut handoff_far,
            StreetscapeLod::Far,
        );
        let coarse = build_meshes_lod(
            &world.network,
            &world.sections,
            &world.junctions,
            &world.blocks,
            &world.access,
            &world.contract,
            &world.heights,
            &terrain,
            &mut handoff_far,
            StreetscapeLod::Coarse,
        );
        let near_tris: usize = world.meshes.tiles.values().map(|t| t.triangles()).sum();
        let far_tris: usize = far.tiles.values().map(|t| t.triangles()).sum();
        let coarse_tris: usize = coarse.tiles.values().map(|t| t.triangles()).sum();
        assert!(near_tris > far_tris && far_tris > coarse_tris && coarse_tris > 0, "near={near_tris} far={far_tris} coarse={coarse_tris}");
    }
}
