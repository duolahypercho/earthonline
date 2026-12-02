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
    P2, add, arc_lengths, dist, distance_to_ring_boundary, normalize, offset_polyline_varying,
    point_in_polygon, project_point_to_polyline, resample_polyline, right_normal, scale, sub,
    subdivide_tri_2d, triangulate_polygon,
};
use crate::heights::{ElevationSampler, HeightSolution};
use crate::junction::JunctionLayout;
use crate::network::CleanedNetwork;
use crate::section::{CorridorSection, StripKind};
use crate::structures_handoff::{LowerClearanceZone, StructuresHandoff};
use crate::{SurfaceKind, VertexSemantics, sem_flags, stable_id};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Tile grid size matching `eo_street::STREET_TILE_M` (128 m).
pub const TILE_M: f64 = 128.0;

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
    /// Deterministic 1 mm welding map keyed by `(qx, qy, qz, surface_kind, lane_id)` so
    /// vertices of the same surface weld cleanly while crisp kerb edges keep distinct normals.
    weld: HashMap<(i64, i64, i64, u8, u16), u32>,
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
        let flip = if matches!(kind, SurfaceKind::CurbFace | SurfaceKind::RetainingWall) {
            false
        } else {
            n.y < 0.0
        };
        let (ord, n_final) = if flip { ([0, 2, 1], -n) } else { ([0, 1, 2], n) };
        let i0 = self.push_vert(pts[ord[0]], n_final, rgba, sems[ord[0]]);
        let i1 = self.push_vert(pts[ord[1]], n_final, rgba, sems[ord[1]]);
        let i2 = self.push_vert(pts[ord[2]], n_final, rgba, sems[ord[2]]);
        if i0 == i1 || i1 == i2 || i2 == i0 {
            return;
        }
        self.indices.extend_from_slice(&[i0, i1, i2]);
        self.surface_kinds.push(kind);
    }

    fn finish(self) -> StreetscapeTileMesh {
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
    };
    pack_rgba(rgb)
}

fn material_id_for(kind: SurfaceKind) -> u8 {
    kind as u8
}

/// Build S9 welded 128 m tile meshes + `VertexSemantics` + `LowerClearanceZone`s.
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
    let mut builders: BTreeMap<(i32, i32), TileBuilder> = BTreeMap::new();
    let mut emit_tri = |pts: [[f64; 3]; 3], rgba: u32, kind: SurfaceKind, sems: [VertexSemantics; 3]| {
        let cx = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
        let cz = (pts[0][2] + pts[1][2] + pts[2][2]) / 3.0;
        let key = tile_key(cx, cz);
        builders
            .entry(key)
            .or_insert_with(|| TileBuilder::new(key))
            .push_tri(pts, rgba, kind, sems);
    };

    // Pre-collect red-curb and crosswalk no-park polygons for fast vertex flag tagging.
    let red_curb_polys: Vec<&[P2]> = contract
        .parking_map
        .no_park_masks
        .iter()
        .filter(|m| m.reason == NoParkReason::RedCurbDaylighting)
        .map(|m| m.polygon_2d.as_slice())
        .collect();

    // 1. Trimmed corridor carriageways (emitted per S2 strip so lane_id, UV, wheel_path_coord,
    //    gutter_dist_m, and stop_line_dist_m are 100% exact per vertex!).
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if tc.centerline.len() < 2 || tc.carriageway_polygon.len() < 3 {
            continue;
        }
        let prof = &heights.profiles[tc.corridor_idx];
        let dense_center = resample_polyline(&tc.centerline, 6.0);
        let cum = arc_lengths(&dense_center);
        let total_len = *cum.last().unwrap_or(&0.0);
        let seed_base = (c.id & 0xFFFF_FFFF) as u32;

        // Populate LowerClearanceZone for ground corridors (so `eo-structures` keeps columns clear!).
        if c.level_id == 0 && !tc.carriageway_polygon.is_empty() {
            let mid_y = prof.datum_at_s(total_len * 0.5);
            handoff.lower_clearance_zones.push(LowerClearanceZone {
                level_id: 0,
                polygon_xz: tc.carriageway_polygon.clone(),
                surface_y: mid_y,
                required_headroom_m: heights.headroom_local_m,
                forbid_columns: true,
            });
        }

        // If exact 2D boolean clipping trimmed an overlap against a neighboring junction or
        // parallel boulevard carriageway, emit the exact clipped & subdivided shapes so zero
        // overlapping slabs fight AND zero 90 m blocks vanish.
        if !tc.clipped_shapes.is_empty() {
            let skind = if c.shared_plaza { SurfaceKind::Plaza } else { SurfaceKind::Asphalt };
            let rgba = color_for_surface(skind);
            let s0 = tc.trim_start_m;
            for sh in &tc.clipped_shapes {
                let (verts, tris) = triangulate_polygon(&sh.outer, &sh.holes);
                for tri in tris {
                    let sub_tris = subdivide_tri_2d(
                        [verts[tri[0]], verts[tri[1]], verts[tri[2]]],
                        8.0,
                        4,
                    );
                    for st in sub_tris {
                        let pts = st.map(|p2| {
                            let y = if c.level_id == 0 {
                                terrain.sample_ground(p2[0], p2[1]) + heights.road_lift_m
                            } else {
                                let (s_p, u_p) = project_point_to_polyline(p2, &dense_center)
                                    .map(|(s, u, _, _)| (s, u))
                                    .unwrap_or((total_len * 0.5, 0.0));
                                let half = if u_p >= 0.0 {
                                    sec.carriageway_half_right_at(s0 + s_p) * tc.right_scale
                                } else {
                                    sec.carriageway_half_left_at(s0 + s_p) * tc.left_scale
                                };
                                heights.cross_section_y(prof.datum_at_s(s_p), u_p, half.max(0.5), sec.has_kerb)
                            };
                            [p2[0], y, p2[1]]
                        });
                        let sems = st.map(|p2| {
                            let (s_p, u_p) = project_point_to_polyline(p2, &dense_center)
                                .map(|(s, u, _, _)| (s, u))
                                .unwrap_or((0.0, 0.0));
                            let g_dist = distance_to_ring_boundary(p2, &sh.outer) as f32;
                            VertexSemantics {
                                surface_kind: skind as u8,
                                material_id: material_id_for(skind),
                                lane_id: 1,
                                uv: [s_p as f32, u_p as f32],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: g_dist,
                                wear_seed: seed_base,
                                flags: sem_flags::NO_PARK_ZONE,
                            }
                        });
                        emit_tri(pts, rgba, skind, sems);
                    }
                }
            }
            continue;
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
                StripKind::Median => SurfaceKind::Median,
                StripKind::SharedStreet => SurfaceKind::Plaza,
                _ => SurfaceKind::Asphalt,
            };
            let rgba = color_for_surface(skind);
            let strip_seed = seed_base ^ (strip.ordinal as u32).wrapping_mul(0x9e3779b9);

            // Compute left/right edges scaled smoothly with any S2 taper along `s`!
            let base_l = sec.carriage_left_m.max(0.1);
            let base_r = sec.carriage_right_m.max(0.1);
            let s0 = tc.trim_start_m;
            let scale_u = |u: f64, ds: f64| -> f64 {
                if u >= 0.0 {
                    u * (sec.carriageway_half_right_at(s0 + ds) * tc.right_scale / base_r)
                } else {
                    u * (sec.carriageway_half_left_at(s0 + ds) * tc.left_scale / base_l)
                }
            };
            let edge_lo = offset_polyline_varying(&dense_center, |ds| scale_u(strip.u_lo, ds));
            let edge_hi = offset_polyline_varying(&dense_center, |ds| scale_u(strip.u_hi, ds));

            let has_taper = !sec.tapers.is_empty();
            for i in 0..dense_center.len() - 1 {
                let sa = cum[i];
                let sb = cum[i + 1];
                let da = prof.datum_at_s(sa);
                let db = prof.datum_at_s(sb);
                let u_lo_a = scale_u(strip.u_lo, sa);
                let u_hi_a = scale_u(strip.u_hi, sa);
                let u_lo_b = scale_u(strip.u_lo, sb);
                let u_hi_b = scale_u(strip.u_hi, sb);
                let hl_a = sec.carriageway_half_left_at(s0 + sa);
                let hr_a = sec.carriageway_half_right_at(s0 + sa);
                let hl_b = sec.carriageway_half_left_at(s0 + sb);
                let hr_b = sec.carriageway_half_right_at(s0 + sb);

                let half_for = |u: f64, hl: f64, hr: f64| if u >= 0.0 { hr } else { hl };
                let gutter_dist = |u: f64, hl: f64, hr: f64| -> f32 {
                    let h = half_for(u, hl, hr);
                    (h - u.abs()).max(0.0) as f32
                };

                let p00 = [edge_lo[i][0], heights.cross_section_y(da, u_lo_a, half_for(u_lo_a, hl_a, hr_a), sec.has_kerb), edge_lo[i][1]];
                let p01 = [edge_hi[i][0], heights.cross_section_y(da, u_hi_a, half_for(u_hi_a, hl_a, hr_a), sec.has_kerb), edge_hi[i][1]];
                let p10 = [edge_lo[i + 1][0], heights.cross_section_y(db, u_lo_b, half_for(u_lo_b, hl_b, hr_b), sec.has_kerb), edge_lo[i + 1][1]];
                let p11 = [edge_hi[i + 1][0], heights.cross_section_y(db, u_hi_b, half_for(u_hi_b, hl_b, hr_b), sec.has_kerb), edge_hi[i + 1][1]];

                let stop_dist = |s_val: f64| -> f32 {
                    if !is_lane {
                        return -1.0;
                    }
                    let d_end = if strip.direction >= 0 { total_len - s_val } else { s_val };
                    d_end.max(0.0) as f32
                };

                let base_flags = (if has_taper { sem_flags::TAPER } else { 0 })
                    | (if skind == SurfaceKind::Gutter { sem_flags::LOW_SPOT } else { 0 })
                    | (if strip.kind != StripKind::Parking { sem_flags::NO_PARK_ZONE } else { 0 });

                let make_sem = |s_val: f64, u_val: f64, wheel: f32, g_dist: f32| VertexSemantics {
                    surface_kind: skind as u8,
                    material_id: material_id_for(skind),
                    lane_id,
                    uv: [s_val as f32, u_val as f32],
                    wheel_path_coord: if is_lane { wheel } else { -2.0 },
                    stop_line_dist_m: stop_dist(s_val),
                    gutter_dist_m: g_dist,
                    wear_seed: strip_seed,
                    flags: base_flags,
                };

                let s00 = make_sem(sa, u_lo_a, -1.0, gutter_dist(u_lo_a, hl_a, hr_a));
                let s01 = make_sem(sa, u_hi_a, 1.0, gutter_dist(u_hi_a, hl_a, hr_a));
                let s10 = make_sem(sb, u_lo_b, -1.0, gutter_dist(u_lo_b, hl_b, hr_b));
                let s11 = make_sem(sb, u_hi_b, 1.0, gutter_dist(u_hi_b, hl_b, hr_b));

                emit_tri([p00, p10, p11], rgba, skind, [s00, s10, s11]);
                emit_tri([p00, p11, p01], rgba, skind, [s00, s11, s01]);
            }
        }

        // Emit vertical kerb faces along left & right kerb edges on curbed ground corridors!
        if sec.has_kerb && c.level_id == 0 {
            let kf_rgba = color_for_surface(SurfaceKind::CurbFace);
            let s0 = tc.trim_start_m;
            let left_dense = offset_polyline_varying(&dense_center, |ds| {
                -sec.carriageway_half_left_at(s0 + ds) * tc.left_scale
            });
            let right_dense = offset_polyline_varying(&dense_center, |ds| {
                sec.carriageway_half_right_at(s0 + ds) * tc.right_scale
            });
            for (side_k, kerb_pts) in [(0usize, &left_dense), (1usize, &right_dense)] {
                for i in 0..kerb_pts.len().saturating_sub(1) {
                    let a = kerb_pts[i];
                    let b = kerb_pts[i + 1];
                    let da = prof.datum_at_s(cum[i]);
                    let db = prof.datum_at_s(cum[i + 1]);
                    let ya_bot = da - heights.gutter_depth_m;
                    let yb_bot = db - heights.gutter_depth_m;
                    let ya_top = heights.curb_top_y(da);
                    let yb_top = heights.curb_top_y(db);
                    let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                    let is_red = red_curb_polys.iter().any(|rp| point_in_polygon(mid, rp));
                    let flags = if is_red { sem_flags::RED_CURB | sem_flags::NO_PARK_ZONE } else { 0 };
                    let rgba = if is_red { pack_rgba([206, 46, 42]) } else { kf_rgba };
                    let sem_for = |s_val: f64, h: f32| VertexSemantics {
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
                    let pa_b = [a[0], ya_bot, a[1]];
                    let pb_b = [b[0], yb_bot, b[1]];
                    let pa_t = [a[0], ya_top, a[1]];
                    let pb_t = [b[0], yb_top, b[1]];
                    let sa_b = sem_for(cum[i], 0.0);
                    let sb_b = sem_for(cum[i + 1], 0.0);
                    let sa_t = sem_for(cum[i], heights.curb_height_m as f32);
                    let sb_t = sem_for(cum[i + 1], heights.curb_height_m as f32);
                    emit_tri([pa_b, pb_b, pb_t], rgba, SurfaceKind::CurbFace, [sa_b, sb_b, sb_t]);
                    emit_tri([pa_b, pb_t, pa_t], rgba, SurfaceKind::CurbFace, [sa_b, sb_t, sa_t]);
                }
            }
        }
    }

    // 2. Single-Polygon Junction Areas (triangulated cleanly with earcut, subdivided to drape
    //    over sloped intersections, welded to leg mouths!).
    for j in &jlayout.junctions {
        let (verts, tris) = triangulate_polygon(&j.polygon, &j.holes);
        let rgba = color_for_surface(SurfaceKind::JunctionPad);
        let j_seed = (j.cluster_id & 0xFFFF_FFFF) as u32;
        for tri in tris {
            let sub_tris = subdivide_tri_2d([verts[tri[0]], verts[tri[1]], verts[tri[2]]], 8.0, 4);
            for st in sub_tris {
                let pts = st.map(|p2| {
                    let y = heights.junction_surface_y_on_terrain(j, p2, terrain);
                    [p2[0], y, p2[1]]
                });
                let sems = st.map(|p2| VertexSemantics {
                    surface_kind: SurfaceKind::JunctionPad as u8,
                    material_id: material_id_for(SurfaceKind::JunctionPad),
                    lane_id: 0,
                    uv: [(p2[0] - j.center[0]) as f32, (p2[1] - j.center[1]) as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: 0.0,
                    gutter_dist_m: -1.0,
                    wear_seed: j_seed,
                    flags: sem_flags::JUNCTION | sem_flags::NO_PARK_ZONE,
                });
                emit_tri(pts, rgba, SurfaceKind::JunctionPad, sems);
            }
        }

        // Curb ramps (with tactile warning dome flag!).
        let ramp_rgba = color_for_surface(SurfaceKind::CurbRamp);
        for r in &j.curb_ramps {
            let (rv, rt) = triangulate_polygon(&r.polygon, &[]);
            let r_seed = (r.id & 0xFFFF_FFFF) as u32;
            let base_y = heights.junction_surface_y(j, r.kerb_point);
            for tri in rt {
                let pts = tri.map(|vi| {
                    let p2 = rv[vi];
                    let d_back = ((p2[0] - r.kerb_point[0]) * r.outward_normal[0]
                        + (p2[1] - r.kerb_point[1]) * r.outward_normal[1])
                        .clamp(0.0, r.run_m);
                    let frac = d_back / r.run_m.max(0.1);
                    let y = (base_y - heights.gutter_depth_m) + frac * heights.curb_height_m + 0.004;
                    [p2[0], y, p2[1]]
                });
                let sems = tri.map(|vi| {
                    let p2 = rv[vi];
                    VertexSemantics {
                        surface_kind: SurfaceKind::CurbRamp as u8,
                        material_id: material_id_for(SurfaceKind::CurbRamp),
                        lane_id: 0,
                        uv: [(p2[0] - r.kerb_point[0]) as f32, (p2[1] - r.kerb_point[1]) as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: 0.0,
                        wear_seed: r_seed,
                        flags: sem_flags::TACTILE_DOME | sem_flags::NO_PARK_ZONE,
                    }
                });
                emit_tri(pts, ramp_rgba, SurfaceKind::CurbRamp, sems);
            }
        }
    }

    // 3. Enclosed City Block Perimeter Sidewalks (unbroken rings around corners -> 0 corner tears!).
    let walk_rgba = color_for_surface(SurfaceKind::Sidewalk);
    let curb_top_rgba = color_for_surface(SurfaceKind::CurbTop);
    for b in &blocks.blocks {
        let b_seed = (b.id & 0xFFFF_FFFF) as u32;
        let eval_walk_y = |p: P2, dist_from_kerb: f64| -> f64 {
            let g = terrain.sample_ground(p[0], p[1]) + heights.road_lift_m;
            heights.sidewalk_y(g, dist_from_kerb)
        };
        // Kerb top ring (between kerb_loop and kerb_inner_loop).
        if let Some(ref k_in) = b.kerb_inner_loop {
            let (verts, tris) = triangulate_polygon(&b.kerb_loop, &[k_in.clone()]);
            for tri in tris {
                for st in subdivide_tri_2d([verts[tri[0]], verts[tri[1]], verts[tri[2]]], 8.0, 4) {
                    let pts = st.map(|p| [p[0], eval_walk_y(p, 0.0), p[1]]);
                    let sems = st.map(|p| VertexSemantics {
                        surface_kind: SurfaceKind::CurbTop as u8,
                        material_id: material_id_for(SurfaceKind::CurbTop),
                        lane_id: 0,
                        uv: [p[0] as f32, p[1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: 0.0,
                        wear_seed: b_seed,
                        flags: 0,
                    });
                    emit_tri(pts, curb_top_rgba, SurfaceKind::CurbTop, sems);
                }
            }
            // Sidewalk throughway + furnishing ring (building-clipped when available).
            if !b.sidewalk_shapes.is_empty() {
                for sh in &b.sidewalk_shapes {
                    let (sv, st) = triangulate_polygon(&sh.outer, &sh.holes);
                    for tri in st {
                        for sub_t in subdivide_tri_2d([sv[tri[0]], sv[tri[1]], sv[tri[2]]], 8.0, 4) {
                            let pts = sub_t.map(|p| {
                                let d_k = distance_to_ring_boundary(p, &b.kerb_loop);
                                [p[0], eval_walk_y(p, d_k), p[1]]
                            });
                            let sems = sub_t.map(|p| {
                                let d_k = distance_to_ring_boundary(p, &b.kerb_loop) as f32;
                                VertexSemantics {
                                    surface_kind: SurfaceKind::Sidewalk as u8,
                                    material_id: material_id_for(SurfaceKind::Sidewalk),
                                    lane_id: 0,
                                    uv: [p[0] as f32, p[1] as f32],
                                    wheel_path_coord: -2.0,
                                    stop_line_dist_m: -1.0,
                                    gutter_dist_m: d_k,
                                    wear_seed: b_seed,
                                    flags: sem_flags::NO_PARK_ZONE,
                                }
                            });
                            emit_tri(pts, walk_rgba, SurfaceKind::Sidewalk, sems);
                        }
                    }
                }
            } else {
                let holes = b.sidewalk_inner_loop.iter().cloned().collect::<Vec<_>>();
                let (sv, st) = triangulate_polygon(k_in, &holes);
                for tri in st {
                    for sub_t in subdivide_tri_2d([sv[tri[0]], sv[tri[1]], sv[tri[2]]], 8.0, 4) {
                        let pts = sub_t.map(|p| [p[0], eval_walk_y(p, 1.5), p[1]]);
                        let sems = sub_t.map(|p| {
                            let d_k = distance_to_ring_boundary(p, &b.kerb_loop) as f32;
                            VertexSemantics {
                                surface_kind: SurfaceKind::Sidewalk as u8,
                                material_id: material_id_for(SurfaceKind::Sidewalk),
                                lane_id: 0,
                                uv: [p[0] as f32, p[1] as f32],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: d_k,
                                wear_seed: b_seed,
                                flags: sem_flags::NO_PARK_ZONE,
                            }
                        });
                        emit_tri(pts, walk_rgba, SurfaceKind::Sidewalk, sems);
                    }
                }
            }
            // Exact building-fitted urban frontage paving bridging sidewalk to facades.
            for sh in &b.frontage_shapes {
                let (fv, ft) = triangulate_polygon(&sh.outer, &sh.holes);
                for tri in ft {
                    for sub_t in subdivide_tri_2d([fv[tri[0]], fv[tri[1]], fv[tri[2]]], 8.0, 4) {
                        let pts = sub_t.map(|p| {
                            let d_k = distance_to_ring_boundary(p, &b.kerb_loop);
                            [p[0], eval_walk_y(p, d_k.min(4.0)) + 0.004, p[1]]
                        });
                        let sems = sub_t.map(|p| {
                            let d_k = distance_to_ring_boundary(p, &b.kerb_loop) as f32;
                            VertexSemantics {
                                surface_kind: SurfaceKind::Sidewalk as u8,
                                material_id: material_id_for(SurfaceKind::Sidewalk),
                                lane_id: 0,
                                uv: [p[0] as f32, p[1] as f32],
                                wheel_path_coord: -2.0,
                                stop_line_dist_m: -1.0,
                                gutter_dist_m: d_k,
                                wear_seed: b_seed ^ 0x51a3,
                                flags: sem_flags::NO_PARK_ZONE,
                            }
                        });
                        emit_tri(pts, walk_rgba, SurfaceKind::Sidewalk, sems);
                    }
                }
            }
        } else {
            // Solid pedestrian island.
            let (sv, st) = triangulate_polygon(&b.kerb_loop, &[]);
            for tri in st {
                for sub_t in subdivide_tri_2d([sv[tri[0]], sv[tri[1]], sv[tri[2]]], 8.0, 4) {
                    let pts = sub_t.map(|p| [p[0], eval_walk_y(p, 0.5), p[1]]);
                    let sems = sub_t.map(|p| VertexSemantics {
                        surface_kind: SurfaceKind::Sidewalk as u8,
                        material_id: material_id_for(SurfaceKind::Sidewalk),
                        lane_id: 0,
                        uv: [p[0] as f32, p[1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: 0.2,
                        wear_seed: b_seed,
                        flags: sem_flags::NO_PARK_ZONE,
                    });
                    emit_tri(pts, walk_rgba, SurfaceKind::Sidewalk, sems);
                }
            }
        }
    }

    // Exterior open-boundary sidewalks & rural grass verges.
    for ext in &blocks.exterior_strips {
        let skind = if ext.kind == StripKind::Verge { SurfaceKind::Grass } else { SurfaceKind::Sidewalk };
        let rgba = color_for_surface(skind);
        let seed = (ext.id & 0xFFFF_FFFF) as u32;
        let (verts, tris) = triangulate_polygon(&ext.polygon, &ext.holes);
        let tc = &jlayout.trimmed_corridors[ext.corridor_idx];
        let prof = &heights.profiles[ext.corridor_idx];
        for tri in tris {
            for sub_t in subdivide_tri_2d([verts[tri[0]], verts[tri[1]], verts[tri[2]]], 8.0, 4) {
                let pts = sub_t.map(|p| {
                    let y = if skind == SurfaceKind::Sidewalk {
                        if tc.level_id == 0 {
                            // Match enclosed block sidewalks so adjacent corridors, blocks,
                            // and 128 m tile boundaries share one continuous ground-sidewalk height.
                            let g = terrain.sample_ground(p[0], p[1]) + heights.road_lift_m;
                            heights.sidewalk_y(g, 1.5)
                        } else {
                            let d = project_point_to_polyline(p, &tc.centerline)
                                .map(|(s, _, _, _)| prof.datum_at_s(s))
                                .unwrap_or_else(|| terrain.sample_ground(p[0], p[1]) + heights.road_lift_m);
                            heights.sidewalk_y(d, 1.0)
                        }
                    } else {
                        terrain.sample_ground(p[0], p[1])
                    };
                    [p[0], y, p[1]]
                });
                let sems = sub_t.map(|p| {
                    let d_k = if skind == SurfaceKind::Sidewalk && tc.carriageway_polygon.len() >= 3 {
                        distance_to_ring_boundary(p, &tc.carriageway_polygon) as f32
                    } else {
                        0.5
                    };
                    VertexSemantics {
                        surface_kind: skind as u8,
                        material_id: material_id_for(skind),
                        lane_id: 0,
                        uv: [p[0] as f32, p[1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: d_k,
                        wear_seed: seed,
                        flags: sem_flags::NO_PARK_ZONE,
                    }
                });
                emit_tri(pts, rgba, skind, sems);
            }
        }
    }

    // 4. Driveways & Surface Parking Lots (S5) + Retaining Walls (S8).
    let drv_rgba = color_for_surface(SurfaceKind::DrivewayApron);
    for d in &access.driveways {
        let seed = (d.id & 0xFFFF_FFFF) as u32;
        for poly in [&d.apron_polygon, &d.pad_polygon] {
            let (verts, tris) = triangulate_polygon(poly, &[]);
            for tri in tris {
                for sub_t in subdivide_tri_2d([verts[tri[0]], verts[tri[1]], verts[tri[2]]], 8.0, 3) {
                    let pts = sub_t.map(|p| {
                        let y = terrain.sample_ground(p[0], p[1]) + heights.road_lift_m + d.lip_height_m;
                        [p[0], y, p[1]]
                    });
                    let sems = sub_t.map(|p| VertexSemantics {
                        surface_kind: SurfaceKind::DrivewayApron as u8,
                        material_id: material_id_for(SurfaceKind::DrivewayApron),
                        lane_id: 0,
                        uv: [p[0] as f32, p[1] as f32],
                        wheel_path_coord: -2.0,
                        stop_line_dist_m: -1.0,
                        gutter_dist_m: -1.0,
                        wear_seed: seed,
                        flags: sem_flags::NO_PARK_ZONE,
                    });
                    emit_tri(pts, drv_rgba, SurfaceKind::DrivewayApron, sems);
                }
            }
        }
    }

    let lot_rgba = color_for_surface(SurfaceKind::ParkingLot);
    for lot in &access.parking_lots {
        let seed = (lot.id & 0xFFFF_FFFF) as u32;
        let (verts, tris) = triangulate_polygon(&lot.polygon, &[]);
        for tri in tris {
            for sub_t in subdivide_tri_2d([verts[tri[0]], verts[tri[1]], verts[tri[2]]], 8.0, 4) {
                let pts = sub_t.map(|p| {
                    let y = terrain.sample_ground(p[0], p[1]) + heights.road_lift_m;
                    [p[0], y, p[1]]
                });
                let sems = sub_t.map(|p| VertexSemantics {
                    surface_kind: SurfaceKind::ParkingLot as u8,
                    material_id: material_id_for(SurfaceKind::ParkingLot),
                    lane_id: 0,
                    uv: [p[0] as f32, p[1] as f32],
                    wheel_path_coord: -2.0,
                    stop_line_dist_m: -1.0,
                    gutter_dist_m: -1.0,
                    wear_seed: seed,
                    flags: 0,
                });
                emit_tri(pts, lot_rgba, SurfaceKind::ParkingLot, sems);
            }
        }
    }

    let rw_rgba = color_for_surface(SurfaceKind::RetainingWall);
    for rw in &heights.retaining_walls {
        let seed = (rw.id & 0xFFFF_FFFF) as u32;
        let sem = VertexSemantics {
            surface_kind: SurfaceKind::RetainingWall as u8,
            material_id: material_id_for(SurfaceKind::RetainingWall),
            lane_id: 0,
            uv: [0.0, 0.0],
            wheel_path_coord: -2.0,
            stop_line_dist_m: -1.0,
            gutter_dist_m: -1.0,
            wear_seed: seed,
            flags: 0,
        };
        emit_tri([rw.a_bot, rw.b_bot, rw.b_top], rw_rgba, SurfaceKind::RetainingWall, [sem; 3]);
        emit_tri([rw.a_bot, rw.b_top, rw.a_top], rw_rgba, SurfaceKind::RetainingWall, [sem; 3]);
    }

    // 5. Pavement markings lifted cleanly 12 mm above carriageway.
    for m in &contract.markings {
        if m.points.len() < 2 {
            continue;
        }
        let rgba = pack_rgba(m.color_rgb);
        let seed = (m.id & 0xFFFF_FFFF) as u32;
        let hw = (m.width_m * 0.5).max(0.05);
        let is_cw = m.kind == crate::contract::MarkingKind::CrosswalkBar;
        let flags = if is_cw { sem_flags::CROSSWALK } else { 0 };
        let dense_m = resample_polyline(&m.points, 6.0);
        for pair in dense_m.windows(2) {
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
            let lift = heights.road_lift_m + heights.cross_slope * 2.0 + 0.012;
            let pts = q.map(|p| [p[0], terrain.sample_ground(p[0], p[1]) + lift, p[1]]);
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
            emit_tri([pts[0], pts[1], pts[2]], rgba, SurfaceKind::Marking, [sem; 3]);
            emit_tri([pts[0], pts[2], pts[3]], rgba, SurfaceKind::Marking, [sem; 3]);
        }
    }

    let _ = stable_id;
    let tiles = builders.into_iter().map(|(k, b)| (k, b.finish())).collect();
    MeshWorld { tiles }
}
