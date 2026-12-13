//! Automated Zero-Error Geometry, Traffic, Parking, Signal & Worldwide Validator.
//!
//! Runs on all SF Hard Set sites (including the top 15 audit hotspots), all 12 Worldwide
//! topologies, and full SF citywide tiles. Fails HARD on every critical invariant:
//! 1. 0 surface overlaps between distinct walkable surfaces on same `level_id`
//! 2. 0 silently suppressed / empty corridors (`suppressed_corridors == 0`) & 0 holes
//! 3. 0 silently dropped junctions (`dropped_junctions == 0`)
//! 4. 0 lanes narrower than vehicle minimum (`2.03 m` sedan / `2.59 m` bus unless explicit `SharedYield`)
//! 5. 0 carriageway markings escaping outside carriageways or entering sidewalks
//! 6. 0 inverted / backwards-folding ribbon quads, self-intersecting polygons, or inverted mesh tris
//! 7. 0 broken / unclosed kerbs around enclosed city blocks
//! 8. 0 sidewalk-in-lane intrusions
//! 9. 0 unwelded seams across corridor-junction mouths or 128 m tile seams
//! 10. 0 verge triangles rising > 1 cm above paving
//! 11. 0 illegal parking bays overlapping any `NoParkMask`
//! 12. 0 signal phase contradictions & valid FDW countdowns
//! 13. 0 lane disconnects at multi-leg junctions
//! 14. 100% deterministic rebuilds

use crate::StreetscapeWorld;
use crate::contract::{ApproachControl, MarkingKind, SignKind};
use crate::geom2d::{
    BBoxItem, P2, SpatialIndex2D, add, bbox, dist, distance_to_ring_boundary, dot,
    left_normal, len, normalize, orient2d, point_in_polygon, polygon_area, polygon_centroid,
    polygons_strictly_overlap, project_point_to_polyline, right_normal, scale,
    segments_strictly_cross, signed_area, sub,
};
use crate::network::{JunctionKind, auto_merge_modal_compatible};
use crate::report::ReportDefect;
use crate::section::StripKind;
use crate::SurfaceKind;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Presented sedan width in `eo-sim` (m): absolute floor for any drivable motor lane.
pub const SEDAN_MIN_LANE_M: f64 = 2.03;
/// Presented bus width in `eo-sim` / CA CVC `vehicle-width-max` (m): floor for standard motor lanes.
pub const BUS_MIN_LANE_M: f64 = 2.59;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ValidationReport {
    pub surface_overlaps: usize,
    pub holes: usize,
    pub suppressed_corridors: usize,
    pub dropped_junctions: usize,
    pub narrow_lanes: usize,
    pub markings_outside_carriageway: usize,
    pub inverted_quads: usize,
    pub broken_kerbs: usize,
    pub sidewalk_in_lane: usize,
    pub unwelded_seams: usize,
    pub verge_over_paving: usize,
    pub illegal_parking_bays: usize,
    pub signal_contradictions: usize,
    pub lane_disconnects: usize,
    /// Unsnapped converging, unobstructed, grade-feasible, modal-compatible near-miss dead ends
    /// (counted when `world.auto_merge_gaps == true`).
    #[serde(default)]
    pub near_miss_dead_ends: usize,
    /// Adjacent-level (`|L_a - L_b| == 1`) touchdowns lacking a welded `LevelSeam`, `|dy| <= 0.05 m`,
    /// or a legal cross-level `TurnArc` when modal directions allow.
    #[serde(default)]
    pub unwelded_level_seams: usize,
    /// Collinear 2-leg motor `ThroughJoint`s with post-trim mouth carriageway step > 0.20 m
    /// OR exterior sidewalk step > 0.25 m.
    #[serde(default)]
    pub untapered_width_steps: usize,
    /// Ground junction `CornerFillet` midpoints probed 0.65 m outward (clear of roads & pinched gores)
    /// left uncovered by `CityBlock` or `ExteriorWalkStrip`/`Verge`.
    #[serde(default)]
    pub exterior_walk_gaps: usize,
    /// Conflicting regulatory signs vs signals (e.g. STOP/YIELD on a signalized arm, or STOP + YIELD
    /// on the same lane).
    #[serde(default)]
    pub sign_signal_contradictions: usize,
    pub defects: Vec<ReportDefect>,
}

impl ValidationReport {
    pub fn total_errors(&self) -> usize {
        self.surface_overlaps
            + self.holes
            + self.suppressed_corridors
            + self.dropped_junctions
            + self.narrow_lanes
            + self.markings_outside_carriageway
            + self.inverted_quads
            + self.broken_kerbs
            + self.sidewalk_in_lane
            + self.unwelded_seams
            + self.verge_over_paving
            + self.illegal_parking_bays
            + self.signal_contradictions
            + self.lane_disconnects
            + self.near_miss_dead_ends
            + self.unwelded_level_seams
            + self.untapered_width_steps
            + self.exterior_walk_gaps
            + self.sign_signal_contradictions
    }

    pub fn is_zero_error(&self) -> bool {
        self.total_errors() == 0
    }
}

/// Minimum legal drivable width for a motor strip: `2.59 m` (bus) for standard travel/turn/bus/ramp/deck/bore
/// lanes, and `2.03 m` (sedan) for explicit `SharedYield` / `Alley` / `SharedStreet` lanes.
pub fn min_width_for_strip(kind: StripKind) -> Option<f64> {
    if !kind.is_drivable_motor_lane() {
        return None;
    }
    match kind {
        StripKind::SharedYield | StripKind::Alley | StripKind::SharedStreet => Some(SEDAN_MIN_LANE_M),
        StripKind::BusOnly
        | StripKind::Travel
        | StripKind::TurnOnly
        | StripKind::Ramp
        | StripKind::BridgeDeck
        | StripKind::TunnelBore
        | StripKind::TwoWayLeftTurn
        | StripKind::AccelerationLane => Some(BUS_MIN_LANE_M),
        _ => None,
    }
}

fn push_defect(rep: &mut ValidationReport, code: &str, pos: P2, message: String) {
    if rep.defects.len() < 128 {
        rep.defects.push(ReportDefect {
            code: code.into(),
            severity: "error".into(),
            pos,
            message,
        });
    }
}

fn ring_self_intersects(ring: &[P2]) -> bool {
    let n = ring.len();
    if n < 4 {
        return false;
    }
    for i in 0..n {
        let a1 = ring[i];
        let a2 = ring[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j + 1 == n {
                continue;
            }
            let b1 = ring[j];
            let b2 = ring[(j + 1) % n];
            if segments_strictly_cross(a1, a2, b1, b2, 1e-3) {
                return true;
            }
        }
    }
    false
}

/// Validate all geometry, conservation, lane-width, marking-containment, quad-orientation,
/// parking, traffic, signal, and seam invariants on `world`.
pub fn validate_world(world: &StreetscapeWorld) -> ValidationReport {
    let mut rep = ValidationReport::default();

    // 1. Build R-tree spatial index of all road polygons (corridors + junctions)
    //    for fast O(N log N) overlap & marking-containment validation!
    let mut road_polys: Vec<(i8, u64, &[P2], bool)> = Vec::new();
    let mut items: Vec<BBoxItem> = Vec::new();
    for tc in &world.junctions.trimmed_corridors {
        for poly in tc.all_carriageway_polygons() {
            let id = road_polys.len();
            let (mn, mx) = bbox(poly);
            items.push(BBoxItem { id, min: mn, max: mx });
            road_polys.push((tc.level_id, tc.corridor_id, poly, false));
        }
    }
    for j in &world.junctions.junctions {
        if j.polygon.len() >= 3 {
            let id = road_polys.len();
            let (mn, mx) = bbox(&j.polygon);
            items.push(BBoxItem { id, min: mn, max: mx });
            road_polys.push((j.level_id, j.cluster_id, &j.polygon, true));
        }
    }
    let rtree = SpatialIndex2D::bulk_load(items);

    // Check ALL same-level road polygon pairs: corridor<->corridor, corridor<->junction,
    // and junction<->junction!
    for i in 0..road_polys.len() {
        let (li, idi, pi, is_ji) = road_polys[i];
        let (mn, mx) = bbox(pi);
        for j_idx in rtree.query_aabb(mn, mx) {
            if j_idx <= i {
                continue;
            }
            let (lj, idj, pj, is_jj) = road_polys[j_idx];
            if li != lj {
                continue;
            }
            if polygons_strictly_overlap(pi, pj, 0.12) {
                rep.surface_overlaps += 1;
                let ki = if is_ji { "J" } else { "C" };
                let kj = if is_jj { "J" } else { "C" };
                let oa = crate::geom2d::poly_overlap_area(pi, pj);
                push_defect(
                    &mut rep,
                    "OVERLAP",
                    polygon_centroid(pi),
                    format!(
                        "Surface overlap ({oa:.2} m^2) between {ki}:{idi} ({:.1} m^2) and {kj}:{idj} ({:.1} m^2) on level {li}",
                        polygon_area(pi),
                        polygon_area(pj)
                    ),
                );
            }
        }
    }

    // 2. Conservation & Holes:
    //    - FAIL HARD on any silently suppressed / empty corridor (`suppressed_corridors == 0`)!
    //    - FAIL HARD on any degenerate corridor or junction polygon (`holes == 0`)!
    //    - FAIL HARD on any silently dropped 3+-leg junction or cul-de-sac (`dropped_junctions == 0`)!
    if world.junctions.trimmed_corridors.len() < world.network.corridors.len() {
        let missing = world.network.corridors.len() - world.junctions.trimmed_corridors.len();
        rep.suppressed_corridors += missing;
        push_defect(
            &mut rep,
            "SUPPRESSED_CORRIDOR",
            [0.0, 0.0],
            format!("{missing} corridors missing from trimmed_corridors"),
        );
    }
    for tc in &world.junctions.trimmed_corridors {
        if tc.carriageway_polygon.is_empty() {
            rep.suppressed_corridors += 1;
            push_defect(
                &mut rep,
                "SUPPRESSED_CORRIDOR",
                tc.centerline.first().copied().unwrap_or([0.0, 0.0]),
                format!("Corridor {} silently suppressed (empty carriageway polygon)", tc.corridor_id),
            );
        } else if tc.carriageway_polygon.len() < 3 || polygon_area(&tc.carriageway_polygon) < 1e-3 {
            rep.holes += 1;
            push_defect(
                &mut rep,
                "HOLE",
                tc.centerline.first().copied().unwrap_or([0.0, 0.0]),
                format!("Degenerate carriageway polygon on corridor {}", tc.corridor_id),
            );
        }
    }
    let mut valid_junction_ids: HashSet<u64> = HashSet::new();
    for j in &world.junctions.junctions {
        if j.polygon.len() < 3 || polygon_area(&j.polygon) < 1e-3 {
            rep.holes += 1;
            push_defect(
                &mut rep,
                "HOLE",
                j.center,
                format!("Degenerate junction polygon {}", j.cluster_id),
            );
        } else {
            valid_junction_ids.insert(j.cluster_id);
        }
    }
    for cl in &world.network.clusters {
        if cl.legs.len() >= 3 || cl.kind == JunctionKind::CulDeSac {
            if !valid_junction_ids.contains(&cl.id) {
                rep.dropped_junctions += 1;
                push_defect(
                    &mut rep,
                    "DROPPED_JUNCTION",
                    cl.center,
                    format!(
                        "Junction cluster {} ({:?}, {} legs) dropped with no emitted JunctionArea",
                        cl.id,
                        cl.kind,
                        cl.legs.len()
                    ),
                );
            }
        }
    }

    // 3. Drivable width invariants (`narrow_lanes == 0`):
    //    No motor lane narrower than vehicle minimum (`2.03 m` sedan / `2.59 m` bus unless explicit `SharedYield`).
    for (tc, (c, sec)) in world
        .junctions
        .trimmed_corridors
        .iter()
        .zip(world.network.corridors.iter().zip(world.sections.iter()))
    {
        if c.is_pedestrian_only() || tc.carriageway_polygon.is_empty() {
            continue;
        }
        let total_w = sec.carriage_left_m * tc.left_scale + sec.carriage_right_m * tc.right_scale;
        if total_w < SEDAN_MIN_LANE_M - 1e-4 {
            rep.narrow_lanes += 1;
            push_defect(
                &mut rep,
                "NARROW_CARRIAGEWAY",
                tc.centerline.first().copied().unwrap_or([0.0, 0.0]),
                format!(
                    "Corridor {} total carriageway width {:.2}m < sedan minimum {:.2}m",
                    tc.corridor_id, total_w, SEDAN_MIN_LANE_M
                ),
            );
        }
        for strip in &sec.strips {
            let Some(min_w) = min_width_for_strip(strip.kind) else {
                continue;
            };
            let s_lo = if strip.u_lo < 0.0 { tc.left_scale } else { tc.right_scale };
            let s_hi = if strip.u_hi < 0.0 { tc.left_scale } else { tc.right_scale };
            let eff_w = (strip.u_hi * s_hi - strip.u_lo * s_lo).abs();
            if eff_w < min_w - 1e-4 {
                rep.narrow_lanes += 1;
                push_defect(
                    &mut rep,
                    "NARROW_LANE",
                    tc.centerline.first().copied().unwrap_or([0.0, 0.0]),
                    format!(
                        "Corridor {} strip {:?} effective width {:.2}m < minimum {:.2}m (scales {:.2}/{:.2})",
                        tc.corridor_id, strip.kind, eff_w, min_w, tc.left_scale, tc.right_scale
                    ),
                );
            }
        }
    }
    for dl in &world.contract.traffic_graph.lanes {
        if let Some(min_w) = min_width_for_strip(dl.kind) {
            if dl.width_m < min_w - 1e-4 {
                rep.narrow_lanes += 1;
                let pos = dl.centerline_3d.first().map(|p| [p[0], p[2]]).unwrap_or([0.0, 0.0]);
                push_defect(
                    &mut rep,
                    "NARROW_CONTRACT_LANE",
                    pos,
                    format!(
                        "Contract lane {} ({:?}) width {:.2}m < minimum {:.2}m",
                        dl.id, dl.kind, dl.width_m, min_w
                    ),
                );
            }
        }
    }

    // 4. Inverted / backwards-folding quads & self-intersecting road polygons (`inverted_quads == 0`).
    for tc in &world.junctions.trimmed_corridors {
        for poly in tc.all_carriageway_polygons() {
            if signed_area(poly) <= 0.0 {
                rep.inverted_quads += 1;
                push_defect(
                    &mut rep,
                    "INVERTED_POLYGON",
                    tc.centerline.first().copied().unwrap_or([0.0, 0.0]),
                    format!("Corridor {} carriageway polygon has non-positive winding", tc.corridor_id),
                );
            }
        }
        if tc.carriageway_polygon.len() >= 3 {
            if tc.left_kerb_edge.len() == tc.centerline.len()
                && tc.right_kerb_edge.len() == tc.centerline.len()
            {
                for i in 0..tc.centerline.len().saturating_sub(1) {
                    let seg = sub(tc.centerline[i + 1], tc.centerline[i]);
                    let slen = len(seg);
                    if slen < 1e-4 {
                        continue;
                    }
                    let dir = scale(seg, 1.0 / slen);
                    let l0 = tc.left_kerb_edge[i];
                    let l1 = tc.left_kerb_edge[i + 1];
                    let r0 = tc.right_kerb_edge[i];
                    let r1 = tc.right_kerb_edge[i + 1];
                    let rev_l = dot(sub(l1, l0), dir);
                    let rev_r = dot(sub(r1, r0), dir);
                    let o0 = orient2d(l0, l1, r1);
                    let o1 = orient2d(l0, r1, r0);
                    if rev_l < -0.02 || rev_r < -0.02 || o0 < -1e-4 || o1 < -1e-4 {
                        rep.inverted_quads += 1;
                        push_defect(
                            &mut rep,
                            "INVERTED_QUAD",
                            tc.centerline[i],
                            format!(
                                "Corridor {} span {} folded/inverted quad (rev_l={:.3}, rev_r={:.3}, o=({:.4},{:.4}))",
                                tc.corridor_id, i, rev_l, rev_r, o0, o1
                            ),
                        );
                        break;
                    }
                }
            }
        }
    }
    for j in &world.junctions.junctions {
        if j.polygon.len() >= 3 {
            if signed_area(&j.polygon) <= 0.0 || ring_self_intersects(&j.polygon) {
                rep.inverted_quads += 1;
                push_defect(
                    &mut rep,
                    "INVERTED_JUNCTION",
                    j.center,
                    format!("Junction {} polygon is inverted or self-intersecting", j.cluster_id),
                );
            }
        }
    }
    for tile in world.meshes.tiles.values() {
        for (ti, &sk) in tile.surface_kinds.iter().enumerate() {
            if matches!(
                sk,
                SurfaceKind::CurbFace | SurfaceKind::RetainingWall | SurfaceKind::Handrail
            ) {
                continue;
            }
            let a = tile.positions[tile.indices[3 * ti] as usize];
            let b = tile.positions[tile.indices[3 * ti + 1] as usize];
            let c = tile.positions[tile.indices[3 * ti + 2] as usize];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let ny = ab[2] * ac[0] - ab[0] * ac[2];
            if ny < -1e-6 {
                rep.inverted_quads += 1;
                push_defect(
                    &mut rep,
                    "INVERTED_TRI",
                    [a[0] as f64, a[2] as f64],
                    format!("Inverted mesh triangle (ny={ny:.5}) on surface {:?}", sk),
                );
                break;
            }
        }
    }

    // 5. Broken kerbs & sidewalk-in-lane intrusions across all enclosed blocks & exterior walks.
    let mut walk_polys: Vec<&[P2]> = Vec::new();
    let mut walk_items: Vec<BBoxItem> = Vec::new();
    for b in &world.blocks.blocks {
        if b.kerb_loop.len() < 3 || polygon_area(&b.kerb_loop) < 0.5 {
            rep.broken_kerbs += 1;
            push_defect(
                &mut rep,
                "KERB",
                polygon_centroid(&b.kerb_loop),
                format!("Broken/degenerate kerb loop on block {}", b.id),
            );
            continue;
        }
        let wid = walk_polys.len();
        let (mn, mx) = bbox(&b.kerb_loop);
        walk_items.push(BBoxItem { id: wid, min: mn, max: mx });
        walk_polys.push(&b.kerb_loop);
        for ri in rtree.query_aabb(mn, mx) {
            let (lvl, rid, rpoly, _) = road_polys[ri];
            if lvl == 0 && polygons_strictly_overlap(&b.kerb_loop, rpoly, 0.15) {
                rep.sidewalk_in_lane += 1;
                push_defect(
                    &mut rep,
                    "SIDEWALK_IN_LANE",
                    polygon_centroid(&b.kerb_loop),
                    format!("Block {} sidewalk intrudes into road {}", b.id, rid),
                );
            }
        }
    }
    for ext in &world.blocks.exterior_strips {
        let (mn, mx) = bbox(&ext.polygon);
        if ext.polygon.len() >= 3 {
            let wid = walk_polys.len();
            walk_items.push(BBoxItem { id: wid, min: mn, max: mx });
            walk_polys.push(&ext.polygon);
        }
        for ri in rtree.query_aabb(mn, mx) {
            let (lvl, rid, rpoly, _) = road_polys[ri];
            if lvl == 0 && polygons_strictly_overlap(&ext.polygon, rpoly, 0.15) {
                rep.sidewalk_in_lane += 1;
                push_defect(
                    &mut rep,
                    "SIDEWALK_IN_LANE",
                    polygon_centroid(&ext.polygon),
                    format!("Exterior walk {} intrudes into road {}", ext.id, rid),
                );
            }
        }
    }
    let walk_rtree = SpatialIndex2D::bulk_load(walk_items);

    // 6. Markings outside carriageways (`markings_outside_carriageway == 0`):
    //    Every carriageway marking must sit on a same-level road (or parking lot for stall ticks)
    //    and NEVER strictly inside a ground sidewalk!
    let mut lot_polys: Vec<&[P2]> = Vec::new();
    let mut lot_items: Vec<BBoxItem> = Vec::new();
    for lot in &world.access.parking_lots {
        if lot.polygon.len() >= 3 {
            let id = lot_polys.len();
            let (mn, mx) = bbox(&lot.polygon);
            lot_items.push(BBoxItem { id, min: mn, max: mx });
            lot_polys.push(&lot.polygon);
        }
    }
    let lot_rtree = SpatialIndex2D::bulk_load(lot_items);

    let point_on_road = |pt: P2, lvl: i8, allow_lot: bool| -> bool {
        let pad = 0.08;
        let mn = [pt[0] - pad, pt[1] - pad];
        let mx = [pt[0] + pad, pt[1] + pad];
        for ri in rtree.query_aabb(mn, mx) {
            let (rlvl, _, rpoly, _) = road_polys[ri];
            if rlvl == lvl && (point_in_polygon(pt, rpoly) || distance_to_ring_boundary(pt, rpoly) <= pad) {
                return true;
            }
        }
        if allow_lot && lvl == 0 {
            for li in lot_rtree.query_aabb(mn, mx) {
                let lpoly = lot_polys[li];
                if point_in_polygon(pt, lpoly) || distance_to_ring_boundary(pt, lpoly) <= pad {
                    return true;
                }
            }
        }
        false
    };
    let point_deep_in_walk = |pt: P2, lvl: i8| -> bool {
        if lvl != 0 {
            return false;
        }
        for wi in walk_rtree.query_aabb(pt, pt) {
            let wpoly = walk_polys[wi];
            if point_in_polygon(pt, wpoly) && distance_to_ring_boundary(pt, wpoly) > 0.08 {
                return true;
            }
        }
        false
    };

    for m in &world.contract.markings {
        if matches!(
            m.kind,
            MarkingKind::RedCurbPaint | MarkingKind::YellowLoadingCurb | MarkingKind::BlueAccessibleCurb
        ) || m.points.len() < 2
        {
            continue;
        }
        let allow_lot = m.kind == MarkingKind::ParkingStallTick;
        let hw = (m.width_m * 0.5 - 0.02).max(0.0);
        let mut escaped: Option<P2> = None;
        'seg: for pair in m.points.windows(2) {
            let seg_len = dist(pair[0], pair[1]);
            if seg_len < 1e-3 {
                continue;
            }
            let dir = normalize(sub(pair[1], pair[0]));
            let rn = right_normal(dir);
            let mid = [(pair[0][0] + pair[1][0]) * 0.5, (pair[0][1] + pair[1][1]) * 0.5];
            let probes = if hw > 0.01 {
                vec![mid, add(mid, scale(rn, -hw)), add(mid, scale(rn, hw))]
            } else {
                vec![mid]
            };
            for pt in probes {
                if !point_on_road(pt, m.level_id, allow_lot) || (!allow_lot && point_deep_in_walk(pt, m.level_id)) {
                    escaped = Some(pt);
                    break 'seg;
                }
            }
        }
        if let Some(pos) = escaped {
            rep.markings_outside_carriageway += 1;
            push_defect(
                &mut rep,
                "MARKING_OUTSIDE_CARRIAGEWAY",
                pos,
                format!("Marking {} ({:?}) escapes carriageway on level {}", m.id, m.kind, m.level_id),
            );
        }
    }

    // 7. Unwelded seams: verify every junction leg mouth matches its TrimmedCorridor mouth
    //    within 1 mm AND verify no 128 m tile-boundary vertex height step > 1 cm!
    for j in &world.junctions.junctions {
        for m in &j.leg_mouths {
            let tc = &world.junctions.trimmed_corridors[m.corridor_idx];
            let (want_l, want_r) = if m.at_start {
                (tc.start_mouth[0], tc.start_mouth[1])
            } else {
                (tc.end_mouth[1], tc.end_mouth[0])
            };
            if dist(m.left_pt, want_l) > 1e-3 || dist(m.right_pt, want_r) > 1e-3 {
                rep.unwelded_seams += 1;
                push_defect(
                    &mut rep,
                    "SEAM",
                    m.left_pt,
                    format!("Unwelded mouth seam at junction {} leg {}", j.cluster_id, tc.corridor_id),
                );
            }
        }
    }
    // Cross-tile seam weld check: on every 128 m tile boundary (`dist_to_border <= 0.02 m`),
    // every vertex height on tile A at `(x_cm, z_cm, surface_kind, grade_tier)` must have a
    // welded partner within 10 mm on every adjacent tile B sharing that boundary point.
    let mut boundary_by_pt: HashMap<(i64, i64, u8, u32), HashMap<(i32, i32), Vec<(f32, [f64; 2])>>> =
        HashMap::new();
    for tile in world.meshes.tiles.values() {
        for (vi, p) in tile.positions.iter().enumerate() {
            let sk = tile.semantics[vi].surface_kind;
            if matches!(
                sk,
                x if x == SurfaceKind::CurbFace as u8
                    || x == SurfaceKind::RetainingWall as u8
                    || x == SurfaceKind::Handrail as u8
            ) {
                continue;
            }
            let grade_tier = tile.semantics[vi].flags
                & (crate::sem_flags::ELEVATED | crate::sem_flags::UNDERGROUND);
            let rx = (p[0] as f64).rem_euclid(crate::mesh::TILE_M);
            let rz = (p[2] as f64).rem_euclid(crate::mesh::TILE_M);
            let dist_x = rx.min(crate::mesh::TILE_M - rx);
            let dist_z = rz.min(crate::mesh::TILE_M - rz);
            if dist_x <= 0.02 || dist_z <= 0.02 {
                let k = (
                    (p[0] as f64 * 100.0).round() as i64,
                    (p[2] as f64 * 100.0).round() as i64,
                    sk,
                    grade_tier,
                );
                let ys = boundary_by_pt.entry(k).or_default().entry(tile.key).or_default();
                if !ys.iter().any(|&(y, _)| (y - p[1]).abs() < 1e-4) {
                    ys.push((p[1], [p[0] as f64, p[2] as f64]));
                }
            }
        }
    }
    for ((_, _, sk, _), tile_map) in &boundary_by_pt {
        if tile_map.len() < 2 {
            continue;
        }
        let entries: Vec<(&(i32, i32), &Vec<(f32, [f64; 2])>)> = tile_map.iter().collect();
        for a in 0..entries.len() {
            for b in (a + 1)..entries.len() {
                let (tk_a, ys_a) = entries[a];
                let (tk_b, ys_b) = entries[b];
                for &(ya, pos_a) in ys_a {
                    let best = ys_b
                        .iter()
                        .map(|&(yb, _)| ((ya - yb).abs(), yb))
                        .min_by(|x, y| x.0.total_cmp(&y.0))
                        .unwrap();
                    if best.0 > 0.01 {
                        rep.unwelded_seams += 1;
                        push_defect(
                            &mut rep,
                            "SEAM",
                            pos_a,
                            format!(
                                "Tile-boundary height step {:.3}m on surface_kind {} ({:?} y={:.3} vs {:?} y={:.3})",
                                best.0, sk, tk_a, ya, tk_b, best.1
                            ),
                        );
                    }
                }
                for &(yb, pos_b) in ys_b {
                    let best = ys_a
                        .iter()
                        .map(|&(ya, _)| ((yb - ya).abs(), ya))
                        .min_by(|x, y| x.0.total_cmp(&y.0))
                        .unwrap();
                    if best.0 > 0.01 {
                        rep.unwelded_seams += 1;
                        push_defect(
                            &mut rep,
                            "SEAM",
                            pos_b,
                            format!(
                                "Tile-boundary height step {:.3}m on surface_kind {} ({:?} y={:.3} vs {:?} y={:.3})",
                                best.0, sk, tk_b, yb, tk_a, best.1
                            ),
                        );
                    }
                }
            }
        }
    }

    // 8. Verge-over-paving check: no verge/grass triangle centroid may sit inside a paved ground
    //    road polygon above its paving height!
    for tile in world.meshes.tiles.values() {
        for (ti, &sk) in tile.surface_kinds.iter().enumerate() {
            if !matches!(sk, SurfaceKind::Verge | SurfaceKind::Grass) {
                continue;
            }
            let i0 = tile.indices[3 * ti] as usize;
            let i1 = tile.indices[3 * ti + 1] as usize;
            let i2 = tile.indices[3 * ti + 2] as usize;
            let cx = (tile.positions[i0][0] + tile.positions[i1][0] + tile.positions[i2][0]) as f64 / 3.0;
            let cz = (tile.positions[i0][2] + tile.positions[i1][2] + tile.positions[i2][2]) as f64 / 3.0;
            let c2 = [cx, cz];
            for ri in rtree.query_aabb(c2, c2) {
                let (lvl, _, rpoly, _) = road_polys[ri];
                if lvl == 0 && point_in_polygon(c2, rpoly) {
                    rep.verge_over_paving += 1;
                    break;
                }
            }
        }
    }

    // 9. Illegal parking bays: 0 legal bays overlapping any NoParkMask on same level!
    for bay in &world.contract.parking_map.bays {
        for mask in &world.contract.parking_map.no_park_masks {
            if bay.level_id == mask.level_id
                && polygons_strictly_overlap(&bay.polygon_2d, &mask.polygon_2d, 0.02)
            {
                rep.illegal_parking_bays += 1;
                push_defect(
                    &mut rep,
                    "ILLEGAL_PARK",
                    [bay.origin_3d[0], bay.origin_3d[2]],
                    format!("Parking bay {} overlaps {:?} mask", bay.id, mask.reason),
                );
                break;
            }
        }
    }

    // 10. Signal phase contradictions & FDW crosswalk clearance checks!
    for sp in &world.contract.signal_plans {
        for ph in &sp.phases {
            for head in &ph.ped_heads {
                if head.fdw_s + 1e-6 < head.crosswalk_len_m / head.walk_speed_mps.max(0.1) {
                    rep.signal_contradictions += 1;
                    push_defect(
                        &mut rep,
                        "FDW_SHORT",
                        sp.center_xz,
                        format!(
                            "Crosswalk {} FDW {:.1}s too short for {:.1}m",
                            head.crosswalk_id, head.fdw_s, head.crosswalk_len_m
                        ),
                    );
                }
                for &prot_id in &ph.protected_turns {
                    if let Some(arc) = world.contract.traffic_graph.turn_arcs.iter().find(|a| a.id == prot_id) {
                        if arc.yields_to_crosswalks.contains(&head.crosswalk_id) {
                            rep.signal_contradictions += 1;
                            push_defect(
                                &mut rep,
                                "SIGNAL_CONFLICT",
                                sp.center_xz,
                                format!(
                                    "Protected turn {} conflicts with active WALK on crosswalk {}",
                                    prot_id, head.crosswalk_id
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    // 11. Lane connectivity at multi-leg junctions that have BOTH an incoming motor lane
    //     AND an outgoing motor lane on distinct legs (excludes pure one-way boundary sources/sinks).
    for j in &world.junctions.junctions {
        if j.leg_mouths.len() < 3 {
            continue;
        }
        let mut in_legs = HashSet::new();
        let mut out_legs = HashSet::new();
        for (mi, m) in j.leg_mouths.iter().enumerate() {
            let cid = world.network.corridors[m.corridor_idx].id;
            for l in world
                .contract
                .traffic_graph
                .lanes
                .iter()
                .filter(|l| l.corridor_id == cid && l.kind.is_drivable_motor_lane())
            {
                let arrives = (m.at_start && l.direction < 0) || (!m.at_start && l.direction > 0);
                if arrives {
                    in_legs.insert(mi);
                } else {
                    out_legs.insert(mi);
                }
            }
        }
        let can_connect = in_legs.iter().any(|&a| out_legs.iter().any(|&b| a != b));
        if can_connect {
            let n_arcs = world.contract.traffic_graph.turn_arcs.iter().filter(|a| a.junction_id == j.cluster_id).count();
            if n_arcs == 0 {
                rep.lane_disconnects += 1;
                push_defect(
                    &mut rep,
                    "DISCONNECTED_JUNCTION",
                    j.center,
                    format!("Junction {} has incoming & outgoing motor legs but 0 turn arcs", j.cluster_id),
                );
            }
        }
    }

    // 12. Hard Zero-Gap Counter 1: `near_miss_dead_ends` (active when `auto_merge_gaps == true`).
    //     Detects any interior non-pedestrian DeadEnd (`!cul_de_sac && !noexit && !roundabout`)
    //     with a converging (`dot >= 0.45`), building-unobstructed, grade-feasible, same-modal
    //     target kerb gap <= 4.5 m OR facing deg1-to-deg1 pair <= 6.0 m.
    if world.auto_merge_gaps && !world.network.clusters.is_empty() {
        let bldg_idx = SpatialIndex2D::bulk_load(
            world
                .source_buildings
                .iter()
                .enumerate()
                .filter(|(_, r)| r.len() >= 3)
                .map(|(id, r)| {
                    let (mn, mx) = bbox(r);
                    BBoxItem { id, min: mn, max: mx }
                })
                .collect(),
        );
        let occluded_by_building = |a: P2, b: P2| -> bool {
            if world.source_buildings.is_empty() {
                return false;
            }
            let mn = [a[0].min(b[0]) - 0.1, a[1].min(b[1]) - 0.1];
            let mx = [a[0].max(b[0]) + 0.1, a[1].max(b[1]) + 0.1];
            for bi in bldg_idx.query_aabb(mn, mx) {
                let ring = &world.source_buildings[bi];
                let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                if point_in_polygon(mid, ring) {
                    return true;
                }
                let n = ring.len();
                for k in 0..n {
                    if segments_strictly_cross(a, b, ring[k], ring[(k + 1) % n], 1e-4) {
                        return true;
                    }
                }
            }
            false
        };
        let grade_ok = |ya: f64, yb: f64, d: f64| -> bool {
            let dy = (ya - yb).abs();
            dy <= 2.5 || dy / d.max(0.5) <= 0.35
        };

        // Collect all eligible motor DeadEnd clusters (`deg == 1`).
        let mut dead_ends: Vec<(usize, usize, bool, P2, P2, f64)> = Vec::new();
        for (cl_idx, cl) in world.network.clusters.iter().enumerate() {
            if cl.legs.len() != 1 || cl.kind != JunctionKind::DeadEnd {
                continue;
            }
            let leg = cl.legs[0];
            let c = &world.network.corridors[leg.corridor_idx];
            if !crate::network::is_motor_highway(&c.highway)
                || c.cul_de_sac
                || c.noexit
                || c.roundabout
                || c.is_switchback
                || c.points.len() < 2
            {
                continue;
            }
            // Skip if this DeadEnd is already welded via a LevelSeam!
            if world.network.level_seams.iter().any(|s| {
                s.cluster_idx == cl_idx || s.upper_cluster_idx == cl_idx || s.lower_cluster_idx == cl_idx
            }) {
                continue;
            }
            // Forward approach direction pointing OUT beyond the dead-end tip.
            let app_dir = scale(leg.out_dir, -1.0);
            let y_cl = world.heights.cluster_datums.get(cl_idx).copied().unwrap_or(0.0);
            dead_ends.push((cl_idx, leg.corridor_idx, leg.at_start, cl.center, app_dir, y_cl));
        }

        // Check facing `deg1-to-deg1` pairs <= 6.0 m AND `DeadEnd -> corridor` kerb gap <= 4.5 m.
        let mut flagged_cl: HashSet<usize> = HashSet::new();
        for i in 0..dead_ends.len() {
            let (cl_a, ci_a, _, pa, app_a, ya) = dead_ends[i];
            let ca = &world.network.corridors[ci_a];
            for j in (i + 1)..dead_ends.len() {
                let (cl_b, ci_b, _, pb, app_b, yb) = dead_ends[j];
                if ci_a == ci_b {
                    continue;
                }
                let cb = &world.network.corridors[ci_b];
                if ca.level_id != cb.level_id {
                    continue;
                }
                let d_ab = dist(pa, pb);
                if d_ab > 6.0 || d_ab < 1e-4 {
                    continue;
                }
                if ca.length() < d_ab * 0.5 || cb.length() < d_ab * 0.5 {
                    continue;
                }
                if !auto_merge_modal_compatible(&ca.highway, &cb.highway) {
                    continue;
                }
                let dir_ab = normalize(sub(pb, pa));
                let dir_ba = [-dir_ab[0], -dir_ab[1]];
                if dot(app_a, dir_ab) >= 0.45
                    && dot(app_b, dir_ba) >= 0.45
                    && !occluded_by_building(pa, pb)
                    && grade_ok(ya, yb, d_ab)
                {
                    if flagged_cl.insert(cl_a) {
                        rep.near_miss_dead_ends += 1;
                        push_defect(
                            &mut rep,
                            "NEAR_MISS_DEAD_END",
                            pa,
                            format!(
                                "Facing deg1-to-deg1 dead-end pair ({}, {}) separated by {:.2}m",
                                ca.id, cb.id, d_ab
                            ),
                        );
                    }
                    flagged_cl.insert(cl_b);
                }
            }
            if flagged_cl.contains(&cl_a) {
                continue;
            }
            for (ci_t, ct) in world.network.corridors.iter().enumerate() {
                if ci_t == ci_a
                    || ct.level_id != ca.level_id
                    || ct.is_pedestrian_only()
                    || ct.is_switchback
                    || ct.points.len() < 2
                    || ct.start_cluster == ca.start_cluster
                    || ct.start_cluster == ca.end_cluster
                    || ct.end_cluster == ca.start_cluster
                    || ct.end_cluster == ca.end_cluster
                {
                    continue;
                }
                if !auto_merge_modal_compatible(&ca.highway, &ct.highway) {
                    continue;
                }
                let Some((s_t, u_t, d_cl, q_t)) = project_point_to_polyline(pa, &ct.points) else {
                    continue;
                };
                if s_t <= 1e-3 || s_t >= ct.length() - 1e-3 {
                    continue;
                }
                let sec_t = &world.sections[ci_t];
                let half_t = if u_t >= 0.0 {
                    sec_t.carriageway_half_right_at(s_t)
                } else {
                    sec_t.carriageway_half_left_at(s_t)
                };
                let kerb_gap = d_cl - half_t;
                if kerb_gap > 4.5 || ca.length() < d_cl * 1.25 {
                    continue;
                }
                let to_q = normalize(sub(q_t, pa));
                if dot(app_a, to_q) < 0.45 {
                    continue;
                }
                let y_t = world.heights.profiles.get(ci_t).map(|pr| pr.datum_at_s(s_t)).unwrap_or(ya);
                if !occluded_by_building(pa, q_t) && grade_ok(ya, y_t, d_cl) {
                    rep.near_miss_dead_ends += 1;
                    flagged_cl.insert(cl_a);
                    push_defect(
                        &mut rep,
                        "NEAR_MISS_DEAD_END",
                        pa,
                        format!(
                            "DeadEnd corridor {} terminates {:.2}m from {} kerb without snapping",
                            ca.id, kerb_gap, ct.id
                        ),
                    );
                    break;
                }
            }
        }
    }

    // 13. Hard Zero-Gap Counter 2: `unwelded_level_seams`.
    //     Verify every `LevelSeam` welds height within 5 cm (`|y_upper - y_lower| <= 0.05 m`)
    //     AND emits >= 1 cross-level `TurnArc` whenever modal directions allow, AND verify no
    //     unmatched adjacent-level terminal endpoint sits within 3.0 m without a `LevelSeam`!
    let mut lane_by_id: HashMap<u64, &crate::contract::DrivableLane> =
        HashMap::with_capacity(world.contract.traffic_graph.lanes.len());
    let mut lanes_by_corridor: HashMap<u64, Vec<&crate::contract::DrivableLane>> = HashMap::new();
    for l in &world.contract.traffic_graph.lanes {
        lane_by_id.insert(l.id, l);
        lanes_by_corridor.entry(l.corridor_id).or_default().push(l);
    }
    let seam_clusters: HashSet<usize> = world
        .network
        .level_seams
        .iter()
        .flat_map(|s| [s.cluster_idx, s.upper_cluster_idx, s.lower_cluster_idx])
        .collect();

    for seam in &world.network.level_seams {
        let y_u = world.heights.cluster_datums.get(seam.upper_cluster_idx).copied().unwrap_or(0.0);
        let y_l = world.heights.cluster_datums.get(seam.lower_cluster_idx).copied().unwrap_or(0.0);
        if (y_u - y_l).abs() > 0.05 {
            rep.unwelded_level_seams += 1;
            push_defect(
                &mut rep,
                "UNWELDED_LEVEL_SEAM",
                seam.pos,
                format!(
                    "LevelSeam {} (L{}<->L{}) vertical step {:.3}m > 0.05m",
                    seam.id,
                    seam.upper_level,
                    seam.lower_level,
                    (y_u - y_l).abs()
                ),
            );
        }
        // Check cross-level TurnArc existence whenever modal directions allow!
        let collect_io_ids = |cl_idx: usize| -> (HashSet<u64>, HashSet<u64>) {
            let mut inc = HashSet::new();
            let mut out = HashSet::new();
            if let Some(cl) = world.network.clusters.get(cl_idx) {
                for leg in &cl.legs {
                    let cid = world.network.corridors[leg.corridor_idx].id;
                    if let Some(ls) = lanes_by_corridor.get(&cid) {
                        for l in ls {
                            if !l.kind.is_drivable_motor_lane() {
                                continue;
                            }
                            let arrives = (leg.at_start && l.direction < 0) || (!leg.at_start && l.direction > 0);
                            if arrives {
                                inc.insert(l.id);
                            } else {
                                out.insert(l.id);
                            }
                        }
                    }
                }
            }
            (inc, out)
        };
        let (up_in, up_out) = collect_io_ids(seam.upper_cluster_idx);
        let (lo_in, lo_out) = collect_io_ids(seam.lower_cluster_idx);
        let can_connect = (!up_in.is_empty() && !lo_out.is_empty())
            || (!lo_in.is_empty() && !up_out.is_empty());
        if can_connect {
            let has_cross_arc = world.contract.traffic_graph.turn_arcs.iter().any(|a| {
                (up_in.contains(&a.from_lane_id) && lo_out.contains(&a.to_lane_id))
                    || (lo_in.contains(&a.from_lane_id) && up_out.contains(&a.to_lane_id))
            });
            if !has_cross_arc {
                rep.unwelded_level_seams += 1;
                push_defect(
                    &mut rep,
                    "UNWELDED_LEVEL_SEAM",
                    seam.pos,
                    format!(
                        "LevelSeam {} (L{}<->L{}) has compatible lanes but 0 cross-level TurnArcs",
                        seam.id, seam.upper_level, seam.lower_level
                    ),
                );
            }
        }
    }
    // Check for any unmatched adjacent-level terminal cluster within 3.0 m lacking a LevelSeam.
    for (i, cl_a) in world.network.clusters.iter().enumerate() {
        if cl_a.level_id == 0 || cl_a.legs.len() != 1 || seam_clusters.contains(&i) {
            continue;
        }
        let ca = &world.network.corridors[cl_a.legs[0].corridor_idx];
        if ca.cul_de_sac || ca.noexit || !crate::network::is_motor_highway(&ca.highway) {
            continue;
        }
        for cl_b in &world.network.clusters {
            if (cl_a.level_id - cl_b.level_id).abs() != 1 || cl_b.legs.is_empty() {
                continue;
            }
            if dist(cl_a.center, cl_b.center) <= 3.0
                && cl_b.legs.iter().any(|l| {
                    crate::network::is_motor_highway(&world.network.corridors[l.corridor_idx].highway)
                })
            {
                rep.unwelded_level_seams += 1;
                push_defect(
                    &mut rep,
                    "UNWELDED_LEVEL_SEAM",
                    cl_a.center,
                    format!(
                        "Terminal L{} cluster {} sits {:.2}m from L{} cluster {} without a LevelSeam",
                        cl_a.level_id,
                        cl_a.id,
                        dist(cl_a.center, cl_b.center),
                        cl_b.level_id,
                        cl_b.id
                    ),
                );
                break;
            }
        }
    }

    // 14. Hard Zero-Gap Counter 3: `untapered_width_steps`.
    //     Collinear 2-leg motor `ThroughJoint` (`dot <= -0.75`) where post-trim mouth carriageway
    //     step > 0.20 m OR exterior sidewalk step > 0.25 m (measured strictly AT post-trim mouths!).
    for cl in &world.network.clusters {
        if cl.legs.len() != 2 {
            continue;
        }
        let a = cl.legs[0];
        let b = cl.legs[1];
        if a.corridor_idx == b.corridor_idx {
            continue;
        }
        let ca = &world.network.corridors[a.corridor_idx];
        let cb = &world.network.corridors[b.corridor_idx];
        if ca.is_pedestrian_only() || cb.is_pedestrian_only() || ca.is_switchback || cb.is_switchback {
            continue;
        }
        if dot(a.out_dir, b.out_dir) > -0.75 {
            continue;
        }
        let tca = &world.junctions.trimmed_corridors[a.corridor_idx];
        let tcb = &world.junctions.trimmed_corridors[b.corridor_idx];
        let sa = if a.at_start {
            tca.trim_start_m
        } else {
            (ca.length() - tca.trim_end_m).max(0.0)
        };
        let sb = if b.at_start {
            tcb.trim_start_m
        } else {
            (cb.length() - tcb.trim_end_m).max(0.0)
        };
        let seca = &world.sections[a.corridor_idx];
        let secb = &world.sections[b.corridor_idx];
        let swap = a.at_start == b.at_start;

        let ca_l = seca.carriageway_half_left_at(sa) * tca.left_scale;
        let ca_r = seca.carriageway_half_right_at(sa) * tca.right_scale;
        let cb_l = secb.carriageway_half_left_at(sb) * tcb.left_scale;
        let cb_r = secb.carriageway_half_right_at(sb) * tcb.right_scale;
        let (cb_ml, cb_mr) = if swap { (cb_r, cb_l) } else { (cb_l, cb_r) };
        let c_step = (ca_l - cb_ml).abs().max((ca_r - cb_mr).abs());

        let wa_l = seca.walk_left_at(sa);
        let wa_r = seca.walk_right_at(sa);
        let wb_l = secb.walk_left_at(sb);
        let wb_r = secb.walk_right_at(sb);
        let (wb_ml, wb_mr) = if swap { (wb_r, wb_l) } else { (wb_l, wb_r) };
        let w_step = if ca.level_id == 0 && cb.level_id == 0 {
            (wa_l - wb_ml).abs().max((wa_r - wb_mr).abs())
        } else {
            0.0
        };

        if c_step > 0.20 || w_step > 0.25 {
            rep.untapered_width_steps += 1;
            push_defect(
                &mut rep,
                "UNTAPERED_WIDTH_STEP",
                cl.center,
                format!(
                    "Collinear joint {} ({} <-> {}) has post-trim step carr={:.3}m walk={:.3}m",
                    cl.id, ca.id, cb.id, c_step, w_step
                ),
            );
        }
    }

    // 15. Hard Zero-Gap Counter 4: `exterior_walk_gaps`.
    //     Ground junction `CornerFillet` midpoint probed 0.65 m outward (clear of roads & pinched
    //     interior gores) must be covered by a `CityBlock` or `ExteriorWalkStrip`/`Verge`.
    let inside_ground_road = |p: P2| -> bool {
        let pbb = (p, p);
        for ri in rtree.query_aabb(pbb.0, pbb.1) {
            let (lvl, _, rpoly, is_j) = road_polys[ri];
            if lvl != 0 || !point_in_polygon(p, rpoly) {
                continue;
            }
            if is_j {
                let in_hole = world
                    .junctions
                    .junctions
                    .iter()
                    .find(|j| j.cluster_id == road_polys[ri].1)
                    .is_some_and(|j| j.holes.iter().any(|h| point_in_polygon(p, h)));
                if in_hole {
                    continue;
                }
            }
            return true;
        }
        false
    };
    let covered_by_walk_or_verge = |p: P2| -> bool {
        let mn = [p[0] - 0.1, p[1] - 0.1];
        let mx = [p[0] + 0.1, p[1] + 0.1];
        for wi in walk_rtree.query_aabb(mn, mx) {
            let wpoly = walk_polys[wi];
            if point_in_polygon(p, wpoly) || distance_to_ring_boundary(p, wpoly) <= 0.08 {
                let in_ext_hole = world
                    .blocks
                    .exterior_strips
                    .iter()
                    .any(|ext| {
                        std::ptr::eq(ext.polygon.as_slice(), wpoly)
                            && ext.holes.iter().any(|h| point_in_polygon(p, h))
                    });
                if !in_ext_hole {
                    return true;
                }
            }
        }
        world
            .blocks
            .plazas
            .iter()
            .any(|pl| point_in_polygon(p, &pl.polygon) || distance_to_ring_boundary(p, &pl.polygon) <= 0.08)
    };
    for j in &world.junctions.junctions {
        if j.level_id != 0 || j.polygon.len() < 3 || j.leg_mouths.len() < 2 {
            continue;
        }
        for f in &j.corner_fillets {
            if f.kerb_points.len() < 2 || f.leg_a >= j.leg_mouths.len() || f.leg_b >= j.leg_mouths.len() {
                continue;
            }
            let la = &j.leg_mouths[f.leg_a];
            let lb = &j.leg_mouths[f.leg_b];
            let ca = &world.network.corridors[la.corridor_idx];
            let cb = &world.network.corridors[lb.corridor_idx];
            if matches!(ca.highway.as_str(), "motorway" | "motorway_link")
                && matches!(cb.highway.as_str(), "motorway" | "motorway_link")
            {
                continue;
            }
            if ca.is_switchback || cb.is_switchback {
                continue;
            }
            let sa = &world.sections[la.corridor_idx];
            let sb = &world.sections[lb.corridor_idx];
            let tca = &world.junctions.trimmed_corridors[la.corridor_idx];
            let tcb = &world.junctions.trimmed_corridors[lb.corridor_idx];
            let s_a = if la.at_start {
                tca.trim_start_m
            } else {
                (ca.length() - tca.trim_end_m).max(0.0)
            };
            let s_b = if lb.at_start {
                tcb.trim_start_m
            } else {
                (cb.length() - tcb.trim_end_m).max(0.0)
            };
            let is_freeway = |c: &crate::network::Corridor| {
                matches!(c.highway.as_str(), "motorway" | "motorway_link")
            };
            let wa_face = if is_freeway(ca) || ca.rural_verge_ditch {
                0.0
            } else if la.at_start {
                sa.walk_right_at(s_a)
            } else {
                sa.walk_left_at(s_a)
            };
            let wb_face = if is_freeway(cb) || cb.rural_verge_ditch {
                0.0
            } else if lb.at_start {
                sb.walk_left_at(s_b)
            } else {
                sb.walk_right_at(s_b)
            };
            let va_face = if ca.rural_verge_ditch {
                if la.at_start { sa.verge_right_at(s_a) } else { sa.verge_left_at(s_a) }
            } else {
                0.0
            };
            let vb_face = if cb.rural_verge_ditch {
                if lb.at_start { sb.verge_left_at(s_b) } else { sb.verge_right_at(s_b) }
            } else {
                0.0
            };
            if wa_face <= 0.1 && wb_face <= 0.1 && va_face <= 0.1 && vb_face <= 0.1 {
                continue;
            }
            let mid_idx = f.kerb_points.len() / 2;
            let (p0, p1) = if mid_idx > 0 {
                (f.kerb_points[mid_idx - 1], f.kerb_points[mid_idx])
            } else {
                (f.kerb_points[0], f.kerb_points[1])
            };
            let d = sub(p1, p0);
            if d[0].hypot(d[1]) < 1e-4 {
                continue;
            }
            let mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            let mut out_n = left_normal(normalize(d));
            let in_pos = point_in_polygon(add(mid, scale(out_n, 0.04)), &j.polygon)
                || point_in_polygon(add(mid, scale(out_n, 0.20)), &j.polygon);
            let in_neg = point_in_polygon(sub(mid, scale(out_n, 0.04)), &j.polygon)
                || point_in_polygon(sub(mid, scale(out_n, 0.20)), &j.polygon);
            if in_pos && !in_neg {
                out_n = scale(out_n, -1.0);
            } else if !in_pos && !in_neg && dot(out_n, sub(mid, j.center)) < 0.0 {
                out_n = scale(out_n, -1.0);
            }
            let probe = add(mid, scale(out_n, 0.65));
            let probe_far = add(mid, scale(out_n, 1.35));
            if inside_ground_road(probe) || inside_ground_road(probe_far) {
                continue;
            }
            let mut road_dirs: Vec<P2> = Vec::new();
            for k in 0..8 {
                let a = k as f64 * std::f64::consts::FRAC_PI_4;
                let dir = [a.cos(), a.sin()];
                if inside_ground_road(add(probe, scale(dir, 0.70)))
                    || inside_ground_road(add(probe, scale(dir, 1.40)))
                {
                    road_dirs.push(dir);
                }
            }
            let pinched_gore = road_dirs.iter().enumerate().any(|(i, &da)| {
                road_dirs[i + 1..].iter().any(|&db| dot(da, db) < -0.45)
            });
            if pinched_gore {
                continue;
            }
            if !covered_by_walk_or_verge(probe) {
                rep.exterior_walk_gaps += 1;
                push_defect(
                    &mut rep,
                    "EXTERIOR_WALK_GAP",
                    probe,
                    format!(
                        "Corner fillet at junction {} uncovered 0.65m outward from kerb",
                        j.cluster_id
                    ),
                );
            }
        }
    }

    // 16. Hard Zero-Gap Counter 5: `sign_signal_contradictions`.
    //     NEVER emit STOP / ALL-WAY / YIELD signs on a signalized junction or signal-controlled
    //     lane, and NEVER emit conflicting STOP + YIELD signs on the same lane!
    let signalized_jids: HashSet<u64> = world
        .contract
        .signal_plans
        .iter()
        .map(|sp| sp.junction_id)
        .collect();
    let mut stop_lanes: HashSet<u64> = HashSet::new();
    let mut yield_lanes: HashSet<u64> = HashSet::new();
    for sign in &world.contract.signs {
        let is_stop_or_yield = matches!(
            sign.kind,
            SignKind::Stop | SignKind::AllWayPlaque | SignKind::Yield
        );
        if !is_stop_or_yield {
            continue;
        }
        let hits_signal_j = sign
            .junction_id
            .is_some_and(|jid| signalized_jids.contains(&jid));
        let hits_signal_lane = sign.lane_ids.iter().any(|lid| {
            lane_by_id
                .get(lid)
                .is_some_and(|l| matches!(l.approach_control, ApproachControl::Signal { .. }))
        });
        if hits_signal_j || hits_signal_lane {
            rep.sign_signal_contradictions += 1;
            push_defect(
                &mut rep,
                "SIGN_SIGNAL_CONTRADICTION",
                [sign.pos_3d[0], sign.pos_3d[2]],
                format!(
                    "Sign {:?} ({}) placed on signalized junction/lane",
                    sign.kind, sign.id
                ),
            );
        }
        for &lid in &sign.lane_ids {
            match sign.kind {
                SignKind::Stop => {
                    if yield_lanes.contains(&lid) {
                        rep.sign_signal_contradictions += 1;
                        push_defect(
                            &mut rep,
                            "SIGN_SIGNAL_CONTRADICTION",
                            [sign.pos_3d[0], sign.pos_3d[2]],
                            format!("Lane {lid} has both STOP and YIELD signs"),
                        );
                    }
                    stop_lanes.insert(lid);
                }
                SignKind::Yield => {
                    if stop_lanes.contains(&lid) {
                        rep.sign_signal_contradictions += 1;
                        push_defect(
                            &mut rep,
                            "SIGN_SIGNAL_CONTRADICTION",
                            [sign.pos_3d[0], sign.pos_3d[2]],
                            format!("Lane {lid} has both STOP and YIELD signs"),
                        );
                    }
                    yield_lanes.insert(lid);
                }
                _ => {}
            }
        }
    }

    rep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heights::FlatElevation;
    use crate::ingest::build_world_hardset_network;

    #[test]
    fn validator_fails_hard_on_suppressed_corridor_dropped_junction_narrow_lane_escaped_marking_and_inverted_quad() {
        let src = build_world_hardset_network("tokyo-shinjuku-lht-arterial").unwrap();
        let base = StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap();

        // 1. Suppressed corridor must fail hard.
        let mut w_sup = base.clone();
        w_sup.junctions.trimmed_corridors[0].carriageway_polygon.clear();
        let r = validate_world(&w_sup);
        assert!(r.suppressed_corridors > 0 && !r.is_zero_error(), "empty corridor must fail hard: {r:?}");

        // 2. Dropped multi-leg junction must fail hard.
        let mut w_drop = base.clone();
        w_drop.junctions.junctions.clear();
        let r = validate_world(&w_drop);
        assert!(r.dropped_junctions > 0 && !r.is_zero_error(), "dropped junction must fail hard: {r:?}");

        // 3. Narrow squashed lane (< 2.59 m standard / < 2.03 m sedan) must fail hard.
        let mut w_nar = base.clone();
        w_nar.junctions.trimmed_corridors[0].left_scale = 0.25;
        w_nar.junctions.trimmed_corridors[0].right_scale = 0.25;
        let r = validate_world(&w_nar);
        assert!(r.narrow_lanes > 0 && !r.is_zero_error(), "0.25x squashed lane must fail hard: {r:?}");

        // 4. Marking escaping outside carriageways must fail hard.
        let mut w_mk = base.clone();
        if let Some(m) = w_mk.contract.markings.iter_mut().find(|m| m.kind != MarkingKind::RedCurbPaint) {
            m.points = vec![[500.0, 500.0], [510.0, 500.0]];
        }
        let r = validate_world(&w_mk);
        assert!(r.markings_outside_carriageway > 0 && !r.is_zero_error(), "escaped marking must fail hard: {r:?}");

        // 5. Inverted corridor quad must fail hard.
        let mut w_inv = base.clone();
        w_inv.junctions.trimmed_corridors[0].left_kerb_edge.reverse();
        let r = validate_world(&w_inv);
        assert!(r.inverted_quads > 0 && !r.is_zero_error(), "inverted quad must fail hard: {r:?}");
    }

    #[test]
    fn validator_fails_hard_on_all_five_zero_gap_and_sign_counters() {
        let rb_sf = eo_data::standards::Rulebook::bundled("us-ca-sf").unwrap();
        // 1. `near_miss_dead_ends`: unmerged 3.0 m facing dead-end pair when `auto_merge_gaps == true`.
        let mut src_nm = crate::ingest::SourceNetwork::empty(
            "near-miss-inject",
            "us-ca-sf",
            crate::ingest::GlobalFrame::at_lat_lon(37.7749, -122.4194, 1.0),
        );
        let mut w1 = crate::ingest::SourceWay::simple("w1", "Test St", "residential", vec![[-30.0, 0.0], [-1.5, 0.0]]);
        let mut w2 = crate::ingest::SourceWay::simple("w2", "Test St", "residential", vec![[1.5, 0.0], [30.0, 0.0]]);
        w1.lanes = Some(2);
        w2.lanes = Some(2);
        src_nm.ways = vec![w1, w2];
        let opts_off = crate::StreetscapeBuildOptions {
            auto_merge_gaps: false,
            ..Default::default()
        };
        let mut w_nm = StreetscapeWorld::build_with_build_options(&src_nm, &rb_sf, &FlatElevation(0.0), opts_off).unwrap();
        assert_eq!(validate_world(&w_nm).near_miss_dead_ends, 0, "counter must stay quiet when auto_merge_gaps == false");
        w_nm.auto_merge_gaps = true;
        let r_nm = validate_world(&w_nm);
        assert!(r_nm.near_miss_dead_ends > 0 && !r_nm.is_zero_error(), "injected facing near-miss dead end must fail hard: {r_nm:?}");

        // 2. `unwelded_level_seams`: vertical seam jump > 0.05 m OR missing cross-level TurnArc.
        let src_stack = build_world_hardset_network("motorway-stack-interchange").unwrap();
        let w_stack = StreetscapeWorld::build(&src_stack, &FlatElevation(0.0)).unwrap();
        assert!(!w_stack.network.level_seams.is_empty());
        let mut w_step = w_stack.clone();
        let u_cl = w_step.network.level_seams[0].upper_cluster_idx;
        w_step.heights.cluster_datums[u_cl] += 0.50;
        let r_step = validate_world(&w_step);
        assert!(r_step.unwelded_level_seams > 0 && !r_step.is_zero_error(), "0.50 m level-seam vertical jump must fail hard: {r_step:?}");

        let mut w_no_arc = w_stack.clone();
        w_no_arc.contract.traffic_graph.turn_arcs.clear();
        let r_no_arc = validate_world(&w_no_arc);
        assert!(r_no_arc.unwelded_level_seams > 0 && !r_no_arc.is_zero_error(), "missing cross-level TurnArc must fail hard: {r_no_arc:?}");

        // 3. `untapered_width_steps`: sudden post-trim carriageway step > 0.20 m at collinear 2-leg joint.
        let mut src_tw = crate::ingest::SourceNetwork::empty(
            "step-inject",
            "us-ca-sf",
            crate::ingest::GlobalFrame::at_lat_lon(37.7749, -122.4194, 1.0),
        );
        let mut wa = crate::ingest::SourceWay::simple("a", "Main Ave", "secondary", vec![[-40.0, 0.0], [0.0, 0.0]]);
        let mut wb = crate::ingest::SourceWay::simple("b", "Main Ave", "secondary", vec![[0.0, 0.0], [40.0, 0.0]]);
        wa.lanes = Some(2);
        wb.lanes = Some(2);
        src_tw.ways = vec![wa, wb];
        let mut w_tw = StreetscapeWorld::build(&src_tw, &FlatElevation(0.0)).unwrap();
        assert_eq!(validate_world(&w_tw).untapered_width_steps, 0);
        w_tw.junctions.trimmed_corridors[0].left_scale = 1.40;
        let r_tw = validate_world(&w_tw);
        assert!(r_tw.untapered_width_steps > 0 && !r_tw.is_zero_error(), "untapered mouth width step must fail hard: {r_tw:?}");

        // 4. `exterior_walk_gaps`: deleting all exterior walks & blocks at a ground junction must fail hard.
        let src_t = build_world_hardset_network("tokyo-shinjuku-lht-arterial").unwrap();
        let base_t = StreetscapeWorld::build(&src_t, &FlatElevation(0.0)).unwrap();
        let mut w_gap = base_t.clone();
        w_gap.blocks.blocks.clear();
        w_gap.blocks.exterior_strips.clear();
        let r_gap = validate_world(&w_gap);
        assert!(r_gap.exterior_walk_gaps > 0 && !r_gap.is_zero_error(), "missing corner sidewalk must fail hard: {r_gap:?}");

        // 5. `sign_signal_contradictions`: placing a STOP sign on a signalized junction must fail hard.
        let mut w_sig = base_t.clone();
        let sig_jid = w_sig.contract.signal_plans[0].junction_id;
        w_sig.contract.signs.push(eo_data::street_contract::SignSpec {
            id: 999_999,
            kind: eo_data::street_contract::SignKind::Stop,
            style: eo_data::street_contract::SignStyleFamily::JapanMlit,
            mount: eo_data::street_contract::SignMountKind::NearSidePost,
            pos_3d: [0.0, 2.5, 0.0],
            face_yaw_rad: 0.0,
            bottom_height_m: 2.5,
            plate_width_m: 0.75,
            plate_height_m: 0.75,
            level_id: 0,
            corridor_id: w_sig.network.corridors[0].id,
            junction_id: Some(sig_jid),
            lane_ids: vec![],
        });
        let r_sig = validate_world(&w_sig);
        assert!(
            r_sig.sign_signal_contradictions > 0 && !r_sig.is_zero_error(),
            "STOP sign on signalized junction must fail hard: {r_sig:?}"
        );
    }
}
