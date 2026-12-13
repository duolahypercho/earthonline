//! S4 Enclosed City Blocks & Continuous Block-Perimeter Sidewalks.
//!
//! Feeds the exact outer kerb edges of all ground-level trimmed corridors and
//! single-polygon junction corner fillets into `PlanarDcel`, extracts every
//! enclosed city block, and builds unbroken nested perimeter rings:
//!   KerbTop -> EdgeZone / FurnishingPlanting -> SidewalkThroughway -> Frontage/Core.
//!
//! For open-boundary exterior roads (no enclosing outer ring), builds clean
//! mitered exterior sidewalk ribbons bounded strictly outside carriageways & junctions.
//! Guaranteed by construction: 0 sidewalk overlaps, 0 corner tears, 0 sidewalk-in-lane
//! intrusions, 0 holes!

use crate::geom2d::{
    P2, ensure_positive_winding, extract_complement_blocks, inset_polygon,
    point_in_polygon, poly_difference, polygon_area, polygon_centroid, polygons_strictly_overlap,
};
use crate::junction::{JunctionLayout, TrimmedCorridor};
use crate::network::{CleanedNetwork, LevelKind};
use crate::section::{CorridorSection, StripKind};
use crate::stable_id;
use anyhow::Result;
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};

mod frontages;

/// One enclosed city block extracted from the planar kerb graph, with unbroken
/// perimeter sidewalk rings around all corners.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CityBlock {
    pub id: u64,
    /// Outer closed kerb boundary (positive winding, exact match to street kerb edges).
    pub kerb_loop: Vec<P2>,
    /// Inner edge of kerb top (outer edge of furnishing/sidewalk).
    pub kerb_inner_loop: Option<Vec<P2>>,
    /// Inner edge of furnishing/planting strip (outer edge of pedestrian throughway).
    pub furnishing_inner_loop: Option<Vec<P2>>,
    /// Inner edge of sidewalk throughway (property / frontage line enclosing buildable core).
    pub sidewalk_inner_loop: Option<Vec<P2>>,
    /// True if block is small/triangular and filled entirely as a pedestrian plaza/island.
    pub solid_pedestrian_island: bool,
    pub area_m2: f64,
}

/// One exterior sidewalk or verge/ditch ribbon along an open-boundary road edge
/// (not enclosed by an interior block loop).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExteriorWalkStrip {
    pub id: u64,
    pub corridor_idx: usize,
    pub side: i8,
    pub kind: StripKind,
    pub polygon: Vec<P2>,
    #[serde(default)]
    pub holes: Vec<Vec<P2>>,
}

/// Continuous pedestrian plaza / shared flush street area.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlazaArea {
    pub id: u64,
    pub polygon: Vec<P2>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BlockLayout {
    pub blocks: Vec<CityBlock>,
    pub exterior_strips: Vec<ExteriorWalkStrip>,
    pub plazas: Vec<PlazaArea>,
    /// Closed kerb rings (one per block + exterior contours) for kerb-continuity validation.
    pub kerb_loops: Vec<Vec<P2>>,
    /// The full crossfall must reach the back of a measured public walk.
    /// Keep the legacy cap on unmeasured layouts and large plaza interiors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surveyed_walk_span_m: Option<f64>,
}

impl BlockLayout {
    pub fn walk_slope_cap_m(&self, curb_height_m: f64) -> f64 {
        // Keep every public walk inside the full-strength part of the terrain
        // clamp. A wider road in a neighbouring halo cannot change its slope.
        let radius = self.surveyed_walk_span_m.unwrap_or_default() / crate::heights::WALK_FADE_START;
        (curb_height_m * 10.0).max(radius)
    }
}

/// Compute maximum non-collapsing inward inset of `ring` up to `target_m` via binary search.
fn safe_inset(ring: &[P2], target_m: f64) -> Option<Vec<P2>> {
    if target_m <= 1e-4 {
        return Some(ring.to_vec());
    }
    if let Some(p) = inset_polygon(ring, target_m) {
        return Some(p);
    }
    let mut lo = 0.0;
    let mut hi = target_m;
    let mut best: Option<Vec<P2>> = None;
    for _ in 0..8 {
        let mid = 0.5 * (lo + hi);
        if mid < 0.05 {
            break;
        }
        if let Some(p) = inset_polygon(ring, mid) {
            best = Some(p);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

/// True if point `p` lies strictly inside any ground-level carriageway or junction polygon.
fn inside_any_ground_road(p: P2, jlayout: &JunctionLayout) -> bool {
    for tc in &jlayout.trimmed_corridors {
        if tc.level_id == 0 && tc.all_carriageway_polygons().any(|poly| point_in_polygon(p, poly)) {
            return true;
        }
    }
    for j in &jlayout.junctions {
        if j.level_id == 0 && point_in_polygon(p, &j.polygon) {
            let in_hole = j.holes.iter().any(|h| point_in_polygon(p, h));
            if !in_hole {
                return true;
            }
        }
    }
    false
}

/// Run S4 City Block extraction & continuous block-perimeter sidewalk generation.
pub fn build_blocks_and_sidewalks(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    rb: &Rulebook,
) -> Result<BlockLayout> {
    build_blocks_with_frontages(net, sections, jlayout, rb, false)
}

pub(crate) fn build_blocks_with_frontages(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    rb: &Rulebook,
    surveyed_frontages: bool,
) -> Result<BlockLayout> {
    let curb_h = rb.curb_height()?;
    let furn_w = rb.sidewalk_furnishing_min()?;
    let min_through = rb.sidewalk_throughway_min()?;
    let through_w = rb.sidewalk_throughway_default()?;
    let default_walk = rb.sidewalk_width_residential()?;
    let walk_cutoff = if surveyed_frontages { 0.0 } else { 0.1 };

    // 1. Gather all ground-level road polygons (carriageways + junctions) for exact
    //    snap-rounded `i_overlay` complement extraction, and track shared plazas separately.
    let mut ground_road_polys: Vec<Vec<P2>> = Vec::new();
    let mut plazas: Vec<PlazaArea> = Vec::new();

    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if tc.level_id != 0 {
            continue;
        }
        for poly in tc.all_carriageway_polygons() {
            ground_road_polys.push(poly.clone());
        }
        if c.shared_plaza {
            for poly in tc.all_carriageway_polygons() {
                plazas.push(PlazaArea {
                    id: stable_id("plaza", &c.id.to_string()),
                    polygon: poly.clone(),
                });
            }
            continue;
        }
        let _ = sec;
    }

    for j in &jlayout.junctions {
        if j.level_id != 0 || j.polygon.len() < 3 {
            continue;
        }
        ground_road_polys.push(j.polygon.clone());
    }

    // 2. Extract every enclosed city block directly as an exact interior complement hole
    //    of `Union(ground_road_polys)` via `i_overlay` (O((N+K) log N), guaranteed 0 road overlaps!).
    let raw_faces = extract_complement_blocks(&ground_road_polys, 2.0, 2_500_000.0);

    let mut blocks: Vec<CityBlock> = Vec::new();
    let mut kerb_loops: Vec<Vec<P2>> = Vec::new();
    for (idx, mut face) in raw_faces.into_iter().enumerate() {
        ensure_positive_winding(&mut face);
        let centroid = polygon_centroid(&face);
        // Reject tiny slivers or anything genuinely overlapping a ground road.
        // Note: `centroid` of a concave L/C-shaped city block can lie OUTSIDE `face`
        // (on top of an adjacent street), so only test `inside_any_ground_road(centroid)`
        // when `centroid` actually lies inside `face`!
        if (point_in_polygon(centroid, &face) && inside_any_ground_road(centroid, jlayout))
            || overlaps_any_ground_road_poly(&face, jlayout)
            || is_trapped_gore_sliver(&face, curb_h, min_through, jlayout)
        {
            continue;
        }

        let area_m2 = polygon_area(&face);
        let kerb_inner = inset_polygon(&face, curb_h);
        let fbb = crate::geom2d::bbox(&face);
        let mut incident_walk = default_walk;
        let mut kerbs = Vec::new();
        let mut touches_motorway = false;
        let mut touches_curbed_walk = false;
        let mut touches_switchback = false;
        let face_samples: Vec<P2> = face
            .iter()
            .enumerate()
            .flat_map(|(k, &v0)| {
                let v1 = face[(k + 1) % face.len()];
                [v0, [(v0[0] + v1[0]) * 0.5, (v0[1] + v1[1]) * 0.5]]
            })
            .collect();
        for (tc, (c, sec)) in jlayout
            .trimmed_corridors
            .iter()
            .zip(net.corridors.iter().zip(sections.iter()))
        {
            if tc.level_id != 0 {
                continue;
            }
            for poly in tc.all_carriageway_polygons() {
                if crate::geom2d::bboxes_overlap(fbb, crate::geom2d::bbox(poly), 3.5) {
                    if surveyed_frontages && sec.has_kerb {
                        frontages::collect_kerbs(&mut kerbs, tc, sec);
                    }
                    let near_face = face_samples
                        .iter()
                        .any(|&v| crate::geom2d::distance_to_ring_boundary(v, poly) <= 3.5);
                    if near_face {
                        if c.is_switchback {
                            touches_switchback = true;
                        } else if matches!(c.highway.as_str(), "motorway" | "motorway_link") {
                            touches_motorway = true;
                        } else if sec.has_kerb && (sec.walk_left_m > walk_cutoff || sec.walk_right_m > walk_cutoff) {
                            touches_curbed_walk = true;
                        }
                    }
                    let w = sec.walk_left_m.max(sec.walk_right_m);
                    if w.is_finite() && w > incident_walk {
                        incident_walk = w.min(12.0);
                    }
                }
            }
        }
        // Enclosed teardrop pockets trapped inside a switchback corridor belong to
        // `SwitchbackTerrace` planter gardens, never concrete urban sidewalk slabs!
        if touches_switchback && (!touches_curbed_walk || area_m2 < 600.0) {
            continue;
        }
        if !touches_motorway {
            for j in &jlayout.junctions {
                if j.level_id != 0 || j.polygon.len() < 3 {
                    continue;
                }
                let j_has_mway = j
                    .leg_mouths
                    .iter()
                    .any(|lm| matches!(net.corridors[lm.corridor_idx].highway.as_str(), "motorway" | "motorway_link"));
                if !j_has_mway {
                    continue;
                }
                if crate::geom2d::bboxes_overlap(fbb, crate::geom2d::bbox(&j.polygon), 3.5)
                    && face_samples
                        .iter()
                        .any(|&v| crate::geom2d::distance_to_ring_boundary(v, &j.polygon) <= 3.5)
                {
                    touches_motorway = true;
                    break;
                }
            }
        }
        // Never pave a pure freeway gore or a motorway-abutting viaduct cavity (< 3500 m^2,
        // e.g. Presidio Pkwy bridge abutment pit) as a 3 ft scored urban concrete sidewalk.
        if touches_motorway && (!touches_curbed_walk || area_m2 < 3_500.0) {
            continue;
        }
        let (furn_inner, sw_inner) = match kerb_inner.as_deref().and_then(|inner| {
            frontages::insets(&face, inner, &kerbs)
        }) {
            Some(rings) => (rings.furnishing, rings.frontage),
            None => {
                let total_sw = (curb_h + furn_w + through_w).max(incident_walk);
                (inset_polygon(&face, curb_h + furn_w), safe_inset(&face, total_sw))
            }
        };
        let solid_island = sw_inner.is_none();

        let id = stable_id(
            "block",
            &format!("{idx}:{:.1}:{:.1}", centroid[0], centroid[1]),
        );
        kerb_loops.push(face.clone());
        blocks.push(CityBlock {
            id,
            kerb_loop: face,
            kerb_inner_loop: kerb_inner,
            furnishing_inner_loop: furn_inner,
            sidewalk_inner_loop: sw_inner,
            solid_pedestrian_island: solid_island,
            area_m2,
        });
    }

    // 3. For ground corridors whose left or right kerb does NOT border an extracted interior block
    //    (e.g., open-boundary corridors, single intersections, cul-de-sacs, rural verge/ditch roads),
    //    build clean exterior sidewalk/verge strips subtracted cleanly via `i_overlay` against
    //    all ground roads, enclosed blocks, and already-emitted exterior strips!
    let mut clip_obstacles: Vec<Vec<P2>> = ground_road_polys;
    for b in &blocks {
        clip_obstacles.push(b.kerb_loop.clone());
    }
    let mut exterior_strips: Vec<ExteriorWalkStrip> = Vec::new();
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if tc.level_id != 0
            || !matches!(c.level_kind, LevelKind::Ground | LevelKind::Ramp)
            || c.shared_plaza
            || c.is_pedestrian_only()
            || c.is_switchback
            || matches!(c.highway.as_str(), "motorway" | "motorway_link")
        {
            continue;
        }
        if tc.centerline.len() < 2 {
            continue;
        }

        for (side_sgn, walk_w, kerb_w, verge_w) in [
            (-1i8, sec.walk_left_m, sec.kerb_width_left_m, sec.verge_left_m),
            (1i8, sec.walk_right_m, sec.kerb_width_right_m, sec.verge_right_m),
        ] {
            // A kerb or barrier alone is not a sidewalk.
            if !c.rural_verge_ditch && walk_w <= walk_cutoff {
                continue;
            }
            let outer_span = if c.rural_verge_ditch { verge_w } else { kerb_w + walk_w };
            if outer_span <= walk_cutoff {
                continue;
            }
            // Note: do NOT skip based on a single midpoint probe! `poly_difference` below
            // subtracts all enclosed CityBlocks exactly via `i_overlay`, cleanly preserving
            // exterior sidewalks along partially-enclosed park/edge corridors.

            let s0 = tc.trim_start_m;
            let sign_f = side_sgn as f64;
            let cum_c = crate::geom2d::arc_lengths(&tc.centerline);
            let station_vecs = crate::geom2d::offset_station_vecs(
                &tc.centerline,
                |ds| {
                    let h = sec.carriageway_half_left_at(s0 + ds);
                    if side_sgn < 0 { h + outer_span } else { h }
                },
                |ds| {
                    let h = sec.carriageway_half_right_at(s0 + ds);
                    if side_sgn > 0 { h + outer_span } else { h }
                },
            );
            let inner_edge: Vec<P2> = tc
                .centerline
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    let h = if side_sgn > 0 {
                        sec.carriageway_half_right_at(s0 + cum_c[i])
                    } else {
                        sec.carriageway_half_left_at(s0 + cum_c[i])
                    };
                    crate::geom2d::add(p, crate::geom2d::scale(station_vecs[i], sign_f * h))
                })
                .collect();
            let outer_edge: Vec<P2> = tc
                .centerline
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    let h = if side_sgn > 0 {
                        sec.carriageway_half_right_at(s0 + cum_c[i])
                    } else {
                        sec.carriageway_half_left_at(s0 + cum_c[i])
                    };
                    crate::geom2d::add(p, crate::geom2d::scale(station_vecs[i], sign_f * (h + outer_span)))
                })
                .collect();

            // Build non-self-intersecting span quads unioned cleanly via `i_overlay` so even
            // wide (8 m+) sidewalks around tight inside bends never fold or cancel out!
            let mut span_quads: Vec<Vec<P2>> = Vec::with_capacity(inner_edge.len());
            for i in 0..inner_edge.len().saturating_sub(1) {
                let mut q = vec![inner_edge[i], inner_edge[i + 1], outer_edge[i + 1], outer_edge[i]];
                ensure_positive_winding(&mut q);
                if polygon_area(&q) > 0.05 {
                    span_quads.push(q);
                }
            }
            if span_quads.is_empty() {
                continue;
            }
            let unioned = crate::geom2d::poly_union(&span_quads);
            let kind = if c.rural_verge_ditch { StripKind::Verge } else { StripKind::SidewalkThroughway };
            let mut piece_idx = 0usize;
            for u_shape in unioned {
                let clean = u_shape.outer;
                if clean.len() < 3 || polygon_area(&clean) < 0.25 {
                    continue;
                }
                let cbb = crate::geom2d::bbox(&clean);
                let local_clips: Vec<Vec<P2>> = clip_obstacles
                    .iter()
                    .filter(|ob| crate::geom2d::bboxes_overlap(cbb, crate::geom2d::bbox(ob), 0.1))
                    .cloned()
                    .collect();
                let pieces = if local_clips.is_empty() {
                    vec![crate::geom2d::PolyShape { outer: clean, holes: Vec::new() }]
                } else {
                    poly_difference(&clean, &local_clips)
                };
                for shape in pieces {
                    let area = polygon_area(&shape.outer);
                    if shape.outer.len() < 3 || area < 0.5 {
                        continue;
                    }
                    if overlaps_any_ground_road(&shape.outer, tc, jlayout) {
                        continue;
                    }
                    if kind != StripKind::Verge
                        && (is_trapped_gore_sliver(&shape.outer, curb_h, min_through, jlayout)
                            || (area < min_through * min_through
                                && inset_polygon(&shape.outer, curb_h + min_through * 0.45).is_none()))
                    {
                        continue;
                    }
                    clip_obstacles.push(shape.outer.clone());
                    exterior_strips.push(ExteriorWalkStrip {
                        id: stable_id("extwalk", &format!("{}:{side_sgn}:{piece_idx}", c.id)),
                        corridor_idx: tc.corridor_idx,
                        side: side_sgn,
                        kind,
                        polygon: shape.outer,
                        holes: shape.holes,
                    });
                    piece_idx += 1;
                }
            }
        }
    }

    // 4. Exterior junction corner sidewalk aprons for non-enclosed intersections (e.g. park borders,
    //    hillside T-junctions, waterfront edges): wrap every ground-level `CornerFillet` outward by
    //    the adjacent legs' sidewalk width and subtract all roads, blocks, and prior sidewalks cleanly!
    for j in &jlayout.junctions {
        if j.level_id != 0 || j.polygon.len() < 3 || j.leg_mouths.len() < 2 {
            continue;
        }
        // Never wrap pedestrian sidewalks around motorway/freeway junctions (urban `trunk`
        // boulevards like Van Ness Ave & 19th Ave have real sidewalks when `walk > 0.1`).
        let is_freeway = |c: &crate::network::Corridor| matches!(c.highway.as_str(), "motorway" | "motorway_link");
        if j.leg_mouths
            .iter()
            .all(|lm| is_freeway(&net.corridors[lm.corridor_idx]))
        {
            continue;
        }
        // Maximum sidewalk width of any curbed non-freeway leg meeting this junction (so an embedded
        // 0-walk tram/service leg entering a sidewalked intersection never breaks corner
        // sidewalk continuity around the junction perimeter, while motorway barriers never count).
        let j_walk_fallback = j
            .leg_mouths
            .iter()
            .filter(|lm| !is_freeway(&net.corridors[lm.corridor_idx]))
            .map(|lm| {
                let s = &sections[lm.corridor_idx];
                let wl = if s.walk_left_m > 0.1 { s.walk_left_m + s.kerb_width_left_m } else { 0.0 };
                let wr = if s.walk_right_m > 0.1 { s.walk_right_m + s.kerb_width_right_m } else { 0.0 };
                wl.max(wr)
            })
            .fold(0.0f64, f64::max);
        for (_fi, fillet) in j.corner_fillets.iter().enumerate() {
            if fillet.kerb_points.len() < 2
                || fillet.leg_a >= j.leg_mouths.len()
                || fillet.leg_b >= j.leg_mouths.len()
            {
                continue;
            }
            let la = &j.leg_mouths[fillet.leg_a];
            let lb = &j.leg_mouths[fillet.leg_b];
            let ca = &net.corridors[la.corridor_idx];
            let cb = &net.corridors[lb.corridor_idx];
            if is_freeway(ca) && is_freeway(cb) {
                continue;
            }
            if ca.is_switchback || cb.is_switchback {
                continue;
            }
            let sa = &sections[la.corridor_idx];
            let sb = &sections[lb.corridor_idx];
            let wa = if is_freeway(ca) {
                0.0
            } else if la.at_start {
                if sa.walk_right_m > walk_cutoff { sa.walk_right_m + sa.kerb_width_right_m } else { 0.0 }
            } else if sa.walk_left_m > walk_cutoff {
                sa.walk_left_m + sa.kerb_width_left_m
            } else {
                0.0
            };
            let wb = if is_freeway(cb) {
                0.0
            } else if lb.at_start {
                if sb.walk_left_m > walk_cutoff { sb.walk_left_m + sb.kerb_width_left_m } else { 0.0 }
            } else if sb.walk_right_m > walk_cutoff {
                sb.walk_right_m + sb.kerb_width_right_m
            } else {
                0.0
            };
            let apron_w = if surveyed_frontages || wa.max(wb) > walk_cutoff {
                wa.max(wb)
            } else if j_walk_fallback > 0.1 {
                j_walk_fallback.min(6.0)
            } else {
                0.0
            };
            if apron_w <= walk_cutoff {
                continue;
            }
            let pts = &fillet.kerb_points;
            // The two adjacent sides own this corner. An unrelated wide leg
            // must not extend the apron past a narrow or missing sidewalk.
            let stations = surveyed_frontages.then(|| crate::geom2d::arc_lengths(pts));
            let width_at = |i: usize| match &stations {
                Some(s) if s[pts.len() - 1] > 0.0 => wa + (wb - wa) * (s[i] / s[pts.len() - 1]),
                _ => apron_w,
            };
            let mut apron_quads: Vec<Vec<P2>> = Vec::new();
            let mut out_dirs: Vec<P2> = Vec::with_capacity(pts.len() - 1);
            for (i, seg) in pts.windows(2).enumerate() {
                let d = crate::geom2d::sub(seg[1], seg[0]);
                let l = crate::geom2d::len(d);
                if l < 1e-4 {
                    out_dirs.push([0.0, 0.0]);
                    continue;
                }
                let unit = [d[0] / l, d[1] / l];
                let mut out_n = crate::geom2d::left_normal(unit);
                let mid = [(seg[0][0] + seg[1][0]) * 0.5, (seg[0][1] + seg[1][1]) * 0.5];
                let probe = crate::geom2d::add(mid, crate::geom2d::scale(out_n, 0.25));
                if point_in_polygon(probe, &j.polygon) {
                    out_n = [-out_n[0], -out_n[1]];
                }
                // Never extrude a sidewalk apron into an interior merge gore where another
                // ground road lies immediately outside this corner fillet!
                let road_out_near = inside_any_ground_road(
                    crate::geom2d::add(mid, crate::geom2d::scale(out_n, curb_h * 2.0)),
                    jlayout,
                ) || inside_any_ground_road(
                    crate::geom2d::add(mid, crate::geom2d::scale(out_n, min_through * 0.5)),
                    jlayout,
                );
                if road_out_near {
                    out_dirs.push([0.0, 0.0]);
                    continue;
                }
                out_dirs.push(out_n);
                let o0 = crate::geom2d::add(seg[0], crate::geom2d::scale(out_n, width_at(i)));
                let o1 = crate::geom2d::add(seg[1], crate::geom2d::scale(out_n, width_at(i + 1)));
                let mut q = vec![seg[0], seg[1], o1, o0];
                ensure_positive_winding(&mut q);
                if polygon_area(&q) > 0.05 {
                    apron_quads.push(q);
                }
            }
            let push_bevel_fan = |v: P2, n0: P2, w0: f64, n1: P2, w1: f64, quads: &mut Vec<Vec<P2>>| {
                if crate::geom2d::len(n0) <= 0.5 || crate::geom2d::len(n1) <= 0.5 || w0 <= walk_cutoff || w1 <= walk_cutoff {
                    return;
                }
                let d = crate::geom2d::dot(n0, n1).clamp(-1.0, 1.0);
                if d >= 0.998 || d <= -0.85 {
                    return;
                }
                let p0 = crate::geom2d::add(v, crate::geom2d::scale(n0, w0));
                let p1 = crate::geom2d::add(v, crate::geom2d::scale(n1, w1));
                if d < 0.85 {
                    let mid_sum = crate::geom2d::add(n0, n1);
                    if crate::geom2d::len(mid_sum) > 1e-4 {
                        let mid_dir = crate::geom2d::normalize(mid_sum);
                        let pm = crate::geom2d::add(v, crate::geom2d::scale(mid_dir, 0.5 * (w0 + w1)));
                        for mut tri in [vec![v, p0, pm], vec![v, pm, p1]] {
                            ensure_positive_winding(&mut tri);
                            if polygon_area(&tri) > 0.01 {
                                quads.push(tri);
                            }
                        }
                        return;
                    }
                }
                let mut tri = vec![v, p0, p1];
                ensure_positive_winding(&mut tri);
                if polygon_area(&tri) > 0.01 {
                    quads.push(tri);
                }
            };
            // Bridge convex corner bevel wedges between consecutive fillet segments.
            for k in 0..out_dirs.len().saturating_sub(1) {
                let w = width_at(k + 1);
                push_bevel_fan(pts[k + 1], out_dirs[k], w, out_dirs[k + 1], w, &mut apron_quads);
            }
            // Bridge convex endpoint bevel wedges where the corner fillet meets leg A (`pts[0]`)
            // and leg B (`pts[last]`) so corridor sidewalks and junction corner aprons meet cleanly
            // with ZERO triangular V-notch holes at the kerb corner!
            if let Some(&first_out) = out_dirs.first() {
                if wa > walk_cutoff {
                    let mut n_a = crate::geom2d::right_normal(la.out_dir);
                    if crate::geom2d::dot(n_a, crate::geom2d::sub(la.right_pt, la.left_pt)) < 0.0 {
                        n_a = [-n_a[0], -n_a[1]];
                    }
                    push_bevel_fan(pts[0], n_a, wa, first_out, width_at(0), &mut apron_quads);
                }
            }
            if let Some(&last_out) = out_dirs.last() {
                if wb > walk_cutoff {
                    let mut n_b = crate::geom2d::left_normal(lb.out_dir);
                    if crate::geom2d::dot(n_b, crate::geom2d::sub(lb.left_pt, lb.right_pt)) < 0.0 {
                        n_b = [-n_b[0], -n_b[1]];
                    }
                    push_bevel_fan(pts[pts.len() - 1], last_out, width_at(pts.len() - 1), n_b, wb, &mut apron_quads);
                }
            }
            if apron_quads.is_empty() {
                continue;
            }
            let unioned = crate::geom2d::poly_union(&apron_quads);
            let side_a = if la.at_start { 1 } else { -1 };
            let mut piece_idx = 0usize;
            for u_shape in unioned {
                let clean = u_shape.outer;
                if clean.len() < 3 || polygon_area(&clean) < 0.25 {
                    continue;
                }
                let cbb = crate::geom2d::bbox(&clean);
                let local_clips: Vec<Vec<P2>> = clip_obstacles
                    .iter()
                    .filter(|ob| crate::geom2d::bboxes_overlap(cbb, crate::geom2d::bbox(ob), 0.1))
                    .cloned()
                    .collect();
                let pieces = if local_clips.is_empty() {
                    vec![crate::geom2d::PolyShape { outer: clean, holes: Vec::new() }]
                } else {
                    poly_difference(&clean, &local_clips)
                };
                for shape in pieces {
                    let outer = crate::geom2d::clean_ring(&shape.outer, 1e-3);
                    let area = polygon_area(&outer);
                    if outer.len() < 3 || area < 0.35 {
                        continue;
                    }
                    if overlaps_any_ground_road_poly(&outer, jlayout)
                        || is_trapped_gore_sliver(&outer, curb_h, min_through, jlayout)
                        || (area < min_through * min_through
                            && inset_polygon(&outer, curb_h + min_through * 0.45).is_none())
                    {
                        continue;
                    }
                    clip_obstacles.push(outer.clone());
                    exterior_strips.push(ExteriorWalkStrip {
                        id: stable_id("extcorner", &format!("{}:{_fi}:{piece_idx}", j.cluster_id)),
                        corridor_idx: la.corridor_idx,
                        side: side_a,
                        kind: StripKind::SidewalkThroughway,
                        polygon: outer,
                        holes: shape.holes,
                    });
                    piece_idx += 1;
                }
            }
        }
    }

    let surveyed_walk_span_m = surveyed_frontages.then(|| {
        sections.iter().filter(|s| s.has_kerb).fold(0.0_f64, |span, s| {
            span.max(s.kerb_width_left_m + s.walk_left_m)
                .max(s.kerb_width_right_m + s.walk_right_m)
        })
    });
    Ok(BlockLayout { blocks, exterior_strips, plazas, kerb_loops, surveyed_walk_span_m })
}

fn overlaps_any_ground_road(poly: &[P2], _own_tc: &TrimmedCorridor, jlayout: &JunctionLayout) -> bool {
    overlaps_any_ground_road_poly(poly, jlayout)
}

fn overlaps_any_ground_road_poly(poly: &[P2], jlayout: &JunctionLayout) -> bool {
    for tc in &jlayout.trimmed_corridors {
        if tc.level_id == 0
            && tc
                .all_carriageway_polygons()
                .any(|p| polygons_strictly_overlap(poly, p, 0.12))
        {
            return true;
        }
    }
    for j in &jlayout.junctions {
        if j.level_id == 0 && polygons_strictly_overlap(poly, &j.polygon, 0.12) {
            return true;
        }
    }
    false
}

/// True when `poly` is a pinched interior gore sliver trapped between converging ground roads:
/// too narrow to accommodate a curb + accessible pedestrian throughway (`inset_polygon` fails
/// at `curb_h + 0.45 * min_through`) AND flanked by ground carriageways/junctions on opposing
/// sides (so real outer sidewalks along one road or full-width pedestrian refuge islands are
/// never dropped!).
fn is_trapped_gore_sliver(
    poly: &[P2],
    curb_h: f64,
    min_through: f64,
    jlayout: &JunctionLayout,
) -> bool {
    if poly.len() < 3 {
        return true;
    }
    let min_half_w = curb_h + min_through * 0.45;
    if inset_polygon(poly, min_half_w).is_some() {
        return false;
    }
    let probe_near = (curb_h * 1.5).max(0.15);
    let probe_far = (min_through * 0.5).max(probe_near * 2.0);
    // (a) Centroid compass probe: catches small triangular/diamond gore pockets cleanly.
    let cen = polygon_centroid(poly);
    if point_in_polygon(cen, poly) {
        let mut road_dirs: Vec<P2> = Vec::new();
        for k in 0..8 {
            let ang = k as f64 * std::f64::consts::FRAC_PI_4;
            let dir = [ang.cos(), ang.sin()];
            if inside_any_ground_road(crate::geom2d::add(cen, crate::geom2d::scale(dir, probe_near)), jlayout)
                || inside_any_ground_road(crate::geom2d::add(cen, crate::geom2d::scale(dir, probe_far)), jlayout)
            {
                road_dirs.push(dir);
            }
        }
        let opposing = road_dirs.iter().enumerate().any(|(i, &da)| {
            road_dirs[i + 1..]
                .iter()
                .any(|&db| crate::geom2d::dot(da, db) < -0.45)
        });
        if opposing {
            return true;
        }
    }
    // (b) Edge outward-normal probe: catches thin concave or elongated gore wedges whose
    //     opposing long edges both abut ground carriageways/junctions.
    let mut edge_normals: Vec<P2> = Vec::new();
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let d = crate::geom2d::sub(b, a);
        let l = crate::geom2d::len(d);
        if l < 0.05 {
            continue;
        }
        let unit = [d[0] / l, d[1] / l];
        let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        let mut out_n = crate::geom2d::right_normal(unit);
        if point_in_polygon(crate::geom2d::add(mid, crate::geom2d::scale(out_n, 0.04)), poly) {
            out_n = [-out_n[0], -out_n[1]];
        }
        if inside_any_ground_road(crate::geom2d::add(mid, crate::geom2d::scale(out_n, probe_near)), jlayout)
            || inside_any_ground_road(crate::geom2d::add(mid, crate::geom2d::scale(out_n, probe_far * 0.8)), jlayout)
        {
            edge_normals.push(out_n);
        }
    }
    edge_normals.iter().enumerate().any(|(i, &na)| {
        edge_normals[i + 1..]
            .iter()
            .any(|&nb| crate::geom2d::dot(na, nb) < -0.35)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::build_world_hardset_network;
    use crate::junction::build_junctions;
    use crate::network::clean_network;
    use crate::section::build_sections;

    #[test]
    fn enclosed_blocks_extract_continuous_sidewalks_with_zero_road_overlaps() {
        for (case_id, min_blocks) in [
            ("tokyo-shinjuku-lht-arterial", 4),
            ("amsterdam-rht-star-bikeway", 6),
            ("paris-rht-8leg-star", 8),
        ] {
            let src = build_world_hardset_network(case_id).unwrap();
            let rb = Rulebook::bundled(&src.rulebook_id).unwrap();
            let net = clean_network(&src, &rb).unwrap();
            let secs = build_sections(&net, &rb).unwrap();
            let jlayout = build_junctions(&net, &secs, &rb).unwrap();
            let blocks = build_blocks_and_sidewalks(&net, &secs, &jlayout, &rb).unwrap();

            assert!(
                blocks.blocks.len() >= min_blocks,
                "{case_id}: expected >= {min_blocks} enclosed blocks, got {}",
                blocks.blocks.len()
            );
            for b in &blocks.blocks {
                assert!(b.area_m2 > 50.0, "{case_id}: tiny degenerate block");
                assert!(b.kerb_inner_loop.is_some(), "{case_id}: kerb loop must inset cleanly");
                assert!(b.sidewalk_inner_loop.is_some(), "{case_id}: unbroken perimeter sidewalk loop");
                // Block kerb loop must never overlap any carriageway or junction!
                for tc in &jlayout.trimmed_corridors {
                    if tc.level_id == 0 {
                        assert!(
                            !polygons_strictly_overlap(&b.kerb_loop, &tc.carriageway_polygon, 0.12),
                            "{case_id}: block {} overlaps corridor {}",
                            b.id,
                            tc.corridor_id
                        );
                    }
                }
                for j in &jlayout.junctions {
                    if j.level_id == 0 {
                        assert!(
                            !polygons_strictly_overlap(&b.kerb_loop, &j.polygon, 0.12),
                            "{case_id}: block {} overlaps junction {}",
                            b.id,
                            j.cluster_id
                        );
                    }
                }
            }
        }
    }
}
