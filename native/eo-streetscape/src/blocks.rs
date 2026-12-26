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
    /// Optional raised interior landscaped/planted bed inside an elongated boulevard median
    /// island (inset from the curb perimeter + paved concrete intersection noses; zero overlap
    /// with the outer concrete apron).
    #[serde(default)]
    pub planted_median_bed: Option<Vec<P2>>,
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

/// Clip a 2D polygon against half-plane `eval(p) >= 0` (Sutherland-Hodgman).
fn clip_ring_halfplane_2d(poly: &[P2], eval: impl Fn(P2) -> f64) -> Vec<P2> {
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
                out.push([prev[0] + (curr[0] - prev[0]) * t, prev[1] + (curr[1] - prev[1]) * t]);
            }
            out.push(curr);
        } else if in_prev {
            let denom = d_prev - d_curr;
            let t = if denom.abs() > 1e-12 { (d_prev / denom).clamp(0.0, 1.0) } else { 0.5 };
            out.push([prev[0] + (curr[0] - prev[0]) * t, prev[1] + (curr[1] - prev[1]) * t]);
        }
        prev = curr;
        d_prev = d_curr;
    }
    out
}

/// Extract an interior planted landscape bed inside an elongated boulevard median island
/// (leaving a continuous concrete curb apron around the perimeter and paved concrete noses at
/// both intersection ends). Dimensions are strictly supplied from `Rulebook`.
fn build_planted_median_bed(
    kerb_inner: &[P2],
    edge_apron_m: f64,
    nose_pad_m: f64,
) -> Option<Vec<P2>> {
    let bed_base = inset_polygon(kerb_inner, edge_apron_m)?;
    if bed_base.len() < 3 || polygon_area(&bed_base) < 10.0 {
        return None;
    }
    // Find principal longitudinal axis from farthest vertex pair on `bed_base`.
    let mut best_d2 = 0.0f64;
    let mut best_pair = (bed_base[0], bed_base[1]);
    for i in 0..bed_base.len() {
        for j in (i + 1)..bed_base.len() {
            let dx = bed_base[j][0] - bed_base[i][0];
            let dz = bed_base[j][1] - bed_base[i][1];
            let d2 = dx * dx + dz * dz;
            if d2 > best_d2 {
                best_d2 = d2;
                best_pair = (bed_base[i], bed_base[j]);
            }
        }
    }
    let span = best_d2.sqrt();
    if span <= nose_pad_m * 3.0 {
        return None;
    }
    let axis = [
        (best_pair.1[0] - best_pair.0[0]) / span,
        (best_pair.1[1] - best_pair.0[1]) / span,
    ];
    let (mut p_min, mut p_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in &bed_base {
        let s = p[0] * axis[0] + p[1] * axis[1];
        p_min = p_min.min(s);
        p_max = p_max.max(s);
    }
    let lo = p_min + nose_pad_m;
    let hi = p_max - nose_pad_m;
    if hi <= lo + 2.0 {
        return None;
    }
    let c1 = clip_ring_halfplane_2d(&bed_base, |p| (p[0] * axis[0] + p[1] * axis[1]) - lo);
    let mut clean = clip_ring_halfplane_2d(&c1, |p| hi - (p[0] * axis[0] + p[1] * axis[1]));
    ensure_positive_winding(&mut clean);
    if clean.len() < 3 || polygon_area(&clean) < 10.0 {
        return None;
    }
    Some(clean)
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

/// Precomputed ground road AABBs for fast O(1)-culled point-in-road and overlap checks in S4.
struct GroundRoadIndex<'a> {
    corrs: Vec<((P2, P2), &'a [P2])>,
    juncs: Vec<((P2, P2), &'a [P2], &'a [Vec<P2>])>,
}

impl<'a> GroundRoadIndex<'a> {
    fn build(jlayout: &'a JunctionLayout) -> Self {
        let mut corrs = Vec::new();
        for tc in &jlayout.trimmed_corridors {
            if tc.level_id == 0 {
                for p in tc.all_carriageway_polygons() {
                    corrs.push((crate::geom2d::bbox(p), p.as_slice()));
                }
            }
        }
        let mut juncs = Vec::new();
        for j in &jlayout.junctions {
            if j.level_id == 0 && j.polygon.len() >= 3 {
                juncs.push((crate::geom2d::bbox(&j.polygon), j.polygon.as_slice(), j.holes.as_slice()));
            }
        }
        Self { corrs, juncs }
    }

    fn contains(&self, p: P2) -> bool {
        for &((mn, mx), poly) in &self.corrs {
            if p[0] >= mn[0] && p[0] <= mx[0] && p[1] >= mn[1] && p[1] <= mx[1] && point_in_polygon(p, poly) {
                return true;
            }
        }
        for &((mn, mx), poly, holes) in &self.juncs {
            if p[0] >= mn[0] && p[0] <= mx[0] && p[1] >= mn[1] && p[1] <= mx[1] && point_in_polygon(p, poly) {
                if !holes.iter().any(|h| point_in_polygon(p, h)) {
                    return true;
                }
            }
        }
        false
    }

    fn overlaps(&self, poly: &[P2], pbb: (P2, P2)) -> bool {
        for &(rbb, rpoly) in &self.corrs {
            if crate::geom2d::bboxes_overlap(pbb, rbb, 0.0) && polygons_strictly_overlap(poly, rpoly, 0.12) {
                return true;
            }
        }
        for &(rbb, rpoly, _) in &self.juncs {
            if crate::geom2d::bboxes_overlap(pbb, rbb, 0.0) && polygons_strictly_overlap(poly, rpoly, 0.12) {
                return true;
            }
        }
        false
    }
}

/// Pre-computed station-varying outer walk or rural verge ribbon along one side of a corridor.
struct SideRibbon {
    corridor_idx: usize,
    corridor_id: u64,
    side: i8,
    kind: StripKind,
    polys: Vec<Vec<P2>>,
    bbox: (P2, P2),
}

/// Pre-computed continuous mitered corner apron around one junction `CornerFillet`.
struct CornerApron {
    cluster_id: u64,
    fillet_idx: usize,
    corridor_idx: usize,
    side_a: i8,
    kind: StripKind,
    polys: Vec<Vec<P2>>,
    bbox: (P2, P2),
}

fn build_corridor_side_ribbon(
    tc: &TrimmedCorridor,
    c: &crate::network::Corridor,
    sec: &CorridorSection,
    side_sgn: i8,
    inner_pad_m: f64,
    surveyed_frontages: bool,
) -> Option<SideRibbon> {
    if tc.level_id != 0
        || !matches!(c.level_kind, LevelKind::Ground | LevelKind::Ramp)
        || c.shared_plaza
        || c.is_pedestrian_only()
        || c.is_switchback
        || matches!(c.highway.as_str(), "motorway" | "motorway_link")
        || tc.centerline.len() < 2
    {
        return None;
    }

    let s0 = tc.trim_start_m;
    let sign_f = side_sgn as f64;
    let kerb_w = if side_sgn > 0 {
        sec.kerb_width_right_m
    } else {
        sec.kerb_width_left_m
    };

    let span_at_abs = |s_abs: f64| -> f64 {
        if c.rural_verge_ditch {
            if side_sgn > 0 {
                sec.verge_right_at(s_abs)
            } else {
                sec.verge_left_at(s_abs)
            }
        } else {
            let w = if side_sgn > 0 {
                sec.walk_right_at(s_abs)
            } else {
                sec.walk_left_at(s_abs)
            };
            let min_w = if surveyed_frontages { 0.0 } else { 0.02 };
            if w > min_w { kerb_w + w } else { 0.0 }
        }
    };

    // Densify centerline inside any active `walk_tapers` so smoothstep sidewalk/verge tapers
    // render cleanly even on straight 2-vertex corridors.
    let base_cum = crate::geom2d::arc_lengths(&tc.centerline);
    let trimmed_len = *base_cum.last().unwrap_or(&0.0);
    let pts: Vec<P2> = if sec.walk_tapers.is_empty() || trimmed_len < 0.2 {
        tc.centerline.clone()
    } else {
        let s1 = s0 + trimmed_len;
        let mut stations = base_cum.clone();
        for wt in &sec.walk_tapers {
            let lo = wt.s_start.max(s0);
            let hi = wt.s_end.min(s1);
            if hi <= lo + 0.05 {
                continue;
            }
            for k in 0..=6 {
                let s_abs = lo + (hi - lo) * (k as f64 / 6.0);
                stations.push((s_abs - s0).clamp(0.0, trimmed_len));
            }
        }
        stations.sort_by(|a, b| a.total_cmp(b));
        let mut merged: Vec<f64> = Vec::with_capacity(stations.len());
        for ds in stations {
            if merged.last().is_none_or(|&prev| ds - prev > 0.12) {
                merged.push(ds);
            }
        }
        if merged.last().is_none_or(|&last| trimmed_len - last > 1e-4) {
            merged.push(trimmed_len);
        } else if let Some(last) = merged.last_mut() {
            *last = trimmed_len;
        }
        merged
            .into_iter()
            .map(|ds| {
                if ds <= 1e-6 {
                    tc.centerline[0]
                } else if ds >= trimmed_len - 1e-6 {
                    *tc.centerline.last().unwrap()
                } else {
                    crate::geom2d::sample_polyline(&tc.centerline, &base_cum, ds).0
                }
            })
            .collect()
    };

    let cum_c = crate::geom2d::arc_lengths(&pts);
    let max_span = cum_c
        .iter()
        .map(|&ds| span_at_abs(s0 + ds))
        .fold(0.0f64, f64::max);
    let walk_cutoff = if surveyed_frontages { 0.0 } else { 0.1 };
    if max_span <= walk_cutoff {
        return None;
    }

    let station_vecs = crate::geom2d::offset_station_vecs(
        &pts,
        |ds| {
            let h = sec.carriageway_half_left_at(s0 + ds);
            if side_sgn < 0 { h + span_at_abs(s0 + ds) } else { h }
        },
        |ds| {
            let h = sec.carriageway_half_right_at(s0 + ds);
            if side_sgn > 0 { h + span_at_abs(s0 + ds) } else { h }
        },
    );

    let mut inner_edge: Vec<P2> = Vec::with_capacity(pts.len());
    let mut outer_edge: Vec<P2> = Vec::with_capacity(pts.len());
    let mut spans: Vec<f64> = Vec::with_capacity(pts.len());
    for (i, &p) in pts.iter().enumerate() {
        let s_abs = s0 + cum_c[i];
        let h = if side_sgn > 0 {
            sec.carriageway_half_right_at(s_abs)
        } else {
            sec.carriageway_half_left_at(s_abs)
        };
        let sp = span_at_abs(s_abs);
        spans.push(sp);
        let pad = inner_pad_m.min(h * 0.45);
        inner_edge.push(crate::geom2d::add(
            p,
            crate::geom2d::scale(station_vecs[i], sign_f * (h - pad).max(0.0)),
        ));
        outer_edge.push(crate::geom2d::add(
            p,
            crate::geom2d::scale(station_vecs[i], sign_f * (h + sp)),
        ));
    }

    let mut span_quads: Vec<Vec<P2>> = Vec::with_capacity(inner_edge.len());
    for i in 0..inner_edge.len().saturating_sub(1) {
        if spans[i] <= 0.02 && spans[i + 1] <= 0.02 {
            continue;
        }
        let mut q = vec![inner_edge[i], inner_edge[i + 1], outer_edge[i + 1], outer_edge[i]];
        ensure_positive_winding(&mut q);
        if polygon_area(&q) > 0.02 {
            span_quads.push(q);
        }
    }
    if span_quads.is_empty() {
        return None;
    }
    let polys: Vec<Vec<P2>> = if span_quads.len() == 1 {
        span_quads
            .into_iter()
            .filter(|p| p.len() >= 3 && polygon_area(p) >= 0.15)
            .collect()
    } else {
        crate::geom2d::poly_union(&span_quads)
            .into_iter()
            .map(|s| s.outer)
            .filter(|p| p.len() >= 3 && polygon_area(p) >= 0.15)
            .collect()
    };
    if polys.is_empty() {
        return None;
    }
    let mut mn = [f64::INFINITY, f64::INFINITY];
    let mut mx = [f64::NEG_INFINITY, f64::NEG_INFINITY];
    for poly in &polys {
        let (a, b) = crate::geom2d::bbox(poly);
        mn[0] = mn[0].min(a[0]);
        mn[1] = mn[1].min(a[1]);
        mx[0] = mx[0].max(b[0]);
        mx[1] = mx[1].max(b[1]);
    }
    let kind = if c.rural_verge_ditch {
        StripKind::Verge
    } else {
        StripKind::SidewalkThroughway
    };
    Some(SideRibbon {
        corridor_idx: tc.corridor_idx,
        corridor_id: c.id,
        side: side_sgn,
        kind,
        polys,
        bbox: (mn, mx),
    })
}

/// Build ONE continuous mitered offset polygon along a junction `CornerFillet`, smoothly
/// interpolating walk/verge width from leg A to leg B with ZERO `d >= 0.998` chord gaps
/// and full support for both curbed sidewalks and rural `StripKind::Verge` corners!
fn build_continuous_corner_apron(
    j: &crate::junction::JunctionArea,
    fillet_idx: usize,
    fillet: &crate::junction::CornerFillet,
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    j_walk_fallback: f64,
    j_verge_fallback: f64,
    inner_pad_m: f64,
    surveyed_frontages: bool,
) -> Option<CornerApron> {
    if fillet.kerb_points.len() < 2
        || fillet.leg_a >= j.leg_mouths.len()
        || fillet.leg_b >= j.leg_mouths.len()
    {
        return None;
    }
    let is_freeway = |c: &crate::network::Corridor| matches!(c.highway.as_str(), "motorway" | "motorway_link");
    let la = &j.leg_mouths[fillet.leg_a];
    let lb = &j.leg_mouths[fillet.leg_b];
    let ca = &net.corridors[la.corridor_idx];
    let cb = &net.corridors[lb.corridor_idx];
    if (is_freeway(ca) && is_freeway(cb)) || (ca.is_switchback && cb.is_switchback) {
        return None;
    }
    let sa_sec = &sections[la.corridor_idx];
    let sb_sec = &sections[lb.corridor_idx];
    let tc_a = &jlayout.trimmed_corridors[la.corridor_idx];
    let tc_b = &jlayout.trimmed_corridors[lb.corridor_idx];
    let s_a = if la.at_start {
        tc_a.trim_start_m
    } else {
        (ca.length() - tc_a.trim_end_m).max(0.0)
    };
    let s_b = if lb.at_start {
        tc_b.trim_start_m
    } else {
        (cb.length() - tc_b.trim_end_m).max(0.0)
    };

    let walk_cutoff = if surveyed_frontages { 0.0 } else { 0.1 };
    // Outward-right of leg A -> corridor-right if `at_start`, corridor-left if `!at_start`.
    let walk_a = if is_freeway(ca) || ca.rural_verge_ditch || ca.is_switchback {
        0.0
    } else if la.at_start {
        let w = sa_sec.walk_right_at(s_a);
        if w > walk_cutoff { w + sa_sec.kerb_width_right_m } else { 0.0 }
    } else {
        let w = sa_sec.walk_left_at(s_a);
        if w > walk_cutoff { w + sa_sec.kerb_width_left_m } else { 0.0 }
    };
    let verge_a = if ca.rural_verge_ditch {
        if la.at_start {
            sa_sec.verge_right_at(s_a)
        } else {
            sa_sec.verge_left_at(s_a)
        }
    } else {
        0.0
    };

    // Outward-left of leg B -> corridor-left if `at_start`, corridor-right if `!at_start`.
    let walk_b = if is_freeway(cb) || cb.rural_verge_ditch || cb.is_switchback {
        0.0
    } else if lb.at_start {
        let w = sb_sec.walk_left_at(s_b);
        if w > walk_cutoff { w + sb_sec.kerb_width_left_m } else { 0.0 }
    } else {
        let w = sb_sec.walk_right_at(s_b);
        if w > walk_cutoff { w + sb_sec.kerb_width_right_m } else { 0.0 }
    };
    let verge_b = if cb.rural_verge_ditch {
        if lb.at_start {
            sb_sec.verge_left_at(s_b)
        } else {
            sb_sec.verge_right_at(s_b)
        }
    } else {
        0.0
    };

    let (kind, w_a, w_b) = if walk_a > walk_cutoff || walk_b > walk_cutoff {
        let wa = if surveyed_frontages || walk_a > walk_cutoff { walk_a } else { walk_b };
        let wb = if surveyed_frontages || walk_b > walk_cutoff { walk_b } else { walk_a };
        (StripKind::SidewalkThroughway, wa, wb)
    } else if verge_a > 0.1 || verge_b > 0.1 {
        let va = if verge_a > 0.1 { verge_a } else { verge_b };
        let vb = if verge_b > 0.1 { verge_b } else { verge_a };
        (StripKind::Verge, va, vb)
    } else if !surveyed_frontages && j.leg_mouths.len() >= 2 && j_walk_fallback > 0.1 {
        let fb = j_walk_fallback.min(6.0);
        (StripKind::SidewalkThroughway, fb, fb)
    } else if j.leg_mouths.len() >= 2 && j_verge_fallback > 0.1 {
        let fb = j_verge_fallback.min(6.0);
        (StripKind::Verge, fb, fb)
    } else {
        return None;
    };

    let mut pts = crate::geom2d::dedupe_polyline(&fillet.kerb_points, 1e-3);
    if pts.len() < 2 {
        return None;
    }
    // Preserve exact fillet endpoints so corner welds flush to leg A & leg B mouths.
    pts[0] = fillet.kerb_points[0];
    if let Some(last) = pts.last_mut() {
        *last = *fillet.kerb_points.last().unwrap();
    }
    let m = pts.len();

    // Compute per-segment unit outward normals pointing strictly OUT of `j.polygon`.
    let mut seg_n: Vec<P2> = Vec::with_capacity(m - 1);
    for seg in pts.windows(2) {
        let d = crate::geom2d::sub(seg[1], seg[0]);
        let l = crate::geom2d::len(d);
        if l < 1e-5 {
            seg_n.push([0.0, 0.0]);
            continue;
        }
        let unit = [d[0] / l, d[1] / l];
        let mut out_n = crate::geom2d::left_normal(unit);
        let mid = [0.5 * (seg[0][0] + seg[1][0]), 0.5 * (seg[0][1] + seg[1][1])];
        let in_pos = point_in_polygon(crate::geom2d::add(mid, crate::geom2d::scale(out_n, 0.04)), &j.polygon)
            || point_in_polygon(crate::geom2d::add(mid, crate::geom2d::scale(out_n, 0.20)), &j.polygon);
        let in_neg = point_in_polygon(crate::geom2d::sub(mid, crate::geom2d::scale(out_n, 0.04)), &j.polygon)
            || point_in_polygon(crate::geom2d::sub(mid, crate::geom2d::scale(out_n, 0.20)), &j.polygon);
        if in_pos && !in_neg {
            out_n = [-out_n[0], -out_n[1]];
        } else if !in_pos && !in_neg && crate::geom2d::dot(out_n, crate::geom2d::sub(mid, j.center)) < 0.0 {
            out_n = [-out_n[0], -out_n[1]];
        }
        seg_n.push(out_n);
    }
    // Fill any tiny zero normal from neighbor.
    for i in 0..seg_n.len() {
        if crate::geom2d::len(seg_n[i]) < 0.5 {
            if i > 0 && crate::geom2d::len(seg_n[i - 1]) > 0.5 {
                seg_n[i] = seg_n[i - 1];
            } else if i + 1 < seg_n.len() && crate::geom2d::len(seg_n[i + 1]) > 0.5 {
                seg_n[i] = seg_n[i + 1];
            }
        }
    }
    if seg_n.iter().all(|&n| crate::geom2d::len(n) < 0.5) {
        return None;
    }

    let cum = crate::geom2d::arc_lengths(&pts);
    let total_l = (*cum.last().unwrap_or(&0.0)).max(1e-6);
    let w_at = |i: usize| -> f64 {
        let t = (cum[i] / total_l).clamp(0.0, 1.0);
        w_a + (w_b - w_a) * t
    };

    // Compute continuous shared inner & outer miter vertices at EVERY fillet vertex so adjacent
    // quads share exact edges for ANY chord angle (including `dot >= 0.998`!).
    let mut in_pts: Vec<P2> = Vec::with_capacity(m);
    let mut out_in: Vec<P2> = vec![[0.0, 0.0]; m];
    let mut out_out: Vec<P2> = vec![[0.0, 0.0]; m];
    let mut sharp_fans: Vec<Vec<P2>> = Vec::new();

    for i in 0..m {
        let wi = w_at(i);
        if i == 0 {
            let n = seg_n[0];
            in_pts.push(crate::geom2d::sub(pts[0], crate::geom2d::scale(n, inner_pad_m)));
            let o = crate::geom2d::add(pts[0], crate::geom2d::scale(n, wi));
            out_in[0] = o;
            out_out[0] = o;
        } else if i + 1 == m {
            let n = seg_n[m - 2];
            in_pts.push(crate::geom2d::sub(pts[i], crate::geom2d::scale(n, inner_pad_m)));
            let o = crate::geom2d::add(pts[i], crate::geom2d::scale(n, wi));
            out_in[i] = o;
            out_out[i] = o;
        } else {
            let n0 = seg_n[i - 1];
            let n1 = seg_n[i];
            let bis = crate::geom2d::add(n0, n1);
            let bl = crate::geom2d::len(bis);
            if bl > 1e-5 {
                let u_bis = crate::geom2d::scale(bis, 1.0 / bl);
                let cos_half = crate::geom2d::dot(u_bis, n0);
                in_pts.push(crate::geom2d::sub(pts[i], crate::geom2d::scale(u_bis, inner_pad_m)));
                if cos_half >= 0.45 {
                    let miter = (1.0 / cos_half).min(2.2);
                    let o = crate::geom2d::add(pts[i], crate::geom2d::scale(u_bis, wi * miter));
                    out_in[i] = o;
                    out_out[i] = o;
                } else {
                    let o0 = crate::geom2d::add(pts[i], crate::geom2d::scale(n0, wi));
                    let om = crate::geom2d::add(pts[i], crate::geom2d::scale(u_bis, wi));
                    let o1 = crate::geom2d::add(pts[i], crate::geom2d::scale(n1, wi));
                    out_in[i] = o0;
                    out_out[i] = o1;
                    let anchor = in_pts[i];
                    for mut tri in [vec![anchor, o0, om], vec![anchor, om, o1]] {
                        ensure_positive_winding(&mut tri);
                        if polygon_area(&tri) > 1e-4 {
                            sharp_fans.push(tri);
                        }
                    }
                }
            } else {
                in_pts.push(crate::geom2d::sub(pts[i], crate::geom2d::scale(n0, inner_pad_m)));
                out_in[i] = crate::geom2d::add(pts[i], crate::geom2d::scale(n0, wi));
                out_out[i] = crate::geom2d::add(pts[i], crate::geom2d::scale(n1, wi));
            }
        }
    }

    let mut pieces: Vec<Vec<P2>> = Vec::with_capacity(m + sharp_fans.len() + 4);
    for i in 0..(m - 1) {
        let mut q = vec![in_pts[i], in_pts[i + 1], out_in[i + 1], out_out[i]];
        ensure_positive_winding(&mut q);
        if polygon_area(&q) > 1e-4 {
            pieces.push(q);
        }
    }
    pieces.extend(sharp_fans);

    // Endpoint weld fans bridging seamlessly to leg A and leg B corridor sidewalk outer edges
    // with ZERO `d >= 0.998` early-return gaps!
    let mut push_end_weld = |anchor: P2, v_kerb: P2, n_leg: P2, w_leg: f64, n_fil: P2, out_fil: P2| {
        if w_leg <= walk_cutoff || crate::geom2d::len(n_leg) < 0.5 || crate::geom2d::len(n_fil) < 0.5 {
            return;
        }
        let d = crate::geom2d::dot(n_leg, n_fil).clamp(-1.0, 1.0);
        if d <= -0.98 {
            return;
        }
        let p_leg = crate::geom2d::add(v_kerb, crate::geom2d::scale(n_leg, w_leg));
        if crate::geom2d::dist(p_leg, out_fil) < 1e-4 {
            return;
        }
        if d < 0.85 {
            let sum = crate::geom2d::add(n_leg, n_fil);
            if crate::geom2d::len(sum) > 1e-4 {
                let mid_n = crate::geom2d::normalize(sum);
                let p_mid = crate::geom2d::add(v_kerb, crate::geom2d::scale(mid_n, w_leg));
                for mut tri in [vec![anchor, p_leg, p_mid], vec![anchor, p_mid, out_fil]] {
                    ensure_positive_winding(&mut tri);
                    if polygon_area(&tri) > 1e-4 {
                        pieces.push(tri);
                    }
                }
                return;
            }
        }
        let mut tri = vec![anchor, p_leg, out_fil];
        ensure_positive_winding(&mut tri);
        if polygon_area(&tri) > 1e-4 {
            pieces.push(tri);
        }
    };

    let mut n_a = crate::geom2d::right_normal(la.out_dir);
    if crate::geom2d::dot(n_a, crate::geom2d::sub(la.right_pt, la.left_pt)) < 0.0 {
        n_a = [-n_a[0], -n_a[1]];
    }
    push_end_weld(in_pts[0], pts[0], n_a, w_a, seg_n[0], out_out[0]);

    let mut n_b = crate::geom2d::left_normal(lb.out_dir);
    if crate::geom2d::dot(n_b, crate::geom2d::sub(lb.left_pt, lb.right_pt)) < 0.0 {
        n_b = [-n_b[0], -n_b[1]];
    }
    push_end_weld(in_pts[m - 1], pts[m - 1], n_b, w_b, seg_n[m - 2], out_in[m - 1]);

    if pieces.is_empty() {
        return None;
    }
    let polys: Vec<Vec<P2>> = crate::geom2d::poly_union(&pieces)
        .into_iter()
        .map(|s| s.outer)
        .filter(|p| p.len() >= 3 && polygon_area(p) >= 0.03)
        .collect();
    if polys.is_empty() {
        return None;
    }
    let mut mn = [f64::INFINITY, f64::INFINITY];
    let mut mx = [f64::NEG_INFINITY, f64::NEG_INFINITY];
    for poly in &polys {
        let (a, b) = crate::geom2d::bbox(poly);
        mn[0] = mn[0].min(a[0]);
        mn[1] = mn[1].min(a[1]);
        mx[0] = mx[0].max(b[0]);
        mx[1] = mx[1].max(b[1]);
    }
    let (owner_corridor_idx, side_a) = if ca.is_switchback {
        (lb.corridor_idx, if lb.at_start { -1 } else { 1 })
    } else {
        (la.corridor_idx, if la.at_start { 1 } else { -1 })
    };
    Some(CornerApron {
        cluster_id: j.cluster_id,
        fillet_idx,
        corridor_idx: owner_corridor_idx,
        side_a,
        kind,
        polys,
        bbox: (mn, mx),
    })
}

/// Run S4 City Block extraction & continuous block-perimeter sidewalk generation.
pub fn build_blocks_and_sidewalks(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    rb: &Rulebook,
) -> Result<BlockLayout> {
    build_blocks_full(net, sections, jlayout, rb, None, false, false)
}

/// Run S4 City Block extraction & continuous block-perimeter sidewalk generation, optionally
/// consuming Phase I `CityStreetTopology::corridor_enclosed_sides` for exact tile-seam parity.
///
/// Both enclosed `CityBlock` sidewalk bands and open `ExteriorWalkStrip` / corner aprons use
/// each bounding corridor's exact station-varying `walk_left_at(s)` / `walk_right_at(s)` and
/// `verge_left_at(s)` / `verge_right_at(s)` — guaranteeing `0.000 mm` sidewalk-width agreement
/// across every 128 m tile seam even when large blocks close on one tile and open on its neighbor!
pub fn build_blocks_and_sidewalks_with_enclosure(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    rb: &Rulebook,
    corridor_enclosed_sides: Option<&[[Option<u64>; 2]]>,
) -> Result<BlockLayout> {
    build_blocks_full(net, sections, jlayout, rb, corridor_enclosed_sides, false, false)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_blocks_with_frontages(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    rb: &Rulebook,
    surveyed_frontages: bool,
) -> Result<BlockLayout> {
    build_blocks_full(net, sections, jlayout, rb, None, surveyed_frontages, false)
}

pub(crate) fn build_blocks_full(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    rb: &Rulebook,
    corridor_enclosed_sides: Option<&[[Option<u64>; 2]]>,
    surveyed_frontages: bool,
    clamp_full_walk_span: bool,
) -> Result<BlockLayout> {
    let curb_h = rb.curb_height()?;
    let edge_z = rb.sidewalk_edge_zone()?;
    let furn_w = rb.sidewalk_furnishing_min()?;
    let min_through = rb.sidewalk_throughway_min()?;
    let through_w = rb.sidewalk_throughway_default()?;
    let refuge_min_w = rb.pedestrian_refuge_min_width()?.min_width_m;
    let min_island_inradius = (min_through * 0.5 + curb_h).max(refuge_min_w * 0.40);
    let min_island_area = refuge_min_w * min_through * 1.5;
    let walk_cutoff = if surveyed_frontages { 0.0 } else { 0.1 };

    // 1. Gather all ground-level road polygons (carriageways + junctions) for exact
    //    snap-rounded `i_overlay` complement extraction, and track shared plazas separately.
    let mut ground_road_polys: Vec<Vec<P2>> = Vec::new();
    let mut plazas: Vec<PlazaArea> = Vec::new();

    for (tc, (c, _sec)) in jlayout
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
        }
    }

    for j in &jlayout.junctions {
        if j.level_id != 0 || j.polygon.len() < 3 {
            continue;
        }
        ground_road_polys.push(j.polygon.clone());
    }

    // Pre-compute the exact station-varying corridor ribbons and continuous mitered corner aprons
    // ONCE with a small inward overlap (`0.20 m` into the carriageway) so:
    // - enclosed `CityBlock` per-edge sidewalk carving starts strictly outside the kerb (0 edge slivers), AND
    // - open `ExteriorWalkStrip` subtraction against `ground_road_polys` welds to the exact kerb (0.000 mm gap),
    // with IDENTICAL sidewalk widths on enclosed vs open sides across every 128 m tile border!
    let inner_pad = curb_h.max(0.20);
    let mut side_ribbons: Vec<SideRibbon> = Vec::new();
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        for side_sgn in [-1i8, 1i8] {
            if let Some(ribbon) = build_corridor_side_ribbon(tc, c, sec, side_sgn, inner_pad, surveyed_frontages) {
                side_ribbons.push(ribbon);
            }
        }
    }

    let is_freeway = |c: &crate::network::Corridor| matches!(c.highway.as_str(), "motorway" | "motorway_link");
    let mut corner_aprons: Vec<CornerApron> = Vec::new();
    for j in &jlayout.junctions {
        if j.level_id != 0 || j.polygon.len() < 3 || j.leg_mouths.len() < 2 {
            continue;
        }
        if j.leg_mouths
            .iter()
            .all(|lm| is_freeway(&net.corridors[lm.corridor_idx]))
        {
            continue;
        }
        let j_walk_fallback = j
            .leg_mouths
            .iter()
            .filter(|lm| !is_freeway(&net.corridors[lm.corridor_idx]) && !net.corridors[lm.corridor_idx].rural_verge_ditch)
            .map(|lm| {
                let s = &sections[lm.corridor_idx];
                let tc = &jlayout.trimmed_corridors[lm.corridor_idx];
                let s_m = if lm.at_start {
                    tc.trim_start_m
                } else {
                    (net.corridors[lm.corridor_idx].length() - tc.trim_end_m).max(0.0)
                };
                let wl = {
                    let w = s.walk_left_at(s_m);
                    if w > 0.1 { w + s.kerb_width_left_m } else { 0.0 }
                };
                let wr = {
                    let w = s.walk_right_at(s_m);
                    if w > 0.1 { w + s.kerb_width_right_m } else { 0.0 }
                };
                wl.max(wr)
            })
            .fold(0.0f64, f64::max);
        let j_verge_fallback = j
            .leg_mouths
            .iter()
            .filter(|lm| net.corridors[lm.corridor_idx].rural_verge_ditch)
            .map(|lm| {
                let s = &sections[lm.corridor_idx];
                let tc = &jlayout.trimmed_corridors[lm.corridor_idx];
                let s_m = if lm.at_start {
                    tc.trim_start_m
                } else {
                    (net.corridors[lm.corridor_idx].length() - tc.trim_end_m).max(0.0)
                };
                s.verge_left_at(s_m).max(s.verge_right_at(s_m))
            })
            .fold(0.0f64, f64::max);

        for (fi, fillet) in j.corner_fillets.iter().enumerate() {
            if let Some(apron) = build_continuous_corner_apron(
                j,
                fi,
                fillet,
                net,
                sections,
                jlayout,
                j_walk_fallback,
                j_verge_fallback,
                inner_pad,
                surveyed_frontages,
            ) {
                corner_aprons.push(apron);
            }
        }
    }

    // 2. Extract every enclosed city block directly as an exact interior complement hole
    //    of `Union(ground_road_polys)` via `i_overlay` (O((N+K) log N), guaranteed 0 road overlaps!).
    let road_idx = GroundRoadIndex::build(jlayout);
    let raw_faces = extract_complement_blocks(&ground_road_polys, 2.0, 2_500_000.0);

    let ground_corr_meta: Vec<((P2, P2), &[P2], bool, bool, bool, &TrimmedCorridor, &CorridorSection)> = jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
        .filter(|(tc, _)| tc.level_id == 0)
        .flat_map(|(tc, (c, sec))| {
            let is_sb = c.is_switchback;
            let is_mw = matches!(c.highway.as_str(), "motorway" | "motorway_link");
            let is_cw = sec.has_kerb && (sec.walk_left_m > walk_cutoff || sec.walk_right_m > walk_cutoff);
            tc.all_carriageway_polygons()
                .map(move |poly| (crate::geom2d::bbox(poly), poly.as_slice(), is_sb, is_mw, is_cw, tc, sec))
        })
        .collect();
    let mway_junc_meta: Vec<((P2, P2), &[P2])> = jlayout
        .junctions
        .iter()
        .filter(|j| {
            j.level_id == 0
                && j.polygon.len() >= 3
                && j.leg_mouths.iter().any(|lm| {
                    matches!(net.corridors[lm.corridor_idx].highway.as_str(), "motorway" | "motorway_link")
                })
        })
        .map(|j| (crate::geom2d::bbox(&j.polygon), j.polygon.as_slice()))
        .collect();

    let mut blocks: Vec<CityBlock> = Vec::new();
    let mut kerb_loops: Vec<Vec<P2>> = Vec::new();
    for (idx, mut face) in raw_faces.into_iter().enumerate() {
        ensure_positive_winding(&mut face);
        let centroid = polygon_centroid(&face);
        let fbb = crate::geom2d::bbox(&face);
        // Reject tiny slivers or anything genuinely overlapping a ground road.
        // Note: `centroid` of a concave L/C-shaped city block can lie OUTSIDE `face`
        // (on top of an adjacent street), so only test `road_idx.contains(centroid)`
        // when `centroid` actually lies inside `face`!
        if (point_in_polygon(centroid, &face) && road_idx.contains(centroid))
            || road_idx.overlaps(&face, fbb)
            || is_trapped_gore_sliver(&face, curb_h, min_through, &road_idx)
        {
            continue;
        }

        let area_m2 = polygon_area(&face);
        let kerb_inner = inset_polygon(&face, curb_h);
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
        for &(pbb, poly, is_sb, is_mw, is_cw, tc, sec) in &ground_corr_meta {
            if crate::geom2d::bboxes_overlap(fbb, pbb, 3.5) {
                if surveyed_frontages && sec.has_kerb {
                    frontages::collect_kerbs(&mut kerbs, tc, sec);
                }
                let near_face = face_samples
                    .iter()
                    .any(|&v| crate::geom2d::distance_to_ring_boundary(v, poly) <= 3.5);
                if near_face {
                    if is_sb {
                        touches_switchback = true;
                    } else if is_mw {
                        touches_motorway = true;
                    } else if is_cw {
                        touches_curbed_walk = true;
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
            for &(jbb, jpoly) in &mway_junc_meta {
                if crate::geom2d::bboxes_overlap(fbb, jbb, 3.5)
                    && face_samples
                        .iter()
                        .any(|&v| crate::geom2d::distance_to_ring_boundary(v, jpoly) <= 3.5)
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
        let (furn_inner, sw_inner) = if surveyed_frontages {
            match kerb_inner
                .as_deref()
                .and_then(|inner| frontages::insets(&face, inner, &kerbs))
            {
                Some(rings) => (rings.furnishing, rings.frontage),
                None => (
                    inset_polygon(&face, curb_h + furn_w),
                    touches_curbed_walk.then(|| safe_inset(&face, curb_h + furn_w + through_w)).flatten(),
                ),
            }
        } else {
            // Per-edge sidewalk band subtraction: carve each bounding street's OWN exact
            // `walk_left_at(s)` / `walk_right_at(s)` ribbon and continuous corner aprons from `face`
            // (NEVER overriding every side of a block with uniform `max(incident_walk)`!).
            // Respect `corridor_enclosed_sides` when provided so enclosed vs open sides agree
            // identically across every 128 m tile border!
            let mut block_walk_cutters: Vec<Vec<P2>> = Vec::new();
            for sr in &side_ribbons {
                if sr.kind == StripKind::Verge || !crate::geom2d::bboxes_overlap(fbb, sr.bbox, 0.25) {
                    continue;
                }
                if let Some(enc) = corridor_enclosed_sides {
                    if let Some(sides) = enc.get(sr.corridor_idx) {
                        let side_idx = if sr.side < 0 { 0 } else { 1 };
                        if sides[side_idx].is_none() {
                            // Phase I proved this corridor side faces the open exterior, not an enclosed
                            // city block; skip only if at least one other side is enclosed or verify
                            // actual interior overlap below.
                            let any_enclosed = sides[0].is_some() || sides[1].is_some();
                            if any_enclosed {
                                continue;
                            }
                        }
                    }
                }
                for poly in &sr.polys {
                    if polygons_strictly_overlap(&face, poly, 0.05) {
                        block_walk_cutters.push(poly.clone());
                    }
                }
            }
            for ca in &corner_aprons {
                if ca.kind == StripKind::Verge || !crate::geom2d::bboxes_overlap(fbb, ca.bbox, 0.25) {
                    continue;
                }
                for poly in &ca.polys {
                    if polygons_strictly_overlap(&face, poly, 0.05) {
                        block_walk_cutters.push(poly.clone());
                    }
                }
            }

            let furn_inner = inset_polygon(&face, curb_h + furn_w);
            // Shrink `kerb_inner` by a tiny 2 cm safety margin so `sidewalk_inner_loop` is strictly
            // contained inside `kerb_inner_loop` as a clean `earcut` hole even along zero-walk edges.
            let sw_inner = if let Some(ref k_in) = kerb_inner {
                if !block_walk_cutters.is_empty() {
                    let base_core = inset_polygon(k_in, 0.02).unwrap_or_else(|| k_in.clone());
                    poly_difference(&base_core, &block_walk_cutters)
                        .into_iter()
                        .map(|s| strip_hairpin_spikes(s.outer))
                        .filter(|r| r.len() >= 3 && polygon_area(r) >= 0.5)
                        .max_by(|a, b| polygon_area(a).total_cmp(&polygon_area(b)))
                } else if touches_curbed_walk {
                    safe_inset(&face, curb_h + furn_w + through_w)
                } else {
                    None
                }
            } else {
                None
            };
            (furn_inner, sw_inner)
        };
        let solid_island = sw_inner.is_none();
        let mut planted_median_bed: Option<Vec<P2>> = None;
        // Filter tiny, narrow, or sliver residual `solid_pedestrian_island` loops trapped inside
        // intersections / between closely converging legs so stray triangular curbed concrete
        // wedges never jut out of flat intersection asphalt (thresholds strictly from Rulebook).
        if solid_island {
            let perim = crate::geom2d::polyline_length(&face)
                + crate::geom2d::dist(face[0], *face.last().unwrap());
            let inradius = if perim > 1e-4 { 2.0 * area_m2 / perim } else { 0.0 };
            let aspect_ratio = perim / area_m2.sqrt().max(1e-4);
            let has_usable_core = inset_polygon(&face, min_island_inradius).is_some();
            if area_m2 < min_island_area
                || !has_usable_core
                || inradius < min_island_inradius * 0.65
                || (aspect_ratio > 12.0 && inradius < min_island_inradius)
            {
                continue;
            }
            // Elongated boulevard side medians (e.g. Octavia Blvd twin planted side medians):
            // carve a continuous interior landscape bed inside the concrete apron & paved noses!
            if area_m2 >= 40.0 && aspect_ratio >= 5.0 {
                if let Some(ref k_in) = kerb_inner {
                    let nose_pad = (furn_w * 2.5).max(through_w);
                    planted_median_bed = build_planted_median_bed(k_in, edge_z, nose_pad);
                }
            }
        }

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
            planted_median_bed,
            area_m2,
        });
    }

    // 3. Open-boundary exterior sidewalk & rural verge ribbons subtracted cleanly via `i_overlay`
    //    against all ground roads, enclosed blocks, and already-emitted exterior strips!
    let mut road_and_block_clips: Vec<((P2, P2), Vec<P2>)> = ground_road_polys
        .into_iter()
        .map(|p| (crate::geom2d::bbox(&p), p))
        .collect();
    for b in &blocks {
        road_and_block_clips.push((crate::geom2d::bbox(&b.kerb_loop), b.kerb_loop.clone()));
    }
    let mut ext_clips: Vec<((P2, P2), Vec<P2>)> = Vec::new();
    let mut exterior_strips: Vec<ExteriorWalkStrip> = Vec::new();
    for sr in &side_ribbons {
        let mut piece_idx = 0usize;
        for clean in &sr.polys {
            let cbb = crate::geom2d::bbox(clean);
            let mut local_clips: Vec<Vec<P2>> = road_and_block_clips
                .iter()
                .filter(|(obb, _)| crate::geom2d::bboxes_overlap(cbb, *obb, 0.1))
                .map(|(_, ob)| ob.clone())
                .collect();
            local_clips.extend(
                ext_clips
                    .iter()
                    .filter(|(obb, _)| crate::geom2d::bboxes_overlap(cbb, *obb, 0.1))
                    .map(|(_, ob)| ob.clone()),
            );
            let pieces = if local_clips.is_empty() {
                vec![crate::geom2d::PolyShape { outer: clean.clone(), holes: Vec::new() }]
            } else {
                poly_difference(clean, &local_clips)
            };
            for shape in pieces {
                let area = polygon_area(&shape.outer);
                if shape.outer.len() < 3 || area < 0.5 {
                    continue;
                }
                let sbb = crate::geom2d::bbox(&shape.outer);
                if sr.kind != StripKind::Verge
                    && (is_trapped_gore_sliver(&shape.outer, curb_h, min_through, &road_idx)
                        || (area < min_through * min_through
                            && inset_polygon(&shape.outer, (curb_h + min_through) * 0.45).is_none()))
                {
                    continue;
                }
                ext_clips.push((sbb, shape.outer.clone()));
                exterior_strips.push(ExteriorWalkStrip {
                    id: stable_id("extwalk", &format!("{}:{}:{piece_idx}", sr.corridor_id, sr.side)),
                    corridor_idx: sr.corridor_idx,
                    side: sr.side,
                    kind: sr.kind,
                    polygon: shape.outer,
                    holes: shape.holes,
                });
                piece_idx += 1;
            }
        }
    }

    // 4. Continuous mitered exterior junction corner aprons for BOTH curbed sidewalks AND rural
    //    `rural_verge_ditch` fillets (`StripKind::Verge`), subtracted in two stages:
    //    (a) subtract roads & enclosed blocks first and test gore-sliver rejection on the FULL
    //        road-free corner apron (never falsely rejecting a narrow 0.6 m bridge between two
    //        full-width corridor sidewalks!);
    //    (b) subtract prior `ExteriorWalkStrip`s so the corner apron welds flush onto both legs'
    //        corridor sidewalks with ZERO corner holes!
    for ca in &corner_aprons {
        let mut piece_idx = 0usize;
        for clean in &ca.polys {
            let cbb = crate::geom2d::bbox(clean);
            let local_hard: Vec<Vec<P2>> = road_and_block_clips
                .iter()
                .filter(|(obb, _)| crate::geom2d::bboxes_overlap(cbb, *obb, 0.1))
                .map(|(_, ob)| ob.clone())
                .collect();
            let road_free = if local_hard.is_empty() {
                vec![crate::geom2d::PolyShape { outer: clean.clone(), holes: Vec::new() }]
            } else {
                poly_difference(clean, &local_hard)
            };
            let local_ext: Vec<Vec<P2>> = ext_clips
                .iter()
                .filter(|(obb, _)| crate::geom2d::bboxes_overlap(cbb, *obb, 0.1))
                .map(|(_, ob)| ob.clone())
                .collect();
            for rf in road_free {
                let rf_outer = crate::geom2d::clean_ring(&rf.outer, 1e-3);
                let rf_area = polygon_area(&rf_outer);
                if rf_outer.len() < 3 || rf_area < 0.15 {
                    continue;
                }
                if ca.kind != StripKind::Verge
                    && is_trapped_gore_sliver(&rf_outer, curb_h, min_through, &road_idx)
                {
                    continue;
                }
                let clipped_by_ext = !local_ext.is_empty();
                let final_pieces = if !clipped_by_ext {
                    vec![crate::geom2d::PolyShape { outer: rf_outer, holes: rf.holes }]
                } else {
                    poly_difference(&rf_outer, &local_ext)
                };
                for shape in final_pieces {
                    let outer = crate::geom2d::clean_ring(&shape.outer, 1e-3);
                    let area = polygon_area(&outer);
                    if outer.len() < 3 || area < 0.02 {
                        continue;
                    }
                    if ca.kind != StripKind::Verge
                        && is_trapped_gore_sliver(&outer, curb_h, min_through, &road_idx)
                    {
                        continue;
                    }
                    let obb = crate::geom2d::bbox(&outer);
                    ext_clips.push((obb, outer.clone()));
                    exterior_strips.push(ExteriorWalkStrip {
                        id: stable_id("extcorner", &format!("{}:{}:{piece_idx}", ca.cluster_id, ca.fillet_idx)),
                        corridor_idx: ca.corridor_idx,
                        side: ca.side_a,
                        kind: ca.kind,
                        polygon: outer,
                        holes: shape.holes,
                    });
                    piece_idx += 1;
                }
            }
        }
    }

    drop_loose_slivers(&mut exterior_strips, &road_and_block_clips, (curb_h + min_through) * 0.45);

    let surveyed_walk_span_m = (surveyed_frontages || clamp_full_walk_span).then(|| {
        let mut span = sections.iter().filter(|s| s.has_kerb).fold(0.0_f64, |span, s| {
            span.max(s.kerb_width_left_m + s.walk_left_m)
                .max(s.kerb_width_right_m + s.walk_right_m)
        });
        // At street corners, the diagonal back-of-walk corner sits up to sqrt(2) times the
        // perpendicular walk width from the rounded kerb edge; keep the full hillside corner
        // inside the flat cross-slope clamp so retaining walls rise cleanly without sidewalk bulges.
        if !surveyed_frontages && span > 0.0 {
            span *= std::f64::consts::SQRT_2;
        }
        span
    });
    Ok(BlockLayout { blocks, exterior_strips, plazas, kerb_loops, surveyed_walk_span_m })
}

/// Remove zero-width degenerate hairpin needle spikes (`A -> B -> A`) left by polygon subtraction
/// between narrow walk cutters and kerb rings so sidewalk blends never emit stray crease lines.
fn strip_hairpin_spikes(mut ring: Vec<P2>) -> Vec<P2> {
    loop {
        let n = ring.len();
        if n < 4 {
            break;
        }
        let mut removed = false;
        for i in 0..n {
            let prev = ring[(i + n - 1) % n];
            let curr = ring[i];
            let next = ring[(i + 1) % n];
            let d_pc = crate::geom2d::dist(prev, curr);
            let d_cn = crate::geom2d::dist(curr, next);
            let d_pn = crate::geom2d::dist(prev, next);
            if d_pc < 1e-4 {
                ring.remove(i);
                removed = true;
                break;
            }
            if d_pn <= 0.10 && d_pc.max(d_cn) >= 0.25 {
                ring.remove(i);
                removed = true;
                break;
            }
            if d_pc >= 0.25 && d_cn >= 0.25 {
                let u1 = [(curr[0] - prev[0]) / d_pc, (curr[1] - prev[1]) / d_pc];
                let u2 = [(next[0] - curr[0]) / d_cn, (next[1] - curr[1]) / d_cn];
                if u1[0] * u2[0] + u1[1] * u2[1] < -0.996 {
                    ring.remove(i);
                    removed = true;
                    break;
                }
            }
        }
        if !removed {
            break;
        }
    }
    ring
}

/// How near another surface's edge a piece's own edge lies to be joined to it, metres.
const JOIN_TOUCH_M: f64 = 0.12;
/// A piece too narrow to walk on with less of its edge than this joined to a road, a block or another
/// walk is loose: a gap between two pavings has both its long sides joined, a kerb's strip one (a half).
const LOOSE_JOINED_SHARE: f64 = 0.25;

/// Drop the walk pieces that the subtractions left lying loose in open ground: narrower than
/// `2 * min_half_w` everywhere, and joined to nothing along their sides. They pave nothing anyone walks
/// on, and the ground (a 2 m lattice) runs over them. Judged once every strip is known, so that a narrow
/// piece between two walks stays whichever of the three was cut first.
fn drop_loose_slivers(strips: &mut Vec<ExteriorWalkStrip>, clips: &[((P2, P2), Vec<P2>)], min_half_w: f64) {
    let boxes: Vec<(P2, P2)> = strips.iter().map(|s| crate::geom2d::bbox(&s.polygon)).collect();
    let loose: Vec<bool> = strips
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if s.kind == StripKind::Verge || inset_polygon(&s.polygon, min_half_w).is_some() {
                return false;
            }
            let near: Vec<&[P2]> = clips
                .iter()
                .filter(|(bb, _)| crate::geom2d::bboxes_overlap(boxes[i], *bb, JOIN_TOUCH_M))
                .map(|(_, ring)| ring.as_slice())
                .chain(
                    (0..strips.len())
                        .filter(|&j| j != i && strips[j].kind != StripKind::Verge && crate::geom2d::bboxes_overlap(boxes[i], boxes[j], JOIN_TOUCH_M))
                        .map(|j| strips[j].polygon.as_slice()),
                )
                .collect();
            joined_share(&s.polygon, &near) < LOOSE_JOINED_SHARE
        })
        .collect();
    let mut keep = loose.iter().map(|&l| !l);
    strips.retain(|_| keep.next().unwrap());
}

/// The share of `poly`'s outline within `JOIN_TOUCH_M` of one of `others` (or inside it).
fn joined_share(poly: &[P2], others: &[&[P2]]) -> f64 {
    let (mut joined, mut total) = (0.0, 0.0);
    for (i, &a) in poly.iter().enumerate() {
        let b = poly[(i + 1) % poly.len()];
        let l = crate::geom2d::dist(a, b);
        let n = (l / 0.25).ceil().max(1.0) as usize;
        for k in 0..n {
            let f = (k as f64 + 0.5) / n as f64;
            let q = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
            total += l / n as f64;
            if others.iter().any(|r| crate::geom2d::distance_to_ring_boundary(q, r).abs() <= JOIN_TOUCH_M || point_in_polygon(q, r)) {
                joined += l / n as f64;
            }
        }
    }
    if total > 0.0 { joined / total } else { 0.0 }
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
    road_idx: &GroundRoadIndex<'_>,
) -> bool {
    if poly.len() < 3 {
        return true;
    }
    let min_half_w = (curb_h + min_through) * 0.45;
    let (mn, mx) = crate::geom2d::bbox(poly);
    if mx[0] - mn[0] >= min_half_w * 2.0
        && mx[1] - mn[1] >= min_half_w * 2.0
        && inset_polygon(poly, min_half_w).is_some()
    {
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
            if road_idx.contains(crate::geom2d::add(cen, crate::geom2d::scale(dir, probe_near)))
                || road_idx.contains(crate::geom2d::add(cen, crate::geom2d::scale(dir, probe_far)))
            {
                road_dirs.push(dir);
            }
        }
        let opposing = road_dirs.iter().enumerate().any(|(i, &da)| {
            road_dirs[i + 1..]
                .iter()
                .any(|&db| crate::geom2d::dot(da, db) < -0.65)
        });
        if opposing {
            return true;
        }
    }
    // (b) Edge outward-normal probe: catches thin concave or elongated gore wedges whose
    //     opposing long edges both abut ground carriageways/junctions on OPPOSITE sides of the
    //     strip closer than `2 * min_half_w` (never falsely rejecting a curved exterior corner
    //     sidewalk whose chord wraps around ONE junction while its outer edge faces open air!).
    let mut edge_normals: Vec<(P2, P2)> = Vec::new();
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
        if road_idx.contains(crate::geom2d::add(mid, crate::geom2d::scale(out_n, probe_near)))
            || road_idx.contains(crate::geom2d::add(mid, crate::geom2d::scale(out_n, probe_far * 0.8)))
        {
            edge_normals.push((mid, out_n));
        }
    }
    let max_sliver_sep = min_half_w * 2.0;
    edge_normals.iter().enumerate().any(|(i, &(ma, na))| {
        edge_normals[i + 1..].iter().any(|&(mb, nb)| {
            let sep_a = crate::geom2d::dot(crate::geom2d::sub(ma, mb), na);
            let sep_b = crate::geom2d::dot(crate::geom2d::sub(mb, ma), nb);
            if !(crate::geom2d::dot(na, nb) < -0.35
                && sep_a > 0.05
                && sep_b > 0.05
                && sep_a.min(sep_b) < max_sliver_sep)
            {
                return false;
            }
            // Verify the midpoint between `ma` and `mb` actually sits inside `poly` (so two
            // concave-side fillet edges wrapping around the SAME junction never look like two
            // opposing roads pinching a strip from outside!).
            let mid_ab = [(ma[0] + mb[0]) * 0.5, (ma[1] + mb[1]) * 0.5];
            point_in_polygon(mid_ab, poly)
        })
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
    fn a_loose_sliver_goes_and_a_narrow_joint_or_kerb_strip_stays() {
        let rect = |x0: f64, z0: f64, x1: f64, z1: f64| vec![[x0, z0], [x1, z0], [x1, z1], [x0, z1]];
        let strip = |id: u64, polygon: Vec<P2>| ExteriorWalkStrip {
            id,
            corridor_idx: 0,
            side: 1,
            kind: StripKind::SidewalkThroughway,
            polygon,
            holes: Vec::new(),
        };
        let road = rect(0.0, -8.0, 40.0, 0.0);
        let clips = vec![(crate::geom2d::bbox(&road), road)];
        let mut strips = vec![
            strip(1, rect(0.0, 0.0, 10.0, 3.0)),
            // between two walks: both long sides joined
            strip(2, rect(10.0, 0.0, 10.3, 3.0)),
            strip(3, rect(10.3, 0.0, 20.0, 3.0)),
            // along the kerb: one long side joined
            strip(4, rect(22.0, 0.0, 30.0, 0.3)),
            // out into the open from the kerb: joined at its end only
            strip(5, rect(34.0, 0.0, 34.3, 5.0)),
        ];
        drop_loose_slivers(&mut strips, &clips, 0.6);
        assert_eq!(strips.iter().map(|s| s.id).collect::<Vec<_>>(), [1, 2, 3, 4]);
    }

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
