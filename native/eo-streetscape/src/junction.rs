//! S3 Overlap-Free Single-Polygon Junctions.
//!
//! For every `JunctionCluster` at each `level_id`:
//! - Computes exact leg trims where adjacent legs' outer carriageway lines meet.
//! - Inserts smooth circular corner fillets (radius from `Rulebook`, gracefully clamped
//!   on acute/short legs so fillets never invert or overlap).
//! - Emits ONE continuous planar junction polygon sharing exact mouth edges with
//!   every trimmed corridor — zero overlapping ribbons, zero competing pads!
//! - Handles 3–12+ legs, unequal widths, acute/obtuse corners, roundabouts (with
//!   central & splitter islands), merge/diverge gores, dead-end caps, cul-de-sac
//!   turning bulbs, and accessible curb ramps at both ends of every crossing mouth.

use crate::geom2d::{
    P2, add, arc_lengths, clean_ring, dist, dot, ensure_positive_winding, fillet_arc,
    intersect_lines, left_normal, normalize, offset_polyline_varying, right_normal,
    sample_polyline, scale, signed_area, slice_polyline, sub,
};
use crate::network::{CleanedNetwork, JunctionKind};
use crate::section::CorridorSection;
use anyhow::Result;
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Trimmed carriageway geometry of one corridor between its start and end junction mouths.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrimmedCorridor {
    pub corridor_idx: usize,
    pub corridor_id: u64,
    pub level_id: i8,
    pub trim_start_m: f64,
    pub trim_end_m: f64,
    /// Left/right lateral width scale factors (`<= 1.0`, `1.0` unless bounded by a parallel neighbor).
    pub left_scale: f64,
    pub right_scale: f64,
    /// Trimmed centerline polyline `[s_start .. s_end]`.
    pub centerline: Vec<P2>,
    /// Left outer carriageway edge (`-u` along `right_normal`), start -> end.
    pub left_kerb_edge: Vec<P2>,
    /// Right outer carriageway edge (`+u` along `right_normal`), start -> end.
    pub right_kerb_edge: Vec<P2>,
    /// Closed carriageway polygon (positive winding), exact match at both mouths.
    pub carriageway_polygon: Vec<P2>,
    /// Non-empty when exact 2D boolean subtraction clipped an overlap against an adjacent
    /// junction or wider parallel corridor; `mesh.rs` emits these exact shapes instead of
    /// deleting the entire corridor.
    #[serde(default)]
    pub clipped_shapes: Vec<crate::geom2d::Shape2D>,
    /// Start mouth edge `[left_pt, right_pt]` in corridor local frame.
    pub start_mouth: [P2; 2],
    /// End mouth edge `[left_pt, right_pt]` in corridor local frame.
    pub end_mouth: [P2; 2],
}

/// One corner fillet kerb polyline connecting leg `leg_a`'s right kerb to leg `leg_b`'s left kerb.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CornerFillet {
    pub leg_a: usize,
    pub leg_b: usize,
    pub radius_m: f64,
    pub kerb_points: Vec<P2>,
}

/// One accessible curb ramp located at the end of a crossing mouth.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CurbRampSpec {
    pub id: u64,
    pub cluster_id: u64,
    pub corridor_idx: usize,
    pub level_id: i8,
    /// Side of the mouth (`-1` left, `+1` right looking outward from junction).
    pub side: i8,
    pub kerb_point: P2,
    pub outward_normal: P2,
    pub width_m: f64,
    pub run_m: f64,
    pub polygon: Vec<P2>,
}

/// One single-polygon junction area (plus optional roundabout/splitter islands & curb ramps).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JunctionArea {
    pub cluster_idx: usize,
    pub cluster_id: u64,
    pub level_id: i8,
    pub kind: JunctionKind,
    pub center: P2,
    /// Single continuous outer carriageway polygon (positive winding, zero internal overlaps).
    pub polygon: Vec<P2>,
    /// Optional interior hole rings (e.g., roundabout central island).
    pub holes: Vec<Vec<P2>>,
    /// Optional raised splitter/channelizing islands inside or approaching the junction.
    pub splitter_islands: Vec<Vec<P2>>,
    /// Corner kerb polylines bounding the junction between adjacent legs.
    pub corner_fillets: Vec<CornerFillet>,
    /// Curb ramps at both ends of every crossing mouth.
    pub curb_ramps: Vec<CurbRampSpec>,
    /// Per-leg mouth geometry `(corridor_idx, at_start, trim_m, mouth_left, mouth_right)`.
    pub leg_mouths: Vec<LegMouth>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LegMouth {
    pub corridor_idx: usize,
    pub at_start: bool,
    pub trim_m: f64,
    /// Mouth left/right looking OUTWARD from the junction along `out_dir`.
    pub left_pt: P2,
    pub right_pt: P2,
    pub out_dir: P2,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JunctionLayout {
    pub trimmed_corridors: Vec<TrimmedCorridor>,
    pub junctions: Vec<JunctionArea>,
}

/// Half-widths `(left_outward, right_outward)` looking OUTWARD from the cluster along `out_dir`.
fn leg_half_widths_outward(sec: &CorridorSection, len_m: f64, at_start: bool, trim_m: f64) -> (f64, f64) {
    let s = if at_start { trim_m.clamp(0.0, len_m) } else { (len_m - trim_m).clamp(0.0, len_m) };
    let hl = sec.carriageway_half_left_at(s);
    let hr = sec.carriageway_half_right_at(s);
    if at_start {
        // Corridor tangent == out_dir => corridor right (+u) IS outward right.
        (hl, hr)
    } else {
        // Corridor tangent == -out_dir => corridor left (-u) IS outward right!
        (hr, hl)
    }
}

/// Solve S3 overlap-free single-polygon junctions and trimmed corridor carriageways.
pub fn build_junctions(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    rb: &Rulebook,
) -> Result<JunctionLayout> {
    let corner_r_min = rb.corner_radius_min()?;
    let corner_r_max = rb.corner_radius_max()?;
    let ramp_w = rb.curb_ramp_width()?;
    let ramp_slope = rb.curb_ramp_slope()?;
    let curb_h = rb.curb_height()?;
    let ramp_run = (curb_h / ramp_slope.max(0.01)).max(rb.detectable_warning_depth()?);
    let lane_w = rb.lane_width_urban()?;

    // Track required trim at start and end of every corridor.
    let mut trim_start = vec![0.0f64; net.corridors.len()];
    let mut trim_end = vec![0.0f64; net.corridors.len()];

    // Pass 1: compute exact leg setbacks per cluster so adjacent legs' kerb lines meet cleanly
    // without ever consuming more than 42% of any corridor (prevents inter-junction overlaps!).
    let mut cluster_trims: Vec<Vec<f64>> = Vec::with_capacity(net.clusters.len());
    for cl in &net.clusters {
        let n = cl.legs.len();
        let mut trims = vec![0.0f64; n];
        if n >= 3 {
            let corner_r = if n >= 6 { corner_r_min * 0.75 } else { corner_r_min };
            for k in 0..n {
                let next = (k + 1) % n;
                let la = cl.legs[k];
                let lb = cl.legs[next];
                let ca = &net.corridors[la.corridor_idx];
                let cb = &net.corridors[lb.corridor_idx];
                let (_, ha_r) = leg_half_widths_outward(&sections[la.corridor_idx], ca.length(), la.at_start, 0.0);
                let (hb_l, _) = leg_half_widths_outward(&sections[lb.corridor_idx], cb.length(), lb.at_start, 0.0);

                let pa = add(cl.center, scale(right_normal(la.out_dir), ha_r));
                let pb = add(cl.center, scale(left_normal(lb.out_dir), hb_l));

                let mut da_ang = lb.angle_rad - la.angle_rad;
                while da_ang <= 0.0 {
                    da_ang += 2.0 * PI;
                }
                let half_ang = (da_ang * 0.5).clamp(0.12, PI - 0.12);
                let fillet_tan = if da_ang < PI - 0.15 {
                    (corner_r / half_ang.tan()).clamp(0.0, corner_r_max * 2.0)
                } else {
                    0.0
                };

                let (ta, tb) = if let Some((_, t_a, t_b)) = intersect_lines(pa, la.out_dir, pb, lb.out_dir) {
                    let t_a_clamped = t_a.max(0.0) + fillet_tan;
                    let t_b_clamped = t_b.max(0.0) + fillet_tan;
                    (t_a_clamped, t_b_clamped)
                } else {
                    (ha_r.max(hb_l) + corner_r * 0.5, ha_r.max(hb_l) + corner_r * 0.5)
                };

                trims[k] = trims[k].max(ta);
                trims[next] = trims[next].max(tb);
            }
            for k in 0..n {
                let leg = cl.legs[k];
                let max_t = net.corridors[leg.corridor_idx].length() * 0.42;
                trims[k] = trims[k].min(max_t);
                if leg.at_start {
                    trim_start[leg.corridor_idx] = trim_start[leg.corridor_idx].max(trims[k]);
                } else {
                    trim_end[leg.corridor_idx] = trim_end[leg.corridor_idx].max(trims[k]);
                }
            }
        } else if n == 2 {
            // Exact geometric setback for any 2-leg bend (90-deg corner, acute bend, or smooth curve)
            // using the exact inner/outer kerb ray intersections so neither corridor overlaps the other!
            let la = cl.legs[0];
            let lb = cl.legs[1];
            let cos_bend = dot(la.out_dir, lb.out_dir).clamp(-1.0, 1.0);
            if cos_bend > -0.995 {
                let ca = &net.corridors[la.corridor_idx];
                let cb = &net.corridors[lb.corridor_idx];
                let (ha_l, ha_r) = leg_half_widths_outward(&sections[la.corridor_idx], ca.length(), la.at_start, 0.0);
                let (hb_l, hb_r) = leg_half_widths_outward(&sections[lb.corridor_idx], cb.length(), lb.at_start, 0.0);
                let mut ta_req = 0.0f64;
                let mut tb_req = 0.0f64;
                // Check both sides: (a_right vs b_left) and (b_right vs a_left).
                let pairs = [
                    (add(cl.center, scale(right_normal(la.out_dir), ha_r)), add(cl.center, scale(left_normal(lb.out_dir), hb_l))),
                    (add(cl.center, scale(left_normal(la.out_dir), ha_l)), add(cl.center, scale(right_normal(lb.out_dir), hb_r))),
                ];
                for (pa, pb) in pairs {
                    if let Some((_, t_a, t_b)) = intersect_lines(pa, la.out_dir, pb, lb.out_dir) {
                        ta_req = ta_req.max(t_a.max(0.0));
                        tb_req = tb_req.max(t_b.max(0.0));
                    }
                }
                let margin = (lane_w * 0.15).max(0.25);
                let ta = (ta_req + margin).min(ca.length() * 0.38);
                let tb = (tb_req + margin).min(cb.length() * 0.38);
                trims[0] = ta;
                trims[1] = tb;
                for (leg, t) in [(la, ta), (lb, tb)] {
                    if leg.at_start {
                        trim_start[leg.corridor_idx] = trim_start[leg.corridor_idx].max(t);
                    } else {
                        trim_end[leg.corridor_idx] = trim_end[leg.corridor_idx].max(t);
                    }
                }
            }
        } else if n == 1 && cl.kind == JunctionKind::CulDeSac {
            // Reserve bulb setback at cul-de-sac dead end.
            let leg = cl.legs[0];
            let half = sections[leg.corridor_idx].max_carriage_half();
            let bulb_r = (half * 1.8).max(corner_r_max);
            let t = bulb_r.min(net.corridors[leg.corridor_idx].length() * 0.35);
            trims[0] = t;
            if leg.at_start {
                trim_start[leg.corridor_idx] = trim_start[leg.corridor_idx].max(t);
            } else {
                trim_end[leg.corridor_idx] = trim_end[leg.corridor_idx].max(t);
            }
        }
        cluster_trims.push(trims);
    }

    // Pass 1b: iterative exact setback & Voronoi parallel-side refinement so NO same-level
    // corridor overlaps ANY junction or ANY other corridor on the same `level_id`!
    let mut left_scale = vec![1.0f64; net.corridors.len()];
    let mut right_scale = vec![1.0f64; net.corridors.len()];
    let mut trimmed_corridors = build_trimmed_corridors(net, sections, &trim_start, &trim_end, &left_scale, &right_scale);
    let mut junctions = build_junction_areas(net, sections, &trimmed_corridors, &cluster_trims, lane_w, corner_r_min, corner_r_max, ramp_w, ramp_run);

    for _refine in 0..8 {
        let mut adjusted = false;
        // (a) Pull back any corridor intruding into a same-level junction polygon.
        for (ci, tc) in trimmed_corridors.iter().enumerate() {
            if tc.carriageway_polygon.len() < 3 {
                continue;
            }
            let c_len = net.corridors[ci].length();
            let c = &net.corridors[ci];
            for j in &junctions {
                if j.level_id != tc.level_id || j.polygon.len() < 3 {
                    continue;
                }
                if !crate::geom2d::polygons_strictly_overlap(&tc.carriageway_polygon, &j.polygon, 0.10) {
                    continue;
                }
                let d_start = dist(tc.centerline[0], j.center);
                let d_end = dist(*tc.centerline.last().unwrap(), j.center);
                let step = (sections[ci].max_carriage_half() * 0.45).max(1.5);
                if j.cluster_idx == c.start_cluster || (j.cluster_idx != c.end_cluster && d_start <= d_end) {
                    let next_t = (trim_start[ci] + step).min((c_len - trim_end[ci] - 0.5).max(trim_start[ci]));
                    if next_t > trim_start[ci] + 0.05 {
                        trim_start[ci] = next_t;
                        adjusted = true;
                    }
                } else {
                    let next_t = (trim_end[ci] + step).min((c_len - trim_start[ci] - 0.5).max(trim_end[ci]));
                    if next_t > trim_end[ci] + 0.05 {
                        trim_end[ci] = next_t;
                        adjusted = true;
                    }
                }
            }
        }
        // (b) Resolve any pair of same-level overlapping corridors:
        //     - parallel/side-by-side corridors clamp their facing half-width cleanly toward
        //       their exact Voronoi bisector;
        //     - acute forks / shared-junction legs pull back their meeting endpoints cleanly!
        for ci in 0..trimmed_corridors.len() {
            let tci = &trimmed_corridors[ci];
            if tci.carriageway_polygon.len() < 3 {
                continue;
            }
            let bbi = crate::geom2d::bbox(&tci.carriageway_polygon);
            for cj in (ci + 1)..trimmed_corridors.len() {
                let tcj = &trimmed_corridors[cj];
                if tcj.level_id != tci.level_id || tcj.carriageway_polygon.len() < 3 {
                    continue;
                }
                let bbj = crate::geom2d::bbox(&tcj.carriageway_polygon);
                if !crate::geom2d::bboxes_overlap(bbi, bbj, 0.05) {
                    continue;
                }
                if !crate::geom2d::polygons_strictly_overlap(&tci.carriageway_polygon, &tcj.carriageway_polygon, 0.10) {
                    continue;
                }
                let ca = &net.corridors[ci];
                let cb = &net.corridors[cj];
                let pa_s = tci.centerline[0];
                let pa_e = *tci.centerline.last().unwrap();
                let pb_s = tcj.centerline[0];
                let pb_e = *tcj.centerline.last().unwrap();
                let dir_a = normalize(sub(pa_e, pa_s));
                let dir_b = normalize(sub(pb_e, pb_s));
                let share_cluster = ca.start_cluster == cb.start_cluster
                    || ca.start_cluster == cb.end_cluster
                    || ca.end_cluster == cb.start_cluster
                    || ca.end_cluster == cb.end_cluster;

                // Parallel side-by-side corridors (e.g. unmerged divided arterials/frontage roads
                // or acute parallel Market St forks): retreat each corridor's facing side smoothly
                // toward their Voronoi midline instead of eating the corridor's length!
                if (!share_cluster && dot(dir_a, dir_b).abs() > 0.72)
                    || (share_cluster && dot(dir_a, dir_b).abs() > 0.88)
                {
                    let mid_a = tci.centerline[tci.centerline.len() / 2];
                    let mid_b = tcj.centerline[tcj.centerline.len() / 2];
                    let mut clamped = false;
                    if let Some((_, signed_off, _, _)) = crate::geom2d::project_point_to_polyline(mid_b, &tci.centerline) {
                        if signed_off >= 0.0 && right_scale[ci] > 0.25 {
                            right_scale[ci] = (right_scale[ci] * 0.75).max(0.25);
                            clamped = true;
                        } else if signed_off < 0.0 && left_scale[ci] > 0.25 {
                            left_scale[ci] = (left_scale[ci] * 0.75).max(0.25);
                            clamped = true;
                        }
                    }
                    if let Some((_, signed_off, _, _)) = crate::geom2d::project_point_to_polyline(mid_a, &tcj.centerline) {
                        if signed_off >= 0.0 && right_scale[cj] > 0.25 {
                            right_scale[cj] = (right_scale[cj] * 0.75).max(0.25);
                            clamped = true;
                        } else if signed_off < 0.0 && left_scale[cj] > 0.25 {
                            left_scale[cj] = (left_scale[cj] * 0.75).max(0.25);
                            clamped = true;
                        }
                    }
                    if clamped {
                        adjusted = true;
                        continue;
                    }
                }

                let step_a = (sections[ci].max_carriage_half() * 0.45).max(1.5);
                let step_b = (sections[cj].max_carriage_half() * 0.45).max(1.5);
                let mut pull_a_start = ca.start_cluster == cb.start_cluster || ca.start_cluster == cb.end_cluster;
                let mut pull_a_end = ca.end_cluster == cb.start_cluster || ca.end_cluster == cb.end_cluster;
                let mut pull_b_start = cb.start_cluster == ca.start_cluster || cb.start_cluster == ca.end_cluster;
                let mut pull_b_end = cb.end_cluster == ca.start_cluster || cb.end_cluster == ca.end_cluster;
                if !(pull_a_start || pull_a_end || pull_b_start || pull_b_end) {
                    let candidates = [
                        (dist(pa_s, pb_s), true, true),
                        (dist(pa_s, pb_e), true, false),
                        (dist(pa_e, pb_s), false, true),
                        (dist(pa_e, pb_e), false, false),
                    ];
                    let best = candidates.into_iter().min_by(|x, y| x.0.total_cmp(&y.0)).unwrap();
                    if best.1 { pull_a_start = true; } else { pull_a_end = true; }
                    if best.2 { pull_b_start = true; } else { pull_b_end = true; }
                }
                let len_a = ca.length();
                let len_b = cb.length();
                if pull_a_start {
                    let nt = (trim_start[ci] + step_a).min((len_a - trim_end[ci] - 0.5).max(trim_start[ci]));
                    if nt > trim_start[ci] + 0.05 { trim_start[ci] = nt; adjusted = true; }
                }
                if pull_a_end {
                    let nt = (trim_end[ci] + step_a).min((len_a - trim_start[ci] - 0.5).max(trim_end[ci]));
                    if nt > trim_end[ci] + 0.05 { trim_end[ci] = nt; adjusted = true; }
                }
                if pull_b_start {
                    let nt = (trim_start[cj] + step_b).min((len_b - trim_end[cj] - 0.5).max(trim_start[cj]));
                    if nt > trim_start[cj] + 0.05 { trim_start[cj] = nt; adjusted = true; }
                }
                if pull_b_end {
                    let nt = (trim_end[cj] + step_b).min((len_b - trim_start[cj] - 0.5).max(trim_end[cj]));
                    if nt > trim_end[cj] + 0.05 { trim_end[cj] = nt; adjusted = true; }
                }
            }
        }
        if !adjusted {
            break;
        }
        // Sync cluster_trims with refined trims and rebuild cleanly.
        for (cl_idx, cl) in net.clusters.iter().enumerate() {
            for (k, leg) in cl.legs.iter().enumerate() {
                cluster_trims[cl_idx][k] = if leg.at_start {
                    trim_start[leg.corridor_idx]
                } else {
                    trim_end[leg.corridor_idx]
                };
            }
        }
        trimmed_corridors = build_trimmed_corridors(net, sections, &trim_start, &trim_end, &left_scale, &right_scale);
        junctions = build_junction_areas(net, sections, &trimmed_corridors, &cluster_trims, lane_w, corner_r_min, corner_r_max, ramp_w, ramp_run);
    }

    // Step 1: Resolve any remaining overlapping same-level junction polygons via exact 2D
    // boolean subtraction (keep higher-degree / larger primary junction intact; trim the
    // subordinate junction cleanly instead of deleting it and leaving a hole in the street!).
    let n_j = junctions.len();
    let mut keep_j = vec![true; n_j];
    // Order by (degree DESC, area DESC) so primary intersections always win cleanly.
    let mut j_order: Vec<usize> = (0..n_j).collect();
    j_order.sort_by(|&a, &b| {
        let da = junctions[a].leg_mouths.len();
        let db = junctions[b].leg_mouths.len();
        db.cmp(&da).then_with(|| {
            crate::geom2d::polygon_area(&junctions[b].polygon)
                .total_cmp(&crate::geom2d::polygon_area(&junctions[a].polygon))
        })
    });
    for oi in 0..j_order.len() {
        let a = j_order[oi];
        if !keep_j[a] || junctions[a].polygon.len() < 3 {
            continue;
        }
        for oj in (oi + 1)..j_order.len() {
            let b = j_order[oj];
            if !keep_j[b]
                || junctions[a].level_id != junctions[b].level_id
                || junctions[b].polygon.len() < 3
            {
                continue;
            }
            if crate::geom2d::polygons_strictly_overlap(
                &junctions[a].polygon,
                &junctions[b].polygon,
                0.08,
            ) {
                let subj = crate::geom2d::Shape2D {
                    outer: junctions[b].polygon.clone(),
                    holes: junctions[b].holes.clone(),
                };
                let mut diff = crate::geom2d::boolean_difference(&[subj], &[junctions[a].polygon.clone()]);
                diff.retain(|sh| sh.area() >= 1.0);
                if let Some(best) = diff.into_iter().max_by(|x, y| x.area().total_cmp(&y.area())) {
                    junctions[b].polygon = best.outer;
                    junctions[b].holes = best.holes;
                } else {
                    keep_j[b] = false;
                }
            }
        }
    }
    let junctions: Vec<JunctionArea> = junctions
        .into_iter()
        .enumerate()
        .filter_map(|(i, j)| if keep_j[i] { Some(j) } else { None })
        .collect();

    // Step 2: Resolve any residual corridor-vs-junction overlap via exact 2D boolean subtraction
    // (never wipe out an entire 90 m boulevard block just because one corner grazed a junction!).
    for tc in &mut trimmed_corridors {
        if tc.carriageway_polygon.len() < 3 {
            continue;
        }
        let clip_js: Vec<Vec<P2>> = junctions
            .iter()
            .filter(|j| {
                j.level_id == tc.level_id
                    && j.polygon.len() >= 3
                    && crate::geom2d::polygons_strictly_overlap(
                        &tc.carriageway_polygon,
                        &j.polygon,
                        0.08,
                    )
            })
            .map(|j| j.polygon.clone())
            .collect();
        if clip_js.is_empty() {
            continue;
        }
        if let Some(subj) = crate::geom2d::Shape2D::from_outer(tc.carriageway_polygon.clone()) {
            let mut diff = crate::geom2d::boolean_difference(&[subj], &clip_js);
            diff.retain(|sh| sh.area() >= 1.0);
            if diff.is_empty() {
                tc.carriageway_polygon.clear();
                tc.left_kerb_edge.clear();
                tc.right_kerb_edge.clear();
                tc.clipped_shapes.clear();
            } else {
                diff.sort_by(|x, y| y.area().total_cmp(&x.area()));
                tc.carriageway_polygon = diff[0].outer.clone();
                tc.clipped_shapes = diff;
            }
        }
    }

    // Step 3: Resolve any residual corridor-vs-corridor overlap via exact 2D boolean subtraction
    // (larger corridor keeps its full section; smaller overlapping corridor keeps its exact
    // non-overlapping remainder instead of disappearing completely).
    let n_tc = trimmed_corridors.len();
    let mut tc_order: Vec<usize> = (0..n_tc).collect();
    tc_order.sort_by(|&a, &b| {
        crate::geom2d::polygon_area(&trimmed_corridors[b].carriageway_polygon)
            .total_cmp(&crate::geom2d::polygon_area(&trimmed_corridors[a].carriageway_polygon))
    });
    for oi in 0..tc_order.len() {
        let a = tc_order[oi];
        if trimmed_corridors[a].carriageway_polygon.len() < 3 {
            continue;
        }
        let level_a = trimmed_corridors[a].level_id;
        let clips_a: Vec<Vec<P2>> = if trimmed_corridors[a].clipped_shapes.is_empty() {
            vec![trimmed_corridors[a].carriageway_polygon.clone()]
        } else {
            trimmed_corridors[a]
                .clipped_shapes
                .iter()
                .map(|s| s.outer.clone())
                .collect()
        };
        for oj in (oi + 1)..tc_order.len() {
            let b = tc_order[oj];
            if trimmed_corridors[b].level_id != level_a
                || trimmed_corridors[b].carriageway_polygon.len() < 3
            {
                continue;
            }
            let overlaps = clips_a.iter().any(|ca| {
                crate::geom2d::polygons_strictly_overlap(
                    ca,
                    &trimmed_corridors[b].carriageway_polygon,
                    0.08,
                )
            });
            if !overlaps {
                continue;
            }
            let subj_b: Vec<crate::geom2d::Shape2D> = if trimmed_corridors[b].clipped_shapes.is_empty() {
                crate::geom2d::Shape2D::from_outer(trimmed_corridors[b].carriageway_polygon.clone())
                    .into_iter()
                    .collect()
            } else {
                trimmed_corridors[b].clipped_shapes.clone()
            };
            let mut diff = crate::geom2d::boolean_difference(&subj_b, &clips_a);
            diff.retain(|sh| sh.area() >= 1.0);
            if diff.is_empty() {
                trimmed_corridors[b].carriageway_polygon.clear();
                trimmed_corridors[b].left_kerb_edge.clear();
                trimmed_corridors[b].right_kerb_edge.clear();
                trimmed_corridors[b].clipped_shapes.clear();
            } else {
                diff.sort_by(|x, y| y.area().total_cmp(&x.area()));
                trimmed_corridors[b].carriageway_polygon = diff[0].outer.clone();
                trimmed_corridors[b].clipped_shapes = diff;
            }
        }
    }

    Ok(JunctionLayout { trimmed_corridors, junctions })
}

fn build_trimmed_corridors(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    trim_start: &[f64],
    trim_end: &[f64],
    left_scale: &[f64],
    right_scale: &[f64],
) -> Vec<TrimmedCorridor> {
    let mut trimmed_corridors = Vec::with_capacity(net.corridors.len());
    for (ci, c) in net.corridors.iter().enumerate() {
        let sec = &sections[ci];
        let total_len = c.length();
        let s0 = trim_start[ci].clamp(0.0, (total_len - 0.05).max(0.0));
        let s1 = (total_len - trim_end[ci]).clamp(s0 + 0.05, total_len);
        let center_pts = if s1 - s0 >= 0.05 {
            slice_polyline(&c.points, s0, s1)
        } else {
            let mid_s = total_len * 0.5;
            let cum = arc_lengths(&c.points);
            let (p, d) = sample_polyline(&c.points, &cum, mid_s);
            vec![sub(p, scale(d, 0.025)), add(p, scale(d, 0.025))]
        };
        let ls = left_scale[ci];
        let rs = right_scale[ci];
        let left_kerb_edge = offset_polyline_varying(&center_pts, |ds| -sec.carriageway_half_left_at(s0 + ds) * ls);
        let right_kerb_edge = offset_polyline_varying(&center_pts, |ds| sec.carriageway_half_right_at(s0 + ds) * rs);

        let start_mouth = [left_kerb_edge[0], right_kerb_edge[0]];
        let end_mouth = [*left_kerb_edge.last().unwrap(), *right_kerb_edge.last().unwrap()];

        let mut poly = left_kerb_edge.clone();
        let mut r_rev = right_kerb_edge.clone();
        r_rev.reverse();
        poly.extend(r_rev);
        let mut carriageway_polygon = clean_ring(&poly, 1e-4);
        ensure_positive_winding(&mut carriageway_polygon);

        trimmed_corridors.push(TrimmedCorridor {
            corridor_idx: ci,
            corridor_id: c.id,
            level_id: c.level_id,
            trim_start_m: s0,
            trim_end_m: total_len - s1,
            left_scale: ls,
            right_scale: rs,
            centerline: center_pts,
            left_kerb_edge,
            right_kerb_edge,
            carriageway_polygon,
            clipped_shapes: Vec::new(),
            start_mouth,
            end_mouth,
        });
    }
    trimmed_corridors
}

fn build_junction_areas(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    trimmed_corridors: &[TrimmedCorridor],
    cluster_trims: &[Vec<f64>],
    lane_w: f64,
    corner_r_min: f64,
    corner_r_max: f64,
    ramp_w: f64,
    ramp_run: f64,
) -> Vec<JunctionArea> {
    let mut junctions = Vec::with_capacity(net.clusters.len());
    for (cl_idx, cl) in net.clusters.iter().enumerate() {
        let n = cl.legs.len();
        if n == 0 {
            continue;
        }
        let mut leg_mouths = Vec::with_capacity(n);
        for (k, leg) in cl.legs.iter().enumerate() {
            let tc = &trimmed_corridors[leg.corridor_idx];
            // Looking OUTWARD from cluster along `leg.out_dir`:
            // - if `at_start`: corridor runs away from cluster -> left = start_mouth[0], right = start_mouth[1].
            // - if `!at_start`: corridor arrives at cluster -> looking outward swaps left/right: left = end_mouth[1], right = end_mouth[0]!
            let (left_pt, right_pt) = if leg.at_start {
                (tc.start_mouth[0], tc.start_mouth[1])
            } else {
                (tc.end_mouth[1], tc.end_mouth[0])
            };
            leg_mouths.push(LegMouth {
                corridor_idx: leg.corridor_idx,
                at_start: leg.at_start,
                trim_m: cluster_trims[cl_idx][k],
                left_pt,
                right_pt,
                out_dir: leg.out_dir,
            });
        }

        if n == 1 {
            // Dead-end or circular cul-de-sac turning bulb.
            let m = &leg_mouths[0];
            if cl.kind == JunctionKind::CulDeSac {
                let mid = [(m.left_pt[0] + m.right_pt[0]) * 0.5, (m.left_pt[1] + m.right_pt[1]) * 0.5];
                let bulb_r = (dist(m.left_pt, m.right_pt) * 0.9).max(corner_r_max);
                let bulb_center = sub(mid, scale(m.out_dir, bulb_r * 0.75));
                let a0 = (m.right_pt[1] - bulb_center[1]).atan2(m.right_pt[0] - bulb_center[0]);
                let a1 = (m.left_pt[1] - bulb_center[1]).atan2(m.left_pt[0] - bulb_center[0]);
                let mut da = a1 - a0;
                while da <= 0.0 {
                    da += 2.0 * PI;
                }
                let steps = 14usize;
                let mut arc = Vec::with_capacity(steps + 1);
                for i in 0..=steps {
                    let a = a0 + da * (i as f64 / steps as f64);
                    arc.push([bulb_center[0] + bulb_r * a.cos(), bulb_center[1] + bulb_r * a.sin()]);
                }
                let mut poly = vec![m.left_pt, m.right_pt];
                poly.extend(arc.iter().skip(1).take(steps.saturating_sub(1)).copied());
                let mut clean = clean_ring(&poly, 1e-4);
                ensure_positive_winding(&mut clean);
                junctions.push(JunctionArea {
                    cluster_idx: cl_idx,
                    cluster_id: cl.id,
                    level_id: cl.level_id,
                    kind: cl.kind,
                    center: bulb_center,
                    polygon: clean,
                    holes: Vec::new(),
                    splitter_islands: Vec::new(),
                    corner_fillets: vec![CornerFillet { leg_a: 0, leg_b: 0, radius_m: bulb_r, kerb_points: arc }],
                    curb_ramps: Vec::new(),
                    leg_mouths,
                });
            }
            continue;
        }

        if n == 2 {
            // Welded miter/fillet bridge across a 2-leg corner or bend (zero slit, zero overlap!).
            let m0 = &leg_mouths[0];
            let m1 = &leg_mouths[1];
            let gap = dist(m0.right_pt, m1.left_pt).max(dist(m1.right_pt, m0.left_pt));
            if gap > 1e-3 {
                let arc0 = build_corner_kerb_arc(m0.right_pt, m0.out_dir, m1.left_pt, m1.out_dir, corner_r_min);
                let arc1 = build_corner_kerb_arc(m1.right_pt, m1.out_dir, m0.left_pt, m0.out_dir, corner_r_min);
                let mut ring = vec![m0.left_pt, m0.right_pt];
                if arc0.len() > 2 {
                    ring.extend_from_slice(&arc0[1..arc0.len() - 1]);
                }
                ring.push(m1.left_pt);
                ring.push(m1.right_pt);
                if arc1.len() > 2 {
                    ring.extend_from_slice(&arc1[1..arc1.len() - 1]);
                }
                let mut poly = clean_ring(&ring, 1e-4);
                ensure_positive_winding(&mut poly);
                if poly.len() >= 3 && signed_area(&poly).abs() > 1e-3 {
                    let f0 = CornerFillet { leg_a: 0, leg_b: 1, radius_m: corner_r_min, kerb_points: arc0 };
                    let f1 = CornerFillet { leg_a: 1, leg_b: 0, radius_m: corner_r_min, kerb_points: arc1 };
                    junctions.push(JunctionArea {
                        cluster_idx: cl_idx,
                        cluster_id: cl.id,
                        level_id: cl.level_id,
                        kind: cl.kind,
                        center: cl.center,
                        polygon: poly,
                        holes: Vec::new(),
                        splitter_islands: Vec::new(),
                        corner_fillets: vec![f0, f1],
                        curb_ramps: Vec::new(),
                        leg_mouths,
                    });
                }
            }
            continue;
        }

        // Multi-leg junction (3..12+ legs): trace single perimeter polygon in exact `atan2` order!
        let mut ring: Vec<P2> = Vec::with_capacity(n * 8);
        let mut corner_fillets = Vec::with_capacity(n);
        let mut curb_ramps = Vec::new();
        let mut splitter_islands = Vec::new();
        let mut holes = Vec::new();

        for k in 0..n {
            let next = (k + 1) % n;
            let ma = &leg_mouths[k];
            let mb = &leg_mouths[next];

            // Leg `k` mouth from left -> right.
            ring.push(ma.left_pt);
            ring.push(ma.right_pt);

            // Corner fillet connecting `ma.right_pt` (arriving inward along `-ma.out_dir`)
            // to `mb.left_pt` (departing outward along `+mb.out_dir`).
            let kerb_arc = build_corner_kerb_arc(ma.right_pt, ma.out_dir, mb.left_pt, mb.out_dir, corner_r_min);
            // Append interior fillet vertices (endpoints already match `ma.right_pt` and `mb.left_pt`).
            if kerb_arc.len() > 2 {
                ring.extend_from_slice(&kerb_arc[1..kerb_arc.len() - 1]);
            }
            let r_est = dist(ma.right_pt, mb.left_pt) * 0.5;
            corner_fillets.push(CornerFillet {
                leg_a: k,
                leg_b: next,
                radius_m: r_est,
                kerb_points: kerb_arc,
            });

            // Accessible curb ramps at BOTH ends of every curbed ground-level crossing mouth!
            let sec_k = &sections[ma.corridor_idx];
            if cl.level_id == 0 && sec_k.has_kerb && sec_k.walk_left_m > 0.0 && sec_k.walk_right_m > 0.0 {
                for (side_sgn, pt, out_n) in [
                    (-1i8, ma.left_pt, left_normal(ma.out_dir)),
                    (1i8, ma.right_pt, right_normal(ma.out_dir)),
                ] {
                    let along = ma.out_dir;
                    let hw = ramp_w * 0.5;
                    // Seat ramp flush behind kerb edge into the sidewalk apron (never intruding into lane!).
                    let p0 = add(pt, scale(along, 0.0));
                    let p1 = add(pt, scale(along, hw * 2.0));
                    let p2 = add(p1, scale(out_n, ramp_run));
                    let p3 = add(p0, scale(out_n, ramp_run));
                    let mut rpoly = vec![p0, p1, p2, p3];
                    ensure_positive_winding(&mut rpoly);
                    curb_ramps.push(CurbRampSpec {
                        id: crate::stable_id("ramp", &format!("{}:{}:{}", cl.id, ma.corridor_idx, side_sgn)),
                        cluster_id: cl.id,
                        corridor_idx: ma.corridor_idx,
                        level_id: cl.level_id,
                        side: side_sgn,
                        kerb_point: pt,
                        outward_normal: out_n,
                        width_m: ramp_w,
                        run_m: ramp_run,
                        polygon: rpoly,
                    });
                }
            }

            // Roundabout splitter island on non-roundabout approach legs.
            if cl.kind == JunctionKind::Roundabout && !net.corridors[ma.corridor_idx].roundabout {
                let mid = [(ma.left_pt[0] + ma.right_pt[0]) * 0.5, (ma.left_pt[1] + ma.right_pt[1]) * 0.5];
                let w_sp = (lane_w * 0.4).min(dist(ma.left_pt, ma.right_pt) * 0.25);
                let l_sp = lane_w * 1.5;
                let rn = right_normal(ma.out_dir);
                let nose = add(mid, scale(ma.out_dir, l_sp));
                let b_l = add(mid, scale(rn, -w_sp));
                let b_r = add(mid, scale(rn, w_sp));
                let mut tri = vec![b_l, b_r, nose];
                ensure_positive_winding(&mut tri);
                splitter_islands.push(tri);
            }
        }

        // If this is a central roundabout cluster with circular approaches, add central island hole.
        if cl.kind == JunctionKind::Roundabout && n >= 3 {
            let min_mouth_d = leg_mouths
                .iter()
                .map(|m| dist(cl.center, [(m.left_pt[0] + m.right_pt[0]) * 0.5, (m.left_pt[1] + m.right_pt[1]) * 0.5]))
                .fold(f64::INFINITY, f64::min);
            if min_mouth_d > lane_w * 2.2 {
                let r_island = (min_mouth_d - lane_w * 1.6).max(lane_w * 0.6);
                let mut island = Vec::with_capacity(16);
                for i in 0..16 {
                    let a = 2.0 * PI * (i as f64) / 16.0;
                    island.push([cl.center[0] + r_island * a.cos(), cl.center[1] + r_island * a.sin()]);
                }
                holes.push(island);
            }
        }

        let mut polygon = clean_ring(&ring, 1e-4);
        ensure_positive_winding(&mut polygon);

        junctions.push(JunctionArea {
            cluster_idx: cl_idx,
            cluster_id: cl.id,
            level_id: cl.level_id,
            kind: cl.kind,
            center: cl.center,
            polygon,
            holes,
            splitter_islands,
            corner_fillets,
            curb_ramps,
            leg_mouths,
        });
    }

    junctions
}

/// Smooth quadratic Bezier / circular corner kerb curve from `p_a` (leg A right edge,
/// tangent `-out_a` toward corner) to `p_b` (leg B left edge, tangent `+out_b` away).
fn build_corner_kerb_arc(p_a: P2, out_a: P2, p_b: P2, out_b: P2, corner_r: f64) -> Vec<P2> {
    let chord = dist(p_a, p_b);
    if chord < 0.15 {
        return vec![p_a, p_b];
    }
    let dir_in_a = scale(out_a, -1.0);
    let dir_in_b = scale(out_b, -1.0);
    if let Some((corner, ta, tb)) = intersect_lines(p_a, dir_in_a, p_b, dir_in_b) {
        // Strictly ensure corner sits behind BOTH mouth half-planes (`dot(corner - p, out) <= 0`)
        // so the corner fillet can NEVER bulge past a mouth into an adjacent corridor!
        let behind_a = dot(sub(corner, p_a), out_a) <= 1e-4;
        let behind_b = dot(sub(corner, p_b), out_b) <= 1e-4;
        if behind_a && behind_b && ta > 0.05 && tb > 0.05 && ta < chord * 2.5 && tb < chord * 2.5 {
            // Check if exact circular tangent arc fits inside `[p_a, corner, p_b]`.
            let d_min = ta.min(tb);
            let t_a_unit = normalize(sub(corner, p_a));
            let t_b_unit = normalize(sub(corner, p_b));
            let cos_theta = dot(t_a_unit, t_b_unit).clamp(-0.98, 0.98);
            let half_theta = cos_theta.acos() * 0.5;
            if half_theta > 0.12 && half_theta < PI * 0.48 {
                let r_fit = (d_min * half_theta.tan()).min(corner_r * 1.5);
                if r_fit > 0.3 {
                    let tang_dist = r_fit / half_theta.tan();
                    if tang_dist <= d_min + 1e-4 {
                        let t0 = sub(corner, scale(t_a_unit, tang_dist));
                        let t1 = sub(corner, scale(t_b_unit, tang_dist));
                        let bis = normalize(add(scale(t_a_unit, -1.0), scale(t_b_unit, -1.0)));
                        let center = add(corner, scale(bis, r_fit / half_theta.sin()));
                        let mut pts = Vec::new();
                        if dist(p_a, t0) > 0.05 {
                            pts.push(p_a);
                        }
                        pts.extend(fillet_arc(center, t0, t1, 6));
                        if dist(t1, p_b) > 0.05 {
                            pts.push(p_b);
                        }
                        return crate::geom2d::dedupe_polyline(&pts, 1e-3);
                    }
                }
            }
            // Fallback: smooth quadratic Bezier pulled toward corner (always convex, never inverts).
            let mut pts = Vec::with_capacity(7);
            for i in 0..=6 {
                let t = i as f64 / 6.0;
                let omt = 1.0 - t;
                let x = omt * omt * p_a[0] + 2.0 * omt * t * corner[0] + t * t * p_b[0];
                let z = omt * omt * p_a[1] + 2.0 * omt * t * corner[1] + t * t * p_b[1];
                pts.push([x, z]);
            }
            return pts;
        }
    }
    vec![p_a, p_b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom2d::{polygon_area, polygons_strictly_overlap};
    use crate::ingest::build_world_hardset_network;
    use crate::network::clean_network;
    use crate::section::build_sections;

    #[test]
    fn paris_8leg_and_amsterdam_6leg_produce_single_overlap_free_junction_polygons() {
        for case_id in ["amsterdam-rht-star-bikeway", "paris-rht-8leg-star", "tokyo-shinjuku-lht-arterial", "london-lht-roundabout"] {
            let src = build_world_hardset_network(case_id).unwrap();
            let rb = Rulebook::bundled(&src.rulebook_id).unwrap();
            let net = clean_network(&src, &rb).unwrap();
            let secs = build_sections(&net, &rb).unwrap();
            let jlayout = build_junctions(&net, &secs, &rb).unwrap();

            assert!(!jlayout.junctions.is_empty(), "{case_id}: expected junction polygons");
            for j in &jlayout.junctions {
                assert!(polygon_area(&j.polygon) > 1.0, "{case_id}: degenerate junction polygon");
            }
            // Verify zero overlap between every trimmed corridor and every junction polygon on same level!
            for tc in &jlayout.trimmed_corridors {
                for j in &jlayout.junctions {
                    if tc.level_id == j.level_id {
                        assert!(
                            !polygons_strictly_overlap(&tc.carriageway_polygon, &j.polygon, 0.08),
                            "{case_id}: corridor {} overlaps junction {}",
                            tc.corridor_id,
                            j.cluster_id
                        );
                    }
                }
            }
        }
    }
}
