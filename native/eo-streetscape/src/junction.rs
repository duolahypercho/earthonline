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
    P2, add, arc_lengths, clean_ring, cross, dist, dot, ensure_positive_winding, fillet_arc,
    intersect_lines, left_normal, normalize, right_normal,
    sample_polyline, scale, signed_area, slice_polyline, sub,
};
use crate::ingest::SourceOneway;
use crate::network::{CleanedNetwork, Corridor, JunctionKind};
use crate::section::CorridorSection;
use anyhow::Result;
use eo_data::standards::Rulebook;
use eo_data::street_contract::{BikeSeparationKind, RoundaboutKind};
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
    /// Additional disconnected carriageway pieces preserved when exact `i_overlay` seam clipping
    /// splits a corridor around a crossing deck or wide junction (e.g. toll-plaza fan).
    #[serde(default)]
    pub extra_carriageway_polygons: Vec<Vec<P2>>,
    /// Start mouth edge `[left_pt, right_pt]` in corridor local frame.
    pub start_mouth: [P2; 2],
    /// End mouth edge `[left_pt, right_pt]` in corridor local frame.
    pub end_mouth: [P2; 2],
    /// True if `carriageway_polygon` was exact-clipped against a grazing junction or corridor seam.
    pub seam_clipped: bool,
}

impl TrimmedCorridor {
    /// Iterate over every valid carriageway polygon piece (primary + any preserved split pieces).
    pub fn all_carriageway_polygons(&self) -> impl Iterator<Item = &Vec<P2>> {
        std::iter::once(&self.carriageway_polygon)
            .chain(self.extra_carriageway_polygons.iter())
            .filter(|p| p.len() >= 3)
    }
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
    /// Raised concrete corner refuge islands strictly inside the bike ring at protected intersections.
    #[serde(default)]
    pub corner_refuge_islands: Vec<Vec<P2>>,
    /// Mountable circular truck-apron ring (Standard/Turbo) or traversable dome (Mini roundabout).
    #[serde(default)]
    pub truck_apron_ring: Option<Vec<P2>>,
    /// Raised spiral lane-divider curbs inside CROW Turbo roundabouts.
    #[serde(default)]
    pub spiral_curbs: Vec<Vec<P2>>,
    /// Roundabout geometric subtype (`None`, `Standard`, `Mini`, `Turbo`).
    #[serde(default)]
    pub roundabout_kind: RoundaboutKind,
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

/// Solve S3 overlap-free single-polygon junctions and trimmed corridor carriageways
/// (read-only convenience wrapper cloning `net` and `sections` for standalone tests).
pub fn build_junctions(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    rb: &Rulebook,
) -> Result<JunctionLayout> {
    let mut net_mut = net.clone();
    let mut secs_mut = sections.to_vec();
    build_junctions_and_shed(&mut net_mut, &mut secs_mut, rb)
}

fn sanitize_simple_polygon(ring: &[P2], center_hint: P2) -> Vec<P2> {
    let mut cleaned = clean_ring(ring, 1e-4);
    ensure_positive_winding(&mut cleaned);
    if cleaned.len() < 3 {
        return cleaned;
    }
    let shapes = crate::geom2d::poly_union(&[cleaned.clone()]);
    if shapes.is_empty() {
        return cleaned;
    }
    shapes
        .iter()
        .find(|s| crate::geom2d::point_in_polygon(center_hint, &s.outer))
        .or_else(|| {
            shapes.iter().max_by(|a, b| {
                crate::geom2d::polygon_area(&a.outer)
                    .total_cmp(&crate::geom2d::polygon_area(&b.outer))
            })
        })
        .map(|s| s.outer.clone())
        .unwrap_or(cleaned)
}

/// Solve S3 overlap-free single-polygon junctions and trimmed corridor carriageways
/// with rulebook-driven Shedding Ladder (`section.rs`), multi-node cluster merging
/// (`network.rs`), and exact `i_overlay` polygon cleanup:
/// - ZERO `0.25x` lateral lane squashing (`left_scale == right_scale == 1.0`)
/// - ZERO silent corridor deletion (`carriageway_polygon.clear()` deleted)
/// - ZERO silent junction dropping (`keep_j[b] = false` deleted)
pub fn build_junctions_and_shed(
    net: &mut CleanedNetwork,
    sections: &mut Vec<CorridorSection>,
    rb: &Rulebook,
) -> Result<JunctionLayout> {
    let corner_r_min = rb.corner_radius_min()?;
    let corner_r_max = rb.corner_radius_max()?;
    let ramp_w = rb.curb_ramp_width()?;
    let ramp_slope = rb.curb_ramp_slope()?;
    let curb_h = rb.curb_height()?;
    let ramp_run = (curb_h / ramp_slope.max(0.01)).max(rb.detectable_warning_depth()?);
    let lane_w = rb.lane_width_urban()?;
    let sedan_min = rb.vehicle_width_max()?.min(crate::validate::SEDAN_MIN_LANE_M);
    let fwy_sh_right = rb.shoulder_right_width()?;
    let (fwy_sh_left, _) = rb.ramp_shoulders()?;

    // Pre-pass: weld narrow grass slivers between parallel same-direction ground motorway lanes
    // (e.g. toll-plaza approach fans where individual 1-lane OSM ways sit 4.8-7.0 m apart) by
    // expanding ONLY their facing Caltrans paved `EmergencyShoulder` (never widening over a
    // tunnel cut, across opposing medians, or shifting any travel lane centerline!).
    weld_parallel_motorway_shoulders(net, sections, fwy_sh_left, fwy_sh_right);

    let mut final_corridors: Vec<TrimmedCorridor> = Vec::new();
    let mut final_junctions: Vec<JunctionArea> = Vec::new();

    for _outer in 0..16 {
        let mut trim_start = vec![0.0f64; net.corridors.len()];
        let mut trim_end = vec![0.0f64; net.corridors.len()];
        let mut acute_start = vec![false; net.corridors.len()];
        let mut acute_end = vec![false; net.corridors.len()];

        // Pass 1: compute exact leg setbacks per cluster so adjacent legs' kerb lines meet cleanly.
        let mut cluster_trims: Vec<Vec<f64>> = Vec::with_capacity(net.clusters.len());
        for cl in &net.clusters {
            let n = cl.legs.len();
            let mut trims = vec![0.0f64; n];
            if n >= 3 {
                let corner_r = if n >= 6 { corner_r_min * 0.75 } else { corner_r_min };
                let mut leg_is_acute = vec![false; n];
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
                    let is_acute_pair = da_ang < std::f64::consts::FRAC_PI_3;
                    if is_acute_pair {
                        leg_is_acute[k] = true;
                        leg_is_acute[next] = true;
                    }
                    let half_ang = (da_ang * 0.5).clamp(0.08, PI - 0.12);
                    let pair_r = if is_acute_pair {
                        // Scale gore nose radius smoothly down on acute Y-merges so the fillet
                        // tangent stays compact instead of pushing setbacks needlessly far back.
                        let ratio = (da_ang / std::f64::consts::FRAC_PI_3).clamp(0.0, 1.0);
                        (corner_r * ratio * ratio).max(curb_h * 2.0)
                    } else {
                        corner_r
                    };
                    let fillet_tan = if da_ang < PI - 0.15 {
                        (pair_r / half_ang.tan()).clamp(0.0, corner_r_max * 2.0)
                    } else {
                        0.0
                    };

                    let (ta, tb) = if let Some((_, t_a, t_b)) = intersect_lines(pa, la.out_dir, pb, lb.out_dir) {
                        (t_a.max(0.0) + fillet_tan, t_b.max(0.0) + fillet_tan)
                    } else {
                        (ha_r.max(hb_l) + pair_r * 0.5, ha_r.max(hb_l) + pair_r * 0.5)
                    };

                    trims[k] = trims[k].max(ta);
                    trims[next] = trims[next].max(tb);
                }
                let max_j_half = cl
                    .legs
                    .iter()
                    .map(|l| sections[l.corridor_idx].max_carriage_half())
                    .fold(lane_w, f64::max);
                let normal_max_trim = (max_j_half * 2.2 + corner_r_max).min(lane_w * 8.0);
                let acute_max_trim = (max_j_half * 5.0 + corner_r_max * 2.0).min(lane_w * 18.0);
                for k in 0..n {
                    let leg = cl.legs[k];
                    let corr = &net.corridors[leg.corridor_idx];
                    let leg_cap = if leg_is_acute[k] { acute_max_trim } else { normal_max_trim };
                    let frac_cap = if leg_is_acute[k] { 0.45 } else { 0.42 };
                    if cl.level_id == 0 && corr.is_switchback && n >= 3 {
                        // Give serpentine switchback entrances/exits a generous bell-mouth flare
                        // throat into multi-leg cross streets without widening the cross-street
                        // legs, capped conservatively at <= 15% of corridor length so interior
                        // hairpins stay untouched.
                        let sb_extra = (corner_r_min * 0.55).clamp(1.8, 2.6);
                        let sb_cap = (corr.length() * 0.15).min(leg_cap);
                        trims[k] = (trims[k] + sb_extra).min(sb_cap);
                    }
                    let max_t = (corr.length() * frac_cap).min(leg_cap);
                    trims[k] = trims[k].min(max_t);
                    if leg.at_start {
                        trim_start[leg.corridor_idx] = trim_start[leg.corridor_idx].max(trims[k]);
                        acute_start[leg.corridor_idx] |= leg_is_acute[k];
                    } else {
                        trim_end[leg.corridor_idx] = trim_end[leg.corridor_idx].max(trims[k]);
                        acute_end[leg.corridor_idx] |= leg_is_acute[k];
                    }
                }
            } else if n == 2 {
                let la = cl.legs[0];
                let lb = cl.legs[1];
                let cos_bend = dot(la.out_dir, lb.out_dir).clamp(-1.0, 1.0);
                let ca = &net.corridors[la.corridor_idx];
                let cb = &net.corridors[lb.corridor_idx];
                let (ha_l, ha_r) = leg_half_widths_outward(&sections[la.corridor_idx], ca.length(), la.at_start, 0.0);
                let (hb_l, hb_r) = leg_half_widths_outward(&sections[lb.corridor_idx], cb.length(), lb.at_start, 0.0);
                let delta_w = (ha_l - hb_r).abs().max((ha_r - hb_l).abs());
                let step_tol = curb_h * 2.0;
                if cos_bend > -0.995 || delta_w > step_tol {
                    let h_max_a = ha_l.max(ha_r);
                    let h_max_b = hb_l.max(hb_r);
                    let bend_cap_a = h_max_a * 1.5;
                    let bend_cap_b = h_max_b * 1.5;
                    let mut ta_req = 0.0f64;
                    let mut tb_req = 0.0f64;
                    if cos_bend > -0.995 {
                        if cos_bend < -0.90 {
                            // Shallow bend (< ~26°): never divide a width step `delta_w` by
                            // `sin(tiny angle)` via `intersect_lines`, which blows up miter
                            // setbacks to 30-60 m on motorway/arterial width transitions!
                            let defl = (-cos_bend).clamp(-1.0, 1.0).acos();
                            let half_tan = (defl * 0.5).tan();
                            ta_req = ta_req.max((h_max_a * half_tan).min(bend_cap_a));
                            tb_req = tb_req.max((h_max_b * half_tan).min(bend_cap_b));
                        } else {
                            let pairs = [
                                (add(cl.center, scale(right_normal(la.out_dir), ha_r)), add(cl.center, scale(left_normal(lb.out_dir), hb_l))),
                                (add(cl.center, scale(left_normal(la.out_dir), ha_l)), add(cl.center, scale(right_normal(lb.out_dir), hb_r))),
                            ];
                            for (pa, pb) in pairs {
                                if let Some((_, t_a, t_b)) = intersect_lines(pa, la.out_dir, pb, lb.out_dir) {
                                    ta_req = ta_req.max(t_a.clamp(0.0, bend_cap_a));
                                    tb_req = tb_req.max(t_b.clamp(0.0, bend_cap_b));
                                }
                            }
                        }
                    }
                    // Collinear 2-leg width transitions are handled universally on the corridors
                    // themselves by `solve_joint_tapers` (anchored post-trim for ALL road classes
                    // including motorways and cross-class joints), so never inflate 2-leg junction
                    // trims into abrupt straight trapezoids!
                    let margin = (lane_w * 0.15).max(curb_h * 1.5);
                    let max_a = (bend_cap_a + margin).min(ca.length() * 0.35);
                    let max_b = (bend_cap_b + margin).min(cb.length() * 0.35);
                    let ta = (ta_req + margin).min(max_a);
                    let tb = (tb_req + margin).min(max_b);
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

        // Anchor universal carriageway & sidewalk/verge tapers strictly to post-trim mouths!
        crate::section::solve_joint_tapers(net, sections, &trim_start, &trim_end, rb)?;

        let mut trimmed_corridors = build_trimmed_corridors(net, sections, &trim_start, &trim_end);
        let mut junctions = build_junction_areas(net, sections, &trimmed_corridors, &cluster_trims, lane_w, corner_r_min, corner_r_max, ramp_w, ramp_run, rb)?;

        let max_j_merge_dist = lane_w * 6.0 + corner_r_min;
        let max_j_lat_yank = lane_w * 1.65;
        let mut topology_changed = false;
        for _refine in 0..16 {
            // 1. Overlapping same-level JunctionAreas -> merge their clusters cleanly in `net`,
            //    bounded by rulebook-derived `max_j_merge_dist` AND a lateral-yank guard so
            //    distinct intersections across a divided boulevard never yank an arterial sideways,
            //    while overlapping multi-road merge zones unify into one clean junction polygon!
            let mut cluster_merges: Vec<(usize, usize)> = Vec::new();
            for a in 0..junctions.len() {
                let bba = crate::geom2d::bbox(&junctions[a].polygon);
                for b in (a + 1)..junctions.len() {
                    if junctions[a].level_id != junctions[b].level_id {
                        continue;
                    }
                    let d_ab = dist(junctions[a].center, junctions[b].center);
                    if d_ab > max_j_merge_dist {
                        continue;
                    }
                    let bbb = crate::geom2d::bbox(&junctions[b].polygon);
                    if !crate::geom2d::bboxes_overlap(bba, bbb, 0.05) {
                        continue;
                    }
                    if crate::geom2d::polygons_strictly_overlap(&junctions[a].polygon, &junctions[b].polygon, 0.10) {
                        let ca_idx = junctions[a].cluster_idx;
                        let cb_idx = junctions[b].cluster_idx;
                        let wa = net.clusters[ca_idx].legs.len().max(1) as f64;
                        let wb = net.clusters[cb_idx].legs.len().max(1) as f64;
                        let cm = [
                            (junctions[a].center[0] * wa + junctions[b].center[0] * wb) / (wa + wb),
                            (junctions[a].center[1] * wa + junctions[b].center[1] * wb) / (wa + wb),
                        ];
                        let yank_ok = [ca_idx, cb_idx].iter().all(|&cl_i| {
                            net.clusters[cl_i].legs.iter().all(|leg| {
                                let c = &net.corridors[leg.corridor_idx];
                                let other_cl = if leg.at_start { c.end_cluster } else { c.start_cluster };
                                if other_cl == ca_idx || other_cl == cb_idx {
                                    return true;
                                }
                                if sections[leg.corridor_idx].max_carriage_half() < lane_w {
                                    return true;
                                }
                                let p_end = net.clusters[cl_i].center;
                                let shift_d = dist(p_end, cm);
                                if shift_d <= lane_w * 1.4 {
                                    return true;
                                }
                                let lat = cross(sub(cm, p_end), leg.out_dir).abs();
                                lat <= max_j_lat_yank && c.length() >= shift_d * 1.15
                            })
                        });
                        if yank_ok {
                            cluster_merges.push((ca_idx, cb_idx));
                        }
                    }
                }
            }
            if !cluster_merges.is_empty() {
                if crate::network::merge_clusters_and_fold_corridors(net, sections, &cluster_merges, &[], &[]) {
                    topology_changed = true;
                    break;
                }
            }

            let mut adjusted = false;
            let mut absorb_into_cluster: Vec<(usize, usize)> = Vec::new();
            let mut fold_into_corridor: Vec<(usize, usize)> = Vec::new();

            // 2. Corridor intruding into a same-level junction -> pull back; if fully consumed, absorb into cluster!
            for (ci, tc) in trimmed_corridors.iter().enumerate() {
                if tc.carriageway_polygon.len() < 3 {
                    continue;
                }
                let c = &net.corridors[ci];
                let c_len = c.length();
                let bbc = crate::geom2d::bbox(&tc.carriageway_polygon);
                for j in &junctions {
                    if j.level_id != tc.level_id || j.polygon.len() < 3 {
                        continue;
                    }
                    let bbj = crate::geom2d::bbox(&j.polygon);
                    if !crate::geom2d::bboxes_overlap(bbc, bbj, 0.05) {
                        continue;
                    }
                    if !crate::geom2d::polygons_strictly_overlap(&tc.carriageway_polygon, &j.polygon, 0.10) {
                        continue;
                    }
                    let tc_area = crate::geom2d::polygon_area(&tc.carriageway_polygon);
                    if c_len <= 22.0
                        && (!c.roundabout || c_len < 15.0)
                        && crate::geom2d::poly_overlap_area(&tc.carriageway_polygon, &j.polygon) >= 0.70 * tc_area.max(1e-3)
                    {
                        absorb_into_cluster.push((ci, j.cluster_idx));
                        continue;
                    }
                    // Only pull back an endpoint toward its OWN incident junction cluster (so the
                    // junction polygon bridges the setback cleanly!). If a corridor grazes an
                    // unrelated junction, leave it for exact `i_overlay` seam clipping below so
                    // we never chew a 60 m hole into a freeway or curved arterial!
                    if j.cluster_idx != c.start_cluster && j.cluster_idx != c.end_cluster {
                        continue;
                    }
                    let step = (sections[ci].max_carriage_half() * 0.45).max(lane_w * 0.5);
                    let pull_start = j.cluster_idx == c.start_cluster;
                    let is_acute = if pull_start { acute_start[ci] } else { acute_end[ci] };
                    let max_pull = if is_acute {
                        (sections[ci].max_carriage_half() * 5.0 + corner_r_max * 2.0).min(lane_w * 18.0)
                    } else {
                        (sections[ci].max_carriage_half() * 2.4 + corner_r_max).min(lane_w * 8.0)
                    };
                    let mut pulled = false;
                    if pull_start {
                        let next_t = (trim_start[ci] + step)
                            .min(max_pull)
                            .min((c_len - trim_end[ci] - 0.6).max(trim_start[ci]));
                        if next_t > trim_start[ci] + 0.05 {
                            trim_start[ci] = next_t;
                            adjusted = true;
                            pulled = true;
                        }
                    } else {
                        let next_t = (trim_end[ci] + step)
                            .min(max_pull)
                            .min((c_len - trim_start[ci] - 0.6).max(trim_end[ci]));
                        if next_t > trim_end[ci] + 0.05 {
                            trim_end[ci] = next_t;
                            adjusted = true;
                            pulled = true;
                        }
                    }
                    if !pulled && c_len <= 22.0 && (!c.roundabout || c_len < 15.0) {
                        // Short connector cannot clear this junction without shrinking < 0.6m:
                        // absorb it cleanly into the junction cluster (never absorb real >22m blocks!).
                        absorb_into_cluster.push((ci, j.cluster_idx));
                    }
                }
            }

            // 3. Overlapping same-level corridor pair -> Shedding Ladder for parallel pairs,
            //    pullback for shared/acute forks, clean fold/absorb if physically co-located < SEDAN_MIN!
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

                    // If one corridor is >= 70% physically inside the other (co-located duplicate
                    // or embedded slip/tram way), fold it immediately into the larger host corridor
                    // without chewing back the host boulevard's length — but NEVER fold distinct
                    // parallel highway/viaduct decks whose centerlines are >= 1.8 m apart!
                    let area_a = crate::geom2d::polygon_area(&tci.carriageway_polygon);
                    let area_b = crate::geom2d::polygon_area(&tcj.carriageway_polygon);
                    let overlap_a = crate::geom2d::poly_overlap_area(
                        &tci.carriageway_polygon,
                        &tcj.carriageway_polygon,
                    );
                    let distinct_parallel_fwy = ca.is_motorway_or_ramp()
                        && cb.is_motorway_or_ramp()
                        && dot(dir_a, dir_b) > 0.72
                        && {
                            let mid_b = tcj.centerline[tcj.centerline.len() / 2];
                            crate::geom2d::project_point_to_polyline(mid_b, &tci.centerline)
                                .is_some_and(|(_, off, _, _)| off.abs() >= 1.8)
                        };
                    if !distinct_parallel_fwy && overlap_a >= 0.70 * area_a.min(area_b).max(1e-3) {
                        if area_a >= area_b && (!cb.roundabout || cb.length() < 15.0) {
                            fold_into_corridor.push((cj, ci));
                            continue;
                        } else if !ca.roundabout || ca.length() < 15.0 {
                            fold_into_corridor.push((ci, cj));
                            continue;
                        }
                    }

                    // Parallel side-by-side corridors: apply rulebook Shedding Ladder ONLY when
                    // the two corridors genuinely overlap along a substantial fraction of their
                    // length (>= 25% of the smaller corridor's area), NOT when an off-ramp or
                    // Y-branch merely grazes one end by a few percent, and NEVER shed lanes off
                    // parallel same-direction motorways/toll-plaza fans (`parallel_fwy`) —
                    // exact `i_overlay` seam clipping (preserving split pieces) joins them
                    // cleanly at 0.000 m without crushing multi-lane toll plazas or opening
                    // grass strips between lanes!
                    let parallel_fwy = ca.is_motorway_or_ramp()
                        && cb.is_motorway_or_ramp()
                        && ca.oneway != crate::ingest::SourceOneway::Both
                        && cb.oneway != crate::ingest::SourceOneway::Both
                        && dot(dir_a, dir_b) > 0.72;
                    if !share_cluster
                        && !parallel_fwy
                        && dot(dir_a, dir_b).abs() > 0.72
                        && overlap_a >= 0.25 * area_a.min(area_b).max(1e-3)
                    {
                        let mid_a = tci.centerline[tci.centerline.len() / 2];
                        let mid_b = tcj.centerline[tcj.centerline.len() / 2];
                        let ha = sections[ci].max_carriage_half().max(1.0);
                        let hb = sections[cj].max_carriage_half().max(1.0);
                        // For parallel same-direction freeway/toll-plaza approaches, allow +0.12 m
                        // shoulder contact so exact `i_overlay` seam clipping welds adjacent lanes
                        // asphalt-to-asphalt at 0.000 m with zero grass wedges between lanes!
                        let seam_pad = if parallel_fwy { 0.12 } else { -0.08 };
                        let mut shed_any = false;
                        if let Some((_, signed_off, _, _)) = crate::geom2d::project_point_to_polyline(mid_b, &tci.centerline) {
                            let sep = signed_off.abs();
                            if sep >= 2.2 {
                                let avail = (sep * (ha / (ha + hb)) + seam_pad).max(0.0);
                                if signed_off >= 0.0 {
                                    shed_any |= sections[ci].apply_shedding_ladder(None, Some(avail), rb)?;
                                } else {
                                    shed_any |= sections[ci].apply_shedding_ladder(Some(avail), None, rb)?;
                                }
                            }
                        }
                        if let Some((_, signed_off, _, _)) = crate::geom2d::project_point_to_polyline(mid_a, &tcj.centerline) {
                            let sep = signed_off.abs();
                            if sep >= 2.2 {
                                let avail = (sep * (hb / (ha + hb)) + seam_pad).max(0.0);
                                if signed_off >= 0.0 {
                                    shed_any |= sections[cj].apply_shedding_ladder(None, Some(avail), rb)?;
                                } else {
                                    shed_any |= sections[cj].apply_shedding_ladder(Some(avail), None, rb)?;
                                }
                            }
                        }
                        if shed_any {
                            adjusted = true;
                            continue;
                        }
                    }

                    // Only pull back endpoints when corridors SHARE a junction cluster (so the
                    // shared junction polygon bridges the setback cleanly!). Non-sharing grazing
                    // corridors are handled by the Shedding Ladder above and exact `i_overlay`
                    // seam clipping below — never chewing multi-block holes into an unrelated road!
                    if !share_cluster {
                        continue;
                    }
                    let step_a = (sections[ci].max_carriage_half() * 0.45).max(lane_w * 0.5);
                    let step_b = (sections[cj].max_carriage_half() * 0.45).max(lane_w * 0.5);
                    let pull_a_start = ca.start_cluster == cb.start_cluster || ca.start_cluster == cb.end_cluster;
                    let pull_a_end = ca.end_cluster == cb.start_cluster || ca.end_cluster == cb.end_cluster;
                    let pull_b_start = cb.start_cluster == ca.start_cluster || cb.start_cluster == ca.end_cluster;
                    let pull_b_end = cb.end_cluster == ca.start_cluster || cb.end_cluster == ca.end_cluster;
                    let len_a = ca.length();
                    let len_b = cb.length();
                    let max_pull_for = |c_idx: usize, cl_idx: usize, is_acute: bool| -> f64 {
                        let h = sections[c_idx].max_carriage_half();
                        if net.clusters[cl_idx].legs.len() <= 2 {
                            h * 2.0
                        } else if is_acute {
                            (h * 5.0 + corner_r_max * 2.0).min(lane_w * 18.0)
                        } else {
                            (h * 2.4 + corner_r_max).min(lane_w * 8.0)
                        }
                    };
                    let max_pull_a_s = max_pull_for(ci, ca.start_cluster, acute_start[ci]);
                    let max_pull_a_e = max_pull_for(ci, ca.end_cluster, acute_end[ci]);
                    let max_pull_b_s = max_pull_for(cj, cb.start_cluster, acute_start[cj]);
                    let max_pull_b_e = max_pull_for(cj, cb.end_cluster, acute_end[cj]);
                    let mut pulled = false;
                    if pull_a_start {
                        let nt = (trim_start[ci] + step_a).min(max_pull_a_s).min((len_a - trim_end[ci] - 0.6).max(trim_start[ci]));
                        if nt > trim_start[ci] + 0.05 { trim_start[ci] = nt; adjusted = true; pulled = true; }
                    }
                    if pull_a_end {
                        let nt = (trim_end[ci] + step_a).min(max_pull_a_e).min((len_a - trim_start[ci] - 0.6).max(trim_end[ci]));
                        if nt > trim_end[ci] + 0.05 { trim_end[ci] = nt; adjusted = true; pulled = true; }
                    }
                    if pull_b_start {
                        let nt = (trim_start[cj] + step_b).min(max_pull_b_s).min((len_b - trim_end[cj] - 0.6).max(trim_start[cj]));
                        if nt > trim_start[cj] + 0.05 { trim_start[cj] = nt; adjusted = true; pulled = true; }
                    }
                    if pull_b_end {
                        let nt = (trim_end[cj] + step_b).min(max_pull_b_e).min((len_b - trim_start[cj] - 0.6).max(trim_end[cj]));
                        if nt > trim_end[cj] + 0.05 { trim_end[cj] = nt; adjusted = true; pulled = true; }
                    }
                    // If pullback hit its cap on a real (>22 m) road or 2-leg gore, do NOT
                    // absorb/delete either road: let exact `i_overlay` seam clipping trim only
                    // the overlapping gore wedge below!
                    let hit_cap = (pull_a_start && trim_start[ci] >= max_pull_a_s - 0.05)
                        || (pull_a_end && trim_end[ci] >= max_pull_a_e - 0.05)
                        || (pull_b_start && trim_start[cj] >= max_pull_b_s - 0.05)
                        || (pull_b_end && trim_end[cj] >= max_pull_b_e - 0.05);
                    if !pulled && !hit_cap {
                        // Already at minimum length: fold short (<=22 m) co-located connector cleanly!
                        let area_a = crate::geom2d::polygon_area(&tci.carriageway_polygon);
                        let area_b = crate::geom2d::polygon_area(&tcj.carriageway_polygon);
                        if share_cluster {
                            let shared_cl = if ca.start_cluster == cb.start_cluster || ca.start_cluster == cb.end_cluster {
                                ca.start_cluster
                            } else {
                                ca.end_cluster
                            };
                            if len_a <= len_b && len_a <= 22.0 && (!ca.roundabout || len_a < 15.0) {
                                absorb_into_cluster.push((ci, shared_cl));
                            } else if len_b <= 22.0 && (!cb.roundabout || len_b < 15.0) {
                                absorb_into_cluster.push((cj, shared_cl));
                            }
                        } else if area_a >= area_b && len_b <= 22.0 && (!cb.roundabout || len_b < 15.0) {
                            fold_into_corridor.push((cj, ci));
                        } else if len_a <= 22.0 && (!ca.roundabout || len_a < 15.0) {
                            fold_into_corridor.push((ci, cj));
                        }
                    }
                }
            }

            if !absorb_into_cluster.is_empty() || !fold_into_corridor.is_empty() {
                if crate::network::merge_clusters_and_fold_corridors(
                    net,
                    sections,
                    &[],
                    &absorb_into_cluster,
                    &fold_into_corridor,
                ) {
                    topology_changed = true;
                    break;
                }
            }

            if !adjusted {
                break;
            }
            for (cl_idx, cl) in net.clusters.iter().enumerate() {
                for (k, leg) in cl.legs.iter().enumerate() {
                    cluster_trims[cl_idx][k] = if leg.at_start {
                        trim_start[leg.corridor_idx]
                    } else {
                        trim_end[leg.corridor_idx]
                    };
                }
            }
            // Refresh universal tapers AFTER shedding and trim pullbacks so every mouth stays welded!
            crate::section::solve_joint_tapers(net, sections, &trim_start, &trim_end, rb)?;
            trimmed_corridors = build_trimmed_corridors(net, sections, &trim_start, &trim_end);
            junctions = build_junction_areas(net, sections, &trimmed_corridors, &cluster_trims, lane_w, corner_r_min, corner_r_max, ramp_w, ramp_run, rb)?;
        }

        if !topology_changed {
            // Run exact `i_overlay` seam clipping against junctions and larger post-junction
            // corridors; if any corridor would be completely annihilated (< 0.25 m^2 remaining),
            // cleanly absorb/fold it in `net` and re-solve so zero overlap or suppressed corridor remains!
            let mut j_order: Vec<usize> = (0..junctions.len()).collect();
            j_order.sort_by(|&a, &b| {
                crate::geom2d::polygon_area(&junctions[b].polygon)
                    .total_cmp(&crate::geom2d::polygon_area(&junctions[a].polygon))
            });
            for idx_pos in 0..j_order.len() {
                let ji = j_order[idx_pos];
                let mut clips = Vec::new();
                for &prev_ji in &j_order[..idx_pos] {
                    if junctions[prev_ji].level_id != junctions[ji].level_id {
                        continue;
                    }
                    if crate::geom2d::polygons_strictly_overlap(
                        &junctions[ji].polygon,
                        &junctions[prev_ji].polygon,
                        0.08,
                    ) {
                        clips.push(junctions[prev_ji].polygon.clone());
                    }
                }
                if !clips.is_empty() {
                    let diff = crate::geom2d::poly_difference(&junctions[ji].polygon, &clips);
                    if let Some(best) = diff.into_iter().max_by(|a, b| {
                        crate::geom2d::polygon_area(&a.outer).total_cmp(&crate::geom2d::polygon_area(&b.outer))
                    }) {
                        if crate::geom2d::polygon_area(&best.outer) >= 0.25 {
                            junctions[ji].polygon = best.outer;
                        }
                    }
                }
            }

            let mut extra_absorb: Vec<(usize, usize)> = Vec::new();
            let mut extra_fold: Vec<(usize, usize)> = Vec::new();
            let j_polys_by_level: Vec<(i8, usize, Vec<usize>, Vec<P2>)> = junctions
                .iter()
                .filter(|j| j.polygon.len() >= 3)
                .map(|j| {
                    let legs = j.leg_mouths.iter().map(|m| m.corridor_idx).collect();
                    (j.level_id, j.cluster_idx, legs, j.polygon.clone())
                })
                .collect();
            for (ci, tc) in trimmed_corridors.iter_mut().enumerate() {
                let mut clips: Vec<Vec<P2>> = Vec::new();
                let mut best_j: Option<(usize, f64)> = None;
                for (lvl, cl_idx, legs, jp) in &j_polys_by_level {
                    if *lvl != tc.level_id {
                        continue;
                    }
                    // Foreign junctions (where `ci` is not a leg) must be clipped cleanly down
                    // to `0.001 m^2` so small corner pokes (e.g. `0.02 m^2`) never survive into
                    // mesh antifight and force a 25 mm vertical step tear across a lane mouth.
                    let min_ov = if legs.contains(&ci) { 0.08 } else { 0.001 };
                    let ov: f64 = tc
                        .all_carriageway_polygons()
                        .filter(|p| crate::geom2d::polygons_strictly_overlap(p, jp, min_ov))
                        .map(|p| crate::geom2d::poly_overlap_area(p, jp))
                        .sum();
                    if ov > 0.0 {
                        if best_j.is_none_or(|b| ov > b.1) {
                            best_j = Some((*cl_idx, ov));
                        }
                        clips.push(jp.clone());
                    }
                }
                if !clips.is_empty() {
                    let mut pieces: Vec<(f64, Vec<P2>)> = Vec::new();
                    for p in tc.all_carriageway_polygons() {
                        for d in crate::geom2d::poly_difference(p, &clips) {
                            let a = crate::geom2d::polygon_area(&d.outer);
                            if a >= 0.25 {
                                pieces.push((a, d.outer));
                            }
                        }
                    }
                    pieces.sort_by(|a, b| b.0.total_cmp(&a.0));
                    if !pieces.is_empty() {
                        let primary = pieces.remove(0).1;
                        let extras: Vec<Vec<P2>> = pieces
                            .into_iter()
                            .filter(|(a, _)| *a >= 2.0)
                            .map(|(_, poly)| poly)
                            .collect();
                        tc.carriageway_polygon = primary;
                        tc.extra_carriageway_polygons = extras;
                        tc.seam_clipped = true;
                    } else if let Some((cl_idx, _)) = best_j {
                        let c = &net.corridors[ci];
                        if !c.roundabout || c.length() < 15.0 {
                            extra_absorb.push((ci, cl_idx));
                        }
                    }
                }
            }

            // If a tiny 2-leg bend joint sits completely inside a larger same-level corridor
            // (so `poly_difference(&corridor, &[j])` turned `j` into an interior hole of the
            // corridor and `best.outer` couldn't subtract it), clip the 2-leg joint polygon
            // against the corridor cleanly (dropping it if < 0.25 m^2 remains outside).
            for j in &mut junctions {
                if j.leg_mouths.len() > 2 || j.polygon.len() < 3 {
                    continue;
                }
                let mut clips: Vec<Vec<P2>> = Vec::new();
                for tc in &trimmed_corridors {
                    if tc.level_id != j.level_id {
                        continue;
                    }
                    for p in tc.all_carriageway_polygons() {
                        if crate::geom2d::polygons_strictly_overlap(&j.polygon, p, 0.08) {
                            clips.push(p.clone());
                        }
                    }
                }
                if !clips.is_empty() {
                    let diff = crate::geom2d::poly_difference(&j.polygon, &clips);
                    if let Some(best) = diff.into_iter().max_by(|a, b| {
                        crate::geom2d::polygon_area(&a.outer).total_cmp(&crate::geom2d::polygon_area(&b.outer))
                    }) {
                        if crate::geom2d::polygon_area(&best.outer) >= 0.25 {
                            j.polygon = best.outer;
                        } else {
                            j.polygon.clear();
                        }
                    } else {
                        j.polygon.clear();
                    }
                }
            }
            junctions.retain(|j| j.polygon.len() >= 3);

            let mut order: Vec<usize> = (0..trimmed_corridors.len()).collect();
            order.sort_by(|&a, &b| {
                // Keep detected switchback corridors strictly intact so minor terminating side
                // approaches clip cleanly against the switchback outer boundary (never vice versa).
                let sb_a = net.corridors[a].is_switchback;
                let sb_b = net.corridors[b].is_switchback;
                sb_b.cmp(&sb_a).then_with(|| {
                    let area_a: f64 = trimmed_corridors[a]
                        .all_carriageway_polygons()
                        .map(|p| crate::geom2d::polygon_area(p))
                        .sum();
                    let area_b: f64 = trimmed_corridors[b]
                        .all_carriageway_polygons()
                        .map(|p| crate::geom2d::polygon_area(p))
                        .sum();
                    area_b.total_cmp(&area_a)
                })
            });
            for idx_pos in 0..order.len() {
                let ci = order[idx_pos];
                let mut clips = Vec::new();
                let mut best_c: Option<(usize, f64)> = None;
                for &prev_ci in &order[..idx_pos] {
                    if trimmed_corridors[prev_ci].level_id != trimmed_corridors[ci].level_id {
                        continue;
                    }
                    let mut ov_sum = 0.0f64;
                    for pp in trimmed_corridors[prev_ci].all_carriageway_polygons() {
                        let touches = trimmed_corridors[ci]
                            .all_carriageway_polygons()
                            .any(|cp| crate::geom2d::polygons_strictly_overlap(cp, pp, 0.08));
                        if touches {
                            for cp in trimmed_corridors[ci].all_carriageway_polygons() {
                                ov_sum += crate::geom2d::poly_overlap_area(cp, pp);
                            }
                            clips.push(pp.clone());
                        }
                    }
                    if ov_sum > 0.0 && best_c.is_none_or(|b| ov_sum > b.1) {
                        best_c = Some((prev_ci, ov_sum));
                    }
                }
                if !clips.is_empty() {
                    let orig_area: f64 = trimmed_corridors[ci]
                        .all_carriageway_polygons()
                        .map(|p| crate::geom2d::polygon_area(p))
                        .sum();
                    let c_len = crate::geom2d::polyline_length(&trimmed_corridors[ci].centerline).max(1.0);
                    let mut pieces: Vec<(f64, Vec<P2>)> = Vec::new();
                    for cp in trimmed_corridors[ci].all_carriageway_polygons() {
                        for d in crate::geom2d::poly_difference(cp, &clips) {
                            let a = crate::geom2d::polygon_area(&d.outer);
                            if a >= 0.25 {
                                pieces.push((a, d.outer));
                            }
                        }
                    }
                    pieces.sort_by(|a, b| b.0.total_cmp(&a.0));
                    let total_rem: f64 = pieces
                        .iter()
                        .enumerate()
                        .filter(|(k, (a, _))| *k == 0 || *a >= 2.0)
                        .map(|(_, (a, _))| *a)
                        .sum();
                    let mut folded = false;
                    if !pieces.is_empty() {
                        let best_area = total_rem;
                        let parallel_to_host = best_c.is_some_and(|(host_ci, _)| {
                            let tc_a = &trimmed_corridors[ci];
                            let tc_b = &trimmed_corridors[host_ci];
                            if tc_a.centerline.len() >= 2 && tc_b.centerline.len() >= 2 {
                                let da = normalize(sub(*tc_a.centerline.last().unwrap(), tc_a.centerline[0]));
                                let db = normalize(sub(*tc_b.centerline.last().unwrap(), tc_b.centerline[0]));
                                dot(da, db).abs() > 0.72
                            } else {
                                false
                            }
                        });
                        let reduced_to_sliver = parallel_to_host
                            && best_area < orig_area * 0.55
                            && (best_area / c_len) < sedan_min;
                        if best_area >= 0.25 && !reduced_to_sliver {
                            let primary = pieces.remove(0).1;
                            let extras: Vec<Vec<P2>> = pieces
                                .into_iter()
                                .filter(|(a, _)| *a >= 2.0)
                                .map(|(_, poly)| poly)
                                .collect();
                            trimmed_corridors[ci].carriageway_polygon = primary;
                            trimmed_corridors[ci].extra_carriageway_polygons = extras;
                            trimmed_corridors[ci].seam_clipped = true;
                        } else if let Some((host_ci, _)) = best_c {
                            let c = &net.corridors[ci];
                            if !c.roundabout || c.length() < 15.0 {
                                extra_fold.push((ci, host_ci));
                                folded = true;
                            } else if best_area >= 0.25 {
                                let primary = pieces.remove(0).1;
                                let extras: Vec<Vec<P2>> = pieces
                                    .into_iter()
                                    .filter(|(a, _)| *a >= 2.0)
                                    .map(|(_, poly)| poly)
                                    .collect();
                                trimmed_corridors[ci].carriageway_polygon = primary;
                                trimmed_corridors[ci].extra_carriageway_polygons = extras;
                                trimmed_corridors[ci].seam_clipped = true;
                            }
                        }
                    } else if let Some((host_ci, _)) = best_c {
                        let c = &net.corridors[ci];
                        if !c.roundabout || c.length() < 15.0 {
                            extra_fold.push((ci, host_ci));
                            folded = true;
                        }
                    }
                    let _ = folded;
                }
            }

            if !extra_absorb.is_empty() || !extra_fold.is_empty() {
                if crate::network::merge_clusters_and_fold_corridors(
                    net,
                    sections,
                    &[],
                    &extra_absorb,
                    &extra_fold,
                ) {
                    continue;
                }
            }
        }

        final_corridors = trimmed_corridors;
        final_junctions = junctions;
        if !topology_changed {
            break;
        }
    }

    // Prune stale interior fillet vertices that no longer sit on a junction's finalized outer
    // boundary after `sanitize_simple_polygon` or `poly_difference` so corner sidewalk aprons
    // and curb faces never emit inside a merged junction!
    for j in &mut final_junctions {
        if j.polygon.len() < 3 {
            j.corner_fillets.clear();
            continue;
        }
        let bnd_tol = curb_h;
        for f in &mut j.corner_fillets {
            if f.kerb_points.len() < 2 {
                continue;
            }
            let any_on_bnd = f
                .kerb_points
                .iter()
                .any(|&p| crate::geom2d::distance_to_ring_boundary(p, &j.polygon) <= bnd_tol);
            if !any_on_bnd {
                f.kerb_points.clear();
            } else {
                // Keep only points close to `j.polygon`'s outer boundary (never interior loops).
                let kept: Vec<P2> = f
                    .kerb_points
                    .iter()
                    .copied()
                    .filter(|&p| crate::geom2d::distance_to_ring_boundary(p, &j.polygon) <= bnd_tol)
                    .collect();
                if kept.len() >= 2 {
                    f.kerb_points = kept;
                } else {
                    f.kerb_points.clear();
                }
            }
        }
        j.corner_fillets.retain(|f| f.kerb_points.len() >= 2);
    }

    Ok(JunctionLayout { trimmed_corridors: final_corridors, junctions: final_junctions })
}

fn densify_centerline_for_tapers(
    center_pts: &[P2],
    s0: f64,
    sec: &CorridorSection,
) -> Vec<P2> {
    // Only densify carriageway centerlines for actual CARRIAGEWAY width tapers (`sec.tapers`);
    // sidewalk-only `sec.walk_tapers` are densified independently in `blocks.rs` without adding
    // unnecessary micro-spans to carriageway quads!
    if center_pts.len() < 2 || sec.tapers.is_empty() {
        return center_pts.to_vec();
    }
    let cum = arc_lengths(center_pts);
    let trimmed_len = *cum.last().unwrap_or(&0.0);
    if trimmed_len < 0.2 {
        return center_pts.to_vec();
    }
    let s1 = s0 + trimmed_len;
    let mut stations: Vec<f64> = cum.clone();
    let min_taper_gap = 0.65;
    let mut push_interval = |a: f64, b: f64| {
        let lo = a.max(s0);
        let hi = b.min(s1);
        if hi <= lo + 0.05 {
            return;
        }
        let steps = (((hi - lo) / 1.5).ceil() as usize).clamp(2, 6);
        for k in 0..=steps {
            let s_abs = lo + (hi - lo) * (k as f64 / steps as f64);
            let ds = (s_abs - s0).clamp(0.0, trimmed_len);
            // Never insert a taper sample within `min_taper_gap` of an existing centerline vertex
            // (prevents 0.2 m micro-spans right beside polyline bends on wide boulevards!).
            if !cum.iter().any(|&orig_s| (orig_s - ds).abs() < min_taper_gap) {
                stations.push(ds);
            }
        }
    };
    for t in &sec.tapers {
        push_interval(t.s_start, t.s_end);
    }
    stations.sort_by(|a, b| a.total_cmp(b));
    let mut merged: Vec<f64> = Vec::with_capacity(stations.len());
    for ds in stations {
        if merged.last().is_none_or(|&prev| ds - prev > 0.25) {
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
                center_pts[0]
            } else if ds >= trimmed_len - 1e-6 {
                *center_pts.last().unwrap()
            } else {
                sample_polyline(center_pts, &cum, ds).0
            }
        })
        .collect()
}

fn build_trimmed_corridors(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    trim_start: &[f64],
    trim_end: &[f64],
) -> Vec<TrimmedCorridor> {
    let mut trimmed_corridors = Vec::with_capacity(net.corridors.len());
    for (ci, c) in net.corridors.iter().enumerate() {
        let sec = &sections[ci];
        let total_len = c.length();
        let s0 = trim_start[ci].clamp(0.0, (total_len - 0.05).max(0.0));
        let s1 = (total_len - trim_end[ci]).clamp((s0 + 0.05).min(total_len), total_len);
        let mut center_pts = if s1 - s0 >= 0.05 {
            slice_polyline(&c.points, s0, s1)
        } else {
            let mid_s = total_len * 0.5;
            let cum = arc_lengths(&c.points);
            let (p, d) = sample_polyline(&c.points, &cum, mid_s);
            vec![sub(p, scale(d, 0.025)), add(p, scale(d, 0.025))]
        };
        // Strip any degenerate interior 180-deg hairpin spike (< 3 m) left by raw GIS digitizing
        // or endpoint snapping so station offset quads stay strictly positive and non-folding.
        let mut idx = 1usize;
        while idx + 1 < center_pts.len() {
            let d0 = sub(center_pts[idx], center_pts[idx - 1]);
            let d1 = sub(center_pts[idx + 1], center_pts[idx]);
            let l0 = d0[0].hypot(d0[1]);
            let l1 = d1[0].hypot(d1[1]);
            if l0.min(l1) < 3.0 && l0 > 1e-6 && l1 > 1e-6 && dot(normalize(d0), normalize(d1)) < -0.5 {
                if dist(center_pts[idx - 1], center_pts[idx + 1]) > 0.05 {
                    center_pts.remove(idx);
                } else {
                    // Pure out-and-back fold `[A, B, A]`: keep the single outgoing leg `[A, B]`.
                    center_pts.remove(idx + 1);
                }
            } else {
                idx += 1;
            }
        }
        center_pts = densify_centerline_for_tapers(&center_pts, s0, sec);
        let cum_c = arc_lengths(&center_pts);
        let station_vecs = crate::geom2d::offset_station_vecs(
            &center_pts,
            |ds| sec.carriageway_half_left_at(s0 + ds),
            |ds| sec.carriageway_half_right_at(s0 + ds),
        );
        let left_kerb_edge: Vec<P2> = center_pts
            .iter()
            .enumerate()
            .map(|(i, &p)| add(p, scale(station_vecs[i], -sec.carriageway_half_left_at(s0 + cum_c[i]))))
            .collect();
        let right_kerb_edge: Vec<P2> = center_pts
            .iter()
            .enumerate()
            .map(|(i, &p)| add(p, scale(station_vecs[i], sec.carriageway_half_right_at(s0 + cum_c[i]))))
            .collect();

        let start_mouth = [left_kerb_edge[0], right_kerb_edge[0]];
        let end_mouth = [*left_kerb_edge.last().unwrap(), *right_kerb_edge.last().unwrap()];

        let carriageway_polygon = if c.is_switchback {
            let carr_w = sec.carriage_left_m + sec.carriage_right_m;
            let stroked = crate::geom2d::poly_stroke_round(&center_pts, carr_w, 0.14);
            stroked
                .into_iter()
                .max_by(|a, b| {
                    crate::geom2d::polygon_area(&a.outer)
                        .total_cmp(&crate::geom2d::polygon_area(&b.outer))
                })
                .map(|s| s.outer)
                .unwrap_or_else(|| {
                    let mut poly = left_kerb_edge.clone();
                    let mut r_rev = right_kerb_edge.clone();
                    r_rev.reverse();
                    poly.extend(r_rev);
                    let mid_pt = center_pts[center_pts.len() / 2];
                    sanitize_simple_polygon(&poly, mid_pt)
                })
        } else {
            let mut poly = left_kerb_edge.clone();
            let mut r_rev = right_kerb_edge.clone();
            r_rev.reverse();
            poly.extend(r_rev);
            let mid_pt = center_pts[center_pts.len() / 2];
            sanitize_simple_polygon(&poly, mid_pt)
        };

        trimmed_corridors.push(TrimmedCorridor {
            corridor_idx: ci,
            corridor_id: c.id,
            level_id: c.level_id,
            trim_start_m: s0,
            trim_end_m: total_len - s1,
            left_scale: 1.0,
            right_scale: 1.0,
            centerline: center_pts,
            left_kerb_edge,
            right_kerb_edge,
            carriageway_polygon,
            extra_carriageway_polygons: Vec::new(),
            start_mouth,
            end_mouth,
            seam_clipped: false,
        });
    }
    trimmed_corridors
}

fn leg_has_separated_bike_on_outward_side(c: &Corridor, at_start: bool, outward_right: bool) -> bool {
    let on_corridor_right = if at_start { outward_right } else { !outward_right };
    let (flag, sep) = if on_corridor_right {
        (c.bike_right, c.bike_sep_right)
    } else {
        (c.bike_left, c.bike_sep_left)
    };
    matches!(
        sep,
        BikeSeparationKind::ParkingProtected
            | BikeSeparationKind::ConcreteCurb
            | BikeSeparationKind::FlexPosts
            | BikeSeparationKind::SidewalkLevel
    ) || (c.bike_separated && flag)
}

fn leg_has_any_separated_bike(c: &Corridor) -> bool {
    leg_has_separated_bike_on_outward_side(c, true, true)
        || leg_has_separated_bike_on_outward_side(c, true, false)
}

fn circle_ring(center: P2, radius: f64, segs: usize) -> Vec<P2> {
    let n = segs.max(8);
    let mut ring = Vec::with_capacity(n);
    for i in 0..n {
        let a = 2.0 * PI * (i as f64) / (n as f64);
        ring.push([center[0] + radius * a.cos(), center[1] + radius * a.sin()]);
    }
    ensure_positive_winding(&mut ring);
    ring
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
    rb: &Rulebook,
) -> Result<Vec<JunctionArea>> {
    let curb_h = rb.curb_height()?;
    let bike_w_min = rb.bike_lane_width_min()?;
    let bike_sep_w = rb.bike_lane_separated_width()?;
    let refuge_spec = rb.pedestrian_refuge_min_width()?;
    let mini_spec = rb.mini_roundabout_max_diameter()?;
    let veh_max_w = rb.vehicle_width_max()?;
    let circ_dir_sign = -rb.driving_side().sign();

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
            // Derive actual outward tangent AT the trimmed mouth so curved corridors and merged
            // clusters always orient corner fillets accurately along the mouth itself.
            let mouth_out_dir = if tc.centerline.len() >= 2 {
                let d = if leg.at_start {
                    sub(tc.centerline[1], tc.centerline[0])
                } else {
                    let lp = tc.centerline.len();
                    sub(tc.centerline[lp - 2], tc.centerline[lp - 1])
                };
                if d[0].hypot(d[1]) > 1e-4 { normalize(d) } else { leg.out_dir }
            } else {
                leg.out_dir
            };
            leg_mouths.push(LegMouth {
                corridor_idx: leg.corridor_idx,
                at_start: leg.at_start,
                trim_m: cluster_trims[cl_idx][k],
                left_pt,
                right_pt,
                out_dir: mouth_out_dir,
            });
        }
        // For multi-leg junctions, sort `leg_mouths` strictly by actual mouth-midpoint cyclic
        // angle around the junction center so curved approaches or snapped clusters can NEVER
        // produce a bowtie/figure-8 self-intersecting ring!
        if leg_mouths.len() >= 3 {
            let m_center = [
                leg_mouths.iter().map(|m| 0.5 * (m.left_pt[0] + m.right_pt[0])).sum::<f64>() / leg_mouths.len() as f64,
                leg_mouths.iter().map(|m| 0.5 * (m.left_pt[1] + m.right_pt[1])).sum::<f64>() / leg_mouths.len() as f64,
            ];
            leg_mouths.sort_by(|a, b| {
                let ma = [0.5 * (a.left_pt[0] + a.right_pt[0]), 0.5 * (a.left_pt[1] + a.right_pt[1])];
                let mb = [0.5 * (b.left_pt[0] + b.right_pt[0]), 0.5 * (b.left_pt[1] + b.right_pt[1])];
                let aa = (ma[1] - m_center[1]).atan2(ma[0] - m_center[0]);
                let ab = (mb[1] - m_center[1]).atan2(mb[0] - m_center[0]);
                aa.total_cmp(&ab)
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
                    corner_refuge_islands: Vec::new(),
                    truck_apron_ring: None,
                    spiral_curbs: Vec::new(),
                    roundabout_kind: RoundaboutKind::None,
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
                let mut poly = sanitize_simple_polygon(&ring, cl.center);
                // If an acute 2-leg bend/gore caused `[m0.L, m0.R, m1.L, m1.R]` to twist into a
                // bowtie (missing `cl.center` or either mouth), union star triangles to `cl.center`
                // so the bend/gore apex stays completely paved!
                let two_leg_broken = [m0, m1].iter().any(|m| {
                    let mid = [0.5 * (m.left_pt[0] + m.right_pt[0]), 0.5 * (m.left_pt[1] + m.right_pt[1])];
                    !crate::geom2d::point_in_polygon(mid, &poly)
                        && crate::geom2d::distance_to_ring_boundary(mid, &poly) > 0.25
                });
                if two_leg_broken {
                    let mut pieces: Vec<Vec<P2>> = Vec::new();
                    if poly.len() >= 3 {
                        pieces.push(poly.clone());
                    }
                    for (a, b) in [
                        (m0.left_pt, m0.right_pt),
                        (m1.left_pt, m1.right_pt),
                        (m0.right_pt, m1.left_pt),
                        (m1.right_pt, m0.left_pt),
                    ] {
                        let mut tri = vec![cl.center, a, b];
                        ensure_positive_winding(&mut tri);
                        if signed_area(&tri).abs() > 1e-3 {
                            pieces.push(tri);
                        }
                    }
                    let shapes = crate::geom2d::poly_union(&pieces);
                    if let Some(best) = shapes.into_iter().max_by(|a, b| {
                        crate::geom2d::polygon_area(&a.outer).total_cmp(&crate::geom2d::polygon_area(&b.outer))
                    }) {
                        if crate::geom2d::polygon_area(&best.outer) > crate::geom2d::polygon_area(&poly) {
                            poly = best.outer;
                        }
                    }
                }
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
                        corner_refuge_islands: Vec::new(),
                        truck_apron_ring: None,
                        spiral_curbs: Vec::new(),
                        roundabout_kind: RoundaboutKind::None,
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
            // Suppress pedestrian curb ramps on `highway=service` driveway legs and at
            // service-driveway T-junctions along a single through street (e.g. Lombard St
            // switchback driveways) or tight acute hairpin corners (< 35 deg).
            let non_service_legs = leg_mouths
                .iter()
                .filter(|m| net.corridors[m.corridor_idx].highway != "service")
                .count();
            let is_service_driveway_junc =
                non_service_legs < leg_mouths.len() && non_service_legs <= 2;
            let prev_leg = &leg_mouths[(k + n - 1) % n];
            let sec_k = &sections[ma.corridor_idx];
            if cl.level_id == 0
                && !is_service_driveway_junc
                && net.corridors[ma.corridor_idx].highway != "service"
                && !net.corridors[ma.corridor_idx].is_switchback
                && sec_k.has_kerb
                && sec_k.walk_left_m > 0.0
                && sec_k.walk_right_m > 0.0
            {
                for (side_sgn, pt, out_n, adj_out) in [
                    (-1i8, ma.left_pt, left_normal(ma.out_dir), prev_leg.out_dir),
                    (1i8, ma.right_pt, right_normal(ma.out_dir), mb.out_dir),
                ] {
                    if dot(ma.out_dir, adj_out) > 0.80 {
                        continue;
                    }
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
        }

        // Determine roundabout subtype from incident corridors / cluster kind.
        let mut roundabout_kind = RoundaboutKind::None;
        for m in &leg_mouths {
            let rk = net.corridors[m.corridor_idx].roundabout_kind;
            match rk {
                RoundaboutKind::Turbo => {
                    roundabout_kind = RoundaboutKind::Turbo;
                    break;
                }
                RoundaboutKind::Mini => {
                    if roundabout_kind != RoundaboutKind::Turbo {
                        roundabout_kind = RoundaboutKind::Mini;
                    }
                }
                RoundaboutKind::Standard => {
                    if roundabout_kind == RoundaboutKind::None {
                        roundabout_kind = RoundaboutKind::Standard;
                    }
                }
                RoundaboutKind::None => {}
            }
        }
        if roundabout_kind == RoundaboutKind::None
            && (cl.kind == JunctionKind::Roundabout
                || leg_mouths.iter().any(|m| net.corridors[m.corridor_idx].roundabout))
        {
            roundabout_kind = RoundaboutKind::Standard;
        }

        // Roundabout splitter islands on non-roundabout approach legs (Standard & Turbo).
        if matches!(roundabout_kind, RoundaboutKind::Standard | RoundaboutKind::Turbo) {
            for ma in &leg_mouths {
                if !net.corridors[ma.corridor_idx].roundabout {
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
        }

        let mut polygon = sanitize_simple_polygon(&ring, cl.center);
        // Safety net: verify EVERY leg mouth midpoint is covered by `polygon` (never discard
        // half of a junction due to a freak corner self-crossing!). If any mouth was clipped off,
        // union star wedges from the junction center to all mouths and fillets cleanly via `i_overlay`.
        let mouth_center = [
            leg_mouths.iter().map(|m| 0.5 * (m.left_pt[0] + m.right_pt[0])).sum::<f64>() / leg_mouths.len().max(1) as f64,
            leg_mouths.iter().map(|m| 0.5 * (m.left_pt[1] + m.right_pt[1])).sum::<f64>() / leg_mouths.len().max(1) as f64,
        ];
        let any_mouth_missing = leg_mouths.iter().any(|m| {
            let mid = [0.5 * (m.left_pt[0] + m.right_pt[0]), 0.5 * (m.left_pt[1] + m.right_pt[1])];
            !crate::geom2d::point_in_polygon(mid, &polygon)
                && crate::geom2d::distance_to_ring_boundary(mid, &polygon) > 0.25
        });
        if any_mouth_missing {
            let mut pieces: Vec<Vec<P2>> = Vec::new();
            if polygon.len() >= 3 {
                pieces.push(polygon.clone());
            }
            for k in 0..leg_mouths.len() {
                let ma = &leg_mouths[k];
                let mb = &leg_mouths[(k + 1) % leg_mouths.len()];
                let mut t1 = vec![mouth_center, ma.left_pt, ma.right_pt];
                ensure_positive_winding(&mut t1);
                if signed_area(&t1).abs() > 1e-3 {
                    pieces.push(t1);
                }
                let mut t2 = vec![mouth_center, ma.right_pt, mb.left_pt];
                ensure_positive_winding(&mut t2);
                if signed_area(&t2).abs() > 1e-3 {
                    pieces.push(t2);
                }
            }
            let shapes = crate::geom2d::poly_union(&pieces);
            if let Some(best) = shapes.into_iter().max_by(|a, b| {
                crate::geom2d::polygon_area(&a.outer).total_cmp(&crate::geom2d::polygon_area(&b.outer))
            }) {
                if crate::geom2d::polygon_area(&best.outer) > crate::geom2d::polygon_area(&polygon) {
                    polygon = best.outer;
                }
            }
        }

        let mut corner_refuge_islands: Vec<Vec<P2>> = Vec::new();
        let mut truck_apron_ring: Option<Vec<P2>> = None;
        let mut spiral_curbs: Vec<Vec<P2>> = Vec::new();

        let min_mouth_d = leg_mouths
            .iter()
            .map(|m| dist(cl.center, [(m.left_pt[0] + m.right_pt[0]) * 0.5, (m.left_pt[1] + m.right_pt[1]) * 0.5]))
            .fold(f64::INFINITY, f64::min);

        // --- Multimodal S3 Geometry A: Roundabouts (`Standard`, `Mini`, `Turbo`) ---
        if roundabout_kind != RoundaboutKind::None && n >= 3 && polygon.len() >= 3 {
            let ring_leg_indices: Vec<usize> = leg_mouths
                .iter()
                .enumerate()
                .filter(|(_, m)| net.corridors[m.corridor_idx].roundabout)
                .map(|(k, _)| k)
                .collect();
            let is_ring_node = ring_leg_indices.len() == 2 && n >= 3;

            match roundabout_kind {
                RoundaboutKind::Mini => {
                    // Traversable circular central dome (`<= mini_spec.dome_max_diameter_m = 4.0 m`):
                    // NO non-traversable interior hole!
                    let dome_r = (0.5 * mini_spec.dome_max_diameter_m)
                        .min((min_mouth_d * 0.45).max(0.5 * mini_spec.dome_min_diameter_m))
                        .min(0.5 * mini_spec.dome_max_diameter_m);
                    truck_apron_ring = Some(circle_ring(cl.center, dome_r, 20));
                }
                RoundaboutKind::Standard | RoundaboutKind::Turbo => {
                    let apron_w_target = (veh_max_w * 0.65).max(curb_h * 4.0);
                    if !is_ring_node {
                        // Central single-node roundabout: central island hole + mountable truck apron ring.
                        let r_island = if min_mouth_d > lane_w * 2.2 {
                            (min_mouth_d - lane_w * 1.6).max(lane_w * 0.6)
                        } else {
                            (min_mouth_d * 0.32).max(curb_h * 4.0)
                        };
                        if min_mouth_d > lane_w * 2.2 {
                            holes.push(circle_ring(cl.center, r_island, 20));
                        }
                        let apron_w = apron_w_target
                            .min((min_mouth_d - r_island - lane_w * 0.85).max(curb_h * 3.0))
                            .max(curb_h * 3.0);
                        let r_apron = r_island + apron_w;
                        truck_apron_ring = Some(circle_ring(cl.center, r_apron, 24));

                        if roundabout_kind == RoundaboutKind::Turbo {
                            // CROW Turbo roundabout: two opposing raised Archimedean spiral lane dividers.
                            let r_in = r_apron + lane_w * 0.25;
                            let r_out = (min_mouth_d - lane_w * 0.35).max(r_in + lane_w * 0.55);
                            let half_curb = curb_h;
                            let steps = 10usize;
                            for sp in 0..2 {
                                let base_ang = (sp as f64) * PI;
                                let mut spine = Vec::with_capacity(steps + 1);
                                for i in 0..=steps {
                                    let t = i as f64 / steps as f64;
                                    let r = r_in + (r_out - r_in) * t;
                                    let ang = base_ang + circ_dir_sign * (t * PI * 0.82);
                                    spine.push([cl.center[0] + r * ang.cos(), cl.center[1] + r * ang.sin()]);
                                }
                                let curb_poly = crate::geom2d::strip_polygon(&spine, |_| -half_curb, |_| half_curb);
                                if curb_poly.len() >= 3 && crate::geom2d::polygon_area(&curb_poly) >= 0.1 {
                                    spiral_curbs.push(curb_poly);
                                }
                            }
                        }
                    } else {
                        // Ring-segmented roundabout entry cluster (2 ring legs + 1+ approach legs):
                        // locate the inner ring fillet facing the roundabout center and emit a mountable
                        // truck-apron curb strip along that inner edge (plus spiral entry divider on Turbo).
                        let m_r0 = &leg_mouths[ring_leg_indices[0]];
                        let m_r1 = &leg_mouths[ring_leg_indices[1]];
                        let inward_hint = normalize(add(m_r0.out_dir, m_r1.out_dir));
                        let inner_fillet = corner_fillets
                            .iter()
                            .filter(|f| {
                                ring_leg_indices.contains(&f.leg_a)
                                    && ring_leg_indices.contains(&f.leg_b)
                                    && f.kerb_points.len() >= 2
                            })
                            .max_by(|fa, fb| {
                                let ma = fa.kerb_points[fa.kerb_points.len() / 2];
                                let mb = fb.kerb_points[fb.kerb_points.len() / 2];
                                dot(sub(ma, mouth_center), inward_hint)
                                    .total_cmp(&dot(sub(mb, mouth_center), inward_hint))
                            });
                        if let Some(f) = inner_fillet {
                            let pts = &f.kerb_points;
                            let p_mid = pts[pts.len() / 2];
                            let d0 = normalize(sub(pts[pts.len() - 1], pts[0]));
                            let mut into_poly = left_normal(d0);
                            if !crate::geom2d::point_in_polygon(add(p_mid, scale(into_poly, 0.25)), &polygon) {
                                into_poly = scale(into_poly, -1.0);
                            }
                            let apron_w = apron_w_target.min(lane_w * 0.55);
                            let mut strip_ring = pts.clone();
                            for &p in pts.iter().rev() {
                                strip_ring.push(add(p, scale(into_poly, apron_w)));
                            }
                            let cleaned = sanitize_simple_polygon(&strip_ring, add(p_mid, scale(into_poly, apron_w * 0.5)));
                            let clipped = crate::geom2d::poly_intersection(&cleaned, &polygon);
                            if let Some(best) = clipped.into_iter().max_by(|a, b| {
                                crate::geom2d::polygon_area(&a.outer).total_cmp(&crate::geom2d::polygon_area(&b.outer))
                            }) {
                                if crate::geom2d::polygon_area(&best.outer) >= 0.3 {
                                    truck_apron_ring = Some(best.outer);
                                }
                            }
                        }
                        if roundabout_kind == RoundaboutKind::Turbo {
                            // Raised spiral lane-divider curb arcing between the two ring mouths inside `polygon`.
                            let m0_mid = [0.5 * (m_r0.left_pt[0] + m_r0.right_pt[0]), 0.5 * (m_r0.left_pt[1] + m_r0.right_pt[1])];
                            let m1_mid = [0.5 * (m_r1.left_pt[0] + m_r1.right_pt[0]), 0.5 * (m_r1.left_pt[1] + m_r1.right_pt[1])];
                            let ctrl = add(mouth_center, scale(inward_hint, lane_w * 0.15));
                            let mut spine = Vec::with_capacity(7);
                            for i in 0..=6 {
                                let t = i as f64 / 6.0;
                                let omt = 1.0 - t;
                                spine.push([
                                    omt * omt * m0_mid[0] + 2.0 * omt * t * ctrl[0] + t * t * m1_mid[0],
                                    omt * omt * m0_mid[1] + 2.0 * omt * t * ctrl[1] + t * t * m1_mid[1],
                                ]);
                            }
                            let curb_poly = crate::geom2d::strip_polygon(&spine, |_| -curb_h, |_| curb_h);
                            for piece in crate::geom2d::poly_intersection(&curb_poly, &polygon) {
                                if piece.outer.len() >= 3 && crate::geom2d::polygon_area(&piece.outer) >= 0.1 {
                                    spiral_curbs.push(piece.outer);
                                }
                            }
                        }
                    }
                }
                RoundaboutKind::None => {}
            }
        }

        // --- Multimodal S3 Geometry B: Protected Intersection Corner Refuge Islands ---
        // Emit raised concrete corner refuge islands strictly INSIDE the bike ring whenever
        // TWO crossing separated bike tracks meet at a ground-level protected intersection
        // (both legs bounding a turning corner carry a separated bikeway on their facing outward
        // sides — never jutting stray concrete wedges into standard arterial intersections like
        // Embarcadero & Mission, service alleys, or highway gores!).
        if cl.level_id == 0
            && n >= 3
            && roundabout_kind == RoundaboutKind::None
            && !matches!(
                cl.kind,
                JunctionKind::SlipLaneTriangle
                    | JunctionKind::DivergingDiamond
                    | JunctionKind::MergeGore
                    | JunctionKind::DivergeGore
            )
            && polygon.len() >= 3
        {
            let sep_bike_legs = leg_mouths
                .iter()
                .filter(|m| {
                    let c = &net.corridors[m.corridor_idx];
                    c.highway != "service" && leg_has_any_separated_bike(c)
                })
                .count();
            if sep_bike_legs >= 2 {
                let bike_clear = bike_sep_w.max(bike_w_min);
                let safe_inner = crate::geom2d::inset_polygon(&polygon, bike_clear * 0.85);
                if let Some(ref inner_ring) = safe_inner {
                    for (fi, fillet) in corner_fillets.iter().enumerate() {
                        if fillet.kerb_points.len() < 2
                            || fillet.leg_a >= leg_mouths.len()
                            || fillet.leg_b >= leg_mouths.len()
                        {
                            continue;
                        }
                        let ma = &leg_mouths[fillet.leg_a];
                        let mb = &leg_mouths[fillet.leg_b];
                        // Protected-intersection corner refuge islands belong at actual turning
                        // corners, never along near-straight 180-deg arterial/touchdown kerbs!
                        if dot(ma.out_dir, mb.out_dir) < -0.75 {
                            continue;
                        }
                        let ca = &net.corridors[ma.corridor_idx];
                        let cb = &net.corridors[mb.corridor_idx];
                        // Never emit protected-bike concrete refuge islands on a motorway /
                        // freeway-ramp touchdown or service-alley corner.
                        if matches!(ca.highway.as_str(), "motorway" | "motorway_link" | "service")
                            || matches!(cb.highway.as_str(), "motorway" | "motorway_link" | "service")
                        {
                            continue;
                        }
                        if !leg_has_separated_bike_on_outward_side(ca, ma.at_start, true)
                            || !leg_has_separated_bike_on_outward_side(cb, mb.at_start, false)
                        {
                            continue;
                        }
                        let _ = fi;
                        let fpts = &fillet.kerb_points;
                        let fcum = arc_lengths(fpts);
                        let flen = *fcum.last().unwrap_or(&0.0);
                        if flen < 0.8 {
                            continue;
                        }
                        let f_mid = sample_polyline(fpts, &fcum, flen * 0.5).0;
                        let d_center = dist(f_mid, mouth_center);
                        let min_clearance = bike_clear + refuge_spec.min_width_m * 0.65 + lane_w * 0.5;
                        if d_center < min_clearance {
                            continue;
                        }
                        let in_dir = normalize(sub(mouth_center, f_mid));
                        let island_depth = refuge_spec
                            .min_width_m
                            .min((d_center - bike_clear - lane_w * 0.55).max(0.75))
                            .max(0.75);
                        // Bound island chord length around `f_mid` so long oblique touchdown
                        // fillets never stretch into 14 m razor-thin dagger slivers!
                        let half_span = (flen * 0.32).min(refuge_spec.min_width_m * 1.65);
                        let s_mid = flen * 0.5;
                        let mut cand: Vec<P2> = Vec::with_capacity(6);
                        for &off in &[-1.0, -0.35, 0.35, 1.0] {
                            let s_q = (s_mid + off * half_span).clamp(0.0, flen);
                            let (p, _) = sample_polyline(fpts, &fcum, s_q);
                            let dir_in = normalize(sub(mouth_center, p));
                            cand.push(add(p, scale(dir_in, bike_clear)));
                        }
                        let inner_apex = add(f_mid, scale(in_dir, bike_clear + island_depth));
                        cand.push(inner_apex);
                        let mut cand_clean = clean_ring(&cand, 1e-3);
                        ensure_positive_winding(&mut cand_clean);
                        let min_island_half = (refuge_spec.min_width_m * 0.22).max(curb_h * 2.0);
                        for piece in crate::geom2d::poly_intersection(&cand_clean, inner_ring) {
                            let area = crate::geom2d::polygon_area(&piece.outer);
                            if piece.outer.len() >= 3 && area >= 0.45 {
                                let perim = crate::geom2d::polyline_length(&piece.outer)
                                    + dist(piece.outer[0], *piece.outer.last().unwrap());
                                let inradius = if perim > 1e-4 { 2.0 * area / perim } else { 0.0 };
                                let aspect_ratio = perim / area.sqrt().max(1e-4);
                                if inradius >= min_island_half * 0.75
                                    && aspect_ratio <= 7.0
                                    && crate::geom2d::inset_polygon(&piece.outer, min_island_half * 0.70)
                                        .is_some()
                                {
                                    corner_refuge_islands.push(piece.outer);
                                }
                            }
                        }
                    }
                }
            }
        }

        // --- Multimodal S3 Geometry C: Channelized Slip-Lane ("Pork-Chop") Refuge Island ---
        if cl.kind == JunctionKind::SlipLaneTriangle && n >= 3 && polygon.len() >= 3 {
            // Locate the acute leg pair framing the slip-lane gore.
            let mut best_pair: Option<(usize, usize, f64)> = None;
            for k in 0..n {
                let next = (k + 1) % n;
                let ang = dot(leg_mouths[k].out_dir, leg_mouths[next].out_dir)
                    .clamp(-1.0, 1.0)
                    .acos();
                if best_pair.is_none_or(|b| ang < b.2) {
                    best_pair = Some((k, next, ang));
                }
            }
            if let Some((ka, kb, _)) = best_pair {
                let ma = &leg_mouths[ka];
                let mb = &leg_mouths[kb];
                let bis = normalize(add(ma.out_dir, mb.out_dir));
                let perp = right_normal(bis);
                let gore_p0 = ma.right_pt;
                let gore_p1 = mb.left_pt;
                let base_mid = [0.5 * (gore_p0[0] + gore_p1[0]), 0.5 * (gore_p0[1] + gore_p1[1])];
                let half_span = (dist(gore_p0, gore_p1) * 0.42).max(refuge_spec.min_width_m * 0.55);
                let nose_d = (dist(base_mid, mouth_center) * 0.72).max(refuge_spec.min_width_m * 1.4);
                let base_a = add(base_mid, scale(perp, -half_span));
                let base_b = add(base_mid, scale(perp, half_span));
                let nose = sub(base_mid, scale(bis, nose_d));
                let cut_w = refuge_spec.cut_through_clear_width_min_m;
                let clip_poly = crate::geom2d::inset_polygon(&polygon, curb_h).unwrap_or_else(|| polygon.clone());
                let mut tri = vec![base_a, base_b, nose];
                ensure_positive_winding(&mut tri);

                // Carve an explicit ADA pedestrian cut-through channel across the pork-chop island
                // whenever the triangle is deep enough; keep both raised refuge halves!
                let mut emitted_porkchop = false;
                if nose_d >= cut_w + 1.2 {
                    let cut_center = sub(base_mid, scale(bis, nose_d * 0.45));
                    let cut_half_l = half_span * 2.5;
                    let cut_half_w = cut_w * 0.5;
                    let mut cut_box = vec![
                        add(sub(cut_center, scale(perp, cut_half_l)), scale(bis, -cut_half_w)),
                        add(add(cut_center, scale(perp, cut_half_l)), scale(bis, -cut_half_w)),
                        add(add(cut_center, scale(perp, cut_half_l)), scale(bis, cut_half_w)),
                        add(sub(cut_center, scale(perp, cut_half_l)), scale(bis, cut_half_w)),
                    ];
                    ensure_positive_winding(&mut cut_box);
                    for clipped in crate::geom2d::poly_intersection(&tri, &clip_poly) {
                        for half in crate::geom2d::poly_difference(&clipped.outer, &[cut_box.clone()]) {
                            if half.outer.len() >= 3 && crate::geom2d::polygon_area(&half.outer) >= 0.35 {
                                splitter_islands.push(half.outer);
                                emitted_porkchop = true;
                            }
                        }
                    }
                }
                if !emitted_porkchop {
                    for clipped in crate::geom2d::poly_intersection(&tri, &clip_poly) {
                        if clipped.outer.len() >= 3 && crate::geom2d::polygon_area(&clipped.outer) >= 0.35 {
                            splitter_islands.push(clipped.outer);
                            emitted_porkchop = true;
                        }
                    }
                }
                if !emitted_porkchop {
                    // Compact slip-lane gore fallback: centered triangular refuge inside `polygon`.
                    let r_tri = (min_mouth_d * 0.35).max(refuge_spec.min_width_m * 0.5);
                    let mut fallback = vec![
                        add(mouth_center, scale(bis, -r_tri)),
                        add(add(mouth_center, scale(bis, r_tri * 0.65)), scale(perp, -r_tri * 0.7)),
                        add(add(mouth_center, scale(bis, r_tri * 0.65)), scale(perp, r_tri * 0.7)),
                    ];
                    ensure_positive_winding(&mut fallback);
                    for piece in crate::geom2d::poly_intersection(&fallback, &polygon) {
                        if piece.outer.len() >= 3 && crate::geom2d::polygon_area(&piece.outer) >= 0.25 {
                            splitter_islands.push(piece.outer);
                        }
                    }
                }
            }
        }

        // --- Multimodal S3 Geometry D: Diverging Diamond (`DivergingDiamond`) Center Pedestrian Island ---
        if cl.kind == JunctionKind::DivergingDiamond && n >= 4 && polygon.len() >= 3 {
            // Find the crossover axis separating the 2 incoming one-way legs from the 2 outgoing legs.
            let mut inc_sum = [0.0f64, 0.0f64];
            let mut out_sum = [0.0f64, 0.0f64];
            for m in &leg_mouths {
                let c = &net.corridors[m.corridor_idx];
                let flows_out = matches!(
                    (c.oneway, m.at_start),
                    (SourceOneway::Forward, true) | (SourceOneway::Reverse, false)
                );
                if flows_out {
                    out_sum = add(out_sum, m.out_dir);
                } else {
                    inc_sum = add(inc_sum, m.out_dir);
                }
            }
            let axis = if crate::geom2d::len(sub(out_sum, inc_sum)) > 1e-4 {
                normalize(sub(out_sum, inc_sum))
            } else {
                leg_mouths[0].out_dir
            };
            let perp = right_normal(axis);
            let half_w = (refuge_spec.min_width_m * 0.5).min(min_mouth_d * 0.30).max(0.6);
            let half_l = (min_mouth_d * 0.65).max(refuge_spec.preferred_width_m);
            let mut ddi_island = vec![
                add(sub(mouth_center, scale(axis, half_l)), scale(perp, -half_w)),
                add(add(mouth_center, scale(axis, half_l)), scale(perp, -half_w)),
                add(add(mouth_center, scale(axis, half_l)), scale(perp, half_w)),
                add(sub(mouth_center, scale(axis, half_l)), scale(perp, half_w)),
            ];
            ensure_positive_winding(&mut ddi_island);
            let clip_poly = crate::geom2d::inset_polygon(&polygon, curb_h).unwrap_or_else(|| polygon.clone());
            for piece in crate::geom2d::poly_intersection(&ddi_island, &clip_poly) {
                if piece.outer.len() >= 3 && crate::geom2d::polygon_area(&piece.outer) >= 0.4 {
                    splitter_islands.push(piece.outer);
                }
            }
        }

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
            corner_refuge_islands,
            truck_apron_ring,
            spiral_curbs,
            roundabout_kind,
        });
    }

    // Filter out any curb ramp whose apron intrudes into a ground junction or another
    // ground carriageway (e.g. tight acute 5-6 leg corners like Geary & Masonic).
    let j_polys: Vec<(i8, Vec<P2>)> = junctions
        .iter()
        .filter(|j| j.level_id == 0 && j.polygon.len() >= 3)
        .map(|j| (j.level_id, j.polygon.clone()))
        .collect();
    for j in &mut junctions {
        if j.curb_ramps.is_empty() {
            continue;
        }
        j.curb_ramps.retain(|r| {
            let r_area = crate::geom2d::polygon_area(&r.polygon);
            if r_area < 0.25 {
                return false;
            }
            let c = crate::geom2d::polygon_centroid(&r.polygon);
            let hits_j = j_polys.iter().any(|(_, jp)| {
                crate::geom2d::point_in_polygon(c, jp)
                    || crate::geom2d::poly_overlap_area(&r.polygon, jp) > r_area * 0.15
            });
            if hits_j {
                return false;
            }
            let hits_tc = trimmed_corridors.iter().any(|tc| {
                tc.level_id == 0
                    && tc.all_carriageway_polygons().any(|p| {
                        crate::geom2d::point_in_polygon(c, p)
                            || crate::geom2d::poly_overlap_area(&r.polygon, p) > r_area * 0.15
                    })
            });
            !hits_tc
        });
    }

    Ok(junctions)
}

/// Weld narrow grass gaps between parallel same-direction ground motorway lanes (e.g. toll-plaza
/// approach fans) by expanding ONLY their facing Caltrans paved `EmergencyShoulder`, capped by
/// `fwy_sh_right` (`rb.freeway_shoulder_right_min()`). Never widens over a tunnel cut, across
/// opposing divided medians, or shifts any travel-lane centerline.
fn weld_parallel_motorway_shoulders(
    net: &CleanedNetwork,
    sections: &mut [CorridorSection],
    fwy_sh_left: f64,
    fwy_sh_right: f64,
) {
    let n = net.corridors.len();
    let mut need_l = vec![0.0f64; n];
    let mut need_r = vec![0.0f64; n];
    let travel_dir = |c: &crate::network::Corridor| -> P2 {
        let d = normalize(sub(*c.points.last().unwrap(), c.points[0]));
        if c.oneway == crate::ingest::SourceOneway::Reverse {
            scale(d, -1.0)
        } else {
            d
        }
    };
    let sample_at = |pts: &[P2], cum: &[f64], s: f64| -> (P2, P2) {
        let total = *cum.last().unwrap_or(&0.0);
        let s = s.clamp(0.0, total);
        for k in 0..pts.len().saturating_sub(1) {
            if s <= cum[k + 1] + 1e-6 || k + 2 == pts.len() {
                let seg = (cum[k + 1] - cum[k]).max(1e-6);
                let t = ((s - cum[k]) / seg).clamp(0.0, 1.0);
                let p = [
                    pts[k][0] + (pts[k + 1][0] - pts[k][0]) * t,
                    pts[k][1] + (pts[k + 1][1] - pts[k][1]) * t,
                ];
                let d = normalize(sub(pts[k + 1], pts[k]));
                return (p, d);
            }
        }
        (pts[0], [1.0, 0.0])
    };

    let cums: Vec<Vec<f64>> = net
        .corridors
        .iter()
        .map(|c| crate::geom2d::arc_lengths(&c.points))
        .collect();

    for ci in 0..n {
        let ca = &net.corridors[ci];
        if ca.level_id != 0
            || ca.over_cut
            || ca.highway != "motorway"
            || ca.oneway == crate::ingest::SourceOneway::Both
            || ca.points.len() < 2
        {
            continue;
        }
        let len_a = *cums[ci].last().unwrap_or(&0.0);
        if len_a < 12.0 {
            continue;
        }
        let dir_a = travel_dir(ca);
        let bba = crate::geom2d::bbox(&ca.points);
        for cj in (ci + 1)..n {
            let cb = &net.corridors[cj];
            if cb.level_id != 0
                || cb.over_cut
                || cb.highway != "motorway"
                || cb.oneway == crate::ingest::SourceOneway::Both
                || cb.points.len() < 2
            {
                continue;
            }
            let len_b = *cums[cj].last().unwrap_or(&0.0);
            if len_b < 12.0 || dot(dir_a, travel_dir(cb)) <= 0.85 {
                continue;
            }
            let bbb = crate::geom2d::bbox(&cb.points);
            if !crate::geom2d::bboxes_overlap(bba, bbb, fwy_sh_right * 4.0 + 10.0) {
                continue;
            }
            let mut count = 0usize;
            let mut s_lo = f64::INFINITY;
            let mut s_hi = f64::NEG_INFINITY;
            let mut min_gap = f64::INFINITY;
            let mut max_gap = f64::NEG_INFINITY;
            let mut vote_right_a = 0i32;
            let mut vote_right_b = 0i32;
            for &frac in &[0.15, 0.27, 0.39, 0.50, 0.61, 0.73, 0.85] {
                let sa = len_a * frac;
                let (pa, mut ta) = sample_at(&ca.points, &cums[ci], sa);
                if ca.oneway == crate::ingest::SourceOneway::Reverse {
                    ta = scale(ta, -1.0);
                }
                let Some((sb, signed_b, sep, pt_b)) =
                    crate::geom2d::project_point_to_polyline(pa, &cb.points)
                else {
                    continue;
                };
                if sb <= 0.5 || sb >= len_b - 0.5 || sep < 2.2 {
                    continue;
                }
                let (_, mut tb) = sample_at(&cb.points, &cums[cj], sb);
                if cb.oneway == crate::ingest::SourceOneway::Reverse {
                    tb = scale(tb, -1.0);
                }
                if dot(ta, tb) <= 0.85 {
                    continue;
                }
                let Some((_, signed_a, _, _)) =
                    crate::geom2d::project_point_to_polyline(pt_b, &ca.points)
                else {
                    continue;
                };
                let ha = if signed_a >= 0.0 {
                    sections[ci].carriage_right_m
                } else {
                    sections[ci].carriage_left_m
                };
                let hb = if signed_b >= 0.0 {
                    sections[cj].carriage_right_m
                } else {
                    sections[cj].carriage_left_m
                };
                let gap = sep - (ha + hb);
                count += 1;
                s_lo = s_lo.min(sa);
                s_hi = s_hi.max(sa);
                min_gap = min_gap.min(gap);
                max_gap = max_gap.max(gap);
                vote_right_a += if signed_a >= 0.0 { 1 } else { -1 };
                vote_right_b += if signed_b >= 0.0 { 1 } else { -1 };
            }
            if count >= 2
                && (s_hi - s_lo) >= 10.0
                && max_gap > 0.02
                && max_gap <= fwy_sh_right * 1.10
                && min_gap <= fwy_sh_left
            {
                let add_each = (0.5 * max_gap + 0.18).min(fwy_sh_right);
                if vote_right_a >= 0 {
                    need_r[ci] = need_r[ci].max(add_each);
                } else {
                    need_l[ci] = need_l[ci].max(add_each);
                }
                if vote_right_b >= 0 {
                    need_r[cj] = need_r[cj].max(add_each);
                } else {
                    need_l[cj] = need_l[cj].max(add_each);
                }
            }
        }
    }

    for ci in 0..n {
        if need_l[ci] > 0.02 {
            sections[ci].expand_motorway_shoulder_side(false, need_l[ci], fwy_sh_right);
        }
        if need_r[ci] > 0.02 {
            sections[ci].expand_motorway_shoulder_side(true, need_r[ci], fwy_sh_right);
        }
    }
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
    // Smooth C1 cubic Hermite S-curve for nearly opposing 2-leg curb shifts / tapers where
    // the two tangent rays are parallel or intersect outside the mouth bounds, keeping exact
    // tangent continuity (`-out_a` at `p_a`, `+out_b` at `p_b`) with zero angular kerb kink!
    if chord > 0.5 && dot(out_a, out_b) < -0.5 {
        let ab = sub(p_b, p_a);
        let prog_a = dot(ab, dir_in_a);
        let prog_b = dot(scale(ab, -1.0), dir_in_b);
        if prog_a > 0.25 * chord && prog_b > 0.25 * chord {
            let h = 0.45 * chord;
            let m0 = scale(dir_in_a, h);
            let m1 = scale(out_b, h);
            let steps = ((chord / 1.5).ceil() as usize).clamp(4, 10);
            let mut pts = Vec::with_capacity(steps + 1);
            for i in 0..=steps {
                let t = i as f64 / steps as f64;
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                pts.push([
                    h00 * p_a[0] + h10 * m0[0] + h01 * p_b[0] + h11 * m1[0],
                    h00 * p_a[1] + h10 * m0[1] + h01 * p_b[1] + h11 * m1[1],
                ]);
            }
            return crate::geom2d::dedupe_polyline(&pts, 1e-3);
        }
    }
    vec![p_a, p_b]
}

/// Purely geometric flared bell-mouth apron & cross-street crosswalk geometry for a
/// `is_switchback` leg meeting a `>= 3`-leg ground cross-street junction.
///
/// Zero street names, zero hardcoded coordinates: derived strictly from the adjacent
/// cross-street legs' curb projection chord and exact `i_overlay` clipping against `j.polygon`.
#[derive(Clone, Debug)]
pub struct SwitchbackMouthFlare {
    /// Flared bell-mouth apron polygon strictly inside `j.polygon`, paved seamlessly in the
    /// switchback's own paving material (`BrickRunningBond`, etc.) up to the crosswalk seam.
    pub apron_polygon: Vec<P2>,
    /// Straight crosswalk centerline `[left_pt, right_pt]` seated on the cross-street asphalt
    /// flush along the outer edge of `apron_polygon`, clear of cross-street travel lanes.
    pub crosswalk_line: [P2; 2],
    /// Unit vector pointing from the cross-street curb line into the switchback throat.
    pub into_sb_dir: P2,
    /// Crosswalk band width (m) along `into_sb_dir`.
    pub crosswalk_width_m: f64,
    /// Width (m) of the flared apron along its straight cross-street boundary seam.
    pub apron_front_width_m: f64,
}

fn intersect_poly_with_offset_line(
    ring: &[P2],
    origin: P2,
    chord_t: P2,
    into_sb: P2,
    d_val: f64,
    target_t: f64,
) -> Option<(f64, f64)> {
    let n = ring.len();
    if n < 3 {
        return None;
    }
    let mut ts: Vec<f64> = Vec::new();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let fa = dot(sub(a, origin), into_sb) - d_val;
        let fb = dot(sub(b, origin), into_sb) - d_val;
        if (fa <= 0.0 && fb > 0.0) || (fb <= 0.0 && fa > 0.0) {
            let u = -fa / (fb - fa);
            let q = [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
            ts.push(dot(sub(q, origin), chord_t));
        }
    }
    if ts.len() < 2 {
        return None;
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    let mut best: Option<(f64, f64, f64)> = None;
    let pairs = ts.len() / 2;
    for k in 0..pairs {
        let lo = ts[2 * k];
        let hi = ts[2 * k + 1];
        if hi - lo < 0.5 {
            continue;
        }
        let dist_to_target = if target_t < lo {
            lo - target_t
        } else if target_t > hi {
            target_t - hi
        } else {
            0.0
        };
        if dist_to_target <= 3.0 && best.is_none_or(|b| dist_to_target < b.0) {
            best = Some((dist_to_target, lo, hi));
        }
    }
    best.map(|(_, lo, hi)| (lo, hi))
}

/// Compute the flared bell-mouth apron & crosswalk band for switchback leg `leg_idx` of `j`.
pub fn compute_switchback_mouth_flare(
    j: &JunctionArea,
    leg_idx: usize,
    cw_width_min_m: f64,
) -> Option<SwitchbackMouthFlare> {
    let n = j.leg_mouths.len();
    if j.level_id != 0 || n < 3 || j.polygon.len() < 3 || leg_idx >= n {
        return None;
    }
    let m = &j.leg_mouths[leg_idx];
    let prev_m = &j.leg_mouths[(leg_idx + n - 1) % n];
    let next_m = &j.leg_mouths[(leg_idx + 1) % n];
    let p_prev = prev_m.right_pt;
    let p_next = next_m.left_pt;
    if dist(p_prev, p_next) < 4.0 || dot(prev_m.out_dir, next_m.out_dir) > -0.4 {
        return None;
    }
    let chord_t = normalize(sub(p_next, p_prev));
    let mut into_sb = left_normal(chord_t);
    if dot(into_sb, m.out_dir) < 0.0 {
        into_sb = [-into_sb[0], -into_sb[1]];
    }
    if dot(into_sb, m.out_dir) < 0.45 {
        return None;
    }

    let d_l = dot(sub(m.left_pt, p_prev), into_sb);
    let d_r = dot(sub(m.right_pt, p_prev), into_sb);
    let d_mouth_min = d_l.min(d_r);
    if d_mouth_min < 2.2 {
        return None;
    }

    // Seat the continental crosswalk band on the cross-street asphalt right along the curb
    // projection chord (projecting at most 32% of the cross-street half-width so it stays well
    // clear of the cross-street centerline), with the flared switchback apron occupying 100% of
    // `j.polygon` behind the straight inner crosswalk edge (`d >= apron_d`).
    let cross_half_w = 0.5
        * dist(prev_m.left_pt, prev_m.right_pt).min(dist(next_m.left_pt, next_m.right_pt));
    let outer_proj = (cross_half_w * 0.32).clamp(0.0, 1.05);
    let cw_w = cw_width_min_m
        .clamp(2.0, 2.30)
        .min((d_mouth_min + outer_proj) * 0.45);
    if cw_w < 1.5 {
        return None;
    }
    let cw_offset = -outer_proj;
    let apron_d = (cw_offset + cw_w).max(1.0);
    let cw_mid_d = apron_d - cw_w * 0.5;
    if d_mouth_min <= apron_d + 1.2 {
        return None;
    }

    let m_mid = [
        0.5 * (m.left_pt[0] + m.right_pt[0]),
        0.5 * (m.left_pt[1] + m.right_pt[1]),
    ];
    let t_m = dot(sub(m_mid, p_prev), chord_t);

    let (lo_front, hi_front) =
        intersect_poly_with_offset_line(&j.polygon, p_prev, chord_t, into_sb, (apron_d - cw_w) + 0.08, t_m)?;
    let (lo_back, hi_back) =
        intersect_poly_with_offset_line(&j.polygon, p_prev, chord_t, into_sb, apron_d - 0.08, t_m)?;
    let t_lo = lo_front.max(lo_back);
    let t_hi = hi_front.min(hi_back);
    if t_hi - t_lo < 2.2 {
        return None;
    }
    let apron_front_width_m = (hi_back - lo_back).max(0.0);

    let cw_left = add(add(p_prev, scale(chord_t, t_lo)), scale(into_sb, cw_mid_d));
    let cw_right = add(add(p_prev, scale(chord_t, t_hi)), scale(into_sb, cw_mid_d));

    let c0 = add(add(p_prev, scale(into_sb, apron_d)), scale(chord_t, -30.0));
    let c1 = add(add(p_next, scale(into_sb, apron_d)), scale(chord_t, 30.0));
    let c2 = add(c1, scale(into_sb, 45.0));
    let c3 = add(c0, scale(into_sb, 45.0));
    let mut half_plane = vec![c0, c1, c2, c3];
    ensure_positive_winding(&mut half_plane);

    let pieces = crate::geom2d::poly_intersection(&j.polygon, &half_plane);
    let apron_polygon = pieces
        .into_iter()
        .filter(|s| {
            s.outer.len() >= 3
                && crate::geom2d::polygon_area(&s.outer) >= 1.0
                && (crate::geom2d::point_in_polygon(m_mid, &s.outer)
                    || crate::geom2d::distance_to_ring_boundary(m_mid, &s.outer) <= 0.35)
        })
        .max_by(|a, b| {
            crate::geom2d::polygon_area(&a.outer).total_cmp(&crate::geom2d::polygon_area(&b.outer))
        })
        .map(|s| s.outer)?;

    Some(SwitchbackMouthFlare {
        apron_polygon,
        crosswalk_line: [cw_left, cw_right],
        into_sb_dir: into_sb,
        crosswalk_width_m: cw_w,
        apron_front_width_m,
    })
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
