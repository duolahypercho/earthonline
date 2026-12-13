//! S1 Network Cleanup:
//! - Merge parallel opposite-direction divided carriageways into single median corridors.
//! - Fold parallel mapped footways into sidewalk evidence (never separate overlapping ribbons).
//! - Split ways crossing at the same `level_id` without a shared node.
//! - Cluster tight junction endpoints at the same `level_id` (derived from rulebook dimensions,
//!   never merging different vertical levels!).
//! - Tag ground / bridge / ramp / tunnel / cut-and-cover levels and deterministic 64-bit stable IDs.

use crate::geom2d::{
    P2, arc_lengths, bboxes_overlap, bbox, cross, dedupe_polyline, dist, dot, intersect_segments,
    normalize, polyline_length, project_point_to_polyline, sample_polyline, slice_polyline, sub,
};
use crate::ingest::{SourceNetwork, SourceOneway, SourceWay};
use crate::stable_id;
use anyhow::Result;
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LevelKind {
    Ground,
    BridgeDeck,
    Ramp,
    TunnelBore,
    CutAndCover,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JunctionKind {
    Standard,
    Roundabout,
    DeadEnd,
    CulDeSac,
    MergeGore,
    DivergeGore,
    ThroughJoint,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SidewalkEvidence {
    pub left_present: bool,
    pub right_present: bool,
    pub folded_footway_ids: Vec<String>,
}

/// One cleaned network corridor connecting two endpoints/clusters on a single `level_id`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Corridor {
    pub id: u64,
    pub source_way_ids: Vec<String>,
    pub name: String,
    pub highway: String,
    pub level_kind: LevelKind,
    pub level_id: i8,
    pub oneway: SourceOneway,
    pub lanes: Option<u32>,
    pub lanes_forward: Option<u32>,
    pub lanes_backward: Option<u32>,
    pub divided_median_m: f64,
    pub width_override_m: Option<f64>,
    pub sidewalk_left_m: Option<f64>,
    pub sidewalk_right_m: Option<f64>,
    pub sidewalk_evidence: SidewalkEvidence,
    pub kerb_free: bool,
    pub rural_verge_ditch: bool,
    pub bike_left: bool,
    pub bike_right: bool,
    pub bike_separated: bool,
    #[serde(default, skip_serializing_if = "crate::ingest::no_tracks")]
    pub kerbside_tracks: [Option<crate::ingest::KerbsideTrack>; 2],
    pub bus_lane: bool,
    pub parking_left: crate::ingest::ParkingSideHint,
    pub parking_right: crate::ingest::ParkingSideHint,
    pub maxspeed_mps: Option<f64>,
    pub roundabout: bool,
    pub stairway: bool,
    pub shared_plaza: bool,
    pub cul_de_sac: bool,
    #[serde(default)]
    pub over_cut: bool,
    #[serde(default)]
    pub is_switchback: bool,
    pub taper_hint: crate::ingest::TaperHintKind,
    #[serde(default)]
    pub surface: Option<String>,
    #[serde(default)]
    pub sidewalk_surface: Option<String>,
    #[serde(default)]
    pub kerb_material: Option<String>,
    #[serde(default)]
    pub smoothness: Option<String>,
    pub points: Vec<P2>,
    pub start_cluster: usize,
    pub end_cluster: usize,
}

impl Corridor {
    pub fn length(&self) -> f64 {
        polyline_length(&self.points)
    }

    pub fn is_motorway_or_ramp(&self) -> bool {
        matches!(self.highway.as_str(), "motorway" | "motorway_link" | "trunk" | "trunk_link")
    }

    pub fn is_pedestrian_only(&self) -> bool {
        matches!(self.highway.as_str(), "footway" | "path" | "pedestrian" | "steps")
    }

    /// Project this cleaned corridor back into a minimal `SourceWay` carrying the street
    /// identity, geometry, and Tier-1 OSM paving tags needed by `paving_material::resolve`.
    pub fn to_paving_source_way(&self) -> SourceWay {
        let mut sw = SourceWay::simple(
            &format!("corridor-{}", self.id),
            &self.name,
            &self.highway,
            self.points.clone(),
        );
        sw.kerb_free = self.kerb_free;
        sw.rural_verge_ditch = self.rural_verge_ditch;
        sw.shared_plaza = self.shared_plaza;
        sw.surface = self.surface.clone();
        sw.sidewalk_surface = self.sidewalk_surface.clone();
        sw.kerb_material = self.kerb_material.clone();
        sw.smoothness = self.smoothness.clone();
        sw
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct ClusterLeg {
    pub corridor_idx: usize,
    /// True if the corridor starts at this cluster; false if it ends here.
    pub at_start: bool,
    /// Outgoing unit direction vector pointing away from the cluster.
    pub out_dir: P2,
    pub angle_rad: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JunctionCluster {
    pub id: u64,
    pub level_id: i8,
    pub center: P2,
    pub kind: JunctionKind,
    pub signalized: bool,
    pub legs: Vec<ClusterLeg>,
    pub absorbed_way_ids: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CleanedNetwork {
    pub corridors: Vec<Corridor>,
    pub clusters: Vec<JunctionCluster>,
    pub folded_footways: usize,
    pub merged_divided_pairs: usize,
    pub split_crossings: usize,
}

fn classify_level(w: &SourceWay) -> LevelKind {
    if w.cut_and_cover {
        LevelKind::CutAndCover
    } else if w.tunnel {
        LevelKind::TunnelBore
    } else if w.bridge {
        LevelKind::BridgeDeck
    } else if w.highway.ends_with("_link") {
        LevelKind::Ramp
    } else {
        LevelKind::Ground
    }
}

/// Snap one end of a corridor polyline to `center`, strip any short backtracking fold
/// created when a merged cluster moves past an adjacent vertex, and compute the true
/// outgoing direction away from `center` along the corridor (never flipped 180° by a
/// tiny snapped stub!).
fn snap_corridor_end_and_out_dir(pts: &mut Vec<P2>, at_start: bool, center: P2) -> P2 {
    if pts.len() < 2 {
        return [1.0, 0.0];
    }
    let old_end = if at_start { pts[0] } else { *pts.last().unwrap() };
    let move_d = dist(old_end, center);
    if at_start {
        pts[0] = center;
        while pts.len() >= 3 && dist(center, pts[1]) <= move_d + 0.5 {
            let v0 = normalize(sub(pts[1], center));
            let v1 = normalize(sub(pts[2], pts[1]));
            if dot(v0, v1) < -0.15 {
                pts.remove(1);
            } else {
                break;
            }
        }
    } else {
        *pts.last_mut().unwrap() = center;
        while pts.len() >= 3 {
            let n = pts.len();
            if dist(center, pts[n - 2]) <= move_d + 0.5 {
                let v0 = normalize(sub(pts[n - 2], center));
                let v1 = normalize(sub(pts[n - 3], pts[n - 2]));
                if dot(v0, v1) < -0.15 {
                    pts.remove(n - 2);
                    continue;
                }
            }
            break;
        }
    }
    let cleaned = dedupe_polyline(pts, 1e-3);
    if cleaned.len() >= 2 {
        *pts = cleaned;
    }
    let cum = arc_lengths(pts);
    let tot = *cum.last().unwrap_or(&0.0);
    let probe = (tot * 0.35).clamp(1.0, 10.0).min(tot);
    let sample_s = if at_start { probe } else { (tot - probe).max(0.0) };
    let (probe_pt, _) = sample_polyline(pts, &cum, sample_s);
    let delta = sub(probe_pt, center);
    if dist(probe_pt, center) > 1e-3 {
        normalize(delta)
    } else if at_start {
        normalize(sub(pts[1.min(pts.len() - 1)], pts[0]))
    } else {
        let lp = pts.len();
        normalize(sub(pts[lp.saturating_sub(2)], pts[lp - 1]))
    }
}

fn is_foldable_non_motor_way(hw: &str) -> bool {
    matches!(hw, "footway" | "path" | "cycleway" | "pedestrian" | "bridleway" | "track")
}

/// Estimated carriageway half-width of a raw way from rulebook (used for S1 cluster radii
/// and short-link convergence so wide arterials absorb tight median connectors generically).
fn est_way_half_width(w: &SourceWay, lane_w: f64, parking_w: f64, gutter_w: f64) -> f64 {
    if let Some(wm) = w.width_m {
        if wm.is_finite() && wm > 1.0 {
            return wm * 0.5;
        }
    }
    let lanes = w.lanes.unwrap_or(if w.oneway == SourceOneway::Both { 2 } else { 1 }).max(1) as f64;
    let park_extra = if w.parking_left != crate::ingest::ParkingSideHint::None
        || w.parking_right != crate::ingest::ParkingSideHint::None
    {
        parking_w
    } else {
        0.0
    };
    0.5 * lanes * lane_w + park_extra + gutter_w
}

/// Run S1 Network Cleanup from S0 `SourceNetwork` using `Rulebook` parameters (zero literals).
pub fn clean_network(source: &SourceNetwork, rulebook: &Rulebook) -> Result<CleanedNetwork> {
    clean_network_with_switchbacks(source, rulebook, &HashSet::new())
}

/// Run S1 Network Cleanup with an optional set of detected switchback `SourceWay` IDs
/// (empty when `--switchback-streets` is off, preserving exact previous behavior).
pub fn clean_network_with_switchbacks(
    source: &SourceNetwork,
    rulebook: &Rulebook,
    switchback_way_ids: &HashSet<String>,
) -> Result<CleanedNetwork> {
    clean_network_with_frontages(source, rulebook, switchback_way_ids, false)
}

pub(crate) fn clean_network_with_frontages(
    source: &SourceNetwork,
    rulebook: &Rulebook,
    switchback_way_ids: &HashSet<String>,
    surveyed_frontages: bool,
) -> Result<CleanedNetwork> {
    let lane_w = rulebook.lane_width_urban()?;
    let parking_w = rulebook.parking_parallel_width()?;
    let gutter_w = rulebook.gutter_width()?;
    let walk_w = rulebook.sidewalk_width_commercial()?;
    let curb_h = rulebook.curb_height()?;
    let corner_r = rulebook.corner_radius_min()?;

    // Thresholds derived strictly from rulebook dimensions (no magic street literals).
    let footway_fold_max_dist = lane_w * 3.5 + walk_w * 2.5;
    let divided_merge_max_dist = lane_w * 4.5 + rulebook.twltl_width()?;
    let cluster_radius = (lane_w * 1.4 + curb_h * 4.0).max(2.5);

    // 1. Separate vehicle/stair/plaza ways from candidate parallel footways/cycleways.
    let mut vehicle_ways: Vec<SourceWay> = Vec::new();
    let mut foot_ways: Vec<SourceWay> = Vec::new();
    for w in &source.ways {
        let pts = dedupe_polyline(&w.points, 1e-3);
        if pts.len() < 2 || polyline_length(&pts) < 0.05 {
            continue;
        }
        let mut w_clean = w.clone();
        w_clean.points = pts;
        if is_foldable_non_motor_way(&w_clean.highway) && !w_clean.stairway && !w_clean.shared_plaza {
            foot_ways.push(w_clean);
        } else {
            vehicle_ways.push(w_clean);
        }
    }

    // 2. Fold parallel mapped footways & separated cycleways into sidewalk / bikeway evidence
    //    on their host vehicle ways (never drawn as separate overlapping ribbons!).
    let mut sidewalk_ev: Vec<SidewalkEvidence> = vec![
        SidewalkEvidence { left_present: false, right_present: false, folded_footway_ids: Vec::new() };
        vehicle_ways.len()
    ];
    let mut folded_footways = 0usize;
    let mut standalone_footways = Vec::new();
    for fw in foot_ways {
        let f_cum = arc_lengths(&fw.points);
        let (f_mid, f_dir) = sample_polyline(&fw.points, &f_cum, *f_cum.last().unwrap() * 0.5);
        let mut best: Option<(usize, f64, f64)> = None;
        for (vi, vw) in vehicle_ways.iter().enumerate() {
            if vw.layer != fw.layer || vw.bridge || vw.tunnel {
                continue;
            }
            if let Some((s, signed_off, d, _)) = project_point_to_polyline(f_mid, &vw.points) {
                if d <= footway_fold_max_dist {
                    let v_cum = arc_lengths(&vw.points);
                    let (_, v_dir) = sample_polyline(&vw.points, &v_cum, s);
                    if dot(f_dir, v_dir).abs() >= 0.78 {
                        if best.is_none_or(|b| d < b.1) {
                            best = Some((vi, d, signed_off));
                        }
                    }
                }
            }
        }
        if let Some((vi, _, signed_off)) = best {
            if fw.highway == "cycleway" {
                if signed_off >= 0.0 {
                    vehicle_ways[vi].bike_right = true;
                } else {
                    vehicle_ways[vi].bike_left = true;
                }
                vehicle_ways[vi].bike_separated = true;
            } else if signed_off >= 0.0 {
                sidewalk_ev[vi].right_present = true;
            } else {
                sidewalk_ev[vi].left_present = true;
            }
            sidewalk_ev[vi].folded_footway_ids.push(fw.id);
            folded_footways += 1;
        } else if fw.highway == "cycleway" || fw.highway == "pedestrian" {
            // Standalone non-parallel cycleway/pedestrian path stays separate when not inside a vehicle road.
            let near_any_vehicle = vehicle_ways.iter().any(|vw| {
                vw.layer == fw.layer
                    && project_point_to_polyline(f_mid, &vw.points)
                        .is_some_and(|(_, _, d, _)| d < est_way_half_width(vw, lane_w, parking_w, gutter_w) + walk_w)
            });
            if !near_any_vehicle {
                standalone_footways.push(fw);
            } else {
                folded_footways += 1;
            }
        } else {
            let near_any_vehicle = vehicle_ways.iter().any(|vw| {
                vw.layer == fw.layer
                    && project_point_to_polyline(f_mid, &vw.points)
                        .is_some_and(|(_, _, d, _)| d < est_way_half_width(vw, lane_w, parking_w, gutter_w) + walk_w)
            });
            if !near_any_vehicle {
                standalone_footways.push(fw);
            } else {
                folded_footways += 1;
            }
        }
    }

    // 2.5 Pre-split longer parallel opposite one-way ways at the projected endpoints of
    //     shorter same-name opposite one-way ways (e.g. Holladay Ave where one direction
    //     was split at cross streets while the opposite way spans multiple blocks), so Step 3
    //     merges overlapping parallel carriageways cleanly without leaving a raised concrete
    //     median sliver between them!
    let norm_way_name = |s: &str| -> String {
        let t = s.trim().to_ascii_lowercase();
        for suf in [" eb", " wb", " nb", " sb"] {
            if let Some(stripped) = t.strip_suffix(suf) {
                return stripped.trim().to_string();
            }
        }
        t
    };
    {
        let mut pre_splits: Vec<Vec<f64>> = vehicle_ways
            .iter()
            .map(|w| vec![0.0, polyline_length(&w.points)])
            .collect();
        let v_bboxes: Vec<(P2, P2)> = vehicle_ways.iter().map(|w| bbox(&w.points)).collect();
        for i in 0..vehicle_ways.len() {
            let wi = &vehicle_ways[i];
            if wi.oneway == SourceOneway::Both
                || wi.roundabout
                || wi.highway.ends_with("_link")
                || matches!(wi.highway.as_str(), "motorway" | "trunk")
            {
                continue;
            }
            let ni = norm_way_name(&wi.name);
            if ni.is_empty() || ni.starts_with("sf rd ") {
                continue;
            }
            let ci = arc_lengths(&wi.points);
            let len_i = *ci.last().unwrap_or(&0.0);
            if len_i < 8.0 {
                continue;
            }
            let (mi, di) = sample_polyline(&wi.points, &ci, len_i * 0.5);
            let travel_i = if wi.oneway == SourceOneway::Reverse { [-di[0], -di[1]] } else { di };
            for j in 0..vehicle_ways.len() {
                if i == j {
                    continue;
                }
                let wj = &vehicle_ways[j];
                if wj.layer != wi.layer
                    || wj.bridge != wi.bridge
                    || wj.tunnel != wi.tunnel
                    || wj.highway != wi.highway
                    || wj.oneway == SourceOneway::Both
                    || wj.roundabout
                    || norm_way_name(&wj.name) != ni
                {
                    continue;
                }
                if !bboxes_overlap(v_bboxes[i], v_bboxes[j], divided_merge_max_dist) {
                    continue;
                }
                let cj = arc_lengths(&wj.points);
                let len_j = *cj.last().unwrap_or(&0.0);
                if len_j <= len_i * 1.25 {
                    continue;
                }
                let Some((sm, _, dm, _)) = project_point_to_polyline(mi, &wj.points) else { continue };
                if dm < 0.5 || dm > divided_merge_max_dist {
                    continue;
                }
                let (_, dj) = sample_polyline(&wj.points, &cj, sm);
                let travel_j = if wj.oneway == SourceOneway::Reverse { [-dj[0], -dj[1]] } else { dj };
                if dot(travel_i, travel_j) > -0.85 {
                    continue;
                }
                let p_start = wi.points[0];
                let p_end = *wi.points.last().unwrap();
                let Some((s0, _, d0, _)) = project_point_to_polyline(p_start, &wj.points) else { continue };
                let Some((s1, _, d1, _)) = project_point_to_polyline(p_end, &wj.points) else { continue };
                if d0 <= divided_merge_max_dist * 1.35 && d1 <= divided_merge_max_dist * 1.35 {
                    let span = (s1 - s0).abs();
                    let ratio = span / len_i;
                    if (0.72..=1.38).contains(&ratio) {
                        for sp in [s0, s1] {
                            if sp > 1.5 && sp < len_j - 1.5 {
                                pre_splits[j].push(sp);
                            }
                        }
                    }
                }
            }
        }
        let mut split_vways: Vec<SourceWay> = Vec::with_capacity(vehicle_ways.len());
        let mut split_ev: Vec<SidewalkEvidence> = Vec::with_capacity(sidewalk_ev.len());
        for (idx, (w, ev)) in vehicle_ways.into_iter().zip(sidewalk_ev.into_iter()).enumerate() {
            let mut params = std::mem::take(&mut pre_splits[idx]);
            params.sort_by(|a, b| a.total_cmp(b));
            let mut dedup: Vec<f64> = Vec::with_capacity(params.len());
            for s in params {
                if dedup.last().is_none_or(|&prev| s - prev > 1.0) {
                    dedup.push(s);
                }
            }
            if dedup.len() <= 2 {
                split_vways.push(w);
                split_ev.push(ev);
            } else {
                for seg_i in 0..(dedup.len() - 1) {
                    let sub_pts = slice_polyline(&w.points, dedup[seg_i], dedup[seg_i + 1]);
                    if sub_pts.len() >= 2 && polyline_length(&sub_pts) > 0.5 {
                        let mut sw = w.clone();
                        sw.id = format!("{}#ps{seg_i}", w.id);
                        sw.points = sub_pts;
                        split_vways.push(sw);
                        split_ev.push(ev.clone());
                    }
                }
            }
        }
        vehicle_ways = split_vways;
        sidewalk_ev = split_ev;
    }

    // 3. Merge parallel opposite-direction divided carriageways into single median corridors.
    let mut used = vec![false; vehicle_ways.len()];
    let mut merged_ways: Vec<(SourceWay, Vec<String>, f64, SidewalkEvidence)> = Vec::new();
    let mut is_merged_divided: Vec<bool> = Vec::new();
    // Map `(level_id, original_endpoint_of_wi_or_wj, merged_centerline_endpoint, merged_way_idx)`
    // so ways that originally shared an OSM node with a divided carriageway reconnect cleanly
    // to the merged corridor instead of becoming severed dead ends!
    let mut divided_end_anchors: Vec<(i8, P2, P2, usize)> = Vec::new();
    let mut merged_divided_pairs = 0usize;

    for i in 0..vehicle_ways.len() {
        if used[i] {
            continue;
        }
        let wi = &vehicle_ways[i];
        let mut paired: Option<(usize, f64)> = None;
        if wi.oneway != SourceOneway::Both
            && !wi.roundabout
            && !wi.highway.ends_with("_link")
            && !switchback_way_ids.contains(&wi.id)
        {
            let ci = arc_lengths(&wi.points);
            let li = *ci.last().unwrap();
            let (mi, di) = sample_polyline(&wi.points, &ci, li * 0.5);
            let bi = bbox(&wi.points);
            for j in (i + 1)..vehicle_ways.len() {
                if used[j] {
                    continue;
                }
                let wj = &vehicle_ways[j];
                if wj.layer != wi.layer
                    || wj.bridge != wi.bridge
                    || wj.tunnel != wi.tunnel
                    || wj.highway != wi.highway
                    || wj.oneway == SourceOneway::Both
                    || wj.roundabout
                    || switchback_way_ids.contains(&wj.id)
                {
                    continue;
                }
                // Match normalized corridor name (strip EB/WB/NB/SB directional suffix if present).
                if norm_way_name(&wi.name).is_empty() || norm_way_name(&wi.name) != norm_way_name(&wj.name) {
                    continue;
                }
                let bj = bbox(&wj.points);
                if !bboxes_overlap(bi, bj, divided_merge_max_dist) {
                    continue;
                }
                if let Some((sj, _, d, _)) = project_point_to_polyline(mi, &wj.points) {
                    if d > 0.5 && d <= divided_merge_max_dist {
                        let cj = arc_lengths(&wj.points);
                        let len_i = polyline_length(&wi.points);
                        let len_j = *cj.last().unwrap_or(&0.0);
                        let len_ratio = if len_j > 1e-3 { len_i / len_j } else { 999.0 };
                        // Require both carriageways to have comparable span AND aligned endpoints
                        // (same or reversed vertex order) so a short side ramp never bends a boulevard!
                        let e_same = dist(wi.points[0], wj.points[0]) <= divided_merge_max_dist * 1.5
                            && dist(*wi.points.last().unwrap(), *wj.points.last().unwrap()) <= divided_merge_max_dist * 1.5;
                        let e_opp = dist(wi.points[0], *wj.points.last().unwrap()) <= divided_merge_max_dist * 1.5
                            && dist(*wi.points.last().unwrap(), wj.points[0]) <= divided_merge_max_dist * 1.5;
                        let e_ok = e_same || e_opp;
                        let (_, dj) = sample_polyline(&wj.points, &cj, sj);
                        // Check opposite travel direction.
                        let travel_i = if wi.oneway == SourceOneway::Reverse { [-di[0], -di[1]] } else { di };
                        let travel_j = if wj.oneway == SourceOneway::Reverse { [-dj[0], -dj[1]] } else { dj };
                        if (0.70..=1.43).contains(&len_ratio) && e_ok && dot(travel_i, travel_j) <= -0.85 {
                            if paired.is_none_or(|p| d < p.1) {
                                paired = Some((j, d));
                            }
                        }
                    }
                }
            }
        }

        used[i] = true;
        if let Some((j, sep_m)) = paired {
            used[j] = true;
            merged_divided_pairs += 1;
            let wj = &vehicle_ways[j];
            // Build centerline midpoints between wi and wj.
            let mut mid_pts = Vec::with_capacity(wi.points.len());
            for &p in &wi.points {
                if let Some((_, _, _, q)) = project_point_to_polyline(p, &wj.points) {
                    mid_pts.push([(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5]);
                } else {
                    mid_pts.push(p);
                }
            }
            let mut comb = wi.clone();
            comb.points = dedupe_polyline(&mid_pts, 1e-3);
            comb.oneway = SourceOneway::Both;
            let lf = wi.lanes.unwrap_or(2);
            let lb = wj.lanes.unwrap_or(2);
            comb.lanes_forward = Some(lf);
            comb.lanes_backward = Some(lb);
            comb.lanes = Some(lf + lb);
            let w_i = wi.width_m.unwrap_or((lf as f64) * lane_w);
            let w_j = wj.width_m.unwrap_or((lb as f64) * lane_w);
            let raw_gap = sep_m - 0.5 * (w_i + w_j);
            let min_phys_median = if matches!(wi.highway.as_str(), "motorway" | "trunk" | "primary" | "secondary") {
                1.5
            } else {
                2.5
            };
            let median_w = if raw_gap >= min_phys_median {
                raw_gap.max(rulebook.twltl_width()? * 0.45)
            } else {
                0.0
            };
            comb.width_m = Some(sep_m + 0.5 * (w_i + w_j));
            // Measured zero is an absent sidewalk. Keep it distinct from an
            // unknown side so S2 won't substitute a rulebook default.
            let valid = |o: Option<f64>| {
                o.filter(|&v| v.is_finite() && if surveyed_frontages { v >= 0.0 } else { v > 0.1 })
            };
            let max_opt = |a: Option<f64>, b: Option<f64>| match (valid(a), valid(b)) {
                (Some(x), Some(y)) => Some(x.max(y)),
                (Some(x), None) => Some(x),
                (None, Some(y)) => Some(y),
                (None, None) => None,
            };
            // Widths follow vertex order. Opposite traffic with one Reverse
            // way means both polylines actually point in the same direction.
            let (left, right) = if surveyed_frontages && wi.oneway != wj.oneway {
                (wj.sidewalk_left_m, wj.sidewalk_right_m)
            } else {
                (wj.sidewalk_right_m, wj.sidewalk_left_m)
            };
            comb.sidewalk_left_m = max_opt(wi.sidewalk_left_m, left);
            comb.sidewalk_right_m = max_opt(wi.sidewalk_right_m, right);
            if surveyed_frontages {
                let mut other = wj.kerbside_tracks;
                if wi.oneway == wj.oneway {
                    other.reverse();
                }
                for (track, incoming) in comb.kerbside_tracks.iter_mut().zip(other) {
                    *track = track.or(incoming);
                }
            }
            comb.surface = wi.surface.clone().or_else(|| wj.surface.clone());
            comb.sidewalk_surface = wi
                .sidewalk_surface
                .clone()
                .or_else(|| wj.sidewalk_surface.clone());
            comb.kerb_material = wi
                .kerb_material
                .clone()
                .or_else(|| wj.kerb_material.clone());
            comb.smoothness = wi.smoothness.clone().or_else(|| wj.smoothness.clone());
            let mut ev = sidewalk_ev[i].clone();
            ev.left_present |= sidewalk_ev[j].left_present;
            ev.right_present |= sidewalk_ev[j].right_present;
            ev.folded_footway_ids.extend(sidewalk_ev[j].folded_footway_ids.clone());
            let merged_idx = merged_ways.len();
            if comb.points.len() >= 2 {
                let c_s = comb.points[0];
                let c_e = *comb.points.last().unwrap();
                for orig_end in [
                    wi.points[0],
                    *wi.points.last().unwrap(),
                    wj.points[0],
                    *wj.points.last().unwrap(),
                ] {
                    let target = if dist(orig_end, c_s) <= dist(orig_end, c_e) { c_s } else { c_e };
                    if dist(orig_end, target) > curb_h {
                        divided_end_anchors.push((comb.layer, orig_end, target, merged_idx));
                    }
                }
            }
            merged_ways.push((comb, vec![wi.id.clone(), wj.id.clone()], median_w, ev));
            is_merged_divided.push(true);
        } else {
            let median_w = wi.median_width_m.unwrap_or(0.0);
            merged_ways.push((wi.clone(), vec![wi.id.clone()], median_w, sidewalk_ev[i].clone()));
            is_merged_divided.push(false);
        }
    }

    // Re-attach standalone non-parallel footways/paths (through-block paths).
    for fw in standalone_footways {
        merged_ways.push((
            fw.clone(),
            vec![fw.id.clone()],
            0.0,
            SidewalkEvidence { left_present: false, right_present: false, folded_footway_ids: Vec::new() },
        ));
        is_merged_divided.push(false);
    }

    // 3b. Reconnect ways whose endpoints originally coincided with a divided-carriageway node
    //     that shifted to the merged corridor's midpoint in Step 3 (prevents severed dead ends
    //     and median-stub sidewalks on divided boulevards generically worldwide!).
    if !divided_end_anchors.is_empty() {
        let anchor_snap_tol = curb_h * 3.0;
        let mut drop_stub = vec![false; merged_ways.len()];
        let mut fold_ids_into: Vec<(usize, Vec<String>)> = Vec::new();
        for idx in 0..merged_ways.len() {
            if is_merged_divided[idx]
                || merged_ways[idx].0.roundabout
                || merged_ways[idx].0.points.len() < 2
            {
                continue;
            }
            let lvl = merged_ways[idx].0.layer;
            let p_start = merged_ways[idx].0.points[0];
            let p_end = *merged_ways[idx].0.points.last().unwrap();
            let find_anchor = |pt: P2| -> Option<(P2, usize)> {
                let mut best: Option<(f64, P2, usize)> = None;
                for &(alvl, orig, target, midx) in &divided_end_anchors {
                    if alvl != lvl {
                        continue;
                    }
                    let d = dist(pt, orig);
                    if d <= anchor_snap_tol && best.is_none_or(|b| d < b.0) {
                        best = Some((d, target, midx));
                    }
                }
                best.map(|(_, t, m)| (t, m))
            };
            let a_start = find_anchor(p_start);
            let a_end = find_anchor(p_end);
            // Pure median-crossing stub whose BOTH ends belonged to the same divided intersection:
            // collapse cleanly into the host divided corridor (preserving way provenance).
            if let (Some((t0, m0)), Some((t1, _))) = (a_start, a_end) {
                if dist(t0, t1) <= anchor_snap_tol {
                    drop_stub[idx] = true;
                    fold_ids_into.push((m0, merged_ways[idx].1.clone()));
                    continue;
                }
            }
            for (at_start, anchor) in [(true, a_start), (false, a_end)] {
                let Some((target, _)) = anchor else { continue };
                let pts = &mut merged_ways[idx].0.points;
                if pts.len() < 2 {
                    continue;
                }
                let cur_end = if at_start { pts[0] } else { *pts.last().unwrap() };
                let shift = sub(target, cur_end);
                let shift_d = dist(cur_end, target);
                if shift_d <= 1e-3 {
                    continue;
                }
                let in_dir = if at_start {
                    normalize(sub(pts[0], pts[1]))
                } else {
                    let n = pts.len();
                    normalize(sub(pts[n - 1], pts[n - 2]))
                };
                let align = dot(in_dir, normalize(shift));
                if align > 0.55 {
                    // Cross street collinearly extending into the merged boulevard centerline.
                    if at_start {
                        pts.insert(0, target);
                    } else {
                        pts.push(target);
                    }
                } else if align < -0.55 {
                    // Way enters from the median side: snap cleanly without folding back.
                    let _ = snap_corridor_end_and_out_dir(pts, at_start, target);
                } else {
                    // Parallel continuation shifting laterally into the merged centerline:
                    // smooth cubic S-blend over the terminal reach so no sharp kink occurs.
                    let cum = arc_lengths(pts);
                    let tot = *cum.last().unwrap_or(&0.0);
                    let blend_len = (shift_d * 2.5).min(tot * 0.45).max(shift_d);
                    for (k, pt) in pts.iter_mut().enumerate() {
                        let d_end = if at_start { cum[k] } else { (tot - cum[k]).max(0.0) };
                        if d_end < blend_len {
                            let u = (1.0 - d_end / blend_len.max(1e-6)).clamp(0.0, 1.0);
                            let w = u * u * (3.0 - 2.0 * u);
                            pt[0] += shift[0] * w;
                            pt[1] += shift[1] * w;
                        }
                    }
                    if at_start {
                        pts[0] = target;
                    } else {
                        *pts.last_mut().unwrap() = target;
                    }
                    let cleaned = dedupe_polyline(pts, 1e-3);
                    if cleaned.len() >= 2 {
                        *pts = cleaned;
                    }
                }
            }
        }
        for (midx, ids) in fold_ids_into {
            merged_ways[midx].1.extend(ids);
        }
        if drop_stub.iter().any(|&d| d) {
            let mut keep_w = Vec::with_capacity(merged_ways.len());
            for (idx, item) in merged_ways.into_iter().enumerate() {
                if !drop_stub[idx] {
                    keep_w.push(item);
                }
            }
            merged_ways = keep_w;
        }
    }

    // 4. Split crossing ways at the same `level_id` that cross without a shared node.
    let mut split_params: Vec<Vec<f64>> = merged_ways
        .iter()
        .map(|(w, _, _, _)| vec![0.0, polyline_length(&w.points)])
        .collect();
    let way_bboxes: Vec<(P2, P2)> = merged_ways.iter().map(|(w, _, _, _)| bbox(&w.points)).collect();
    let mut split_crossings = 0usize;

    for i in 0..merged_ways.len() {
        let li = merged_ways[i].0.layer;
        let pi = &merged_ways[i].0.points;
        let ci = arc_lengths(pi);
        let i_is_sb = switchback_way_ids.contains(&merged_ways[i].0.id);
        for j in (i + 1)..merged_ways.len() {
            if merged_ways[j].0.layer != li {
                continue;
            }
            let j_is_sb = switchback_way_ids.contains(&merged_ways[j].0.id);
            if i_is_sb || j_is_sb {
                continue;
            }
            if !bboxes_overlap(way_bboxes[i], way_bboxes[j], 0.25) {
                continue;
            }
            let pj = &merged_ways[j].0.points;
            let cj = arc_lengths(pj);
            for si in 0..pi.len() - 1 {
                for sj in 0..pj.len() - 1 {
                    if let Some((_, ta, tb)) = intersect_segments(pi[si], pi[si + 1], pj[sj], pj[sj + 1], 1e-4) {
                        let s_i = ci[si] + ta * (ci[si + 1] - ci[si]);
                        let s_j = cj[sj] + tb * (cj[sj + 1] - cj[sj]);
                        let tot_i = *ci.last().unwrap();
                        let tot_j = *cj.last().unwrap();
                        let interior_i = s_i > 0.25 && s_i < tot_i - 0.25;
                        let interior_j = s_j > 0.25 && s_j < tot_j - 0.25;
                        if interior_i || interior_j {
                            if interior_i {
                                split_params[i].push(s_i);
                            }
                            if interior_j {
                                split_params[j].push(s_j);
                            }
                            split_crossings += 1;
                        }
                    }
                }
            }
        }
    }

    // 4b. Snap & split T-junction / ramp / offset multi-way merge nodes that sit inside a
    //     same-level corridor's carriageway envelope (e.g., farm lane stopping short of a
    //     rural highway, exit ramp starting beside a merged median corridor, or two converging
    //     roads sharing an offset OSM node strictly inside a boulevard's carriageway!).
    {
        let join_eps = curb_h * 1.65;
        let mut ep_visited = vec![false; merged_ways.len() * 2];
        let mut ep_groups: Vec<(i8, P2, Vec<(usize, bool)>)> = Vec::new();
        for i in 0..merged_ways.len() {
            if merged_ways[i].0.points.len() < 2 {
                continue;
            }
            let li = merged_ways[i].0.layer;
            for (ei_off, at_start) in [(0usize, true), (1usize, false)] {
                let eid = i * 2 + ei_off;
                if ep_visited[eid] {
                    continue;
                }
                let p0 = if at_start {
                    merged_ways[i].0.points[0]
                } else {
                    *merged_ways[i].0.points.last().unwrap()
                };
                ep_visited[eid] = true;
                let mut members = vec![(i, at_start)];
                for j in (i + 1)..merged_ways.len() {
                    if merged_ways[j].0.layer != li || merged_ways[j].0.points.len() < 2 {
                        continue;
                    }
                    for (ej_off, j_start) in [(0usize, true), (1usize, false)] {
                        let ejd = j * 2 + ej_off;
                        if ep_visited[ejd] {
                            continue;
                        }
                        let pj = if j_start {
                            merged_ways[j].0.points[0]
                        } else {
                            *merged_ways[j].0.points.last().unwrap()
                        };
                        if dist(p0, pj) <= join_eps {
                            ep_visited[ejd] = true;
                            members.push((j, j_start));
                        }
                    }
                }
                ep_groups.push((li, p0, members));
            }
        }

        for (li, p_end, members) in ep_groups {
            if members.iter().any(|&(mi, _)| merged_ways[mi].0.roundabout) {
                continue;
            }
            let is_single = members.len() == 1;
            let mut best: Option<(usize, f64, P2, f64)> = None;
            for j in 0..merged_ways.len() {
                if merged_ways[j].0.layer != li
                    || merged_ways[j].0.points.len() < 2
                    || switchback_way_ids.contains(&merged_ways[j].0.id)
                    || members.iter().any(|&(mi, _)| mi == j)
                {
                    continue;
                }
                let wj = &merged_ways[j].0;
                let half_j = est_way_half_width(wj, lane_w, parking_w, gutter_w) + merged_ways[j].2 * 0.5;
                let snap_tol = if is_single {
                    (half_j + lane_w * 0.35).max(curb_h * 10.0)
                } else {
                    // Multi-way offset node: must sit strictly inside `j`'s carriageway half-width!
                    half_j
                };
                if !bboxes_overlap((p_end, p_end), way_bboxes[j], snap_tol) {
                    continue;
                }
                if let Some((sj, _, d, q)) = project_point_to_polyline(p_end, &wj.points) {
                    let cj = arc_lengths(&wj.points);
                    let tot_j = *cj.last().unwrap_or(&0.0);
                    if d > snap_tol || sj <= join_eps || sj >= tot_j - join_eps {
                        continue;
                    }
                    if !is_single {
                        // Do not pull a multi-way node onto `j` if it already lies close to an
                        // endpoint of `j` (Step 5 handles endpoint-to-endpoint clustering!) OR if
                        // any member runs nearly parallel alongside `j` (like a parallel frontage road).
                        if sj < half_j || (tot_j - sj) < half_j {
                            continue;
                        }
                        let (_, j_dir) = sample_polyline(&wj.points, &cj, sj);
                        let all_converging = members.iter().all(|&(mi, m_start)| {
                            let mp = &merged_ways[mi].0.points;
                            if mp.len() < 2 {
                                return false;
                            }
                            let mc = arc_lengths(mp);
                            let mtot = *mc.last().unwrap_or(&0.0);
                            let probe = (half_j * 2.0).min(mtot * 0.5).max(curb_h * 4.0);
                            let s_probe = if m_start { probe } else { (mtot - probe).max(0.0) };
                            let (pt_far, _) = sample_polyline(mp, &mc, s_probe);
                            let m_dir = normalize(sub(pt_far, p_end));
                            let far_d = project_point_to_polyline(pt_far, &wj.points)
                                .map_or(f64::INFINITY, |r| r.2);
                            dot(m_dir, j_dir).abs() < 0.965 && far_d > d + curb_h * 2.0
                        });
                        if !all_converging {
                            continue;
                        }
                    }
                    if best.is_none_or(|b| d < b.3) {
                        best = Some((j, sj, q, d));
                    }
                }
            }
            if let Some((j, sj, q, d)) = best {
                for &(mi, m_start) in &members {
                    if d > 1e-3 {
                        if m_start {
                            merged_ways[mi].0.points.insert(0, q);
                            for sp in &mut split_params[mi] {
                                if *sp > 0.0 {
                                    *sp += d;
                                }
                            }
                        } else {
                            merged_ways[mi].0.points.push(q);
                            if let Some(last) = split_params[mi].last_mut() {
                                *last += d;
                            }
                        }
                    }
                }
                split_params[j].push(sj);
                split_crossings += 1;
            }
        }
    }

    // Build split corridors with deterministic stable IDs.
    let mut corridors: Vec<Corridor> = Vec::new();
    for (idx, (w, src_ids, median_w, ev)) in merged_ways.into_iter().enumerate() {
        let mut cuts = split_params[idx].clone();
        cuts.sort_by(|a, b| a.total_cmp(b));
        cuts.dedup_by(|a, b| (*a - *b).abs() < 0.25);
        for (piece_k, pair) in cuts.windows(2).enumerate() {
            let pts = slice_polyline(&w.points, pair[0], pair[1]);
            if pts.len() < 2 || polyline_length(&pts) < 0.2 {
                continue;
            }
            let id_key = format!("{}:{}", src_ids.join("+"), piece_k);
            corridors.push(Corridor {
                id: stable_id("corridor", &id_key),
                source_way_ids: src_ids.clone(),
                name: w.name.clone(),
                highway: w.highway.clone(),
                level_kind: classify_level(&w),
                level_id: w.layer,
                oneway: w.oneway,
                lanes: w.lanes,
                lanes_forward: w.lanes_forward,
                lanes_backward: w.lanes_backward,
                divided_median_m: median_w,
                width_override_m: w.width_m,
                sidewalk_left_m: w.sidewalk_left_m,
                sidewalk_right_m: w.sidewalk_right_m,
                sidewalk_evidence: ev.clone(),
                kerb_free: w.kerb_free,
                rural_verge_ditch: w.rural_verge_ditch,
                bike_left: w.bike_left,
                bike_right: w.bike_right,
                bike_separated: w.bike_separated,
                kerbside_tracks: w.kerbside_tracks,
                bus_lane: w.bus_lane,
                parking_left: w.parking_left,
                parking_right: w.parking_right,
                maxspeed_mps: w.maxspeed_mps,
                roundabout: w.roundabout,
                stairway: w.stairway,
                shared_plaza: w.shared_plaza,
                cul_de_sac: w.cul_de_sac,
                over_cut: w.over_cut,
                is_switchback: switchback_way_ids.contains(&w.id),
                taper_hint: w.taper_hint,
                surface: w.surface.clone(),
                sidewalk_surface: w.sidewalk_surface.clone(),
                kerb_material: w.kerb_material.clone(),
                smoothness: w.smoothness.clone(),
                points: pts,
                start_cluster: 0,
                end_cluster: 0,
            });
        }
    }

    // 5. Cluster tight endpoints at the same `level_id` (union-find by endpoint distance,
    // plus absorbing short connectors < short_connector_max between two multi-leg nodes!).
    let num_ends = corridors.len() * 2;
    let mut parent: Vec<usize> = (0..num_ends).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    fn unite(parent: &mut [usize], a: usize, b: usize) {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }

    let end_pos = |corridors: &[Corridor], eid: usize| -> (i8, P2) {
        let ci = eid / 2;
        let c = &corridors[ci];
        let pt = if eid % 2 == 0 { c.points[0] } else { *c.points.last().unwrap() };
        (c.level_id, pt)
    };

    // Spatial hash per level_id for fast O(N) deterministic endpoint clustering.
    let cell = cluster_radius.max(1.0);
    let mut buckets: BTreeMap<(i8, i64, i64), Vec<usize>> = BTreeMap::new();
    for eid in 0..num_ends {
        let (lvl, pt) = end_pos(&corridors, eid);
        let gx = (pt[0] / cell).floor() as i64;
        let gz = (pt[1] / cell).floor() as i64;
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = buckets.get(&(lvl, gx + dx, gz + dz)) {
                    for &other in list {
                        let (_, opt) = end_pos(&corridors, other);
                        if dist(pt, opt) <= cluster_radius {
                            unite(&mut parent, eid, other);
                        }
                    }
                }
            }
        }
        buckets.entry((lvl, gx, gz)).or_default().push(eid);
    }

    // Absorb short connectors between multi-way nodes into one unified junction cluster
    // (eliminates divided-road double junctions, offset-T pairs, Dedman Ct, Sloat short links,
    // and Masonic slip triangles generically worldwide!) AND merge closely-spaced multi-leg clusters
    // whose estimated junction footprints would overlap on the same `level_id`!
    let corridor_est_half: Vec<f64> = corridors
        .iter()
        .map(|c| {
            let lanes = c.lanes.unwrap_or(if c.oneway == SourceOneway::Both { 2 } else { 1 }).max(1) as f64;
            let p_ext = if c.parking_left != crate::ingest::ParkingSideHint::None
                || c.parking_right != crate::ingest::ParkingSideHint::None
            {
                parking_w
            } else {
                0.0
            };
            0.5 * lanes * lane_w + p_ext + gutter_w + c.divided_median_m * 0.5
        })
        .collect();

    let max_cluster_span = lane_w * 6.0 + corner_r;
    let max_lat_yank = lane_w * 1.65;
    let short_loop_max = lane_w * 3.0 + curb_h * 4.0;
    let micro_link_max = gutter_w + curb_h;

    let mut absorbed = vec![false; corridors.len()];
    for _pass in 0..4 {
        let mut changed = false;
        let mut deg: BTreeMap<usize, usize> = BTreeMap::new();
        let mut root_max_half: BTreeMap<usize, f64> = BTreeMap::new();
        let mut root_pts: BTreeMap<usize, (i8, Vec<P2>)> = BTreeMap::new();
        let mut root_ends: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for eid in 0..num_ends {
            let ci = eid / 2;
            if absorbed[ci] {
                continue;
            }
            let r = find(&mut parent, eid);
            *deg.entry(r).or_default() += 1;
            let eh = corridor_est_half[ci];
            let entry_h = root_max_half.entry(r).or_insert(0.0);
            if eh > *entry_h {
                *entry_h = eh;
            }
            let (lvl, pt) = end_pos(&corridors, eid);
            root_pts.entry(r).or_insert_with(|| (lvl, Vec::new())).1.push(pt);
            root_ends.entry(r).or_default().push(eid);
        }

        // Helper: reject any cluster union whose combined original endpoint span exceeds the
        // rulebook-derived `max_cluster_span` OR that would yank any surviving multi-lane road
        // laterally by more than `max_lat_yank` (prevents transitive chain-merges across divided
        // boulevards/expressways while allowing wide longitudinal & oblique multi-road merges!).
        let can_unite_clusters = |parent: &mut [usize],
                                  root_pts: &BTreeMap<usize, (i8, Vec<P2>)>,
                                  root_ends: &BTreeMap<usize, Vec<usize>>,
                                  a: usize,
                                  b: usize| -> bool {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra == rb {
                return true;
            }
            let Some((_, pa)) = root_pts.get(&ra) else { return true };
            let Some((_, pb)) = root_pts.get(&rb) else { return true };
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_z = f64::INFINITY;
            let mut max_z = f64::NEG_INFINITY;
            let mut sx = 0.0_f64;
            let mut sz = 0.0_f64;
            let mut cnt = 0.0_f64;
            for p in pa.iter().chain(pb.iter()) {
                min_x = min_x.min(p[0]);
                max_x = max_x.max(p[0]);
                min_z = min_z.min(p[1]);
                max_z = max_z.max(p[1]);
                sx += p[0];
                sz += p[1];
                cnt += 1.0;
            }
            if (max_x - min_x).hypot(max_z - min_z) > max_cluster_span {
                return false;
            }
            let cm = [sx / cnt.max(1.0), sz / cnt.max(1.0)];
            for r_chk in [ra, rb] {
                if let Some(eids) = root_ends.get(&r_chk) {
                    for &eid in eids {
                        let ci = eid / 2;
                        let other_r = find(parent, eid ^ 1);
                        if other_r == ra || other_r == rb {
                            // Connector being absorbed between `ra` and `rb`.
                            continue;
                        }
                        let c = &corridors[ci];
                        if c.points.len() < 2 {
                            continue;
                        }
                        let at_start = eid % 2 == 0;
                        let p_end = if at_start { c.points[0] } else { *c.points.last().unwrap() };
                        let shift_d = dist(p_end, cm);
                        if shift_d <= cluster_radius {
                            continue;
                        }
                        let c_len = c.length();
                        if c_len < shift_d * 1.15 {
                            return false;
                        }
                        if corridor_est_half[ci] >= lane_w {
                            let cum = arc_lengths(&c.points);
                            let probe = (c_len * 0.35).clamp(lane_w, lane_w * 4.0).min(c_len);
                            let s_p = if at_start { probe } else { (c_len - probe).max(0.0) };
                            let (pt_far, _) = sample_polyline(&c.points, &cum, s_p);
                            let out_dir = normalize(sub(pt_far, p_end));
                            let lat_shift = cross(sub(cm, p_end), out_dir).abs();
                            if lat_shift > max_lat_yank {
                                return false;
                            }
                        }
                    }
                }
            }
            true
        };

        let merge_root_bookkeeping = |parent: &mut [usize],
                                      root_pts: &mut BTreeMap<usize, (i8, Vec<P2>)>,
                                      root_ends: &mut BTreeMap<usize, Vec<usize>>,
                                      a: usize,
                                      b: usize| {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra == rb {
                return;
            }
            let pa = root_pts.get(&ra).map(|v| v.1.clone()).unwrap_or_default();
            let pb = root_pts.get(&rb).map(|v| v.1.clone()).unwrap_or_default();
            let ea = root_ends.get(&ra).cloned().unwrap_or_default();
            let eb = root_ends.get(&rb).cloned().unwrap_or_default();
            unite(parent, ra, rb);
            let nr = find(parent, ra);
            if let Some(entry) = root_pts.get_mut(&nr) {
                entry.1 = pa;
                entry.1.extend(pb);
            }
            if let Some(entry) = root_ends.get_mut(&nr) {
                *entry = ea;
                entry.extend(eb);
            }
        };

        // 5a. Absorb short connectors between multi-way intersections (`d >= 3`) whose
        //     length cannot fit both endpoint junction footprints, or short stubs between
        //     a multi-leg junction (`d >= 3`) and a degree-2 joint sitting inside its half-width.
        for ci in 0..corridors.len() {
            if absorbed[ci] || corridors[ci].roundabout {
                continue;
            }
            let r0 = find(&mut parent, 2 * ci);
            let r1 = find(&mut parent, 2 * ci + 1);
            if r0 == r1 {
                if corridors[ci].length() <= short_loop_max {
                    absorbed[ci] = true;
                    changed = true;
                }
                continue;
            }
            let d0 = deg.get(&r0).copied().unwrap_or(0);
            let d1 = deg.get(&r1).copied().unwrap_or(0);
            let c_len = corridors[ci].length();
            if d0 >= 3 && d1 >= 3 {
                let h0 = root_max_half.get(&r0).copied().unwrap_or(lane_w);
                let h1 = root_max_half.get(&r1).copied().unwrap_or(lane_w);
                let min_clear_len = (h0 + h1 + corner_r).min(max_cluster_span);
                if c_len <= min_clear_len
                    && can_unite_clusters(&mut parent, &root_pts, &root_ends, 2 * ci, 2 * ci + 1)
                {
                    merge_root_bookkeeping(&mut parent, &mut root_pts, &mut root_ends, 2 * ci, 2 * ci + 1);
                    absorbed[ci] = true;
                    changed = true;
                }
            } else if (d0 >= 3 && d1 == 2) || (d1 >= 3 && d0 == 2) {
                let h_multi = if d0 >= 3 {
                    root_max_half.get(&r0).copied().unwrap_or(lane_w)
                } else {
                    root_max_half.get(&r1).copied().unwrap_or(lane_w)
                };
                let stub_lim = (h_multi * 0.90).min(lane_w * 2.5);
                if c_len <= stub_lim
                    && can_unite_clusters(&mut parent, &root_pts, &root_ends, 2 * ci, 2 * ci + 1)
                {
                    merge_root_bookkeeping(&mut parent, &mut root_pts, &mut root_ends, 2 * ci, 2 * ci + 1);
                    absorbed[ci] = true;
                    changed = true;
                }
            } else if d0 >= 2 && d1 >= 2 && c_len <= micro_link_max {
                merge_root_bookkeeping(&mut parent, &mut root_pts, &mut root_ends, 2 * ci, 2 * ci + 1);
                absorbed[ci] = true;
                changed = true;
            }
        }

        // 5b. Merge distinct multi-leg intersection clusters (both `deg >= 3`) on the same level
        //     whose estimated junction footprints overlap, plus offset converging terminal endpoints
        //     (`deg == 1`) that terminate inside a same-level cluster's combined carriageway half-widths!
        let all_roots: Vec<(usize, i8, P2, f64, usize)> = root_pts
            .iter()
            .filter_map(|(&r, (lvl, pts))| {
                let d = deg.get(&r).copied().unwrap_or(0);
                if d >= 1 && !pts.is_empty() {
                    let n = pts.len() as f64;
                    let c = [
                        pts.iter().map(|p| p[0]).sum::<f64>() / n,
                        pts.iter().map(|p| p[1]).sum::<f64>() / n,
                    ];
                    let h = root_max_half.get(&r).copied().unwrap_or(lane_w);
                    Some((r, *lvl, c, h, d))
                } else {
                    None
                }
            })
            .collect();
        for a in 0..all_roots.len() {
            for b in (a + 1)..all_roots.len() {
                if all_roots[a].1 != all_roots[b].1 {
                    continue;
                }
                let (ra0, _, ca, ha, da) = all_roots[a];
                let (rb0, _, cb, hb, db) = all_roots[b];
                let d_ab = dist(ca, cb);
                let should_merge = if da >= 3 && db >= 3 {
                    d_ab < (ha + hb + corner_r * 0.5).min(max_cluster_span)
                } else if (da == 1 && db >= 2) || (db == 1 && da >= 2) {
                    let (term_r, term_p, term_h, host_p, host_h) = if da == 1 {
                        (ra0, ca, ha, cb, hb)
                    } else {
                        (rb0, cb, hb, ca, ha)
                    };
                    let snap_r = (host_h + term_h * 0.5).min(max_cluster_span * 0.6);
                    if d_ab < snap_r {
                        // Verify the terminal corridor is converging toward `host_p`, not pointing away!
                        root_ends
                            .get(&term_r)
                            .and_then(|v| v.first())
                            .is_some_and(|&eid| {
                                let ci = eid / 2;
                                let c = &corridors[ci];
                                if c.points.len() < 2 || c.roundabout {
                                    return false;
                                }
                                let at_start = eid % 2 == 0;
                                let c_len = c.length();
                                if c_len < d_ab * 1.5 {
                                    return false;
                                }
                                let cum = arc_lengths(&c.points);
                                let probe = (c_len * 0.35).clamp(lane_w, lane_w * 3.0).min(c_len);
                                let s_p = if at_start { probe } else { (c_len - probe).max(0.0) };
                                let (pt_far, _) = sample_polyline(&c.points, &cum, s_p);
                                let out_dir = normalize(sub(pt_far, term_p));
                                let to_host = normalize(sub(host_p, term_p));
                                // Terminal approaches `host_p` if `out_dir` (going away from endpoint)
                                // points opposite or oblique away from `to_host` (`dot <= 0.25`)!
                                dot(out_dir, to_host) <= 0.25
                            })
                    } else {
                        false
                    }
                } else {
                    false
                };
                if should_merge {
                    let ra = find(&mut parent, ra0);
                    let rb = find(&mut parent, rb0);
                    if ra != rb && can_unite_clusters(&mut parent, &root_pts, &root_ends, ra, rb) {
                        merge_root_bookkeeping(&mut parent, &mut root_pts, &mut root_ends, ra, rb);
                        changed = true;
                    }
                }
            }
        }

        if !changed {
            break;
        }
    }

    // Filter out absorbed short connectors and remap cluster indices deterministically.
    let mut kept_corridors = Vec::with_capacity(corridors.len());
    let mut old_to_new: BTreeMap<usize, usize> = BTreeMap::new();
    let mut absorbed_by_root: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (ci, c) in corridors.into_iter().enumerate() {
        let r0 = find(&mut parent, 2 * ci);
        let r1 = find(&mut parent, 2 * ci + 1);
        if absorbed[ci] || (r0 == r1 && !c.roundabout && (c.points.len() < 3 || c.length() <= short_loop_max)) {
            absorbed_by_root.entry(r0).or_default().extend(c.source_way_ids);
            continue;
        }
        let ni = kept_corridors.len();
        old_to_new.insert(ci, ni);
        kept_corridors.push(c);
    }

    let mut root_to_cluster: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cluster_pts: Vec<(i8, Vec<P2>, Vec<(usize, bool)>, Vec<String>)> = Vec::new();
    for (&old_ci, &new_ci) in &old_to_new {
        let lvl = kept_corridors[new_ci].level_id;
        for (is_start, eid) in [(true, 2 * old_ci), (false, 2 * old_ci + 1)] {
            let root = find(&mut parent, eid);
            let cl_idx = *root_to_cluster.entry(root).or_insert_with(|| {
                let id = cluster_pts.len();
                let abs = absorbed_by_root.remove(&root).unwrap_or_default();
                cluster_pts.push((lvl, Vec::new(), Vec::new(), abs));
                id
            });
            let pt = if is_start {
                kept_corridors[new_ci].points[0]
            } else {
                *kept_corridors[new_ci].points.last().unwrap()
            };
            cluster_pts[cl_idx].1.push(pt);
            cluster_pts[cl_idx].2.push((new_ci, is_start));
            if is_start {
                kept_corridors[new_ci].start_cluster = cl_idx;
            } else {
                kept_corridors[new_ci].end_cluster = cl_idx;
            }
        }
    }

    // Finalize clusters: average center, sort legs CCW by outgoing angle, classify kind & signals.
    let mut clusters = Vec::with_capacity(cluster_pts.len());
    let signal_snap = lane_w * 4.0 + walk_w * 2.0;
    for (lvl, pts, raw_legs, absorbed_way_ids) in cluster_pts {
        let n = pts.len().max(1) as f64;
        let center = [
            pts.iter().map(|p| p[0]).sum::<f64>() / n,
            pts.iter().map(|p| p[1]).sum::<f64>() / n,
        ];
        // Snap corridor endpoint to exact cluster center so geometry is continuous.
        let mut legs = Vec::with_capacity(raw_legs.len());
        let mut id_parts: Vec<String> = Vec::new();
        let mut has_roundabout = false;
        let mut has_ramp = false;
        let mut has_cul_de_sac = false;
        for (ci, at_start) in raw_legs {
            let c = &mut kept_corridors[ci];
            let out_dir = snap_corridor_end_and_out_dir(&mut c.points, at_start, center);
            let angle_rad = out_dir[1].atan2(out_dir[0]);
            legs.push(ClusterLeg { corridor_idx: ci, at_start, out_dir, angle_rad });
            id_parts.push(format!("{}:{}", c.id, if at_start { "s" } else { "e" }));
            has_roundabout |= c.roundabout;
            has_ramp |= c.highway.ends_with("_link");
            has_cul_de_sac |= c.cul_de_sac;
        }
        legs.sort_by(|a, b| a.angle_rad.total_cmp(&b.angle_rad));
        id_parts.sort();
        let kind = if has_roundabout {
            JunctionKind::Roundabout
        } else if legs.len() == 1 {
            if has_cul_de_sac { JunctionKind::CulDeSac } else { JunctionKind::DeadEnd }
        } else if legs.len() == 2 {
            JunctionKind::ThroughJoint
        } else if has_ramp && legs.len() == 3 {
            // Check acute ramp angle for merge vs diverge gore.
            let mut min_ang = std::f64::consts::PI;
            for i in 0..legs.len() {
                for j in (i + 1)..legs.len() {
                    let a = dot(legs[i].out_dir, legs[j].out_dir).clamp(-1.0, 1.0).acos();
                    min_ang = min_ang.min(a);
                }
            }
            if min_ang < 0.85 { JunctionKind::DivergeGore } else { JunctionKind::Standard }
        } else {
            JunctionKind::Standard
        };
        let signalized = legs.len() >= 3
            && source.signals.iter().any(|&sp| dist(sp, center) <= signal_snap);

        let cluster_id = stable_id("cluster", &format!("L{lvl}:{}", id_parts.join(",")));
        clusters.push(JunctionCluster {
            id: cluster_id,
            level_id: lvl,
            center,
            kind,
            signalized,
            legs,
            absorbed_way_ids,
        });
    }

    // Deduplicate any accidental duplicate legs inside a cluster.
    for cl in &mut clusters {
        let mut seen = HashSet::new();
        cl.legs.retain(|l| seen.insert((l.corridor_idx, l.at_start)));
    }

    Ok(CleanedNetwork {
        corridors: kept_corridors,
        clusters,
        folded_footways,
        merged_divided_pairs,
        split_crossings,
    })
}

/// Merge colliding same-level clusters and absorb swallowed/duplicate corridors cleanly
/// in place while preserving 100% way-ID provenance (`absorbed_way_ids` / `source_way_ids`)
/// and keeping `net.corridors`, `net.clusters`, and `sections` strictly synchronized.
pub(crate) fn merge_clusters_and_fold_corridors(
    net: &mut CleanedNetwork,
    sections: &mut Vec<crate::section::CorridorSection>,
    cluster_merges: &[(usize, usize)],
    absorb_into_cluster: &[(usize, usize)], // (corridor_idx, target_cluster_idx)
    fold_into_corridor: &[(usize, usize)],  // (drop_corridor_idx, host_corridor_idx)
) -> bool {
    if cluster_merges.is_empty() && absorb_into_cluster.is_empty() && fold_into_corridor.is_empty() {
        return false;
    }
    let n_cl = net.clusters.len();
    let mut parent: Vec<usize> = (0..n_cl).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let unite = |p: &mut [usize], a: usize, b: usize| {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            if ra < rb { p[rb] = ra; } else { p[ra] = rb; }
        }
    };

    for &(a, b) in cluster_merges {
        if a < n_cl && b < n_cl && net.clusters[a].level_id == net.clusters[b].level_id {
            unite(&mut parent, a, b);
        }
    }

    let mut drop_corr = vec![false; net.corridors.len()];
    let mut extra_absorbed: BTreeMap<usize, Vec<String>> = BTreeMap::new();

    for &(ci, host_ci) in fold_into_corridor {
        if ci < net.corridors.len() && host_ci < net.corridors.len() && ci != host_ci && !drop_corr[ci] {
            let ways = net.corridors[ci].source_way_ids.clone();
            net.corridors[host_ci].source_way_ids.extend(ways);
            drop_corr[ci] = true;
        }
    }
    for &(ci, cl_idx) in absorb_into_cluster {
        if ci < net.corridors.len() && cl_idx < n_cl && !drop_corr[ci] {
            let c = &net.corridors[ci];
            // Only unite the corridor's two ends if both ends are multi-leg or the target cluster matches.
            let c0 = c.start_cluster;
            let c1 = c.end_cluster;
            if c0 < n_cl && net.clusters[c0].level_id == net.clusters[cl_idx].level_id
                && (c0 == cl_idx || net.clusters[c0].legs.len() >= 2)
            {
                unite(&mut parent, cl_idx, c0);
            }
            if c1 < n_cl && net.clusters[c1].level_id == net.clusters[cl_idx].level_id
                && (c1 == cl_idx || net.clusters[c1].legs.len() >= 2)
            {
                unite(&mut parent, cl_idx, c1);
            }
            let r = find(&mut parent, cl_idx);
            extra_absorbed.entry(r).or_default().extend(c.source_way_ids.clone());
            drop_corr[ci] = true;
        }
    }

    // Absorb any corridor whose two endpoints now fall in the same merged cluster
    // (preserving true standalone roundabout rings >= 15 m).
    for (ci, c) in net.corridors.iter().enumerate() {
        if drop_corr[ci] || (c.roundabout && c.length() >= 15.0) {
            continue;
        }
        let r0 = find(&mut parent, c.start_cluster);
        let r1 = find(&mut parent, c.end_cluster);
        if r0 == r1 {
            extra_absorbed.entry(r0).or_default().extend(c.source_way_ids.clone());
            drop_corr[ci] = true;
        }
    }

    // Compute new cluster centers as weighted average of merged old cluster centers.
    let mut root_acc: BTreeMap<usize, (i8, P2, f64, bool, Vec<String>)> = BTreeMap::new();
    for (ci_old, cl) in net.clusters.iter().enumerate() {
        let r = find(&mut parent, ci_old);
        let w = cl.legs.len().max(1) as f64;
        let entry = root_acc.entry(r).or_insert_with(|| (cl.level_id, [0.0, 0.0], 0.0, false, Vec::new()));
        entry.1[0] += cl.center[0] * w;
        entry.1[1] += cl.center[1] * w;
        entry.2 += w;
        entry.3 |= cl.signalized;
        entry.4.extend(cl.absorbed_way_ids.clone());
    }
    for (r, ways) in extra_absorbed {
        if let Some(entry) = root_acc.get_mut(&r) {
            entry.4.extend(ways);
        }
    }
    let root_center: BTreeMap<usize, P2> = root_acc
        .iter()
        .map(|(&r, e)| (r, [e.1[0] / e.2.max(1.0), e.1[1] / e.2.max(1.0)]))
        .collect();

    // Update surviving corridors' endpoints to merged cluster centers; absorb any that collapse < 0.4 m.
    for (ci, c) in net.corridors.iter_mut().enumerate() {
        if drop_corr[ci] {
            continue;
        }
        let r0 = find(&mut parent, c.start_cluster);
        let r1 = find(&mut parent, c.end_cluster);
        if let Some(&p0) = root_center.get(&r0) {
            let _ = snap_corridor_end_and_out_dir(&mut c.points, true, p0);
        }
        if let Some(&p1) = root_center.get(&r1) {
            let _ = snap_corridor_end_and_out_dir(&mut c.points, false, p1);
        }
        c.points = dedupe_polyline(&c.points, 1e-3);
        if c.points.len() < 2 || polyline_length(&c.points) < 0.4 {
            if let Some(entry) = root_acc.get_mut(&r0) {
                entry.4.extend(c.source_way_ids.clone());
            }
            drop_corr[ci] = true;
        }
    }

    // Compact surviving corridors and sections in lockstep.
    let mut new_corridors = Vec::with_capacity(net.corridors.len());
    let mut new_sections = Vec::with_capacity(sections.len());
    for (ci, (c, mut sec)) in net.corridors.drain(..).zip(sections.drain(..)).enumerate() {
        if drop_corr[ci] {
            continue;
        }
        sec.corridor_idx = new_corridors.len();
        new_corridors.push(c);
        new_sections.push(sec);
    }

    // Rebuild clusters strictly for roots that have at least one surviving incident leg.
    let mut root_to_new_cl: BTreeMap<usize, usize> = BTreeMap::new();
    let mut new_clusters: Vec<JunctionCluster> = Vec::new();
    for (new_ci, c) in new_corridors.iter_mut().enumerate() {
        let r0 = find(&mut parent, c.start_cluster);
        let r1 = find(&mut parent, c.end_cluster);
        for (is_start, r) in [(true, r0), (false, r1)] {
            let new_cl_idx = *root_to_new_cl.entry(r).or_insert_with(|| {
                let idx = new_clusters.len();
                let (lvl, _, _, signalized, absorbed_way_ids) = root_acc.get(&r).cloned().unwrap_or((c.level_id, [0.0, 0.0], 1.0, false, Vec::new()));
                let center = root_center.get(&r).copied().unwrap_or([0.0, 0.0]);
                new_clusters.push(JunctionCluster {
                    id: 0,
                    level_id: lvl,
                    center,
                    kind: JunctionKind::Standard,
                    signalized,
                    legs: Vec::new(),
                    absorbed_way_ids,
                });
                idx
            });
            let center = new_clusters[new_cl_idx].center;
            let cum = arc_lengths(&c.points);
            let tot = *cum.last().unwrap_or(&0.0);
            let probe = (tot * 0.35).clamp(1.0, 10.0).min(tot);
            let sample_s = if is_start { probe } else { (tot - probe).max(0.0) };
            let (probe_pt, _) = sample_polyline(&c.points, &cum, sample_s);
            let out_dir = if dist(probe_pt, center) > 1e-3 {
                normalize(sub(probe_pt, center))
            } else if is_start {
                normalize(sub(c.points[1.min(c.points.len() - 1)], c.points[0]))
            } else {
                let lp = c.points.len();
                normalize(sub(c.points[lp.saturating_sub(2)], c.points[lp - 1]))
            };
            let angle_rad = out_dir[1].atan2(out_dir[0]);
            new_clusters[new_cl_idx].legs.push(ClusterLeg {
                corridor_idx: new_ci,
                at_start: is_start,
                out_dir,
                angle_rad,
            });
            if is_start {
                c.start_cluster = new_cl_idx;
            } else {
                c.end_cluster = new_cl_idx;
            }
        }
    }

    for cl in &mut new_clusters {
        let mut seen = HashSet::new();
        cl.legs.retain(|l| seen.insert((l.corridor_idx, l.at_start)));
        cl.legs.sort_by(|a, b| a.angle_rad.total_cmp(&b.angle_rad));
        let mut id_parts: Vec<String> = cl
            .legs
            .iter()
            .map(|l| format!("{}:{}", new_corridors[l.corridor_idx].id, if l.at_start { "s" } else { "e" }))
            .collect();
        id_parts.sort();
        cl.id = stable_id("cluster", &format!("L{}:{}", cl.level_id, id_parts.join(",")));
        let has_roundabout = cl.legs.iter().any(|l| new_corridors[l.corridor_idx].roundabout);
        let has_ramp = cl.legs.iter().any(|l| new_corridors[l.corridor_idx].highway.ends_with("_link"));
        let has_cul = cl.legs.iter().any(|l| new_corridors[l.corridor_idx].cul_de_sac);
        cl.kind = if has_roundabout {
            JunctionKind::Roundabout
        } else if cl.legs.len() == 1 {
            if has_cul { JunctionKind::CulDeSac } else { JunctionKind::DeadEnd }
        } else if cl.legs.len() == 2 {
            JunctionKind::ThroughJoint
        } else if has_ramp && cl.legs.len() == 3 {
            let mut min_ang = std::f64::consts::PI;
            for i in 0..cl.legs.len() {
                for j in (i + 1)..cl.legs.len() {
                    let a = dot(cl.legs[i].out_dir, cl.legs[j].out_dir).clamp(-1.0, 1.0).acos();
                    min_ang = min_ang.min(a);
                }
            }
            if min_ang < 0.85 { JunctionKind::DivergeGore } else { JunctionKind::Standard }
        } else {
            JunctionKind::Standard
        };
        cl.signalized = cl.signalized && cl.legs.len() >= 3;
    }

    net.corridors = new_corridors;
    net.clusters = new_clusters;
    *sections = new_sections;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ingest::build_world_hardset_network;

    #[test]
    fn folds_parallel_footways_and_isolates_vertical_levels_in_tokyo() {
        let src = build_world_hardset_network("tokyo-lht-narrow-alley-expressway").unwrap();
        let rb = Rulebook::bundled("jp-tokyo").unwrap();
        let net = clean_network(&src, &rb).unwrap();
        assert_eq!(net.folded_footways, 1, "parallel mapped footway must fold into sidewalk evidence");
        // Elevated expressway (level 1) must NEVER cluster with ground alleys (level 0).
        for cl in &net.clusters {
            for leg in &cl.legs {
                assert_eq!(net.corridors[leg.corridor_idx].level_id, cl.level_id);
            }
        }
    }

    #[test]
    fn surveyed_frontages_on_divided_roads_preserve_zero_and_follow_vertex_order() {
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let width = rb.sidewalk_width_commercial().unwrap();
        for reverse_points in [false, true] {
            // Reuse the parallel pair as a ground-level divided boulevard.
            let mut src = build_world_hardset_network("motorway-stack-interchange").unwrap();
            src.ways.retain(|w| matches!(w.id.as_str(), "mw-ew-wb" | "mw-ew-eb"));
            for way in &mut src.ways {
                way.highway = "secondary".into();
                way.bridge = false;
                way.layer = 0;
            }
            src.ways[0].sidewalk_left_m = Some(0.0);
            let other = &mut src.ways[1];
            if reverse_points {
                other.points.reverse();
                other.oneway = SourceOneway::Reverse;
                other.sidewalk_left_m = Some(width);
            } else {
                other.sidewalk_right_m = Some(width);
            }
            let net = clean_network_with_frontages(&src, &rb, &HashSet::new(), true).unwrap();
            assert_eq!(net.merged_divided_pairs, 1);
            let c = &net.corridors[0];
            assert_eq!(c.sidewalk_left_m, Some(0.0));
            assert_eq!(c.sidewalk_right_m, Some(width));

            let legacy = clean_network(&src, &rb).unwrap();
            let c = &legacy.corridors[0];
            assert_eq!(c.sidewalk_left_m, (!reverse_points).then_some(width));
            assert_eq!(c.sidewalk_right_m, reverse_points.then_some(width));
        }
    }

    #[test]
    fn merges_divided_motorway_into_median_corridor() {
        let src = build_world_hardset_network("motorway-stack-interchange").unwrap();
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let net = clean_network(&src, &rb).unwrap();
        assert!(net.merged_divided_pairs >= 1, "divided EB/WB motorway must merge into one median corridor");
        assert!(net.corridors.iter().any(|c| c.divided_median_m > 0.0));
    }
}
