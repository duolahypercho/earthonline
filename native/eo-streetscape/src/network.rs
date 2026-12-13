//! S1 Network Cleanup:
//! - Canonical sorted way-ID processing & tile-origin-invariant 64-bit stable IDs.
//! - Merge parallel opposite-direction divided carriageways into single median corridors
//!   (reconnecting both endpoint AND interior T-junction / ramp anchors cleanly).
//! - Fold parallel mapped footways & cycleways into sidewalk/bikeway evidence.
//! - Split ways crossing at the same `level_id` without a shared node.
//! - 5-condition safe auto-merge for converging near-miss `DeadEnd -> carriageway` kerb gaps
//!   (`<= 4.5 m`) and facing `deg1-to-deg1` pairs (`<= 6.0 m`), strictly preserving genuine
//!   cul-de-sacs, `noexit` ways, building-separated courts, hillside cliffs, cross-modal
//!   boundaries, and parallel frontage roads.
//! - Generalized `LevelSeam` welding across ALL adjacent-level touchdowns (`|L_a - L_b| == 1`
//!   within `3.0 m`), including 3+-leg ground junctions and mid-block T-touchdowns.
//! - Preservation of `SlipLaneTriangle` (pork-chop) and `DivergingDiamond` (DDI) geometry.
//! - Phase I O(V + E) planar half-edge cycle face enclosure IDs for tile-border S4 invariance.

use crate::geom2d::{
    BBoxItem, P2, SpatialIndex2D, arc_lengths, bbox, cross, dedupe_polyline, dist, dot,
    intersect_lines, intersect_segments, normalize, point_in_polygon, polyline_length,
    project_point_to_polyline, sample_polyline, signed_area, slice_polyline, sub,
};
use crate::heights::ElevationSampler;
use crate::ingest::{
    LaneRoleHint, ParkingSideHint, PlacementHint, ProvenanceKind, RailwayKind, SourceNetwork,
    SourceOneway, SourceWay, TaperHintKind,
};
use crate::section::WayWidthParams;
use crate::stable_id;
use anyhow::Result;
use eo_data::standards::Rulebook;
use eo_data::street_contract::{BikeSeparationKind, RoundaboutKind};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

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
    SlipLaneTriangle,
    DivergingDiamond,
    LevelTransition,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LevelSeamKind {
    RampTouchdown,
    BridgeAbutment,
    TunnelPortal,
}

/// Authoritative cross-level weld linking two adjacent vertical levels (`|L_a - L_b| == 1`)
/// at a ramp touchdown, bridge abutment, or tunnel portal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelSeam {
    pub id: u64,
    /// Anchor cluster closer to ground level (`L0` for `L1<->L0`/`L-1<->L0`, `L1` for `L2<->L1`).
    pub cluster_idx: usize,
    /// Cluster on the higher vertical level (`upper_level = lower_level + 1`).
    pub upper_cluster_idx: usize,
    /// Cluster on the lower vertical level.
    pub lower_cluster_idx: usize,
    pub upper_corridor_idx: usize,
    pub lower_corridor_idx: usize,
    pub upper_at_start: bool,
    pub lower_at_start: bool,
    pub upper_level: i8,
    pub lower_level: i8,
    pub pos: P2,
    pub kind: LevelSeamKind,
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
    /// Effective vertical levels at `[start, end]` after `LevelSeam` touchdown welding.
    #[serde(default)]
    pub end_levels: [i8; 2],
    pub oneway: SourceOneway,
    pub lanes: Option<u32>,
    pub lanes_forward: Option<u32>,
    pub lanes_backward: Option<u32>,
    #[serde(default)]
    pub lanes_both_ways: Option<u32>,
    #[serde(default)]
    pub turn_lanes_forward: Vec<LaneRoleHint>,
    #[serde(default)]
    pub turn_lanes_backward: Vec<LaneRoleHint>,
    #[serde(default)]
    pub placement: PlacementHint,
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
    #[serde(default)]
    pub bike_sep_left: BikeSeparationKind,
    #[serde(default)]
    pub bike_sep_right: BikeSeparationKind,
    #[serde(default)]
    pub bike_two_way_left: bool,
    #[serde(default)]
    pub bike_two_way_right: bool,
    #[serde(default)]
    pub bike_green: bool,
    #[serde(default, skip_serializing_if = "crate::ingest::no_tracks")]
    pub kerbside_tracks: [Option<crate::ingest::KerbsideTrack>; 2],
    pub bus_lane: bool,
    #[serde(default)]
    pub bus_bay_left: bool,
    #[serde(default)]
    pub bus_bay_right: bool,
    #[serde(default)]
    pub floating_bus_island_left: bool,
    #[serde(default)]
    pub floating_bus_island_right: bool,
    pub parking_left: ParkingSideHint,
    pub parking_right: ParkingSideHint,
    #[serde(default)]
    pub parking_back_in_left: bool,
    #[serde(default)]
    pub parking_back_in_right: bool,
    pub maxspeed_mps: Option<f64>,
    pub roundabout: bool,
    #[serde(default)]
    pub roundabout_kind: RoundaboutKind,
    pub stairway: bool,
    pub shared_plaza: bool,
    pub cul_de_sac: bool,
    #[serde(default)]
    pub noexit: bool,
    #[serde(default)]
    pub bulbout_start: bool,
    #[serde(default)]
    pub bulbout_end: bool,
    #[serde(default)]
    pub refuge_island: bool,
    #[serde(default)]
    pub raised_crosswalk: bool,
    #[serde(default)]
    pub railway: Option<RailwayKind>,
    #[serde(default)]
    pub maxheight_m: Option<f64>,
    #[serde(default)]
    pub turn_on_red_prohibited: bool,
    #[serde(default)]
    pub drive_through: bool,
    #[serde(default)]
    pub ramp_meter: bool,
    #[serde(default)]
    pub over_cut: bool,
    #[serde(default)]
    pub is_switchback: bool,
    pub taper_hint: TaperHintKind,
    #[serde(default)]
    pub surface: Option<String>,
    #[serde(default)]
    pub sidewalk_surface: Option<String>,
    #[serde(default)]
    pub kerb_material: Option<String>,
    #[serde(default)]
    pub smoothness: Option<String>,
    /// Data provenance of the primary source way(s) feeding this corridor.
    #[serde(default)]
    pub provenance: ProvenanceKind,
    /// True when this corridor's geometry or cross-section was inferred/modified by S1 topology
    /// (divided-road merge, multiway boulevard inference, folded footway, or auto-merged gap).
    #[serde(default)]
    pub topology_inferred: bool,
    /// True when any source way carried explicit OSM width/lane/mode/surface tags beyond highway class.
    #[serde(default)]
    pub has_explicit_osm_tags: bool,
    /// True when an explicit region override entry matched this corridor's source way(s).
    #[serde(default)]
    pub has_override: bool,
    pub points: Vec<P2>,
    pub start_cluster: usize,
    pub end_cluster: usize,
}

impl Corridor {
    pub fn length(&self) -> f64 {
        polyline_length(&self.points)
    }

    pub fn is_motorway_or_ramp(&self) -> bool {
        matches!(
            self.highway.as_str(),
            "motorway" | "motorway_link" | "trunk" | "trunk_link"
        )
    }

    pub fn is_pedestrian_only(&self) -> bool {
        matches!(
            self.highway.as_str(),
            "footway" | "path" | "pedestrian" | "steps"
        )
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
    #[serde(default)]
    pub level_seams: Vec<LevelSeam>,
    #[serde(default)]
    pub auto_merged_gaps: usize,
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

fn norm_way_name(s: &str) -> String {
    let t = s.trim().to_ascii_lowercase();
    for suf in [" eb", " wb", " nb", " sb"] {
        if let Some(stripped) = t.strip_suffix(suf) {
            return stripped.trim().to_string();
        }
    }
    t
}

fn is_foldable_non_motor_way(hw: &str) -> bool {
    matches!(
        hw,
        "footway" | "path" | "cycleway" | "pedestrian" | "bridleway" | "track"
    )
}

pub(crate) fn is_motor_highway(hw: &str) -> bool {
    !matches!(
        hw,
        "footway" | "path" | "pedestrian" | "steps" | "cycleway" | "bridleway" | "track"
    )
}

fn is_motorway_class(hw: &str) -> bool {
    matches!(hw, "motorway" | "motorway_link")
}

fn is_local_minor_class(hw: &str) -> bool {
    matches!(
        hw,
        "residential" | "service" | "living_street" | "alley" | "unclassified"
    )
}

/// 5th auto-merge guard: motor-to-motor only; never merge pedestrian/footway/steps
/// with vehicle roads, nor motorway/motorway_link with residential/service/alley.
pub(crate) fn auto_merge_modal_compatible(hw_a: &str, hw_b: &str) -> bool {
    if !is_motor_highway(hw_a) || !is_motor_highway(hw_b) {
        return false;
    }
    if (is_motorway_class(hw_a) && is_local_minor_class(hw_b))
        || (is_motorway_class(hw_b) && is_local_minor_class(hw_a))
    {
        return false;
    }
    if (hw_a == "motorway"
        && !matches!(hw_b, "motorway" | "motorway_link" | "trunk" | "trunk_link"))
        || (hw_b == "motorway"
            && !matches!(hw_a, "motorway" | "motorway_link" | "trunk" | "trunk_link"))
    {
        return false;
    }
    true
}

/// 3rd auto-merge guard: verify segment `(p, q)` does not intersect or penetrate any
/// building footprint ring in `source.buildings` via `SpatialIndex2D`.
pub(crate) fn segment_occluded_by_buildings(
    p: P2,
    q: P2,
    buildings: &[Vec<P2>],
    bldg_index: &SpatialIndex2D,
) -> bool {
    if buildings.is_empty() || dist(p, q) < 1e-4 {
        return false;
    }
    let mn = [p[0].min(q[0]) - 0.05, p[1].min(q[1]) - 0.05];
    let mx = [p[0].max(q[0]) + 0.05, p[1].max(q[1]) + 0.05];
    let cands = bldg_index.query_aabb(mn, mx);
    if cands.is_empty() {
        return false;
    }
    let probes = [
        [p[0] + (q[0] - p[0]) * 0.25, p[1] + (q[1] - p[1]) * 0.25],
        [p[0] + (q[0] - p[0]) * 0.50, p[1] + (q[1] - p[1]) * 0.50],
        [p[0] + (q[0] - p[0]) * 0.75, p[1] + (q[1] - p[1]) * 0.75],
    ];
    for bi in cands {
        let ring = &buildings[bi];
        if ring.len() < 3 {
            continue;
        }
        if probes.iter().any(|&pr| point_in_polygon(pr, ring)) {
            return true;
        }
        for k in 0..ring.len() {
            let a = ring[k];
            let b = ring[(k + 1) % ring.len()];
            if intersect_segments(p, q, a, b, 1e-4).is_some() {
                return true;
            }
        }
    }
    false
}

/// 4th auto-merge guard: verify vertical terrain drop between `p` and `q` is grade-feasible.
pub(crate) fn grade_feasible(p: P2, q: P2, terrain: Option<&dyn ElevationSampler>) -> bool {
    let Some(t) = terrain else {
        return true;
    };
    let dy = (t.sample_ground(q[0], q[1]) - t.sample_ground(p[0], p[1])).abs();
    let d = dist(p, q);
    dy <= 2.5 || dy / d.max(0.5) <= 0.35
}

fn build_building_index(buildings: &[Vec<P2>]) -> SpatialIndex2D {
    let items: Vec<BBoxItem> = buildings
        .iter()
        .enumerate()
        .filter(|(_, r)| r.len() >= 3)
        .map(|(id, r)| {
            let (min, max) = bbox(r);
            BBoxItem { id, min, max }
        })
        .collect();
    SpatialIndex2D::bulk_load(items)
}

fn build_polyline_index<'a>(
    iter: impl Iterator<Item = (usize, &'a [P2])>,
) -> SpatialIndex2D {
    let items: Vec<BBoxItem> = iter
        .filter(|(_, pts)| pts.len() >= 2)
        .map(|(id, pts)| {
            let (min, max) = bbox(pts);
            BBoxItem { id, min, max }
        })
        .collect();
    SpatialIndex2D::bulk_load(items)
}

fn polylines_intersect(a: &[P2], b: &[P2]) -> bool {
    if a.len() < 2 || b.len() < 2 {
        return false;
    }
    for sa in a.windows(2) {
        for sb in b.windows(2) {
            // Strict interior crossing only: parallel opposite-direction divided carriageways
            // (e.g. Octavia Blvd at Fell St, Cesar Chavez at Hampshire St) legitimately meet at
            // a shared intersection endpoint and must NOT be treated as an X-crossover!
            if crate::geom2d::segments_strictly_cross(sa[0], sa[1], sb[0], sb[1], 1e-4) {
                return true;
            }
        }
    }
    false
}

/// Compute forward ray intersection `p + t * dir` (`t > 0`) against a polyline.
/// Returns closest positive hit `(q, s_on_poly, t_ray)`.
fn ray_intersect_polyline(p: P2, dir: P2, pts: &[P2], max_t: f64) -> Option<(P2, f64, f64)> {
    if pts.len() < 2 {
        return None;
    }
    let cum = arc_lengths(pts);
    let mut best: Option<(P2, f64, f64)> = None;
    for i in 0..pts.len() - 1 {
        let a = pts[i];
        let b = pts[i + 1];
        let ab = sub(b, a);
        if let Some((q, t_ray, u_seg)) = intersect_lines(p, dir, a, ab) {
            if t_ray > 1e-4 && t_ray <= max_t && (-1e-4..=1.0 + 1e-4).contains(&u_seg) {
                let u_clamped = u_seg.clamp(0.0, 1.0);
                let s = cum[i] + u_clamped * (cum[i + 1] - cum[i]);
                if best.is_none_or(|b_hit| t_ray < b_hit.2) {
                    best = Some((q, s, t_ray));
                }
            }
        }
    }
    best
}

/// Compute unit approach direction shooting OUT of endpoint `at_start` of `pts`
/// (i.e. opposite to the outgoing direction going back into the corridor).
fn endpoint_approach_dir(pts: &[P2], at_start: bool) -> P2 {
    if pts.len() < 2 {
        return [1.0, 0.0];
    }
    let cum = arc_lengths(pts);
    let tot = *cum.last().unwrap_or(&0.0);
    let p_end = if at_start { pts[0] } else { *pts.last().unwrap() };
    let probe = (tot * 0.35).clamp(1.0, 8.0).min(tot);
    let s_p = if at_start { probe } else { (tot - probe).max(0.0) };
    let (pt_far, _) = sample_polyline(pts, &cum, s_p);
    let out = if dist(pt_far, p_end) > 1e-4 {
        normalize(sub(pt_far, p_end))
    } else if at_start {
        normalize(sub(pts[1], pts[0]))
    } else {
        let n = pts.len();
        normalize(sub(pts[n - 2], pts[n - 1]))
    };
    [-out[0], -out[1]]
}

fn bike_sep_rank(k: BikeSeparationKind) -> u8 {
    match k {
        BikeSeparationKind::None => 0,
        BikeSeparationKind::Painted => 1,
        BikeSeparationKind::PaintedBuffer => 2,
        BikeSeparationKind::FlexPosts => 3,
        BikeSeparationKind::ConcreteCurb => 4,
        BikeSeparationKind::ParkingProtected => 5,
        BikeSeparationKind::SidewalkLevel => 6,
    }
}

fn combine_bike_sep(a: BikeSeparationKind, b: BikeSeparationKind) -> BikeSeparationKind {
    if bike_sep_rank(b) > bike_sep_rank(a) { b } else { a }
}

/// Canonical tile-origin-invariant 64-bit corridor ID derived strictly from canonical
/// sorted `source_way_ids`, `level_id`, and 5 cm quantized geometric endpoints/midpoint
/// (NEVER tile-halo `piece_k`).
fn corridor_stable_id(src_ids: &[String], level_id: i8, pts: &[P2]) -> u64 {
    let mut ids: Vec<&str> = src_ids.iter().map(|s| s.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    let p0 = pts.first().copied().unwrap_or([0.0, 0.0]);
    let p1 = pts.last().copied().unwrap_or([0.0, 0.0]);
    let cum = arc_lengths(pts);
    let tot = *cum.last().unwrap_or(&0.0);
    let (pm, _) = sample_polyline(pts, &cum, tot * 0.5);
    let q = |v: f64| -> i64 { (v * 20.0).round() as i64 };
    let key = format!(
        "L{}:{}:{},{}:{},{}:{},{}",
        level_id,
        ids.join("+"),
        q(p0[0]),
        q(p0[1]),
        q(pm[0]),
        q(pm[1]),
        q(p1[0]),
        q(p1[1]),
    );
    stable_id("corridor", &key)
}

/// Snap one end of a corridor polyline to `center`, strip any short backtracking fold
/// created when a merged cluster moves past an adjacent vertex, and compute the true
/// outgoing direction away from `center` along the corridor.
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

fn legacy_est_way_half_width(w: &SourceWay, lane_w: f64, parking_w: f64, gutter_w: f64) -> f64 {
    if let Some(wm) = w.width_m {
        if wm.is_finite() && wm > 1.0 {
            return wm * 0.5;
        }
    }
    let min_lanes = if w.oneway == SourceOneway::Both
        && is_motor_highway(&w.highway)
        && !matches!(w.highway.as_str(), "alley" | "living_street")
    {
        2
    } else {
        1
    };
    let lanes = w.lanes.unwrap_or(min_lanes).max(min_lanes) as f64;
    let park_extra = if w.parking_left != ParkingSideHint::None
        || w.parking_right != ParkingSideHint::None
    {
        parking_w
    } else {
        0.0
    };
    0.5 * lanes * lane_w + park_extra + gutter_w
}

/// Estimated carriageway half-widths `(half_left_m, half_right_m)` of a raw way from `Rulebook`
/// (exact S2 parity, zero hardcoded literals — used for S1 wide-section dead-end snapping).
fn est_way_half_widths(
    w: &SourceWay,
    divided_median_m: f64,
    wp: &WayWidthParams,
) -> (f64, f64) {
    wp.estimate_source_way_half_widths(w, divided_median_m)
}

fn est_way_half_width(w: &SourceWay, divided_median_m: f64, wp: &WayWidthParams) -> f64 {
    let (hl, hr) = est_way_half_widths(w, divided_median_m, wp);
    hl.max(hr)
}

fn combine_provenance(a: ProvenanceKind, b: ProvenanceKind) -> ProvenanceKind {
    let rank = |p: ProvenanceKind| -> u8 {
        match p {
            ProvenanceKind::Override => 4,
            ProvenanceKind::Survey => 3,
            ProvenanceKind::OsmTag => 2,
            ProvenanceKind::Rulebook => 1,
        }
    };
    if rank(a) >= rank(b) { a } else { b }
}

fn way_has_explicit_osm_tags(w: &SourceWay) -> bool {
    w.lanes.is_some()
        || w.lanes_forward.is_some()
        || w.lanes_backward.is_some()
        || w.lanes_both_ways.is_some()
        || !w.turn_lanes_forward.is_empty()
        || !w.turn_lanes_backward.is_empty()
        || w.width_m.is_some()
        || w.median_width_m.is_some()
        || w.sidewalk_left_m.is_some()
        || w.sidewalk_right_m.is_some()
        || w.oneway != SourceOneway::Both
        || w.bike_left
        || w.bike_right
        || w.bus_lane
        || w.parking_left != ParkingSideHint::None
        || w.parking_right != ParkingSideHint::None
        || w.maxspeed_mps.is_some()
        || w.railway.is_some()
        || w.surface.is_some()
        || w.sidewalk_surface.is_some()
        || w.kerb_material.is_some()
        || w.smoothness.is_some()
        || w.shared_plaza
        || w.stairway
        || w.roundabout
}

/// Project `pt` onto non-adjacent segments of self-way `pts` (excluding segments within
/// `min_arc_sep_m` along the polyline from the start/end tip `at_start`) so P-shaped self-looping
/// ways whose dead-end tip terminates near their own interior snap cleanly.
fn project_point_to_self_polyline(
    pt: P2,
    pts: &[P2],
    at_start: bool,
    min_arc_sep_m: f64,
) -> Option<(f64, f64, f64, P2)> {
    if pts.len() < 3 {
        return None;
    }
    let cum = arc_lengths(pts);
    let tot = *cum.last().unwrap_or(&0.0);
    if tot <= min_arc_sep_m + 1.0 {
        return None;
    }
    let mut best: Option<(f64, f64, f64, P2)> = None;
    for i in 0..(pts.len() - 1) {
        let s0 = cum[i];
        let s1 = cum[i + 1];
        if at_start && s1 <= min_arc_sep_m {
            continue;
        }
        if !at_start && (tot - s0) <= min_arc_sep_m {
            continue;
        }
        let a = pts[i];
        let b = pts[i + 1];
        let ab = sub(b, a);
        let l2 = ab[0] * ab[0] + ab[1] * ab[1];
        if l2 <= 1e-12 {
            continue;
        }
        let t = (((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1]) / l2).clamp(0.0, 1.0);
        let s_here = s0 + t * (s1 - s0);
        if at_start && s_here < min_arc_sep_m {
            continue;
        }
        if !at_start && (tot - s_here) < min_arc_sep_m {
            continue;
        }
        let q = [a[0] + ab[0] * t, a[1] + ab[1] * t];
        let d = dist(pt, q);
        let seg_len = l2.sqrt();
        let dir = [ab[0] / seg_len, ab[1] / seg_len];
        let signed_u = (pt[0] - q[0]) * (-dir[1]) + (pt[1] - q[1]) * dir[0];
        if best.is_none_or(|b_hit| d < b_hit.2) {
            best = Some((s_here, signed_u, d, q));
        }
    }
    best
}

/// Classify a 3-leg acute ramp gore as `MergeGore` (ramp flows INTO cluster) vs
/// `DivergeGore` (ramp flows OUT OF cluster).
fn classify_ramp_gore_kind(legs: &[ClusterLeg], corridors: &[Corridor]) -> JunctionKind {
    for l in legs {
        let c = &corridors[l.corridor_idx];
        if c.highway.ends_with("_link") {
            match c.oneway {
                SourceOneway::Forward => {
                    return if l.at_start {
                        JunctionKind::DivergeGore
                    } else {
                        JunctionKind::MergeGore
                    };
                }
                SourceOneway::Reverse => {
                    return if l.at_start {
                        JunctionKind::MergeGore
                    } else {
                        JunctionKind::DivergeGore
                    };
                }
                SourceOneway::Both => {}
            }
        }
    }
    // Fallback: inspect mainline oneway direction relative to the acute pair.
    let mut best_pair = (0usize, 1usize, std::f64::consts::PI);
    for i in 0..legs.len() {
        for j in (i + 1)..legs.len() {
            let a = dot(legs[i].out_dir, legs[j].out_dir)
                .clamp(-1.0, 1.0)
                .acos();
            if a < best_pair.2 {
                best_pair = (i, j, a);
            }
        }
    }
    let stem = 3usize.saturating_sub(best_pair.0 + best_pair.1).min(legs.len() - 1);
    let sc = &corridors[legs[stem].corridor_idx];
    match sc.oneway {
        SourceOneway::Forward => {
            if legs[stem].at_start {
                JunctionKind::MergeGore
            } else {
                JunctionKind::DivergeGore
            }
        }
        SourceOneway::Reverse => {
            if legs[stem].at_start {
                JunctionKind::DivergeGore
            } else {
                JunctionKind::MergeGore
            }
        }
        SourceOneway::Both => JunctionKind::DivergeGore,
    }
}

/// Run S1 Network Cleanup from S0 `SourceNetwork` using `Rulebook` parameters (zero literals).
pub fn clean_network(source: &SourceNetwork, rulebook: &Rulebook) -> Result<CleanedNetwork> {
    clean_network_full(source, rulebook, None, &HashSet::new(), true)
}

/// Run S1 Network Cleanup with an optional set of detected switchback `SourceWay` IDs
/// (empty when `--switchback-streets` is off, preserving exact previous behavior).
pub fn clean_network_with_switchbacks(
    source: &SourceNetwork,
    rulebook: &Rulebook,
    switchback_way_ids: &HashSet<String>,
) -> Result<CleanedNetwork> {
    clean_network_full(source, rulebook, None, switchback_way_ids, true)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn clean_network_with_frontages(
    source: &SourceNetwork,
    rulebook: &Rulebook,
    switchback_way_ids: &HashSet<String>,
    surveyed_frontages: bool,
) -> Result<CleanedNetwork> {
    clean_network_full_with_frontages(
        source,
        rulebook,
        None,
        switchback_way_ids,
        true,
        surveyed_frontages,
    )
}

/// Full S1 Network Cleanup with terrain-aware grade feasibility, switchback preservation,
/// and toggleable 5-condition safe auto-merge (`auto_merge_gaps`).
pub fn clean_network_full(
    source: &SourceNetwork,
    rulebook: &Rulebook,
    terrain: Option<&dyn ElevationSampler>,
    switchback_way_ids: &HashSet<String>,
    auto_merge_gaps: bool,
) -> Result<CleanedNetwork> {
    clean_network_full_with_frontages(
        source,
        rulebook,
        terrain,
        switchback_way_ids,
        auto_merge_gaps,
        false,
    )
}

pub(crate) fn clean_network_full_with_frontages(
    source: &SourceNetwork,
    rulebook: &Rulebook,
    terrain: Option<&dyn ElevationSampler>,
    switchback_way_ids: &HashSet<String>,
    auto_merge_gaps: bool,
    surveyed_frontages: bool,
) -> Result<CleanedNetwork> {
    let lane_w = rulebook.lane_width_urban()?;
    let parking_w = rulebook.parking_parallel_width()?;
    let gutter_w = rulebook.gutter_width()?;
    let walk_w = rulebook.sidewalk_width_commercial()?;
    let curb_h = rulebook.curb_height()?;
    let corner_r = rulebook.corner_radius_min()?;
    let width_params = WayWidthParams::from_rulebook(rulebook)?;

    // Thresholds derived strictly from rulebook dimensions.
    let footway_fold_max_dist = lane_w * 3.5 + walk_w * 2.5;
    let divided_merge_max_dist = lane_w * 4.5 + rulebook.twltl_width()?;
    let cluster_radius = (lane_w * 1.4 + curb_h * 4.0).max(2.5);
    let exact_node_tol = (curb_h * 2.3).clamp(0.30, 0.40);
    let bldg_index = build_building_index(&source.buildings);

    // 1. Separate vehicle/stair/plaza ways from candidate parallel footways/cycleways,
    //    then sort canonically by `(id, quantized endpoints)` so output is 100% order-invariant!
    let mut vehicle_ways: Vec<SourceWay> = Vec::new();
    let mut foot_ways: Vec<SourceWay> = Vec::new();
    for w in &source.ways {
        let pts = dedupe_polyline(&w.points, 1e-3);
        if pts.len() < 2 || polyline_length(&pts) < 0.05 {
            continue;
        }
        let mut w_clean = w.clone();
        w_clean.points = pts;
        if is_foldable_non_motor_way(&w_clean.highway)
            && !w_clean.stairway
            && !w_clean.shared_plaza
        {
            foot_ways.push(w_clean);
        } else {
            vehicle_ways.push(w_clean);
        }
    }
    let sort_key = |w: &SourceWay| -> (String, i64, i64, i64, i64) {
        let p0 = w.points.first().copied().unwrap_or([0.0, 0.0]);
        let p1 = w.points.last().copied().unwrap_or([0.0, 0.0]);
        (
            w.id.clone(),
            (p0[0] * 20.0).round() as i64,
            (p0[1] * 20.0).round() as i64,
            (p1[0] * 20.0).round() as i64,
            (p1[1] * 20.0).round() as i64,
        )
    };
    vehicle_ways.sort_by_cached_key(&sort_key);
    foot_ways.sort_by_cached_key(&sort_key);

    // 2. Fold parallel mapped footways & separated cycleways into sidewalk / bikeway evidence
    //    on their host vehicle ways using `SpatialIndex2D` (O(N log N)).
    let mut sidewalk_ev: Vec<SidewalkEvidence> = vec![
        SidewalkEvidence {
            left_present: false,
            right_present: false,
            folded_footway_ids: Vec::new(),
        };
        vehicle_ways.len()
    ];
    let v_index = build_polyline_index(vehicle_ways.iter().enumerate().map(|(i, w)| (i, w.points.as_slice())));
    let mut folded_footways = 0usize;
    let mut standalone_footways = Vec::new();
    for fw in foot_ways {
        let f_cum = arc_lengths(&fw.points);
        let (f_mid, f_dir) = sample_polyline(&fw.points, &f_cum, *f_cum.last().unwrap() * 0.5);
        let search_r = footway_fold_max_dist + walk_w + 4.0;
        let mut cands = v_index.query_aabb(
            [f_mid[0] - search_r, f_mid[1] - search_r],
            [f_mid[0] + search_r, f_mid[1] + search_r],
        );
        cands.sort_unstable();
        let mut best: Option<(usize, f64, f64)> = None;
        let mut near_any_vehicle = false;
        for vi in cands {
            let vw = &vehicle_ways[vi];
            if vw.layer != fw.layer {
                continue;
            }
            if let Some((s, signed_off, d, _)) = project_point_to_polyline(f_mid, &vw.points) {
                if d < legacy_est_way_half_width(vw, lane_w, parking_w, gutter_w) + walk_w {
                    near_any_vehicle = true;
                }
                if !vw.bridge && !vw.tunnel && d <= footway_fold_max_dist {
                    let v_cum = arc_lengths(&vw.points);
                    let (_, v_dir) = sample_polyline(&vw.points, &v_cum, s);
                    if dot(f_dir, v_dir).abs() >= 0.78 && best.is_none_or(|b| d < b.1) {
                        best = Some((vi, d, signed_off));
                    }
                }
            }
        }
        if let Some((vi, _, signed_off)) = best {
            if fw.highway == "cycleway" {
                if signed_off >= 0.0 {
                    vehicle_ways[vi].bike_right = true;
                    vehicle_ways[vi].bike_sep_right =
                        combine_bike_sep(vehicle_ways[vi].bike_sep_right, BikeSeparationKind::ConcreteCurb);
                } else {
                    vehicle_ways[vi].bike_left = true;
                    vehicle_ways[vi].bike_sep_left =
                        combine_bike_sep(vehicle_ways[vi].bike_sep_left, BikeSeparationKind::ConcreteCurb);
                }
                vehicle_ways[vi].bike_separated = true;
            } else if signed_off >= 0.0 {
                sidewalk_ev[vi].right_present = true;
            } else {
                sidewalk_ev[vi].left_present = true;
            }
            sidewalk_ev[vi].folded_footway_ids.push(fw.id);
            folded_footways += 1;
        } else if !near_any_vehicle {
            standalone_footways.push(fw);
        } else {
            folded_footways += 1;
        }
    }

    // 2.5 Pre-split longer parallel opposite one-way ways at the projected endpoints of
    //     shorter same-name opposite one-way ways (preserving original base `w.id`!).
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
            let travel_i = if wi.oneway == SourceOneway::Reverse {
                [-di[0], -di[1]]
            } else {
                di
            };
            let bi = v_bboxes[i];
            let mut cands = v_index.query_aabb(
                [bi.0[0] - divided_merge_max_dist, bi.0[1] - divided_merge_max_dist],
                [bi.1[0] + divided_merge_max_dist, bi.1[1] + divided_merge_max_dist],
            );
            cands.sort_unstable();
            for j in cands {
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
                let cj = arc_lengths(&wj.points);
                let len_j = *cj.last().unwrap_or(&0.0);
                if len_j <= len_i * 1.25 {
                    continue;
                }
                let Some((sm, _, dm, _)) = project_point_to_polyline(mi, &wj.points) else {
                    continue;
                };
                if dm < 0.5 || dm > divided_merge_max_dist {
                    continue;
                }
                let (_, dj) = sample_polyline(&wj.points, &cj, sm);
                let travel_j = if wj.oneway == SourceOneway::Reverse {
                    [-dj[0], -dj[1]]
                } else {
                    dj
                };
                if dot(travel_i, travel_j) > -0.85 {
                    continue;
                }
                let p_start = wi.points[0];
                let p_end = *wi.points.last().unwrap();
                let Some((s0, _, d0, _)) = project_point_to_polyline(p_start, &wj.points) else {
                    continue;
                };
                let Some((s1, _, d1, _)) = project_point_to_polyline(p_end, &wj.points) else {
                    continue;
                };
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
                } else if matches!(
                    wi.highway.as_str(),
                    "primary" | "secondary" | "trunk" | "motorway"
                ) {
                    // Handle staggered overlapping opposite one-way divided arterial segments
                    // (e.g. Cesar Chavez EB/WB under US-101 where one carriageway splits at an
                    // intermediate off-ramp node): pre-split at interior endpoint projections.
                    for (sp, dp) in [(s0, d0), (s1, d1)] {
                        if dp <= divided_merge_max_dist * 1.35 && sp > 1.5 && sp < len_j - 1.5 {
                            pre_splits[j].push(sp);
                        }
                    }
                    for &ep in &[wj.points[0], *wj.points.last().unwrap()] {
                        if let Some((si_p, _, di_p, _)) = project_point_to_polyline(ep, &wi.points) {
                            if di_p <= divided_merge_max_dist * 1.35 && si_p > 1.5 && si_p < len_i - 1.5 {
                                pre_splits[i].push(si_p);
                            }
                        }
                    }
                }
            }
        }
        let mut split_vways: Vec<SourceWay> = Vec::with_capacity(vehicle_ways.len());
        let mut split_ev: Vec<SidewalkEvidence> = Vec::with_capacity(sidewalk_ev.len());
        for (idx, (w, ev)) in vehicle_ways
            .into_iter()
            .zip(sidewalk_ev.into_iter())
            .enumerate()
        {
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
                        // Keep canonical base `w.id` (NEVER append halo-dependent `#ps{seg_i}`)!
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
    let v_index2 = build_polyline_index(
        vehicle_ways
            .iter()
            .enumerate()
            .map(|(i, w)| (i, w.points.as_slice())),
    );
    let mut used = vec![false; vehicle_ways.len()];
    let mut merged_ways: Vec<(SourceWay, Vec<String>, f64, SidewalkEvidence)> = Vec::new();
    let mut is_merged_divided: Vec<bool> = Vec::new();
    let mut divided_end_anchors: Vec<(i8, P2, P2, usize)> = Vec::new();
    // Preserve original polylines `(layer, wi_pts, wj_pts, merged_idx, sep_m)` so Step 3b
    // reconnects INTERIOR T-junctions & ramps that originally touched `wi` or `wj`!
    let mut divided_pair_geoms: Vec<(i8, Vec<P2>, Vec<P2>, usize, f64)> = Vec::new();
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
            let mut cands = v_index2.query_aabb(
                [bi.0[0] - divided_merge_max_dist, bi.0[1] - divided_merge_max_dist],
                [bi.1[0] + divided_merge_max_dist, bi.1[1] + divided_merge_max_dist],
            );
            cands.sort_unstable();
            for j in cands {
                if j <= i || used[j] {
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
                if norm_way_name(&wi.name).is_empty()
                    || norm_way_name(&wi.name) != norm_way_name(&wj.name)
                {
                    continue;
                }
                // Never merge two crossing opposite one-way roadways (Diverging Diamond X-crossover!),
                // a closed 2-end turnaround teardrop, OR a V-shaped Y-fork / roundabout splitter
                // triangle (where two ways meet at 1 vertex and flare apart linearly rather than
                // running parallel at constant separation like Octavia Blvd south of Fell St!).
                let shared_ends = [wi.points[0], *wi.points.last().unwrap()]
                    .iter()
                    .filter(|&&ea| {
                        [wj.points[0], *wj.points.last().unwrap()]
                            .iter()
                            .any(|&eb| dist(ea, eb) <= 0.1)
                    })
                    .count();
                if shared_ends >= 2 || polylines_intersect(&wi.points, &wj.points) {
                    continue;
                }
                if shared_ends == 1 {
                    let p25 = sample_polyline(&wi.points, &ci, li * 0.25).0;
                    let p75 = sample_polyline(&wi.points, &ci, li * 0.75).0;
                    let d25 = project_point_to_polyline(p25, &wj.points).map_or(0.0, |v| v.2);
                    let d75 = project_point_to_polyline(p75, &wj.points).map_or(0.0, |v| v.2);
                    let d_lo = d25.min(d75);
                    let d_hi = d25.max(d75);
                    if li < 30.0 || d_hi < 2.5 || d_lo < 0.75 * d_hi {
                        continue;
                    }
                }
                if let Some((sj, _, d, _)) = project_point_to_polyline(mi, &wj.points) {
                    if d > 0.5 && d <= divided_merge_max_dist {
                        let cj = arc_lengths(&wj.points);
                        let len_i = polyline_length(&wi.points);
                        let len_j = *cj.last().unwrap_or(&0.0);
                        let len_ratio = if len_j > 1e-3 { len_i / len_j } else { 999.0 };
                        let e_same = dist(wi.points[0], wj.points[0]) <= divided_merge_max_dist * 1.5
                            && dist(*wi.points.last().unwrap(), *wj.points.last().unwrap())
                                <= divided_merge_max_dist * 1.5;
                        let e_opp = dist(wi.points[0], *wj.points.last().unwrap())
                            <= divided_merge_max_dist * 1.5
                            && dist(*wi.points.last().unwrap(), wj.points[0])
                                <= divided_merge_max_dist * 1.5;
                        let e_ok = e_same || e_opp;
                        let (_, dj) = sample_polyline(&wj.points, &cj, sj);
                        let travel_i = if wi.oneway == SourceOneway::Reverse {
                            [-di[0], -di[1]]
                        } else {
                            di
                        };
                        let travel_j = if wj.oneway == SourceOneway::Reverse {
                            [-dj[0], -dj[1]]
                        } else {
                            dj
                        };
                        if (0.70..=1.43).contains(&len_ratio)
                            && e_ok
                            && dot(travel_i, travel_j) <= -0.85
                            && paired.is_none_or(|p| d < p.1)
                        {
                            paired = Some((j, d));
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
            if comb.turn_lanes_backward.is_empty() && !wj.turn_lanes_forward.is_empty() {
                comb.turn_lanes_backward = wj.turn_lanes_forward.clone();
            }
            let w_i = wi.width_m.unwrap_or((lf as f64) * lane_w);
            let w_j = wj.width_m.unwrap_or((lb as f64) * lane_w);
            let raw_gap = sep_m - 0.5 * (w_i + w_j);
            let min_phys_median = if matches!(
                wi.highway.as_str(),
                "motorway" | "trunk" | "primary" | "secondary"
            ) {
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
            comb.bike_left = wi.bike_left || wj.bike_right;
            comb.bike_right = wi.bike_right || wj.bike_left;
            comb.bike_separated = wi.bike_separated || wj.bike_separated;
            comb.bike_sep_left = combine_bike_sep(wi.bike_sep_left, wj.bike_sep_right);
            comb.bike_sep_right = combine_bike_sep(wi.bike_sep_right, wj.bike_sep_left);
            comb.bike_two_way_left = wi.bike_two_way_left || wj.bike_two_way_right;
            comb.bike_two_way_right = wi.bike_two_way_right || wj.bike_two_way_left;
            comb.bike_green = wi.bike_green || wj.bike_green;
            comb.bus_lane = wi.bus_lane || wj.bus_lane;
            comb.bus_bay_left = wi.bus_bay_left || wj.bus_bay_right;
            comb.bus_bay_right = wi.bus_bay_right || wj.bus_bay_left;
            comb.floating_bus_island_left =
                wi.floating_bus_island_left || wj.floating_bus_island_right;
            comb.floating_bus_island_right =
                wi.floating_bus_island_right || wj.floating_bus_island_left;
            if comb.parking_left == ParkingSideHint::None {
                comb.parking_left = wj.parking_right;
            }
            if comb.parking_right == ParkingSideHint::None {
                comb.parking_right = wj.parking_left;
            }
            comb.parking_back_in_left = wi.parking_back_in_left || wj.parking_back_in_right;
            comb.parking_back_in_right = wi.parking_back_in_right || wj.parking_back_in_left;
            comb.noexit = wi.noexit || wj.noexit;
            comb.refuge_island = wi.refuge_island || wj.refuge_island;
            comb.raised_crosswalk = wi.raised_crosswalk || wj.raised_crosswalk;
            comb.railway = wi.railway.or(wj.railway);
            comb.maxheight_m = match (wi.maxheight_m, wj.maxheight_m) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            comb.turn_on_red_prohibited = wi.turn_on_red_prohibited || wj.turn_on_red_prohibited;
            comb.ramp_meter = wi.ramp_meter || wj.ramp_meter;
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
            comb.provenance = combine_provenance(wi.provenance, wj.provenance);
            let mut ev = sidewalk_ev[i].clone();
            ev.left_present |= sidewalk_ev[j].left_present;
            ev.right_present |= sidewalk_ev[j].right_present;
            ev.folded_footway_ids
                .extend(sidewalk_ev[j].folded_footway_ids.clone());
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
                    let target = if dist(orig_end, c_s) <= dist(orig_end, c_e) {
                        c_s
                    } else {
                        c_e
                    };
                    if dist(orig_end, target) > curb_h {
                        divided_end_anchors.push((comb.layer, orig_end, target, merged_idx));
                    }
                }
                divided_pair_geoms.push((
                    comb.layer,
                    wi.points.clone(),
                    wj.points.clone(),
                    merged_idx,
                    sep_m,
                ));
            }
            let mut src_ids = vec![wi.id.clone(), wj.id.clone()];
            src_ids.sort();
            src_ids.dedup();
            merged_ways.push((comb, src_ids, median_w, ev));
            is_merged_divided.push(true);
        } else {
            let median_w = wi.median_width_m.unwrap_or(0.0);
            merged_ways.push((
                wi.clone(),
                vec![wi.id.clone()],
                median_w,
                sidewalk_ev[i].clone(),
            ));
            is_merged_divided.push(false);
        }
    }

    // 3a. Multiway boulevard geometry preservation (universal geometric detection, zero city names):
    //     When a merged 2-way multi-lane arterial (`>= 4` lanes) is flanked closely on BOTH left
    //     and right sides by parallel 1-way frontage/access lanes (`<= 2` lanes, e.g. Octavia Blvd
    //     center 2+2 flanked by raised planted side medians and outer frontage lanes), strip
    //     curbside parking from the central throughway and the median-facing side of BOTH flanking
    //     frontage lanes, clear phantom center-median width bloat, and budget carriageway widths
    //     strictly from `Rulebook` so twin raised planted side medians survive continuous & wide!
    let mut multiway_inferred = vec![false; merged_ways.len()];
    {
        let mw_search_max = divided_merge_max_dist * 1.35;
        let mw_search_min = lane_w * 2.0;
        let min_side_med = rulebook.pedestrian_refuge_min_width()?.min_width_m
            + 2.0 * curb_h
            + rulebook.sidewalk_furnishing_min()?;
        let fw_min_half = 0.5 * (lane_w + parking_w) + gutter_w;
        // `(ci, d_min_to_frontages)`
        let mut center_updates: Vec<(usize, f64)> = Vec::new();
        // `(fi, clear_left, d_to_center, ci)`
        let mut frontage_updates: Vec<(usize, bool, f64, usize)> = Vec::new();
        for ci in 0..merged_ways.len() {
            let cw = &merged_ways[ci].0;
            if !is_merged_divided[ci]
                || cw.oneway != SourceOneway::Both
                || cw.lanes.unwrap_or(0) < 4
                || !matches!(cw.highway.as_str(), "primary" | "secondary" | "trunk")
                || cw.points.len() < 2
            {
                continue;
            }
            let c_cum = arc_lengths(&cw.points);
            let c_len = *c_cum.last().unwrap_or(&0.0);
            if c_len < 12.0 {
                continue;
            }
            let (c_mid, c_dir) = sample_polyline(&cw.points, &c_cum, c_len * 0.5);
            let mut left_frontages: Vec<(usize, bool, f64)> = Vec::new();
            let mut right_frontages: Vec<(usize, bool, f64)> = Vec::new();
            for fi in 0..merged_ways.len() {
                if fi == ci || is_merged_divided[fi] {
                    continue;
                }
                let fw = &merged_ways[fi].0;
                if fw.layer != cw.layer
                    || fw.oneway == SourceOneway::Both
                    || fw.lanes.unwrap_or(1) > 2
                    || !matches!(fw.highway.as_str(), "residential" | "unclassified" | "tertiary" | "service")
                    || fw.points.len() < 2
                {
                    continue;
                }
                let f_cum = arc_lengths(&fw.points);
                let f_len = *f_cum.last().unwrap_or(&0.0);
                if f_len < 12.0 {
                    continue;
                }
                let (f_mid, f_dir) = sample_polyline(&fw.points, &f_cum, f_len * 0.5);
                if dot(c_dir, f_dir).abs() < 0.85 {
                    continue;
                }
                if let Some((s_proj, signed_off, d, _)) = project_point_to_polyline(f_mid, &cw.points) {
                    if s_proj >= 0.0
                        && s_proj <= c_len
                        && d >= mw_search_min
                        && d <= mw_search_max
                    {
                        // Determine which side of `fw` faces the central boulevard `cw`.
                        let c_on_fw = project_point_to_polyline(c_mid, &fw.points)
                            .map(|(_, off, _, _)| off < 0.0)
                            .unwrap_or(false);
                        if signed_off < 0.0 {
                            left_frontages.push((fi, c_on_fw, d));
                        } else {
                            right_frontages.push((fi, c_on_fw, d));
                        }
                    }
                }
            }
            if !left_frontages.is_empty() && !right_frontages.is_empty() {
                let d_min = left_frontages
                    .iter()
                    .chain(right_frontages.iter())
                    .map(|&(_, _, d)| d)
                    .fold(f64::INFINITY, f64::min);
                center_updates.push((ci, d_min));
                for (fi, c_is_left_of_fw, d) in left_frontages.into_iter().chain(right_frontages) {
                    frontage_updates.push((fi, c_is_left_of_fw, d, ci));
                }
            }
        }
        let mut center_eff_half: HashMap<usize, f64> = HashMap::new();
        for (ci, d_min) in center_updates {
            multiway_inferred[ci] = true;
            merged_ways[ci].0.parking_left = ParkingSideHint::None;
            merged_ways[ci].0.parking_right = ParkingSideHint::None;
            // Multiway boulevard central throughways flanked on both sides by raised planted side
            // medians and frontage roads use a flush double-yellow centerline unless the merged
            // gap exceeds 1.5x urban lane width (e.g. Octavia Blvd 2+2 central roadway).
            if merged_ways[ci].2 < lane_w * 1.5 {
                merged_ways[ci].2 = 0.0;
                // Clear the phantom `sep_m + 0.5*(w_i+w_j)` width override from Step 3 which
                // included the now-zeroed center median gap!
                merged_ways[ci].0.width_m = None;
            }
            let cw_budget_half = (d_min - fw_min_half - min_side_med).max(lane_w * 2.0 + gutter_w);
            let cur_cw_half = est_way_half_width(&merged_ways[ci].0, merged_ways[ci].2, &width_params);
            if cur_cw_half > cw_budget_half + 0.05 {
                // Keep balanced 2+2 throughway lanes inside the central curb-to-curb budget so
                // neither flanking planted side median is pinched or swallowed!
                if merged_ways[ci].2 <= 0.05 && merged_ways[ci].0.lanes.unwrap_or(4) > 4 {
                    merged_ways[ci].0.lanes = Some(4);
                    merged_ways[ci].0.lanes_forward = Some(2);
                    merged_ways[ci].0.lanes_backward = Some(2);
                }
                merged_ways[ci].0.width_m = Some(2.0 * cw_budget_half);
            }
            let eff_h = est_way_half_width(&merged_ways[ci].0, merged_ways[ci].2, &width_params);
            center_eff_half.insert(ci, eff_h);
        }
        for (fi, clear_left, d_to_cw, ci) in frontage_updates {
            multiway_inferred[fi] = true;
            let cw_h = center_eff_half
                .get(&ci)
                .copied()
                .unwrap_or_else(|| est_way_half_width(&merged_ways[ci].0, merged_ways[ci].2, &width_params));
            let fw_med = merged_ways[fi].2;
            let fw = &mut merged_ways[fi].0;
            // Always strip parking on the median-facing side of flanking frontage lanes (`<= 2`
            // lanes) so outer building-side parking stays intact while planted side medians remain clear!
            if clear_left {
                fw.parking_left = ParkingSideHint::None;
            } else {
                fw.parking_right = ParkingSideHint::None;
            }
            let fw_budget_half = (d_to_cw - cw_h - min_side_med).max(0.5 * lane_w + gutter_w);
            let cur_fw_half = est_way_half_width(fw, fw_med, &width_params);
            if cur_fw_half > fw_budget_half + 0.05 {
                // When OSM tags a narrow frontage access lane as 2 lanes + parking (wider than the
                // clearance beside the planted median), keep 1 local travel lane + outer curbside
                // parking so S2 preserves both the frontage access lane and the full planted median!
                if fw.lanes.unwrap_or(1) > 1 {
                    fw.lanes = Some(1);
                    if fw.oneway == SourceOneway::Reverse {
                        fw.lanes_backward = Some(1);
                        fw.lanes_forward = None;
                    } else {
                        fw.lanes_forward = Some(1);
                        fw.lanes_backward = None;
                    }
                }
                let after_lane_h = est_way_half_width(fw, fw_med, &width_params);
                if fw.width_m.is_some_and(|wm| wm > 2.0 * fw_budget_half.max(fw_min_half) + 0.05) {
                    fw.width_m = Some(2.0 * fw_budget_half.max(fw_min_half));
                } else if after_lane_h <= fw_budget_half + 0.05 {
                    fw.width_m = None;
                }
            }
        }
    }

    // Re-attach standalone non-parallel footways/paths (through-block paths).
    for fw in standalone_footways {
        merged_ways.push((
            fw.clone(),
            vec![fw.id.clone()],
            0.0,
            SidewalkEvidence {
                left_present: false,
                right_present: false,
                folded_footway_ids: Vec::new(),
            },
        ));
        is_merged_divided.push(false);
        multiway_inferred.push(false);
    }

    // 3b. Reconnect ways whose endpoints originally coincided with ANY endpoint OR interior
    //     vertex/segment of a divided carriageway (`wi`/`wj`) that shifted laterally in Step 3.
    if !divided_end_anchors.is_empty() || !divided_pair_geoms.is_empty() {
        let anchor_snap_tol = curb_h * 3.0;
        let end_anchor_index = SpatialIndex2D::bulk_load(
            divided_end_anchors
                .iter()
                .enumerate()
                .map(|(id, &(_, orig, _, _))| BBoxItem {
                    id,
                    min: [orig[0] - anchor_snap_tol, orig[1] - anchor_snap_tol],
                    max: [orig[0] + anchor_snap_tol, orig[1] + anchor_snap_tol],
                })
                .collect(),
        );
        let pair_geom_index = SpatialIndex2D::bulk_load(
            divided_pair_geoms
                .iter()
                .enumerate()
                .map(|(id, (_, pa, pb, _, _))| {
                    let (mna, mxa) = bbox(pa);
                    let (mnb, mxb) = bbox(pb);
                    BBoxItem {
                        id,
                        min: [mna[0].min(mnb[0]) - anchor_snap_tol, mna[1].min(mnb[1]) - anchor_snap_tol],
                        max: [mxa[0].max(mxb[0]) + anchor_snap_tol, mxa[1].max(mxb[1]) + anchor_snap_tol],
                    }
                })
                .collect(),
        );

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
            let app_start = endpoint_approach_dir(&merged_ways[idx].0.points, true);
            let app_end = endpoint_approach_dir(&merged_ways[idx].0.points, false);

            let find_anchor = |pt: P2, app_dir: P2| -> Option<(P2, usize)> {
                // First check exact divided endpoint anchors.
                let mut best: Option<(f64, P2, usize)> = None;
                let mut ecands = end_anchor_index.query_aabb(pt, pt);
                ecands.sort_unstable();
                for ai in ecands {
                    let (alvl, orig, target, midx) = divided_end_anchors[ai];
                    if alvl != lvl {
                        continue;
                    }
                    let d = dist(pt, orig);
                    if d <= anchor_snap_tol && best.is_none_or(|b| d < b.0) {
                        best = Some((d, target, midx));
                    }
                }
                if let Some((_, t, m)) = best {
                    return Some((t, m));
                }
                // Next check interior T-junction / ramp anchors along `wi` or `wj`!
                let mut pcands = pair_geom_index.query_aabb(pt, pt);
                pcands.sort_unstable();
                let mut best_int: Option<(f64, P2, usize)> = None;
                for pi in pcands {
                    let (plvl, ref pa, ref pb, midx, sep_m) = divided_pair_geoms[pi];
                    if plvl != lvl {
                        continue;
                    }
                    let d_orig = project_point_to_polyline(pt, pa)
                        .map_or(f64::INFINITY, |r| r.2)
                        .min(project_point_to_polyline(pt, pb).map_or(f64::INFINITY, |r| r.2));
                    if d_orig <= anchor_snap_tol {
                        let mpts = &merged_ways[midx].0.points;
                        // Prefer straight forward ray intersection onto merged centerline if well-behaved.
                        let target = ray_intersect_polyline(pt, app_dir, mpts, sep_m * 1.85 + 2.0)
                            .map(|(q, _, _)| q)
                            .or_else(|| project_point_to_polyline(pt, mpts).map(|(_, _, _, q)| q));
                        if let Some(t) = target {
                            if best_int.is_none_or(|b| d_orig < b.0) {
                                best_int = Some((d_orig, t, midx));
                            }
                        }
                    }
                }
                best_int.map(|(_, t, m)| (t, m))
            };

            let a_start = find_anchor(p_start, app_start);
            let a_end = find_anchor(p_end, app_end);
            // Pure median-crossing stub whose BOTH ends belonged to the same divided anchor:
            // collapse cleanly into the host divided corridor (preserving way provenance).
            if let (Some((t0, m0)), Some((t1, m1))) = (a_start, a_end) {
                if m0 == m1 && dist(t0, t1) <= anchor_snap_tol {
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
                if align > 0.40 {
                    // Cross street or angled ramp extending smoothly into the merged boulevard centerline.
                    if at_start {
                        pts.insert(0, target);
                    } else {
                        pts.push(target);
                    }
                } else if align < -0.55 {
                    let _ = snap_corridor_end_and_out_dir(pts, at_start, target);
                } else {
                    // Parallel continuation shifting laterally into the merged centerline.
                    let cum = arc_lengths(pts);
                    let tot = *cum.last().unwrap_or(&0.0);
                    let blend_len = (shift_d * 2.5).min(tot * 0.45).max(shift_d);
                    for (k, pt) in pts.iter_mut().enumerate() {
                        let d_end = if at_start {
                            cum[k]
                        } else {
                            (tot - cum[k]).max(0.0)
                        };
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
            merged_ways[midx].1.sort();
            merged_ways[midx].1.dedup();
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

    // 4. Split crossing ways at the same `level_id` that cross without a shared node (O(N log N)).
    //    Store INTERIOR split distances only; endpoints `[0.0, polyline_length(&w.points)]` are
    //    added at slicing time so extending a way's end in Step 4b/4c can never corrupt an
    //    interior split or chop off the newly snapped endpoint!
    let mut split_params: Vec<Vec<f64>> = vec![Vec::new(); merged_ways.len()];
    let way_bboxes: Vec<(P2, P2)> = merged_ways
        .iter()
        .map(|(w, _, _, _)| bbox(&w.points))
        .collect();
    let merged_index = build_polyline_index(
        merged_ways
            .iter()
            .enumerate()
            .map(|(i, (w, _, _, _))| (i, w.points.as_slice())),
    );
    let mut split_crossings = 0usize;
    let mut auto_merged_gaps = 0usize;

    for i in 0..merged_ways.len() {
        let li = merged_ways[i].0.layer;
        let i_is_sb = switchback_way_ids.contains(&merged_ways[i].0.id);
        if i_is_sb {
            continue;
        }
        let pi = &merged_ways[i].0.points;
        let ci = arc_lengths(pi);
        let bi = way_bboxes[i];
        let mut cands = merged_index.query_aabb(
            [bi.0[0] - 0.25, bi.0[1] - 0.25],
            [bi.1[0] + 0.25, bi.1[1] + 0.25],
        );
        cands.sort_unstable();
        for j in cands {
            if j <= i || merged_ways[j].0.layer != li {
                continue;
            }
            if switchback_way_ids.contains(&merged_ways[j].0.id) {
                continue;
            }
            let pj = &merged_ways[j].0.points;
            let cj = arc_lengths(pj);
            for si in 0..pi.len() - 1 {
                for sj in 0..pj.len() - 1 {
                    if let Some((_, ta, tb)) =
                        intersect_segments(pi[si], pi[si + 1], pj[sj], pj[sj + 1], 1e-4)
                    {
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

    // 4b. Snap & split T-junction / ramp / near-miss kerb-stopped approaches under the
    //     5-condition safe auto-merge guard (building-indexed, grade-checked, converging-ray,
    //     modal-compatible, and cul_de_sac/noexit-safe).
    {
        let join_eps = curb_h * 1.65;
        let ep_cell = join_eps.max(0.5);
        let mut ep_buckets: BTreeMap<(i8, i64, i64), Vec<usize>> = BTreeMap::new();
        let mut ep_pts: Vec<(i8, P2)> = Vec::with_capacity(merged_ways.len() * 2);
        for (i, (w, _, _, _)) in merged_ways.iter().enumerate() {
            let p0 = w.points.first().copied().unwrap_or([0.0, 0.0]);
            let p1 = w.points.last().copied().unwrap_or([0.0, 0.0]);
            ep_pts.push((w.layer, p0));
            ep_pts.push((w.layer, p1));
            if w.points.len() >= 2 {
                for (off, pt) in [(0usize, p0), (1usize, p1)] {
                    let gx = (pt[0] / ep_cell).floor() as i64;
                    let gz = (pt[1] / ep_cell).floor() as i64;
                    ep_buckets
                        .entry((w.layer, gx, gz))
                        .or_default()
                        .push(i * 2 + off);
                }
            }
        }
        let mut ep_visited = vec![false; merged_ways.len() * 2];
        let mut ep_groups: Vec<(i8, P2, Vec<(usize, bool)>)> = Vec::new();
        for eid in 0..ep_pts.len() {
            if ep_visited[eid] || merged_ways[eid / 2].0.points.len() < 2 {
                continue;
            }
            let (li, p0) = ep_pts[eid];
            ep_visited[eid] = true;
            let mut members = vec![(eid / 2, eid % 2 == 0)];
            let gx = (p0[0] / ep_cell).floor() as i64;
            let gz = (p0[1] / ep_cell).floor() as i64;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if let Some(list) = ep_buckets.get(&(li, gx + dx, gz + dz)) {
                        for &other in list {
                            if ep_visited[other] {
                                continue;
                            }
                            if dist(p0, ep_pts[other].1) <= join_eps {
                                ep_visited[other] = true;
                                members.push((other / 2, other % 2 == 0));
                            }
                        }
                    }
                }
            }
            ep_groups.push((li, p0, members));
        }

        let mut way_auto_snapped = vec![false; merged_ways.len()];
        let max_way_half = merged_ways
            .iter()
            .map(|(w, _, med, _)| est_way_half_width(w, *med, &width_params))
            .fold(lane_w * 2.0, f64::max);
        let search_r = max_way_half + 5.5;

        for (li, p_end, members) in &ep_groups {
            if members
                .iter()
                .any(|&(mi, _)| merged_ways[mi].0.roundabout || switchback_way_ids.contains(&merged_ways[mi].0.id))
            {
                continue;
            }
            let is_single = members.len() == 1;
            if is_single {
                let (mi, m_start) = members[0];
                let wm = &merged_ways[mi].0;
                // Guard 1: never auto-snap explicit cul-de-sac or noexit dead ends!
                if wm.cul_de_sac || wm.noexit {
                    continue;
                }
                let app_dir = endpoint_approach_dir(&wm.points, m_start);
                let mut cands = merged_index.query_aabb(
                    [p_end[0] - search_r, p_end[1] - search_r],
                    [p_end[0] + search_r, p_end[1] + search_r],
                );
                cands.sort_unstable();
                // `(j, sj, q, d_use, kerb_gap, tot_j)`
                let mut best: Option<(usize, f64, P2, f64, f64, f64)> = None;
                for j in cands {
                    if merged_ways[j].0.layer != *li
                        || merged_ways[j].0.points.len() < 2
                        || switchback_way_ids.contains(&merged_ways[j].0.id)
                    {
                        continue;
                    }
                    let wj = &merged_ways[j].0;
                    // Guard 5: modal compatibility (motor-to-motor, no motorway<->local).
                    if !auto_merge_modal_compatible(&wm.highway, &wj.highway) {
                        continue;
                    }
                    let (hl_j, hr_j) = est_way_half_widths(wj, merged_ways[j].2, &width_params);
                    let max_h_j = hl_j.max(hr_j);
                    let (sj_perp, u_perp, d_perp, q_perp) = if j == mi {
                        let min_arc_sep = max_h_j * 2.5 + 5.0;
                        let Some(hit) =
                            project_point_to_self_polyline(*p_end, &wj.points, m_start, min_arc_sep)
                        else {
                            continue;
                        };
                        hit
                    } else {
                        let Some(hit) = project_point_to_polyline(*p_end, &wj.points) else {
                            continue;
                        };
                        hit
                    };
                    let half_j = if u_perp >= 0.0 { hr_j } else { hl_j };
                    let tot_j = polyline_length(&wj.points);
                    // Only treat `p_end` as approaching `wj`'s side kerb when its perpendicular
                    // projection falls on the INTERIOR of `wj` (not clamped past an endpoint!).
                    // Endpoint-to-endpoint gaps (like facing `deg1-to-deg1` pairs <= 6.0 m) are
                    // handled cleanly by Step 5 without falsely subtracting `half_j`.
                    if sj_perp <= 1e-3 || sj_perp >= tot_j - 1e-3 {
                        continue;
                    }
                    let kerb_gap = d_perp - half_j;
                    let within_tol = if auto_merge_gaps {
                        kerb_gap <= 4.5
                    } else {
                        d_perp <= (half_j + lane_w * 0.35).max(curb_h * 10.0)
                    };
                    if !within_tol {
                        continue;
                    }
                    let inside_inner_lane = d_perp <= (half_j * 0.45).min(lane_w * 0.45)
                        && ((is_motorway_class(&wm.highway) && is_motorway_class(&wj.highway))
                            || (!norm_way_name(&wm.name).is_empty()
                                && norm_way_name(&wm.name) == norm_way_name(&wj.name)));

                    let eval_candidate = |q_c: P2, s_c: f64, d_c: f64| -> bool {
                        if d_c > exact_node_tol && !inside_inner_lane {
                            let to_q = normalize(sub(q_c, *p_end));
                            if dot(app_dir, to_q) < 0.45 {
                                return false;
                            }
                        }
                        if d_c > 0.25
                            && segment_occluded_by_buildings(*p_end, q_c, &source.buildings, &bldg_index)
                        {
                            return false;
                        }
                        if d_c > 0.25 && !grade_feasible(*p_end, q_c, terrain) {
                            return false;
                        }
                        let near_wj_end = (s_c <= join_eps
                            && dist(*p_end, wj.points[0]) <= exact_node_tol * 0.5)
                            || (s_c >= tot_j - join_eps
                                && dist(*p_end, *wj.points.last().unwrap()) <= exact_node_tol * 0.5);
                        !near_wj_end
                    };

                    // Prefer straight forward-ray projection onto `wj` if valid under all 5 guards;
                    // if the oblique ray grazes a corner building or misses, fall back cleanly to
                    // perpendicular projection `q_perp` (still checked against all 5 guards!).
                    let max_ray_t = (d_perp * 1.85 + 1.0).min(half_j * 2.2 + 5.5);
                    let chosen = if j != mi {
                        if let Some((q_ray, s_ray, t_ray)) =
                            ray_intersect_polyline(*p_end, app_dir, &wj.points, max_ray_t)
                        {
                            if eval_candidate(q_ray, s_ray, t_ray) {
                                Some((q_ray, s_ray, t_ray))
                            } else if !inside_inner_lane && eval_candidate(q_perp, sj_perp, d_perp) {
                                Some((q_perp, sj_perp, d_perp))
                            } else {
                                None
                            }
                        } else if eval_candidate(q_perp, sj_perp, d_perp) {
                            Some((q_perp, sj_perp, d_perp))
                        } else {
                            None
                        }
                    } else if eval_candidate(q_perp, sj_perp, d_perp) {
                        Some((q_perp, sj_perp, d_perp))
                    } else {
                        None
                    };
                    let Some((q_use, s_use, d_use)) = chosen else {
                        continue;
                    };
                    let score_gap = kerb_gap.max(0.0);
                    let better = best.is_none_or(|b| {
                        let b_gap = b.4.max(0.0);
                        (score_gap < b_gap - 0.1) || ((score_gap - b_gap).abs() <= 0.1 && d_use < b.3)
                    });
                    if better {
                        best = Some((j, s_use, q_use, d_use, kerb_gap, tot_j));
                    }
                }
                if let Some((j, sj, mut q, mut d, _kerb_gap, tot_j)) = best {
                    // If projection lands right next to an endpoint of `wj`, snap directly to that
                    // exact endpoint instead of leaving an unsplit <0.25 m sliver!
                    let split_j = if sj <= join_eps {
                        q = merged_ways[j].0.points[0];
                        d = dist(*p_end, q);
                        false
                    } else if sj >= tot_j - join_eps {
                        q = *merged_ways[j].0.points.last().unwrap();
                        d = dist(*p_end, q);
                        false
                    } else {
                        true
                    };
                    if d > 1e-3 {
                        if m_start {
                            merged_ways[mi].0.points.insert(0, q);
                            for sp in &mut split_params[mi] {
                                *sp += d;
                            }
                        } else {
                            merged_ways[mi].0.points.push(q);
                        }
                    }
                    if split_j {
                        let adj_sj = if j == mi && m_start { sj + d } else { sj };
                        split_params[j].push(adj_sj);
                        split_crossings += 1;
                    }
                    if auto_merge_gaps && d > exact_node_tol {
                        auto_merged_gaps += 1;
                        way_auto_snapped[mi] = true;
                    }
                }
            } else {
                // Multi-way offset node strictly inside `j`'s carriageway half-width.
                let mut cands = merged_index.query_aabb(
                    [p_end[0] - max_way_half, p_end[1] - max_way_half],
                    [p_end[0] + max_way_half, p_end[1] + max_way_half],
                );
                cands.sort_unstable();
                let mut best: Option<(usize, f64, P2, f64)> = None;
                for j in cands {
                    if merged_ways[j].0.layer != *li
                        || merged_ways[j].0.points.len() < 2
                        || switchback_way_ids.contains(&merged_ways[j].0.id)
                        || members.iter().any(|&(mi, _)| mi == j)
                    {
                        continue;
                    }
                    let wj = &merged_ways[j].0;
                    if !members
                        .iter()
                        .all(|&(mi, _)| auto_merge_modal_compatible(&merged_ways[mi].0.highway, &wj.highway))
                    {
                        continue;
                    }
                    let half_j = legacy_est_way_half_width(wj, lane_w, parking_w, gutter_w)
                        + merged_ways[j].2 * 0.5;
                    let Some((sj, _, d, q)) = project_point_to_polyline(*p_end, &wj.points) else {
                        continue;
                    };
                    let cj = arc_lengths(&wj.points);
                    let tot_j = *cj.last().unwrap_or(&0.0);
                    if d > half_j || sj < half_j || (tot_j - sj) < half_j {
                        continue;
                    }
                    if d > 0.25
                        && (segment_occluded_by_buildings(*p_end, q, &source.buildings, &bldg_index)
                            || !grade_feasible(*p_end, q, terrain))
                    {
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
                        let s_probe = if m_start {
                            probe
                        } else {
                            (mtot - probe).max(0.0)
                        };
                        let (pt_far, _) = sample_polyline(mp, &mc, s_probe);
                        let m_dir = normalize(sub(pt_far, *p_end));
                        let far_d = project_point_to_polyline(pt_far, &wj.points)
                            .map_or(f64::INFINITY, |r| r.2);
                        dot(m_dir, j_dir).abs() < 0.965 && far_d > d + curb_h * 2.0
                    });
                    if all_converging && best.is_none_or(|b| d < b.3) {
                        best = Some((j, sj, q, d));
                    }
                }
                if let Some((j, sj, q, d)) = best {
                    for &(mi, m_start) in members {
                        if d > 1e-3 {
                            if m_start {
                                merged_ways[mi].0.points.insert(0, q);
                                for sp in &mut split_params[mi] {
                                    *sp += d;
                                }
                            } else {
                                merged_ways[mi].0.points.push(q);
                            }
                        }
                    }
                    split_params[j].push(sj);
                    split_crossings += 1;
                }
            }
        }

        // 4c. Adjacent-level mid-block T-touchdowns (`|L_a - L_b| == 1` within `5.0 m`, or direct
        //     tunnel-to-ground portals `|L_a - L_b| == 2` within `0.5 m`):
        //     split target corridor at projection point so Step 6 welds their clusters cleanly!
        for (li, _p_end, members) in &ep_groups {
            if members.len() != 1 {
                continue;
            }
            let (mi, m_start) = members[0];
            let wm = &merged_ways[mi].0;
            if wm.roundabout
                || wm.cul_de_sac
                || wm.noexit
                || switchback_way_ids.contains(&wm.id)
                || wm.points.len() < 2
            {
                continue;
            }
            let p_cur = if m_start {
                wm.points[0]
            } else {
                *wm.points.last().unwrap()
            };
            let app_dir = endpoint_approach_dir(&wm.points, m_start);
            let mut cands = merged_index.query_aabb(
                [p_cur[0] - 5.1, p_cur[1] - 5.1],
                [p_cur[0] + 5.1, p_cur[1] + 5.1],
            );
            cands.sort_unstable();
            let mut best: Option<(usize, f64, P2, f64, f64)> = None;
            let wm_motor = is_motor_highway(&wm.highway);
            let wm_name = norm_way_name(&wm.name);
            for j in cands {
                if j == mi || merged_ways[j].0.points.len() < 2 {
                    continue;
                }
                let wj = &merged_ways[j].0;
                let dl = (wj.layer - *li).abs();
                let is_direct_tunnel_portal = dl == 2
                    && (*li == 0 || wj.layer == 0)
                    && (*li < 0 || wj.layer < 0 || wm.tunnel || wj.tunnel);
                if (dl != 1 && !is_direct_tunnel_portal) || switchback_way_ids.contains(&wj.id) {
                    continue;
                }
                if is_motor_highway(&wj.highway) != wm_motor {
                    continue;
                }
                // Protect against ground residential/local dead ends underneath an elevated
                // mid-span viaduct: when `|L_a| < |L_b|` (closer-to-ground meeting elevated/tunnel
                // mid-span), require a ramp (`_link`), matching street name, or motorway/trunk class.
                let same_name = !wm_name.is_empty() && wm_name == norm_way_name(&wj.name);
                if li.abs() < wj.layer.abs() {
                    let is_ramp_or_mw = wm.highway.ends_with("_link")
                        || (is_motorway_class(&wm.highway) && is_motorway_class(&wj.highway))
                        || (wm.highway == "trunk" && wj.highway == "trunk");
                    if !same_name && !is_ramp_or_mw {
                        continue;
                    }
                }
                let Some((sj, _, d, q)) = project_point_to_polyline(p_cur, &wj.points) else {
                    continue;
                };
                let max_d = if is_direct_tunnel_portal { 0.5 } else { 5.0 };
                if d > max_d {
                    continue;
                }
                // Between 3.0 m and 5.0 m, require either matching street name, collinear
                // divided-merge offset alignment, or an explicit ramp (`_link`) converging
                // forward onto the host way so unrelated perpendicular overpasses never weld.
                if d > 3.0 {
                    let cj = arc_lengths(&wj.points);
                    let (_, j_dir) = sample_polyline(&wj.points, &cj, sj);
                    let to_q = normalize(sub(q, p_cur));
                    let aligned = same_name
                        || (wm.highway.ends_with("_link") && dot(app_dir, to_q) >= 0.25)
                        || (dot(app_dir, j_dir).abs() >= 0.65
                            && (auto_merge_modal_compatible(&wm.highway, &wj.highway)
                                || wm.highway.ends_with("_link")
                                || wj.highway.ends_with("_link")));
                    if !aligned {
                        continue;
                    }
                }
                let tot_j = polyline_length(&wj.points);
                // Only split mid-block here; near-endpoint pairs are welded directly by Step 6!
                if sj <= 0.35 || sj >= tot_j - 0.35 {
                    continue;
                }
                if best.is_none_or(|b| d < b.3) {
                    best = Some((j, sj, q, d, tot_j));
                }
            }
            if let Some((j, sj, q, d, _tot_j)) = best {
                if d > 1e-3 {
                    if m_start {
                        merged_ways[mi].0.points.insert(0, q);
                        for sp in &mut split_params[mi] {
                            *sp += d;
                        }
                    } else {
                        merged_ways[mi].0.points.push(q);
                    }
                }
                split_params[j].push(sj);
                split_crossings += 1;
            }
        }
        for (i, snapped) in way_auto_snapped.into_iter().enumerate() {
            if snapped {
                multiway_inferred[i] = true;
            }
        }
    }

    // Build split corridors with canonical, tile-origin-invariant stable IDs.
    let mut corridors: Vec<Corridor> = Vec::new();
    for (idx, (w, mut src_ids, median_w, ev)) in merged_ways.into_iter().enumerate() {
        src_ids.sort();
        src_ids.dedup();
        let topo_inferred = is_merged_divided.get(idx).copied().unwrap_or(false)
            || multiway_inferred.get(idx).copied().unwrap_or(false)
            || !ev.folded_footway_ids.is_empty();
        let explicit_osm = way_has_explicit_osm_tags(&w);
        let way_has_override = w.provenance == ProvenanceKind::Override
            || src_ids.iter().any(|id| {
                source.overrides.contains_key(&stable_id("way", id))
                    || source.overrides.contains_key(&stable_id("corridor", id))
                    || id.parse::<u64>().ok().is_some_and(|n| source.overrides.contains_key(&n))
            });
        let tot_len = polyline_length(&w.points);
        let mut cuts = Vec::with_capacity(split_params[idx].len() + 2);
        cuts.push(0.0);
        cuts.extend(
            split_params[idx]
                .iter()
                .copied()
                .filter(|&s| s > 0.0 && s < tot_len),
        );
        cuts.push(tot_len);
        cuts.sort_by(|a, b| a.total_cmp(b));
        cuts.dedup_by(|a, b| (*a - *b).abs() < 0.25);
        for pair in cuts.windows(2) {
            let pts = slice_polyline(&w.points, pair[0], pair[1]);
            if pts.len() < 2 || polyline_length(&pts) < 0.2 {
                continue;
            }
            let cid = corridor_stable_id(&src_ids, w.layer, &pts);
            let has_override = way_has_override || source.overrides.contains_key(&cid);
            corridors.push(Corridor {
                id: cid,
                source_way_ids: src_ids.clone(),
                name: w.name.clone(),
                highway: w.highway.clone(),
                level_kind: classify_level(&w),
                level_id: w.layer,
                end_levels: [w.layer, w.layer],
                oneway: w.oneway,
                lanes: w.lanes,
                lanes_forward: w.lanes_forward,
                lanes_backward: w.lanes_backward,
                lanes_both_ways: w.lanes_both_ways,
                turn_lanes_forward: w.turn_lanes_forward.clone(),
                turn_lanes_backward: w.turn_lanes_backward.clone(),
                placement: w.placement,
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
                bike_sep_left: w.bike_sep_left,
                bike_sep_right: w.bike_sep_right,
                bike_two_way_left: w.bike_two_way_left,
                bike_two_way_right: w.bike_two_way_right,
                bike_green: w.bike_green,
                kerbside_tracks: w.kerbside_tracks,
                bus_lane: w.bus_lane,
                bus_bay_left: w.bus_bay_left,
                bus_bay_right: w.bus_bay_right,
                floating_bus_island_left: w.floating_bus_island_left,
                floating_bus_island_right: w.floating_bus_island_right,
                parking_left: w.parking_left,
                parking_right: w.parking_right,
                parking_back_in_left: w.parking_back_in_left,
                parking_back_in_right: w.parking_back_in_right,
                maxspeed_mps: w.maxspeed_mps,
                roundabout: w.roundabout,
                roundabout_kind: if w.roundabout && w.roundabout_kind == RoundaboutKind::None {
                    RoundaboutKind::Standard
                } else {
                    w.roundabout_kind
                },
                stairway: w.stairway,
                shared_plaza: w.shared_plaza,
                cul_de_sac: w.cul_de_sac,
                noexit: w.noexit,
                bulbout_start: w.bulbout_start,
                bulbout_end: w.bulbout_end,
                refuge_island: w.refuge_island,
                raised_crosswalk: w.raised_crosswalk,
                railway: w.railway,
                maxheight_m: w.maxheight_m,
                turn_on_red_prohibited: w.turn_on_red_prohibited,
                drive_through: w.drive_through,
                ramp_meter: w.ramp_meter,
                over_cut: w.over_cut,
                is_switchback: switchback_way_ids.contains(&w.id),
                taper_hint: w.taper_hint,
                surface: w.surface.clone(),
                sidewalk_surface: w.sidewalk_surface.clone(),
                kerb_material: w.kerb_material.clone(),
                smoothness: w.smoothness.clone(),
                provenance: if has_override {
                    ProvenanceKind::Override
                } else {
                    w.provenance
                },
                topology_inferred: topo_inferred,
                has_explicit_osm_tags: explicit_osm,
                has_override,
                points: pts,
                start_cluster: 0,
                end_cluster: 0,
            });
        }
    }

    // 5. Two-stage same-level endpoint clustering:
    //    Stage 5.0: Unite exact shared topological nodes (`<= exact_node_tol`, ~0.35 m).
    //    Stage 5.05: Detect & protect `SlipLaneTriangle` (pork-chop) and `DivergingDiamond` (DDI).
    //    Stage 5.1: Unite tight multi-leg nodes and guarded converging near-misses within `cluster_radius`.
    //    Stage 5a/5b: Absorb unprotected short connectors and run guarded `deg1->host` / `deg1<->deg1` auto-merge.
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
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    }

    let end_pos = |corridors: &[Corridor], eid: usize| -> (i8, P2) {
        let ci = eid / 2;
        let c = &corridors[ci];
        let pt = if eid % 2 == 0 {
            c.points[0]
        } else {
            *c.points.last().unwrap()
        };
        (c.level_id, pt)
    };

    // Stage 5.0: Exact shared topological nodes (`<= exact_node_tol`).
    let exact_cell = exact_node_tol.max(0.5);
    let mut exact_buckets: BTreeMap<(i8, i64, i64), Vec<usize>> = BTreeMap::new();
    for eid in 0..num_ends {
        let (lvl, pt) = end_pos(&corridors, eid);
        let gx = (pt[0] / exact_cell).floor() as i64;
        let gz = (pt[1] / exact_cell).floor() as i64;
        let hw_a = corridors[eid / 2].highway.as_str();
        for dz in -1..=1 {
            for dx in -1..=1 {
                if let Some(list) = exact_buckets.get(&(lvl, gx + dx, gz + dz)) {
                    for &other in list {
                        let (_, opt) = end_pos(&corridors, other);
                        if dist(pt, opt) <= exact_node_tol {
                            let hw_b = corridors[other / 2].highway.as_str();
                            // Even at shared points, never fuse a motorway with a footway.
                            let bad_mw_ped = (is_motorway_class(hw_a) && !is_motor_highway(hw_b))
                                || (is_motorway_class(hw_b) && !is_motor_highway(hw_a));
                            if !bad_mw_ped {
                                unite(&mut parent, eid, other);
                            }
                        }
                    }
                }
            }
        }
        exact_buckets.entry((lvl, gx, gz)).or_default().push(eid);
    }

    // Stage 5.05: Detect & protect `SlipLaneTriangle` (pork-chop) and `DivergingDiamond` (DDI)
    //             before short-connector absorption so they are preserved intact!
    let mut protected_corridor = vec![false; corridors.len()];
    let mut protected_root_pairs: HashSet<(usize, usize)> = HashSet::new();
    let mut slip_corridors: HashSet<usize> = HashSet::new();
    let mut ddi_anchor_eids: HashSet<usize> = HashSet::new();
    {
        let mut r_adj: BTreeMap<usize, Vec<(usize, usize, bool)>> = BTreeMap::new(); // root -> [(other_root, ci, at_start)]
        let mut r_pos: BTreeMap<usize, P2> = BTreeMap::new();
        for ci in 0..corridors.len() {
            let r0 = find(&mut parent, 2 * ci);
            let r1 = find(&mut parent, 2 * ci + 1);
            r_pos.entry(r0).or_insert(corridors[ci].points[0]);
            r_pos
                .entry(r1)
                .or_insert(*corridors[ci].points.last().unwrap());
            if r0 != r1 {
                r_adj.entry(r0).or_default().push((r1, ci, true));
                r_adj.entry(r1).or_default().push((r0, ci, false));
            }
        }
        // Detect SlipLaneTriangle: 3-cycle `(r_u, r_v, r_w)` where one leg is a one-way
        // urban/arterial channelized slip connector (`12 m <= len <= 55 m`, `lanes <= 2`)
        // whose enclosed triangle has real island clearance (inradius >= 3.0 m, area >= 30 m²)
        // so narrow acute motorway gore forks never get falsely protected as pork-chop islands.
        for (ci, c) in corridors.iter().enumerate() {
            if c.level_id != 0
                || c.roundabout
                || c.oneway == SourceOneway::Both
                || matches!(c.highway.as_str(), "motorway" | "motorway_link")
            {
                continue;
            }
            let len = c.length();
            if !(12.0..=55.0).contains(&len) || c.lanes.unwrap_or(1) > 2 {
                continue;
            }
            let rv = find(&mut parent, 2 * ci);
            let rw = find(&mut parent, 2 * ci + 1);
            if rv == rw {
                continue;
            }
            let Some(adj_v) = r_adj.get(&rv) else { continue };
            let Some(adj_w) = r_adj.get(&rw) else { continue };
            if adj_v.len() < 2 || adj_w.len() < 2 {
                continue;
            }
            for &(ru, ca, _) in adj_v {
                if ru == rw
                    || ca == ci
                    || corridors[ca].length() > 75.0
                    || matches!(corridors[ca].highway.as_str(), "motorway" | "motorway_link")
                {
                    continue;
                }
                if let Some(&(_, cb, _)) = adj_w.iter().find(|&&(nr, cb_i, _)| {
                    nr == ru
                        && cb_i != ci
                        && corridors[cb_i].length() <= 75.0
                        && !matches!(corridors[cb_i].highway.as_str(), "motorway" | "motorway_link")
                }) {
                    let (pu, pv, pw) = (r_pos[&ru], r_pos[&rv], r_pos[&rw]);
                    let tri_area = 0.5 * cross(sub(pv, pu), sub(pw, pu)).abs();
                    let perim = dist(pu, pv) + dist(pv, pw) + dist(pw, pu);
                    let inradius = if perim > 1e-3 { 2.0 * tri_area / perim } else { 0.0 };
                    if tri_area >= 30.0 && inradius >= 3.0 {
                        protected_corridor[ci] = true;
                        protected_corridor[ca] = true;
                        protected_corridor[cb] = true;
                        slip_corridors.insert(ci);
                        for (x, y) in [(ru, rv), (rv, rw), (rw, ru)] {
                            protected_root_pairs.insert((x.min(y), x.max(y)));
                        }
                    }
                }
            }
        }

        // Detect DivergingDiamond (DDI): pair of 4-leg all-one-way X-crossovers (2 incoming,
        // 2 outgoing, crossing angle 20°..85°) connected by 2 opposite-direction links (12..150 m).
        let mut x_roots: Vec<usize> = Vec::new();
        for (&r, adj) in &r_adj {
            if adj.len() != 4 {
                continue;
            }
            let mut inc = 0usize;
            let mut out = 0usize;
            let mut ok_oneway = true;
            let mut dirs: Vec<P2> = Vec::with_capacity(4);
            for &(_, ci, at_start) in adj {
                let c = &corridors[ci];
                if c.roundabout || c.oneway == SourceOneway::Both {
                    ok_oneway = false;
                    break;
                }
                let flows_out = matches!(
                    (c.oneway, at_start),
                    (SourceOneway::Forward, true) | (SourceOneway::Reverse, false)
                );
                if flows_out {
                    out += 1;
                } else {
                    inc += 1;
                }
                let app = endpoint_approach_dir(&c.points, at_start);
                dirs.push([-app[0], -app[1]]);
            }
            if ok_oneway && inc == 2 && out == 2 {
                // Verify X crossing geometry (minimum non-collinear angle between 20° and 85°).
                let mut has_oblique = false;
                for a in 0..dirs.len() {
                    for b in (a + 1)..dirs.len() {
                        let ang = dot(dirs[a], dirs[b]).clamp(-1.0, 1.0).acos();
                        if (0.35..=1.48).contains(&ang) {
                            has_oblique = true;
                        }
                    }
                }
                if has_oblique {
                    x_roots.push(r);
                }
            }
        }
        let x_set: HashSet<usize> = x_roots.iter().copied().collect();
        for &r1 in &x_roots {
            if let Some(adj1) = r_adj.get(&r1) {
                let mut by_neighbor: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
                for &(nb, ci, _) in adj1 {
                    if nb > r1 && x_set.contains(&nb) {
                        let l = corridors[ci].length();
                        if (10.0..=160.0).contains(&l) {
                            by_neighbor.entry(nb).or_default().push(ci);
                        }
                    }
                }
                for (r2, links) in by_neighbor {
                    if links.len() >= 2 {
                        for ci in links {
                            protected_corridor[ci] = true;
                        }
                        protected_root_pairs.insert((r1.min(r2), r1.max(r2)));
                        ddi_anchor_eids.insert(r1);
                        ddi_anchor_eids.insert(r2);
                    }
                }
            }
        }
    }

    // Stage 5.1: Guarded tight clustering within `cluster_radius` using true degrees from Stage 5.0!
    {
        let mut init_deg: HashMap<usize, usize> = HashMap::new();
        let mut init_eids: HashMap<usize, Vec<usize>> = HashMap::new();
        for eid in 0..num_ends {
            let r = find(&mut parent, eid);
            *init_deg.entry(r).or_default() += 1;
            init_eids.entry(r).or_default().push(eid);
        }
        let mut roots_list: Vec<(usize, i8, P2, usize)> = Vec::with_capacity(init_eids.len());
        for (&r, eids) in &init_eids {
            let lvl = corridors[eids[0] / 2].level_id;
            let n = eids.len() as f64;
            let mut sx = 0.0;
            let mut sz = 0.0;
            for &e in eids {
                let (_, p) = end_pos(&corridors, e);
                sx += p[0];
                sz += p[1];
            }
            roots_list.push((r, lvl, [sx / n, sz / n], eids.len()));
        }
        roots_list.sort_by_key(|x| x.0);
        let root_index = SpatialIndex2D::bulk_load(
            roots_list
                .iter()
                .enumerate()
                .map(|(id, &(_, _, p, _))| BBoxItem { id, min: p, max: p })
                .collect(),
        );
        for a in 0..roots_list.len() {
            let (ra0, lvl_a, pa, da) = roots_list[a];
            let mut cands = root_index.query_aabb(
                [pa[0] - cluster_radius, pa[1] - cluster_radius],
                [pa[0] + cluster_radius, pa[1] + cluster_radius],
            );
            cands.sort_unstable();
            for b in cands {
                if b <= a {
                    continue;
                }
                let (rb0, lvl_b, pb, db) = roots_list[b];
                if lvl_a != lvl_b {
                    continue;
                }
                let d_ab = dist(pa, pb);
                if d_ab > cluster_radius {
                    continue;
                }
                if protected_root_pairs.contains(&(ra0.min(rb0), ra0.max(rb0))) {
                    continue;
                }
                // Never snap across buildings or cliffs!
                if segment_occluded_by_buildings(pa, pb, &source.buildings, &bldg_index)
                    || !grade_feasible(pa, pb, terrain)
                {
                    continue;
                }
                if da >= 2 && db >= 2 {
                    // Check modal compatibility between multi-leg clusters: never fuse pure-ped with pure-motorway.
                    let ea = &init_eids[&ra0];
                    let eb = &init_eids[&rb0];
                    let compatible = ea.iter().any(|&e1| {
                        eb.iter().any(|&e2| {
                            let h1 = corridors[e1 / 2].highway.as_str();
                            let h2 = corridors[e2 / 2].highway.as_str();
                            auto_merge_modal_compatible(h1, h2)
                                || (!is_motor_highway(h1) && !is_motor_highway(h2))
                        })
                    });
                    if compatible {
                        unite(&mut parent, ra0, rb0);
                    }
                } else if (da == 1 && db >= 2) || (db == 1 && da >= 2) {
                    let (term_r, term_p, host_r, host_p) = if da == 1 {
                        (ra0, pa, rb0, pb)
                    } else {
                        (rb0, pb, ra0, pa)
                    };
                    let term_eid = init_eids[&term_r][0];
                    let tc = &corridors[term_eid / 2];
                    if tc.cul_de_sac || tc.noexit || tc.roundabout {
                        continue;
                    }
                    // Same-corridor short crossing-overshoot stub (`<= cluster_radius`, e.g. a 0.6..2.5 m
                    // tail left when Step 4 splits a crossing way right before its end): collapse back
                    // into its own parent junction cluster cleanly!
                    let other_end_root = find(&mut parent, term_eid ^ 1);
                    if other_end_root == find(&mut parent, host_r)
                        && !protected_corridor[term_eid / 2]
                        && tc.length() <= cluster_radius
                    {
                        unite(&mut parent, ra0, rb0);
                        continue;
                    }
                    let host_eids = &init_eids[&host_r];
                    let modal_ok = host_eids
                        .iter()
                        .any(|&he| auto_merge_modal_compatible(&tc.highway, &corridors[he / 2].highway));
                    if !modal_ok {
                        continue;
                    }
                    let app_dir = endpoint_approach_dir(&tc.points, term_eid % 2 == 0);
                    let to_host = normalize(sub(host_p, term_p));
                    // Also unite a non-cul-de-sac terminal sitting directly ON TOP (`raw <= exact_node_tol`)
                    // of a modal-compatible passing leg of `host_r` (unsplit short-stub near-miss),
                    // keeping parallel laterally separated carriageways (`d >> exact_node_tol`) untouched!
                    let on_host_leg = host_eids.iter().any(|&he| {
                        let hc = &corridors[he / 2];
                        auto_merge_modal_compatible(&tc.highway, &hc.highway)
                            && project_point_to_polyline(term_p, &hc.points)
                                .is_some_and(|(_, _, d, _)| d <= exact_node_tol)
                    });
                    if dot(app_dir, to_host) >= 0.45 || on_host_leg {
                        unite(&mut parent, ra0, rb0);
                        if auto_merge_gaps {
                            auto_merged_gaps += 1;
                        }
                    }
                }
                // Note: `(da == 1 && db == 1)` is deferred cleanly to Step 5b under `auto_merge_gaps`!
            }
        }
    }

    // Absorb short connectors between multi-way nodes into one unified junction cluster
    // AND run guarded `deg1 -> host` / facing `deg1 <-> deg1` auto-merge.
    let corridor_est_half: Vec<f64> = corridors
        .iter()
        .map(|c| {
            let lanes = c
                .lanes
                .unwrap_or(if c.oneway == SourceOneway::Both { 2 } else { 1 })
                .max(1) as f64;
            let p_ext = if c.parking_left != ParkingSideHint::None
                || c.parking_right != ParkingSideHint::None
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
            root_pts
                .entry(r)
                .or_insert_with(|| (lvl, Vec::new()))
                .1
                .push(pt);
            root_ends.entry(r).or_default().push(eid);
        }

        let is_pair_protected = |parent: &mut [usize],
                                 root_ends: &BTreeMap<usize, Vec<usize>>,
                                 a: usize,
                                 b: usize|
         -> bool {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if protected_root_pairs.contains(&(ra.min(rb), ra.max(rb))) {
                return true;
            }
            if let (Some(ea), Some(eb)) = (root_ends.get(&ra), root_ends.get(&rb)) {
                for &x in ea {
                    for &y in eb {
                        if protected_root_pairs.contains(&(x.min(y), x.max(y))) {
                            return true;
                        }
                    }
                }
            }
            false
        };

        let can_unite_clusters = |parent: &mut [usize],
                                  root_pts: &BTreeMap<usize, (i8, Vec<P2>)>,
                                  root_ends: &BTreeMap<usize, Vec<usize>>,
                                  a: usize,
                                  b: usize|
         -> bool {
            let ra = find(parent, a);
            let rb = find(parent, b);
            if ra == rb {
                return true;
            }
            if is_pair_protected(parent, root_ends, ra, rb) {
                return false;
            }
            let Some((_, pa)) = root_pts.get(&ra) else {
                return true;
            };
            let Some((_, pb)) = root_pts.get(&rb) else {
                return true;
            };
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
                            continue;
                        }
                        let c = &corridors[ci];
                        if c.points.len() < 2 {
                            continue;
                        }
                        let at_start = eid % 2 == 0;
                        let p_end = if at_start {
                            c.points[0]
                        } else {
                            *c.points.last().unwrap()
                        };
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
                            let s_p = if at_start {
                                probe
                            } else {
                                (c_len - probe).max(0.0)
                            };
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

        // 5a. Absorb unprotected short connectors between multi-way intersections.
        for ci in 0..corridors.len() {
            if absorbed[ci] || corridors[ci].roundabout || protected_corridor[ci] {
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
                    merge_root_bookkeeping(
                        &mut parent,
                        &mut root_pts,
                        &mut root_ends,
                        2 * ci,
                        2 * ci + 1,
                    );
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
                    merge_root_bookkeeping(
                        &mut parent,
                        &mut root_pts,
                        &mut root_ends,
                        2 * ci,
                        2 * ci + 1,
                    );
                    absorbed[ci] = true;
                    changed = true;
                }
            } else if d0 >= 2 && d1 >= 2 && c_len <= micro_link_max {
                if can_unite_clusters(&mut parent, &root_pts, &root_ends, 2 * ci, 2 * ci + 1) {
                    merge_root_bookkeeping(
                        &mut parent,
                        &mut root_pts,
                        &mut root_ends,
                        2 * ci,
                        2 * ci + 1,
                    );
                    absorbed[ci] = true;
                    changed = true;
                }
            }
        }

        // 5b. Spatially indexed cluster merges:
        //     - Overlapping multi-leg (`deg >= 3`) intersections on the same level
        //     - 5-condition guarded `deg == 1` -> `deg >= 2` kerb gap (`<= 4.5 m`)
        //     - 5-condition guarded facing `deg == 1` <-> `deg == 1` pair (`<= 6.0 m`)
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
        let all_roots_idx = SpatialIndex2D::bulk_load(
            all_roots
                .iter()
                .enumerate()
                .map(|(id, &(_, _, p, _, _))| BBoxItem { id, min: p, max: p })
                .collect(),
        );
        let search_span = max_cluster_span.max(12.0);
        for a in 0..all_roots.len() {
            let (ra0, lvl_a, ca, ha, da) = all_roots[a];
            let mut cands = all_roots_idx.query_aabb(
                [ca[0] - search_span, ca[1] - search_span],
                [ca[0] + search_span, ca[1] + search_span],
            );
            cands.sort_unstable();
            for b in cands {
                if b <= a {
                    continue;
                }
                let (rb0, lvl_b, cb, hb, db) = all_roots[b];
                if lvl_a != lvl_b {
                    continue;
                }
                let d_ab = dist(ca, cb);
                let mut is_auto_gap = false;
                let should_merge = if da >= 3 && db >= 3 {
                    d_ab < (ha + hb + corner_r * 0.5).min(max_cluster_span)
                        && !segment_occluded_by_buildings(ca, cb, &source.buildings, &bldg_index)
                        && grade_feasible(ca, cb, terrain)
                } else if (da == 1 && db >= 2) || (db == 1 && da >= 2) {
                    let (term_r, term_p, term_h, host_r, host_p, host_h) = if da == 1 {
                        (ra0, ca, ha, rb0, cb, hb)
                    } else {
                        (rb0, cb, hb, ra0, ca, ha)
                    };
                    let snap_r = if auto_merge_gaps {
                        (host_h + 4.5).min(max_cluster_span * 0.75)
                    } else {
                        (host_h + term_h * 0.5).min(max_cluster_span * 0.6)
                    };
                    if d_ab <= snap_r {
                        let ok = root_ends
                            .get(&term_r)
                            .and_then(|v| v.first())
                            .is_some_and(|&eid| {
                                let ci = eid / 2;
                                let c = &corridors[ci];
                                // Guard 1
                                if c.points.len() < 2
                                    || c.roundabout
                                    || c.cul_de_sac
                                    || c.noexit
                                    || c.length() < d_ab * 1.25
                                {
                                    return false;
                                }
                                // Guard 5
                                let modal_ok = root_ends.get(&host_r).is_some_and(|he| {
                                    he.iter().any(|&h_eid| {
                                        auto_merge_modal_compatible(
                                            &c.highway,
                                            &corridors[h_eid / 2].highway,
                                        )
                                    })
                                });
                                if !modal_ok {
                                    return false;
                                }
                                // Guard 2: converging forward ray `dot >= 0.45`
                                let app_dir = endpoint_approach_dir(&c.points, eid % 2 == 0);
                                let to_host = normalize(sub(host_p, term_p));
                                if dot(app_dir, to_host) < 0.45 {
                                    return false;
                                }
                                // Guard 3 & 4
                                !segment_occluded_by_buildings(
                                    term_p,
                                    host_p,
                                    &source.buildings,
                                    &bldg_index,
                                ) && grade_feasible(term_p, host_p, terrain)
                            });
                        if ok && d_ab > exact_node_tol {
                            is_auto_gap = true;
                        }
                        ok
                    } else {
                        false
                    }
                } else if auto_merge_gaps && da == 1 && db == 1 && d_ab <= 6.0 && d_ab > 1e-4 {
                    // Facing `deg1-to-deg1` auto-merge under ALL 5 guards on BOTH ends!
                    let ok = match (
                        root_ends.get(&ra0).and_then(|v| v.first()),
                        root_ends.get(&rb0).and_then(|v| v.first()),
                    ) {
                        (Some(&ea), Some(&eb)) if (ea / 2) != (eb / 2) => {
                            let ca_c = &corridors[ea / 2];
                            let cb_c = &corridors[eb / 2];
                            // Guard 1
                            let g1 = !ca_c.cul_de_sac
                                && !ca_c.noexit
                                && !cb_c.cul_de_sac
                                && !cb_c.noexit
                                && !ca_c.roundabout
                                && !cb_c.roundabout
                                && ca_c.length() >= d_ab * 0.5
                                && cb_c.length() >= d_ab * 0.5;
                            // Guard 5
                            let g5 = auto_merge_modal_compatible(&ca_c.highway, &cb_c.highway);
                            if g1 && g5 {
                                // Guard 2: BOTH ends converging (`dot >= 0.45`)
                                let app_a = endpoint_approach_dir(&ca_c.points, ea % 2 == 0);
                                let app_b = endpoint_approach_dir(&cb_c.points, eb % 2 == 0);
                                let dir_ab = normalize(sub(cb, ca));
                                let dir_ba = [-dir_ab[0], -dir_ab[1]];
                                let g2 =
                                    dot(app_a, dir_ab) >= 0.45 && dot(app_b, dir_ba) >= 0.45;
                                // Guard 3 & 4
                                g2 && !segment_occluded_by_buildings(
                                    ca,
                                    cb,
                                    &source.buildings,
                                    &bldg_index,
                                ) && grade_feasible(ca, cb, terrain)
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };
                    if ok {
                        is_auto_gap = true;
                    }
                    ok
                } else {
                    false
                };

                if should_merge {
                    let ra = find(&mut parent, ra0);
                    let rb = find(&mut parent, rb0);
                    if ra != rb && can_unite_clusters(&mut parent, &root_pts, &root_ends, ra, rb) {
                        merge_root_bookkeeping(
                            &mut parent,
                            &mut root_pts,
                            &mut root_ends,
                            ra,
                            rb,
                        );
                        if auto_merge_gaps && is_auto_gap {
                            auto_merged_gaps += 1;
                        }
                        changed = true;
                    }
                }
            }
        }

        if !changed {
            break;
        }
    }

    // Track which roots represent DDI crossovers after union-find merges.
    let ddi_roots: HashSet<usize> = ddi_anchor_eids
        .into_iter()
        .map(|e| find(&mut parent, e))
        .collect();

    // Filter out absorbed short connectors and remap cluster indices deterministically.
    let mut kept_corridors = Vec::with_capacity(corridors.len());
    let mut old_to_new: BTreeMap<usize, usize> = BTreeMap::new();
    let mut kept_slip_corridors: HashSet<usize> = HashSet::new();
    let mut absorbed_by_root: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (ci, c) in corridors.into_iter().enumerate() {
        let r0 = find(&mut parent, 2 * ci);
        let r1 = find(&mut parent, 2 * ci + 1);
        if absorbed[ci]
            || (r0 == r1
                && !c.roundabout
                && !protected_corridor[ci]
                && (c.points.len() < 3 || c.length() <= short_loop_max))
        {
            absorbed_by_root
                .entry(r0)
                .or_default()
                .extend(c.source_way_ids);
            continue;
        }
        let ni = kept_corridors.len();
        old_to_new.insert(ci, ni);
        if slip_corridors.contains(&ci) {
            kept_slip_corridors.insert(ni);
        }
        kept_corridors.push(c);
    }

    let mut root_to_cluster: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cluster_pts: Vec<(usize, i8, Vec<P2>, Vec<(usize, bool)>, Vec<String>)> = Vec::new();
    for (&old_ci, &new_ci) in &old_to_new {
        let lvl = kept_corridors[new_ci].level_id;
        for (is_start, eid) in [(true, 2 * old_ci), (false, 2 * old_ci + 1)] {
            let root = find(&mut parent, eid);
            let cl_idx = *root_to_cluster.entry(root).or_insert_with(|| {
                let id = cluster_pts.len();
                let mut abs = absorbed_by_root.remove(&root).unwrap_or_default();
                abs.sort();
                abs.dedup();
                cluster_pts.push((root, lvl, Vec::new(), Vec::new(), abs));
                id
            });
            let pt = if is_start {
                kept_corridors[new_ci].points[0]
            } else {
                *kept_corridors[new_ci].points.last().unwrap()
            };
            cluster_pts[cl_idx].2.push(pt);
            cluster_pts[cl_idx].3.push((new_ci, is_start));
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
    let sig_index = SpatialIndex2D::bulk_load(
        source
            .signals
            .iter()
            .enumerate()
            .map(|(id, &p)| BBoxItem { id, min: p, max: p })
            .collect(),
    );

    for (root, lvl, pts, raw_legs, absorbed_way_ids) in cluster_pts {
        let n = pts.len().max(1) as f64;
        let center = [
            pts.iter().map(|p| p[0]).sum::<f64>() / n,
            pts.iter().map(|p| p[1]).sum::<f64>() / n,
        ];
        let mut legs = Vec::with_capacity(raw_legs.len());
        let mut id_parts: Vec<String> = Vec::new();
        let mut has_roundabout = false;
        let mut has_ramp = false;
        let mut has_cul_de_sac = false;
        let mut has_slip_lane = false;
        for (ci, at_start) in raw_legs {
            let c = &mut kept_corridors[ci];
            let out_dir = snap_corridor_end_and_out_dir(&mut c.points, at_start, center);
            let angle_rad = out_dir[1].atan2(out_dir[0]);
            legs.push(ClusterLeg {
                corridor_idx: ci,
                at_start,
                out_dir,
                angle_rad,
            });
            id_parts.push(format!("{}:{}", c.id, if at_start { "s" } else { "e" }));
            has_roundabout |= c.roundabout;
            has_ramp |= c.highway.ends_with("_link");
            has_cul_de_sac |= c.cul_de_sac;
            has_slip_lane |= kept_slip_corridors.contains(&ci);
        }
        let mut seen = HashSet::new();
        legs.retain(|l| seen.insert((l.corridor_idx, l.at_start)));
        legs.sort_by(|a, b| a.angle_rad.total_cmp(&b.angle_rad));
        id_parts.sort();
        id_parts.dedup();

        let kind = if has_roundabout {
            JunctionKind::Roundabout
        } else if ddi_roots.contains(&root) && legs.len() >= 4 {
            JunctionKind::DivergingDiamond
        } else if legs.len() == 1 {
            if has_cul_de_sac {
                JunctionKind::CulDeSac
            } else {
                JunctionKind::DeadEnd
            }
        } else if legs.len() == 2 {
            JunctionKind::ThroughJoint
        } else if has_slip_lane && legs.len() == 3 {
            JunctionKind::SlipLaneTriangle
        } else if has_ramp && legs.len() == 3 {
            let mut min_ang = std::f64::consts::PI;
            for i in 0..legs.len() {
                for j in (i + 1)..legs.len() {
                    let a = dot(legs[i].out_dir, legs[j].out_dir)
                        .clamp(-1.0, 1.0)
                        .acos();
                    min_ang = min_ang.min(a);
                }
            }
            if min_ang < 0.85 {
                classify_ramp_gore_kind(&legs, &kept_corridors)
            } else {
                JunctionKind::Standard
            }
        } else {
            JunctionKind::Standard
        };

        let signalized = legs.len() >= 3
            && sig_index
                .query_aabb(
                    [center[0] - signal_snap, center[1] - signal_snap],
                    [center[0] + signal_snap, center[1] + signal_snap],
                )
                .into_iter()
                .any(|si| dist(source.signals[si], center) <= signal_snap);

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

    // 5d. Post-cluster guarded T-snap for residual motor `DeadEnd` clusters whose kerb gap to an
    //     interior corridor fell <= 4.5 m after corridor splitting, absorption, or cluster shift.
    //     Strictly enforces ALL 5 preservation guards (identical to `validate::near_miss_dead_ends`)
    //     so false merges remain 0, and stays completely inert when `auto_merge_gaps == false`.
    if auto_merge_gaps && !clusters.is_empty() && !kept_corridors.is_empty() {
        let mut max_corr_half = lane_w * 2.0;
        for c in &kept_corridors {
            let (hl, hr) = width_params.estimate_corridor_half_widths(c);
            max_corr_half = max_corr_half.max(hl.max(hr));
        }
        let search_r = max_corr_half + 5.0;
        let split_end_eps = 0.25;

        for _pass in 0..2 {
            let corr_index = SpatialIndex2D::bulk_load(
                kept_corridors
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.points.len() >= 2)
                    .map(|(id, c)| {
                        let (mn, mx) = bbox(&c.points);
                        BBoxItem { id, min: mn, max: mx }
                    })
                    .collect(),
            );
            let mut snapped_this_pass = 0usize;
            let mut touched_corridors: HashSet<usize> = HashSet::new();

            let cl_count = clusters.len();
            for cl_a in 0..cl_count {
                if clusters[cl_a].legs.len() != 1 || clusters[cl_a].kind != JunctionKind::DeadEnd {
                    continue;
                }
                let leg_a = clusters[cl_a].legs[0];
                let ci_a = leg_a.corridor_idx;
                let at_start_a = leg_a.at_start;
                if touched_corridors.contains(&ci_a) {
                    continue;
                }
                let ca_len = kept_corridors[ci_a].length();
                {
                    let ca = &kept_corridors[ci_a];
                    // Guard 1: never auto-snap cul-de-sac, noexit, roundabout, switchback, or ped-only.
                    if !is_motor_highway(&ca.highway)
                        || ca.cul_de_sac
                        || ca.noexit
                        || ca.roundabout
                        || ca.is_switchback
                        || ca.points.len() < 2
                    {
                        continue;
                    }
                }
                let pa = clusters[cl_a].center;
                let app_a = [-leg_a.out_dir[0], -leg_a.out_dir[1]];
                let ca_lvl = kept_corridors[ci_a].level_id;
                let ca_hw = kept_corridors[ci_a].highway.clone();
                let ca_sc = kept_corridors[ci_a].start_cluster;
                let ca_ec = kept_corridors[ci_a].end_cluster;

                let mut cands = corr_index.query_aabb(
                    [pa[0] - search_r, pa[1] - search_r],
                    [pa[0] + search_r, pa[1] + search_r],
                );
                cands.sort_unstable();

                // `(ci_t, s_t, q_t, d_cl, kerb_gap, tot_t, ct_id)`
                let mut best: Option<(usize, f64, P2, f64, f64, f64, u64)> = None;
                for ci_t in cands {
                    if ci_t == ci_a || touched_corridors.contains(&ci_t) {
                        continue;
                    }
                    let ct = &kept_corridors[ci_t];
                    if ct.level_id != ca_lvl
                        || ct.is_pedestrian_only()
                        || ct.is_switchback
                        || ct.points.len() < 2
                        || ct.start_cluster == ca_sc
                        || ct.start_cluster == ca_ec
                        || ct.end_cluster == ca_sc
                        || ct.end_cluster == ca_ec
                    {
                        continue;
                    }
                    // Guard 5: modal compatibility
                    if !auto_merge_modal_compatible(&ca_hw, &ct.highway) {
                        continue;
                    }
                    let Some((s_t, u_t, d_cl, q_t)) = project_point_to_polyline(pa, &ct.points) else {
                        continue;
                    };
                    let tot_t = ct.length();
                    if s_t <= 1e-3 || s_t >= tot_t - 1e-3 {
                        continue;
                    }
                    let (hl_t, hr_t) = width_params.estimate_corridor_half_widths(ct);
                    let half_t = if u_t >= 0.0 { hr_t } else { hl_t };
                    let kerb_gap = d_cl - half_t;
                    if kerb_gap > 4.5 || ca_len < d_cl * 1.25 {
                        continue;
                    }
                    // Guard 2: converging approach
                    if d_cl > 1e-4 {
                        let to_q = normalize(sub(q_t, pa));
                        if dot(app_a, to_q) < 0.45 {
                            continue;
                        }
                    }
                    // Guard 3 & 4: building occlusion & grade feasibility
                    if d_cl > 0.25
                        && (segment_occluded_by_buildings(pa, q_t, &source.buildings, &bldg_index)
                            || !grade_feasible(pa, q_t, terrain))
                    {
                        continue;
                    }
                    let score_gap = kerb_gap.max(0.0);
                    let better = best.is_none_or(|b| {
                        let b_gap = b.4.max(0.0);
                        (score_gap < b_gap - 0.1)
                            || ((score_gap - b_gap).abs() <= 0.1
                                && (d_cl < b.3 - 1e-4
                                    || ((d_cl - b.3).abs() <= 1e-4 && ct.id < b.6)))
                    });
                    if better {
                        best = Some((ci_t, s_t, q_t, d_cl, kerb_gap, tot_t, ct.id));
                    }
                }

                let Some((ci_t, s_t, q_t, d_cl, _kerb_gap, tot_t, _)) = best else {
                    continue;
                };

                // Helper to recompute cluster ID & kind after mutating its legs.
                let snap_into_existing = |target_cl: usize,
                                          kept_corridors: &mut [Corridor],
                                          clusters: &mut [JunctionCluster]| {
                    let target_pt = clusters[target_cl].center;
                    let ca = &mut kept_corridors[ci_a];
                    if dist(pa, target_pt) > 1e-3 {
                        if at_start_a {
                            ca.points.insert(0, target_pt);
                        } else {
                            ca.points.push(target_pt);
                        }
                    }
                    let out_dir = snap_corridor_end_and_out_dir(&mut ca.points, at_start_a, target_pt);
                    if at_start_a {
                        ca.start_cluster = target_cl;
                    } else {
                        ca.end_cluster = target_cl;
                    }
                    ca.id = corridor_stable_id(&ca.source_way_ids, ca.level_id, &ca.points);
                    let cl_t = &mut clusters[target_cl];
                    cl_t.legs.push(ClusterLeg {
                        corridor_idx: ci_a,
                        at_start: at_start_a,
                        out_dir,
                        angle_rad: out_dir[1].atan2(out_dir[0]),
                    });
                    cl_t.legs.sort_by(|a, b| a.angle_rad.total_cmp(&b.angle_rad));
                    if cl_t.legs.len() >= 3
                        && matches!(
                            cl_t.kind,
                            JunctionKind::DeadEnd | JunctionKind::CulDeSac | JunctionKind::ThroughJoint
                        )
                    {
                        cl_t.kind = JunctionKind::Standard;
                    } else if cl_t.legs.len() == 2
                        && matches!(cl_t.kind, JunctionKind::DeadEnd | JunctionKind::CulDeSac)
                    {
                        cl_t.kind = JunctionKind::ThroughJoint;
                    }
                    if cl_t.legs.len() >= 3 && !cl_t.signalized {
                        let c = cl_t.center;
                        cl_t.signalized = sig_index
                            .query_aabb([c[0] - signal_snap, c[1] - signal_snap], [c[0] + signal_snap, c[1] + signal_snap])
                            .into_iter()
                            .any(|si| dist(source.signals[si], c) <= signal_snap);
                    }
                    let mut id_parts: Vec<String> = cl_t
                        .legs
                        .iter()
                        .map(|l| {
                            format!(
                                "{}:{}",
                                kept_corridors[l.corridor_idx].id,
                                if l.at_start { "s" } else { "e" }
                            )
                        })
                        .collect();
                    id_parts.sort();
                    id_parts.dedup();
                    cl_t.id = stable_id("cluster", &format!("L{}:{}", cl_t.level_id, id_parts.join(",")));
                    clusters[cl_a].legs.clear();
                };

                let pts_1 = slice_polyline(&kept_corridors[ci_t].points, 0.0, s_t);
                let pts_2 = slice_polyline(&kept_corridors[ci_t].points, s_t, tot_t);
                let can_split = s_t > split_end_eps
                    && s_t < tot_t - split_end_eps
                    && pts_1.len() >= 2
                    && pts_2.len() >= 2
                    && polyline_length(&pts_1) >= 0.2
                    && polyline_length(&pts_2) >= 0.2;

                if !can_split {
                    let target_cl = if s_t <= tot_t * 0.5 {
                        kept_corridors[ci_t].start_cluster
                    } else {
                        kept_corridors[ci_t].end_cluster
                    };
                    if target_cl != ca_sc && target_cl != ca_ec && !clusters[target_cl].legs.is_empty() {
                        snap_into_existing(target_cl, &mut kept_corridors, &mut clusters);
                        touched_corridors.insert(ci_a);
                        touched_corridors.insert(ci_t);
                        auto_merged_gaps += 1;
                        snapped_this_pass += 1;
                    }
                } else {
                    let old_end_cl = kept_corridors[ci_t].end_cluster;
                    let new_cl_idx = clusters.len();
                    let ci_2 = kept_corridors.len();

                    // Build second half of split target corridor `ci_2`.
                    let mut c2 = kept_corridors[ci_t].clone();
                    c2.points = pts_2;
                    c2.start_cluster = new_cl_idx;
                    c2.end_cluster = old_end_cl;
                    let out_c2_start = snap_corridor_end_and_out_dir(&mut c2.points, true, q_t);
                    c2.id = corridor_stable_id(&c2.source_way_ids, c2.level_id, &c2.points);

                    // Trim first half `ci_t` in place.
                    kept_corridors[ci_t].points = pts_1;
                    kept_corridors[ci_t].end_cluster = new_cl_idx;
                    let out_c1_end =
                        snap_corridor_end_and_out_dir(&mut kept_corridors[ci_t].points, false, q_t);
                    kept_corridors[ci_t].id = corridor_stable_id(
                        &kept_corridors[ci_t].source_way_ids,
                        kept_corridors[ci_t].level_id,
                        &kept_corridors[ci_t].points,
                    );

                    // Extend `ci_a` dead-end tip to `q_t` and attach to `new_cl_idx`.
                    {
                        let ca = &mut kept_corridors[ci_a];
                        if d_cl > 1e-3 {
                            if at_start_a {
                                ca.points.insert(0, q_t);
                            } else {
                                ca.points.push(q_t);
                            }
                        }
                    }
                    let out_ca = snap_corridor_end_and_out_dir(
                        &mut kept_corridors[ci_a].points,
                        at_start_a,
                        q_t,
                    );
                    if at_start_a {
                        kept_corridors[ci_a].start_cluster = new_cl_idx;
                    } else {
                        kept_corridors[ci_a].end_cluster = new_cl_idx;
                    }
                    kept_corridors[ci_a].id = corridor_stable_id(
                        &kept_corridors[ci_a].source_way_ids,
                        kept_corridors[ci_a].level_id,
                        &kept_corridors[ci_a].points,
                    );

                    let c2_end_center = clusters[old_end_cl].center;
                    let out_c2_end =
                        snap_corridor_end_and_out_dir(&mut c2.points, false, c2_end_center);
                    c2.id = corridor_stable_id(&c2.source_way_ids, c2.level_id, &c2.points);
                    kept_corridors.push(c2);

                    // Re-point `old_end_cl`'s leg from `(ci_t, false)` to `(ci_2, false)`.
                    for leg in &mut clusters[old_end_cl].legs {
                        if leg.corridor_idx == ci_t && !leg.at_start {
                            leg.corridor_idx = ci_2;
                            leg.out_dir = out_c2_end;
                            leg.angle_rad = out_c2_end[1].atan2(out_c2_end[0]);
                        }
                    }
                    clusters[old_end_cl]
                        .legs
                        .sort_by(|a, b| a.angle_rad.total_cmp(&b.angle_rad));

                    // Build new 3-leg T-junction cluster at `q_t`.
                    let mut new_legs = vec![
                        ClusterLeg {
                            corridor_idx: ci_t,
                            at_start: false,
                            out_dir: out_c1_end,
                            angle_rad: out_c1_end[1].atan2(out_c1_end[0]),
                        },
                        ClusterLeg {
                            corridor_idx: ci_2,
                            at_start: true,
                            out_dir: out_c2_start,
                            angle_rad: out_c2_start[1].atan2(out_c2_start[0]),
                        },
                        ClusterLeg {
                            corridor_idx: ci_a,
                            at_start: at_start_a,
                            out_dir: out_ca,
                            angle_rad: out_ca[1].atan2(out_ca[0]),
                        },
                    ];
                    new_legs.sort_by(|a, b| a.angle_rad.total_cmp(&b.angle_rad));
                    let mut id_parts: Vec<String> = new_legs
                        .iter()
                        .map(|l| {
                            format!(
                                "{}:{}",
                                kept_corridors[l.corridor_idx].id,
                                if l.at_start { "s" } else { "e" }
                            )
                        })
                        .collect();
                    id_parts.sort();
                    id_parts.dedup();
                    let lvl_t = kept_corridors[ci_t].level_id;
                    let is_sig = sig_index
                        .query_aabb(
                            [q_t[0] - signal_snap, q_t[1] - signal_snap],
                            [q_t[0] + signal_snap, q_t[1] + signal_snap],
                        )
                        .into_iter()
                        .any(|si| dist(source.signals[si], q_t) <= signal_snap);
                    let new_kind = if kept_corridors[ci_t].roundabout {
                        JunctionKind::Roundabout
                    } else {
                        JunctionKind::Standard
                    };
                    clusters.push(JunctionCluster {
                        id: stable_id("cluster", &format!("L{lvl_t}:{}", id_parts.join(","))),
                        level_id: lvl_t,
                        center: q_t,
                        kind: new_kind,
                        signalized: is_sig,
                        legs: new_legs,
                        absorbed_way_ids: Vec::new(),
                    });

                    clusters[cl_a].legs.clear();
                    touched_corridors.insert(ci_a);
                    touched_corridors.insert(ci_t);
                    touched_corridors.insert(ci_2);
                    split_crossings += 1;
                    auto_merged_gaps += 1;
                    snapped_this_pass += 1;
                }
            }

            if snapped_this_pass == 0 {
                break;
            }
        }

        // Compact away any emptied DeadEnd clusters and remap corridor cluster indices.
        if clusters.iter().any(|cl| cl.legs.is_empty()) {
            let mut remap = vec![usize::MAX; clusters.len()];
            let mut compacted = Vec::with_capacity(clusters.len());
            for (old_i, cl) in clusters.into_iter().enumerate() {
                if !cl.legs.is_empty() {
                    remap[old_i] = compacted.len();
                    compacted.push(cl);
                }
            }
            for c in &mut kept_corridors {
                c.start_cluster = remap[c.start_cluster];
                c.end_cluster = remap[c.end_cluster];
            }
            clusters = compacted;
        }
    }

    // 6. Generalized `LevelSeam` welding for ALL adjacent-level touchdowns (`|L_a - L_b| == 1`
    //    within `5.0 m`: `L1<->L0`, `L-1<->L0`, `L2<->L1`, `L3<->L2`) plus direct tunnel-to-ground
    //    portals (`|L_a - L_b| == 2` within `0.5 m`, e.g. Stockton Tunnel `L-2 <-> L0`), including
    //    3+-leg ground junctions and mid-block T-touchdowns split in Step 4c!
    let level_seams = detect_and_weld_level_seams(&mut kept_corridors, &mut clusters);

    Ok(CleanedNetwork {
        corridors: kept_corridors,
        clusters,
        folded_footways,
        merged_divided_pairs,
        split_crossings,
        level_seams,
        auto_merged_gaps,
    })
}

/// Detect and horizontally weld all adjacent-level touchdowns (`|L_a - L_b| == 1` within `3.0 m`).
fn detect_and_weld_level_seams(
    corridors: &mut [Corridor],
    clusters: &mut [JunctionCluster],
) -> Vec<LevelSeam> {
    detect_and_weld_level_seams_with_existing(
        corridors,
        clusters,
        &HashSet::new(),
        &HashSet::new(),
    )
}

fn detect_and_weld_level_seams_with_existing(
    corridors: &mut [Corridor],
    clusters: &mut [JunctionCluster],
    existing_terminals: &HashSet<usize>,
    existing_pairs: &HashSet<(usize, usize)>,
) -> Vec<LevelSeam> {
    if clusters.len() < 2 {
        return Vec::new();
    }
    let cl_index = SpatialIndex2D::bulk_load(
        clusters
            .iter()
            .enumerate()
            .map(|(id, cl)| BBoxItem {
                id,
                min: cl.center,
                max: cl.center,
            })
            .collect(),
    );

    // Collect candidate pairs `(dist, struct_cl, base_cl)` where `|L_struct| > |L_base|`.
    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    for a in 0..clusters.len() {
        let ca = &clusters[a];
        if ca.legs.is_empty() {
            continue;
        }
        let mut cands = cl_index.query_aabb(
            [ca.center[0] - 5.05, ca.center[1] - 5.05],
            [ca.center[0] + 5.05, ca.center[1] + 5.05],
        );
        cands.sort_unstable();
        for b in cands {
            if b <= a {
                continue;
            }
            let cb = &clusters[b];
            if cb.legs.is_empty() {
                continue;
            }
            let dl = (ca.level_id - cb.level_id).abs();
            let d = dist(ca.center, cb.center);
            let is_direct_tunnel_portal = dl == 2
                && d <= 0.5
                && (ca.level_id == 0 || cb.level_id == 0)
                && (ca.level_id < 0 || cb.level_id < 0)
                && ca
                    .legs
                    .iter()
                    .chain(cb.legs.iter())
                    .any(|l| {
                        matches!(
                            corridors[l.corridor_idx].level_kind,
                            LevelKind::TunnelBore | LevelKind::CutAndCover
                        ) || corridors[l.corridor_idx].level_id < 0
                    });
            if dl != 1 && !is_direct_tunnel_portal {
                continue;
            }
            if d > 5.0 {
                continue;
            }
            let (s_idx, b_idx) = if ca.level_id.abs() > cb.level_id.abs() {
                (a, b)
            } else {
                (b, a)
            };
            let s_cl = &clusters[s_idx];
            let b_cl = &clusters[b_idx];

            // Stacked mid-span overpasses have `deg >= 2` on BOTH levels -> NEVER weld!
            if s_cl.legs.len() >= 2 && b_cl.legs.len() >= 2 {
                continue;
            }

            if s_cl.legs.len() == 1 {
                // Case A: Terminating elevated/underground structure touching down onto closer-to-ground
                // cluster of ANY degree (`1`, `2`, `3+` legs, e.g. Rincon I-80, Presidio, Octavia, Bayshore).
                let sc = &corridors[s_cl.legs[0].corridor_idx];
                if sc.cul_de_sac || sc.noexit {
                    continue;
                }
                let s_motor = is_motor_highway(&sc.highway);
                let modal_ok = b_cl
                    .legs
                    .iter()
                    .any(|l| is_motor_highway(&corridors[l.corridor_idx].highway) == s_motor);
                if !modal_ok {
                    continue;
                }
                // For extended `3.0 < d <= 5.0 m` search radius, require alignment or shared name
                // so unrelated parallel/perpendicular overpasses never falsely snap onto adjacent streets.
                if d > 3.0 {
                    let s_name = norm_way_name(&sc.name);
                    let app_dir = [-s_cl.legs[0].out_dir[0], -s_cl.legs[0].out_dir[1]];
                    let to_b = normalize(sub(b_cl.center, s_cl.center));
                    let aligned = ((b_cl.legs.len() == 1 || sc.highway.ends_with("_link"))
                        && dot(app_dir, to_b) >= 0.20)
                        || b_cl.legs.iter().any(|l| {
                            let bc = &corridors[l.corridor_idx];
                            if is_motor_highway(&bc.highway) != s_motor {
                                return false;
                            }
                            let same_name = !s_name.is_empty() && s_name == norm_way_name(&bc.name);
                            same_name || dot(app_dir, l.out_dir).abs() >= 0.60
                        });
                    if !aligned {
                        continue;
                    }
                }
                candidates.push((d, s_idx, b_idx));
            } else if b_cl.legs.len() == 1 {
                // Case B: Terminating lower/ground way climbing/descending into a multi-leg
                // structure node -> allow ONLY for ramps (`_link`), matching street name, or
                // motorway/trunk continuity (protects ground alleys ending under a viaduct!).
                let bc = &corridors[b_cl.legs[0].corridor_idx];
                if bc.cul_de_sac || bc.noexit {
                    continue;
                }
                let b_motor = is_motor_highway(&bc.highway);
                let b_name = norm_way_name(&bc.name);
                let app_dir = [-b_cl.legs[0].out_dir[0], -b_cl.legs[0].out_dir[1]];
                let to_s = normalize(sub(s_cl.center, b_cl.center));
                let eligible = s_cl.legs.iter().any(|l| {
                    let sc = &corridors[l.corridor_idx];
                    if is_motor_highway(&sc.highway) != b_motor {
                        return false;
                    }
                    let same_name = !b_name.is_empty() && b_name == norm_way_name(&sc.name);
                    let class_ok = bc.highway.ends_with("_link")
                        || same_name
                        || (d <= 0.5 && is_motorway_class(&bc.highway) && is_motorway_class(&sc.highway));
                    if !class_ok {
                        return false;
                    }
                    d <= 3.0 || same_name || dot(app_dir, to_s) >= 0.20 || dot(app_dir, l.out_dir).abs() >= 0.60
                });
                if eligible {
                    candidates.push((d, s_idx, b_idx));
                }
            }
        }
    }

    candidates.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });

    let mut welded_terminal: HashSet<usize> = existing_terminals.clone();
    let mut welded_pairs: HashSet<(usize, usize)> = existing_pairs.clone();
    let mut seams: Vec<LevelSeam> = Vec::new();

    for (_d, s_idx, b_idx) in candidates {
        let pair_key = (s_idx.min(b_idx), s_idx.max(b_idx));
        if welded_pairs.contains(&pair_key) {
            continue;
        }
        let term_idx = if clusters[s_idx].legs.len() == 1 {
            s_idx
        } else {
            b_idx
        };
        if welded_terminal.contains(&term_idx) {
            continue;
        }
        welded_terminal.insert(term_idx);
        welded_pairs.insert(pair_key);

        // Snap terminal cluster's (x, z) center cleanly onto anchor cluster's center so horizontal
        // seam residual is 0.000 m.
        let anchor_center = if clusters[b_idx].legs.len() >= clusters[s_idx].legs.len() {
            clusters[b_idx].center
        } else {
            clusters[s_idx].center
        };
        for cl_i in [s_idx, b_idx] {
            if clusters[cl_i].legs.len() == 1 && dist(clusters[cl_i].center, anchor_center) > 1e-4 {
                clusters[cl_i].center = anchor_center;
                let leg = clusters[cl_i].legs[0];
                let out_dir = snap_corridor_end_and_out_dir(
                    &mut corridors[leg.corridor_idx].points,
                    leg.at_start,
                    anchor_center,
                );
                clusters[cl_i].legs[0].out_dir = out_dir;
                clusters[cl_i].legs[0].angle_rad = out_dir[1].atan2(out_dir[0]);
            }
        }

        // Update `Corridor::end_levels` on the structure corridor (`|L|` larger) at its touching end.
        let base_level = clusters[b_idx].level_id;
        for leg in &clusters[s_idx].legs {
            let slot = if leg.at_start { 0 } else { 1 };
            corridors[leg.corridor_idx].end_levels[slot] = base_level;
        }

        // Promote single-leg welded clusters from `DeadEnd` -> `LevelTransition`!
        for cl_i in [s_idx, b_idx] {
            if clusters[cl_i].legs.len() == 1 && clusters[cl_i].kind == JunctionKind::DeadEnd {
                clusters[cl_i].kind = JunctionKind::LevelTransition;
            }
        }

        // Order `(upper, lower)` strictly by `upper_level > lower_level`.
        let (upper_cl_idx, lower_cl_idx) = if clusters[s_idx].level_id > clusters[b_idx].level_id {
            (s_idx, b_idx)
        } else {
            (b_idx, s_idx)
        };
        let upper_level = clusters[upper_cl_idx].level_id;
        let lower_level = clusters[lower_cl_idx].level_id;
        let upper_leg = clusters[upper_cl_idx].legs[0];
        let lower_leg = pick_matching_leg(&clusters[lower_cl_idx].legs, upper_leg, corridors);

        let uc = &corridors[upper_leg.corridor_idx];
        let lc = &corridors[lower_leg.corridor_idx];
        let kind = if lower_level < 0
            || matches!(uc.level_kind, LevelKind::TunnelBore | LevelKind::CutAndCover)
            || matches!(lc.level_kind, LevelKind::TunnelBore | LevelKind::CutAndCover)
        {
            LevelSeamKind::TunnelPortal
        } else if uc.level_kind == LevelKind::Ramp
            || lc.level_kind == LevelKind::Ramp
            || uc.highway.ends_with("_link")
            || lc.highway.ends_with("_link")
        {
            LevelSeamKind::RampTouchdown
        } else {
            LevelSeamKind::BridgeAbutment
        };

        let seam_id = stable_id(
            "level_seam",
            &format!(
                "{}:{}",
                clusters[upper_cl_idx].id, clusters[lower_cl_idx].id
            ),
        );
        seams.push(LevelSeam {
            id: seam_id,
            cluster_idx: b_idx,
            upper_cluster_idx: upper_cl_idx,
            lower_cluster_idx: lower_cl_idx,
            upper_corridor_idx: upper_leg.corridor_idx,
            lower_corridor_idx: lower_leg.corridor_idx,
            upper_at_start: upper_leg.at_start,
            lower_at_start: lower_leg.at_start,
            upper_level,
            lower_level,
            pos: anchor_center,
            kind,
        });
    }

    seams
}

fn pick_matching_leg(
    legs: &[ClusterLeg],
    ref_leg: ClusterLeg,
    corridors: &[Corridor],
) -> ClusterLeg {
    let ref_motor = is_motor_highway(&corridors[ref_leg.corridor_idx].highway);
    // Prefer a same-modal leg most collinear with the approaching structure leg (`dot(out_a, out_b)` most negative).
    legs.iter()
        .copied()
        .min_by(|a, b| {
            let ma = is_motor_highway(&corridors[a.corridor_idx].highway) == ref_motor;
            let mb = is_motor_highway(&corridors[b.corridor_idx].highway) == ref_motor;
            mb.cmp(&ma).then_with(|| {
                dot(a.out_dir, ref_leg.out_dir).total_cmp(&dot(b.out_dir, ref_leg.out_dir))
            })
        })
        .unwrap_or(legs[0])
}

/// Phase I O(V + E) planar half-edge cycle extraction on the citywide ground centerline graph.
///
/// Returns `corridor_enclosed_sides[ci] = [left_face_id, right_face_id]`, where index `0` is
/// corridor `ci`'s left side (`-u`) and index `1` is its right side (`+u`). A side is
/// `Some(face_id)` iff walking the planar face keeping that side on the interior traces a
/// bounded positive-area city-block cycle (`4 m² <= area <= 2.5 km²`), guaranteeing S4 agrees
/// on enclosed vs open status across every 128 m tile seam.
pub fn compute_planar_enclosed_sides(net: &CleanedNetwork) -> Vec<[Option<u64>; 2]> {
    let n_corr = net.corridors.len();
    let mut enclosed = vec![[None; 2]; n_corr];
    if n_corr == 0 || net.clusters.is_empty() {
        return enclosed;
    }

    // Half-edge indexing: `2 * ci` = forward (`start_cluster -> end_cluster`, right side = +u = [1]),
    // `2 * ci + 1` = reverse (`end_cluster -> start_cluster`, right side = -u = [0]).
    let active_corr: Vec<bool> = net
        .corridors
        .iter()
        .map(|c| c.level_id == 0 && !c.is_pedestrian_only() && c.points.len() >= 2)
        .collect();

    // Build CCW-sorted outgoing half-edges at each ground cluster (`angle_rad = atan2(dz, dx)`).
    let mut outgoing: Vec<Vec<(usize, f64)>> = vec![Vec::new(); net.clusters.len()];
    for (cl_idx, cl) in net.clusters.iter().enumerate() {
        if cl.level_id != 0 {
            continue;
        }
        for leg in &cl.legs {
            if !active_corr[leg.corridor_idx] {
                continue;
            }
            let he = if leg.at_start {
                2 * leg.corridor_idx
            } else {
                2 * leg.corridor_idx + 1
            };
            outgoing[cl_idx].push((he, leg.angle_rad));
        }
        outgoing[cl_idx].sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    }

    // Map each half-edge to its position in its origin cluster's sorted outgoing list.
    let mut he_origin: Vec<usize> = vec![usize::MAX; n_corr * 2];
    let mut he_dest: Vec<usize> = vec![usize::MAX; n_corr * 2];
    let mut he_pos: Vec<usize> = vec![usize::MAX; n_corr * 2];
    for (ci, c) in net.corridors.iter().enumerate() {
        if !active_corr[ci] {
            continue;
        }
        he_origin[2 * ci] = c.start_cluster;
        he_dest[2 * ci] = c.end_cluster;
        he_origin[2 * ci + 1] = c.end_cluster;
        he_dest[2 * ci + 1] = c.start_cluster;
    }
    for list in &outgoing {
        for (pos, &(he, _)) in list.iter().enumerate() {
            he_pos[he] = pos;
        }
    }

    let mut visited = vec![false; n_corr * 2];
    for start_he in 0..(n_corr * 2) {
        if visited[start_he] || he_pos[start_he] == usize::MAX {
            continue;
        }
        let mut cycle: Vec<usize> = Vec::new();
        let mut cur = start_he;
        let max_steps = n_corr * 2 + 1;
        let mut closed = false;
        for _ in 0..max_steps {
            if visited[cur] {
                closed = cur == start_he;
                break;
            }
            visited[cur] = true;
            cycle.push(cur);
            let dst = he_dest[cur];
            let twin = cur ^ 1;
            let pos = he_pos[twin];
            if dst >= outgoing.len() || pos == usize::MAX || outgoing[dst].is_empty() {
                break;
            }
            let deg = outgoing[dst].len();
            // In `(x east, z south)`, keeping the bounded face on the RIGHT (`right_normal`)
            // steps to the PREVIOUS outgoing edge in ascending `atan2(z, x)` order.
            let next_pos = (pos + deg - 1) % deg;
            cur = outgoing[dst][next_pos].0;
        }
        if !closed || cycle.is_empty() {
            continue;
        }

        // Reconstruct closed polygon ring along the half-edge cycle and compute signed area.
        let mut ring: Vec<P2> = Vec::new();
        for &he in &cycle {
            let ci = he / 2;
            let pts = &net.corridors[ci].points;
            if he % 2 == 0 {
                // Forward: all points except last (avoid duplicating vertex at junction).
                ring.extend_from_slice(&pts[..pts.len().saturating_sub(1)]);
            } else {
                // Reverse: from last down to index 1.
                for k in (1..pts.len()).rev() {
                    ring.push(pts[k]);
                }
            }
        }
        if ring.len() < 3 {
            continue;
        }
        let area = signed_area(&ring);
        if (4.0..=2_500_000.0).contains(&area) {
            let mut key_parts: Vec<String> = cycle
                .iter()
                .map(|&he| format!("{}:{}", net.corridors[he / 2].id, he % 2))
                .collect();
            key_parts.sort();
            let face_id = stable_id("face", &key_parts.join(","));
            for &he in &cycle {
                let ci = he / 2;
                let side_idx = if he % 2 == 0 { 1 } else { 0 };
                enclosed[ci][side_idx] = Some(face_id);
            }
        }
    }

    enclosed
}

/// Merge colliding same-level clusters and absorb swallowed/duplicate corridors cleanly
/// in place while preserving 100% way-ID provenance (`absorbed_way_ids` / `source_way_ids`)
/// and keeping `net.corridors`, `net.clusters`, `net.level_seams`, and `sections` strictly synchronized.
pub(crate) fn merge_clusters_and_fold_corridors(
    net: &mut CleanedNetwork,
    sections: &mut Vec<crate::section::CorridorSection>,
    cluster_merges: &[(usize, usize)],
    absorb_into_cluster: &[(usize, usize)], // (corridor_idx, target_cluster_idx)
    fold_into_corridor: &[(usize, usize)],  // (drop_corridor_idx, host_corridor_idx)
) -> bool {
    if cluster_merges.is_empty() && absorb_into_cluster.is_empty() && fold_into_corridor.is_empty()
    {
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
            if ra < rb {
                p[rb] = ra;
            } else {
                p[ra] = rb;
            }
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
        if ci < net.corridors.len()
            && host_ci < net.corridors.len()
            && ci != host_ci
            && !drop_corr[ci]
        {
            let ways = net.corridors[ci].source_way_ids.clone();
            net.corridors[host_ci].source_way_ids.extend(ways);
            net.corridors[host_ci].source_way_ids.sort();
            net.corridors[host_ci].source_way_ids.dedup();
            drop_corr[ci] = true;
        }
    }
    for &(ci, cl_idx) in absorb_into_cluster {
        if ci < net.corridors.len() && cl_idx < n_cl && !drop_corr[ci] {
            let c = &net.corridors[ci];
            let c0 = c.start_cluster;
            let c1 = c.end_cluster;
            if c0 < n_cl
                && net.clusters[c0].level_id == net.clusters[cl_idx].level_id
                && (c0 == cl_idx || net.clusters[c0].legs.len() >= 2)
            {
                unite(&mut parent, cl_idx, c0);
            }
            if c1 < n_cl
                && net.clusters[c1].level_id == net.clusters[cl_idx].level_id
                && (c1 == cl_idx || net.clusters[c1].legs.len() >= 2)
            {
                unite(&mut parent, cl_idx, c1);
            }
            let r = find(&mut parent, cl_idx);
            extra_absorbed
                .entry(r)
                .or_default()
                .extend(c.source_way_ids.clone());
            drop_corr[ci] = true;
        }
    }

    for (ci, c) in net.corridors.iter().enumerate() {
        if drop_corr[ci] || (c.roundabout && c.length() >= 15.0) {
            continue;
        }
        let r0 = find(&mut parent, c.start_cluster);
        let r1 = find(&mut parent, c.end_cluster);
        if r0 == r1 {
            extra_absorbed
                .entry(r0)
                .or_default()
                .extend(c.source_way_ids.clone());
            drop_corr[ci] = true;
        }
    }

    // Preserve special cluster kinds (`SlipLaneTriangle`, `DivergingDiamond`, `LevelTransition`) per root.
    let mut root_special_kind: BTreeMap<usize, JunctionKind> = BTreeMap::new();
    let mut root_acc: BTreeMap<usize, (i8, P2, f64, bool, Vec<String>)> = BTreeMap::new();
    for (ci_old, cl) in net.clusters.iter().enumerate() {
        let r = find(&mut parent, ci_old);
        if matches!(
            cl.kind,
            JunctionKind::DivergingDiamond
                | JunctionKind::SlipLaneTriangle
                | JunctionKind::LevelTransition
        ) {
            root_special_kind.entry(r).or_insert(cl.kind);
        }
        let w = cl.legs.len().max(1) as f64;
        let entry = root_acc
            .entry(r)
            .or_insert_with(|| (cl.level_id, [0.0, 0.0], 0.0, false, Vec::new()));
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

    // Compact surviving corridors and sections in lockstep, keeping old->new map for `level_seams`.
    let mut old_corr_to_new: Vec<Option<usize>> = vec![None; net.corridors.len()];
    let mut new_corridors = Vec::with_capacity(net.corridors.len());
    let mut new_sections = Vec::with_capacity(sections.len());
    for (ci, (c, mut sec)) in net.corridors.drain(..).zip(sections.drain(..)).enumerate() {
        if drop_corr[ci] {
            continue;
        }
        let new_idx = new_corridors.len();
        old_corr_to_new[ci] = Some(new_idx);
        sec.corridor_idx = new_idx;
        new_corridors.push(c);
        new_sections.push(sec);
    }

    let mut root_to_new_cl: BTreeMap<usize, usize> = BTreeMap::new();
    let mut new_clusters: Vec<JunctionCluster> = Vec::new();
    let mut new_cl_root: Vec<usize> = Vec::new();
    for (new_ci, c) in new_corridors.iter_mut().enumerate() {
        let r0 = find(&mut parent, c.start_cluster);
        let r1 = find(&mut parent, c.end_cluster);
        for (is_start, r) in [(true, r0), (false, r1)] {
            let new_cl_idx = *root_to_new_cl.entry(r).or_insert_with(|| {
                let idx = new_clusters.len();
                let (lvl, _, _, signalized, absorbed_way_ids) = root_acc
                    .get(&r)
                    .cloned()
                    .unwrap_or((c.level_id, [0.0, 0.0], 1.0, false, Vec::new()));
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
                new_cl_root.push(r);
                idx
            });
            let center = new_clusters[new_cl_idx].center;
            let cum = arc_lengths(&c.points);
            let tot = *cum.last().unwrap_or(&0.0);
            let probe = (tot * 0.35).clamp(1.0, 10.0).min(tot);
            let sample_s = if is_start {
                probe
            } else {
                (tot - probe).max(0.0)
            };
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

    for (cl_i, cl) in new_clusters.iter_mut().enumerate() {
        let mut seen = HashSet::new();
        cl.legs.retain(|l| seen.insert((l.corridor_idx, l.at_start)));
        cl.legs.sort_by(|a, b| a.angle_rad.total_cmp(&b.angle_rad));
        let mut id_parts: Vec<String> = cl
            .legs
            .iter()
            .map(|l| {
                format!(
                    "{}:{}",
                    new_corridors[l.corridor_idx].id,
                    if l.at_start { "s" } else { "e" }
                )
            })
            .collect();
        id_parts.sort();
        cl.id = stable_id("cluster", &format!("L{}:{}", cl.level_id, id_parts.join(",")));
        let has_roundabout = cl.legs.iter().any(|l| new_corridors[l.corridor_idx].roundabout);
        let has_ramp = cl
            .legs
            .iter()
            .any(|l| new_corridors[l.corridor_idx].highway.ends_with("_link"));
        let has_cul = cl.legs.iter().any(|l| new_corridors[l.corridor_idx].cul_de_sac);
        let special = root_special_kind.get(&new_cl_root[cl_i]).copied();
        cl.kind = if has_roundabout {
            JunctionKind::Roundabout
        } else if special == Some(JunctionKind::DivergingDiamond) && cl.legs.len() >= 4 {
            JunctionKind::DivergingDiamond
        } else if cl.legs.len() == 1 {
            if special == Some(JunctionKind::LevelTransition) {
                JunctionKind::LevelTransition
            } else if has_cul {
                JunctionKind::CulDeSac
            } else {
                JunctionKind::DeadEnd
            }
        } else if cl.legs.len() == 2 {
            JunctionKind::ThroughJoint
        } else if special == Some(JunctionKind::SlipLaneTriangle) && cl.legs.len() == 3 {
            JunctionKind::SlipLaneTriangle
        } else if has_ramp && cl.legs.len() == 3 {
            let mut min_ang = std::f64::consts::PI;
            for i in 0..cl.legs.len() {
                for j in (i + 1)..cl.legs.len() {
                    let a = dot(cl.legs[i].out_dir, cl.legs[j].out_dir)
                        .clamp(-1.0, 1.0)
                        .acos();
                    min_ang = min_ang.min(a);
                }
            }
            if min_ang < 0.85 {
                classify_ramp_gore_kind(&cl.legs, &new_corridors)
            } else {
                JunctionKind::Standard
            }
        } else {
            JunctionKind::Standard
        };
        cl.signalized = cl.signalized && cl.legs.len() >= 3;
    }

    // Remap `level_seams` cleanly onto compacted cluster & corridor indices!
    // If a stub corridor attached to either cluster was folded during merge, re-pick a surviving
    // matching leg from the still-live cluster instead of dropping the seam.
    let mut new_seams = Vec::with_capacity(net.level_seams.len());
    let mut existing_pairs: HashSet<(usize, usize)> = HashSet::new();
    let mut existing_terms: HashSet<usize> = HashSet::new();
    for mut seam in net.level_seams.drain(..) {
        let Some(&new_base) = (seam.cluster_idx < n_cl)
            .then(|| root_to_new_cl.get(&find(&mut parent, seam.cluster_idx)))
            .flatten()
        else {
            continue;
        };
        let Some(&new_upper_cl) = (seam.upper_cluster_idx < n_cl)
            .then(|| root_to_new_cl.get(&find(&mut parent, seam.upper_cluster_idx)))
            .flatten()
        else {
            continue;
        };
        let Some(&new_lower_cl) = (seam.lower_cluster_idx < n_cl)
            .then(|| root_to_new_cl.get(&find(&mut parent, seam.lower_cluster_idx)))
            .flatten()
        else {
            continue;
        };
        if new_clusters[new_upper_cl].legs.is_empty() || new_clusters[new_lower_cl].legs.is_empty() {
            continue;
        }
        let pair_key = (new_upper_cl.min(new_lower_cl), new_upper_cl.max(new_lower_cl));
        if !existing_pairs.insert(pair_key) {
            continue;
        }
        let upper_leg = old_corr_to_new
            .get(seam.upper_corridor_idx)
            .copied()
            .flatten()
            .and_then(|uc| {
                new_clusters[new_upper_cl]
                    .legs
                    .iter()
                    .copied()
                    .find(|l| l.corridor_idx == uc && l.at_start == seam.upper_at_start)
                    .or_else(|| {
                        new_clusters[new_upper_cl]
                            .legs
                            .iter()
                            .copied()
                            .find(|l| l.corridor_idx == uc)
                    })
            })
            .unwrap_or(new_clusters[new_upper_cl].legs[0]);
        let lower_leg = old_corr_to_new
            .get(seam.lower_corridor_idx)
            .copied()
            .flatten()
            .and_then(|lc| {
                new_clusters[new_lower_cl]
                    .legs
                    .iter()
                    .copied()
                    .find(|l| l.corridor_idx == lc && l.at_start == seam.lower_at_start)
                    .or_else(|| {
                        new_clusters[new_lower_cl]
                            .legs
                            .iter()
                            .copied()
                            .find(|l| l.corridor_idx == lc)
                    })
            })
            .unwrap_or_else(|| {
                pick_matching_leg(&new_clusters[new_lower_cl].legs, upper_leg, &new_corridors)
            });

        seam.cluster_idx = new_base;
        seam.upper_cluster_idx = new_upper_cl;
        seam.lower_cluster_idx = new_lower_cl;
        seam.upper_corridor_idx = upper_leg.corridor_idx;
        seam.upper_at_start = upper_leg.at_start;
        seam.lower_corridor_idx = lower_leg.corridor_idx;
        seam.lower_at_start = lower_leg.at_start;
        seam.pos = new_clusters[new_base].center;
        if new_clusters[new_upper_cl].legs.len() == 1 {
            existing_terms.insert(new_upper_cl);
        }
        if new_clusters[new_lower_cl].legs.len() == 1 {
            existing_terms.insert(new_lower_cl);
        }
        new_seams.push(seam);
    }
    // Weld any adjacent-level terminal clusters newly exposed when stub corridors folded.
    let extra_seams = detect_and_weld_level_seams_with_existing(
        &mut new_corridors,
        &mut new_clusters,
        &existing_terms,
        &existing_pairs,
    );
    new_seams.extend(extra_seams);

    net.corridors = new_corridors;
    net.clusters = new_clusters;
    net.level_seams = new_seams;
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
        assert_eq!(
            net.folded_footways, 1,
            "parallel mapped footway must fold into sidewalk evidence"
        );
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
            // Sort by id to match S1's canonical way-id order (`mw-ew-eb` before `mw-ew-wb`).
            let mut src = build_world_hardset_network("motorway-stack-interchange").unwrap();
            src.ways.retain(|w| matches!(w.id.as_str(), "mw-ew-wb" | "mw-ew-eb"));
            src.ways.sort_by(|a, b| a.id.cmp(&b.id));
            for way in &mut src.ways {
                way.highway = "secondary".into();
                way.bridge = false;
                way.layer = 0;
            }
            src.ways[0].sidewalk_left_m = Some(0.0);
            let other = &mut src.ways[1];
            if reverse_points {
                other.points.reverse();
                other.oneway = SourceOneway::Forward;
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
        assert!(
            net.merged_divided_pairs >= 1,
            "divided EB/WB motorway must merge into one median corridor"
        );
        assert!(net.corridors.iter().any(|c| c.divided_median_m > 0.0));
        assert!(
            !net.level_seams.is_empty(),
            "L1 exit ramp touching down onto L0 Surface Blvd must emit a LevelSeam"
        );
    }
}
