//! S7 Bound `StreetContract`:
//! - `TrafficGraph` (drivable lanes, `VehicleEnvelope`, `LaneRole`, `TurnArc`s,
//!   `TaperTransition`s, `MergeZone`s, `TurnConflict`s, `EmergencyCorridorRule`,
//!   `EmergencyShoulder`s — mirrored cleanly for `DrivingSide::Right` & `Left`!)
//! - `ParkingMap` (typed legal `ParkingBay`s strictly clear of every `NoParkMask`:
//!   red daylighting, hydrants, crosswalks, driveways, bike/travel lanes, bridges, tunnels!)
//! - `PedestrianGraph` (continuous block-perimeter throughways, curb ramps at both
//!   ends of every crossing, crosswalk bands, plazas, stairways)
//! - `IntersectionSignalPlan` (synchronized vehicle + pedestrian signal phases with
//!   `fdw_s = ceil(crosswalk_len_m / walk_speed_mps)` and ZERO phase contradictions!)
//! - Region-driven pavement markings (`MarkingSpec`) + `eo_data::sim_source::TrafficPlan` adapter.
//!
//! Coordinated byte-for-byte with `@traffic` (#7 + #10).

use crate::access::AccessAndRoadsideLayout;
use crate::blocks::BlockLayout;
use crate::geom2d::{
    P2, add, arc_lengths, cross, dist, dot, ensure_positive_winding, intersect_segments,
    left_normal, normalize, offset_polyline, offset_polyline_varying, polygons_strictly_overlap,
    right_normal, sample_polyline, scale, sub,
};
use crate::ingest::{LotStallAngle, ParkingSideHint, SourceNetwork};
use crate::junction::{CurbRampSpec, JunctionLayout};
use crate::network::{CleanedNetwork, LevelKind};
use crate::section::{CorridorSection, LaneRole, MergePriority, StripKind, TaperKind};
use crate::stable_id;
use anyhow::Result;
use eo_data::sim_source::{TrafficJunction, TrafficLane, TrafficPlan, TrafficSection};
use eo_data::standards::{CenterLineColor, CrosswalkStyle, DrivingSide, EmergencyCorridorRule, Rulebook};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleEnvelope {
    pub max_length_m: f64,
    pub max_width_m: f64,
    pub max_height_m: f64,
    pub min_turn_radius_m: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DrivableLane {
    pub id: u64,
    pub corridor_id: u64,
    pub way_id: String,
    pub level_id: i8,
    pub kind: StripKind,
    pub role: LaneRole,
    pub direction: i8,
    pub centerline_3d: Vec<[f64; 3]>,
    pub width_m: f64,
    pub speed_limit_mps: f64,
    pub envelope: VehicleEnvelope,
    pub left_change_legal: bool,
    pub right_change_legal: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TurnMovement {
    Through,
    Left,
    Right,
    UTurn,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurnArc {
    pub id: u64,
    pub junction_id: u64,
    pub from_lane_id: u64,
    pub to_lane_id: u64,
    pub movement: TurnMovement,
    pub points_3d: Vec<[f64; 3]>,
    pub envelope: VehicleEnvelope,
    pub yields_to_crosswalks: Vec<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaperTransition {
    pub from_lane_id: u64,
    pub to_lane_ids: Vec<u64>,
    pub kind: TaperKind,
    pub start_s: f64,
    pub length_m: f64,
    pub merge_priority: MergePriority,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MergeZone {
    pub id: u64,
    pub continuing_lane_id: u64,
    pub dropping_lane_id: u64,
    pub start_s: f64,
    pub end_s: f64,
    pub priority: MergePriority,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TurnConflict {
    pub arc_a: u64,
    pub arc_b: u64,
    pub point_xz: P2,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EmergencyShoulder {
    pub lane_id: u64,
    pub curb_side: i8,
    pub offset_m: f64,
    pub width_m: f64,
    pub level_id: i8,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TrafficGraph {
    pub lanes: Vec<DrivableLane>,
    pub turn_arcs: Vec<TurnArc>,
    pub tapers: Vec<TaperTransition>,
    pub merges: Vec<MergeZone>,
    pub conflicts: Vec<TurnConflict>,
    pub emergency_corridor: EmergencyCorridorRule,
    pub emergency_shoulders: Vec<EmergencyShoulder>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParkingBayKind {
    ParallelCurbBay,
    AngledCurbBay45,
    AngledCurbBay60,
    PerpendicularBay90,
    SurfaceLotStall,
    DrivewayPad,
    LoadingZone,
    BusStop,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParkingBay {
    pub id: u64,
    pub corridor_id: u64,
    pub level_id: i8,
    pub kind: ParkingBayKind,
    pub origin_3d: [f64; 3],
    pub heading_rad: f64,
    pub length_m: f64,
    pub width_m: f64,
    pub curb_side: i8,
    pub envelope: VehicleEnvelope,
    pub adjacent_lane_id: u64,
    pub entry_s: f64,
    pub exit_s: f64,
    pub polygon_2d: Vec<P2>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NoParkReason {
    RedCurbDaylighting,
    HydrantClearance,
    CrosswalkBuffer,
    DrivewayApron,
    BikeLane,
    TravelLane,
    BridgeDeck,
    TunnelBore,
    BusZone,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NoParkMask {
    pub id: u64,
    pub reason: NoParkReason,
    pub polygon_2d: Vec<P2>,
    pub level_id: i8,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ParkingMap {
    pub bays: Vec<ParkingBay>,
    pub no_park_masks: Vec<NoParkMask>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PedCrosswalkBand {
    pub id: u64,
    pub cluster_id: u64,
    pub corridor_idx: usize,
    pub level_id: i8,
    pub center_line: [P2; 2],
    pub width_m: f64,
    pub length_m: f64,
    pub polygon_2d: Vec<P2>,
    pub ramp_ids: [Option<u64>; 2],
    pub signalized: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PedestrianGraph {
    pub throughway_loops: Vec<Vec<P2>>,
    pub curb_ramps: Vec<CurbRampSpec>,
    pub crosswalks: Vec<PedCrosswalkBand>,
    pub plazas: Vec<Vec<P2>>,
    pub stairways: Vec<Vec<P2>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PedSignalHead {
    pub crosswalk_id: u64,
    pub walk_s: f64,
    pub fdw_s: f64,
    pub buffer_s: f64,
    pub dont_walk_s: f64,
    pub crosswalk_len_m: f64,
    pub walk_speed_mps: f64,
    pub ends_3d: [[f64; 3]; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SignalPhase {
    pub id: u32,
    pub green_s: f64,
    pub yellow_s: f64,
    pub all_red_s: f64,
    pub protected_turns: Vec<u64>,
    pub permissive_turns: Vec<u64>,
    #[serde(default)]
    pub vehicle_movements: Vec<u64>,
    pub ped_heads: Vec<PedSignalHead>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntersectionSignalPlan {
    pub junction_id: u64,
    pub center_xz: P2,
    pub driving_side: DrivingSide,
    pub cycle_s: f64,
    pub lpi_s: f64,
    pub phases: Vec<SignalPhase>,
    pub turn_on_red_allowed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MarkingKind {
    CenterLineDouble,
    CenterLineSingle,
    LaneDividerBroken,
    LaneDividerSolid,
    LaneDropDotted,
    StopBar,
    CrosswalkBar,
    RedCurbPaint,
    ParkingStallTick,
    BikeLaneLine,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MarkingSpec {
    pub id: u64,
    pub kind: MarkingKind,
    pub color_rgb: [u8; 3],
    pub width_m: f64,
    pub dashed: bool,
    pub points: Vec<P2>,
    pub level_id: i8,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StreetContract {
    pub driving_side: DrivingSide,
    pub rulebook_id: String,
    pub traffic_graph: TrafficGraph,
    pub parking_map: ParkingMap,
    pub pedestrian_graph: PedestrianGraph,
    pub signal_plans: Vec<IntersectionSignalPlan>,
    pub markings: Vec<MarkingSpec>,
    pub traffic_plan: TrafficPlan,
}

fn rect_along(p0: P2, p1: P2, half_w: f64) -> Vec<P2> {
    let d = normalize(sub(p1, p0));
    let rn = right_normal(d);
    let mut ring = vec![
        add(p0, scale(rn, -half_w)),
        add(p1, scale(rn, -half_w)),
        add(p1, scale(rn, half_w)),
        add(p0, scale(rn, half_w)),
    ];
    ensure_positive_winding(&mut ring);
    ring
}

/// Build the complete bound S7 `StreetContract` from S1–S6 + `Rulebook`.
pub fn build_street_contract(
    source: &SourceNetwork,
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    access: &AccessAndRoadsideLayout,
    rb: &Rulebook,
) -> Result<StreetContract> {
    let side = rb.driving_side();
    let emergency_rule = rb.emergency_corridor_rule();
    let gutter_w = rb.gutter_width()?;
    let bike_w_min = rb.bike_lane_width_min()?;
    let urban_speed = rb.speed_urban_mps()?;
    let veh_max_w = rb.vehicle_width_max()?;
    let headroom_loc = rb.headroom_local()?;
    let headroom_fwy = rb.headroom_freeway()?;
    let corner_r_max = rb.corner_radius_max()?;
    let lane_w_urban = rb.lane_width_urban()?;
    let par_len = rb.parking_parallel_length()?;
    let par_min_len = rb.parking_parallel_min_length()?;
    let par_w = rb.parking_parallel_width()?;
    let daylight_m = rb.no_park_crosswalk_daylighting()?;
    let hydrant_clear_m = rb.no_park_fire_hydrant()?;
    let sig_clear_m = rb.no_park_signalized_approach()?;
    let drv_clear_m = rb.no_park_driveway()?;
    let ramp_clear_m = rb.no_park_curb_ramp()?;
    let cw_min_w = rb.crosswalk_min_width()?;
    let cw_bar_w = rb.crosswalk_bar_width()?;
    let cw_bar_sp = rb.crosswalk_bar_spacing()?;
    let stop_bar_w = rb.limit_line_width()?;
    let stop_bar_setback = rb.limit_line_setback()?;
    let line_w_min = rb.line_width_local_min()?;
    let line_w_max = rb.line_width_local_max()?;
    let double_gap = rb.double_line_spacing()?;
    let ped_walk_s = rb.ped_walk_min_s()?;
    let ped_speed = rb.ped_walk_speed_mps()?;
    let ped_buf_s = rb.ped_buffer_s()?;
    let ped_lpi_s = rb.ped_lpi_s()?;
    let all_red_s = rb.all_red_clearance_s()?;
    let turn_on_red = rb.turn_on_red_allowed();

    let center_rgb = match rb.center_line_color() {
        CenterLineColor::Yellow => [242, 198, 52],
        CenterLineColor::White => [242, 242, 242],
    };
    let white_rgb = [242, 242, 242];
    let red_rgb = [206, 46, 42];

    let mut lanes: Vec<DrivableLane> = Vec::new();
    let mut tapers: Vec<TaperTransition> = Vec::new();
    let mut merges: Vec<MergeZone> = Vec::new();
    let mut emergency_shoulders: Vec<EmergencyShoulder> = Vec::new();
    let mut no_park_masks: Vec<NoParkMask> = Vec::new();
    let mut parking_bays: Vec<ParkingBay> = Vec::new();
    let mut markings: Vec<MarkingSpec> = Vec::new();

    // Map `(corridor_idx, arriving_at_end: bool)` -> list of lane indices for junction turn arcs.
    let mut corridor_lanes: HashMap<usize, Vec<usize>> = HashMap::new();

    // 1. Emit drivable lanes, bike lanes, taper/merge transitions, emergency shoulders,
    //    and non-parkable masks (travel lanes, bike lanes, bridge decks, tunnel bores).
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if c.is_pedestrian_only() || tc.centerline.len() < 2 || tc.carriageway_polygon.len() < 3 {
            continue;
        }
        let way_id = c.source_way_ids.first().cloned().unwrap_or_else(|| c.id.to_string());
        let headroom = if c.is_motorway_or_ramp() { headroom_fwy } else { headroom_loc };

        // Bridge decks and tunnel bores are globally masked NoPark.
        if matches!(c.level_kind, LevelKind::BridgeDeck | LevelKind::Ramp) {
            no_park_masks.push(NoParkMask {
                id: stable_id("nopark-deck", &c.id.to_string()),
                reason: NoParkReason::BridgeDeck,
                polygon_2d: tc.carriageway_polygon.clone(),
                level_id: c.level_id,
            });
        } else if matches!(c.level_kind, LevelKind::TunnelBore | LevelKind::CutAndCover) {
            no_park_masks.push(NoParkMask {
                id: stable_id("nopark-tunnel", &c.id.to_string()),
                reason: NoParkReason::TunnelBore,
                polygon_2d: tc.carriageway_polygon.clone(),
                level_id: c.level_id,
            });
        }

        let dir_counts: HashMap<i8, usize> = sec
            .strips
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane())
            .fold(HashMap::new(), |mut acc, s| {
                *acc.entry(s.direction).or_default() += 1;
                acc
            });

        let hl0 = sec.carriageway_half_left_at(0.0).max(0.5);
        let hr0 = sec.carriageway_half_right_at(0.0).max(0.5);
        let mut c_lane_indices = Vec::new();
        for s in &sec.strips {
            if s.kind.is_drivable_motor_lane() || s.kind == StripKind::BikeOnly {
                let u = s.center_u();
                let mut pts2 = offset_polyline_varying(&tc.centerline, |ds| {
                    let cur_s = tc.trim_start_m + ds;
                    let cur_hl = sec.carriageway_half_left_at(cur_s) * tc.left_scale;
                    let cur_hr = sec.carriageway_half_right_at(cur_s) * tc.right_scale;
                    if u < 0.0 {
                        let ratio = (cur_hl / hl0).clamp(0.0, 1.0);
                        let max_neg = (cur_hl - 0.15).max(0.0);
                        (u * ratio).clamp(-max_neg, 0.0)
                    } else if u > 0.0 {
                        let ratio = (cur_hr / hr0).clamp(0.0, 1.0);
                        let max_pos = (cur_hr - 0.15).max(0.0);
                        (u * ratio).clamp(0.0, max_pos)
                    } else {
                        0.0
                    }
                });
                if s.direction < 0 {
                    pts2.reverse();
                }
                let pts3: Vec<[f64; 3]> = pts2.iter().map(|p| [p[0], 0.0, p[1]]).collect();
                let is_bike = s.kind == StripKind::BikeOnly;
                let max_w = if is_bike {
                    s.width().min(bike_w_min * 0.75)
                } else {
                    s.width().min(veh_max_w)
                };
                let max_l = if is_bike {
                    par_w
                } else if c.is_motorway_or_ramp() {
                    par_len * 2.5
                } else {
                    par_len * 2.0
                };
                let lane_id = stable_id("lane", &format!("{}:{}", c.id, s.ordinal));
                let same_dir_n = dir_counts.get(&s.direction).copied().unwrap_or(1);
                let lane_idx = lanes.len();
                lanes.push(DrivableLane {
                    id: lane_id,
                    corridor_id: c.id,
                    way_id: way_id.clone(),
                    level_id: c.level_id,
                    kind: s.kind,
                    role: s.role.unwrap_or(LaneRole::AllMovements),
                    direction: s.direction,
                    centerline_3d: pts3,
                    width_m: s.width(),
                    speed_limit_mps: if is_bike {
                        sec.speed_limit_mps.min(urban_speed * 0.6)
                    } else {
                        sec.speed_limit_mps
                    },
                    envelope: VehicleEnvelope {
                        max_length_m: max_l,
                        max_width_m: max_w,
                        max_height_m: headroom,
                        min_turn_radius_m: corner_r_max + lane_w_urban,
                    },
                    left_change_legal: !is_bike && same_dir_n >= 2,
                    right_change_legal: !is_bike && same_dir_n >= 2,
                });
                c_lane_indices.push(lane_idx);

                // Every active travel lane and bike lane is explicitly masked NoPark!
                let strip_poly = crate::geom2d::strip_polygon(&tc.centerline, |_| s.u_lo, |_| s.u_hi);
                no_park_masks.push(NoParkMask {
                    id: stable_id("nopark-strip", &format!("{}:{}", c.id, s.ordinal)),
                    reason: if is_bike { NoParkReason::BikeLane } else { NoParkReason::TravelLane },
                    polygon_2d: strip_poly,
                    level_id: c.level_id,
                });
            }
        }

        // Emit taper transitions & zipper merge zones + dedicated turn-pocket lanes where S2 has tapers!
        let tc_len = crate::geom2d::polyline_length(&tc.centerline);
        let orig_len = c.length().max(1e-6);
        for (ti, t) in sec.tapers.iter().enumerate() {
            let motor_indices: Vec<usize> = c_lane_indices
                .iter()
                .copied()
                .filter(|&li| lanes[li].kind.is_drivable_motor_lane())
                .collect();
            if motor_indices.is_empty() {
                continue;
            }
            if t.kind == TaperKind::TurnPocket || t.kind == TaperKind::Split1To2 {
                let role = t.pocket_role.unwrap_or(LaneRole::LeftTurnOnly);
                let pocket_id = stable_id("pocket-lane", &format!("{}:{ti}", c.id));
                // Pick the forward (+1) drivable motor lane closest to the median (fallback: first motor lane).
                let fwd_motors: Vec<usize> = motor_indices
                    .iter()
                    .copied()
                    .filter(|&li| lanes[li].direction > 0)
                    .collect();
                let base_li = if !fwd_motors.is_empty() {
                    // `strips` are sorted -u..+u: in RHT (+u forward) index 0 is closest to median;
                    // in LHT (-u forward) the last forward lane is closest to median.
                    if side == DrivingSide::Right {
                        fwd_motors[0]
                    } else {
                        *fwd_motors.last().unwrap()
                    }
                } else {
                    motor_indices[0]
                };
                let mut pocket = lanes[base_li].clone();
                pocket.id = pocket_id;
                pocket.kind = StripKind::TurnOnly;
                pocket.role = role;
                pocket.left_change_legal = false;
                pocket.right_change_legal = false;
                // Offset pocket lane laterally from the base lane's own travel-ordered centerline:
                // in (x east, z south), `offset_polyline` uses `right_normal`, so `-shift` is left of travel
                // and `+shift` is right of travel regardless of RHT/LHT.
                let base_pts_2d: Vec<P2> = lanes[base_li].centerline_3d.iter().map(|p| [p[0], p[2]]).collect();
                let shift_mag = 0.5 * (lanes[base_li].width_m + rb.turn_lane_width()?);
                let pocket_shift = match role {
                    LaneRole::LeftTurnOnly => -shift_mag,
                    LaneRole::RightTurnOnly => shift_mag,
                    _ => 0.0,
                };
                let shifted = offset_polyline(&base_pts_2d, pocket_shift);
                pocket.centerline_3d = shifted.iter().map(|p| [p[0], 0.0, p[1]]).collect();
                let base_id = lanes[base_li].id;
                let new_li = lanes.len();
                lanes.push(pocket);
                c_lane_indices.push(new_li);

                let taper_len = (t.s_end - t.s_start).min(tc_len * 0.45).max(1.0);
                let storage_len = (orig_len - t.s_end).max(0.0).min(tc_len * 0.40);
                let start_s = (tc_len - taper_len - storage_len).max(0.0);

                tapers.push(TaperTransition {
                    from_lane_id: base_id,
                    to_lane_ids: vec![base_id, pocket_id],
                    kind: t.kind,
                    start_s,
                    length_m: taper_len,
                    merge_priority: t.merge_priority,
                });
            } else if t.kind == TaperKind::Drop2To1 {
                // Pick two same-direction motor lanes (prefer forward +1, else any direction with >= 2 lanes).
                let fwd_motors: Vec<usize> = motor_indices
                    .iter()
                    .copied()
                    .filter(|&li| lanes[li].direction > 0)
                    .collect();
                let bwd_motors: Vec<usize> = motor_indices
                    .iter()
                    .copied()
                    .filter(|&li| lanes[li].direction < 0)
                    .collect();
                let pair_list = if fwd_motors.len() >= 2 {
                    &fwd_motors
                } else if bwd_motors.len() >= 2 {
                    &bwd_motors
                } else {
                    &motor_indices
                };
                let (cont_li, drop_li) = if pair_list.len() >= 2 {
                    let dir = lanes[pair_list[0]].direction;
                    // Inner (median-side) lane continues, outer (curb-side) lane drops.
                    let inner_first = (side == DrivingSide::Right && dir > 0)
                        || (side == DrivingSide::Left && dir < 0);
                    if inner_first {
                        (pair_list[0], *pair_list.last().unwrap())
                    } else {
                        (*pair_list.last().unwrap(), pair_list[0])
                    }
                } else {
                    (pair_list[0], pair_list[0])
                };
                let cont_id = lanes[cont_li].id;
                let drop_id = lanes[drop_li].id;
                let taper_len = (t.s_end - t.s_start).min(tc_len * 0.75).max(1.0);
                let start_s = (tc_len - taper_len).max(0.0);
                let end_s = tc_len.max(start_s + 1.0);
                tapers.push(TaperTransition {
                    from_lane_id: drop_id,
                    to_lane_ids: vec![cont_id],
                    kind: TaperKind::Drop2To1,
                    start_s,
                    length_m: taper_len,
                    merge_priority: MergePriority::ZipperAlternate,
                });
                merges.push(MergeZone {
                    id: stable_id("merge", &format!("{}:{ti}", c.id)),
                    continuing_lane_id: cont_id,
                    dropping_lane_id: drop_id,
                    start_s,
                    end_s,
                    priority: MergePriority::ZipperAlternate,
                });
                // Dotted lane-drop marking along taper.
                markings.push(MarkingSpec {
                    id: stable_id("mark-drop", &format!("{}:{ti}", c.id)),
                    kind: MarkingKind::LaneDropDotted,
                    color_rgb: white_rgb,
                    width_m: line_w_min,
                    dashed: true,
                    points: tc.centerline.clone(),
                    level_id: c.level_id,
                });
            }
        }

        // Emergency pull-over shoulders (ONLY on legal shoulder or curbside parking strip, NEVER sidewalks!).
        let sh_strips: Vec<_> = sec
            .strips
            .iter()
            .filter(|s| matches!(s.kind, StripKind::EmergencyShoulder | StripKind::Parking))
            .collect();
        for &li in &c_lane_indices {
            let lane = &lanes[li];
            if lane.kind == StripKind::BikeOnly {
                continue;
            }
            let curb_sgn = (lane.direction as f64 * side.curb_side_sign()).signum() as i8;
            // Find matching curb-side shoulder/parking strip on this side of the corridor.
            if let Some(sh) = sh_strips
                .iter()
                .find(|s| (s.center_u() >= 0.0) == (curb_sgn > 0))
            {
                emergency_shoulders.push(EmergencyShoulder {
                    lane_id: lane.id,
                    curb_side: curb_sgn,
                    offset_m: sh.center_u(),
                    width_m: sh.width(),
                    level_id: c.level_id,
                });
            }
        }

        // Centerline & lane-divider markings in regional color (Yellow US, White Japan/Netherlands).
        if c.oneway == crate::ingest::SourceOneway::Both && c.divided_median_m <= 0.05 {
            let half_gap = 0.5 * (double_gap + line_w_max);
            for (k, off) in [(-half_gap), half_gap].into_iter().enumerate() {
                markings.push(MarkingSpec {
                    id: stable_id("mark-cl", &format!("{}:{k}", c.id)),
                    kind: MarkingKind::CenterLineDouble,
                    color_rgb: center_rgb,
                    width_m: line_w_max,
                    dashed: false,
                    points: offset_polyline(&tc.centerline, off),
                    level_id: c.level_id,
                });
            }
        }
        // Broken white dividers between adjacent same-direction lanes.
        for pair in sec.strips.windows(2) {
            if pair[0].kind.is_drivable_motor_lane()
                && pair[1].kind.is_drivable_motor_lane()
                && pair[0].direction == pair[1].direction
            {
                let u_div = pair[0].u_hi;
                markings.push(MarkingSpec {
                    id: stable_id("mark-div", &format!("{}:{}", c.id, pair[0].ordinal)),
                    kind: MarkingKind::LaneDividerBroken,
                    color_rgb: white_rgb,
                    width_m: line_w_min,
                    dashed: true,
                    points: offset_polyline(&tc.centerline, u_div),
                    level_id: c.level_id,
                });
            }
            if pair[0].kind == StripKind::BikeOnly || pair[1].kind == StripKind::BikeOnly {
                let u_div = pair[0].u_hi;
                markings.push(MarkingSpec {
                    id: stable_id("mark-bike", &format!("{}:{}", c.id, pair[0].ordinal)),
                    kind: MarkingKind::BikeLaneLine,
                    color_rgb: white_rgb,
                    width_m: line_w_max,
                    dashed: false,
                    points: offset_polyline(&tc.centerline, u_div),
                    level_id: c.level_id,
                });
            }
        }

        corridor_lanes.insert(tc.corridor_idx, c_lane_indices);
    }

    // 2. Pedestrian Crosswalk Bands, Stop Bars, Daylighting & Hydrant & Driveway No-Park Masks.
    let mut crosswalks: Vec<PedCrosswalkBand> = Vec::new();
    let mut all_ramps: Vec<CurbRampSpec> = Vec::new();
    let mut crosswalks_by_cluster: HashMap<u64, Vec<usize>> = HashMap::new();

    for j in &jlayout.junctions {
        all_ramps.extend(j.curb_ramps.clone());
        if j.level_id != 0 || j.leg_mouths.len() < 3 {
            continue;
        }
        let cl = &net.clusters[j.cluster_idx];
        for (mi, mouth) in j.leg_mouths.iter().enumerate() {
            let sec = &sections[mouth.corridor_idx];
            if !sec.has_kerb {
                continue;
            }
            let cw_len = dist(mouth.left_pt, mouth.right_pt);
            if cw_len < 2.0 {
                continue;
            }
            let cw_id = stable_id("crosswalk", &format!("{}:{}:{}", j.cluster_id, mouth.corridor_idx, mi));
            // Seat crosswalk band just outside mouth edge (`0.2 .. 0.2 + cw_min_w`).
            let p_l = add(mouth.left_pt, scale(mouth.out_dir, 0.2 + cw_min_w * 0.5));
            let p_r = add(mouth.right_pt, scale(mouth.out_dir, 0.2 + cw_min_w * 0.5));
            let cw_poly = rect_along(p_l, p_r, cw_min_w * 0.5);

            // Match the two curb ramps on this leg mouth!
            let ramp_l = j
                .curb_ramps
                .iter()
                .find(|r| r.corridor_idx == mouth.corridor_idx && r.side == -1)
                .map(|r| r.id);
            let ramp_r = j
                .curb_ramps
                .iter()
                .find(|r| r.corridor_idx == mouth.corridor_idx && r.side == 1)
                .map(|r| r.id);

            let cw_idx = crosswalks.len();
            crosswalks.push(PedCrosswalkBand {
                id: cw_id,
                cluster_id: j.cluster_id,
                corridor_idx: mouth.corridor_idx,
                level_id: j.level_id,
                center_line: [p_l, p_r],
                width_m: cw_min_w,
                length_m: cw_len,
                polygon_2d: cw_poly.clone(),
                ramp_ids: [ramp_l, ramp_r],
                signalized: cl.signalized,
            });
            crosswalks_by_cluster.entry(j.cluster_id).or_default().push(cw_idx);

            // Crosswalk buffer no-park mask.
            no_park_masks.push(NoParkMask {
                id: stable_id("nopark-cw", &cw_id.to_string()),
                reason: NoParkReason::CrosswalkBuffer,
                polygon_2d: cw_poly,
                level_id: j.level_id,
            });

            // Crosswalk bars (Continental or Zebra per rulebook!).
            let across = normalize(sub(p_r, p_l));
            let step = (cw_bar_w + cw_bar_sp).max(0.5);
            let n_bars = ((cw_len - 0.6) / step).floor().max(2.0) as usize;
            let bar_half = match rb.crosswalk_style() {
                CrosswalkStyle::Continental | CrosswalkStyle::Zebra | CrosswalkStyle::Ladder => cw_min_w * 0.45,
                CrosswalkStyle::Transverse => cw_min_w * 0.45,
            };
            for bi in 0..n_bars {
                let d_along = 0.4 + (bi as f64 + 0.5) * ((cw_len - 0.8) / n_bars as f64);
                let bc = add(p_l, scale(across, d_along));
                markings.push(MarkingSpec {
                    id: stable_id("mark-cwbar", &format!("{cw_id}:{bi}")),
                    kind: MarkingKind::CrosswalkBar,
                    color_rgb: white_rgb,
                    width_m: cw_bar_w,
                    dashed: false,
                    points: vec![sub(bc, scale(mouth.out_dir, bar_half)), add(bc, scale(mouth.out_dir, bar_half))],
                    level_id: j.level_id,
                });
            }

            // Stop bar set back upstream of crosswalk on the ARRIVING half of the roadway
            // (mirrored cleanly by `DrivingSide`!).
            let stop_s = 0.2 + cw_min_w + stop_bar_setback;
            let mid_mouth = [(mouth.left_pt[0] + mouth.right_pt[0]) * 0.5, (mouth.left_pt[1] + mouth.right_pt[1]) * 0.5];
            let sb_center = add(mid_mouth, scale(mouth.out_dir, stop_s));
            // Arriving traffic travels `-mouth.out_dir`. Its curbside side is `right_normal(-mouth.out_dir) * side.sign() = left_normal(mouth.out_dir) * side.sign()`.
            let arr_side_dir = scale(left_normal(mouth.out_dir), side.sign());
            let sb_outer = add(sb_center, scale(arr_side_dir, cw_len * 0.48));
            markings.push(MarkingSpec {
                id: stable_id("mark-stopbar", &format!("{cw_id}")),
                kind: MarkingKind::StopBar,
                color_rgb: white_rgb,
                width_m: stop_bar_w,
                dashed: false,
                points: vec![sb_center, sb_outer],
                level_id: j.level_id,
            });

            // Red daylighting no-park masks on BOTH sides of the approach behind the crosswalk
            // (uses `no-parking-crosswalk-daylighting` / `no-parking-signalized-approach` from Rulebook!).
            let clear_len = if cl.signalized { sig_clear_m.max(daylight_m) } else { daylight_m };
            for (side_k, corner_pt, inward_n) in [
                (0usize, mouth.left_pt, right_normal(mouth.out_dir)),
                (1usize, mouth.right_pt, left_normal(mouth.out_dir)),
            ] {
                let p0 = corner_pt;
                let p1 = add(corner_pt, scale(mouth.out_dir, clear_len));
                let p2 = add(p1, scale(inward_n, par_w + 0.3));
                let p3 = add(p0, scale(inward_n, par_w + 0.3));
                let mut poly = vec![p0, p1, p2, p3];
                ensure_positive_winding(&mut poly);
                no_park_masks.push(NoParkMask {
                    id: stable_id("nopark-daylight", &format!("{cw_id}:{side_k}")),
                    reason: NoParkReason::RedCurbDaylighting,
                    polygon_2d: poly,
                    level_id: j.level_id,
                });
                markings.push(MarkingSpec {
                    id: stable_id("mark-redcurb", &format!("{cw_id}:{side_k}")),
                    kind: MarkingKind::RedCurbPaint,
                    color_rgb: red_rgb,
                    width_m: rb.curb_height()?,
                    dashed: false,
                    points: vec![p0, p1],
                    level_id: j.level_id,
                });
            }
        }
    }

    // Hydrant, driveway apron, and bus stop NoPark masks.
    for (hi, &hp) in source.hydrants.iter().enumerate() {
        let r = hydrant_clear_m;
        let mut poly = vec![
            [hp[0] - r, hp[1] - r],
            [hp[0] + r, hp[1] - r],
            [hp[0] + r, hp[1] + r],
            [hp[0] - r, hp[1] + r],
        ];
        ensure_positive_winding(&mut poly);
        no_park_masks.push(NoParkMask {
            id: stable_id("nopark-hydrant", &hi.to_string()),
            reason: NoParkReason::HydrantClearance,
            polygon_2d: poly,
            level_id: 0,
        });
    }
    for d in &access.driveways {
        let dir = normalize(sub(d.inner_point, d.curb_point));
        let half_w = d.width_m * 0.5 + d.wing_m + drv_clear_m;
        let p0 = sub(d.curb_point, scale(dir, par_w + 0.5));
        let p1 = add(d.curb_point, scale(dir, rb.driveway_apron_depth()? + 0.5));
        no_park_masks.push(NoParkMask {
            id: stable_id("nopark-drv", &d.id.to_string()),
            reason: NoParkReason::DrivewayApron,
            polygon_2d: rect_along(p0, p1, half_w),
            level_id: 0,
        });
    }
    for bs in &source.bus_stops {
        let half_l = bs.length_m.unwrap_or(par_len * 3.0) * 0.5;
        let r_w = par_w + gutter_w;
        let mut poly = vec![
            [bs.pos[0] - half_l, bs.pos[1] - r_w],
            [bs.pos[0] + half_l, bs.pos[1] - r_w],
            [bs.pos[0] + half_l, bs.pos[1] + r_w],
            [bs.pos[0] - half_l, bs.pos[1] + r_w],
        ];
        ensure_positive_winding(&mut poly);
        no_park_masks.push(NoParkMask {
            id: stable_id("nopark-bus", &bs.id),
            reason: NoParkReason::BusZone,
            polygon_2d: poly,
            level_id: 0,
        });
    }

    // 3. Emit typed legal ParkingBays strictly outside EVERY NoParkMask!
    let overlaps_any_mask = |poly: &[P2], level_id: i8, masks: &[NoParkMask]| -> bool {
        masks.iter().any(|m| {
            m.level_id == level_id && polygons_strictly_overlap(poly, &m.polygon_2d, 0.02)
        })
    };

    // 3a. Curbside bays along corridor Parking strips.
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if tc.level_id != 0 || tc.centerline.len() < 2 {
            continue;
        }
        let cum = arc_lengths(&tc.centerline);
        let len_m = *cum.last().unwrap();
        let c_lanes = corridor_lanes.get(&tc.corridor_idx).cloned().unwrap_or_default();

        for strip in sec.strips.iter().filter(|s| s.kind == StripKind::Parking) {
            let (bay_kind, bay_len, bay_w, angle_offset) = match strip.parking_hint {
                ParkingSideHint::Parallel => (ParkingBayKind::ParallelCurbBay, par_len, strip.width(), 0.0),
                ParkingSideHint::LoadingZone => (ParkingBayKind::LoadingZone, par_len * 1.25, strip.width(), 0.0),
                ParkingSideHint::Angled45 => {
                    let (sw, sl) = rb.parking_offstreet_stall()?;
                    (ParkingBayKind::AngledCurbBay45, sw / std::f64::consts::FRAC_PI_4.sin(), sl, std::f64::consts::FRAC_PI_4)
                }
                ParkingSideHint::Angled60 => {
                    let (sw, sl) = rb.parking_offstreet_stall()?;
                    (ParkingBayKind::AngledCurbBay60, sw / std::f64::consts::FRAC_PI_3.sin(), sl, std::f64::consts::FRAC_PI_3)
                }
                ParkingSideHint::Perpendicular90 => {
                    let (sw, sl) = rb.parking_offstreet_stall()?;
                    (ParkingBayKind::PerpendicularBay90, sw, sl, std::f64::consts::FRAC_PI_2)
                }
                ParkingSideHint::None => continue,
            };

            let strip_side: i8 = if strip.center_u() >= 0.0 { 1 } else { -1 };
            // `curb_side` is relative to the vehicle's travel direction (+1 right of travel, -1 left of travel).
            let curb_side: i8 = if strip.direction < 0 { -strip_side } else { strip_side };
            // Find adjacent travel lane matching this side's flow direction.
            let adj_lane_id = c_lanes
                .iter()
                .map(|&li| &lanes[li])
                .find(|l| l.kind.is_drivable_motor_lane() && l.direction == strip.direction)
                .or_else(|| c_lanes.first().map(|&li| &lanes[li]))
                .map(|l| l.id)
                .unwrap_or(0);

            let start_clear = daylight_m.max(ramp_clear_m);
            let mut s = start_clear;
            let mut ord = 0usize;
            while s + bay_len <= len_m - start_clear {
                let s_mid = s + bay_len * 0.5;
                let (p_mid, dir) = sample_polyline(&tc.centerline, &cum, s_mid);
                let rn = right_normal(dir);
                let center = add(p_mid, scale(rn, strip.center_u()));
                let flow_dir = if strip.direction < 0 { scale(dir, -1.0) } else { dir };
                // World yaw convention shared with `eo-sim`: `atan2(dx, dz)` so `(sin(yaw), cos(yaw)) == flow_dir`.
                // Turning toward the curb changes yaw by `-curb_side * angle_offset`.
                let heading = flow_dir[0].atan2(flow_dir[1]) - (curb_side as f64) * angle_offset;
                let bdir = [heading.sin(), heading.cos()];
                let half_stripe = line_w_min * 0.5;
                let (eff_len, eff_w) = if angle_offset.abs() < 0.01 {
                    ((bay_len - half_stripe).max(bay_len * 0.9), (bay_w - half_stripe).max(bay_w * 0.9))
                } else {
                    (bay_w, bay_len * angle_offset.sin())
                };
                let bpoly = rect_along(
                    sub(center, scale(bdir, eff_len * 0.5)),
                    add(center, scale(bdir, eff_len * 0.5)),
                    eff_w * 0.5,
                );
                let corners_clear = bpoly.iter().chain(std::iter::once(&center)).all(|&pt| {
                    !no_park_masks
                        .iter()
                        .any(|m| m.level_id == c.level_id && crate::geom2d::point_in_polygon(pt, &m.polygon_2d))
                });
                if corners_clear && !overlaps_any_mask(&bpoly, c.level_id, &no_park_masks) {
                    parking_bays.push(ParkingBay {
                        id: stable_id("bay", &format!("{}:{}:{ord}", c.id, strip.ordinal)),
                        corridor_id: c.id,
                        level_id: c.level_id,
                        kind: bay_kind,
                        origin_3d: [center[0], 0.0, center[1]],
                        heading_rad: heading,
                        length_m: eff_len,
                        width_m: eff_w,
                        curb_side,
                        envelope: VehicleEnvelope {
                            max_length_m: par_min_len.min(eff_len - gutter_w).max(par_min_len * 0.75),
                            max_width_m: eff_w.min(veh_max_w),
                            max_height_m: headroom_loc,
                            min_turn_radius_m: corner_r_max,
                        },
                        adjacent_lane_id: adj_lane_id,
                        entry_s: (s - bay_len * 0.5).max(0.0),
                        exit_s: (s + bay_len * 1.5).min(len_m),
                        polygon_2d: bpoly,
                    });
                    // Stall end tick marking.
                    let tick_p = add(sample_polyline(&tc.centerline, &cum, s).0, scale(rn, strip.u_lo));
                    let tick_q = add(sample_polyline(&tc.centerline, &cum, s).0, scale(rn, strip.u_hi));
                    markings.push(MarkingSpec {
                        id: stable_id("mark-stall", &format!("{}:{}:{ord}", c.id, strip.ordinal)),
                        kind: MarkingKind::ParkingStallTick,
                        color_rgb: white_rgb,
                        width_m: line_w_min,
                        dashed: false,
                        points: vec![tick_p, tick_q],
                        level_id: c.level_id,
                    });
                }
                s += bay_len;
                ord += 1;
            }
        }
    }

    // 3b. Surface parking lot stalls & driveway pads.
    for lot in &access.parking_lots {
        for st in &lot.stalls {
            if overlaps_any_mask(&st.polygon, 0, &no_park_masks) {
                continue;
            }
            let kind = match st.angle {
                LotStallAngle::Deg45 => ParkingBayKind::AngledCurbBay45,
                LotStallAngle::Deg60 => ParkingBayKind::AngledCurbBay60,
                LotStallAngle::Deg90 | LotStallAngle::Parallel => ParkingBayKind::SurfaceLotStall,
            };
            parking_bays.push(ParkingBay {
                id: st.id,
                corridor_id: lot.id,
                level_id: 0,
                kind,
                origin_3d: [st.center[0], 0.0, st.center[1]],
                heading_rad: st.heading_rad.cos().atan2(st.heading_rad.sin()),
                length_m: st.length_m,
                width_m: st.width_m,
                curb_side: side.sign_i8(),
                envelope: VehicleEnvelope {
                    max_length_m: st.length_m - 0.2,
                    max_width_m: st.width_m - 0.2,
                    max_height_m: headroom_loc,
                    min_turn_radius_m: corner_r_max,
                },
                adjacent_lane_id: 0,
                entry_s: 0.0,
                exit_s: 0.0,
                polygon_2d: st.polygon.clone(),
            });
        }
    }
    for d in &access.driveways {
        if overlaps_any_mask(&d.pad_polygon, 0, &no_park_masks) {
            continue;
        }
        let dir = normalize(sub(d.inner_point, d.curb_point));
        let mid = [(d.curb_point[0] + d.inner_point[0]) * 0.5, (d.curb_point[1] + d.inner_point[1]) * 0.5];
        let len_m = dist(d.curb_point, d.inner_point);
        if len_m >= 4.5 {
            parking_bays.push(ParkingBay {
                id: stable_id("bay-drv", &d.id.to_string()),
                corridor_id: d.corridor_idx.map(|ci| net.corridors[ci].id).unwrap_or(0),
                level_id: 0,
                kind: ParkingBayKind::DrivewayPad,
                origin_3d: [mid[0], 0.0, mid[1]],
                heading_rad: dir[0].atan2(dir[1]),
                length_m: len_m,
                width_m: d.width_m,
                curb_side: side.sign_i8(),
                envelope: VehicleEnvelope {
                    max_length_m: (len_m - gutter_w).max(par_min_len * 0.75),
                    max_width_m: d.width_m.min(veh_max_w),
                    max_height_m: headroom_loc,
                    min_turn_radius_m: corner_r_max,
                },
                adjacent_lane_id: 0,
                entry_s: 0.0,
                exit_s: 0.0,
                polygon_2d: d.pad_polygon.clone(),
            });
        }
    }

    // 4. Junction TurnArcs, TurnConflicts, and Synchronized Vehicle+Pedestrian Signal Plans!
    let mut turn_arcs: Vec<TurnArc> = Vec::new();
    let mut conflicts: Vec<TurnConflict> = Vec::new();
    let mut signal_plans: Vec<IntersectionSignalPlan> = Vec::new();

    for j in &jlayout.junctions {
        if j.leg_mouths.len() < 2 {
            continue;
        }
        let cl = &net.clusters[j.cluster_idx];
        let mut incoming: Vec<(usize, usize, P2, P2)> = Vec::new(); // (mouth_idx, lane_idx, end_pt, arrival_dir)
        let mut outgoing: Vec<(usize, usize, P2, P2)> = Vec::new(); // (mouth_idx, lane_idx, start_pt, depart_dir)

        for (mi, mouth) in j.leg_mouths.iter().enumerate() {
            let Some(l_list) = corridor_lanes.get(&mouth.corridor_idx) else { continue };
            for &li in l_list {
                let l = &lanes[li];
                if l.centerline_3d.len() < 2 {
                    continue;
                }
                // Lane arrives at this junction if:
                // - corridor starts at cluster (`mouth.at_start == true`) AND lane travels `-1` (toward start), OR
                // - corridor ends at cluster (`mouth.at_start == false`) AND lane travels `+1` (toward end)!
                let arrives = (mouth.at_start && l.direction < 0) || (!mouth.at_start && l.direction > 0);
                if arrives {
                    let p_end = *l.centerline_3d.last().unwrap();
                    let p_prev = l.centerline_3d[l.centerline_3d.len() - 2];
                    incoming.push((mi, li, [p_end[0], p_end[2]], normalize([p_end[0] - p_prev[0], p_end[2] - p_prev[2]])));
                } else {
                    let p_start = l.centerline_3d[0];
                    let p_next = l.centerline_3d[1];
                    outgoing.push((mi, li, [p_start[0], p_start[2]], normalize([p_next[0] - p_start[0], p_next[2] - p_start[2]])));
                }
            }
        }

        let j_cw_indices = crosswalks_by_cluster.get(&j.cluster_id).cloned().unwrap_or_default();
        let first_arc_idx = turn_arcs.len();

        for &(mi_in, li_in, p_in, d_in) in &incoming {
            let lane_in = &lanes[li_in];
            for &(mi_out, li_out, p_out, d_out) in &outgoing {
                if mi_in == mi_out {
                    continue; // skip U-turns unless explicitly modeled
                }
                let lane_out = &lanes[li_out];
                if (lane_in.kind == StripKind::BikeOnly) != (lane_out.kind == StripKind::BikeOnly) {
                    continue;
                }
                // Classify movement in `(x east, z south)`:
                // `cross(d_in, d_out) > 0` turns RIGHT (clockwise in screen x-east/z-south!);
                // `cross(d_in, d_out) < 0` turns LEFT (CCW in screen x-east/z-south!).
                let cr = cross(d_in, d_out);
                let dp = dot(d_in, d_out);
                let movement = if dp > 0.65 {
                    TurnMovement::Through
                } else if cr > 0.0 {
                    TurnMovement::Right
                } else {
                    TurnMovement::Left
                };
                // Enforce LaneRole permissions strictly!
                let allowed = match lane_in.role {
                    LaneRole::LeftTurnOnly => movement == TurnMovement::Left,
                    LaneRole::RightTurnOnly => movement == TurnMovement::Right,
                    LaneRole::ThroughOnly => movement == TurnMovement::Through,
                    LaneRole::ThroughLeft => matches!(movement, TurnMovement::Through | TurnMovement::Left),
                    LaneRole::ThroughRight => matches!(movement, TurnMovement::Through | TurnMovement::Right),
                    LaneRole::AllMovements | LaneRole::BusOnly | LaneRole::BikeOnly => true,
                    LaneRole::EmergencyShoulder => false,
                };
                if !allowed {
                    continue;
                }

                // Quadratic Bezier arc through junction center/control point.
                let ctrl = j.center;
                let mut pts_3d = Vec::with_capacity(9);
                for step in 0..=8 {
                    let t = step as f64 / 8.0;
                    let omt = 1.0 - t;
                    let x = omt * omt * p_in[0] + 2.0 * omt * t * ctrl[0] + t * t * p_out[0];
                    let z = omt * omt * p_in[1] + 2.0 * omt * t * ctrl[1] + t * t * p_out[1];
                    pts_3d.push([x, 0.0, z]);
                }

                // Determine which crosswalks this turning arc crosses (must yield when permissive!).
                let mut yields_to = Vec::new();
                if movement != TurnMovement::Through {
                    let out_corridor = j.leg_mouths[mi_out].corridor_idx;
                    for &cwi in &j_cw_indices {
                        if crosswalks[cwi].corridor_idx == out_corridor {
                            yields_to.push(crosswalks[cwi].id);
                        }
                    }
                }

                let arc_id = stable_id("arc", &format!("{}:{}:{}", j.cluster_id, lane_in.id, lane_out.id));
                turn_arcs.push(TurnArc {
                    id: arc_id,
                    junction_id: j.cluster_id,
                    from_lane_id: lane_in.id,
                    to_lane_id: lane_out.id,
                    movement,
                    points_3d: pts_3d,
                    envelope: lane_in.envelope,
                    yields_to_crosswalks: yields_to,
                });
            }
        }

        // Detect pairwise geometric turn conflicts inside this junction.
        let j_arcs = &turn_arcs[first_arc_idx..];
        for a in 0..j_arcs.len() {
            for b in (a + 1)..j_arcs.len() {
                if j_arcs[a].from_lane_id == j_arcs[b].from_lane_id {
                    continue;
                }
                let pa = &j_arcs[a].points_3d;
                let pb = &j_arcs[b].points_3d;
                'seg_check: for wa in pa.windows(2) {
                    for wb in pb.windows(2) {
                        if let Some((pt, _, _)) = intersect_segments(
                            [wa[0][0], wa[0][2]],
                            [wa[1][0], wa[1][2]],
                            [wb[0][0], wb[0][2]],
                            [wb[1][0], wb[1][2]],
                            0.01,
                        ) {
                            conflicts.push(TurnConflict {
                                arc_a: j_arcs[a].id,
                                arc_b: j_arcs[b].id,
                                point_xz: pt,
                            });
                            break 'seg_check;
                        }
                    }
                }
            }
        }

        // Synchronized Vehicle + Pedestrian Signal Plan for every signalized junction!
        if cl.signalized && !j_arcs.is_empty() {
            let max_speed = j
                .leg_mouths
                .iter()
                .map(|m| sections[m.corridor_idx].speed_limit_mps)
                .fold(rb.speed_urban_mps()?, f64::max);
            let yellow_s = rb.yellow_change_s(max_speed)?;

            // Group approaching legs into 2 orthogonal axis groups (axis 0: |cos| >= |sin|, axis 1: |sin| > |cos|),
            // plus dedicated protected-turn phase whenever any TurnOnly pocket exists!
            let is_axis_0 = |dir: P2| dir[0].abs() >= dir[1].abs();
            let mut phases: Vec<SignalPhase> = Vec::new();
            let mut phase_id = 0u32;

            // Check for TurnOnly protected pockets on each axis (LeftTurnOnly in RHT, RightTurnOnly in LHT).
            let opposing_turn = match side {
                DrivingSide::Right => TurnMovement::Left,
                DrivingSide::Left => TurnMovement::Right,
            };

            for axis in 0..2 {
                let axis_arcs: Vec<&TurnArc> = j_arcs
                    .iter()
                    .filter(|arc| {
                        let p0 = arc.points_3d[0];
                        let p1 = arc.points_3d[1];
                        let d = normalize([p1[0] - p0[0], p1[2] - p0[2]]);
                        (if is_axis_0(d) { 0 } else { 1 }) == axis
                    })
                    .collect();
                if axis_arcs.is_empty() {
                    continue;
                }

                // 1) Dedicated protected turn phase if opposing-turn-only lanes exist:
                //    ALL conflicting pedestrian crosswalks are held at steady DON'T WALK!
                let protected_opposing: Vec<u64> = axis_arcs
                    .iter()
                    .filter(|a| {
                        a.movement == opposing_turn
                            && lanes
                                .iter()
                                .find(|l| l.id == a.from_lane_id)
                                .is_some_and(|l| l.kind == StripKind::TurnOnly)
                    })
                    .map(|a| a.id)
                    .collect();

                if !protected_opposing.is_empty() {
                    phases.push(SignalPhase {
                        id: phase_id,
                        green_s: ped_walk_s + yellow_s + all_red_s,
                        yellow_s,
                        all_red_s,
                        protected_turns: protected_opposing,
                        permissive_turns: Vec::new(),
                        vehicle_movements: Vec::new(),
                        ped_heads: Vec::new(), // ZERO conflicting ped WALK during protected turn arrow!
                    });
                    phase_id += 1;
                }

                // 2) Main through + permissive turn phase + synchronized parallel pedestrian WALK/FDW!
                let thru_arcs: Vec<u64> = axis_arcs
                    .iter()
                    .filter(|a| a.movement == TurnMovement::Through)
                    .map(|a| a.id)
                    .collect();
                let permissive: Vec<u64> = axis_arcs
                    .iter()
                    .filter(|a| {
                        a.movement != TurnMovement::Through
                            && !lanes
                                .iter()
                                .find(|l| l.id == a.from_lane_id)
                                .is_some_and(|l| l.kind == StripKind::TurnOnly && a.movement == opposing_turn)
                    })
                    .map(|a| a.id)
                    .collect();

                // Parallel crosswalks run along this axis (crossing the perpendicular legs!).
                let mut ped_heads = Vec::new();
                let mut min_phase_green = ped_lpi_s + ped_walk_s * 2.0 + ped_buf_s;
                for &cwi in &j_cw_indices {
                    let cw = &crosswalks[cwi];
                    let cw_dir = normalize(sub(cw.center_line[1], cw.center_line[0]));
                    if (if is_axis_0(cw_dir) { 0 } else { 1 }) != axis {
                        continue;
                    }
                    let fdw_s = (cw.length_m / ped_speed).ceil().max(ped_buf_s);
                    min_phase_green = min_phase_green.max(ped_lpi_s + ped_walk_s + fdw_s + ped_buf_s);
                    ped_heads.push(PedSignalHead {
                        crosswalk_id: cw.id,
                        walk_s: ped_walk_s,
                        fdw_s,
                        buffer_s: ped_buf_s,
                        dont_walk_s: 0.0, // populated below once cycle_s is summed
                        crosswalk_len_m: cw.length_m,
                        walk_speed_mps: ped_speed,
                        ends_3d: [
                            [cw.center_line[0][0], 0.0, cw.center_line[0][1]],
                            [cw.center_line[1][0], 0.0, cw.center_line[1][1]],
                        ],
                    });
                }

                phases.push(SignalPhase {
                    id: phase_id,
                    green_s: min_phase_green,
                    yellow_s,
                    all_red_s,
                    protected_turns: Vec::new(),
                    permissive_turns: permissive,
                    vehicle_movements: thru_arcs,
                    ped_heads,
                });
                phase_id += 1;
            }

            let cycle_s: f64 = phases.iter().map(|p| p.green_s + p.yellow_s + p.all_red_s).sum();
            for p in &mut phases {
                for h in &mut p.ped_heads {
                    h.dont_walk_s = (cycle_s - h.walk_s - h.fdw_s).max(0.0);
                }
            }
            if !phases.is_empty() {
                signal_plans.push(IntersectionSignalPlan {
                    junction_id: j.cluster_id,
                    center_xz: j.center,
                    driving_side: side,
                    cycle_s,
                    lpi_s: ped_lpi_s,
                    phases,
                    turn_on_red_allowed: turn_on_red,
                });
            }
        }
    }

    // 5. Build legacy-compatible `eo_data::sim_source::TrafficPlan` adapter!
    let mut tp_sections = Vec::with_capacity(jlayout.trimmed_corridors.len());
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if c.is_pedestrian_only() || tc.centerline.len() < 2 || tc.carriageway_polygon.len() < 3 {
            continue;
        }
        let hl0 = sec.carriageway_half_left_at(0.0).max(0.5);
        let hr0 = sec.carriageway_half_right_at(0.0).max(0.5);
        let eff_hl = (hl0 * tc.left_scale).max(0.35);
        let eff_hr = (hr0 * tc.right_scale).max(0.35);
        let eff_half = eff_hl.min(eff_hr);
        let tl: Vec<TrafficLane> = sec
            .strips
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane())
            .map(|s| {
                let u = s.center_u();
                let u_scaled = if u < 0.0 {
                    (u * tc.left_scale).clamp(-(eff_hl - 0.15).max(0.0), 0.0)
                } else {
                    (u * tc.right_scale).clamp(0.0, (eff_hr - 0.15).max(0.0))
                };
                TrafficLane {
                    direction: s.direction,
                    lateral: -u_scaled, // eo-data TrafficLane uses (dz, -dx) = left_normal!
                    width: s.width().min(eff_half * 2.0),
                }
            })
            .collect();
        let surface: Vec<[f64; 3]> = tc.centerline.iter().map(|p| [p[0], 0.0, p[1]]).collect();
        let spans = if surface.len() >= 2 { vec![[0, surface.len() - 1]] } else { vec![] };
        tp_sections.push(TrafficSection {
            way: c.source_way_ids.first().cloned().unwrap_or_else(|| c.id.to_string()),
            points: tc.centerline.clone(),
            half: eff_hl.max(eff_hr),
            walks: [sec.walk_right_m, sec.walk_left_m],
            walk_gaps: [Vec::new(), Vec::new()],
            lanes: tl,
            shared_bidirectional: c.shared_plaza,
            paint_span: Some([0.0, crate::geom2d::polyline_length(&tc.centerline)]),
            paint: Vec::new(),
            crosses_road: false,
            surface,
            carriageway_spans: spans,
            ribbon: None,
        });
    }
    let tp_junctions: Vec<TrafficJunction> = jlayout
        .junctions
        .iter()
        .map(|j| TrafficJunction {
            ways: j
                .leg_mouths
                .iter()
                .filter_map(|m| net.corridors[m.corridor_idx].source_way_ids.first().cloned())
                .collect(),
            covered_ways: Vec::new(),
            center: [j.center[0] as f32, 0.0, j.center[1] as f32],
            rim: j.polygon.iter().map(|p| [p[0] as f32, 0.0, p[1] as f32]).collect(),
            triangles: Vec::new(),
        })
        .collect();

    let ped_graph = PedestrianGraph {
        throughway_loops: blocks
            .blocks
            .iter()
            .filter_map(|b| b.furnishing_inner_loop.clone().or_else(|| Some(b.kerb_loop.clone())))
            .collect(),
        curb_ramps: all_ramps,
        crosswalks,
        plazas: blocks.plazas.iter().map(|p| p.polygon.clone()).collect(),
        stairways: jlayout
            .trimmed_corridors
            .iter()
            .zip(&net.corridors)
            .filter(|(_, c)| c.stairway)
            .map(|(tc, _)| tc.carriageway_polygon.clone())
            .collect(),
    };

    Ok(StreetContract {
        driving_side: side,
        rulebook_id: rb.id().to_string(),
        traffic_graph: TrafficGraph {
            lanes,
            turn_arcs,
            tapers,
            merges,
            conflicts,
            emergency_corridor: emergency_rule,
            emergency_shoulders,
        },
        parking_map: ParkingMap { bays: parking_bays, no_park_masks },
        pedestrian_graph: ped_graph,
        signal_plans,
        markings,
        traffic_plan: TrafficPlan {
            sections: tp_sections,
            junctions: tp_junctions,
            pavement_patches: Vec::new(),
            limit_lines: Vec::new(),
            surveyed_routes: None,
            through_bends: Vec::new(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::access::build_access_and_roadside;
    use crate::blocks::build_blocks_and_sidewalks;
    use crate::ingest::build_world_hardset_network;
    use crate::junction::build_junctions;
    use crate::network::clean_network;
    use crate::section::build_sections;

    #[test]
    fn contract_has_zero_illegal_parking_bays_and_zero_signal_phase_contradictions() {
        for case_id in [
            "tokyo-shinjuku-lht-arterial",
            "amsterdam-rht-star-bikeway",
            "lane-split-1to2-turn-pocket",
            "lane-drop-2to1-zipper-merge",
            "suburban-culdesac-parking-lot",
        ] {
            let src = build_world_hardset_network(case_id).unwrap();
            let rb = Rulebook::bundled(&src.rulebook_id).unwrap();
            let net = clean_network(&src, &rb).unwrap();
            let secs = build_sections(&net, &rb).unwrap();
            let jl = build_junctions(&net, &secs, &rb).unwrap();
            let bl = build_blocks_and_sidewalks(&net, &secs, &jl, &rb).unwrap();
            let acc = build_access_and_roadside(&src, &net, &secs, &jl, &bl, &rb).unwrap();
            let contract = build_street_contract(&src, &net, &secs, &jl, &bl, &acc, &rb).unwrap();

            assert!(!contract.traffic_graph.lanes.is_empty(), "{case_id}: no lanes");
            // 0 parking bays overlapping any NoParkMask!
            for bay in &contract.parking_map.bays {
                for mask in &contract.parking_map.no_park_masks {
                    if bay.level_id == mask.level_id {
                        assert!(
                            !polygons_strictly_overlap(&bay.polygon_2d, &mask.polygon_2d, 0.02),
                            "{case_id}: bay {} overlaps no-park mask {:?}",
                            bay.id,
                            mask.reason
                        );
                    }
                }
            }
            // 0 signal phase contradictions + valid FDW countdowns!
            for sp in &contract.signal_plans {
                assert!(sp.cycle_s > 0.0);
                for ph in &sp.phases {
                    for head in &ph.ped_heads {
                        assert!(
                            head.fdw_s + 1e-6 >= head.crosswalk_len_m / head.walk_speed_mps,
                            "{case_id}: FDW shorter than crosswalk_len / walk_speed"
                        );
                        for &prot_id in &ph.protected_turns {
                            if let Some(arc) = contract.traffic_graph.turn_arcs.iter().find(|a| a.id == prot_id) {
                                assert!(
                                    !arc.yields_to_crosswalks.contains(&head.crosswalk_id),
                                    "{case_id}: protected turn conflicts with active ped WALK!"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
