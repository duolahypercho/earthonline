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
    left_normal, normalize, offset_polyline, point_in_polygon, polygons_strictly_overlap,
    project_point_to_polyline, right_normal, sample_polyline, scale, sub,
};
use crate::heights::{ElevationSampler, HeightSolution};
use crate::ingest::{ControlNodeKind, CurbZoneKind, LotStallAngle, ParkingSideHint, SourceNetwork};
use crate::junction::{CurbRampSpec, JunctionLayout};
use crate::network::{CleanedNetwork, JunctionKind, LevelKind};
use crate::section::{CorridorSection, LaneRole, MergePriority, StripKind, TaperKind};
use crate::stable_id;
use anyhow::Result;
use eo_data::sim_source::{TrafficJunction, TrafficLane, TrafficPlan, TrafficSection};
use eo_data::standards::{
    CenterLineColor, CrosswalkStyle, DrivingSide, EmergencyCorridorRule, Rulebook,
    SignalPlacementStyle,
};
pub use eo_data::street_contract::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[inline]
fn default_true() -> bool {
    true
}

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
    #[serde(default)]
    pub approach_control: ApproachControl,
    #[serde(default)]
    pub in_roundabout: bool,
    #[serde(default)]
    pub roundabout_id: Option<u64>,
    #[serde(default)]
    pub no_lane_change_zones: Vec<[f64; 2]>,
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
    #[serde(default)]
    pub yields_to_crossbikes: Vec<u64>,
    #[serde(default)]
    pub protected_arrow_only: bool,
    #[serde(default = "default_true")]
    pub legal: bool,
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
    #[serde(default)]
    pub rail_crossings: Vec<RailCrossingControl>,
    #[serde(default)]
    pub keep_clear_boxes: Vec<KeepClearBox>,
    #[serde(default)]
    pub ramp_meters: Vec<RampMeterSpec>,
    #[serde(default)]
    pub queue_loops: Vec<QueueLoopSpec>,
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
    AccessibleStall,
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
    #[serde(default)]
    pub back_in: bool,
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
    #[serde(default)]
    pub crossbikes: Vec<CrossbikeBand>,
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
    YieldSharkTeeth,
    GiveWayDoubleBroken,
    GiveWayTriangle,
    GoreChevron,
    GoreExtensionDotted,
    CrossoverGuideDotted,
    TwltlCenterLine,
    RailStopBar,
    RailCrossbuckRxr,
    KeepClearYellowBox,
    ScrambleDiagonal,
    ZigZagCrossing,
    RaisedCrosswalkRamp,
    TurnArrow,
    YellowLoadingCurb,
    BlueAccessibleCurb,
    MiniRoundaboutDome,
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
    #[serde(default)]
    pub signs: Vec<SignSpec>,
    #[serde(default)]
    pub signal_heads: Vec<SignalHeadSpec>,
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

fn highway_priority_rank(hw: &str) -> u8 {
    match hw {
        "motorway" => 9,
        "motorway_link" => 8,
        "trunk" => 8,
        "trunk_link" => 7,
        "primary" => 7,
        "primary_link" => 6,
        "secondary" => 6,
        "secondary_link" => 5,
        "tertiary" => 5,
        "tertiary_link" => 4,
        "unclassified" => 3,
        "residential" => 2,
        "living_street" => 1,
        "service" => 0,
        _ => 2,
    }
}

/// Normalized `[0..1, 0..1]` block-letter strokes `(x0, y0, x1, y1)` for elongated CA MUTCD
/// pavement word legends (`KEEP CLEAR`). `x` runs left-to-right, `y` runs bottom-to-top in the
/// arriving driver's reading direction.
fn pavement_glyph_strokes(ch: char) -> &'static [(f64, f64, f64, f64)] {
    match ch {
        'K' => &[
            (0.0, 0.0, 0.0, 1.0),
            (1.0, 1.0, 0.0, 0.45),
            (0.28, 0.60, 1.0, 0.0),
        ],
        'E' => &[
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 1.0, 1.0, 1.0),
            (0.0, 0.52, 0.85, 0.52),
            (0.0, 0.0, 1.0, 0.0),
        ],
        'P' => &[
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 1.0, 0.90, 1.0),
            (0.90, 1.0, 0.90, 0.50),
            (0.90, 0.50, 0.0, 0.50),
        ],
        'C' => &[
            (1.0, 1.0, 0.0, 1.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
        ],
        'L' => &[
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
        ],
        'A' => &[
            (0.0, 0.0, 0.50, 1.0),
            (0.50, 1.0, 1.0, 0.0),
            (0.22, 0.36, 0.78, 0.36),
        ],
        'R' => &[
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 1.0, 0.90, 1.0),
            (0.90, 1.0, 0.90, 0.52),
            (0.90, 0.52, 0.0, 0.52),
            (0.42, 0.52, 1.0, 0.0),
        ],
        _ => &[],
    }
}

/// Build the complete bound S7 `StreetContract` from S1–S6 + `Rulebook` with procedural signs enabled.
pub fn build_street_contract(
    source: &SourceNetwork,
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    access: &AccessAndRoadsideLayout,
    rb: &Rulebook,
) -> Result<StreetContract> {
    build_street_contract_with_options(source, net, sections, jlayout, blocks, access, rb, true)
}

/// Build the complete bound S7 `StreetContract` from S1–S6 + `Rulebook`, respecting the
/// `procedural_signs` kill switch (`--no-procedural-signs`).
#[allow(clippy::too_many_arguments)]
pub fn build_street_contract_with_options(
    source: &SourceNetwork,
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    blocks: &BlockLayout,
    access: &AccessAndRoadsideLayout,
    rb: &Rulebook,
    procedural_signs: bool,
) -> Result<StreetContract> {
    let side = rb.driving_side();
    let sign_style = rb.sign_style();
    let sig_placement = rb.signal_placement();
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
    let bike_buf_w = rb.bike_lane_buffer_width()?;
    let bike_chev_min_w = rb
        .metric_key("separated-bike-lane-buffer", "chevronsRequiredFrom")
        .unwrap_or(bike_buf_w * 0.95);
    let bike_chev_spacing = rb
        .metric_key("separated-bike-lane-buffer", "chevronSpacingMin")
        .unwrap_or(bike_buf_w * 5.0);
    let bike_sym_len = rb
        .metric_key("bike-lane-symbol-size", "bikeSymbolLength")
        .unwrap_or(bike_w_min * 1.2);
    let bike_arrow_len = rb
        .metric_key("bike-lane-symbol-size", "arrowLength")
        .unwrap_or(bike_w_min * 1.2);
    let bike_sym_gap = rb
        .metric_key("bike-lane-symbol-size", "gapSymbolToArrow")
        .unwrap_or(bike_w_min * 1.2);
    let bike_dashed_approach = rb
        .metric_key("bike-lane-dashed-before-intersection", "min")
        .unwrap_or(daylight_m * 2.5);
    let ped_walk_s = rb.ped_walk_min_s()?;
    let ped_speed = rb.ped_walk_speed_mps()?;
    let ped_buf_s = rb.ped_buffer_s()?;
    let ped_lpi_s = rb.ped_lpi_s()?;
    let all_red_s = rb.all_red_clearance_s()?;
    let turn_on_red = rb.turn_on_red_allowed();
    let curb_h = rb.curb_height()?;
    let sign_h = rb.sign_mounting_height_urban()?;
    let sign_lat = rb.sign_lateral_offset_urban()?;
    let stop_sz = rb.stop_sign_size()?;
    let oneway_both_w = rb.stop_sign_one_way_both_sides()?;
    let sig_oh = rb.signal_mounting_height_over_roadway()?;
    let sig_side = rb.signal_mounting_height_side()?;
    let sig_lat = rb.signal_lateral_offset()?;
    let ada_sign = rb.parking_accessible_signs()?;
    let rail_setback = rb.rail_crossing_stop_bar_setback()?;
    let gore_spec = rb.gore_chevron_spec()?;
    let shark_spec = rb.yield_shark_teeth_size()?;
    let mini_spec = rb.mini_roundabout_max_diameter()?;
    let meter_def = rb.ramp_meter_defaults()?;

    let center_rgb = match rb.center_line_color() {
        CenterLineColor::Yellow => [242, 198, 52],
        CenterLineColor::White => [242, 242, 242],
    };
    let white_rgb = [242, 242, 242];
    let yellow_rgb = [242, 198, 52];
    let red_rgb = [206, 46, 42];
    let blue_rgb = [42, 118, 210];

    let mut lanes: Vec<DrivableLane> = Vec::new();
    let mut tapers: Vec<TaperTransition> = Vec::new();
    let mut merges: Vec<MergeZone> = Vec::new();
    let mut emergency_shoulders: Vec<EmergencyShoulder> = Vec::new();
    let mut no_park_masks: Vec<NoParkMask> = Vec::new();
    let mut parking_bays: Vec<ParkingBay> = Vec::new();
    let mut markings: Vec<MarkingSpec> = Vec::new();
    let mut signs: Vec<SignSpec> = Vec::new();
    let mut signal_heads: Vec<SignalHeadSpec> = Vec::new();
    let mut rail_crossings: Vec<RailCrossingControl> = Vec::new();
    let mut keep_clear_boxes: Vec<KeepClearBox> = Vec::new();
    let mut ramp_meters: Vec<RampMeterSpec> = Vec::new();
    let mut queue_loops: Vec<QueueLoopSpec> = Vec::new();
    let mut crossbikes: Vec<CrossbikeBand> = Vec::new();
    let mut crossbikes_by_cluster: HashMap<u64, Vec<usize>> = HashMap::new();

    // Map `(corridor_idx, arriving_at_end: bool)` -> list of lane indices for junction turn arcs.
    let mut corridor_lanes: HashMap<usize, Vec<usize>> = HashMap::new();

    // 1. Emit drivable lanes, bike lanes, taper/merge transitions, emergency shoulders,
    //    and non-parkable masks (travel lanes, bike lanes, bridge decks, tunnel bores).
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if c.is_pedestrian_only() || tc.centerline.len() < 2 {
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

        let mut c_lane_indices = Vec::new();
        let is_rb_corr = c.roundabout || c.roundabout_kind != RoundaboutKind::None;
        let is_turbo_corr = c.roundabout_kind == RoundaboutKind::Turbo;
        let rb_corr_id = if is_rb_corr {
            Some(stable_id("roundabout", &c.id.to_string()))
        } else {
            None
        };
        for s in &sec.strips {
            if s.kind.is_drivable_motor_lane()
                || s.kind == StripKind::BikeOnly
                || s.kind == StripKind::Tramway
            {
                let u = s.center_u();
                let mut pts2 = offset_polyline(&tc.centerline, u);
                if s.direction < 0 {
                    pts2.reverse();
                }
                let pts3: Vec<[f64; 3]> = pts2.iter().map(|p| [p[0], 0.0, p[1]]).collect();
                let is_bike = s.kind == StripKind::BikeOnly;
                let is_tram = s.kind == StripKind::Tramway;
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
                let lane_len = crate::geom2d::polyline_length(&pts2);
                let mut no_lc = Vec::new();
                if is_turbo_corr && lane_len > 0.5 {
                    no_lc.push([0.0, lane_len]);
                }
                let lane_idx = lanes.len();
                let role = s.role.unwrap_or_else(|| match s.kind {
                    StripKind::TwoWayLeftTurn => LaneRole::TwoWayLeftTurn,
                    StripKind::AccelerationLane => LaneRole::AccelerationMerge,
                    StripKind::Tramway => LaneRole::TramOnly,
                    StripKind::BikeOnly => LaneRole::BikeOnly,
                    StripKind::BusOnly => LaneRole::BusOnly,
                    _ => LaneRole::AllMovements,
                });
                lanes.push(DrivableLane {
                    id: lane_id,
                    corridor_id: c.id,
                    way_id: way_id.clone(),
                    level_id: c.level_id,
                    kind: s.kind,
                    role,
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
                        max_height_m: c.maxheight_m.unwrap_or(headroom),
                        min_turn_radius_m: corner_r_max + lane_w_urban,
                    },
                    left_change_legal: !is_bike && !is_tram && !is_turbo_corr && same_dir_n >= 2,
                    right_change_legal: !is_bike && !is_tram && !is_turbo_corr && same_dir_n >= 2,
                    approach_control: ApproachControl::Uncontrolled,
                    in_roundabout: is_rb_corr,
                    roundabout_id: rb_corr_id,
                    no_lane_change_zones: no_lc,
                });
                c_lane_indices.push(lane_idx);

                // Every active travel lane, tramway, and bike lane is explicitly masked NoPark!
                let strip_poly = crate::geom2d::strip_polygon(&tc.centerline, |_| s.u_lo, |_| s.u_hi);
                no_park_masks.push(NoParkMask {
                    id: stable_id("nopark-strip", &format!("{}:{}", c.id, s.ordinal)),
                    reason: if is_bike { NoParkReason::BikeLane } else { NoParkReason::TravelLane },
                    polygon_2d: strip_poly,
                    level_id: c.level_id,
                });

                // Emit TWLTL double solid+broken center stripes and opposing turn arrows.
                if s.kind == StripKind::TwoWayLeftTurn {
                    let gap = double_gap + line_w_min;
                    for (side_k, u_edge, inward_sgn) in [(0usize, s.u_lo, 1.0f64), (1usize, s.u_hi, -1.0f64)] {
                        // Outer solid yellow line + inner broken yellow line.
                        markings.push(MarkingSpec {
                            id: stable_id("mark-twltl-solid", &format!("{}:{}:{side_k}", c.id, s.ordinal)),
                            kind: MarkingKind::TwltlCenterLine,
                            color_rgb: center_rgb,
                            width_m: line_w_max,
                            dashed: false,
                            points: offset_polyline(&tc.centerline, u_edge),
                            level_id: c.level_id,
                        });
                        markings.push(MarkingSpec {
                            id: stable_id("mark-twltl-dash", &format!("{}:{}:{side_k}", c.id, s.ordinal)),
                            kind: MarkingKind::TwltlCenterLine,
                            color_rgb: center_rgb,
                            width_m: line_w_min,
                            dashed: true,
                            points: offset_polyline(&tc.centerline, u_edge + inward_sgn * gap),
                            level_id: c.level_id,
                        });
                    }
                    let cum_l = arc_lengths(&pts2);
                    let llen = *cum_l.last().unwrap_or(&0.0);
                    if llen >= 12.0 {
                        let (pm, dm) = sample_polyline(&pts2, &cum_l, llen * 0.5);
                        let rn = right_normal(dm);
                        markings.push(MarkingSpec {
                            id: stable_id("mark-twltl-arrow", &format!("{}:{}", c.id, s.ordinal)),
                            kind: MarkingKind::TurnArrow,
                            color_rgb: white_rgb,
                            width_m: line_w_max * 2.0,
                            dashed: false,
                            points: vec![sub(pm, scale(dm, 1.2)), add(pm, scale(dm, 0.8)), add(add(pm, scale(dm, 0.8)), scale(rn, -0.7))],
                            level_id: c.level_id,
                        });
                    }
                } else if matches!(
                    role,
                    LaneRole::LeftTurnOnly | LaneRole::RightTurnOnly | LaneRole::ThroughLeft | LaneRole::ThroughRight
                ) {
                    let cum_l = arc_lengths(&pts2);
                    let llen = *cum_l.last().unwrap_or(&0.0);
                    if llen >= 10.0 {
                        let (pm, dm) = sample_polyline(&pts2, &cum_l, (llen - 5.5).max(llen * 0.45));
                        let rn = right_normal(dm);
                        let tip_lat = match role {
                            LaneRole::LeftTurnOnly | LaneRole::ThroughLeft => -0.65,
                            LaneRole::RightTurnOnly | LaneRole::ThroughRight => 0.65,
                            _ => 0.0,
                        };
                        let shaft_start = sub(pm, scale(dm, 1.4));
                        let shaft_mid = add(pm, scale(dm, 0.4));
                        let tip = add(add(pm, scale(dm, 0.95)), scale(rn, tip_lat));
                        markings.push(MarkingSpec {
                            id: stable_id("mark-arrow", &format!("{}:{}", c.id, s.ordinal)),
                            kind: MarkingKind::TurnArrow,
                            color_rgb: white_rgb,
                            width_m: line_w_max * 1.8,
                            dashed: false,
                            points: vec![shaft_start, shaft_mid, tip],
                            level_id: c.level_id,
                        });
                        // Crisp arrowhead barbs aligned with turn direction.
                        let head_dir = normalize(sub(tip, shaft_mid));
                        let head_rn = right_normal(head_dir);
                        let barb_len = (s.width() * 0.16).min(0.45);
                        let barb_back = sub(tip, scale(head_dir, barb_len * 1.25));
                        markings.push(MarkingSpec {
                            id: stable_id("mark-arrow-barb", &format!("{}:{}", c.id, s.ordinal)),
                            kind: MarkingKind::TurnArrow,
                            color_rgb: white_rgb,
                            width_m: line_w_max * 1.35,
                            dashed: false,
                            points: vec![
                                add(barb_back, scale(head_rn, -barb_len)),
                                tip,
                                add(barb_back, scale(head_rn, barb_len)),
                            ],
                            level_id: c.level_id,
                        });
                    }
                }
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

        // Centerline & lane-divider markings in regional color (Yellow US, White Japan/Netherlands),
        // derived strictly from the ACTUAL S2 strips (never skipping double-yellow when a divided
        // corridor shed its median strip, and always flanking surviving raised medians with crisp
        // solid yellow median edge lines!).
        let has_twltl = sec.strips.iter().any(|s| s.kind == StripKind::TwoWayLeftTurn);
        let has_phys_center_divider = sec.strips.iter().any(|s| {
            matches!(
                s.kind,
                StripKind::Median | StripKind::RefugeIsland | StripKind::TransitPlatform
            )
        });
        if !c.is_switchback && !has_twltl && !has_phys_center_divider && c.oneway == crate::ingest::SourceOneway::Both {
            let u_center = sec
                .strips
                .windows(2)
                .find(|p| {
                    p[0].kind.is_drivable_motor_lane()
                        && p[1].kind.is_drivable_motor_lane()
                        && p[0].direction != 0
                        && p[1].direction != 0
                        && p[0].direction != p[1].direction
                })
                .map(|p| p[0].u_hi)
                .unwrap_or(0.0);
            let half_gap = 0.5 * (double_gap + line_w_max);
            for (k, off) in [(u_center - half_gap), (u_center + half_gap)].into_iter().enumerate() {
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
        } else if !c.is_switchback && has_phys_center_divider {
            // Solid yellow left-edge lines flanking BOTH faces of every raised concrete center median
            // that borders a drivable motor lane (CA MUTCD Figure 3B-1 / 3B-15).
            let edge_clear = line_w_max + double_gap;
            for ms in sec.strips.iter().filter(|s| {
                matches!(s.kind, StripKind::Median | StripKind::RefugeIsland)
            }) {
                let has_lo_lane = sec
                    .strips
                    .iter()
                    .any(|s| s.kind.is_drivable_motor_lane() && s.u_hi <= ms.u_lo + 0.05);
                let has_hi_lane = sec
                    .strips
                    .iter()
                    .any(|s| s.kind.is_drivable_motor_lane() && s.u_lo >= ms.u_hi - 0.05);
                for (k, has_lane, u_edge) in [
                    (0usize, has_lo_lane, ms.u_lo - edge_clear),
                    (1usize, has_hi_lane, ms.u_hi + edge_clear),
                ] {
                    if !has_lane {
                        continue;
                    }
                    markings.push(MarkingSpec {
                        id: stable_id("mark-med-edge", &format!("{}:{}:{k}", c.id, ms.ordinal)),
                        kind: MarkingKind::CenterLineDouble,
                        color_rgb: center_rgb,
                        width_m: line_w_max,
                        dashed: false,
                        points: offset_polyline(&tc.centerline, u_edge),
                        level_id: c.level_id,
                    });
                }
            }
        }
        // Broken white dividers between adjacent same-direction lanes, solid/dashed bikeway edge
        // lines, Class IV 45° diagonal hatched buffer bars, and CA MUTCD bicycle directional stencils!
        let tc_cum = arc_lengths(&tc.centerline);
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
            if pair[0].kind == StripKind::BikeOnly
                || pair[1].kind == StripKind::BikeOnly
                || pair[0].kind == StripKind::BikeBuffer
                || pair[1].kind == StripKind::BikeBuffer
            {
                let u_div = pair[0].u_hi;
                let bike_edge_pts = offset_polyline(&tc.centerline, u_div);
                // When a bike lane borders a motor lane directly, dash the final approach
                // (`bike-lane-dashed-before-intersection`, CA MUTCD Sec. 9E.01 para 03g) for right-turn mixing!
                let touches_motor = pair[0].kind.is_drivable_motor_lane()
                    || pair[1].kind.is_drivable_motor_lane();
                let bike_dir = if pair[0].kind == StripKind::BikeOnly {
                    pair[0].direction
                } else if pair[1].kind == StripKind::BikeOnly {
                    pair[1].direction
                } else {
                    0
                };
                if touches_motor && bike_dir != 0 && tc_len >= bike_dashed_approach * 1.25 {
                    let b_cum = arc_lengths(&bike_edge_pts);
                    let b_len = *b_cum.last().unwrap_or(&0.0);
                    let dash_span = bike_dashed_approach.min(b_len * 0.35);
                    let (solid_span, dash_range) = if bike_dir > 0 {
                        ((0.0, (b_len - dash_span).max(0.0)), ((b_len - dash_span).max(0.0), b_len))
                    } else {
                        ((dash_span.min(b_len), b_len), (0.0, dash_span.min(b_len)))
                    };
                    if solid_span.1 - solid_span.0 >= 0.5 {
                        markings.push(MarkingSpec {
                            id: stable_id("mark-bike", &format!("{}:{}", c.id, pair[0].ordinal)),
                            kind: MarkingKind::BikeLaneLine,
                            color_rgb: white_rgb,
                            width_m: line_w_max,
                            dashed: false,
                            points: crate::geom2d::slice_polyline(&bike_edge_pts, solid_span.0, solid_span.1),
                            level_id: c.level_id,
                        });
                    }
                    if dash_range.1 - dash_range.0 >= 0.5 {
                        markings.push(MarkingSpec {
                            id: stable_id("mark-bike-mix", &format!("{}:{}", c.id, pair[0].ordinal)),
                            kind: MarkingKind::BikeLaneLine,
                            color_rgb: white_rgb,
                            width_m: line_w_max,
                            dashed: true,
                            points: crate::geom2d::slice_polyline(&bike_edge_pts, dash_range.0, dash_range.1),
                            level_id: c.level_id,
                        });
                    }
                } else {
                    markings.push(MarkingSpec {
                        id: stable_id("mark-bike", &format!("{}:{}", c.id, pair[0].ordinal)),
                        kind: MarkingKind::BikeLaneLine,
                        color_rgb: white_rgb,
                        width_m: line_w_max,
                        dashed: false,
                        points: bike_edge_pts,
                        level_id: c.level_id,
                    });
                }
            }
        }
        // Class IV `StripKind::BikeBuffer` diagonal 45° hatched white buffer bars
        // (CA MUTCD Section 9E.07 paras 14-16: chevrons/diagonals every >= 10 ft when width >= 2 ft).
        for buf in sec.strips.iter().filter(|s| s.kind == StripKind::BikeBuffer) {
            let bw = buf.width();
            if bw < bike_chev_min_w * 0.90 || tc_len < bike_chev_spacing {
                continue;
            }
            let inset = (line_w_max * 0.65).min(bw * 0.20);
            let u0 = buf.u_lo + inset;
            let u1 = buf.u_hi - inset;
            let eff_w = u1 - u0;
            if eff_w < 0.15 {
                continue;
            }
            // Slant 45° downstream in the side's traffic direction.
            let side_dir: f64 = if buf.center_u() >= 0.0 {
                if side == DrivingSide::Right { 1.0 } else { -1.0 }
            } else if side == DrivingSide::Right {
                -1.0
            } else {
                1.0
            };
            let s_margin = (eff_w + line_w_max).max(1.0);
            let mut s_cur = s_margin;
            let mut hi_idx = 0usize;
            while s_cur + eff_w <= tc_len - s_margin {
                let s_a = if side_dir >= 0.0 { s_cur } else { s_cur + eff_w };
                let s_b = if side_dir >= 0.0 { s_cur + eff_w } else { s_cur };
                let (pa_c, da) = sample_polyline(&tc.centerline, &tc_cum, s_a);
                let (pb_c, db) = sample_polyline(&tc.centerline, &tc_cum, s_b);
                let pa = add(pa_c, scale(right_normal(da), u0));
                let pb = add(pb_c, scale(right_normal(db), u1));
                markings.push(MarkingSpec {
                    id: stable_id("mark-bikebuf-hatch", &format!("{}:{}:{hi_idx}", c.id, buf.ordinal)),
                    kind: MarkingKind::BikeLaneLine,
                    color_rgb: white_rgb,
                    width_m: line_w_max,
                    dashed: false,
                    points: vec![pa, pb],
                    level_id: c.level_id,
                });
                s_cur += bike_chev_spacing;
                hi_idx += 1;
            }
        }
        // Crisp CA MUTCD bicycle-lane directional stencils (bicycle symbol + downstream arrow,
        // `bike-lane-symbol-size` from Rulebook) inside every `StripKind::BikeOnly` strip!
        for bstrip in sec.strips.iter().filter(|s| s.kind == StripKind::BikeOnly) {
            let sw = bstrip.width();
            if sw < bike_w_min * 0.75 || tc_len < bike_sym_len + bike_arrow_len + 4.0 {
                continue;
            }
            let u_mid = bstrip.center_u();
            let flow_sgn: f64 = if bstrip.direction < 0 {
                -1.0
            } else if bstrip.direction > 0 {
                1.0
            } else if u_mid >= 0.0 {
                side.sign()
            } else {
                -side.sign()
            };
            let sym_half_w = (sw * 0.28).min(0.45);
            let wheel_r = (sym_half_w * 0.55).min(0.26);
            let sym_half_l = (bike_sym_len * 0.42).min(0.85);
            let arr_len = (bike_arrow_len * 0.70).min(1.30);
            let gap_sa = (bike_sym_gap * 0.45).min(0.85);
            let repeat_step = (par_len * 4.5).max(22.0);
            let s_first = (daylight_m + 3.0).min(tc_len * 0.35);
            let s_last = tc_len - s_first;
            let mut s_pos = s_first;
            let mut st_idx = 0usize;
            while s_pos <= s_last + 0.1 {
                let (pc, tan) = sample_polyline(&tc.centerline, &tc_cum, s_pos);
                let rn = right_normal(tan);
                let fdir = scale(tan, flow_sgn);
                let lat = right_normal(fdir);
                let bc = add(pc, scale(rn, u_mid));
                let pt_local = |ds: f64, du: f64| add(add(bc, scale(fdir, ds)), scale(lat, du));
                // Rear & front bicycle wheels (compact diamond/octagon rings) + diamond frame + bars.
                let w_rear = -sym_half_l * 0.58;
                let w_front = sym_half_l * 0.58;
                for (wk, ws) in [(0usize, w_rear), (1usize, w_front)] {
                    markings.push(MarkingSpec {
                        id: stable_id("mark-bikesym-w", &format!("{}:{}:{st_idx}:{wk}", c.id, bstrip.ordinal)),
                        kind: MarkingKind::BikeLaneLine,
                        color_rgb: white_rgb,
                        width_m: line_w_min,
                        dashed: false,
                        points: vec![
                            pt_local(ws - wheel_r, 0.0),
                            pt_local(ws, wheel_r * 0.85),
                            pt_local(ws + wheel_r, 0.0),
                            pt_local(ws, -wheel_r * 0.85),
                            pt_local(ws - wheel_r, 0.0),
                        ],
                        level_id: c.level_id,
                    });
                }
                // Main frame spine + handlebars.
                markings.push(MarkingSpec {
                    id: stable_id("mark-bikesym-f", &format!("{}:{}:{st_idx}", c.id, bstrip.ordinal)),
                    kind: MarkingKind::BikeLaneLine,
                    color_rgb: white_rgb,
                    width_m: line_w_min,
                    dashed: false,
                    points: vec![
                        pt_local(w_rear, 0.0),
                        pt_local(0.0, sym_half_w * 0.40),
                        pt_local(w_front, 0.0),
                    ],
                    level_id: c.level_id,
                });
                markings.push(MarkingSpec {
                    id: stable_id("mark-bikesym-hb", &format!("{}:{}:{st_idx}", c.id, bstrip.ordinal)),
                    kind: MarkingKind::BikeLaneLine,
                    color_rgb: white_rgb,
                    width_m: line_w_min,
                    dashed: false,
                    points: vec![
                        pt_local(w_front * 0.72, -sym_half_w * 0.75),
                        pt_local(w_front * 0.72, sym_half_w * 0.75),
                    ],
                    level_id: c.level_id,
                });
                // Downstream directional arrow (`s + sym_half_l + gap_sa`).
                let a0 = sym_half_l + gap_sa;
                let a1 = a0 + arr_len;
                if (flow_sgn > 0.0 && s_pos + a1 <= tc_len - 1.5)
                    || (flow_sgn < 0.0 && s_pos - a1 >= 1.5)
                {
                    markings.push(MarkingSpec {
                        id: stable_id("mark-bikearr-s", &format!("{}:{}:{st_idx}", c.id, bstrip.ordinal)),
                        kind: MarkingKind::BikeLaneLine,
                        color_rgb: white_rgb,
                        width_m: line_w_max,
                        dashed: false,
                        points: vec![pt_local(a0, 0.0), pt_local(a1, 0.0)],
                        level_id: c.level_id,
                    });
                    markings.push(MarkingSpec {
                        id: stable_id("mark-bikearr-h", &format!("{}:{}:{st_idx}", c.id, bstrip.ordinal)),
                        kind: MarkingKind::BikeLaneLine,
                        color_rgb: white_rgb,
                        width_m: line_w_max,
                        dashed: false,
                        points: vec![
                            pt_local(a1 - arr_len * 0.38, -sym_half_w * 0.75),
                            pt_local(a1, 0.0),
                            pt_local(a1 - arr_len * 0.38, sym_half_w * 0.75),
                        ],
                        level_id: c.level_id,
                    });
                }
                s_pos += repeat_step;
                st_idx += 1;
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

        // Bridge continuous centerline, lane-divider, and bike-lane markings cleanly across
        // collinear 2-leg through joints (e.g. Market St 4->2 lane joint, Embarcadero 3->2 lane
        // joint) so markings never cut off abruptly across an unmarked trapezoid!
        if j.leg_mouths.len() == 2 && j.polygon.len() >= 3 {
            let m0 = &j.leg_mouths[0];
            let m1 = &j.leg_mouths[1];
            if dot(m0.out_dir, m1.out_dir) <= -0.75 {
                let c0 = &net.corridors[m0.corridor_idx];
                let c1 = &net.corridors[m1.corridor_idx];
                let s0 = &sections[m0.corridor_idx];
                let s1 = &sections[m1.corridor_idx];
                let tc0 = &jlayout.trimmed_corridors[m0.corridor_idx];
                let tc1 = &jlayout.trimmed_corridors[m1.corridor_idx];
                let mouth_u_to_pt = |m: &crate::junction::LegMouth, sec: &CorridorSection, tc: &crate::junction::TrimmedCorridor, u: f64| -> (f64, P2) {
                    let s_pos = if m.at_start { tc.trim_start_m } else { (net.corridors[m.corridor_idx].length() - tc.trim_end_m).max(0.0) };
                    let hl = sec.carriageway_half_left_at(s_pos).max(0.1);
                    let hr = sec.carriageway_half_right_at(s_pos).max(0.1);
                    let base_l = sec.carriage_left_m.max(0.1);
                    let base_r = sec.carriage_right_m.max(0.1);
                    let u_s = if u >= 0.0 { u * (hr / base_r) } else { u * (hl / base_l) };
                    let f = if m.at_start {
                        ((u_s + hl) / (hl + hr)).clamp(0.02, 0.98)
                    } else {
                        ((hr - u_s) / (hl + hr)).clamp(0.02, 0.98)
                    };
                    let pt = [
                        m.left_pt[0] + (m.right_pt[0] - m.left_pt[0]) * f,
                        m.left_pt[1] + (m.right_pt[1] - m.left_pt[1]) * f,
                    ];
                    (f, pt)
                };
                // 1) Undivided two-way double centerline bridge (check actual S2 strips!).
                let s0_undiv = !s0.strips.iter().any(|s| {
                    matches!(
                        s.kind,
                        StripKind::Median | StripKind::RefugeIsland | StripKind::TransitPlatform | StripKind::TwoWayLeftTurn
                    )
                });
                let s1_undiv = !s1.strips.iter().any(|s| {
                    matches!(
                        s.kind,
                        StripKind::Median | StripKind::RefugeIsland | StripKind::TransitPlatform | StripKind::TwoWayLeftTurn
                    )
                });
                if c0.oneway == crate::ingest::SourceOneway::Both
                    && c1.oneway == crate::ingest::SourceOneway::Both
                    && s0_undiv
                    && s1_undiv
                {
                    let find_uc = |sec: &CorridorSection| {
                        sec.strips
                            .windows(2)
                            .find(|p| {
                                p[0].kind.is_drivable_motor_lane()
                                    && p[1].kind.is_drivable_motor_lane()
                                    && p[0].direction != 0
                                    && p[1].direction != 0
                                    && p[0].direction != p[1].direction
                            })
                            .map(|p| p[0].u_hi)
                            .unwrap_or(0.0)
                    };
                    let uc0 = find_uc(s0);
                    let uc1 = find_uc(s1);
                    let half_gap = 0.5 * (double_gap + line_w_max);
                    // Pair same physical sides across the joint (`m0`'s `+u` matches `m1`'s `-u` if directions align).
                    let same_sense = m0.at_start != m1.at_start;
                    for (k, sgn) in [(-1.0f64), (1.0f64)].into_iter().enumerate() {
                        let (_, p0) = mouth_u_to_pt(m0, s0, tc0, uc0 + sgn * half_gap);
                        let sgn1 = if same_sense { sgn } else { -sgn };
                        let (_, p1) = mouth_u_to_pt(m1, s1, tc1, uc1 + sgn1 * half_gap);
                        if dist(p0, p1) >= 0.10 {
                            markings.push(MarkingSpec {
                                id: stable_id("mark-jcl", &format!("{}:{k}", j.cluster_id)),
                                kind: MarkingKind::CenterLineDouble,
                                color_rgb: center_rgb,
                                width_m: line_w_max,
                                dashed: false,
                                points: vec![p0, p1],
                                level_id: j.level_id,
                            });
                        }
                    }
                }
                // 2) Bike-lane border stripes & matching same-direction lane dividers across the joint.
                let collect_lines = |m: &crate::junction::LegMouth, sec: &CorridorSection, tc: &crate::junction::TrimmedCorridor, flip_f: bool| -> Vec<(MarkingKind, f64, P2)> {
                    let mut out = Vec::new();
                    for pair in sec.strips.windows(2) {
                        let kind = if pair[0].kind == StripKind::BikeOnly
                            || pair[1].kind == StripKind::BikeOnly
                            || pair[0].kind == StripKind::BikeBuffer
                            || pair[1].kind == StripKind::BikeBuffer
                        {
                            Some(MarkingKind::BikeLaneLine)
                        } else if pair[0].kind.is_drivable_motor_lane()
                            && pair[1].kind.is_drivable_motor_lane()
                            && pair[0].direction == pair[1].direction
                        {
                            Some(MarkingKind::LaneDividerBroken)
                        } else {
                            None
                        };
                        if let Some(mk) = kind {
                            let (f, pt) = mouth_u_to_pt(m, sec, tc, pair[0].u_hi);
                            let f_norm = if flip_f { 1.0 - f } else { f };
                            out.push((mk, f_norm, pt));
                        }
                    }
                    out
                };
                let l0 = collect_lines(m0, s0, tc0, false);
                let l1 = collect_lines(m1, s1, tc1, true);
                let mut used_l1 = vec![false; l1.len()];
                for (li, &(mk0, f0, p0)) in l0.iter().enumerate() {
                    let mut best: Option<(usize, f64)> = None;
                    for (lj, &(mk1, f1, _)) in l1.iter().enumerate() {
                        if used_l1[lj] || mk1 != mk0 {
                            continue;
                        }
                        let df = (f0 - f1).abs();
                        if df <= 0.18 && best.is_none_or(|b| df < b.1) {
                            best = Some((lj, df));
                        }
                    }
                    if let Some((lj, _)) = best {
                        used_l1[lj] = true;
                        let p1 = l1[lj].2;
                        if dist(p0, p1) >= 0.10 {
                            markings.push(MarkingSpec {
                                id: stable_id("mark-jline", &format!("{}:{li}", j.cluster_id)),
                                kind: mk0,
                                color_rgb: white_rgb,
                                width_m: if mk0 == MarkingKind::BikeLaneLine { line_w_max } else { line_w_min },
                                dashed: mk0 == MarkingKind::LaneDividerBroken,
                                points: vec![p0, p1],
                                level_id: j.level_id,
                            });
                        }
                    }
                }
            }
        }

        if j.level_id != 0 || j.leg_mouths.len() < 3 {
            continue;
        }
        // Skip crosswalk bars at `highway=service` driveway/alley T-junctions (where fewer than
        // 3 through-street legs meet, e.g. Lombard St brick switchback alleys) and on service legs.
        let non_service_legs = j
            .leg_mouths
            .iter()
            .filter(|m| net.corridors[m.corridor_idx].highway != "service")
            .count();
        if non_service_legs < 3 {
            continue;
        }
        let cl = &net.clusters[j.cluster_idx];
        let is_protected_bike_j = !j.corner_refuge_islands.is_empty();
        for (mi, mouth) in j.leg_mouths.iter().enumerate() {
            let corr = &net.corridors[mouth.corridor_idx];
            if corr.highway == "service" {
                continue;
            }
            let sec = &sections[mouth.corridor_idx];
            if !sec.has_kerb {
                continue;
            }
            if corr.is_switchback {
                // Emit a crisp continental crosswalk strictly on the cross-street asphalt along
                // the wide flared bell-mouth throat (never painting onto the brick switchback apron
                // and never adding mid-switchback stop bars or ADA ramps).
                let Some(flare) = crate::junction::compute_switchback_mouth_flare(j, mi, cw_min_w) else {
                    continue;
                };
                let [p_l, p_r] = flare.crosswalk_line;
                let cw_len = dist(p_l, p_r);
                let cw_w = flare.crosswalk_width_m;
                if cw_len < 2.2 {
                    continue;
                }
                let cw_poly = rect_along(p_l, p_r, cw_w * 0.5);
                let cw_area = crate::geom2d::polygon_area(&cw_poly).max(0.1);
                let overlaps_existing_cw = crosswalks.iter().any(|prev| {
                    prev.level_id == j.level_id
                        && crate::geom2d::poly_overlap_area(&cw_poly, &prev.polygon_2d) > cw_area * 0.12
                });
                if overlaps_existing_cw {
                    continue;
                }
                let cw_id = stable_id("crosswalk", &format!("{}:{}:{}", j.cluster_id, mouth.corridor_idx, mi));
                let cw_idx = crosswalks.len();
                crosswalks.push(PedCrosswalkBand {
                    id: cw_id,
                    cluster_id: j.cluster_id,
                    corridor_idx: mouth.corridor_idx,
                    level_id: j.level_id,
                    center_line: [p_l, p_r],
                    width_m: cw_w,
                    length_m: cw_len,
                    polygon_2d: cw_poly.clone(),
                    ramp_ids: [None, None],
                    signalized: cl.signalized,
                });
                crosswalks_by_cluster.entry(j.cluster_id).or_default().push(cw_idx);
                no_park_masks.push(NoParkMask {
                    id: stable_id("nopark-cw", &cw_id.to_string()),
                    reason: NoParkReason::CrosswalkBuffer,
                    polygon_2d: cw_poly,
                    level_id: j.level_id,
                });
                let across = normalize(sub(p_r, p_l));
                let step = (cw_bar_w + cw_bar_sp).max(0.5);
                let n_bars = ((cw_len - 0.6) / step).floor().max(2.0) as usize;
                let bar_half = cw_w * 0.45;
                for bi in 0..n_bars {
                    let d_along = 0.4 + (bi as f64 + 0.5) * ((cw_len - 0.8) / n_bars as f64);
                    let bc = add(p_l, scale(across, d_along));
                    markings.push(MarkingSpec {
                        id: stable_id("mark-cwbar", &format!("{cw_id}:{bi}")),
                        kind: MarkingKind::CrosswalkBar,
                        color_rgb: white_rgb,
                        width_m: cw_bar_w,
                        dashed: false,
                        points: vec![
                            sub(bc, scale(flare.into_sb_dir, bar_half)),
                            add(bc, scale(flare.into_sb_dir, bar_half)),
                        ],
                        level_id: j.level_id,
                    });
                }
                continue;
            }
            let cw_len = dist(mouth.left_pt, mouth.right_pt);
            if cw_len < 2.0 {
                continue;
            }

            // Protected intersection: emit aligned green `CrossbikeBand` just inside the crosswalk
            // (between corner refuge islands and the pedestrian crosswalk) + shark-teeth yield markings!
            let mut cw_offset = 0.2;
            if is_protected_bike_j {
                let cb_w = bike_w_min.max(1.8);
                let cb_id = stable_id("crossbike", &format!("{}:{}:{}", j.cluster_id, mouth.corridor_idx, mi));
                let cb_l = add(mouth.left_pt, scale(mouth.out_dir, 0.15 + cb_w * 0.5));
                let cb_r = add(mouth.right_pt, scale(mouth.out_dir, 0.15 + cb_w * 0.5));
                let cb_poly = rect_along(cb_l, cb_r, cb_w * 0.5);
                let cb_mid = [(cb_l[0] + cb_r[0]) * 0.5, (cb_l[1] + cb_r[1]) * 0.5];
                let cb_in_j = jlayout.junctions.iter().any(|oj| {
                    oj.level_id == j.level_id
                        && oj.polygon.len() >= 3
                        && point_in_polygon(cb_mid, &oj.polygon)
                });
                if !cb_in_j {
                    let cb_idx = crossbikes.len();
                    crossbikes.push(CrossbikeBand {
                        id: cb_id,
                        cluster_id: j.cluster_id,
                        corridor_idx: mouth.corridor_idx,
                        level_id: j.level_id,
                        center_line: [cb_l, cb_r],
                        width_m: cb_w,
                        polygon_2d: cb_poly,
                        signalized: cl.signalized,
                    });
                    crossbikes_by_cluster.entry(j.cluster_id).or_default().push(cb_idx);
                    // Elephant's-feet dotted border markings on both sides of the crossbike.
                    for (ek, off) in [(0usize, -cb_w * 0.48), (1usize, cb_w * 0.48)] {
                        markings.push(MarkingSpec {
                            id: stable_id("mark-cb-edge", &format!("{cb_id}:{ek}")),
                            kind: MarkingKind::BikeLaneLine,
                            color_rgb: white_rgb,
                            width_m: line_w_max,
                            dashed: true,
                            points: vec![
                                add(cb_l, scale(mouth.out_dir, off)),
                                add(cb_r, scale(mouth.out_dir, off)),
                            ],
                            level_id: j.level_id,
                        });
                    }
                    // Yield shark-teeth ahead of the crossbike on the arriving half.
                    let y_pos_c = add(cb_mid, scale(mouth.out_dir, cb_w * 0.5 + 0.35));
                    let arr_side_dir = scale(left_normal(mouth.out_dir), side.sign());
                    let tooth_pitch = (shark_spec.base_min_m + shark_spec.spacing_min_m).max(0.5);
                    let n_teeth = ((cw_len * 0.45) / tooth_pitch).floor().max(2.0) as usize;
                    for ti in 0..n_teeth {
                        let d_lat = (ti as f64 + 0.5) * (cw_len * 0.44 / n_teeth as f64);
                        let tc_pt = add(y_pos_c, scale(arr_side_dir, d_lat));
                        markings.push(MarkingSpec {
                            id: stable_id("mark-cb-shark", &format!("{cb_id}:{ti}")),
                            kind: MarkingKind::YieldSharkTeeth,
                            color_rgb: white_rgb,
                            width_m: shark_spec.base_min_m.min(0.40),
                            dashed: false,
                            points: vec![
                                sub(tc_pt, scale(mouth.out_dir, shark_spec.height_min_m * 0.5)),
                                add(tc_pt, scale(mouth.out_dir, shark_spec.height_min_m * 0.5)),
                            ],
                            level_id: j.level_id,
                        });
                    }
                    cw_offset = 0.15 + cb_w + 0.25;
                }
            }

            let cw_id = stable_id("crosswalk", &format!("{}:{}:{}", j.cluster_id, mouth.corridor_idx, mi));
            // Seat crosswalk band just outside mouth edge (or outside crossbike on protected intersections).
            let p_l = add(mouth.left_pt, scale(mouth.out_dir, cw_offset + cw_min_w * 0.5));
            let p_r = add(mouth.right_pt, scale(mouth.out_dir, cw_offset + cw_min_w * 0.5));
            let cw_poly = rect_along(p_l, p_r, cw_min_w * 0.5);
            let cw_mid = [(p_l[0] + p_r[0]) * 0.5, (p_l[1] + p_r[1]) * 0.5];
            let cw_area = crate::geom2d::polygon_area(&cw_poly).max(0.1);
            // Skip degenerate or overlapping crosswalks at tight acute 5-6 leg junctions
            // (e.g. Geary & Masonic) so two legs never paint overlapping skewed zebras!
            let in_any_junction = jlayout.junctions.iter().any(|oj| {
                oj.level_id == j.level_id
                    && oj.polygon.len() >= 3
                    && crate::geom2d::point_in_polygon(cw_mid, &oj.polygon)
            });
            let overlaps_existing_cw = crosswalks.iter().any(|prev| {
                prev.level_id == j.level_id
                    && crate::geom2d::poly_overlap_area(&cw_poly, &prev.polygon_2d) > cw_area * 0.12
            });
            if in_any_junction || overlaps_existing_cw {
                continue;
            }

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

            // Raised crosswalk speed-table approach triangles when `corr.raised_crosswalk`.
            if corr.raised_crosswalk {
                let ramp_s = cw_offset + cw_min_w + 0.5;
                let ramp_c = add(
                    [(mouth.left_pt[0] + mouth.right_pt[0]) * 0.5, (mouth.left_pt[1] + mouth.right_pt[1]) * 0.5],
                    scale(mouth.out_dir, ramp_s),
                );
                let n_tri = ((cw_len - 0.8) / 0.9).floor().max(2.0) as usize;
                for ti in 0..n_tri {
                    let frac = (ti as f64 + 0.5) / n_tri as f64 - 0.5;
                    let tc_pt = add(ramp_c, scale(across, frac * (cw_len - 0.8)));
                    markings.push(MarkingSpec {
                        id: stable_id("mark-raised-cw", &format!("{cw_id}:{ti}")),
                        kind: MarkingKind::RaisedCrosswalkRamp,
                        color_rgb: white_rgb,
                        width_m: 0.30,
                        dashed: false,
                        points: vec![sub(tc_pt, scale(mouth.out_dir, 0.35)), add(tc_pt, scale(mouth.out_dir, 0.35))],
                        level_id: j.level_id,
                    });
                }
            }

            // UK TSRGD white zig-zag approach lines upstream of crosswalks.
            if sign_style == SignStyleFamily::UkTsrgd {
                let zz_start = cw_offset + cw_min_w + stop_bar_setback + 0.6;
                for (side_k, base_pt, in_n) in [
                    (0usize, mouth.left_pt, right_normal(mouth.out_dir)),
                    (1usize, mouth.right_pt, left_normal(mouth.out_dir)),
                ] {
                    let mut zz_pts = Vec::with_capacity(6);
                    for k in 0..6 {
                        let s_along = zz_start + k as f64 * 1.4;
                        let lat = if k % 2 == 0 { 0.45 } else { 0.95 };
                        zz_pts.push(add(add(base_pt, scale(mouth.out_dir, s_along)), scale(in_n, lat)));
                    }
                    markings.push(MarkingSpec {
                        id: stable_id("mark-zigzag", &format!("{cw_id}:{side_k}")),
                        kind: MarkingKind::ZigZagCrossing,
                        color_rgb: white_rgb,
                        width_m: line_w_min,
                        dashed: false,
                        points: zz_pts,
                        level_id: j.level_id,
                    });
                }
            }

            // Stop bar set back upstream of crosswalk on the ARRIVING half of the roadway
            // (mirrored cleanly by `DrivingSide`!).
            let stop_s = cw_offset + cw_min_w + stop_bar_setback;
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

            // Multi-lane signalized arterial approaches (e.g. Octavia Blvd at Fell St):
            // emit crisp white elongated `KEEP CLEAR` pavement word legends upstream of the
            // stop bar on arriving travel lanes (CA MUTCD Sec. 3B.20 elongated block strokes,
            // sized strictly from `Rulebook` lane & line widths!).
            if cl.signalized
                && matches!(corr.highway.as_str(), "primary" | "secondary")
                && !corr.is_switchback
            {
                let tc_m = &jlayout.trimmed_corridors[mouth.corridor_idx];
                if tc_m.centerline.len() >= 2 {
                    let m_cum = arc_lengths(&tc_m.centerline);
                    let m_len = *m_cum.last().unwrap_or(&0.0);
                    let arr_dir_sgn: i8 = if mouth.at_start { -1 } else { 1 };
                    let arr_strips: Vec<&crate::section::StripSpec> = sec
                        .strips
                        .iter()
                        .filter(|s| s.kind.is_drivable_motor_lane() && s.direction == arr_dir_sgn)
                        .collect();
                    let word_h = (lane_w_urban * 0.55).min(1.75);
                    let word_gap = word_h * 0.45;
                    let legend_need = stop_s + word_h * 2.5 + word_gap + 2.5;
                    if arr_strips.len() >= 2 && m_len >= legend_need {
                        // Place `KEEP` upstream (first word seen by arriving driver) and `CLEAR`
                        // downstream closer to the stop bar (CA MUTCD Sec. 3B.20 reading order!).
                        let s_clear = if mouth.at_start {
                            stop_s + word_h * 0.8 + 1.2
                        } else {
                            m_len - (stop_s + word_h * 0.8 + 1.2)
                        };
                        let s_keep = if mouth.at_start {
                            s_clear + word_h + word_gap
                        } else {
                            s_clear - (word_h + word_gap)
                        };
                        if s_keep > 1.0 && s_keep < m_len - 1.0 && s_clear > 1.0 && s_clear < m_len - 1.0 {
                            for (si_idx, st) in arr_strips.iter().take(2).enumerate() {
                                let u_scale = if st.center_u() >= 0.0 {
                                    tc_m.right_scale
                                } else {
                                    tc_m.left_scale
                                };
                                let usable_w = (st.width() * u_scale - line_w_max * 4.0).max(0.8);
                                for (row_k, (word, s_row)) in [("KEEP", s_keep), ("CLEAR", s_clear)].into_iter().enumerate() {
                                    let (pc, tan) = sample_polyline(&tc_m.centerline, &m_cum, s_row);
                                    let rn = right_normal(tan);
                                    // Forward reading direction of arriving driver = `scale(tan, arr_dir_sgn)`
                                    let fdir = scale(tan, arr_dir_sgn as f64);
                                    let rdir = right_normal(fdir);
                                    let row_c = add(pc, scale(rn, st.center_u() * u_scale));
                                    let n_ch = word.len();
                                    let pitch = (usable_w / (n_ch as f64)).min(word_h * 0.34);
                                    let cw = pitch * 0.72;
                                    let ch = word_h;
                                    let x_start = -0.5 * ((n_ch as f64 - 1.0) * pitch);
                                    for (ci_ch, ch_val) in word.chars().enumerate() {
                                        let xc = x_start + (ci_ch as f64) * pitch;
                                        let strokes = pavement_glyph_strokes(ch_val);
                                        for (sk_i, &(ax, ay, bx, by)) in strokes.iter().enumerate() {
                                            let p_a = add(
                                                add(row_c, scale(rdir, xc + (ax - 0.5) * cw)),
                                                scale(fdir, (ay - 0.5) * ch),
                                            );
                                            let p_b = add(
                                                add(row_c, scale(rdir, xc + (bx - 0.5) * cw)),
                                                scale(fdir, (by - 0.5) * ch),
                                            );
                                            markings.push(MarkingSpec {
                                                id: stable_id(
                                                    "mark-keepclear",
                                                    &format!("{cw_id}:{si_idx}:{row_k}:{ci_ch}:{sk_i}"),
                                                ),
                                                kind: MarkingKind::TurnArrow,
                                                color_rgb: white_rgb,
                                                width_m: line_w_max,
                                                dashed: false,
                                                points: vec![p_a, p_b],
                                                level_id: j.level_id,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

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
            let is_back_in = strip.parking_back_in;
            while s + bay_len <= len_m - start_clear {
                let s_mid = s + bay_len * 0.5;
                let (p_mid, dir) = sample_polyline(&tc.centerline, &cum, s_mid);
                let rn = right_normal(dir);
                let center = add(p_mid, scale(rn, strip.center_u()));
                let flow_dir = if strip.direction < 0 { scale(dir, -1.0) } else { dir };
                // World yaw convention shared with `eo-sim`: `atan2(dx, dz)` so `(sin(yaw), cos(yaw)) == flow_dir`.
                // Pull-in angled bay turns toward the curb (`-curb_side * angle_offset`, slanting downstream);
                // back-in angled bay reverses the diagonal (`+curb_side * angle_offset`) so the parked nose faces
                // downstream-outward ready to pull straight into traffic!
                let base_yaw = flow_dir[0].atan2(flow_dir[1]);
                let heading = if angle_offset.abs() < 0.01 {
                    base_yaw
                } else if is_back_in {
                    base_yaw + (curb_side as f64) * angle_offset
                } else {
                    base_yaw - (curb_side as f64) * angle_offset
                };
                let bdir = [heading.sin(), heading.cos()];
                let half_stripe = line_w_min * 0.5;
                let (eff_len, eff_w) = if angle_offset.abs() < 0.01 {
                    ((bay_len - half_stripe).max(bay_len * 0.9), (bay_w - half_stripe).max(bay_w * 0.9))
                } else {
                    let sw = (bay_len * angle_offset.sin() - half_stripe).max(1.8);
                    // Clamp diagonal stall length cleanly so all 4 rotated corners stay strictly inside
                    // the parking strip `[strip.u_lo, strip.u_hi]` (never intruding on the travel lane!).
                    let sin_a = angle_offset.sin().max(0.5);
                    let cos_a = angle_offset.cos().abs();
                    let fit_l = ((strip.width() - sw * cos_a - 0.08) / sin_a)
                        .clamp(par_min_len * 0.60, bay_w);
                    (fit_l, sw)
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
                        back_in: is_back_in,
                    });
                    // Stall divider marking: TRUE rotated 45°/60° diagonal line for angled bays,
                    // and iconic crisp white parallel-parking T-lines (transverse stall tick +
                    // longitudinal T-cap along the outer edge of the parking lane, matching SF
                    // SFMTA parallel-parking and Class IV parking-protected stalls!).
                    if angle_offset.abs() < 0.01 {
                        let u_in = strip.u_lo + line_w_min;
                        let u_out = strip.u_hi - line_w_min;
                        let t_cap = (par_w * 0.22).min(bay_len * 0.16);
                        // Travel-facing edge of the parking strip (toward u=0) + buffer edge when
                        // parking sits inboard of a `BikeBuffer` (Class IV B_PARKING!).
                        let travel_edge_u = if strip_side > 0 { u_in } else { u_out };
                        let has_adj_buf = sec.strips.iter().any(|os| {
                            os.kind == StripKind::BikeBuffer
                                && ((os.u_lo - strip.u_hi).abs() < 0.05
                                    || (strip.u_lo - os.u_hi).abs() < 0.05)
                        });
                        let buf_edge_u = if strip_side > 0 { u_out } else { u_in };
                        for (end_k, s_tick, stem_lo, stem_hi) in [
                            (0usize, s, (s - t_cap).max(start_clear), (s + t_cap).min(len_m - start_clear)),
                            (1usize, s + bay_len, (s + bay_len - t_cap).max(start_clear), (s + bay_len + t_cap).min(len_m - start_clear)),
                        ] {
                            let (pt_c, td) = sample_polyline(&tc.centerline, &cum, s_tick);
                            let trn = right_normal(td);
                            markings.push(MarkingSpec {
                                id: stable_id("mark-stall", &format!("{}:{}:{ord}:{end_k}", c.id, strip.ordinal)),
                                kind: MarkingKind::ParkingStallTick,
                                color_rgb: white_rgb,
                                width_m: line_w_min,
                                dashed: false,
                                points: vec![add(pt_c, scale(trn, u_in)), add(pt_c, scale(trn, u_out))],
                                level_id: c.level_id,
                            });
                            if stem_hi - stem_lo >= 0.20 {
                                let (p_lo, d_lo) = sample_polyline(&tc.centerline, &cum, stem_lo);
                                let (p_hi, d_hi) = sample_polyline(&tc.centerline, &cum, stem_hi);
                                markings.push(MarkingSpec {
                                    id: stable_id("mark-stall-t", &format!("{}:{}:{ord}:{end_k}", c.id, strip.ordinal)),
                                    kind: MarkingKind::ParkingStallTick,
                                    color_rgb: white_rgb,
                                    width_m: line_w_min,
                                    dashed: false,
                                    points: vec![
                                        add(p_lo, scale(right_normal(d_lo), travel_edge_u)),
                                        add(p_hi, scale(right_normal(d_hi), travel_edge_u)),
                                    ],
                                    level_id: c.level_id,
                                });
                                if has_adj_buf {
                                    markings.push(MarkingSpec {
                                        id: stable_id("mark-stall-tb", &format!("{}:{}:{ord}:{end_k}", c.id, strip.ordinal)),
                                        kind: MarkingKind::ParkingStallTick,
                                        color_rgb: white_rgb,
                                        width_m: line_w_min,
                                        dashed: false,
                                        points: vec![
                                            add(p_lo, scale(right_normal(d_lo), buf_edge_u)),
                                            add(p_hi, scale(right_normal(d_hi), buf_edge_u)),
                                        ],
                                        level_id: c.level_id,
                                    });
                                }
                            }
                        }
                    } else {
                        let b_rn = right_normal(bdir);
                        let edge_c = add(center, scale(b_rn, -eff_w * 0.5));
                        let (tick_p, tick_q) = (
                            sub(edge_c, scale(bdir, eff_len * 0.48)),
                            add(edge_c, scale(bdir, eff_len * 0.48)),
                        );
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
                    if bay_kind == ParkingBayKind::LoadingZone {
                        let p0 = sample_polyline(&tc.centerline, &cum, s).0;
                        let p1 = sample_polyline(&tc.centerline, &cum, (s + bay_len).min(len_m)).0;
                        let kerb_u = if strip_side > 0 { strip.u_hi } else { strip.u_lo };
                        markings.push(MarkingSpec {
                            id: stable_id("mark-yellow-curb", &format!("{}:{}:{ord}", c.id, strip.ordinal)),
                            kind: MarkingKind::YellowLoadingCurb,
                            color_rgb: yellow_rgb,
                            width_m: curb_h,
                            dashed: false,
                            points: vec![add(p0, scale(rn, kerb_u)), add(p1, scale(rn, kerb_u))],
                            level_id: c.level_id,
                        });
                    }
                }
                s += bay_len;
                ord += 1;
            }
        }
    }

    // Surveyed curb-colour zones (`source.curb_zones`: YellowLoadingCurb / BlueAccessibleCurb / RedCurbPaint).
    for cz in &source.curb_zones {
        let (mk, rgb) = match cz.kind {
            CurbZoneKind::YellowCommercialLoading => (MarkingKind::YellowLoadingCurb, yellow_rgb),
            CurbZoneKind::BlueAccessible => (MarkingKind::BlueAccessibleCurb, blue_rgb),
            CurbZoneKind::RedNoStopping => (MarkingKind::RedCurbPaint, red_rgb),
            _ => continue,
        };
        let mut best: Option<(usize, P2, P2, f64)> = None;
        for (ci, tc) in jlayout.trimmed_corridors.iter().enumerate() {
            if tc.level_id != 0 || tc.centerline.len() < 2 {
                continue;
            }
            for edge in [&tc.left_kerb_edge, &tc.right_kerb_edge] {
                if edge.len() < 2 {
                    continue;
                }
                if let Some((sk, _, dk, kp)) = project_point_to_polyline(cz.pos, edge) {
                    if dk <= 6.0 && best.is_none_or(|b| dk < b.3) {
                        let ecum = arc_lengths(edge);
                        let (_, tan) = sample_polyline(edge, &ecum, sk);
                        best = Some((ci, kp, tan, dk));
                    }
                }
            }
        }
        if let Some((_, kp, tan, _)) = best {
            let hl = cz.length_m.unwrap_or(par_len).clamp(2.0, par_len * 3.0) * 0.5;
            markings.push(MarkingSpec {
                id: stable_id("mark-curbzone", &cz.id),
                kind: mk,
                color_rgb: rgb,
                width_m: curb_h,
                dashed: false,
                points: vec![sub(kp, scale(tan, hl)), add(kp, scale(tan, hl))],
                level_id: 0,
            });
        }
    }

    // 3b. Surface parking lot stalls, ADA access-aisle hatch markings, ADA stall-head signs & driveway pads.
    for lot in &access.parking_lots {
        for st in &lot.stalls {
            if overlaps_any_mask(&st.polygon, 0, &no_park_masks) {
                continue;
            }
            let kind = if st.accessible {
                ParkingBayKind::AccessibleStall
            } else {
                match st.angle {
                    LotStallAngle::Deg45 => ParkingBayKind::AngledCurbBay45,
                    LotStallAngle::Deg60 => ParkingBayKind::AngledCurbBay60,
                    LotStallAngle::Deg90 | LotStallAngle::Parallel => ParkingBayKind::SurfaceLotStall,
                }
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
                back_in: false,
            });
        }
        // Diagonal blue access-aisle stripes inside each ADA access aisle.
        for (ai, aisle_poly) in lot.ada_access_aisles.iter().enumerate() {
            if aisle_poly.len() >= 4 {
                let p0 = aisle_poly[0];
                let p1 = aisle_poly[1];
                let p2 = aisle_poly[2];
                let p3 = aisle_poly[3];
                for k in 0..4 {
                    let t = (k as f64 + 0.5) / 4.0;
                    let a = [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t];
                    let b = [p3[0] + (p2[0] - p3[0]) * t, p3[1] + (p2[1] - p3[1]) * t];
                    markings.push(MarkingSpec {
                        id: stable_id("mark-ada-hatch", &format!("{}:{ai}:{k}", lot.id)),
                        kind: MarkingKind::BlueAccessibleCurb,
                        color_rgb: blue_rgb,
                        width_m: line_w_min,
                        dashed: false,
                        points: vec![a, b],
                        level_id: 0,
                    });
                }
            }
        }
        // Upright `SignKind::AdaParking` posts strictly at the head/front curb of each ADA stall!
        if procedural_signs {
            let plate_w = ada_sign.tow_away_sign_width_min_m.max(0.30);
            let plate_h = ada_sign.tow_away_sign_height_min_m.max(0.45);
            for (pi, &(pos, face_yaw)) in lot.ada_sign_posts.iter().enumerate() {
                signs.push(SignSpec {
                    id: stable_id("sign-ada", &format!("{}:{pi}", lot.id)),
                    kind: SignKind::AdaParking,
                    style: sign_style,
                    mount: SignMountKind::StallHeadPost,
                    pos_3d: [pos[0], 0.0, pos[1]],
                    face_yaw_rad: face_yaw,
                    bottom_height_m: ada_sign.bottom_height_min_m,
                    plate_width_m: plate_w,
                    plate_height_m: plate_h,
                    level_id: 0,
                    corridor_id: lot.id,
                    junction_id: None,
                    lane_ids: Vec::new(),
                });
            }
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
                back_in: false,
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
        let j_cb_indices = crossbikes_by_cluster.get(&j.cluster_id).cloned().unwrap_or_default();
        let first_arc_idx = turn_arcs.len();

        // Collect any turn restrictions near this junction (`source.turn_restrictions`).
        let j_restrictions: Vec<&crate::ingest::SourceTurnRestriction> = source
            .turn_restrictions
            .iter()
            .filter(|tr| dist(tr.pos, j.center) <= 28.0)
            .collect();
        let opposing_turn = match side {
            DrivingSide::Right => TurnMovement::Left,
            DrivingSide::Left => TurnMovement::Right,
        };

        for &(mi_in, li_in, p_in, d_in) in &incoming {
            let lane_in = &lanes[li_in];
            let in_corr = &net.corridors[j.leg_mouths[mi_in].corridor_idx];
            for &(mi_out, li_out, p_out, d_out) in &outgoing {
                if mi_in == mi_out {
                    continue; // skip U-turns unless explicitly modeled
                }
                let lane_out = &lanes[li_out];
                if (lane_in.kind == StripKind::BikeOnly) != (lane_out.kind == StripKind::BikeOnly)
                    || (lane_in.kind == StripKind::Tramway) != (lane_out.kind == StripKind::Tramway)
                {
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
                    LaneRole::LeftTurnOnly | LaneRole::TwoWayLeftTurn => movement == TurnMovement::Left,
                    LaneRole::RightTurnOnly => movement == TurnMovement::Right,
                    LaneRole::ThroughOnly | LaneRole::AccelerationMerge | LaneRole::TramOnly => {
                        movement == TurnMovement::Through
                    }
                    LaneRole::ThroughLeft => matches!(movement, TurnMovement::Through | TurnMovement::Left),
                    LaneRole::ThroughRight => matches!(movement, TurnMovement::Through | TurnMovement::Right),
                    LaneRole::AllMovements | LaneRole::BusOnly | LaneRole::BikeOnly => true,
                    LaneRole::EmergencyShoulder => false,
                };
                if !allowed {
                    continue;
                }

                // Evaluate surveyed/OSM turn restrictions (`only` vs `no_*`).
                let out_corr = &net.corridors[j.leg_mouths[mi_out].corridor_idx];
                let mut legal = true;
                for tr in &j_restrictions {
                    if in_corr.source_way_ids.iter().any(|w| w == &tr.from_way) {
                        let matches_to = out_corr.source_way_ids.iter().any(|w| w == &tr.to_way);
                        if (tr.only && !matches_to) || (!tr.only && matches_to) {
                            legal = false;
                            break;
                        }
                    }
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

                // Determine which crosswalks and crossbikes this turning arc crosses (must yield!).
                let mut yields_to = Vec::new();
                let mut yields_to_bikes = Vec::new();
                if movement != TurnMovement::Through {
                    let out_corridor = j.leg_mouths[mi_out].corridor_idx;
                    for &cwi in &j_cw_indices {
                        if crosswalks[cwi].corridor_idx == out_corridor {
                            yields_to.push(crosswalks[cwi].id);
                        }
                    }
                    if lane_in.kind != StripKind::BikeOnly {
                        for &cbi in &j_cb_indices {
                            let cb = &crossbikes[cbi];
                            let hits_cb = cb.corridor_idx == out_corridor
                                || pts_3d.windows(2).any(|w| {
                                    intersect_segments(
                                        [w[0][0], w[0][2]],
                                        [w[1][0], w[1][2]],
                                        cb.center_line[0],
                                        cb.center_line[1],
                                        0.01,
                                    )
                                    .is_some()
                                });
                            if hits_cb {
                                yields_to_bikes.push(cb.id);
                            }
                        }
                    }
                }

                let protected_arrow_only = cl.signalized
                    && lane_in.kind == StripKind::TurnOnly
                    && movement == opposing_turn;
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
                    yields_to_crossbikes: yields_to_bikes,
                    protected_arrow_only,
                    legal,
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

        // --- S7 ApproachControl, Regional SignalHeadSpecs, Junction Procedural Signs & Global Markings ---
        // Mutually exclusive control assignment guarantees ZERO sign-signal contradictions!
        let has_signal_plan = cl.signalized && signal_plans.iter().any(|sp| sp.junction_id == j.cluster_id);
        let is_roundabout_j = j.roundabout_kind != RoundaboutKind::None || cl.kind == JunctionKind::Roundabout;
        let is_slip_j = cl.kind == JunctionKind::SlipLaneTriangle;
        let is_ddi_j = cl.kind == JunctionKind::DivergingDiamond;
        let is_gore_j = matches!(cl.kind, JunctionKind::MergeGore | JunctionKind::DivergeGore);

        let j_radius = j
            .leg_mouths
            .iter()
            .map(|m| dist(j.center, [0.5 * (m.left_pt[0] + m.right_pt[0]), 0.5 * (m.left_pt[1] + m.right_pt[1])]))
            .fold(4.0f64, f64::max);

        // Helper: compute driver's curbside roadside sign position on mouth `mi` at `setback_m` upstream.
        let mouth_sign_pose = |mouth: &crate::junction::LegMouth, setback_m: f64, far_side: bool| -> (P2, f64) {
            let arr_dir = scale(mouth.out_dir, -1.0);
            let curb_out = scale(right_normal(arr_dir), side.sign());
            let half_w = 0.5 * dist(mouth.left_pt, mouth.right_pt);
            let mouth_mid = [
                0.5 * (mouth.left_pt[0] + mouth.right_pt[0]),
                0.5 * (mouth.left_pt[1] + mouth.right_pt[1]),
            ];
            let base = if far_side {
                add(j.center, scale(arr_dir, j_radius + sign_lat.typical_from_curb_face_m))
            } else {
                add(mouth_mid, scale(mouth.out_dir, setback_m))
            };
            let pos = add(base, scale(curb_out, half_w + sign_lat.typical_from_curb_face_m));
            let face_yaw = (-arr_dir[0]).atan2(-arr_dir[1]);
            (pos, face_yaw)
        };

        // Group incoming motor lane indices by mouth_idx.
        let mut in_by_mouth: HashMap<usize, Vec<usize>> = HashMap::new();
        for &(mi_in, li_in, _, _) in &incoming {
            if lanes[li_in].kind.is_drivable_motor_lane() {
                in_by_mouth.entry(mi_in).or_default().push(li_in);
            }
        }

        if has_signal_plan {
            let sp = signal_plans.iter().find(|sp| sp.junction_id == j.cluster_id).unwrap();
            // 1. Signalized junction: set ApproachControl::Signal on EVERY incoming motor lane
            //    and emit regional SignalHeadSpecs (`FarSideMastArm`, `NearSidePole`, `HorizontalOverhead`).
            //    NEVER emit STOP/YIELD signs on any arm!
            for (mi, mouth) in j.leg_mouths.iter().enumerate() {
                let Some(arm_lis) = in_by_mouth.get(&mi) else { continue };
                let corr = &net.corridors[mouth.corridor_idx];
                let arm_lane_ids: Vec<u64> = arm_lis.iter().map(|&li| lanes[li].id).collect();
                let arm_tor = turn_on_red && !corr.turn_on_red_prohibited;
                for &li in arm_lis {
                    lanes[li].approach_control = ApproachControl::Signal {
                        junction_id: j.cluster_id,
                        stop_offset_m: stop_bar_setback,
                        turn_on_red_allowed: arm_tor,
                    };
                }
                let arm_phase_ids: Vec<u32> = sp
                    .phases
                    .iter()
                    .filter(|ph| {
                        ph.vehicle_movements.iter().chain(ph.protected_turns.iter()).chain(ph.permissive_turns.iter()).any(|&aid| {
                            turn_arcs[first_arc_idx..]
                                .iter()
                                .any(|a| a.id == aid && arm_lane_ids.contains(&a.from_lane_id))
                        })
                    })
                    .map(|ph| ph.id)
                    .collect();
                let has_prot_turn = arm_lis.iter().any(|&li| lanes[li].kind == StripKind::TurnOnly);
                let arr_dir = scale(mouth.out_dir, -1.0);
                let curb_out = scale(right_normal(arr_dir), side.sign());
                let half_w = 0.5 * dist(mouth.left_pt, mouth.right_pt);
                let mouth_mid = [
                    0.5 * (mouth.left_pt[0] + mouth.right_pt[0]),
                    0.5 * (mouth.left_pt[1] + mouth.right_pt[1]),
                ];
                let face_yaw = (-arr_dir[0]).atan2(-arr_dir[1]);
                let stop_dist_m = 0.2 + cw_min_w + stop_bar_setback;

                match sig_placement {
                    SignalPlacementStyle::FarSideMastArm => {
                        let pole_2d = add(
                            j.center,
                            add(scale(arr_dir, j_radius + sig_lat), scale(curb_out, half_w + sig_lat)),
                        );
                        let arm_len = (half_w * 1.4).clamp(3.0, 9.0);
                        let head1_2d = add(pole_2d, scale(curb_out, -arm_len * 0.55));
                        let head2_2d = add(pole_2d, scale(curb_out, -arm_len * 0.90));
                        // US MUTCD dual far-side vertical mast-arm heads.
                        signal_heads.push(SignalHeadSpec {
                            id: stable_id("sighead-ma1", &format!("{}:{mi}", j.cluster_id)),
                            junction_id: j.cluster_id,
                            kind: SignalHeadKind::VehicleVertical3,
                            placement: sig_placement,
                            pole_pos_3d: [pole_2d[0], 0.0, pole_2d[1]],
                            head_pos_3d: [head1_2d[0], sig_oh.guidance_min_m, head1_2d[1]],
                            face_yaw_rad: face_yaw,
                            arm_length_m: arm_len * 0.55,
                            lens_order: [0, 1, 2],
                            lane_ids: arm_lane_ids.clone(),
                            phase_ids: arm_phase_ids.clone(),
                            level_id: j.level_id,
                        });
                        signal_heads.push(SignalHeadSpec {
                            id: stable_id("sighead-ma2", &format!("{}:{mi}", j.cluster_id)),
                            junction_id: j.cluster_id,
                            kind: if has_prot_turn {
                                SignalHeadKind::ProtectedArrow4
                            } else {
                                SignalHeadKind::VehicleVertical3
                            },
                            placement: sig_placement,
                            pole_pos_3d: [pole_2d[0], 0.0, pole_2d[1]],
                            head_pos_3d: [head2_2d[0], sig_oh.guidance_min_m, head2_2d[1]],
                            face_yaw_rad: face_yaw,
                            arm_length_m: arm_len * 0.90,
                            lens_order: [0, 1, 2],
                            lane_ids: arm_lane_ids.clone(),
                            phase_ids: arm_phase_ids.clone(),
                            level_id: j.level_id,
                        });
                    }
                    SignalPlacementStyle::NearSidePole => {
                        // EU / UN Vienna / NL / UK near-side pole right at the stop line!
                        let pole_2d = add(
                            mouth_mid,
                            add(scale(mouth.out_dir, stop_dist_m), scale(curb_out, half_w + sig_lat)),
                        );
                        signal_heads.push(SignalHeadSpec {
                            id: stable_id("sighead-ns", &format!("{}:{mi}", j.cluster_id)),
                            junction_id: j.cluster_id,
                            kind: SignalHeadKind::VehicleVertical3,
                            placement: sig_placement,
                            pole_pos_3d: [pole_2d[0], 0.0, pole_2d[1]],
                            head_pos_3d: [pole_2d[0], sig_side.min_above_sidewalk_m, pole_2d[1]],
                            face_yaw_rad: face_yaw,
                            arm_length_m: 0.0,
                            lens_order: [0, 1, 2],
                            lane_ids: arm_lane_ids.clone(),
                            phase_ids: arm_phase_ids.clone(),
                            level_id: j.level_id,
                        });
                        if corr.bike_separated || corr.bike_sep_left != BikeSeparationKind::None || corr.bike_sep_right != BikeSeparationKind::None {
                            signal_heads.push(SignalHeadSpec {
                                id: stable_id("sighead-bike", &format!("{}:{mi}", j.cluster_id)),
                                junction_id: j.cluster_id,
                                kind: SignalHeadKind::BikeHead,
                                placement: sig_placement,
                                pole_pos_3d: [pole_2d[0], 0.0, pole_2d[1]],
                                head_pos_3d: [pole_2d[0], sig_side.min_above_sidewalk_m - 0.6, pole_2d[1]],
                                face_yaw_rad: face_yaw,
                                arm_length_m: 0.0,
                                lens_order: [0, 1, 2],
                                lane_ids: arm_lane_ids.clone(),
                                phase_ids: arm_phase_ids.clone(),
                                level_id: j.level_id,
                            });
                        }
                    }
                    SignalPlacementStyle::HorizontalOverhead => {
                        // Japan MLIT far-side horizontal overhead head: `[2, 1, 0]` = Green-L, Yellow-C, Red-R!
                        let pole_2d = add(
                            j.center,
                            add(scale(arr_dir, j_radius + sig_lat), scale(curb_out, half_w + sig_lat)),
                        );
                        let arm_len = half_w.clamp(2.5, 6.5);
                        let head_2d = add(pole_2d, scale(curb_out, -arm_len * 0.65));
                        signal_heads.push(SignalHeadSpec {
                            id: stable_id("sighead-jp", &format!("{}:{mi}", j.cluster_id)),
                            junction_id: j.cluster_id,
                            kind: SignalHeadKind::VehicleHorizontal3,
                            placement: sig_placement,
                            pole_pos_3d: [pole_2d[0], 0.0, pole_2d[1]],
                            head_pos_3d: [head_2d[0], sig_oh.min_m, head_2d[1]],
                            face_yaw_rad: face_yaw,
                            arm_length_m: arm_len * 0.65,
                            lens_order: [2, 1, 0],
                            lane_ids: arm_lane_ids.clone(),
                            phase_ids: arm_phase_ids.clone(),
                            level_id: j.level_id,
                        });
                    }
                }

                // Emit `NoTurnOnRed` sign when jurisdiction allows TOR by default but this arm forbids it.
                if procedural_signs && turn_on_red && !arm_tor {
                    let (s_pos, s_yaw) = mouth_sign_pose(mouth, stop_dist_m, sig_placement == SignalPlacementStyle::FarSideMastArm);
                    signs.push(SignSpec {
                        id: stable_id("sign-ntor", &format!("{}:{mi}", j.cluster_id)),
                        kind: SignKind::NoTurnOnRed,
                        style: sign_style,
                        mount: if sig_placement == SignalPlacementStyle::FarSideMastArm {
                            SignMountKind::MastArmMounted
                        } else {
                            SignMountKind::NearSidePost
                        },
                        pos_3d: [s_pos[0], 0.0, s_pos[1]],
                        face_yaw_rad: s_yaw,
                        bottom_height_m: sign_h.min_m,
                        plate_width_m: stop_sz.single_lane_conventional_m,
                        plate_height_m: stop_sz.single_lane_conventional_m * 1.2,
                        level_id: j.level_id,
                        corridor_id: corr.id,
                        junction_id: Some(j.cluster_id),
                        lane_ids: arm_lane_ids,
                    });
                }
            }
            // Ped countdown heads for signalized crosswalks.
            for &cwi in &j_cw_indices {
                let cw = &crosswalks[cwi];
                let d_cw = normalize(sub(cw.center_line[1], cw.center_line[0]));
                let p0 = cw.center_line[0];
                signal_heads.push(SignalHeadSpec {
                    id: stable_id("sighead-ped", &cw.id.to_string()),
                    junction_id: j.cluster_id,
                    kind: SignalHeadKind::PedCountdown,
                    placement: sig_placement,
                    pole_pos_3d: [p0[0], 0.0, p0[1]],
                    head_pos_3d: [p0[0], sig_side.min_above_sidewalk_m, p0[1]],
                    face_yaw_rad: d_cw[0].atan2(d_cw[1]),
                    arm_length_m: 0.0,
                    lens_order: [0, 1, 2],
                    lane_ids: Vec::new(),
                    phase_ids: Vec::new(),
                    level_id: j.level_id,
                });
            }
            // Tokyo / Japan MLIT scramble diagonal crosswalk markings at 4+-leg signalized intersections
            // when high-volume wide sidewalks or scramble naming is present.
            if sig_placement == SignalPlacementStyle::HorizontalOverhead && j.leg_mouths.len() >= 4 {
                let wide_walks = j.leg_mouths.iter().any(|m| {
                    let s = &sections[m.corridor_idx];
                    s.walk_left_m >= 3.0 || s.walk_right_m >= 3.0
                });
                if wide_walks || source.name.to_ascii_lowercase().contains("scramble") {
                    let m0 = &j.leg_mouths[0];
                    let m2 = &j.leg_mouths[2];
                    let m1 = &j.leg_mouths[1];
                    let m3 = &j.leg_mouths[3];
                    for (dk, a, b) in [
                        (0usize, m0.right_pt, m2.right_pt),
                        (1usize, m1.right_pt, m3.right_pt),
                    ] {
                        if dist(a, b) >= 4.0 {
                            markings.push(MarkingSpec {
                                id: stable_id("mark-scramble", &format!("{}:{dk}", j.cluster_id)),
                                kind: MarkingKind::ScrambleDiagonal,
                                color_rgb: white_rgb,
                                width_m: cw_bar_w,
                                dashed: true,
                                points: vec![a, b],
                                level_id: j.level_id,
                            });
                        }
                    }
                }
            }
        } else if is_roundabout_j {
            // 2. Roundabout: ApproachControl::YieldToRing on all non-ring entering legs,
            //    in_roundabout + roundabout_id on ring lanes, Turbo no_lane_change_zones,
            //    and regional YieldSharkTeeth / UK GiveWayDoubleBroken + GiveWayTriangle / Mini dome!
            let rb_id = j.cluster_id;
            for (mi, mouth) in j.leg_mouths.iter().enumerate() {
                let corr = &net.corridors[mouth.corridor_idx];
                let Some(arm_lis) = in_by_mouth.get(&mi) else { continue };
                let is_ring_leg = corr.roundabout || corr.roundabout_kind != RoundaboutKind::None;
                if is_ring_leg {
                    for &li in arm_lis {
                        lanes[li].in_roundabout = true;
                        lanes[li].roundabout_id = Some(rb_id);
                        if j.roundabout_kind == RoundaboutKind::Turbo {
                            let llen = crate::geom2d::polyline_length(
                                &lanes[li].centerline_3d.iter().map(|p| [p[0], p[2]]).collect::<Vec<_>>(),
                            );
                            if llen > 0.5 && lanes[li].no_lane_change_zones.is_empty() {
                                lanes[li].no_lane_change_zones.push([0.0, llen]);
                            }
                            lanes[li].left_change_legal = false;
                            lanes[li].right_change_legal = false;
                        }
                    }
                    continue;
                }
                let arm_lane_ids: Vec<u64> = arm_lis.iter().map(|&li| lanes[li].id).collect();
                for &li in arm_lis {
                    lanes[li].approach_control = ApproachControl::YieldToRing {
                        roundabout_id: rb_id,
                        stop_offset_m: stop_bar_setback,
                    };
                }
                if procedural_signs {
                    let (y_pos, y_yaw) = mouth_sign_pose(mouth, stop_bar_setback + 1.5, false);
                    signs.push(SignSpec {
                        id: stable_id("sign-rb-yield", &format!("{}:{mi}", j.cluster_id)),
                        kind: SignKind::Yield,
                        style: sign_style,
                        mount: SignMountKind::NearSidePost,
                        pos_3d: [y_pos[0], 0.0, y_pos[1]],
                        face_yaw_rad: y_yaw,
                        bottom_height_m: sign_h.min_m,
                        plate_width_m: stop_sz.single_lane_conventional_m,
                        plate_height_m: stop_sz.single_lane_conventional_m,
                        level_id: j.level_id,
                        corridor_id: corr.id,
                        junction_id: Some(j.cluster_id),
                        lane_ids: arm_lane_ids.clone(),
                    });
                    let (adv_pos, adv_yaw) = mouth_sign_pose(mouth, stop_bar_setback + 14.0, false);
                    signs.push(SignSpec {
                        id: stable_id("sign-rb-ahead", &format!("{}:{mi}", j.cluster_id)),
                        kind: SignKind::RoundaboutAhead,
                        style: sign_style,
                        mount: SignMountKind::NearSidePost,
                        pos_3d: [adv_pos[0], 0.0, adv_pos[1]],
                        face_yaw_rad: adv_yaw,
                        bottom_height_m: sign_h.min_m,
                        plate_width_m: stop_sz.single_lane_conventional_m,
                        plate_height_m: stop_sz.single_lane_conventional_m,
                        level_id: j.level_id,
                        corridor_id: corr.id,
                        junction_id: Some(j.cluster_id),
                        lane_ids: arm_lane_ids,
                    });
                }
                // Roundabout entry yield markings.
                let mouth_mid = [
                    0.5 * (mouth.left_pt[0] + mouth.right_pt[0]),
                    0.5 * (mouth.left_pt[1] + mouth.right_pt[1]),
                ];
                let mouth_w = dist(mouth.left_pt, mouth.right_pt);
                let arr_side_dir = scale(left_normal(mouth.out_dir), side.sign());
                let yl_c = add(mouth_mid, scale(mouth.out_dir, 0.5 + stop_bar_setback * 0.5));
                let yl_out = add(yl_c, scale(arr_side_dir, mouth_w * 0.46));
                if sign_style == SignStyleFamily::UkTsrgd {
                    for (gk, ds) in [(0usize, 0.0), (1usize, 0.35)] {
                        markings.push(MarkingSpec {
                            id: stable_id("mark-gw-dbl", &format!("{}:{mi}:{gk}", j.cluster_id)),
                            kind: MarkingKind::GiveWayDoubleBroken,
                            color_rgb: white_rgb,
                            width_m: line_w_max,
                            dashed: true,
                            points: vec![
                                add(yl_c, scale(mouth.out_dir, ds)),
                                add(yl_out, scale(mouth.out_dir, ds)),
                            ],
                            level_id: j.level_id,
                        });
                    }
                    let tri_tip = add(add(yl_c, scale(arr_side_dir, mouth_w * 0.23)), scale(mouth.out_dir, 1.4));
                    let tri_l = add(add(tri_tip, scale(mouth.out_dir, 1.8)), scale(arr_side_dir, -0.55));
                    let tri_r = add(add(tri_tip, scale(mouth.out_dir, 1.8)), scale(arr_side_dir, 0.55));
                    markings.push(MarkingSpec {
                        id: stable_id("mark-gw-tri", &format!("{}:{mi}", j.cluster_id)),
                        kind: MarkingKind::GiveWayTriangle,
                        color_rgb: white_rgb,
                        width_m: line_w_max,
                        dashed: false,
                        points: vec![tri_l, tri_tip, tri_r, tri_l],
                        level_id: j.level_id,
                    });
                } else {
                    let pitch = (shark_spec.base_min_m + shark_spec.spacing_min_m).max(0.5);
                    let n_t = ((mouth_w * 0.45) / pitch).floor().max(2.0) as usize;
                    for ti in 0..n_t {
                        let d_lat = (ti as f64 + 0.5) * (mouth_w * 0.44 / n_t as f64);
                        let tp = add(yl_c, scale(arr_side_dir, d_lat));
                        markings.push(MarkingSpec {
                            id: stable_id("mark-rb-shark", &format!("{}:{mi}:{ti}", j.cluster_id)),
                            kind: MarkingKind::YieldSharkTeeth,
                            color_rgb: white_rgb,
                            width_m: shark_spec.base_min_m.min(0.45),
                            dashed: false,
                            points: vec![
                                sub(tp, scale(mouth.out_dir, shark_spec.height_min_m * 0.5)),
                                add(tp, scale(mouth.out_dir, shark_spec.height_min_m * 0.5)),
                            ],
                            level_id: j.level_id,
                        });
                    }
                }
            }
            // Mini-roundabout white painted dome circle (`<= mini_spec.dome_max_diameter_m`).
            if j.roundabout_kind == RoundaboutKind::Mini {
                let r_dome = (0.5 * mini_spec.dome_max_diameter_m).min(j_radius * 0.42).max(0.75);
                let mut ring = Vec::with_capacity(17);
                for k in 0..=16 {
                    let ang = (k as f64) * std::f64::consts::TAU / 16.0;
                    ring.push([j.center[0] + r_dome * ang.cos(), j.center[1] + r_dome * ang.sin()]);
                }
                markings.push(MarkingSpec {
                    id: stable_id("mark-mini-dome", &j.cluster_id.to_string()),
                    kind: MarkingKind::MiniRoundaboutDome,
                    color_rgb: white_rgb,
                    width_m: line_w_max * 2.0,
                    dashed: false,
                    points: ring,
                    level_id: j.level_id,
                });
            }
        } else if is_slip_j {
            // 3. Channelized slip-lane triangle: Yield + PedestrianCrossing on slip leg!
            for (mi, mouth) in j.leg_mouths.iter().enumerate() {
                let corr = &net.corridors[mouth.corridor_idx];
                let Some(arm_lis) = in_by_mouth.get(&mi) else { continue };
                let is_slip_leg = corr.highway.ends_with("_link")
                    || j.leg_mouths
                        .iter()
                        .any(|om| highway_priority_rank(&net.corridors[om.corridor_idx].highway) > highway_priority_rank(&corr.highway));
                if !is_slip_leg {
                    continue;
                }
                let arm_lane_ids: Vec<u64> = arm_lis.iter().map(|&li| lanes[li].id).collect();
                for &li in arm_lis {
                    lanes[li].approach_control = ApproachControl::Yield {
                        stop_offset_m: stop_bar_setback,
                    };
                }
                if procedural_signs {
                    let (y_pos, y_yaw) = mouth_sign_pose(mouth, stop_bar_setback + 1.5, false);
                    signs.push(SignSpec {
                        id: stable_id("sign-slip-yield", &format!("{}:{mi}", j.cluster_id)),
                        kind: SignKind::Yield,
                        style: sign_style,
                        mount: SignMountKind::NearSidePost,
                        pos_3d: [y_pos[0], 0.0, y_pos[1]],
                        face_yaw_rad: y_yaw,
                        bottom_height_m: sign_h.min_m,
                        plate_width_m: stop_sz.single_lane_conventional_m,
                        plate_height_m: stop_sz.single_lane_conventional_m,
                        level_id: j.level_id,
                        corridor_id: corr.id,
                        junction_id: Some(j.cluster_id),
                        lane_ids: arm_lane_ids.clone(),
                    });
                    let (p_pos, p_yaw) = mouth_sign_pose(mouth, stop_bar_setback + 5.5, false);
                    signs.push(SignSpec {
                        id: stable_id("sign-slip-ped", &format!("{}:{mi}", j.cluster_id)),
                        kind: SignKind::PedestrianCrossing,
                        style: sign_style,
                        mount: SignMountKind::NearSidePost,
                        pos_3d: [p_pos[0], 0.0, p_pos[1]],
                        face_yaw_rad: p_yaw,
                        bottom_height_m: sign_h.min_m,
                        plate_width_m: stop_sz.single_lane_conventional_m,
                        plate_height_m: stop_sz.single_lane_conventional_m,
                        level_id: j.level_id,
                        corridor_id: corr.id,
                        junction_id: Some(j.cluster_id),
                        lane_ids: arm_lane_ids,
                    });
                }
            }
        } else if is_ddi_j {
            // 4. Diverging Diamond Interchange: CrossoverGuideDotted + DoNotEnter + OneWay!
            for arc in &turn_arcs[first_arc_idx..] {
                if arc.points_3d.len() >= 2 {
                    markings.push(MarkingSpec {
                        id: stable_id("mark-ddi-guide", &arc.id.to_string()),
                        kind: MarkingKind::CrossoverGuideDotted,
                        color_rgb: white_rgb,
                        width_m: line_w_min,
                        dashed: true,
                        points: arc.points_3d.iter().map(|p| [p[0], p[2]]).collect(),
                        level_id: j.level_id,
                    });
                }
            }
            if procedural_signs {
                for (mi, mouth) in j.leg_mouths.iter().enumerate() {
                    let corr = &net.corridors[mouth.corridor_idx];
                    let (s_pos, s_yaw) = mouth_sign_pose(mouth, 2.0, false);
                    let has_in = in_by_mouth.contains_key(&mi);
                    signs.push(SignSpec {
                        id: stable_id("sign-ddi", &format!("{}:{mi}", j.cluster_id)),
                        kind: if has_in {
                            SignKind::OneWay { dir: 1 }
                        } else {
                            SignKind::DoNotEnter
                        },
                        style: sign_style,
                        mount: if has_in {
                            SignMountKind::NearSidePost
                        } else {
                            SignMountKind::MedianNosePost
                        },
                        pos_3d: [s_pos[0], 0.0, s_pos[1]],
                        face_yaw_rad: s_yaw,
                        bottom_height_m: sign_h.min_m,
                        plate_width_m: stop_sz.single_lane_conventional_m,
                        plate_height_m: stop_sz.single_lane_conventional_m,
                        level_id: j.level_id,
                        corridor_id: corr.id,
                        junction_id: Some(j.cluster_id),
                        lane_ids: Vec::new(),
                    });
                }
            }
        } else if is_gore_j && j.leg_mouths.len() >= 3 {
            // 5. Highway Merge / Diverge Gore: upstream-pointing white `GoreChevron` + `GoreExtensionDotted` + `SignKind::Merge`!
            let mut best_pair: Option<(usize, usize, f64)> = None;
            for a in 0..j.leg_mouths.len() {
                for b in (a + 1)..j.leg_mouths.len() {
                    let dp = dot(j.leg_mouths[a].out_dir, j.leg_mouths[b].out_dir);
                    if best_pair.is_none_or(|bp| dp > bp.2) {
                        best_pair = Some((a, b, dp));
                    }
                }
            }
            if let Some((ka, kb, _)) = best_pair {
                let ma = &j.leg_mouths[ka];
                let mb = &j.leg_mouths[kb];
                let bis = normalize(add(ma.out_dir, mb.out_dir));
                let perp = right_normal(bis);
                let nose = j.center;
                let base_a = [0.5 * (ma.left_pt[0] + ma.right_pt[0]), 0.5 * (ma.left_pt[1] + ma.right_pt[1])];
                let base_b = [0.5 * (mb.left_pt[0] + mb.right_pt[0]), 0.5 * (mb.left_pt[1] + mb.right_pt[1])];
                let base_mid = [0.5 * (base_a[0] + base_b[0]), 0.5 * (base_a[1] + base_b[1])];
                let gore_len = dist(nose, base_mid).max(4.0);
                // Gore extension dotted line from nose out along bisector.
                markings.push(MarkingSpec {
                    id: stable_id("mark-gore-ext", &j.cluster_id.to_string()),
                    kind: MarkingKind::GoreExtensionDotted,
                    color_rgb: white_rgb,
                    width_m: gore_spec.channelizing_line_width_m,
                    dashed: true,
                    points: vec![nose, add(nose, scale(bis, gore_len * 0.9))],
                    level_id: j.level_id,
                });
                // Upstream-pointing white chevrons inside the gore wedge.
                let step = gore_spec.spacing_typical_m.clamp(2.5, 6.0);
                let n_chev = ((gore_len * 0.75) / step).floor().max(2.0) as usize;
                for ci in 0..n_chev {
                    let frac = (ci as f64 + 1.0) / (n_chev as f64 + 1.0);
                    let apex = add(nose, scale(bis, gore_len * frac));
                    let wing = (dist(base_a, base_b) * 0.28 * frac).clamp(0.45, 2.5);
                    let back_d = wing * 0.7;
                    let w_l = add(add(apex, scale(bis, back_d)), scale(perp, -wing));
                    let w_r = add(add(apex, scale(bis, back_d)), scale(perp, wing));
                    markings.push(MarkingSpec {
                        id: stable_id("mark-gore-chev", &format!("{}:{ci}", j.cluster_id)),
                        kind: MarkingKind::GoreChevron,
                        color_rgb: white_rgb,
                        width_m: gore_spec.chevron_width_m.min(0.45),
                        dashed: false,
                        points: vec![w_l, apex, w_r],
                        level_id: j.level_id,
                    });
                }
                if procedural_signs && cl.kind == JunctionKind::MergeGore {
                    let (s_pos, s_yaw) = mouth_sign_pose(ma, 12.0, false);
                    signs.push(SignSpec {
                        id: stable_id("sign-merge", &j.cluster_id.to_string()),
                        kind: SignKind::Merge { from_side: side.sign_i8() },
                        style: sign_style,
                        mount: SignMountKind::NearSidePost,
                        pos_3d: [s_pos[0], 0.0, s_pos[1]],
                        face_yaw_rad: s_yaw,
                        bottom_height_m: sign_h.min_m,
                        plate_width_m: stop_sz.expressway_m,
                        plate_height_m: stop_sz.expressway_m,
                        level_id: j.level_id,
                        corridor_id: net.corridors[ma.corridor_idx].id,
                        junction_id: Some(j.cluster_id),
                        lane_ids: in_by_mouth
                            .get(&ka)
                            .map(|v| v.iter().map(|&li| lanes[li].id).collect())
                            .unwrap_or_default(),
                    });
                }
            }
        } else if j.leg_mouths.len() >= 3 && j.level_id == 0 {
            // 6. Unsignalized 3+-leg ground junction: check surveyed `source.stops` FIRST,
            //    otherwise apply minor-leg / T-stem STOP control (or all-way stop on equal local 4-ways).
            let near_stops: Vec<&crate::ingest::SourceControlNode> = source
                .stops
                .iter()
                .filter(|sn| dist(sn.pos, cl.center) <= 18.0)
                .collect();
            let is_all_way_survey = near_stops
                .iter()
                .any(|sn| sn.all_way || sn.kind == ControlNodeKind::AllWayStop);
            let has_yield_survey = near_stops.iter().any(|sn| sn.kind == ControlNodeKind::Yield);

            let max_rank = j
                .leg_mouths
                .iter()
                .map(|m| highway_priority_rank(&net.corridors[m.corridor_idx].highway))
                .max()
                .unwrap_or(2);
            let min_rank = j
                .leg_mouths
                .iter()
                .map(|m| highway_priority_rank(&net.corridors[m.corridor_idx].highway))
                .min()
                .unwrap_or(2);

            // Detect T-stem leg (when 3 equal-class legs meet, the leg orthogonal to the collinear pair).
            let mut t_stem_mi: Option<usize> = None;
            if j.leg_mouths.len() == 3 && max_rank == min_rank {
                let mut best_collinear = (0usize, 1usize, 1.0f64);
                for (a, b) in [(0, 1), (1, 2), (0, 2)] {
                    let dp = dot(j.leg_mouths[a].out_dir, j.leg_mouths[b].out_dir);
                    if dp < best_collinear.2 {
                        best_collinear = (a, b, dp);
                    }
                }
                if best_collinear.2 < -0.65 {
                    t_stem_mi = Some(3 - best_collinear.0 - best_collinear.1);
                }
            }
            let equal_local_4way = j.leg_mouths.len() >= 4 && max_rank == min_rank && max_rank <= 3;
            let is_all_way = is_all_way_survey || (near_stops.is_empty() && equal_local_4way);

            for (mi, mouth) in j.leg_mouths.iter().enumerate() {
                let Some(arm_lis) = in_by_mouth.get(&mi) else { continue };
                let corr = &net.corridors[mouth.corridor_idx];
                if corr.is_motorway_or_ramp() {
                    continue;
                }
                let rank = highway_priority_rank(&corr.highway);
                let explicit_arm_stop = near_stops.iter().any(|sn| {
                    matches!(sn.kind, ControlNodeKind::Stop | ControlNodeKind::AllWayStop)
                        && (sn.way_ids.is_empty()
                            || sn.way_ids.iter().any(|w| corr.source_way_ids.contains(w)))
                });
                let is_minor = rank < max_rank || t_stem_mi == Some(mi);
                let arm_lane_ids: Vec<u64> = arm_lis.iter().map(|&li| lanes[li].id).collect();
                let mouth_w = dist(mouth.left_pt, mouth.right_pt);

                if is_all_way || explicit_arm_stop || is_minor {
                    let use_yield = !is_all_way && !explicit_arm_stop && has_yield_survey;
                    for &li in arm_lis {
                        lanes[li].approach_control = if use_yield {
                            ApproachControl::Yield {
                                stop_offset_m: stop_bar_setback,
                            }
                        } else {
                            ApproachControl::Stop {
                                all_way: is_all_way,
                                stop_offset_m: stop_bar_setback,
                            }
                        };
                    }
                    if procedural_signs {
                        let (s_pos, s_yaw) = mouth_sign_pose(mouth, 0.2 + cw_min_w + stop_bar_setback, false);
                        let plate = if arm_lis.len() >= 2 {
                            stop_sz.multi_lane_conventional_m
                        } else {
                            stop_sz.single_lane_conventional_m
                        };
                        signs.push(SignSpec {
                            id: stable_id(
                                if use_yield { "sign-yield" } else { "sign-stop" },
                                &format!("{}:{mi}", j.cluster_id),
                            ),
                            kind: if use_yield { SignKind::Yield } else { SignKind::Stop },
                            style: sign_style,
                            mount: SignMountKind::NearSidePost,
                            pos_3d: [s_pos[0], 0.0, s_pos[1]],
                            face_yaw_rad: s_yaw,
                            bottom_height_m: sign_h.min_m,
                            plate_width_m: plate,
                            plate_height_m: plate,
                            level_id: j.level_id,
                            corridor_id: corr.id,
                            junction_id: Some(j.cluster_id),
                            lane_ids: arm_lane_ids.clone(),
                        });
                        if is_all_way && !use_yield {
                            signs.push(SignSpec {
                                id: stable_id("sign-allway", &format!("{}:{mi}", j.cluster_id)),
                                kind: SignKind::AllWayPlaque,
                                style: sign_style,
                                mount: SignMountKind::NearSidePost,
                                pos_3d: [s_pos[0], 0.0, s_pos[1]],
                                face_yaw_rad: s_yaw,
                                bottom_height_m: sign_h.secondary_sign_min_m,
                                plate_width_m: plate * 0.6,
                                plate_height_m: plate * 0.25,
                                level_id: j.level_id,
                                corridor_id: corr.id,
                                junction_id: Some(j.cluster_id),
                                lane_ids: arm_lane_ids.clone(),
                            });
                        }
                        // CA MUTCD / Rulebook: wide one-way street STOP sign mounted on both sides!
                        if !use_yield
                            && corr.oneway != crate::ingest::SourceOneway::Both
                            && mouth_w >= oneway_both_w
                        {
                            let arr_dir = scale(mouth.out_dir, -1.0);
                            let opp_out = scale(right_normal(arr_dir), -side.sign());
                            let mouth_mid = [
                                0.5 * (mouth.left_pt[0] + mouth.right_pt[0]),
                                0.5 * (mouth.left_pt[1] + mouth.right_pt[1]),
                            ];
                            let opp_pos = add(
                                add(mouth_mid, scale(mouth.out_dir, 0.2 + cw_min_w + stop_bar_setback)),
                                scale(opp_out, mouth_w * 0.5 + sign_lat.typical_from_curb_face_m),
                            );
                            signs.push(SignSpec {
                                id: stable_id("sign-stop-opp", &format!("{}:{mi}", j.cluster_id)),
                                kind: SignKind::Stop,
                                style: sign_style,
                                mount: SignMountKind::NearSidePost,
                                pos_3d: [opp_pos[0], 0.0, opp_pos[1]],
                                face_yaw_rad: s_yaw,
                                bottom_height_m: sign_h.min_m,
                                plate_width_m: plate,
                                plate_height_m: plate,
                                level_id: j.level_id,
                                corridor_id: corr.id,
                                junction_id: Some(j.cluster_id),
                                lane_ids: arm_lane_ids,
                            });
                        }
                    }
                }
            }
        }
    }

    // 4b. Cross-Level `TurnArc`s across EVERY `LevelSeam` (`net.level_seams`)!
    //     Ensures all ramp touchdowns, bridge abutments, and tunnel portals (`L1<->L0`, `L-1<->L0`,
    //     `L2<->L1`, `L3<->L2`) are drivable with ZERO traffic dead ends!
    let mut existing_arc_pairs: HashSet<(u64, u64)> = turn_arcs
        .iter()
        .map(|a| (a.from_lane_id, a.to_lane_id))
        .collect();
    for seam in &net.level_seams {
        let collect_cluster_io = |cl_idx: usize| -> (Vec<(usize, P2, P2)>, Vec<(usize, P2, P2)>) {
            let mut inc = Vec::new();
            let mut out = Vec::new();
            let Some(cl) = net.clusters.get(cl_idx) else {
                return (inc, out);
            };
            for leg in &cl.legs {
                let Some(l_list) = corridor_lanes.get(&leg.corridor_idx) else {
                    continue;
                };
                for &li in l_list {
                    let l = &lanes[li];
                    if l.centerline_3d.len() < 2 {
                        continue;
                    }
                    let arrives = (leg.at_start && l.direction < 0) || (!leg.at_start && l.direction > 0);
                    if arrives {
                        let p_end = *l.centerline_3d.last().unwrap();
                        let p_prev = l.centerline_3d[l.centerline_3d.len() - 2];
                        inc.push((li, [p_end[0], p_end[2]], normalize([p_end[0] - p_prev[0], p_end[2] - p_prev[2]])));
                    } else {
                        let p_start = l.centerline_3d[0];
                        let p_next = l.centerline_3d[1];
                        out.push((li, [p_start[0], p_start[2]], normalize([p_next[0] - p_start[0], p_next[2] - p_start[2]])));
                    }
                }
            }
            (inc, out)
        };
        let (up_in, up_out) = collect_cluster_io(seam.upper_cluster_idx);
        let (lo_in, lo_out) = collect_cluster_io(seam.lower_cluster_idx);
        let anchor_jid = net.clusters.get(seam.cluster_idx).map(|c| c.id).unwrap_or(seam.id);

        for (src_list, dst_list) in [(&up_in, &lo_out), (&lo_in, &up_out)] {
            let mut emitted_dir = 0usize;
            for &(li_in, p_in, d_in) in src_list {
                let lane_in = &lanes[li_in];
                for &(li_out, p_out, d_out) in dst_list {
                    let lane_out = &lanes[li_out];
                    if (lane_in.kind == StripKind::BikeOnly) != (lane_out.kind == StripKind::BikeOnly)
                        || (lane_in.kind == StripKind::Tramway) != (lane_out.kind == StripKind::Tramway)
                    {
                        continue;
                    }
                    let dp = dot(d_in, d_out);
                    if dp < -0.75 {
                        continue; // skip sharp reversals when straight/turn paths exist
                    }
                    if !existing_arc_pairs.insert((lane_in.id, lane_out.id)) {
                        continue;
                    }
                    let cr = cross(d_in, d_out);
                    let movement = if dp > 0.55 {
                        TurnMovement::Through
                    } else if cr > 0.0 {
                        TurnMovement::Right
                    } else {
                        TurnMovement::Left
                    };
                    let ctrl = seam.pos;
                    let mut pts_3d = Vec::with_capacity(9);
                    for step in 0..=8 {
                        let t = step as f64 / 8.0;
                        let omt = 1.0 - t;
                        let x = omt * omt * p_in[0] + 2.0 * omt * t * ctrl[0] + t * t * p_out[0];
                        let z = omt * omt * p_in[1] + 2.0 * omt * t * ctrl[1] + t * t * p_out[1];
                        pts_3d.push([x, 0.0, z]);
                    }
                    turn_arcs.push(TurnArc {
                        id: stable_id("arc-seam", &format!("{}:{}:{}", seam.id, lane_in.id, lane_out.id)),
                        junction_id: anchor_jid,
                        from_lane_id: lane_in.id,
                        to_lane_id: lane_out.id,
                        movement,
                        points_3d: pts_3d,
                        envelope: lane_in.envelope,
                        yields_to_crosswalks: Vec::new(),
                        yields_to_crossbikes: Vec::new(),
                        protected_arrow_only: false,
                        legal: true,
                    });
                    emitted_dir += 1;
                }
            }
            // Fallback for sharp hairpin/parallel seams where dp < -0.75 filtered all pairs:
            // guarantee >= 1 legal cross-level arc whenever modal directions allow.
            if emitted_dir == 0 {
                'fb: for &(li_in, p_in, _) in src_list {
                    let lane_in = &lanes[li_in];
                    for &(li_out, p_out, _) in dst_list {
                        let lane_out = &lanes[li_out];
                        if (lane_in.kind == StripKind::BikeOnly) != (lane_out.kind == StripKind::BikeOnly)
                            || (lane_in.kind == StripKind::Tramway) != (lane_out.kind == StripKind::Tramway)
                        {
                            continue;
                        }
                        if !existing_arc_pairs.insert((lane_in.id, lane_out.id)) {
                            continue;
                        }
                        let ctrl = seam.pos;
                        let mut pts_3d = Vec::with_capacity(9);
                        for step in 0..=8 {
                            let t = step as f64 / 8.0;
                            let omt = 1.0 - t;
                            let x = omt * omt * p_in[0] + 2.0 * omt * t * ctrl[0] + t * t * p_out[0];
                            let z = omt * omt * p_in[1] + 2.0 * omt * t * ctrl[1] + t * t * p_out[1];
                            pts_3d.push([x, 0.0, z]);
                        }
                        turn_arcs.push(TurnArc {
                            id: stable_id("arc-seam-fb", &format!("{}:{}:{}", seam.id, lane_in.id, lane_out.id)),
                            junction_id: anchor_jid,
                            from_lane_id: lane_in.id,
                            to_lane_id: lane_out.id,
                            movement: TurnMovement::Through,
                            points_3d: pts_3d,
                            envelope: lane_in.envelope,
                            yields_to_crosswalks: Vec::new(),
                            yields_to_crossbikes: Vec::new(),
                            protected_arrow_only: false,
                            legal: true,
                        });
                        break 'fb;
                    }
                }
            }
        }
    }

    // 4c. Corridor-Level Procedural Signs, Ramp Meters, Rail Crossings, Keep-Clear Boxes & Queue Loops!
    let roadside_corridor_pose = |tc: &crate::junction::TrimmedCorridor,
                                  sec: &CorridorSection,
                                  s_along: f64,
                                  travel_dir_sign: f64|
     -> (P2, f64) {
        let cum = arc_lengths(&tc.centerline);
        let len_m = *cum.last().unwrap_or(&0.0);
        let (pt, raw_tan) = sample_polyline(&tc.centerline, &cum, s_along.clamp(0.0, len_m));
        let travel_dir = scale(raw_tan, travel_dir_sign);
        let curb_out = scale(right_normal(travel_dir), side.sign());
        let side_on_corr = dot(curb_out, right_normal(raw_tan));
        let half_c = if side_on_corr >= 0.0 {
            sec.carriageway_half_right_at(tc.trim_start_m + s_along)
        } else {
            sec.carriageway_half_left_at(tc.trim_start_m + s_along)
        };
        let pos = add(pt, scale(curb_out, half_c + sign_lat.typical_from_curb_face_m));
        let face_yaw = (-travel_dir[0]).atan2(-travel_dir[1]);
        (pos, face_yaw)
    };

    for (ci, (tc, (c, sec))) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
        .enumerate()
    {
        if c.is_pedestrian_only() || tc.centerline.len() < 2 {
            continue;
        }
        let cum = arc_lengths(&tc.centerline);
        let len_m = *cum.last().unwrap_or(&0.0);
        let c_lis = corridor_lanes.get(&ci).cloned().unwrap_or_default();
        let motor_ids: Vec<u64> = c_lis
            .iter()
            .filter(|&&li| lanes[li].kind.is_drivable_motor_lane())
            .map(|&li| lanes[li].id)
            .collect();

        // One-way signs (`OneWay` at entry + `DoNotEnter` at wrong-way exit).
        if procedural_signs
            && c.oneway != crate::ingest::SourceOneway::Both
            && !c.roundabout
            && len_m >= 6.0
        {
            let dir_sgn = if c.oneway == crate::ingest::SourceOneway::Reverse { -1.0 } else { 1.0 };
            let entry_s = if dir_sgn > 0.0 { 2.5_f64.min(len_m * 0.25) } else { (len_m - 2.5).max(len_m * 0.75) };
            let exit_s = if dir_sgn > 0.0 { (len_m - 2.5).max(len_m * 0.75) } else { 2.5_f64.min(len_m * 0.25) };
            let (ow_pos, ow_yaw) = roadside_corridor_pose(tc, sec, entry_s, dir_sgn);
            signs.push(SignSpec {
                id: stable_id("sign-oneway", &c.id.to_string()),
                kind: SignKind::OneWay { dir: 1 },
                style: sign_style,
                mount: SignMountKind::NearSidePost,
                pos_3d: [ow_pos[0], 0.0, ow_pos[1]],
                face_yaw_rad: ow_yaw,
                bottom_height_m: sign_h.min_m,
                plate_width_m: stop_sz.single_lane_conventional_m * 1.2,
                plate_height_m: stop_sz.single_lane_conventional_m * 0.45,
                level_id: c.level_id,
                corridor_id: c.id,
                junction_id: None,
                lane_ids: motor_ids.clone(),
            });
            // Wrong-way exit: face AGAINST legal travel (`-dir_sgn`).
            let (dne_pos, dne_yaw) = roadside_corridor_pose(tc, sec, exit_s, -dir_sgn);
            signs.push(SignSpec {
                id: stable_id("sign-dne", &c.id.to_string()),
                kind: SignKind::DoNotEnter,
                style: sign_style,
                mount: SignMountKind::NearSidePost,
                pos_3d: [dne_pos[0], 0.0, dne_pos[1]],
                face_yaw_rad: dne_yaw,
                bottom_height_m: sign_h.min_m,
                plate_width_m: stop_sz.single_lane_conventional_m,
                plate_height_m: stop_sz.single_lane_conventional_m,
                level_id: c.level_id,
                corridor_id: c.id,
                junction_id: None,
                lane_ids: motor_ids.clone(),
            });
        }

        // Speed limit signs along motor corridors >= 30 m.
        if procedural_signs && len_m >= 30.0 && !motor_ids.is_empty() {
            let kmh_mode = !matches!(sign_style, SignStyleFamily::UsMutcd | SignStyleFamily::UkTsrgd);
            let value = if kmh_mode {
                (((sec.speed_limit_mps * 3.6) / 10.0).round() as u16 * 10).max(20)
            } else {
                (((sec.speed_limit_mps * 2.236936) / 5.0).round() as u16 * 5).max(15)
            };
            let dir_sgn = if c.oneway == crate::ingest::SourceOneway::Reverse { -1.0 } else { 1.0 };
            let (sp_pos, sp_yaw) = roadside_corridor_pose(tc, sec, 12.0_f64.min(len_m * 0.4), dir_sgn);
            signs.push(SignSpec {
                id: stable_id("sign-speed", &c.id.to_string()),
                kind: SignKind::SpeedLimit { value, kmh: kmh_mode },
                style: sign_style,
                mount: SignMountKind::NearSidePost,
                pos_3d: [sp_pos[0], 0.0, sp_pos[1]],
                face_yaw_rad: sp_yaw,
                bottom_height_m: sign_h.min_m,
                plate_width_m: stop_sz.single_lane_conventional_m * 0.8,
                plate_height_m: stop_sz.single_lane_conventional_m,
                level_id: c.level_id,
                corridor_id: c.id,
                junction_id: None,
                lane_ids: motor_ids.clone(),
            });
        }

        // Lane-drop signs (`SignKind::LaneEnds`) upstream of Drop2To1 tapers.
        if procedural_signs {
            for (ti, t) in sec.tapers.iter().enumerate() {
                if t.kind == TaperKind::Drop2To1 {
                    let s_sign = (t.s_start - 10.0).max(2.0).min(len_m * 0.8);
                    let (le_pos, le_yaw) = roadside_corridor_pose(tc, sec, s_sign, 1.0);
                    signs.push(SignSpec {
                        id: stable_id("sign-lane-ends", &format!("{}:{ti}", c.id)),
                        kind: SignKind::LaneEnds { dropping_side: side.sign_i8() },
                        style: sign_style,
                        mount: SignMountKind::NearSidePost,
                        pos_3d: [le_pos[0], 0.0, le_pos[1]],
                        face_yaw_rad: le_yaw,
                        bottom_height_m: sign_h.min_m,
                        plate_width_m: stop_sz.multi_lane_conventional_m,
                        plate_height_m: stop_sz.multi_lane_conventional_m,
                        level_id: c.level_id,
                        corridor_id: c.id,
                        junction_id: None,
                        lane_ids: motor_ids.clone(),
                    });
                }
            }
        }

        // Two-way left-turn lane regulatory sign (`SignKind::TwoWayLeftTurn`).
        if procedural_signs && sec.strips.iter().any(|s| s.kind == StripKind::TwoWayLeftTurn) && len_m >= 10.0 {
            let (tw_pos, tw_yaw) = roadside_corridor_pose(tc, sec, len_m * 0.35, 1.0);
            signs.push(SignSpec {
                id: stable_id("sign-twltl", &c.id.to_string()),
                kind: SignKind::TwoWayLeftTurn,
                style: sign_style,
                mount: SignMountKind::NearSidePost,
                pos_3d: [tw_pos[0], 0.0, tw_pos[1]],
                face_yaw_rad: tw_yaw,
                bottom_height_m: sign_h.min_m,
                plate_width_m: stop_sz.single_lane_conventional_m,
                plate_height_m: stop_sz.single_lane_conventional_m * 1.2,
                level_id: c.level_id,
                corridor_id: c.id,
                junction_id: None,
                lane_ids: motor_ids.clone(),
            });
        }

        // Cul-de-sac / NoOutlet signs (`SignKind::NoOutlet`).
        if procedural_signs
            && (c.cul_de_sac
                || c.noexit
                || net.clusters.get(c.end_cluster).is_some_and(|cl| cl.kind == JunctionKind::CulDeSac)
                || net.clusters.get(c.start_cluster).is_some_and(|cl| cl.kind == JunctionKind::CulDeSac))
            && len_m >= 5.0
        {
            let entry_at_start = net.clusters.get(c.end_cluster).is_some_and(|cl| cl.legs.len() == 1);
            let (s_no, dir_s) = if entry_at_start {
                (3.0_f64.min(len_m * 0.3), 1.0)
            } else {
                ((len_m - 3.0).max(len_m * 0.7), -1.0)
            };
            let (no_pos, no_yaw) = roadside_corridor_pose(tc, sec, s_no, dir_s);
            signs.push(SignSpec {
                id: stable_id("sign-nooutlet", &c.id.to_string()),
                kind: SignKind::NoOutlet,
                style: sign_style,
                mount: SignMountKind::NearSidePost,
                pos_3d: [no_pos[0], 0.0, no_pos[1]],
                face_yaw_rad: no_yaw,
                bottom_height_m: sign_h.min_m,
                plate_width_m: stop_sz.single_lane_conventional_m,
                plate_height_m: stop_sz.single_lane_conventional_m,
                level_id: c.level_id,
                corridor_id: c.id,
                junction_id: None,
                lane_ids: motor_ids.clone(),
            });
        }

        // Overhead vertical clearance signs for tunnels and explicit `maxheight_m` bridges.
        if procedural_signs
            && (c.maxheight_m.is_some()
                || matches!(c.level_kind, LevelKind::TunnelBore | LevelKind::CutAndCover))
        {
            let h_m = c.maxheight_m.unwrap_or(headroom_loc);
            let (pt0, tan0) = sample_polyline(&tc.centerline, &cum, 1.0_f64.min(len_m * 0.25));
            signs.push(SignSpec {
                id: stable_id("sign-clearance", &c.id.to_string()),
                kind: SignKind::ClearanceMaxHeight { height_m: h_m },
                style: sign_style,
                mount: SignMountKind::OverheadGantry,
                pos_3d: [pt0[0], h_m, pt0[1]],
                face_yaw_rad: (-tan0[0]).atan2(-tan0[1]),
                bottom_height_m: sign_h.overhead_min_m.min(h_m),
                plate_width_m: stop_sz.expressway_m,
                plate_height_m: stop_sz.expressway_m * 0.6,
                level_id: c.level_id,
                corridor_id: c.id,
                junction_id: None,
                lane_ids: motor_ids.clone(),
            });
        }

        // Freeway entrance ramp meters (`c.ramp_meter == true`): RampMeterSpec + ApproachControl::RampMeter
        // + SignalHeadKind::RampMeter2 + SignKind::FreewayEntrance!
        if c.ramp_meter && !c_lis.is_empty() && len_m >= 6.0 {
            let motor_lis: Vec<usize> = c_lis
                .iter()
                .copied()
                .filter(|&li| lanes[li].kind.is_drivable_motor_lane())
                .collect();
            if !motor_lis.is_empty() {
                let meter_id = stable_id("ramp-meter", &c.id.to_string());
                let stop_s = (len_m * 0.55).clamp(4.0, (len_m - 2.0).max(4.0));
                let (m_pt, _m_tan) = sample_polyline(&tc.centerline, &cum, stop_s);
                let hov_bypass_lane_id = if motor_lis.len() >= 2 {
                    Some(lanes[*motor_lis.last().unwrap()].id)
                } else {
                    None
                };
                let metered_lis: Vec<usize> = if motor_lis.len() >= 2 {
                    motor_lis[..motor_lis.len() - 1].to_vec()
                } else {
                    motor_lis.clone()
                };
                let metered_ids: Vec<u64> = metered_lis.iter().map(|&li| lanes[li].id).collect();
                for &li in &metered_lis {
                    lanes[li].approach_control = ApproachControl::RampMeter {
                        meter_id,
                        stop_offset_m: meter_def.stop_line_setback_from_signal_m,
                    };
                }
                ramp_meters.push(RampMeterSpec {
                    id: meter_id,
                    corridor_id: c.id,
                    lane_ids: metered_ids.clone(),
                    stop_s,
                    stop_pos_3d: [m_pt[0], 0.0, m_pt[1]],
                    green_s: meter_def.green_s,
                    red_s: meter_def.red_min_s,
                    cars_per_green: meter_def.cars_per_green,
                    hov_bypass_lane_id,
                });
                let (pole_pos, face_yaw) = roadside_corridor_pose(tc, sec, stop_s + meter_def.stop_line_setback_from_signal_m, 1.0);
                signal_heads.push(SignalHeadSpec {
                    id: stable_id("sighead-meter", &c.id.to_string()),
                    junction_id: meter_id,
                    kind: SignalHeadKind::RampMeter2,
                    placement: SignalPlacementStyle::NearSidePole,
                    pole_pos_3d: [pole_pos[0], 0.0, pole_pos[1]],
                    head_pos_3d: [pole_pos[0], sig_side.min_above_sidewalk_m, pole_pos[1]],
                    face_yaw_rad: face_yaw,
                    arm_length_m: 0.0,
                    lens_order: [0, 1, 2],
                    lane_ids: metered_ids.clone(),
                    phase_ids: vec![0],
                    level_id: c.level_id,
                });
                if procedural_signs {
                    let (fe_pos, fe_yaw) = roadside_corridor_pose(tc, sec, 4.0_f64.min(len_m * 0.25), 1.0);
                    signs.push(SignSpec {
                        id: stable_id("sign-fwy-ent", &c.id.to_string()),
                        kind: SignKind::FreewayEntrance,
                        style: sign_style,
                        mount: SignMountKind::NearSidePost,
                        pos_3d: [fe_pos[0], 0.0, fe_pos[1]],
                        face_yaw_rad: fe_yaw,
                        bottom_height_m: sign_h.min_m,
                        plate_width_m: stop_sz.expressway_m,
                        plate_height_m: stop_sz.expressway_m * 0.75,
                        level_id: c.level_id,
                        corridor_id: c.id,
                        junction_id: None,
                        lane_ids: metered_ids,
                    });
                }
            }
        }
    }

    // Highway-rail / light-rail level crossings (`source.rail_crossings`):
    // RailCrossingControl + ApproachControl::RailGate + 15 ft RailStopBar + RailCrossbuckRxr + KeepClearBox + SignKind::RailCrossbuck!
    for rc in &source.rail_crossings {
        let rc_id = stable_id("rail-crossing", &rc.id);
        let setback = rail_setback.min_from_nearest_rail_m;
        let mut controlled_lane_ids = Vec::new();
        let mut rail_corridor_id = 0u64;
        let mut nearest_jid = 0u64;
        let mut best_jd = f64::INFINITY;
        for j in &jlayout.junctions {
            if j.level_id == 0 {
                let d = dist(j.center, rc.pos);
                if d < best_jd {
                    best_jd = d;
                    nearest_jid = j.cluster_id;
                }
            }
        }
        let mut road_dirs: Vec<(u64, P2, f64)> = Vec::new();
        for (ci, (tc, (c, sec))) in jlayout
            .trimmed_corridors
            .iter()
            .zip(net.corridors.iter().zip(sections.iter()))
            .enumerate()
        {
            if tc.level_id != 0 || tc.centerline.len() < 2 {
                continue;
            }
            if c.railway.is_some() || rc.rail_way_id.as_ref().is_some_and(|rw| c.source_way_ids.contains(rw)) {
                if let Some((_, _, d, _)) = project_point_to_polyline(rc.pos, &tc.centerline) {
                    if d <= 20.0 {
                        rail_corridor_id = c.id;
                    }
                }
                continue;
            }
            let Some((s_proj, _, d, q_pt)) = project_point_to_polyline(rc.pos, &tc.centerline) else {
                continue;
            };
            if d > sec.max_carriage_half() + 8.0 {
                continue;
            }
            let cum = arc_lengths(&tc.centerline);
            let (_, tan) = sample_polyline(&tc.centerline, &cum, s_proj);
            let c_lis = corridor_lanes.get(&ci).cloned().unwrap_or_default();
            for &li in &c_lis {
                if !lanes[li].kind.is_drivable_motor_lane() {
                    continue;
                }
                controlled_lane_ids.push(lanes[li].id);
                if matches!(lanes[li].approach_control, ApproachControl::Uncontrolled) {
                    lanes[li].approach_control = ApproachControl::RailGate {
                        crossing_id: rc_id,
                        stop_offset_m: setback,
                    };
                }
                let arr_dir = scale(tan, lanes[li].direction as f64);
                let stop_c = sub(q_pt, scale(arr_dir, setback));
                let lat_n = right_normal(arr_dir);
                let hw_l = lanes[li].width_m * 0.45;
                // 15 ft RailStopBar upstream of nearest rail.
                markings.push(MarkingSpec {
                    id: stable_id("mark-rail-stop", &format!("{}:{}", rc_id, lanes[li].id)),
                    kind: MarkingKind::RailStopBar,
                    color_rgb: white_rgb,
                    width_m: stop_bar_w,
                    dashed: false,
                    points: vec![sub(stop_c, scale(lat_n, hw_l)), add(stop_c, scale(lat_n, hw_l))],
                    level_id: 0,
                });
                // RXR crossbuck pavement marking upstream of the rail stop bar.
                let rxr_c = sub(stop_c, scale(arr_dir, 4.0));
                markings.push(MarkingSpec {
                    id: stable_id("mark-rail-rxr1", &format!("{}:{}", rc_id, lanes[li].id)),
                    kind: MarkingKind::RailCrossbuckRxr,
                    color_rgb: white_rgb,
                    width_m: line_w_max,
                    dashed: false,
                    points: vec![
                        add(sub(rxr_c, scale(arr_dir, 1.5)), scale(lat_n, -hw_l * 0.7)),
                        add(add(rxr_c, scale(arr_dir, 1.5)), scale(lat_n, hw_l * 0.7)),
                    ],
                    level_id: 0,
                });
                markings.push(MarkingSpec {
                    id: stable_id("mark-rail-rxr2", &format!("{}:{}", rc_id, lanes[li].id)),
                    kind: MarkingKind::RailCrossbuckRxr,
                    color_rgb: white_rgb,
                    width_m: line_w_max,
                    dashed: false,
                    points: vec![
                        add(sub(rxr_c, scale(arr_dir, 1.5)), scale(lat_n, hw_l * 0.7)),
                        add(add(rxr_c, scale(arr_dir, 1.5)), scale(lat_n, -hw_l * 0.7)),
                    ],
                    level_id: 0,
                });
            }
            road_dirs.push((c.id, tan, sec.max_carriage_half()));
        }
        let dir0 = road_dirs.first().map(|r| r.1).unwrap_or([1.0, 0.0]);
        let half0 = road_dirs.first().map(|r| r.2).unwrap_or(lane_w_urban);
        let perp0 = right_normal(dir0);
        let track_poly = rect_along(
            sub(rc.pos, scale(perp0, half0 + 1.5)),
            add(rc.pos, scale(perp0, half0 + 1.5)),
            1.6,
        );
        let mut gate_posts_3d = Vec::new();
        for sgn in [-1.0f64, 1.0] {
            let gp = add(
                sub(rc.pos, scale(dir0, sgn * (setback - rail_setback.upstream_from_gate_m).max(2.0))),
                scale(perp0, sgn * side.sign() * (half0 + sign_lat.typical_from_curb_face_m)),
            );
            gate_posts_3d.push([gp[0], 0.0, gp[1]]);
            if procedural_signs {
                let arr = scale(dir0, sgn);
                signs.push(SignSpec {
                    id: stable_id("sign-rxr", &format!("{}:{sgn}", rc_id)),
                    kind: SignKind::RailCrossbuck,
                    style: sign_style,
                    mount: SignMountKind::NearSidePost,
                    pos_3d: [gp[0], 0.0, gp[1]],
                    face_yaw_rad: (-arr[0]).atan2(-arr[1]),
                    bottom_height_m: sign_h.min_m,
                    plate_width_m: stop_sz.multi_lane_conventional_m,
                    plate_height_m: stop_sz.multi_lane_conventional_m,
                    level_id: 0,
                    corridor_id: road_dirs.first().map(|r| r.0).unwrap_or(0),
                    junction_id: (best_jd <= 25.0).then_some(nearest_jid),
                    lane_ids: controlled_lane_ids.clone(),
                });
            }
        }
        // Keep-Clear yellow box across the rail crossing!
        let kcb_id = stable_id("kcb-rail", &rc.id);
        let kcb_poly = rect_along(
            sub(rc.pos, scale(dir0, setback * 0.6)),
            add(rc.pos, scale(dir0, setback * 0.6)),
            half0.max(2.5),
        );
        if kcb_poly.len() >= 4 {
            markings.push(MarkingSpec {
                id: stable_id("mark-kcb-box", &rc.id),
                kind: MarkingKind::KeepClearYellowBox,
                color_rgb: yellow_rgb,
                width_m: line_w_max,
                dashed: false,
                points: vec![kcb_poly[0], kcb_poly[1], kcb_poly[2], kcb_poly[3], kcb_poly[0]],
                level_id: 0,
            });
            markings.push(MarkingSpec {
                id: stable_id("mark-kcb-x1", &rc.id),
                kind: MarkingKind::KeepClearYellowBox,
                color_rgb: yellow_rgb,
                width_m: line_w_min,
                dashed: false,
                points: vec![kcb_poly[0], kcb_poly[2]],
                level_id: 0,
            });
            markings.push(MarkingSpec {
                id: stable_id("mark-kcb-x2", &rc.id),
                kind: MarkingKind::KeepClearYellowBox,
                color_rgb: yellow_rgb,
                width_m: line_w_min,
                dashed: false,
                points: vec![kcb_poly[1], kcb_poly[3]],
                level_id: 0,
            });
        }
        keep_clear_boxes.push(KeepClearBox {
            id: kcb_id,
            junction_id: (best_jd <= 25.0).then_some(nearest_jid),
            level_id: 0,
            polygon_2d: kcb_poly,
            lane_ids: controlled_lane_ids.clone(),
            exit_clearance_m: par_len,
        });
        rail_crossings.push(RailCrossingControl {
            id: rc_id,
            junction_id: nearest_jid,
            rail_corridor_id,
            center_xz: rc.pos,
            stop_line_setback_m: setback,
            controlled_lane_ids,
            gate_posts_3d,
            track_polygon_2d: track_poly,
            cycle_s: 120.0,
            active_s: 25.0,
            warning_s: 6.0,
        });
    }

    // Garage portal MAX HT clearance signs + `QueueLoopSpec`s (`GarageEntryExit`),
    // and Commercial Drive-Through `QueueLoopSpec`s (`DriveThrough`).
    let host_lane_for_corridor = |ci_opt: Option<usize>| -> u64 {
        ci_opt
            .and_then(|ci| corridor_lanes.get(&ci))
            .and_then(|v| v.iter().find(|&&li| lanes[li].kind.is_drivable_motor_lane()))
            .map(|&li| lanes[li].id)
            .unwrap_or(0)
    };
    for gp in &access.garage_portals {
        let host_lid = host_lane_for_corridor(gp.corridor_idx);
        let mut loop_3d: Vec<[f64; 3]> = gp.entry_lane_points.iter().map(|p| [p[0], 0.0, p[1]]).collect();
        loop_3d.extend(gp.exit_lane_points.iter().map(|p| [p[0], 0.0, p[1]]));
        queue_loops.push(QueueLoopSpec {
            id: stable_id("qloop-garage", &gp.source_id),
            kind: QueueLoopKind::GarageEntryExit,
            entry_lane_id: host_lid,
            exit_lane_id: host_lid,
            loop_points_3d: loop_3d,
            service_stops_s: vec![(3.0, 5.0)],
            bypass_lane_id: None,
            max_height_m: Some(gp.max_height_m),
        });
        if procedural_signs {
            signs.push(SignSpec {
                id: stable_id("sign-garage-maxht", &gp.source_id),
                kind: SignKind::ClearanceMaxHeight {
                    height_m: gp.max_height_m,
                },
                style: sign_style,
                mount: SignMountKind::OverheadGantry,
                pos_3d: [gp.portal_center[0], gp.max_height_m, gp.portal_center[1]],
                face_yaw_rad: (-gp.inward_dir[0]).atan2(-gp.inward_dir[1]),
                bottom_height_m: gp.max_height_m,
                plate_width_m: gp.width_m.min(3.0),
                plate_height_m: 0.45,
                level_id: 0,
                corridor_id: gp.corridor_idx.map(|ci| net.corridors[ci].id).unwrap_or(0),
                junction_id: None,
                lane_ids: if host_lid != 0 { vec![host_lid] } else { Vec::new() },
            });
        }
    }
    for dt in &access.drive_throughs {
        let host_lid = host_lane_for_corridor(dt.corridor_idx);
        let loop_3d: Vec<[f64; 3]> = dt
            .stacking_loop_points
            .iter()
            .map(|p| [p[0], 0.0, p[1]])
            .collect();
        queue_loops.push(QueueLoopSpec {
            id: stable_id("qloop-dt", &dt.source_id),
            kind: QueueLoopKind::DriveThrough,
            entry_lane_id: host_lid,
            exit_lane_id: host_lid,
            loop_points_3d: loop_3d,
            service_stops_s: vec![(dt.menu_zone.1, 15.0), (dt.pickup_zone.1, 20.0)],
            bypass_lane_id: (!dt.bypass_lane_points.is_empty()).then_some(stable_id("dt-bypass", &dt.source_id)),
            max_height_m: dt.max_height_m,
        });
    }

    // 5. Build legacy-compatible `eo_data::sim_source::TrafficPlan` adapter!
    let mut tp_sections = Vec::with_capacity(jlayout.trimmed_corridors.len());
    for (tc, (c, sec)) in jlayout
        .trimmed_corridors
        .iter()
        .zip(net.corridors.iter().zip(sections.iter()))
    {
        if c.is_pedestrian_only() || tc.centerline.len() < 2 {
            continue;
        }
        let tl: Vec<TrafficLane> = sec
            .strips
            .iter()
            .filter(|s| s.kind.is_drivable_motor_lane())
            .map(|s| TrafficLane {
                direction: s.direction,
                lateral: -s.center_u(), // eo-data TrafficLane uses (dz, -dx) = left_normal!
                width: s.width(),
            })
            .collect();
        let surface: Vec<[f64; 3]> = tc.centerline.iter().map(|p| [p[0], 0.0, p[1]]).collect();
        let spans = if surface.len() >= 2 { vec![[0, surface.len() - 1]] } else { vec![] };
        tp_sections.push(TrafficSection {
            way: c.source_way_ids.first().cloned().unwrap_or_else(|| c.id.to_string()),
            points: tc.centerline.clone(),
            half: sec.max_carriage_half(),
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
        crossbikes,
        plazas: blocks.plazas.iter().map(|p| p.polygon.clone()).collect(),
        stairways: jlayout
            .trimmed_corridors
            .iter()
            .zip(&net.corridors)
            .filter(|(_, c)| c.stairway)
            .map(|(tc, _)| tc.carriageway_polygon.clone())
            .collect(),
    };

    // Final strict marking-containment filter: clip every carriageway marking strictly to the
    // solved same-level carriageway + junction polygons (with 2 cm inward margin) and clear of
    // ground sidewalks/blocks so ZERO markings ever escape onto sidewalks or outside roads!
    let mut road_polys_by_level: HashMap<i8, Vec<(Vec<P2>, (P2, P2))>> = HashMap::new();
    for tc in &jlayout.trimmed_corridors {
        for poly in tc.all_carriageway_polygons() {
            let bb = crate::geom2d::bbox(poly);
            road_polys_by_level
                .entry(tc.level_id)
                .or_default()
                .push((poly.clone(), bb));
        }
    }
    for j in &jlayout.junctions {
        if j.polygon.len() >= 3 {
            let bb = crate::geom2d::bbox(&j.polygon);
            road_polys_by_level
                .entry(j.level_id)
                .or_default()
                .push((j.polygon.clone(), bb));
        }
    }
    let mut clipped_markings: Vec<MarkingSpec> = Vec::with_capacity(markings.len());
    for m in markings {
        if matches!(
            m.kind,
            MarkingKind::RedCurbPaint | MarkingKind::YellowLoadingCurb | MarkingKind::BlueAccessibleCurb
        ) || m.points.len() < 2
        {
            clipped_markings.push(m);
            continue;
        }
        let Some(level_polys) = road_polys_by_level.get(&m.level_id) else {
            continue;
        };
        let mbb = crate::geom2d::bbox(&m.points);
        let local_polys: Vec<&[P2]> = level_polys
            .iter()
            .filter(|(_, bb)| crate::geom2d::bboxes_overlap(mbb, *bb, 0.25))
            .map(|(p, _)| p.as_slice())
            .collect();
        let mut search_polys: Vec<&[P2]> = local_polys;
        if m.kind == MarkingKind::ParkingStallTick && m.level_id == 0 {
            for lot in &access.parking_lots {
                if lot.polygon.len() >= 3
                    && crate::geom2d::bboxes_overlap(mbb, crate::geom2d::bbox(&lot.polygon), 0.25)
                {
                    search_polys.push(&lot.polygon);
                }
            }
        }
        if search_polys.is_empty() {
            continue;
        }
        let margin = if m.kind == MarkingKind::ParkingStallTick {
            0.0
        } else {
            (m.width_m * 0.5).max(0.02)
        };
        let sub_polylines = crate::geom2d::clip_polyline_to_polygons(&m.points, &search_polys, margin);
        for (si, pts) in sub_polylines.into_iter().enumerate() {
            if pts.len() < 2 || crate::geom2d::polyline_length(&pts) < 0.10 {
                continue;
            }
            let id = if si == 0 {
                m.id
            } else {
                stable_id("mark-clip", &format!("{}:{si}", m.id))
            };
            clipped_markings.push(MarkingSpec {
                id,
                kind: m.kind,
                color_rgb: m.color_rgb,
                width_m: m.width_m,
                dashed: m.dashed,
                points: pts,
                level_id: m.level_id,
            });
        }
    }
    let markings = clipped_markings;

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
            rail_crossings,
            keep_clear_boxes,
            ramp_meters,
            queue_loops,
        },
        parking_map: ParkingMap { bays: parking_bays, no_park_masks },
        pedestrian_graph: ped_graph,
        signal_plans,
        signs,
        signal_heads,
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

/// Populate solved S8 3D heights onto S7 signs, signal heads, ramp meters, rail crossing gates,
/// queue loops, and cross-level `TurnArc`s (interpolating seamlessly between `from_lane` and `to_lane`).
pub fn apply_contract_heights(
    net: &CleanedNetwork,
    sections: &[CorridorSection],
    jlayout: &JunctionLayout,
    heights: &HeightSolution,
    terrain: &dyn ElevationSampler,
    contract: &mut StreetContract,
) {
    let mut cid_to_idx: HashMap<u64, usize> = HashMap::with_capacity(net.corridors.len());
    for (ci, c) in net.corridors.iter().enumerate() {
        cid_to_idx.insert(c.id, ci);
    }
    let mut lane_endpoints: HashMap<u64, (i8, f64, f64)> = HashMap::with_capacity(contract.traffic_graph.lanes.len());
    for l in &contract.traffic_graph.lanes {
        let y0 = l.centerline_3d.first().map(|p| p[1]).unwrap_or(0.0);
        let y1 = l.centerline_3d.last().map(|p| p[1]).unwrap_or(0.0);
        lane_endpoints.insert(l.id, (l.level_id, y0, y1));
    }

    let sample_surface_y = |level_id: i8, corridor_id: u64, xz: P2| -> f64 {
        if level_id == 0 {
            return terrain.sample_street_datum(xz[0], xz[1]) + heights.road_lift_m;
        }
        if let Some(&ci) = cid_to_idx.get(&corridor_id) {
            let tc = &jlayout.trimmed_corridors[ci];
            if let Some((s, _, _, _)) = project_point_to_polyline(xz, &tc.centerline) {
                return heights.profiles[ci].datum_at_s(s);
            }
            return heights.profiles[ci].datum_at_s(0.0);
        }
        let _ = sections;
        terrain.sample_street_datum(xz[0], xz[1]) + heights.road_lift_m
    };

    // Smoothly weld cross-level `TurnArc` heights from `from_lane` end to `to_lane` start.
    for arc in &mut contract.traffic_graph.turn_arcs {
        if let (Some(&(l_a, _, y_end_a)), Some(&(l_b, y_start_b, _))) = (
            lane_endpoints.get(&arc.from_lane_id),
            lane_endpoints.get(&arc.to_lane_id),
        ) {
            if l_a != l_b && arc.points_3d.len() >= 2 {
                let n = arc.points_3d.len() - 1;
                for (i, pt) in arc.points_3d.iter_mut().enumerate() {
                    let t = i as f64 / n as f64;
                    pt[1] = y_end_a + (y_start_b - y_end_a) * t;
                }
            }
        }
    }

    for sign in &mut contract.signs {
        let base_y = sample_surface_y(sign.level_id, sign.corridor_id, [sign.pos_3d[0], sign.pos_3d[2]]);
        let curb_bump = if sign.level_id == 0 && !matches!(sign.mount, SignMountKind::OverheadGantry | SignMountKind::MastArmMounted) {
            heights.curb_height_m
        } else {
            0.0
        };
        sign.pos_3d[1] = base_y + curb_bump + sign.bottom_height_m;
    }

    for head in &mut contract.signal_heads {
        let base_y = if head.level_id == 0 {
            terrain.sample_street_datum(head.pole_pos_3d[0], head.pole_pos_3d[2]) + heights.road_lift_m + heights.curb_height_m
        } else {
            sample_surface_y(head.level_id, 0, [head.pole_pos_3d[0], head.pole_pos_3d[2]])
        };
        let mount_h = head.head_pos_3d[1].max(0.0);
        head.pole_pos_3d[1] = base_y;
        head.head_pos_3d[1] = base_y + mount_h;
    }

    for meter in &mut contract.traffic_graph.ramp_meters {
        let level_id = cid_to_idx
            .get(&meter.corridor_id)
            .map(|&ci| net.corridors[ci].level_id)
            .unwrap_or(0);
        meter.stop_pos_3d[1] = sample_surface_y(level_id, meter.corridor_id, [meter.stop_pos_3d[0], meter.stop_pos_3d[2]]);
    }

    for rc in &mut contract.traffic_graph.rail_crossings {
        for gp in &mut rc.gate_posts_3d {
            gp[1] = terrain.sample_street_datum(gp[0], gp[2]) + heights.road_lift_m + heights.curb_height_m;
        }
    }

    for ql in &mut contract.traffic_graph.queue_loops {
        for pt in &mut ql.loop_points_3d {
            pt[1] = terrain.sample_street_datum(pt[0], pt[2]) + heights.road_lift_m;
        }
    }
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
