//! Comprehensive integration tests proving global `StreetContract` traffic-law
//! enforcement across BOTH `DrivingSide::Right` (RHT) and `DrivingSide::Left` (LHT):
//! - Shared `eo_data::street_contract` re-exports & lossless JSON round-trip
//! - `StreetContract::merge_from` full-field preservation & deduplication
//! - STOP & All-Way STOP full stop, FIFO arrival order, and mirrored tie-break
//! - YIELD / GIVE WAY (roll-through when clear, yield to priority traffic)
//! - Roundabout `YieldToRing` circulating priority (CCW RHT & CW LHT)
//! - Regional per-approach `turn_on_red` (`true` vs `false`, `protected_arrow_only`, `TurnArc::legal`)
//! - Crosswalk (`yields_to_crosswalks`) and protected-intersection crossbike (`yields_to_crossbikes`) yielding
//! - Turbo roundabout `no_lane_change_zones` and TWLTL (`LaneRole::TwoWayLeftTurn`) no-through
//! - `RailGate` 15 ft (4.572 m) hold + clear release, `KeepClearBox` exit-clearance hold,
//!   and `RampMeter` 1-car-per-green release.

use std::any::TypeId;

use eo_data::standards::SignalPlacementStyle;
use eo_sim::consts::{FIXED_STEP_S, PERSON_CELL_M, STALL_SPEED_MS};
use eo_sim::contract::*;
use eo_sim::geom::{self, LaneRole, Movement};
use eo_sim::grid::Grid;
use eo_sim::network::{ControlKind, Network, RailGatePhase};
use eo_sim::output::{KIND_BICYCLE, KIND_SEDAN};
use eo_sim::rng::Mulberry32;
use eo_sim::signals::RED;
use eo_sim::standards::{SignalTiming, Standards, StreetDims};
use eo_sim::vehicles::{Fleet, StepCtx};

fn sim_standards() -> (SignalTiming, StreetDims) {
    let paths = eo_data::DataPaths::discover().expect("discover repo data paths");
    let standards = Standards::load(&paths).expect("load CA standards");
    (
        SignalTiming::from_standards(&standards).expect("signal timing"),
        StreetDims::from_standards(&standards).expect("street dims"),
    )
}

fn std_env() -> VehicleEnvelope {
    VehicleEnvelope {
        max_length_m: 13.0,
        max_width_m: 2.6,
        max_height_m: 4.2,
        min_turn_radius_m: 12.0,
    }
}

fn bike_env() -> VehicleEnvelope {
    VehicleEnvelope {
        max_length_m: 2.4,
        max_width_m: 1.5,
        max_height_m: 2.5,
        min_turn_radius_m: 3.0,
    }
}

fn mk_lane(
    id: u64,
    corridor_id: u64,
    pts: Vec<[f64; 3]>,
    width_m: f64,
    speed_limit_mps: f64,
) -> DrivableLane {
    DrivableLane {
        id,
        corridor_id,
        way_id: format!("way-{corridor_id}"),
        level_id: 0,
        kind: StripKind::Travel,
        role: ContractLaneRole::AllMovements,
        direction: 1,
        centerline_3d: pts,
        width_m,
        speed_limit_mps,
        envelope: std_env(),
        left_change_legal: false,
        right_change_legal: false,
        approach_control: ApproachControl::Uncontrolled,
        in_roundabout: false,
        roundabout_id: None,
        no_lane_change_zones: vec![],
    }
}

fn mk_arc(
    id: u64,
    junction_id: u64,
    from_lane_id: u64,
    to_lane_id: u64,
    movement: TurnMovement,
    pts: Vec<[f64; 3]>,
) -> TurnArc {
    TurnArc {
        id,
        junction_id,
        from_lane_id,
        to_lane_id,
        movement,
        points_3d: pts,
        envelope: std_env(),
        yields_to_crosswalks: vec![],
        yields_to_crossbikes: vec![],
        protected_arrow_only: false,
        legal: true,
    }
}

fn spawn_sedan(fleet: &mut Fleet, net: &Network, lane: u32, arc: f64, speed: f64, seed: u32) -> usize {
    let idx = fleet
        .spawn_kind(net, lane, arc, speed, KIND_SEDAN, seed)
        .expect("spawn sedan");
    fleet.cars[idx].len = 4.5;
    fleet.cars[idx].wid = 1.9;
    fleet.cars[idx].pace = 1.0;
    fleet.cars[idx].max_speed = net.lanes[lane as usize].max_speed;
    fleet.write_pose(net, idx);
    idx
}

#[test]
fn shared_wire_types_reexported_identically_and_json_round_trip() {
    // All 16 wire types from `eo_data::street_contract` are re-exported with zero duplicate definitions.
    assert_eq!(TypeId::of::<BikeSeparationKind>(), TypeId::of::<eo_data::street_contract::BikeSeparationKind>());
    assert_eq!(TypeId::of::<BikeStripOrderPolicy>(), TypeId::of::<eo_data::street_contract::BikeStripOrderPolicy>());
    assert_eq!(TypeId::of::<RoundaboutKind>(), TypeId::of::<eo_data::street_contract::RoundaboutKind>());
    assert_eq!(TypeId::of::<SignStyleFamily>(), TypeId::of::<eo_data::street_contract::SignStyleFamily>());
    assert_eq!(TypeId::of::<ApproachControl>(), TypeId::of::<eo_data::street_contract::ApproachControl>());
    assert_eq!(TypeId::of::<SignKind>(), TypeId::of::<eo_data::street_contract::SignKind>());
    assert_eq!(TypeId::of::<SignMountKind>(), TypeId::of::<eo_data::street_contract::SignMountKind>());
    assert_eq!(TypeId::of::<SignSpec>(), TypeId::of::<eo_data::street_contract::SignSpec>());
    assert_eq!(TypeId::of::<SignalHeadKind>(), TypeId::of::<eo_data::street_contract::SignalHeadKind>());
    assert_eq!(TypeId::of::<SignalHeadSpec>(), TypeId::of::<eo_data::street_contract::SignalHeadSpec>());
    assert_eq!(TypeId::of::<RailCrossingControl>(), TypeId::of::<eo_data::street_contract::RailCrossingControl>());
    assert_eq!(TypeId::of::<KeepClearBox>(), TypeId::of::<eo_data::street_contract::KeepClearBox>());
    assert_eq!(TypeId::of::<RampMeterSpec>(), TypeId::of::<eo_data::street_contract::RampMeterSpec>());
    assert_eq!(TypeId::of::<QueueLoopKind>(), TypeId::of::<eo_data::street_contract::QueueLoopKind>());
    assert_eq!(TypeId::of::<QueueLoopSpec>(), TypeId::of::<eo_data::street_contract::QueueLoopSpec>());
    assert_eq!(TypeId::of::<CrossbikeBand>(), TypeId::of::<eo_data::street_contract::CrossbikeBand>());

    let mut lane = mk_lane(1, 10, vec![[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]], 3.6, 11.0);
    lane.kind = StripKind::TwoWayLeftTurn;
    lane.role = ContractLaneRole::TwoWayLeftTurn;
    lane.approach_control = ApproachControl::YieldToRing {
        roundabout_id: 99,
        stop_offset_m: 1.8,
    };
    lane.in_roundabout = true;
    lane.roundabout_id = Some(99);
    lane.no_lane_change_zones = vec![[10.0, 50.0]];

    let mut accel_lane = mk_lane(2, 11, vec![[0.0, 0.0, 4.0], [80.0, 0.0, 4.0]], 3.6, 18.0);
    accel_lane.kind = StripKind::AccelerationLane;
    accel_lane.role = ContractLaneRole::AccelerationMerge;

    let mut tram_lane = mk_lane(3, 12, vec![[0.0, 0.0, -4.0], [80.0, 0.0, -4.0]], 3.2, 12.0);
    tram_lane.kind = StripKind::Tramway;
    tram_lane.role = ContractLaneRole::TramOnly;

    let mut arc = mk_arc(20, 5, 1, 2, TurnMovement::Left, vec![[60.0, 0.0, 0.0], [66.0, 0.0, -6.0]]);
    arc.yields_to_crosswalks = vec![301];
    arc.yields_to_crossbikes = vec![401];
    arc.protected_arrow_only = true;
    arc.legal = false;

    let contract = StreetContract {
        driving_side: DrivingSide::Left,
        rulebook_id: "jp-tokyo".into(),
        traffic_graph: TrafficGraph {
            lanes: vec![lane, accel_lane, tram_lane],
            turn_arcs: vec![arc],
            tapers: vec![
                TaperTransition {
                    from_lane_id: 1,
                    to_lane_ids: vec![1],
                    kind: TaperKind::WidthChange,
                    start_s: 5.0,
                    length_m: 12.0,
                    merge_priority: MergePriority::ZipperAlternate,
                },
                TaperTransition {
                    from_lane_id: 2,
                    to_lane_ids: vec![1],
                    kind: TaperKind::ParallelAccelLane,
                    start_s: 20.0,
                    length_m: 40.0,
                    merge_priority: MergePriority::RightYields,
                },
                TaperTransition {
                    from_lane_id: 1,
                    to_lane_ids: vec![2],
                    kind: TaperKind::DecelLane,
                    start_s: 15.0,
                    length_m: 25.0,
                    merge_priority: MergePriority::LeftYields,
                },
            ],
            merges: vec![],
            conflicts: vec![],
            emergency_corridor: EmergencyCorridorRule::CenterRettungsgasse,
            emergency_shoulders: vec![],
            rail_crossings: vec![RailCrossingControl {
                id: 501,
                junction_id: 5,
                rail_corridor_id: 88,
                center_xz: [60.0, 0.0],
                stop_line_setback_m: 4.572,
                controlled_lane_ids: vec![1],
                gate_posts_3d: vec![[55.0, 0.0, 3.0]],
                track_polygon_2d: vec![[58.0, -4.0], [62.0, -4.0], [62.0, 4.0], [58.0, 4.0]],
                cycle_s: 90.0,
                active_s: 20.0,
                warning_s: 5.0,
            }],
            keep_clear_boxes: vec![KeepClearBox {
                id: 601,
                junction_id: Some(5),
                level_id: 0,
                polygon_2d: vec![[56.0, -4.0], [64.0, -4.0], [64.0, 4.0], [56.0, 4.0]],
                lane_ids: vec![1],
                exit_clearance_m: 6.5,
            }],
            ramp_meters: vec![RampMeterSpec {
                id: 701,
                corridor_id: 11,
                lane_ids: vec![2],
                stop_s: 40.0,
                stop_pos_3d: [40.0, 0.0, 4.0],
                green_s: 2.0,
                red_s: 4.0,
                cars_per_green: 1,
                hov_bypass_lane_id: None,
            }],
            queue_loops: vec![QueueLoopSpec {
                id: 801,
                kind: QueueLoopKind::DriveThrough,
                entry_lane_id: 1,
                exit_lane_id: 2,
                loop_points_3d: vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 8.0]],
                service_stops_s: vec![(8.0, 10.0)],
                bypass_lane_id: None,
                max_height_m: Some(2.75),
            }],
        },
        parking_map: ParkingMap {
            bays: vec![ParkingBay {
                id: 901,
                corridor_id: 10,
                level_id: 0,
                kind: ParkingBayKind::AccessibleStall,
                origin_3d: [20.0, 0.0, 6.0],
                heading_rad: 0.0,
                length_m: 5.5,
                width_m: 2.75,
                curb_side: -1,
                envelope: std_env(),
                adjacent_lane_id: 1,
                entry_s: 15.0,
                exit_s: 25.0,
                back_in: true,
            }],
            no_park_masks: vec![],
        },
        pedestrian_graph: PedestrianGraph {
            throughway_loops: vec![vec![[0.0, 8.0], [60.0, 8.0], [60.0, 11.0], [0.0, 11.0]]],
            curb_ramps: vec![],
            crosswalks: vec![],
            crossbikes: vec![CrossbikeBand {
                id: 401,
                cluster_id: 5,
                corridor_idx: 0,
                level_id: 0,
                center_line: [[62.0, -4.0], [62.0, 4.0]],
                width_m: 2.0,
                polygon_2d: vec![[61.0, -4.0], [63.0, -4.0], [63.0, 4.0], [61.0, 4.0]],
                signalized: true,
            }],
            plazas: vec![],
            stairways: vec![],
        },
        signal_plans: vec![],
        signs: vec![SignSpec {
            id: 1001,
            kind: SignKind::NoTurnOnRed,
            style: SignStyleFamily::JapanMlit,
            mount: SignMountKind::NearSidePost,
            pos_3d: [56.0, 0.0, -4.0],
            face_yaw_rad: 1.5,
            bottom_height_m: 2.1,
            plate_width_m: 0.75,
            plate_height_m: 0.9,
            level_id: 0,
            corridor_id: 10,
            junction_id: Some(5),
            lane_ids: vec![1],
        }],
        signal_heads: vec![SignalHeadSpec {
            id: 1101,
            junction_id: 5,
            kind: SignalHeadKind::VehicleHorizontal3,
            placement: SignalPlacementStyle::HorizontalOverhead,
            pole_pos_3d: [58.0, 0.0, -5.0],
            head_pos_3d: [58.0, 5.2, 0.0],
            face_yaw_rad: 1.5,
            arm_length_m: 5.0,
            lens_order: [2, 1, 0],
            lane_ids: vec![1],
            phase_ids: vec![0],
            level_id: 0,
        }],
    };

    let json = serde_json::to_string(&contract).expect("serialize full StreetContract");
    let parsed: StreetContract = serde_json::from_str(&json).expect("deserialize full StreetContract");
    assert_eq!(parsed, contract);

    // Also verify `TaperKind::{WidthChange, ParallelAccelLane, DecelLane}` ingest cleanly in `add_contract`.
    let (timing, dims) = sim_standards();
    let mut net = Network::new(timing);
    let ids = net.add_contract(&parsed, &dims);
    assert_eq!(ids.len(), 3);
    assert_eq!(net.lanes[ids[&1] as usize].role, LaneRole::TwoWayLeftTurn);
    assert_eq!(net.lanes[ids[&3] as usize].role, LaneRole::TramOnly);
    assert!(!net.lanes[ids[&3] as usize].allows_vehicle(KIND_SEDAN, 4.5, 1.9));
    assert!(net.lanes[ids[&2] as usize].zipper_merge.is_some(), "ParallelAccelLane must wire ZipperMerge");
    assert!(!net.lanes[ids[&1] as usize].split_pockets.is_empty(), "DecelLane must wire SplitPocket");
}

#[test]
fn street_contract_merge_from_preserves_and_dedups_every_field() {
    let tile_a = StreetContract {
        driving_side: DrivingSide::Left,
        rulebook_id: "jp-tokyo".into(),
        traffic_graph: TrafficGraph {
            lanes: vec![mk_lane(1, 10, vec![[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], 3.5, 11.0)],
            turn_arcs: vec![mk_arc(101, 5, 1, 2, TurnMovement::Through, vec![[50.0, 0.0, 0.0], [60.0, 0.0, 0.0]])],
            tapers: vec![TaperTransition {
                from_lane_id: 1,
                to_lane_ids: vec![2],
                kind: TaperKind::WidthChange,
                start_s: 10.0,
                length_m: 15.0,
                merge_priority: MergePriority::ZipperAlternate,
            }],
            merges: vec![MergeZone {
                id: 201,
                continuing_lane_id: 1,
                dropping_lane_id: 2,
                start_s: 10.0,
                end_s: 30.0,
                priority: MergePriority::ZipperAlternate,
            }],
            conflicts: vec![TurnConflict { arc_a: 101, arc_b: 102, point_xz: [55.0, 0.0] }],
            emergency_corridor: EmergencyCorridorRule::CenterRettungsgasse,
            emergency_shoulders: vec![EmergencyShoulder {
                lane_id: 1,
                curb_side: -1,
                offset_m: 3.0,
                width_m: 2.0,
                level_id: 0,
            }],
            rail_crossings: vec![RailCrossingControl {
                id: 301,
                junction_id: 5,
                rail_corridor_id: 9,
                center_xz: [50.0, 0.0],
                stop_line_setback_m: 4.572,
                controlled_lane_ids: vec![1],
                gate_posts_3d: vec![],
                track_polygon_2d: vec![],
                cycle_s: 60.0,
                active_s: 15.0,
                warning_s: 5.0,
            }],
            keep_clear_boxes: vec![KeepClearBox {
                id: 401,
                junction_id: Some(5),
                level_id: 0,
                polygon_2d: vec![[48.0, -3.0], [52.0, -3.0], [52.0, 3.0], [48.0, 3.0]],
                lane_ids: vec![1],
                exit_clearance_m: 6.5,
            }],
            ramp_meters: vec![RampMeterSpec {
                id: 501,
                corridor_id: 10,
                lane_ids: vec![1],
                stop_s: 30.0,
                stop_pos_3d: [30.0, 0.0, 0.0],
                green_s: 2.0,
                red_s: 4.0,
                cars_per_green: 1,
                hov_bypass_lane_id: None,
            }],
            queue_loops: vec![QueueLoopSpec {
                id: 601,
                kind: QueueLoopKind::GarageEntryExit,
                entry_lane_id: 1,
                exit_lane_id: 2,
                loop_points_3d: vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                service_stops_s: vec![],
                bypass_lane_id: None,
                max_height_m: Some(2.4),
            }],
        },
        parking_map: ParkingMap {
            bays: vec![ParkingBay {
                id: 701,
                corridor_id: 10,
                level_id: 0,
                kind: ParkingBayKind::ParallelCurbBay,
                origin_3d: [20.0, 0.0, -3.0],
                heading_rad: 0.0,
                length_m: 6.0,
                width_m: 2.4,
                curb_side: -1,
                envelope: std_env(),
                adjacent_lane_id: 1,
                entry_s: 15.0,
                exit_s: 25.0,
                back_in: false,
            }],
            no_park_masks: vec![NoParkMask {
                id: 801,
                reason: NoParkReason::RedCurbDaylighting,
                polygon_2d: vec![[40.0, -4.0], [50.0, -4.0], [50.0, -2.0], [40.0, -2.0]],
                level_id: 0,
            }],
        },
        pedestrian_graph: PedestrianGraph {
            throughway_loops: vec![vec![[0.0, -6.0], [50.0, -6.0], [50.0, -9.0], [0.0, -9.0]]],
            curb_ramps: vec![CurbRampSpec { id: 901, ..Default::default() }],
            crosswalks: vec![PedCrosswalkBand { id: 1001, width_m: 3.0, ..Default::default() }],
            crossbikes: vec![CrossbikeBand {
                id: 1101,
                cluster_id: 5,
                corridor_idx: 0,
                level_id: 0,
                center_line: [[52.0, -3.0], [52.0, 3.0]],
                width_m: 2.0,
                polygon_2d: vec![[51.0, -3.0], [53.0, -3.0], [53.0, 3.0], [51.0, 3.0]],
                signalized: true,
            }],
            plazas: vec![vec![[0.0, 10.0], [10.0, 10.0], [10.0, 20.0]]],
            stairways: vec![vec![[15.0, 10.0], [18.0, 10.0], [18.0, 14.0]]],
        },
        signal_plans: vec![IntersectionSignalPlan {
            junction_id: 5,
            center_xz: [55.0, 0.0],
            driving_side: DrivingSide::Left,
            cycle_s: 60.0,
            lpi_s: 3.0,
            phases: vec![],
            turn_on_red_allowed: false,
        }],
        signs: vec![SignSpec {
            id: 1201,
            kind: SignKind::Stop,
            style: SignStyleFamily::JapanMlit,
            mount: SignMountKind::NearSidePost,
            pos_3d: [48.0, 0.0, -3.0],
            face_yaw_rad: 0.0,
            bottom_height_m: 2.0,
            plate_width_m: 0.8,
            plate_height_m: 0.8,
            level_id: 0,
            corridor_id: 10,
            junction_id: Some(5),
            lane_ids: vec![1],
        }],
        signal_heads: vec![SignalHeadSpec {
            id: 1301,
            junction_id: 5,
            kind: SignalHeadKind::VehicleHorizontal3,
            placement: SignalPlacementStyle::HorizontalOverhead,
            pole_pos_3d: [52.0, 0.0, -4.0],
            head_pos_3d: [52.0, 5.2, 0.0],
            face_yaw_rad: 0.0,
            arm_length_m: 4.0,
            lens_order: [2, 1, 0],
            lane_ids: vec![1],
            phase_ids: vec![0],
            level_id: 0,
        }],
    };

    // Build tile B containing both exact duplicates from tile A AND brand-new entries for every field.
    let mut tile_b = tile_a.clone();
    tile_b.driving_side = DrivingSide::Right; // must NOT clobber tile A's driving_side!
    tile_b.traffic_graph.emergency_corridor = EmergencyCorridorRule::CurbPullOver; // must NOT clobber!
    tile_b.traffic_graph.lanes.push(mk_lane(2, 11, vec![[60.0, 0.0, 0.0], [120.0, 0.0, 0.0]], 3.5, 11.0));
    tile_b.traffic_graph.turn_arcs.push(mk_arc(102, 6, 2, 3, TurnMovement::Left, vec![[120.0, 0.0, 0.0], [126.0, 0.0, -6.0]]));
    tile_b.traffic_graph.tapers.push(TaperTransition {
        from_lane_id: 2,
        to_lane_ids: vec![3],
        kind: TaperKind::DecelLane,
        start_s: 20.0,
        length_m: 18.0,
        merge_priority: MergePriority::LeftYields,
    });
    tile_b.traffic_graph.merges.push(MergeZone {
        id: 202,
        continuing_lane_id: 2,
        dropping_lane_id: 3,
        start_s: 5.0,
        end_s: 25.0,
        priority: MergePriority::RightYields,
    });
    tile_b.traffic_graph.conflicts.push(TurnConflict { arc_a: 102, arc_b: 103, point_xz: [122.0, 0.0] });
    tile_b.traffic_graph.emergency_shoulders.push(EmergencyShoulder {
        lane_id: 2,
        curb_side: -1,
        offset_m: 3.0,
        width_m: 2.0,
        level_id: 0,
    });
    let mut rc2 = tile_a.traffic_graph.rail_crossings[0].clone();
    rc2.id = 302;
    tile_b.traffic_graph.rail_crossings.push(rc2);
    let mut kcb2 = tile_a.traffic_graph.keep_clear_boxes[0].clone();
    kcb2.id = 402;
    tile_b.traffic_graph.keep_clear_boxes.push(kcb2);
    let mut rm2 = tile_a.traffic_graph.ramp_meters[0].clone();
    rm2.id = 502;
    tile_b.traffic_graph.ramp_meters.push(rm2);
    let mut ql2 = tile_a.traffic_graph.queue_loops[0].clone();
    ql2.id = 602;
    tile_b.traffic_graph.queue_loops.push(ql2);
    let mut bay2 = tile_a.parking_map.bays[0].clone();
    bay2.id = 702;
    tile_b.parking_map.bays.push(bay2);
    let mut mask2 = tile_a.parking_map.no_park_masks[0].clone();
    mask2.id = 802;
    tile_b.parking_map.no_park_masks.push(mask2);
    tile_b.pedestrian_graph.throughway_loops.push(vec![[60.0, -6.0], [120.0, -6.0], [120.0, -9.0]]);
    tile_b.pedestrian_graph.curb_ramps.push(CurbRampSpec { id: 902, ..Default::default() });
    tile_b.pedestrian_graph.crosswalks.push(PedCrosswalkBand { id: 1002, width_m: 3.0, ..Default::default() });
    let mut cb2 = tile_a.pedestrian_graph.crossbikes[0].clone();
    cb2.id = 1102;
    tile_b.pedestrian_graph.crossbikes.push(cb2);
    tile_b.pedestrian_graph.plazas.push(vec![[60.0, 10.0], [70.0, 10.0], [70.0, 20.0]]);
    tile_b.pedestrian_graph.stairways.push(vec![[75.0, 10.0], [78.0, 10.0], [78.0, 14.0]]);
    let mut sp2 = tile_a.signal_plans[0].clone();
    sp2.junction_id = 6;
    tile_b.signal_plans.push(sp2);
    let mut s2 = tile_a.signs[0].clone();
    s2.id = 1202;
    tile_b.signs.push(s2);
    let mut h2 = tile_a.signal_heads[0].clone();
    h2.id = 1302;
    tile_b.signal_heads.push(h2);

    // Merge starting from `StreetContract::default()`: adopts tile_a's driving_side & emergency_corridor,
    // then preserves them across tile_b while deduplicating overlaps and keeping every unique field!
    let mut merged = StreetContract::default();
    merged.merge_from(tile_a);
    merged.merge_from(tile_b);

    assert_eq!(merged.driving_side, DrivingSide::Left);
    assert_eq!(merged.rulebook_id, "jp-tokyo");
    assert_eq!(merged.traffic_graph.emergency_corridor, EmergencyCorridorRule::CenterRettungsgasse);
    assert_eq!(merged.traffic_graph.lanes.len(), 2);
    assert_eq!(merged.traffic_graph.turn_arcs.len(), 2);
    assert_eq!(merged.traffic_graph.tapers.len(), 2);
    assert_eq!(merged.traffic_graph.merges.len(), 2);
    assert_eq!(merged.traffic_graph.conflicts.len(), 2);
    assert_eq!(merged.traffic_graph.emergency_shoulders.len(), 2);
    assert_eq!(merged.traffic_graph.rail_crossings.len(), 2);
    assert_eq!(merged.traffic_graph.keep_clear_boxes.len(), 2);
    assert_eq!(merged.traffic_graph.ramp_meters.len(), 2);
    assert_eq!(merged.traffic_graph.queue_loops.len(), 2);
    assert_eq!(merged.parking_map.bays.len(), 2);
    assert_eq!(merged.parking_map.no_park_masks.len(), 2);
    assert_eq!(merged.pedestrian_graph.throughway_loops.len(), 2);
    assert_eq!(merged.pedestrian_graph.curb_ramps.len(), 2);
    assert_eq!(merged.pedestrian_graph.crosswalks.len(), 2);
    assert_eq!(merged.pedestrian_graph.crossbikes.len(), 2);
    assert_eq!(merged.pedestrian_graph.plazas.len(), 2);
    assert_eq!(merged.pedestrian_graph.stairways.len(), 2);
    assert_eq!(merged.signal_plans.len(), 2);
    assert_eq!(merged.signs.len(), 2);
    assert_eq!(merged.signal_heads.len(), 2);
}

#[test]
fn all_way_stop_enforces_full_stop_fifo_and_mirrored_tie_break_rht_and_lht() {
    let (timing, dims) = sim_standards();
    let walkers = Grid::new(PERSON_CELL_M);

    for side in [DrivingSide::Right, DrivingSide::Left] {
        // 4-way All-Way STOP intersection with physically separated two-way lanes (±2.0 m lateral
        // offset mirrored by `side.sign()`, trimmed mouths at ±6.0 m like `eo-streetscape`):
        // Lane 1 (Northbound, heading -z): [+off, 60] -> [+off, +6], straight exit Lane 5: [+off, -6] -> [+off, -60]
        // Lane 2 (Westbound, from NB's RIGHT): [60, -off] -> [+6, -off], straight exit Lane 6: [-6, -off] -> [-60, -off]
        // Lane 3 (Eastbound, from NB's LEFT): [-60, +off] -> [-6, +off], straight exit Lane 7: [+6, +off] -> [60, +off]
        // Lane 4 (Southbound, opposing NB): [-off, -60] -> [-off, -6], straight exit Lane 8: [-off, +6] -> [-off, 60]
        let off = 2.0 * side.sign();
        let m = 6.0;
        let stop_offset = 2.0;
        let mut l1 = mk_lane(1, 1, vec![[off, 0.0, 60.0], [off, 0.0, m]], 3.6, 10.0);
        let mut l2 = mk_lane(2, 2, vec![[60.0, 0.0, -off], [m, 0.0, -off]], 3.6, 10.0);
        let mut l3 = mk_lane(3, 3, vec![[-60.0, 0.0, off], [-m, 0.0, off]], 3.6, 10.0);
        let mut l4 = mk_lane(4, 4, vec![[-off, 0.0, -60.0], [-off, 0.0, -m]], 3.6, 10.0);
        for l in [&mut l1, &mut l2, &mut l3, &mut l4] {
            l.approach_control = ApproachControl::Stop {
                all_way: true,
                stop_offset_m: stop_offset,
            };
        }
        let l5 = mk_lane(5, 5, vec![[off, 0.0, -m], [off, 0.0, -60.0]], 3.6, 10.0);
        let l6 = mk_lane(6, 6, vec![[-m, 0.0, -off], [-60.0, 0.0, -off]], 3.6, 10.0);
        let l7 = mk_lane(7, 7, vec![[m, 0.0, off], [60.0, 0.0, off]], 3.6, 10.0);
        let l8 = mk_lane(8, 8, vec![[-off, 0.0, m], [-off, 0.0, 60.0]], 3.6, 10.0);

        let (median_exit_for_nb, median_turn_move, median_arc_pts) = if side == DrivingSide::Right {
            (
                6,
                TurnMovement::Left,
                vec![[off, 0.0, m], [off * 0.5, 0.0, 0.0], [0.0, 0.0, -off * 0.5], [-m, 0.0, -off]],
            )
        } else {
            (
                7,
                TurnMovement::Right,
                vec![[off, 0.0, m], [off * 0.5, 0.0, 0.0], [0.0, 0.0, off * 0.5], [m, 0.0, off]],
            )
        };

        let contract = StreetContract {
            driving_side: side,
            rulebook_id: format!("allway-{side:?}"),
            traffic_graph: TrafficGraph {
                lanes: vec![l1, l2, l3, l4, l5, l6, l7, l8],
                turn_arcs: vec![
                    mk_arc(11, 1, 1, 5, TurnMovement::Through, vec![[off, 0.0, m], [off, 0.0, -m]]),
                    mk_arc(12, 1, 1, median_exit_for_nb, median_turn_move, median_arc_pts),
                    mk_arc(13, 1, 2, 6, TurnMovement::Through, vec![[m, 0.0, -off], [-m, 0.0, -off]]),
                    mk_arc(14, 1, 3, 7, TurnMovement::Through, vec![[-m, 0.0, off], [m, 0.0, off]]),
                    mk_arc(15, 1, 4, 8, TurnMovement::Through, vec![[-off, 0.0, -m], [-off, 0.0, m]]),
                ],
                ..Default::default()
            },
            ..Default::default()
        };

        let mut net = Network::new(timing.clone());
        let ids = net.add_contract(&contract, &dims);
        assert!(matches!(
            net.lanes[ids[&1] as usize].control,
            ControlKind::MappedStop { all_way: true, stop_offset_m, .. } if (stop_offset_m - stop_offset).abs() < 1e-6
        ));

        let station_for = |lane_id: u32, next_idx: u16| -> f64 {
            let lane = &net.lanes[lane_id as usize];
            let entry = lane
                .links
                .get(next_idx as usize)
                .and_then(|l| l.plan.as_ref())
                .map_or(0.0, |p| p.entry_setback);
            (lane.length - (stop_offset + dims.limit_line_width_m * 0.5 + 4.5 * 0.5).max(entry)).max(0.0)
        };

        // Part A: Simultaneous perpendicular tie between NB (lane 1) and WB (lane 2, on NB's RIGHT).
        // RHT -> priority to the RIGHT: WB (car 1) MUST enter/claim before NB (car 0).
        // LHT -> priority to the LEFT: NB (car 0, on WB's LEFT) MUST enter/claim before WB (car 1).
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(11);
        let nb_lane = ids[&1];
        let wb_lane = ids[&2];
        let nb_exit = ids[&5];
        let wb_exit = ids[&6];
        let nb_thru_next = net.lanes[nb_lane as usize].links.iter().position(|l| l.to == nb_exit).unwrap() as u16;
        let wb_thru_next = net.lanes[wb_lane as usize].links.iter().position(|l| l.to == wb_exit).unwrap() as u16;
        let c_nb = spawn_sedan(&mut fleet, &net, nb_lane, station_for(nb_lane, nb_thru_next), 0.0, 11);
        let c_wb = spawn_sedan(&mut fleet, &net, wb_lane, station_for(wb_lane, wb_thru_next), 0.0, 12);
        fleet.cars[c_nb].intended_movement = Some(Movement::Through);
        fleet.cars[c_wb].intended_movement = Some(Movement::Through);
        fleet.cars[c_nb].next = nb_thru_next;
        fleet.cars[c_wb].next = wb_thru_next;

        let mut first_entered: Option<usize> = None;
        let mut nb_reached = false;
        let mut wb_reached = false;
        for step in 1..=900 {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 11,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet.sense(&net, &[], &[], &walkers, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet.settle_claims(&net);
            if first_entered.is_none() {
                if fleet.cars[c_nb].lane == nb_exit || fleet.cars[c_nb].cornering() {
                    first_entered = Some(c_nb);
                } else if fleet.cars[c_wb].lane == wb_exit || fleet.cars[c_wb].cornering() {
                    first_entered = Some(c_wb);
                }
            }
            nb_reached |= fleet.cars[c_nb].lane == nb_exit && !fleet.cars[c_nb].cornering();
            wb_reached |= fleet.cars[c_wb].lane == wb_exit && !fleet.cars[c_wb].cornering();
            if nb_reached && wb_reached {
                break;
            }
        }
        assert_eq!(fleet.stats.stop_sign_stops, 2, "{side:?}: both cars must record full stops");
        let expected_first = match side {
            DrivingSide::Right => c_wb, // WB is on NB's RIGHT -> RHT priority-to-right
            DrivingSide::Left => c_nb,  // NB is on WB's LEFT -> LHT priority-to-left
        };
        assert_eq!(
            first_entered,
            Some(expected_first),
            "{side:?}: perpendicular tie-break must mirror priority-to-right vs priority-to-left"
        );
        assert!(nb_reached && wb_reached, "{side:?}: both stopped cars must clear onto their exit lanes");

        // Part B: Simultaneous opposing tie — NB making median turn (Left in RHT, Right in LHT) vs SB Through.
        // In BOTH RHT and LHT, opposing Through (SB) MUST clear before median-turning NB!
        let mut fleet_opp = Fleet::default();
        let mut rng_opp = Mulberry32::new(13);
        let sb_lane = ids[&4];
        let sb_exit = ids[&8];
        let nb_turn_exit = ids[&median_exit_for_nb];
        let nb_turn_next = net.lanes[nb_lane as usize].links.iter().position(|l| l.to == nb_turn_exit).unwrap() as u16;
        let sb_thru_next = net.lanes[sb_lane as usize].links.iter().position(|l| l.to == sb_exit).unwrap() as u16;
        let c_turn = spawn_sedan(&mut fleet_opp, &net, nb_lane, station_for(nb_lane, nb_turn_next), 0.0, 13);
        let c_thru = spawn_sedan(&mut fleet_opp, &net, sb_lane, station_for(sb_lane, sb_thru_next), 0.0, 14);
        fleet_opp.cars[c_turn].intended_movement = Some(side.median_turn());
        fleet_opp.cars[c_thru].intended_movement = Some(Movement::Through);
        fleet_opp.cars[c_turn].next = nb_turn_next;
        fleet_opp.cars[c_thru].next = sb_thru_next;

        let mut opp_first: Option<usize> = None;
        let mut turn_reached = false;
        let mut thru_reached = false;
        for step in 1..=900 {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 13,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_opp.sense(&net, &[], &[], &walkers, &[]);
            fleet_opp.act(&ctx, FIXED_STEP_S, &mut rng_opp, step);
            fleet_opp.settle_claims(&net);
            if opp_first.is_none() {
                if fleet_opp.cars[c_turn].lane == nb_turn_exit || fleet_opp.cars[c_turn].cornering() {
                    opp_first = Some(c_turn);
                } else if fleet_opp.cars[c_thru].lane == sb_exit || fleet_opp.cars[c_thru].cornering() {
                    opp_first = Some(c_thru);
                }
            }
            turn_reached |= fleet_opp.cars[c_turn].lane == nb_turn_exit && !fleet_opp.cars[c_turn].cornering();
            thru_reached |= fleet_opp.cars[c_thru].lane == sb_exit && !fleet_opp.cars[c_thru].cornering();
            if turn_reached && thru_reached {
                break;
            }
        }
        assert_eq!(
            opp_first,
            Some(c_thru),
            "{side:?}: median-turning vehicle must yield to opposing through vehicle at a tie"
        );
        assert!(turn_reached && thru_reached, "{side:?}: both opposing cars must clear onto their exit lanes");

        // Part C: FIFO arrival order — NB arrives earlier than WB -> NB goes first even in RHT!
        let mut fleet_fifo = Fleet::default();
        let mut rng_fifo = Mulberry32::new(15);
        let c_early = spawn_sedan(&mut fleet_fifo, &net, nb_lane, 35.0, 9.0, 15);
        let c_late = spawn_sedan(&mut fleet_fifo, &net, wb_lane, 15.0, 9.0, 16);
        fleet_fifo.cars[c_early].intended_movement = Some(Movement::Through);
        fleet_fifo.cars[c_late].intended_movement = Some(Movement::Through);
        let mut fifo_first: Option<usize> = None;
        let mut early_reached = false;
        let mut late_reached = false;
        for step in 1..=1200 {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 15,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_fifo.sense(&net, &[], &[], &walkers, &[]);
            fleet_fifo.act(&ctx, FIXED_STEP_S, &mut rng_fifo, step);
            fleet_fifo.settle_claims(&net);
            if fifo_first.is_none() {
                if fleet_fifo.cars[c_early].lane == nb_exit || fleet_fifo.cars[c_early].cornering() {
                    fifo_first = Some(c_early);
                } else if fleet_fifo.cars[c_late].lane == wb_exit || fleet_fifo.cars[c_late].cornering() {
                    fifo_first = Some(c_late);
                }
            }
            early_reached |= fleet_fifo.cars[c_early].lane == nb_exit && !fleet_fifo.cars[c_early].cornering();
            late_reached |= fleet_fifo.cars[c_late].lane == wb_exit && !fleet_fifo.cars[c_late].cornering();
            if early_reached && late_reached {
                break;
            }
        }
        assert_eq!(fifo_first, Some(c_early), "{side:?}: earlier STOP arrival must proceed first (FIFO)");
        assert!(early_reached && late_reached, "{side:?}: both FIFO cars must clear onto their exit lanes");
    }
}

#[test]
fn yield_sign_rolls_when_clear_and_yields_to_priority_rht_and_lht() {
    let (timing, dims) = sim_standards();
    let walkers = Grid::new(PERSON_CELL_M);

    for side in [DrivingSide::Right, DrivingSide::Left] {
        // Priority Eastbound arterial (uncontrolled): [-80, 0] -> [0, 0] -> [80, 0]
        // Minor Northbound YIELD approach: [0, 70] -> [0, 0] -> [0, -70]
        let mut minor_in = mk_lane(1, 1, vec![[0.0, 0.0, 70.0], [0.0, 0.0, 0.0]], 3.6, 10.0);
        minor_in.approach_control = ApproachControl::Yield { stop_offset_m: 4.5 };
        let minor_out = mk_lane(2, 2, vec![[0.0, 0.0, 0.0], [0.0, 0.0, -70.0]], 3.6, 10.0);
        let major_in = mk_lane(3, 3, vec![[-80.0, 0.0, 0.0], [0.0, 0.0, 0.0]], 3.6, 12.0);
        let major_out = mk_lane(4, 4, vec![[0.0, 0.0, 0.0], [80.0, 0.0, 0.0]], 3.6, 12.0);

        let contract = StreetContract {
            driving_side: side,
            rulebook_id: format!("yield-{side:?}"),
            traffic_graph: TrafficGraph {
                lanes: vec![minor_in, minor_out, major_in, major_out],
                turn_arcs: vec![
                    mk_arc(10, 1, 1, 2, TurnMovement::Through, vec![[0.0, 0.0, 0.0], [0.0, 0.0, -2.0]]),
                    mk_arc(11, 1, 3, 4, TurnMovement::Through, vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
                ],
                ..Default::default()
            },
            ..Default::default()
        };

        let mut net = Network::new(timing.clone());
        let ids = net.add_contract(&contract, &dims);
        let y_in = ids[&1];
        let y_out = ids[&2];
        let p_in = ids[&3];
        let p_out = ids[&4];
        assert!(matches!(
            net.lanes[y_in as usize].control,
            ControlKind::Yield { to_ring: false, .. }
        ));

        // Part A: Clear intersection -> YIELD car rolls smoothly through without a dead stop!
        let mut fleet_clear = Fleet::default();
        let mut rng = Mulberry32::new(21);
        let c0 = spawn_sedan(&mut fleet_clear, &net, y_in, 25.0, 9.0, 21);
        let mut min_speed = f64::INFINITY;
        for step in 1..=900 {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 21,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_clear.sense(&net, &[], &[], &walkers, &[]);
            fleet_clear.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet_clear.settle_claims(&net);
            min_speed = min_speed.min(fleet_clear.cars[c0].speed);
            if fleet_clear.cars[c0].lane == y_out && fleet_clear.cars[c0].arc > 15.0 {
                break;
            }
        }
        assert_eq!(fleet_clear.cars[c0].lane, y_out, "{side:?}: YIELD car must cross when clear");
        assert!(
            min_speed > 1.5,
            "{side:?}: clear YIELD must NOT force a mandatory dead stop (min_speed={min_speed:.2})"
        );
        assert_eq!(fleet_clear.stats.stop_sign_stops, 0);

        // Part B: Priority car approaching on uncontrolled arterial -> YIELD car holds behind yield line until clear.
        let mut fleet_yield = Fleet::default();
        let mut rng2 = Mulberry32::new(22);
        let cy = spawn_sedan(&mut fleet_yield, &net, y_in, 48.0, 8.0, 22);
        let cp = spawn_sedan(&mut fleet_yield, &net, p_in, 56.0, 11.0, 23);
        let mut first_crossed: Option<usize> = None;
        let mut p_reached = false;
        let mut y_reached = false;
        for step in 1..=1200 {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 22,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_yield.sense(&net, &[], &[], &walkers, &[]);
            fleet_yield.act(&ctx, FIXED_STEP_S, &mut rng2, step);
            fleet_yield.settle_claims(&net);
            if first_crossed.is_none() {
                if fleet_yield.cars[cp].lane == p_out || fleet_yield.cars[cp].cornering() {
                    first_crossed = Some(cp);
                } else if fleet_yield.cars[cy].lane == y_out || fleet_yield.cars[cy].cornering() {
                    first_crossed = Some(cy);
                }
            }
            let p0 = (fleet_yield.x[cy], fleet_yield.z[cy], fleet_yield.yaw[cy], fleet_yield.cars[cy].len, fleet_yield.cars[cy].wid);
            let p1 = (fleet_yield.x[cp], fleet_yield.z[cp], fleet_yield.yaw[cp], fleet_yield.cars[cp].len, fleet_yield.cars[cp].wid);
            assert_eq!(geom::obb_penetration(p0, p1), 0.0, "{side:?}: YIELD overlap at step {step}");
            p_reached |= fleet_yield.cars[cp].lane == p_out && !fleet_yield.cars[cp].cornering();
            y_reached |= fleet_yield.cars[cy].lane == y_out && !fleet_yield.cars[cy].cornering();
            if p_reached && y_reached {
                break;
            }
        }
        assert_eq!(first_crossed, Some(cp), "{side:?}: priority vehicle must pass before YIELD vehicle");
        assert!(p_reached && y_reached, "{side:?}: both priority and YIELD vehicles must clear onto exit lanes");
    }
}

#[test]
fn roundabout_yield_to_ring_enforces_circulating_priority_ccw_rht_and_cw_lht() {
    let (timing, dims) = sim_standards();
    let walkers = Grid::new(PERSON_CELL_M);

    for side in [DrivingSide::Right, DrivingSide::Left] {
        // 4-leg roundabout centered at (0, 0), radius R = 18 m:
        // RHT -> CCW circulating ring: South(0,18) -> East(18,0) -> North(0,-18) -> West(-18,0) -> South(0,18)
        // LHT -> CW  circulating ring: South(0,18) -> West(-18,0) -> North(0,-18) -> East(18,0) -> South(0,18)
        let r = 18.0;
        let s = side.sign(); // +1 CCW (East=+x first), -1 CW (West=-x first)
        let ring_pts = |a0: f64, a1: f64| -> Vec<[f64; 3]> {
            (0..=8)
                .map(|k| {
                    let t = k as f64 / 8.0;
                    let ang = a0 + (a1 - a0) * t;
                    [r * ang.sin() * s, 0.0, r * ang.cos()]
                })
                .collect()
        };
        let pi_2 = std::f64::consts::FRAC_PI_2;
        let mut r0 = mk_lane(10, 10, ring_pts(0.0, pi_2), 4.0, 8.0); // South -> Side1 (entry merges at start of r0!)
        let mut r1 = mk_lane(11, 11, ring_pts(pi_2, std::f64::consts::PI), 4.0, 8.0);
        let mut r2 = mk_lane(12, 12, ring_pts(std::f64::consts::PI, 3.0 * pi_2), 4.0, 8.0);
        let mut r3 = mk_lane(13, 13, ring_pts(3.0 * pi_2, 2.0 * std::f64::consts::PI), 4.0, 8.0); // upstream -> South(0,18)
        for rl in [&mut r0, &mut r1, &mut r2, &mut r3] {
            rl.in_roundabout = true;
            rl.roundabout_id = Some(77);
        }
        // South approach entering the ring at South(0, 18) onto r0:
        let mut entry = mk_lane(1, 1, vec![[0.0, 0.0, 70.0], [0.0, 0.0, r]], 3.6, 10.0);
        entry.approach_control = ApproachControl::YieldToRing {
            roundabout_id: 77,
            stop_offset_m: 2.0,
        };

        let contract = StreetContract {
            driving_side: side,
            rulebook_id: format!("roundabout-{side:?}"),
            traffic_graph: TrafficGraph {
                lanes: vec![entry, r0, r1, r2, r3],
                turn_arcs: vec![
                    mk_arc(100, 77, 1, 10, if side == DrivingSide::Right { TurnMovement::Right } else { TurnMovement::Left }, vec![[0.0, 0.0, r], [2.0 * s, 0.0, r]]),
                    mk_arc(101, 77, 10, 11, TurnMovement::Through, vec![[r * s, 0.0, 0.0], [r * s, 0.0, -1.0]]),
                    mk_arc(102, 77, 11, 12, TurnMovement::Through, vec![[0.0, 0.0, -r], [-s, 0.0, -r]]),
                    mk_arc(103, 77, 12, 13, TurnMovement::Through, vec![[-r * s, 0.0, 0.0], [-r * s, 0.0, 1.0]]),
                    mk_arc(104, 77, 13, 10, TurnMovement::Through, vec![[0.0, 0.0, r], [s, 0.0, r]]),
                ],
                ..Default::default()
            },
            ..Default::default()
        };

        let mut net = Network::new(timing.clone());
        let ids = net.add_contract(&contract, &dims);
        let entry_lane = ids[&1];
        let r0_lane = ids[&10];
        let r3_lane = ids[&13];
        assert!(matches!(
            net.lanes[entry_lane as usize].control,
            ControlKind::Yield { to_ring: true, roundabout_id: 77, .. }
        ));
        assert!(net.lanes[r0_lane as usize].in_roundabout);
        assert_eq!(net.lanes[r0_lane as usize].roundabout_id, Some(77));

        // Circulating car on upstream ring segment `r3` approaches South(0, 18); entering car on `entry`
        // MUST yield until the circulating car passes onto `r0`, then enter the ring cleanly!
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(31);
        let c_enter = spawn_sedan(&mut fleet, &net, entry_lane, 34.0, 8.0, 31);
        let c_ring = spawn_sedan(&mut fleet, &net, r3_lane, 12.0, 7.5, 32);
        let mut first_on_r0: Option<usize> = None;
        let mut enter_joined_ring = false;
        for step in 1..=1500 {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 31,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet.sense(&net, &[], &[], &walkers, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet.settle_claims(&net);
            if first_on_r0.is_none() {
                if fleet.cars[c_ring].lane == r0_lane {
                    first_on_r0 = Some(c_ring);
                } else if fleet.cars[c_enter].lane == r0_lane {
                    first_on_r0 = Some(c_enter);
                }
            }
            if fleet.cars[c_enter].lane == r0_lane || fleet.cars[c_enter].lane == ids[&11] {
                enter_joined_ring = true;
            }
            let p0 = (fleet.x[c_enter], fleet.z[c_enter], fleet.yaw[c_enter], fleet.cars[c_enter].len, fleet.cars[c_enter].wid);
            let p1 = (fleet.x[c_ring], fleet.z[c_ring], fleet.yaw[c_ring], fleet.cars[c_ring].len, fleet.cars[c_ring].wid);
            assert_eq!(geom::obb_penetration(p0, p1), 0.0, "{side:?}: roundabout overlap at step {step}");
        }
        assert_eq!(
            first_on_r0,
            Some(c_ring),
            "{side:?}: circulating ring vehicle must hold priority over YieldToRing entry"
        );
        assert!(enter_joined_ring, "{side:?}: entering car must join ring after circulating vehicle passes");
    }
}

#[test]
fn regional_turn_on_red_and_illegal_turn_arc_enforcement_rht_and_lht() {
    let (timing, dims) = sim_standards();
    let walkers = Grid::new(PERSON_CELL_M);

    for side in [DrivingSide::Right, DrivingSide::Left] {
        let s = side.sign(); // +1 RHT (curb turn -> South +z), -1 LHT (curb turn -> North -z)
        let curb_tm = if side == DrivingSide::Right { TurnMovement::Right } else { TurnMovement::Left };

        for (turn_on_red_allowed, protected_only, expect_turn_on_red) in [
            (true, false, true),   // US/CA curb-side turn-on-red after full stop
            (false, false, false), // Tokyo / EU / NO TURN ON RED sign
            (true, true, false),   // Protected-arrow-only arc cannot turn on red
        ] {
            let mut approach = mk_lane(1, 1, vec![[-70.0, 0.0, 0.0], [0.0, 0.0, 0.0]], 3.6, 11.0);
            approach.approach_control = ApproachControl::Signal {
                junction_id: 50,
                stop_offset_m: 6.0,
                turn_on_red_allowed,
            };
            let curb_exit = mk_lane(2, 2, vec![[0.0, 0.0, 0.0], [0.0, 0.0, 70.0 * s]], 3.6, 10.0);
            let illegal_exit = mk_lane(3, 3, vec![[0.0, 0.0, 0.0], [0.0, 0.0, -70.0 * s]], 3.6, 10.0);
            let mut cross_in = mk_lane(4, 4, vec![[0.0, 0.0, -70.0 * s], [0.0, 0.0, 0.0]], 3.6, 11.0);
            cross_in.approach_control = ApproachControl::Signal {
                junction_id: 50,
                stop_offset_m: 6.0,
                turn_on_red_allowed: false,
            };

            let mut curb_arc = mk_arc(10, 50, 1, 2, curb_tm, vec![[0.0, 0.0, 0.0], [0.0, 0.0, 5.0 * s]]);
            curb_arc.protected_arrow_only = protected_only;
            let mut blocked_arc = mk_arc(
                11,
                50,
                1,
                3,
                if side == DrivingSide::Right { TurnMovement::Left } else { TurnMovement::Right },
                vec![[0.0, 0.0, 0.0], [0.0, 0.0, -5.0 * s]],
            );
            blocked_arc.legal = false;
            let cross_arc = mk_arc(12, 50, 4, 2, TurnMovement::Through, vec![[0.0, 0.0, 0.0], [0.0, 0.0, 5.0 * s]]);

            let contract = StreetContract {
                driving_side: side,
                rulebook_id: format!("tor-{side:?}-{turn_on_red_allowed}"),
                traffic_graph: TrafficGraph {
                    lanes: vec![approach, curb_exit, illegal_exit, cross_in],
                    turn_arcs: vec![curb_arc, blocked_arc, cross_arc],
                    ..Default::default()
                },
                signal_plans: vec![IntersectionSignalPlan {
                    junction_id: 50,
                    center_xz: [0.0, 0.0],
                    driving_side: side,
                    cycle_s: 60.0,
                    lpi_s: 0.0,
                    phases: vec![SignalPhase {
                        id: 0,
                        green_s: 25.0,
                        yellow_s: 3.0,
                        all_red_s: 2.0,
                        protected_turns: vec![],
                        permissive_turns: vec![],
                        vehicle_movements: vec![10],
                        ped_heads: vec![],
                    }],
                    turn_on_red_allowed,
                }],
                ..Default::default()
            };

            let mut net = Network::new(timing.clone());
            let ids = net.add_contract(&contract, &dims);
            let app_lane = ids[&1];
            let exit_lane = ids[&2];
            let illegal_lane = ids[&3];

            // Verify `TurnArc::legal == false` blocked the illegal arc cleanly.
            let illegal_link = net.lanes[app_lane as usize]
                .links
                .iter()
                .find(|l| l.to == illegal_lane)
                .expect("illegal arc present as non-legal link");
            assert!(!illegal_link.legal && !illegal_link.drivable, "TurnArc::legal == false must block link");

            let ControlKind::Signal { junction, axis, turn_on_red, .. } = net.lanes[app_lane as usize].control else {
                panic!("approach must be directly wired to ControlKind::Signal by junction_id");
            };
            assert_eq!(turn_on_red, turn_on_red_allowed);

            // Find a sustained RED time window (at least 10 s of continuous RED).
            let red_start = (0..1200)
                .map(|k| k as f64 * 0.25)
                .find(|&t| {
                    (0..40).all(|dt| net.junctions[junction as usize].aspect_at(axis as usize, t + dt as f64 * 0.25) == RED)
                })
                .expect("sustained RED window");

            let mut fleet = Fleet::default();
            let mut rng = Mulberry32::new(41);
            let c0 = spawn_sedan(&mut fleet, &net, app_lane, 46.0, 8.0, 41);
            fleet.cars[c0].intended_movement = Some(side.curb_turn());

            let mut came_to_full_stop = false;
            for step in 1..=(9 * 60) {
                let time = red_start + step as f64 * FIXED_STEP_S;
                assert_eq!(net.junctions[junction as usize].aspect_at(axis as usize, time), RED);
                let ctx = StepCtx {
                    net: &net,
                    time,
                    seed_int: 41,
                    homing_focus: None,
                    visible: &|_, _| true,
                    landing_clear: &|_| true,
                };
                fleet.sense(&net, &[], &[], &walkers, &[]);
                fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
                fleet.settle_claims(&net);
                if fleet.cars[c0].lane == app_lane && fleet.cars[c0].speed == 0.0 {
                    came_to_full_stop = true;
                }
            }
            assert!(came_to_full_stop, "{side:?} (tor={turn_on_red_allowed}, prot={protected_only}): must stop at RED first");
            assert_eq!(fleet.stats.red_entries, 0, "must never count illegal red-light running");
            if expect_turn_on_red {
                assert_eq!(fleet.cars[c0].lane, exit_lane, "{side:?}: legal turn-on-red must complete on clear RED");
                assert_eq!(fleet.stats.turn_on_red_entries, 1);
            } else {
                assert_eq!(
                    fleet.cars[c0].lane, app_lane,
                    "{side:?} (tor={turn_on_red_allowed}, prot={protected_only}): must stay stopped on RED"
                );
                assert_eq!(fleet.stats.turn_on_red_entries, 0);
            }
        }
    }
}

#[test]
fn turning_vehicles_yield_to_contract_crosswalks_and_crossbikes_rht_and_lht() {
    let (timing, dims) = sim_standards();

    for side in [DrivingSide::Right, DrivingSide::Left] {
        let s = side.sign(); // +1 RHT (curb turn -> +z), -1 LHT (curb turn -> -z)
        let curb_tm = if side == DrivingSide::Right { TurnMovement::Right } else { TurnMovement::Left };

        let approach = mk_lane(1, 1, vec![[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]], 3.6, 10.0);
        let exit = mk_lane(2, 2, vec![[50.0, 0.0, 0.0], [50.0, 0.0, 60.0 * s]], 3.6, 10.0);
        // Parallel protected cycle track crossing the exit leg across the crossbike band at z = 6*s.
        let mut bike_lane = mk_lane(3, 3, vec![[20.0, 0.0, 6.0 * s], [80.0, 0.0, 6.0 * s]], 2.0, 5.5);
        bike_lane.kind = StripKind::BikeOnly;
        bike_lane.role = ContractLaneRole::BikeOnly;
        bike_lane.envelope = bike_env();

        let mut turn_arc = mk_arc(10, 1, 1, 2, curb_tm, vec![[50.0, 0.0, 0.0], [50.0, 0.0, 10.0 * s]]);
        turn_arc.yields_to_crosswalks = vec![301];
        turn_arc.yields_to_crossbikes = vec![401];

        let cw_z = 9.0 * s;
        let cb_z = 6.0 * s;
        let contract = StreetContract {
            driving_side: side,
            rulebook_id: format!("cw-cb-{side:?}"),
            traffic_graph: TrafficGraph {
                lanes: vec![approach, exit, bike_lane],
                turn_arcs: vec![turn_arc],
                ..Default::default()
            },
            pedestrian_graph: PedestrianGraph {
                crosswalks: vec![PedCrosswalkBand {
                    id: 301,
                    cluster_id: 1,
                    corridor_idx: 0,
                    level_id: 0,
                    center_line: [[46.0, cw_z], [54.0, cw_z]],
                    width_m: 3.0,
                    length_m: 8.0,
                    polygon_2d: vec![[46.0, cw_z - 1.5], [54.0, cw_z - 1.5], [54.0, cw_z + 1.5], [46.0, cw_z + 1.5]],
                    ramp_ids: [None, None],
                    signalized: false,
                }],
                crossbikes: vec![CrossbikeBand {
                    id: 401,
                    cluster_id: 1,
                    corridor_idx: 0,
                    level_id: 0,
                    center_line: [[46.0, cb_z], [54.0, cb_z]],
                    width_m: 2.0,
                    polygon_2d: vec![[46.0, cb_z - 1.0], [54.0, cb_z - 1.0], [54.0, cb_z + 1.0], [46.0, cb_z + 1.0]],
                    signalized: false,
                }],
                ..Default::default()
            },
            ..Default::default()
        };

        let mut net = Network::new(timing.clone());
        let ids = net.add_contract(&contract, &dims);
        let app_lane = ids[&1];
        let exit_lane = ids[&2];
        let bike_l = ids[&3];
        assert_eq!(net.lanes[app_lane as usize].yields_to_crosswalks, vec![301]);
        assert_eq!(net.lanes[app_lane as usize].yields_to_crossbikes, vec![401]);

        // Part A: Pedestrian inside `yields_to_crosswalks` (with empty `bands = &[]`) holds turning car;
        // once pedestrian leaves crosswalk, turning car completes its turn!
        let mut fleet_cw = Fleet::default();
        let mut rng_cw = Mulberry32::new(51);
        let c_cw = spawn_sedan(&mut fleet_cw, &net, app_lane, 26.0, 7.0, 51);
        let mut wgrid = Grid::new(PERSON_CELL_M);
        let wx = vec![50.0];
        let wz = vec![cw_z];
        wgrid.build(&wx, &wz, PERSON_CELL_M, |_| true);
        for step in 1..=(5 * 60) {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 51,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_cw.sense(&net, &wx, &wz, &wgrid, &[]);
            fleet_cw.act(&ctx, FIXED_STEP_S, &mut rng_cw, step);
            fleet_cw.settle_claims(&net);
        }
        assert!(
            fleet_cw.z[c_cw].abs() < cw_z.abs() - 1.0,
            "{side:?}: turning car must yield before occupied contract crosswalk (z={:.2}, cw_z={cw_z:.2})",
            fleet_cw.z[c_cw]
        );
        // Clear the crosswalk and verify car completes the turn.
        let empty_grid = Grid::new(PERSON_CELL_M);
        for step in (5 * 60 + 1)..=(14 * 60) {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 51,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_cw.sense(&net, &[], &[], &empty_grid, &[]);
            fleet_cw.act(&ctx, FIXED_STEP_S, &mut rng_cw, step);
            fleet_cw.settle_claims(&net);
        }
        assert_eq!(fleet_cw.cars[c_cw].lane, exit_lane, "{side:?}: car must complete turn after crosswalk clears");

        // Part B: Cyclist crossing `yields_to_crossbikes` holds turning motor vehicle until cyclist passes!
        let mut fleet_cb = Fleet::default();
        let mut rng_cb = Mulberry32::new(52);
        let c_car = spawn_sedan(&mut fleet_cb, &net, app_lane, 32.0, 7.0, 52);
        let c_bike = fleet_cb
            .spawn_kind(&net, bike_l, 22.0, 5.0, KIND_BICYCLE, 53)
            .expect("spawn cyclist on crossbike track");
        let mut car_held_for_bike = false;
        for step in 1..=(14 * 60) {
            let ctx = StepCtx {
                net: &net,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 52,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_cb.sense(&net, &[], &[], &empty_grid, &[]);
            fleet_cb.act(&ctx, FIXED_STEP_S, &mut rng_cb, step);
            fleet_cb.settle_claims(&net);
            if fleet_cb.x[c_bike] <= 54.0 && fleet_cb.cars[c_car].lane == app_lane && fleet_cb.cars[c_car].speed < 2.0 {
                car_held_for_bike = true;
            }
            let p_car = (fleet_cb.x[c_car], fleet_cb.z[c_car], fleet_cb.yaw[c_car], fleet_cb.cars[c_car].len, fleet_cb.cars[c_car].wid);
            let p_bike = (fleet_cb.x[c_bike], fleet_cb.z[c_bike], fleet_cb.yaw[c_bike], fleet_cb.cars[c_bike].len, fleet_cb.cars[c_bike].wid);
            assert_eq!(geom::obb_penetration(p_car, p_bike), 0.0, "{side:?}: crossbike overlap at step {step}");
        }
        assert!(car_held_for_bike, "{side:?}: turning car must yield while cyclist crosses crossbike band");
        assert_eq!(fleet_cb.cars[c_car].lane, exit_lane, "{side:?}: car must complete turn after crossbike clears");
    }
}

#[test]
fn turbo_no_lane_change_zones_and_twltl_no_through_rht_and_lht() {
    let (timing, dims) = sim_standards();
    let walkers = Grid::new(PERSON_CELL_M);
    let w = dims.state_lane_m;

    for side in [DrivingSide::Right, DrivingSide::Left] {
        let s = side.sign();

        // Part A: Turbo roundabout / solid-gore `no_lane_change_zones` blocks passing lane changes!
        let build_corridor = |solid_zone: Vec<[f64; 2]>| -> StreetContract {
            let mut slow = mk_lane(1, 1, vec![[0.0, 0.0, 0.0], [260.0, 0.0, 0.0]], w, 14.0);
            slow.left_change_legal = side == DrivingSide::Right;
            slow.right_change_legal = side == DrivingSide::Left;
            slow.in_roundabout = !solid_zone.is_empty();
            slow.roundabout_id = (!solid_zone.is_empty()).then_some(88);
            slow.no_lane_change_zones = solid_zone;

            let mut pass = mk_lane(2, 1, vec![[0.0, 0.0, -w * s], [260.0, 0.0, -w * s]], w, 14.0);
            pass.left_change_legal = side == DrivingSide::Left;
            pass.right_change_legal = side == DrivingSide::Right;

            let cont1 = mk_lane(3, 2, vec![[260.0, 0.0, 0.0], [400.0, 0.0, 0.0]], w, 14.0);
            let cont2 = mk_lane(4, 2, vec![[260.0, 0.0, -w * s], [400.0, 0.0, -w * s]], w, 14.0);
            StreetContract {
                driving_side: side,
                rulebook_id: format!("turbo-{side:?}"),
                traffic_graph: TrafficGraph {
                    lanes: vec![slow, pass, cont1, cont2],
                    ..Default::default()
                },
                ..Default::default()
            }
        };

        // 1) With `no_lane_change_zones = [[0.0, 260.0]]` -> fast follower CANNOT change lanes!
        let mut net_solid = Network::new(timing.clone());
        let ids_solid = net_solid.add_contract(&build_corridor(vec![[0.0, 260.0]]), &dims);
        let l1 = ids_solid[&1];
        let mut fleet_solid = Fleet::default();
        let mut rng_s = Mulberry32::new(61);
        let c_slow = spawn_sedan(&mut fleet_solid, &net_solid, l1, 64.0, 5.0, 61);
        fleet_solid.cars[c_slow].max_speed = 5.0;
        let c_fast = spawn_sedan(&mut fleet_solid, &net_solid, l1, 46.0, 5.0, 62);
        fleet_solid.cars[c_fast].max_speed = 13.0;
        for step in 1..=600 {
            let ctx = StepCtx {
                net: &net_solid,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 61,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_solid.sense(&net_solid, &[], &[], &walkers, &[]);
            fleet_solid.act(&ctx, FIXED_STEP_S, &mut rng_s, step);
            fleet_solid.settle_claims(&net_solid);
            assert_eq!(
                fleet_solid.cars[c_fast].lane, l1,
                "{side:?}: vehicle must NEVER change lanes inside no_lane_change_zones"
            );
        }
        assert_eq!(fleet_solid.stats.passes_started, 0);

        // 2) Same corridor WITHOUT `no_lane_change_zones` -> passes cleanly (proves the zone itself blocked it).
        let mut net_open = Network::new(timing.clone());
        let ids_open = net_open.add_contract(&build_corridor(vec![]), &dims);
        let o1 = ids_open[&1];
        let o2 = ids_open[&2];
        let mut fleet_open = Fleet::default();
        let mut rng_o = Mulberry32::new(61);
        let cs = spawn_sedan(&mut fleet_open, &net_open, o1, 64.0, 5.0, 61);
        fleet_open.cars[cs].max_speed = 5.0;
        let cf = spawn_sedan(&mut fleet_open, &net_open, o1, 46.0, 5.0, 62);
        fleet_open.cars[cf].max_speed = 13.0;
        for step in 1..=600 {
            let ctx = StepCtx {
                net: &net_open,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 61,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_open.sense(&net_open, &[], &[], &walkers, &[]);
            fleet_open.act(&ctx, FIXED_STEP_S, &mut rng_o, step);
            fleet_open.settle_claims(&net_open);
        }
        assert_eq!(fleet_open.cars[cf].lane, o2, "{side:?}: open dashed lane must allow passing");

        // Part B: TWLTL (`LaneRole::TwoWayLeftTurn`) — continuous through travel is prohibited; only turns allowed!
        let mut twltl_a = mk_lane(10, 10, vec![[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]], w, 10.0);
        twltl_a.kind = StripKind::TwoWayLeftTurn;
        twltl_a.role = ContractLaneRole::TwoWayLeftTurn;
        let mut twltl_b = mk_lane(11, 11, vec![[60.0, 0.0, 0.0], [120.0, 0.0, 0.0]], w, 10.0);
        twltl_b.kind = StripKind::TwoWayLeftTurn;
        twltl_b.role = ContractLaneRole::TwoWayLeftTurn;
        let turn_exit = mk_lane(12, 12, vec![[60.0, 0.0, 0.0], [60.0, 0.0, -60.0 * s]], w, 10.0);
        let median_tm = if side == DrivingSide::Right { TurnMovement::Left } else { TurnMovement::Right };

        let tw_contract = StreetContract {
            driving_side: side,
            rulebook_id: format!("twltl-{side:?}"),
            traffic_graph: TrafficGraph {
                lanes: vec![twltl_a, twltl_b, turn_exit],
                turn_arcs: vec![
                    mk_arc(20, 1, 10, 11, TurnMovement::Through, vec![[60.0, 0.0, 0.0], [62.0, 0.0, 0.0]]),
                    mk_arc(21, 1, 10, 12, median_tm, vec![[60.0, 0.0, 0.0], [60.0, 0.0, -4.0 * s]]),
                ],
                ..Default::default()
            },
            ..Default::default()
        };
        let mut net_tw = Network::new(timing.clone());
        let tw_ids = net_tw.add_contract(&tw_contract, &dims);
        let ta = tw_ids[&10];
        let tb = tw_ids[&11];
        let te = tw_ids[&12];
        assert_eq!(net_tw.lanes[ta as usize].role, LaneRole::TwoWayLeftTurn);
        assert!(!LaneRole::TwoWayLeftTurn.allows(Movement::Through));
        let through_link = net_tw.lanes[ta as usize].links.iter().find(|l| l.to == tb).unwrap();
        assert!(!through_link.legal && !through_link.drivable, "{side:?}: TWLTL through continuation must be blocked");

        let mut fleet_tw = Fleet::default();
        let mut rng_tw = Mulberry32::new(65);
        let ct = spawn_sedan(&mut fleet_tw, &net_tw, ta, 35.0, 7.0, 65);
        for step in 1..=600 {
            let ctx = StepCtx {
                net: &net_tw,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 65,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_tw.sense(&net_tw, &[], &[], &walkers, &[]);
            fleet_tw.act(&ctx, FIXED_STEP_S, &mut rng_tw, step);
            fleet_tw.settle_claims(&net_tw);
            assert_ne!(fleet_tw.cars[ct].lane, tb, "{side:?}: car must NEVER use TWLTL for continuous through travel");
        }
        assert_eq!(fleet_tw.cars[ct].lane, te, "{side:?}: car in TWLTL must exit via legal turn");
    }
}

#[test]
fn rail_gate_15ft_hold_keep_clear_box_and_ramp_meter_rht_and_lht() {
    let (timing, dims) = sim_standards();
    let walkers = Grid::new(PERSON_CELL_M);

    for side in [DrivingSide::Right, DrivingSide::Left] {
        // 1. RailGate (CA MUTCD 15 ft = 4.572 m stop bar setback):
        let setback_15ft = 4.572;
        let mut rail_in = mk_lane(1, 1, vec![[0.0, 0.0, 0.0], [80.0, 0.0, 0.0]], 3.6, 11.0);
        rail_in.approach_control = ApproachControl::RailGate {
            crossing_id: 90,
            stop_offset_m: setback_15ft,
        };
        let rail_out = mk_lane(2, 2, vec![[80.0, 0.0, 0.0], [160.0, 0.0, 0.0]], 3.6, 11.0);
        let rail_contract = StreetContract {
            driving_side: side,
            rulebook_id: format!("rail-{side:?}"),
            traffic_graph: TrafficGraph {
                lanes: vec![rail_in, rail_out],
                turn_arcs: vec![mk_arc(10, 90, 1, 2, TurnMovement::Through, vec![[80.0, 0.0, 0.0], [82.0, 0.0, 0.0]])],
                rail_crossings: vec![RailCrossingControl {
                    id: 90,
                    junction_id: 90,
                    rail_corridor_id: 900,
                    center_xz: [80.0, 0.0],
                    stop_line_setback_m: setback_15ft,
                    controlled_lane_ids: vec![1],
                    gate_posts_3d: vec![[76.0, 0.0, 3.0]],
                    track_polygon_2d: vec![[78.0, -5.0], [82.0, -5.0], [82.0, 5.0], [78.0, 5.0]],
                    cycle_s: 24.0,
                    warning_s: 3.0,
                    active_s: 5.0,
                }],
                ..Default::default()
            },
            ..Default::default()
        };
        let mut net_rail = Network::new(timing.clone());
        let r_ids = net_rail.add_contract(&rail_contract, &dims);
        let r_in = r_ids[&1];
        let r_out = r_ids[&2];
        assert_eq!(net_rail.rail_gate_phase(90, 1.0), RailGatePhase::Warning);
        assert_eq!(net_rail.rail_gate_phase(90, 5.0), RailGatePhase::Active);
        assert_eq!(net_rail.rail_gate_phase(90, 10.0), RailGatePhase::Clear);

        let mut fleet_rail = Fleet::default();
        let mut rng_r = Mulberry32::new(71);
        let cr = spawn_sedan(&mut fleet_rail, &net_rail, r_in, 50.0, 9.0, 71);
        let mut stopped_at_gate = false;
        for step in 1..=(16 * 60) {
            let time = step as f64 * FIXED_STEP_S;
            let ctx = StepCtx {
                net: &net_rail,
                time,
                seed_int: 71,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_rail.sense(&net_rail, &[], &[], &walkers, &[]);
            fleet_rail.act(&ctx, FIXED_STEP_S, &mut rng_r, step);
            fleet_rail.settle_claims(&net_rail);
            if time < 8.0 {
                let front_rem = 80.0 - (fleet_rail.cars[cr].arc + fleet_rail.cars[cr].len * 0.5);
                assert!(
                    fleet_rail.cars[cr].lane == r_in && front_rem >= setback_15ft - 0.05,
                    "{side:?}: car must hold >= 15 ft (4.572 m) before closed rail gate at t={time:.2}s (rem={front_rem:.3})"
                );
                if fleet_rail.cars[cr].speed <= STALL_SPEED_MS {
                    stopped_at_gate = true;
                }
            }
        }
        assert!(stopped_at_gate, "{side:?}: car must come to a full stop before active rail gate");
        assert_eq!(fleet_rail.cars[cr].lane, r_out, "{side:?}: car must cross once rail gate clears");

        // 2. KeepClearBox: car holds outside yellow box when downstream exit lacks `exit_clearance_m` (6.5 m),
        // then enters once downstream space opens up!
        let kcb_in = mk_lane(1, 1, vec![[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]], 3.6, 10.0);
        let kcb_out = mk_lane(2, 2, vec![[60.0, 0.0, 0.0], [140.0, 0.0, 0.0]], 3.6, 10.0);
        let kcb_out2 = mk_lane(3, 3, vec![[140.0, 0.0, 0.0], [220.0, 0.0, 0.0]], 3.6, 10.0);
        let kcb_contract = StreetContract {
            driving_side: side,
            rulebook_id: format!("kcb-{side:?}"),
            traffic_graph: TrafficGraph {
                lanes: vec![kcb_in, kcb_out, kcb_out2],
                turn_arcs: vec![
                    mk_arc(10, 40, 1, 2, TurnMovement::Through, vec![[60.0, 0.0, 0.0], [62.0, 0.0, 0.0]]),
                    mk_arc(11, 41, 2, 3, TurnMovement::Through, vec![[140.0, 0.0, 0.0], [142.0, 0.0, 0.0]]),
                ],
                keep_clear_boxes: vec![KeepClearBox {
                    id: 400,
                    junction_id: Some(40),
                    level_id: 0,
                    polygon_2d: vec![[54.0, -4.0], [66.0, -4.0], [66.0, 4.0], [54.0, 4.0]],
                    lane_ids: vec![1],
                    exit_clearance_m: 6.5,
                }],
                ..Default::default()
            },
            ..Default::default()
        };
        let mut net_kcb = Network::new(timing.clone());
        let k_ids = net_kcb.add_contract(&kcb_contract, &dims);
        let k_in = k_ids[&1];
        let k_out = k_ids[&2];

        let mut fleet_kcb = Fleet::default();
        let mut rng_k = Mulberry32::new(72);
        let c_app = spawn_sedan(&mut fleet_kcb, &net_kcb, k_in, 26.0, 8.0, 72);
        // Stopped downstream blocker at x = 70.0 (arc = 10.0 on k_out, rear bumper at x = 67.75,
        // leaving only 1.75 m past box exit x = 66.0, strictly < exit_clearance_m = 6.5 m!).
        let c_blk = spawn_sedan(&mut fleet_kcb, &net_kcb, k_out, 10.0, 0.0, 73);
        fleet_kcb.cars[c_blk].max_speed = 0.0;
        fleet_kcb.cars[c_blk].parked = true;

        for step in 1..=(6 * 60) {
            let ctx = StepCtx {
                net: &net_kcb,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 72,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_kcb.sense(&net_kcb, &[], &[], &walkers, &[]);
            fleet_kcb.act(&ctx, FIXED_STEP_S, &mut rng_k, step);
            fleet_kcb.settle_claims(&net_kcb);
            let nose_x = fleet_kcb.x[c_app] + fleet_kcb.cars[c_app].len * 0.5;
            assert!(
                fleet_kcb.cars[c_app].lane == k_in && nose_x <= 54.05,
                "{side:?}: car must hold strictly outside KeepClearBox [54..66] while exit blocked (nose_x={nose_x:.2})"
            );
        }
        assert!(fleet_kcb.cars[c_app].speed <= STALL_SPEED_MS);
        // Move downstream blocker forward so >= 12 m exit space opens past x = 66.0 -> car enters and crosses!
        fleet_kcb.cars[c_blk].parked = false;
        fleet_kcb.cars[c_blk].max_speed = 10.0;
        fleet_kcb.place(&net_kcb, c_blk, k_out, 30.0, 8.0);
        for step in (6 * 60 + 1)..=(16 * 60) {
            let ctx = StepCtx {
                net: &net_kcb,
                time: step as f64 * FIXED_STEP_S,
                seed_int: 72,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_kcb.sense(&net_kcb, &[], &[], &walkers, &[]);
            fleet_kcb.act(&ctx, FIXED_STEP_S, &mut rng_k, step);
            fleet_kcb.settle_claims(&net_kcb);
        }
        assert_eq!(fleet_kcb.cars[c_app].lane, k_out, "{side:?}: car must cross KeepClearBox once exit clears");

        // 3. RampMeter: releases strictly 1 car per green cycle (`green_s = 2.0`, `red_s = 4.0`, `cars_per_green = 1`),
        // holding the second car behind `stop_s = 40.0` until Cycle 1 begins at t = 6.0 s!
        let mut ramp = mk_lane(1, 1, vec![[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], 3.6, 14.0);
        ramp.kind = StripKind::Ramp;
        ramp.approach_control = ApproachControl::RampMeter {
            meter_id: 55,
            stop_offset_m: 60.0,
        };
        let mainline = mk_lane(2, 2, vec![[100.0, 0.0, 0.0], [240.0, 0.0, 0.0]], 3.6, 20.0);
        let meter_contract = StreetContract {
            driving_side: side,
            rulebook_id: format!("meter-{side:?}"),
            traffic_graph: TrafficGraph {
                lanes: vec![ramp, mainline],
                turn_arcs: vec![mk_arc(10, 55, 1, 2, TurnMovement::Through, vec![[100.0, 0.0, 0.0], [102.0, 0.0, 0.0]])],
                ramp_meters: vec![RampMeterSpec {
                    id: 55,
                    corridor_id: 1,
                    lane_ids: vec![1],
                    stop_s: 40.0,
                    stop_pos_3d: [40.0, 0.0, 0.0],
                    green_s: 2.0,
                    red_s: 4.0,
                    cars_per_green: 1,
                    hov_bypass_lane_id: None,
                }],
                ..Default::default()
            },
            ..Default::default()
        };
        let mut net_m = Network::new(timing.clone());
        let m_ids = net_m.add_contract(&meter_contract, &dims);
        let ramp_l = m_ids[&1];
        assert!(matches!(
            net_m.lanes[ramp_l as usize].control,
            ControlKind::RampMeter { meter_id: 55, .. }
        ));

        let mut fleet_m = Fleet::default();
        let mut rng_m = Mulberry32::new(75);
        // Two cars queued right behind `stop_s = 40.0`:
        let cm0 = spawn_sedan(&mut fleet_m, &net_m, ramp_l, 37.5, 0.0, 75);
        let cm1 = spawn_sedan(&mut fleet_m, &net_m, ramp_l, 30.0, 0.0, 76);

        let mut c0_crossed_in_cycle0 = false;
        let mut c1_held_before_cycle1 = true;
        let mut c1_crossed_in_cycle1 = false;
        for step in 1..=(10 * 60) {
            let time = step as f64 * FIXED_STEP_S;
            let ctx = StepCtx {
                net: &net_m,
                time,
                seed_int: 75,
                homing_focus: None,
                visible: &|_, _| true,
                landing_clear: &|_| true,
            };
            fleet_m.sense(&net_m, &[], &[], &walkers, &[]);
            fleet_m.act(&ctx, FIXED_STEP_S, &mut rng_m, step);
            fleet_m.settle_claims(&net_m);

            if time < 6.0 {
                if fleet_m.cars[cm0].arc > 44.0 {
                    c0_crossed_in_cycle0 = true;
                }
                let c1_nose = fleet_m.cars[cm1].arc + fleet_m.cars[cm1].len * 0.5;
                if c1_nose > 40.05 {
                    c1_held_before_cycle1 = false;
                }
            } else if fleet_m.cars[cm1].arc > 44.0 {
                c1_crossed_in_cycle1 = true;
            }
        }
        assert!(c0_crossed_in_cycle0, "{side:?}: Cycle 0 green must release Car 0 past stop_s=40");
        assert!(c1_held_before_cycle1, "{side:?}: cars_per_green=1 must hold Car 1 behind stop_s=40 until Cycle 1 (t>=6s)");
        assert!(c1_crossed_in_cycle1, "{side:?}: Cycle 1 green must release Car 1 past stop_s=40");
    }
}
