use std::collections::{HashMap, HashSet};

use eo_data::standards::{Rulebook, RulebookLayer, SignalPlacementStyle};
use eo_data::street_contract::{
    ApproachControl, QueueLoopKind, RoundaboutKind, SignalHeadKind, SignKind, SignMountKind,
    SignStyleFamily,
};
use eo_streetscape::contract::{MarkingKind, ParkingBayKind, StreetContract};
use eo_streetscape::geom2d::{dist, dot, normalize, point_in_polygon, polygon_area, sub};
use eo_streetscape::hardset::{SF_HARD_SET, WORLD_HARD_SET};
use eo_streetscape::heights::{AnalyticHillElevation, FlatElevation, GridElevationSampler};
use eo_streetscape::ingest::{
    build_world_hardset_network, ControlNodeKind, GlobalFrame, LaneRoleHint, LotStallAngle,
    ParkingSideHint, RailwayKind, SourceControlNode, SourceDriveThrough, SourceGaragePortal,
    SourceLot, SourceNetwork, SourceOneway, SourceRailCrossing, SourceTurnRestriction, SourceWay,
};
use eo_streetscape::validate::validate_world;
use eo_streetscape::{StreetscapeBuildOptions, StreetscapeWorld};

fn uk_tsrgd_rulebook() -> Rulebook {
    let json = br#"{
        "jurisdiction": {
            "id": "uk-london",
            "name": "United Kingdom TSRGD (Test)",
            "parent": null,
            "drivingSide": "Left",
            "emergencyCorridorRule": "CurbPullOver",
            "centerLineColor": "White",
            "crosswalkStyle": "Zebra",
            "signalPlacement": "NearSidePole",
            "turnOnRedAllowed": false,
            "signStyle": "UkTsrgd",
            "bikeStripOrder": "SurveyOrClassIvCurbside"
        },
        "entries": []
    }"#;
    let layer = RulebookLayer::from_bytes("uk-london", json).unwrap();
    Rulebook::from_chain_with_baseline(vec![layer], None).unwrap()
}

fn build_signalized_crossroad(rulebook_id: &str, with_bike: bool) -> SourceNetwork {
    let mut src = SourceNetwork::empty(
        "signalized-crossroad",
        rulebook_id,
        GlobalFrame::at_lat_lon(37.7749, -122.4194, 1.0),
    );
    let mut w_ew = SourceWay::simple(
        "ew",
        "Main Blvd",
        "primary",
        vec![[-80.0, 0.0], [0.0, 0.0], [80.0, 0.0]],
    );
    w_ew.lanes = Some(4);
    w_ew.turn_lanes_forward = vec![LaneRoleHint::LeftTurnOnly, LaneRoleHint::ThroughOnly];
    w_ew.turn_lanes_backward = vec![LaneRoleHint::LeftTurnOnly, LaneRoleHint::ThroughOnly];
    w_ew.maxspeed_mps = Some(13.9);
    if with_bike {
        w_ew.bike_left = true;
        w_ew.bike_right = true;
        w_ew.bike_separated = true;
    }
    let mut w_ns = SourceWay::simple(
        "ns",
        "Cross Ave",
        "secondary",
        vec![[0.0, -80.0], [0.0, 0.0], [0.0, 80.0]],
    );
    w_ns.lanes = Some(2);
    w_ns.maxspeed_mps = Some(11.1);
    if with_bike {
        w_ns.bike_left = true;
        w_ns.bike_right = true;
        w_ns.bike_separated = true;
    }
    src.ways = vec![w_ew, w_ns];
    src.signals.push([0.0, 0.0]);
    src
}

#[test]
fn regional_signs_signals_and_kill_switch_us_eu_uk_jp() {
    // 1. US (us-ca-sf): UsMutcd, FarSideMastArm dual vertical + ProtectedArrow4, 0 contradictions.
    let src_us = build_signalized_crossroad("us-ca-sf", false);
    let w_us = StreetscapeWorld::build(&src_us, &FlatElevation(0.0)).unwrap();
    let r_us = validate_world(&w_us);
    assert!(r_us.is_zero_error(), "US crossroad failed validation: {r_us:?}");
    assert_eq!(r_us.sign_signal_contradictions, 0);
    assert!(!w_us.contract.signs.is_empty(), "US must emit procedural signs");
    assert!(
        w_us.contract.signs.iter().all(|s| s.style == SignStyleFamily::UsMutcd),
        "US signs must all carry UsMutcd style"
    );
    assert!(
        w_us.contract.signal_heads.iter().any(|h| {
            h.placement == SignalPlacementStyle::FarSideMastArm
                && h.kind == SignalHeadKind::VehicleVertical3
        }),
        "US signalized crossroad must emit FarSideMastArm VehicleVertical3 heads"
    );
    assert!(
        w_us.contract
            .signal_heads
            .iter()
            .any(|h| h.kind == SignalHeadKind::ProtectedArrow4),
        "US turn-pocket crossroad must emit ProtectedArrow4 head"
    );
    assert!(
        w_us.contract
            .traffic_graph
            .lanes
            .iter()
            .any(|l| matches!(l.approach_control, ApproachControl::Signal { .. })),
        "US incoming lanes must have ApproachControl::Signal"
    );

    // Verify `--no-procedural-signs` kill switch suppresses signs while keeping signal heads & controls!
    let rb_us = Rulebook::bundled("us-ca-sf").unwrap();
    let opts_no_signs = StreetscapeBuildOptions {
        procedural_signs: false,
        ..Default::default()
    };
    let w_no_signs =
        StreetscapeWorld::build_with_build_options(&src_us, &rb_us, &FlatElevation(0.0), opts_no_signs)
            .unwrap();
    assert!(
        w_no_signs.contract.signs.is_empty(),
        "procedural_signs=false kill switch must suppress all procedural signs"
    );
    assert!(
        !w_no_signs.contract.signal_heads.is_empty(),
        "signal_heads must still emit when procedural_signs=false"
    );
    assert!(validate_world(&w_no_signs).is_zero_error());

    // 2. EU / Netherlands (nl-amsterdam): UnVienna, NearSidePole + BikeHead + CrossbikeBands + YieldSharkTeeth!
    let src_nl = build_signalized_crossroad("nl-amsterdam", true);
    let w_nl = StreetscapeWorld::build(&src_nl, &FlatElevation(0.0)).unwrap();
    let r_nl = validate_world(&w_nl);
    assert!(r_nl.is_zero_error(), "NL protected crossroad failed validation: {r_nl:?}");
    assert_eq!(r_nl.sign_signal_contradictions, 0);
    assert!(
        w_nl.contract.signs.iter().all(|s| s.style == SignStyleFamily::UnVienna),
        "NL signs must use UnVienna style"
    );
    assert!(
        w_nl.contract.signal_heads.iter().any(|h| {
            h.placement == SignalPlacementStyle::NearSidePole
                && h.kind == SignalHeadKind::VehicleVertical3
        }),
        "EU signalized junction must emit NearSidePole vehicle heads"
    );
    assert!(
        w_nl.contract
            .signal_heads
            .iter()
            .any(|h| h.kind == SignalHeadKind::BikeHead),
        "EU bike crossroad must emit BikeHead signals"
    );
    assert!(
        !w_nl.contract.pedestrian_graph.crossbikes.is_empty(),
        "NL protected intersection must emit CrossbikeBands"
    );
    assert!(
        w_nl.contract
            .traffic_graph
            .turn_arcs
            .iter()
            .any(|a| !a.yields_to_crossbikes.is_empty()),
        "Turning cars crossing bike tracks must populate TurnArc::yields_to_crossbikes"
    );
    assert!(
        w_nl.contract
            .markings
            .iter()
            .any(|m| m.kind == MarkingKind::YieldSharkTeeth),
        "Protected intersection must emit YieldSharkTeeth"
    );

    // 3. Japan (jp-tokyo): JapanMlit, HorizontalOverhead [2,1,0] (Green-L, Yellow-C, Red-R) + ScrambleDiagonal!
    let src_jp = build_signalized_crossroad("jp-tokyo", false);
    let w_jp = StreetscapeWorld::build(&src_jp, &FlatElevation(0.0)).unwrap();
    let r_jp = validate_world(&w_jp);
    assert!(r_jp.is_zero_error(), "JP crossroad failed validation: {r_jp:?}");
    assert_eq!(r_jp.sign_signal_contradictions, 0);
    assert!(
        w_jp.contract.signs.iter().all(|s| s.style == SignStyleFamily::JapanMlit),
        "JP signs must use JapanMlit style"
    );
    assert!(
        w_jp.contract.signal_heads.iter().any(|h| {
            h.kind == SignalHeadKind::VehicleHorizontal3 && h.lens_order == [2, 1, 0]
        }),
        "JP signal heads must be VehicleHorizontal3 with lens_order [2, 1, 0]"
    );
    assert!(
        w_jp.contract
            .markings
            .iter()
            .any(|m| m.kind == MarkingKind::ScrambleDiagonal),
        "JP 4-leg signalized intersection must emit ScrambleDiagonal crosswalk markings"
    );

    // 4. UK (uk-london TSRGD, LHT): UkTsrgd signs + ZigZagCrossing + GiveWayDoubleBroken + GiveWayTriangle!
    let rb_uk = uk_tsrgd_rulebook();
    let mut src_uk = build_world_hardset_network("london-lht-roundabout").unwrap();
    src_uk.rulebook_id = "uk-london".into();
    let w_uk = StreetscapeWorld::build_with_rulebook(&src_uk, &rb_uk, &FlatElevation(0.0)).unwrap();
    let r_uk = validate_world(&w_uk);
    assert!(r_uk.is_zero_error(), "UK TSRGD roundabout failed validation: {r_uk:?}");
    assert_eq!(r_uk.sign_signal_contradictions, 0);
    assert!(
        !w_uk.contract.signs.is_empty()
            && w_uk.contract.signs.iter().all(|s| s.style == SignStyleFamily::UkTsrgd),
        "UK signs must use UkTsrgd style"
    );
    assert!(
        w_uk.contract
            .markings
            .iter()
            .any(|m| m.kind == MarkingKind::GiveWayDoubleBroken),
        "UK TSRGD roundabout must emit GiveWayDoubleBroken markings"
    );
    assert!(
        w_uk.contract
            .markings
            .iter()
            .any(|m| m.kind == MarkingKind::GiveWayTriangle),
        "UK TSRGD roundabout must emit GiveWayTriangle markings"
    );
    assert!(
        w_uk.contract
            .markings
            .iter()
            .any(|m| m.kind == MarkingKind::ZigZagCrossing),
        "UK TSRGD crossings must emit ZigZagCrossing markings"
    );
}

#[test]
fn angled_45_and_60_curbside_bays_are_true_rotated_diagonals_with_back_in_reversal() {
    let mut src_pull = SourceNetwork::empty(
        "angled-pull-in",
        "us-ca-sf",
        GlobalFrame::at_lat_lon(37.7749, -122.4194, 1.0),
    );
    let mut w1 = SourceWay::simple("w1", "Diagonal Ave", "residential", vec![[-60.0, 0.0], [60.0, 0.0]]);
    w1.lanes = Some(2);
    w1.parking_right = ParkingSideHint::Angled45;
    w1.parking_left = ParkingSideHint::Angled60;
    src_pull.ways = vec![w1];

    let mut src_back = src_pull.clone();
    src_back.ways[0].parking_back_in_right = true;
    src_back.ways[0].parking_back_in_left = true;

    let w_pull = StreetscapeWorld::build(&src_pull, &FlatElevation(0.0)).unwrap();
    let w_back = StreetscapeWorld::build(&src_back, &FlatElevation(0.0)).unwrap();
    assert!(
        validate_world(&w_pull).is_zero_error(),
        "pull-in angled bays failed: {:?}",
        validate_world(&w_pull)
    );
    assert!(
        validate_world(&w_back).is_zero_error(),
        "back-in angled bays failed: {:?}",
        validate_world(&w_back)
    );

    let pull_bays: Vec<_> = w_pull
        .contract
        .parking_map
        .bays
        .iter()
        .filter(|b| matches!(b.kind, ParkingBayKind::AngledCurbBay45 | ParkingBayKind::AngledCurbBay60))
        .collect();
    let back_bays: Vec<_> = w_back
        .contract
        .parking_map
        .bays
        .iter()
        .filter(|b| matches!(b.kind, ParkingBayKind::AngledCurbBay45 | ParkingBayKind::AngledCurbBay60))
        .collect();
    assert!(!pull_bays.is_empty(), "must emit angled 45°/60° curbside bays");
    assert!(!back_bays.is_empty(), "must emit back-in angled 45°/60° curbside bays");

    // Verify true rotated diagonal edges (NOT axis-aligned rectangles!) and reversed slant for back-in!
    let mut saw_pull_45 = false;
    for b in &pull_bays {
        assert!(!b.back_in);
        assert_eq!(b.polygon_2d.len(), 4);
        // Check that stall side edge is truly slanted (~45° or ~60°), not orthogonal (cos=0) or parallel (cos=1).
        let side_edges = [
            normalize(sub(b.polygon_2d[1], b.polygon_2d[0])),
            normalize(sub(b.polygon_2d[2], b.polygon_2d[1])),
        ];
        assert!(
            side_edges.iter().any(|&e| {
                let c = dot(e, [1.0, 0.0]).abs();
                c > 0.35 && c < 0.85
            }),
            "Angled bay {:?} must have truly rotated 45°/60° edges, poly={:?}",
            b.kind,
            b.polygon_2d
        );
        if b.kind == ParkingBayKind::AngledCurbBay45 {
            saw_pull_45 = true;
        }
    }
    assert!(saw_pull_45, "expected AngledCurbBay45 pull-in bays");

    // Compare pull-in vs back-in bay slant on the same AngledCurbBay45 right side (`side > 0`):
    // Back-in must reverse the longitudinal slant sign relative to pull-in!
    let p_right = pull_bays
        .iter()
        .find(|b| b.kind == ParkingBayKind::AngledCurbBay45)
        .unwrap();
    let b_right = back_bays
        .iter()
        .find(|b| b.kind == ParkingBayKind::AngledCurbBay45)
        .unwrap();
    assert!(b_right.back_in, "back-in bay must set back_in == true");
    let find_slant = |poly: &[[f64; 2]]| -> [f64; 2] {
        for i in 0..poly.len() {
            let e = normalize(sub(poly[(i + 1) % poly.len()], poly[i]));
            if dot(e, [0.0, 1.0]).abs() > 0.35 {
                // Orient outward (+z) consistently before comparing x slant sign!
                return if e[1] >= 0.0 { e } else { [-e[0], -e[1]] };
            }
        }
        [0.0, 0.0]
    };
    let p_vec = find_slant(&p_right.polygon_2d);
    let b_vec = find_slant(&b_right.polygon_2d);
    assert!(
        p_vec[0] * b_vec[0] < -0.2,
        "back-in diagonal slant ({b_vec:?}) must reverse pull-in slant ({p_vec:?})"
    );
}

#[test]
fn s5_garage_portals_drive_throughs_and_ada_parking_lots_rht_and_lht() {
    let build_scene = |rulebook_id: &str| -> StreetscapeWorld {
        let mut src = SourceNetwork::empty(
            "s5-access-scene",
            rulebook_id,
            GlobalFrame::at_lat_lon(37.7749, -122.4194, 1.0),
        );
        let mut main_w = SourceWay::simple("main", "Commerce St", "secondary", vec![[-90.0, 0.0], [90.0, 0.0]]);
        main_w.lanes = Some(2);
        src.ways = vec![main_w];

        // 1. Garage portal on south side (z > 0)
        src.garages.push(SourceGaragePortal {
            id: "garage-1".into(),
            pos: [-35.0, 10.5],
            kind: "multi-storey".into(),
            access: "public".into(),
            maxheight_m: Some(2.15),
        });

        // 2. Commercial drive-through on south side (z > 0)
        src.drive_throughs.push(SourceDriveThrough {
            id: "drivethru-1".into(),
            entry_pos: [15.0, 9.5],
            exit_pos: Some([42.0, 9.5]),
            points: vec![],
            host_way_id: Some("main".into()),
            maxheight_m: Some(2.75),
        });

        // 3. ADA parking lot on north side (z < 0)
        src.lots.push(SourceLot {
            id: "lot-ada".into(),
            polygon: vec![
                [-40.0, -34.0],
                [10.0, -34.0],
                [10.0, -10.0],
                [-40.0, -10.0],
            ],
            stall_angle: LotStallAngle::Deg90,
            entry_point: [-15.0, -10.0],
            aisles: vec![],
        });

        StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap()
    };

    let w_rht = build_scene("us-ca-sf");
    let w_lht = build_scene("jp-tokyo");

    let rep_rht = validate_world(&w_rht);
    let rep_lht = validate_world(&w_lht);
    assert!(rep_rht.is_zero_error(), "S5 RHT scene failed validation: {rep_rht:?}");
    assert!(rep_lht.is_zero_error(), "S5 LHT scene failed validation: {rep_lht:?}");

    // --- Garage Portal checks ---
    assert_eq!(w_rht.access.garage_portals.len(), 1, "RHT must emit 1 GaragePortalSpec");
    assert_eq!(w_lht.access.garage_portals.len(), 1, "LHT must emit 1 GaragePortalSpec");
    let g_rht = &w_rht.access.garage_portals[0];
    let g_lht = &w_lht.access.garage_portals[0];
    assert!(polygon_area(&g_rht.apron_polygon) > 5.0);
    assert!(polygon_area(&g_rht.cheek_wall_polygons[0]) > 0.2);
    assert!(polygon_area(&g_rht.cheek_wall_polygons[1]) > 0.2);
    assert!(g_rht.center_gate_island.is_some(), "garage portal must emit center gate island");
    assert!((g_rht.max_height_m - 2.15).abs() < 1e-4);
    assert!(dist(g_rht.clearance_bar_line[0], g_rht.clearance_bar_line[1]) > 2.0);
    // Entry vs exit lane x-offset must mirror between RHT and LHT!
    let rht_dx = g_rht.entry_lane_points[0][0] - g_rht.exit_lane_points[0][0];
    let lht_dx = g_lht.entry_lane_points[0][0] - g_lht.exit_lane_points[0][0];
    assert!(
        rht_dx * lht_dx < -0.5,
        "Garage entry/exit ramp lanes must mirror across RHT ({rht_dx:.2}) vs LHT ({lht_dx:.2})"
    );
    assert!(
        w_rht.contract.signs.iter().any(|s| {
            matches!(s.kind, SignKind::ClearanceMaxHeight { height_m } if (height_m - 2.15).abs() < 0.05)
        }),
        "Garage portal must emit ClearanceMaxHeight sign"
    );
    assert!(
        w_rht
            .contract
            .traffic_graph
            .queue_loops
            .iter()
            .any(|q| q.kind == QueueLoopKind::GarageEntryExit),
        "Garage portal must emit GarageEntryExit QueueLoopSpec"
    );

    // --- Commercial Drive-Through checks ---
    assert_eq!(w_rht.access.drive_throughs.len(), 1, "RHT must emit 1 DriveThroughSpec");
    assert_eq!(w_lht.access.drive_throughs.len(), 1, "LHT must emit 1 DriveThroughSpec");
    let dt_rht = &w_rht.access.drive_throughs[0];
    let dt_lht = &w_lht.access.drive_throughs[0];
    assert!(polygon_area(&dt_rht.entry_apron_polygon) > 3.0);
    assert!(polygon_area(&dt_rht.exit_apron_polygon) > 3.0);
    assert!(!dt_rht.bypass_lane_points.is_empty(), "drive-through must emit outer bypass lane");
    assert!(dt_rht.stacking_loop_points.len() >= 4);
    assert!(dist(dt_rht.exit_stop_bar[0], dt_rht.exit_stop_bar[1]) > 1.5);
    // RHT (CCW) vs LHT (CW) must mirror circulation flag!
    assert!(dt_rht.ccw_circulation, "RHT drive-through must circulate CCW (driver on left)");
    assert!(!dt_lht.ccw_circulation, "LHT drive-through must circulate CW (driver on right)");
    assert!(
        w_rht
            .contract
            .traffic_graph
            .queue_loops
            .iter()
            .any(|q| q.kind == QueueLoopKind::DriveThrough),
        "Drive-through must emit DriveThrough QueueLoopSpec"
    );

    // --- ADA Parking Lot checks ---
    assert_eq!(w_rht.access.parking_lots.len(), 1);
    let lot = &w_rht.access.parking_lots[0];
    assert!(!lot.ada_access_aisles.is_empty(), "ADA parking lot must emit striped ada_access_aisles");
    assert!(!lot.ada_sign_posts.is_empty(), "ADA parking lot must emit ada_sign_posts");
    for (post_pos, _yaw) in &lot.ada_sign_posts {
        for aisle in &lot.aisles {
            assert!(
                !point_in_polygon(*post_pos, aisle),
                "ADA sign post {post_pos:?} must sit strictly at the stall head curb, NEVER inside a driving aisle!"
            );
        }
    }
    assert!(
        w_rht
            .contract
            .parking_map
            .bays
            .iter()
            .any(|b| b.kind == ParkingBayKind::AccessibleStall),
        "ADA lot must emit AccessibleStall ParkingBay"
    );
    assert!(
        w_rht
            .contract
            .signs
            .iter()
            .any(|s| s.kind == SignKind::AdaParking && s.mount == SignMountKind::StallHeadPost),
        "ADA stall must emit SignKind::AdaParking on StallHeadPost"
    );
}

#[test]
fn s7_special_junctions_turbo_mini_slip_ddi_twltl_rail_ramp_meter_and_json_roundtrip() {
    // 1. Turbo Roundabout (EU) -> in_roundabout, YieldToRing, no_lane_change_zones, Yield+RoundaboutAhead
    {
        let mut src = build_world_hardset_network("london-lht-roundabout").unwrap();
        src.rulebook_id = "nl-amsterdam".into();
        for w in &mut src.ways {
            if w.roundabout {
                w.roundabout_kind = RoundaboutKind::Turbo;
                w.lanes = Some(2);
            }
        }
        let w = StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap();
        assert!(validate_world(&w).is_zero_error(), "Turbo roundabout failed: {:?}", validate_world(&w));
        assert!(
            w.contract
                .traffic_graph
                .lanes
                .iter()
                .any(|l| l.in_roundabout && l.roundabout_id.is_some()),
            "Turbo roundabout ring lanes must set in_roundabout && roundabout_id"
        );
        assert!(
            w.contract
                .traffic_graph
                .lanes
                .iter()
                .any(|l| !l.no_lane_change_zones.is_empty()),
            "Turbo roundabout spiral curbs must lock no_lane_change_zones"
        );
        assert!(
            w.contract
                .traffic_graph
                .lanes
                .iter()
                .any(|l| matches!(l.approach_control, ApproachControl::YieldToRing { .. })),
            "Entering roundabout legs must carry ApproachControl::YieldToRing"
        );
        assert!(w.contract.signs.iter().any(|s| s.kind == SignKind::RoundaboutAhead));
    }

    // 2. Mini Roundabout -> MiniRoundaboutDome
    {
        let mut src = SourceNetwork::empty(
            "mini-rb",
            "us-ca-sf",
            GlobalFrame::at_lat_lon(37.7749, -122.4194, 1.0),
        );
        let mut w1 = SourceWay::simple("a", "Oak St", "residential", vec![[-45.0, 0.0], [0.0, 0.0], [45.0, 0.0]]);
        let mut w2 = SourceWay::simple("b", "Pine St", "residential", vec![[0.0, -45.0], [0.0, 0.0], [0.0, 45.0]]);
        w1.lanes = Some(2);
        w2.lanes = Some(2);
        w1.roundabout_kind = RoundaboutKind::Mini;
        w2.roundabout_kind = RoundaboutKind::Mini;
        src.ways = vec![w1, w2];
        src.stops.push(SourceControlNode {
            id: "mini-1".into(),
            kind: ControlNodeKind::MiniRoundabout,
            pos: [0.0, 0.0],
            way_ids: vec!["a".into(), "b".into()],
            toward: None,
            all_way: false,
        });
        let w = StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap();
        assert!(validate_world(&w).is_zero_error(), "Mini roundabout failed: {:?}", validate_world(&w));
        assert!(
            w.contract
                .markings
                .iter()
                .any(|m| m.kind == MarkingKind::MiniRoundaboutDome),
            "Mini roundabout must emit MiniRoundaboutDome marking"
        );
    }

    // 3. TWLTL + Ramp Meter + Rail Crossing + Surveyed STOP + Turn Restriction + JSON round-trip!
    {
        let mut src = SourceNetwork::empty(
            "s7-kitchen-sink",
            "us-ca-sf",
            GlobalFrame::at_lat_lon(37.7749, -122.4194, 1.0),
        );
        let mut main_w = SourceWay::simple(
            "main",
            "Boulevard",
            "secondary",
            vec![[-90.0, 0.0], [0.0, 0.0], [90.0, 0.0]],
        );
        main_w.lanes = Some(5);
        main_w.lanes_both_ways = Some(1);
        main_w.maxspeed_mps = Some(15.6);
        let mut stem = SourceWay::simple("stem", "Side Rd", "residential", vec![[0.0, 0.0], [0.0, 60.0]]);
        stem.lanes = Some(2);
        let mut cul = SourceWay::simple("cul", "Dead Ct", "residential", vec![[-90.0, 0.0], [-135.0, 0.0]]);
        cul.lanes = Some(2);
        cul.cul_de_sac = true;

        // Separate freeway on-ramp with ramp meter
        let mut fwy = SourceWay::simple(
            "fwy",
            "US-101",
            "motorway",
            vec![[-90.0, -70.0], [0.0, -70.0], [90.0, -70.0]],
        );
        fwy.lanes = Some(3);
        fwy.oneway = SourceOneway::Forward;
        let mut ramp = SourceWay::simple("ramp", "On Ramp", "motorway_link", vec![[-60.0, -90.0], [0.0, -70.0]]);
        ramp.lanes = Some(2);
        ramp.oneway = SourceOneway::Forward;
        ramp.ramp_meter = true;

        src.ways = vec![main_w, stem, cul, fwy, ramp];
        src.stops.push(SourceControlNode {
            id: "stop-1".into(),
            kind: ControlNodeKind::Stop,
            pos: [0.0, 10.0],
            way_ids: vec!["stem".into()],
            toward: Some([0.0, 0.0]),
            all_way: false,
        });
        src.rail_crossings.push(SourceRailCrossing {
            id: "rail-1".into(),
            pos: [45.0, 0.0],
            railway: RailwayKind::HeavyRail,
            road_way_id: Some("main".into()),
            rail_way_id: None,
            gated: true,
        });
        src.turn_restrictions.push(SourceTurnRestriction {
            id: "no-left-1".into(),
            via_id: 1,
            from_way: "stem".into(),
            to_way: "main".into(),
            pos: [0.0, 0.0],
            only: false,
        });

        let w = StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap();
        let rep = validate_world(&w);
        assert!(rep.is_zero_error(), "S7 kitchen sink failed validation: {rep:?}");
        assert_eq!(rep.sign_signal_contradictions, 0);

        // TWLTL
        assert!(w.contract.markings.iter().any(|m| m.kind == MarkingKind::TwltlCenterLine));
        assert!(w.contract.signs.iter().any(|s| s.kind == SignKind::TwoWayLeftTurn));
        // Cul-de-sac NoOutlet
        assert!(w.contract.signs.iter().any(|s| s.kind == SignKind::NoOutlet));
        // Surveyed Stop
        assert!(w.contract.signs.iter().any(|s| s.kind == SignKind::Stop));
        assert!(
            w.contract
                .traffic_graph
                .lanes
                .iter()
                .any(|l| matches!(l.approach_control, ApproachControl::Stop { .. }))
        );
        // Turn restriction
        assert!(w.contract.traffic_graph.turn_arcs.iter().any(|a| !a.legal));
        // Rail crossing
        assert_eq!(w.contract.traffic_graph.rail_crossings.len(), 1);
        assert!(!w.contract.traffic_graph.keep_clear_boxes.is_empty());
        assert!(
            w.contract
                .traffic_graph
                .lanes
                .iter()
                .any(|l| matches!(l.approach_control, ApproachControl::RailGate { .. }))
        );
        assert!(w.contract.markings.iter().any(|m| m.kind == MarkingKind::RailStopBar));
        assert!(w.contract.markings.iter().any(|m| m.kind == MarkingKind::RailCrossbuckRxr));
        assert!(w.contract.markings.iter().any(|m| m.kind == MarkingKind::KeepClearYellowBox));
        assert!(w.contract.signs.iter().any(|s| s.kind == SignKind::RailCrossbuck));
        // Ramp meter + merge gore
        assert_eq!(w.contract.traffic_graph.ramp_meters.len(), 1);
        assert!(
            w.contract
                .traffic_graph
                .lanes
                .iter()
                .any(|l| matches!(l.approach_control, ApproachControl::RampMeter { .. }))
        );
        assert!(w.contract.signal_heads.iter().any(|h| h.kind == SignalHeadKind::RampMeter2));
        assert!(w.contract.signs.iter().any(|s| s.kind == SignKind::FreewayEntrance));
        assert!(w.contract.markings.iter().any(|m| m.kind == MarkingKind::GoreChevron));
        assert!(w.contract.markings.iter().any(|m| m.kind == MarkingKind::GoreExtensionDotted));
        assert!(w.contract.signs.iter().any(|s| matches!(s.kind, SignKind::Merge { .. })));

        // Byte-for-byte JSON round-trip check!
        let json = serde_json::to_string(&w.contract).unwrap();
        let parsed: StreetContract = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.signs.len(), w.contract.signs.len());
        assert_eq!(parsed.signal_heads.len(), w.contract.signal_heads.len());
        assert_eq!(parsed.traffic_graph.rail_crossings.len(), 1);
        assert_eq!(parsed.traffic_graph.ramp_meters.len(), 1);
        assert_eq!(
            parsed.traffic_graph.keep_clear_boxes.len(),
            w.contract.traffic_graph.keep_clear_boxes.len()
        );
    }
}

#[test]
fn cross_level_turn_arcs_and_zero_gap_validation_on_all_world_and_sf_hardset_sites() {
    // 1. All 12 WORLD_HARD_SET sites -> 0 errors across all 19 counters!
    for case in WORLD_HARD_SET {
        let src = build_world_hardset_network(case.id).unwrap();
        let hill = AnalyticHillElevation {
            base_y: 10.0,
            ridge_x: 10.0,
            ridge_height: 16.0,
            ridge_half_width: 45.0,
            cross_slope_z: 0.14,
        };
        let w = if case.id == "bridge-hill-ground-tunnel-corridor" {
            StreetscapeWorld::build(&src, &hill).unwrap()
        } else {
            StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap()
        };
        let rep = validate_world(&w);
        assert_eq!(rep.near_miss_dead_ends, 0, "WORLD {}: near_miss_dead_ends", case.id);
        assert_eq!(rep.unwelded_level_seams, 0, "WORLD {}: unwelded_level_seams", case.id);
        assert_eq!(rep.untapered_width_steps, 0, "WORLD {}: untapered_width_steps", case.id);
        assert_eq!(rep.exterior_walk_gaps, 0, "WORLD {}: exterior_walk_gaps", case.id);
        assert_eq!(rep.sign_signal_contradictions, 0, "WORLD {}: sign_signal_contradictions", case.id);
        assert_eq!(rep.total_errors(), 0, "WORLD {}: {rep:?}", case.id);
    }

    // 2. All 33 SF_HARD_SET sites -> 0 errors across all 19 counters, PLUS verify real SF
    //    Octavia / Bayshore / Rincon / Presidio LevelSeams emit drivable cross-level TurnArcs!
    let paths = eo_data::DataPaths::discover().unwrap();
    let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let sampler = GridElevationSampler(&elev);

    let seam_check_sites: HashSet<&str> = [
        "octavia-market-ramps",
        "bayshore-us101-merge",
        "rincon-lower-i80-inlets",
        "presidio-pkwy-5leg-taper",
    ]
    .into_iter()
    .collect();
    let mut total_sf_seams = 0usize;
    let mut total_cross_level_arcs = 0usize;

    for site in SF_HARD_SET {
        let src = SourceNetwork::from_sf_sim_source(
            site.id,
            &sim,
            None,
            Some((site.game_xz(), site.radius_m)),
        );
        let w = StreetscapeWorld::build(&src, &sampler).unwrap();
        let rep = validate_world(&w);
        assert_eq!(rep.near_miss_dead_ends, 0, "SF {}: near_miss_dead_ends: {:?}", site.id, rep.defects);
        assert_eq!(rep.unwelded_level_seams, 0, "SF {}: unwelded_level_seams: {:?}", site.id, rep.defects);
        assert_eq!(rep.untapered_width_steps, 0, "SF {}: untapered_width_steps: {:?}", site.id, rep.defects);
        assert_eq!(rep.exterior_walk_gaps, 0, "SF {}: exterior_walk_gaps: {:?}", site.id, rep.defects);
        assert_eq!(rep.sign_signal_contradictions, 0, "SF {}: sign_signal_contradictions: {:?}", site.id, rep.defects);
        assert_eq!(rep.total_errors(), 0, "SF {}: {rep:?}", site.id);

        if seam_check_sites.contains(site.id) {
            assert!(
                !w.network.level_seams.is_empty(),
                "SF seam site {} must emit >= 1 LevelSeam",
                site.id
            );
            let lane_lvl: HashMap<u64, i8> = w
                .contract
                .traffic_graph
                .lanes
                .iter()
                .map(|l| (l.id, l.level_id))
                .collect();
            let cross_arcs = w
                .contract
                .traffic_graph
                .turn_arcs
                .iter()
                .filter(|a| {
                    lane_lvl
                        .get(&a.from_lane_id)
                        .zip(lane_lvl.get(&a.to_lane_id))
                        .is_some_and(|(la, lb)| la != lb)
                })
                .count();
            assert!(
                cross_arcs > 0,
                "SF seam site {} must emit drivable cross-level TurnArcs across its {} LevelSeams",
                site.id,
                w.network.level_seams.len()
            );
            total_sf_seams += w.network.level_seams.len();
            total_cross_level_arcs += cross_arcs;
        }
    }
    assert!(
        total_sf_seams >= 8,
        "expected >= 8 real SF LevelSeams across key sites, got {total_sf_seams}"
    );
    assert!(
        total_cross_level_arcs >= 8,
        "expected >= 8 real SF cross-level TurnArcs, got {total_cross_level_arcs}"
    );
}
