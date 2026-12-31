//! Registered one-way profiles and lane-specific bicycle stops. Synthetic
//! intersections keep the tests independent of external city data.
use eo_data::standards::Rulebook;
use eo_streetscape::{
    StreetscapeBuildOptions, StreetscapeWorld,
    contract::ApproachControl,
    geom2d::{dist, project_point_to_polyline},
    heights::FlatElevation,
    ingest::{
        GlobalFrame, ParkingSideHint, SourceBicycleStop, SourceNetwork, SourceOneway, SourceWay,
    },
    section::{StripKind, TaperKind},
};
use std::collections::HashMap;

fn source() -> SourceNetwork {
    SourceNetwork::empty("survey", "us-ca-sf", GlobalFrame::at_lat_lon(0., 0., 1.))
}

fn build(src: &SourceNetwork) -> StreetscapeWorld {
    StreetscapeWorld::build_with_build_options(
        src,
        &Rulebook::bundled("us-ca-sf").unwrap(),
        &FlatElevation(10.),
        StreetscapeBuildOptions {
            surveyed_frontages: true,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn surveyed_single_lane_keeps_the_two_curb_spans_and_no_parking() {
    let mut src = source();
    let mut way = SourceWay::simple(
        "alley",
        "Surveyed lane",
        "residential",
        vec![[0., 0.], [100., 0.]],
    );
    way.oneway = SourceOneway::Forward;
    way.lanes = Some(1);
    way.lanes_forward = Some(1);
    way.lanes_backward = Some(0);
    way.width_m = Some(3.02);
    way.measured_single_lane = Some([[8., 0., 3.10], [92., 0., 3.02]]);
    way.sidewalk_left_m = Some(0.366);
    way.sidewalk_right_m = Some(1.602);
    way.parking_right = ParkingSideHint::None;
    way.parking_left = ParkingSideHint::None;
    src.ways.push(way);
    let world = build(&src);
    let corridor = &world.network.corridors[0];
    let section = &world.sections[0];
    let lanes = &world.contract.traffic_graph.lanes;
    assert_eq!(lanes.len(), 1);
    assert_eq!(lanes[0].direction, 1);
    assert!(lanes[0].kind.is_drivable_motor_lane());
    assert_eq!(lanes[0].corridor_id, corridor.id);
    assert!(!section.strips.iter().any(|s| s.kind == StripKind::Parking));
    assert!(world.contract.parking_map.bays.is_empty());
    assert_eq!(
        section
            .tapers
            .iter()
            .filter(|t| t.kind == TaperKind::SurveyWidth)
            .count(),
        1
    );
    for (s, width) in [
        (0., 3.10),
        (8., 3.10),
        (29., 3.08),
        (50., 3.06),
        (92., 3.02),
        (100., 3.02),
    ] {
        let left = section.carriageway_half_left_at(s);
        let right = section.carriageway_half_right_at(s);
        assert!(
            (left + right - width).abs() < 1e-6,
            "station {s}: {left} + {right}"
        );
        assert!((left - right).abs() < 1e-6);
    }
    let trimmed = &world.junctions.trimmed_corridors[0];
    for s in [12., 50., 88.] {
        let (left, right) = (&trimmed.left_kerb_edge, &trimmed.right_kerb_edge);
        let a = project_point_to_polyline([s, 0.], left).unwrap().3;
        let b = project_point_to_polyline([s, 0.], right).unwrap().3;
        let width = 3.10 - 0.08 * (s - 8.) / 84.;
        assert!(
            (dist(a, b) - width).abs() < 0.001,
            "curb fit at {s}: {a:?} {b:?}"
        );
    }
}

#[test]
fn bicycle_stop_binds_only_to_the_counterflow_lane() {
    let mut src = source();
    let mut track = SourceWay::simple(
        "track",
        "Cycle approach",
        "secondary",
        vec![[0., 0.], [120., 0.]],
    );
    let tags = HashMap::from([
        ("oneway".to_owned(), "yes".to_owned()),
        ("lanes".to_owned(), "2".to_owned()),
        ("cycleway:right".to_owned(), "track".to_owned()),
        ("oneway:bicycle".to_owned(), "no".to_owned()),
    ]);
    track.apply_osm_tags(&tags);
    assert!(track.bike_two_way_right);
    let mut cross = SourceWay::simple(
        "cross",
        "Cross street",
        "secondary",
        vec![[0., -100.], [0., 0.], [0., 100.]],
    );
    cross.lanes = Some(2);
    src.ways = vec![track, cross];
    src.signals.push([0., 0.]);
    let normal = build(&src);
    let graph = &normal.contract.traffic_graph;
    let bike = graph
        .lanes
        .iter()
        .filter(|l| l.way_id == "track" && l.kind == StripKind::BikeOnly)
        .collect::<Vec<_>>();
    assert_eq!(bike.len(), 2);
    let forward = bike.iter().find(|l| l.direction == 1).unwrap();
    let reverse = bike.iter().find(|l| l.direction == -1).unwrap();
    assert!(forward.centerline_3d[0][0] < forward.centerline_3d.last().unwrap()[0]);
    assert!(reverse.centerline_3d[0][0] > reverse.centerline_3d.last().unwrap()[0]);
    assert!(forward.centerline_3d[0][2] > reverse.centerline_3d.last().unwrap()[2]);
    let junction = normal
        .network
        .clusters
        .iter()
        .find(|j| dist(j.center, [0., 0.]) < 0.01)
        .unwrap();
    assert!(junction.signalized);
    let corridor = normal
        .network
        .corridors
        .iter()
        .find(|c| c.id == reverse.corridor_id)
        .unwrap();
    src.bicycle_stops.push(SourceBicycleStop {
        plate_id: "cycle-stop".into(),
        pos: junction.center,
        junction_id: junction.id,
        corridor_id: corridor.id,
        direction: -1,
        lane_id: reverse.id,
        source_way_ids: corridor.source_way_ids.clone(),
    });
    let controlled = build(&src);
    let lanes = &controlled.contract.traffic_graph.lanes;
    assert_eq!(lanes.len(), graph.lanes.len());
    for lane in lanes {
        let before = graph.lanes.iter().find(|old| old.id == lane.id).unwrap();
        if lane.id == reverse.id {
            assert!(matches!(
                lane.approach_control,
                ApproachControl::Stop { all_way: false, .. }
            ));
        } else {
            assert_eq!(
                lane.approach_control, before.approach_control,
                "changed other movement {}",
                lane.id
            );
        }
    }
    assert_eq!(
        normal.contract.signal_plans.len(),
        controlled.contract.signal_plans.len()
    );
    assert_eq!(
        normal.contract.signal_heads.len(),
        controlled.contract.signal_heads.len()
    );
}
