use eo_data::standards::Rulebook;
use eo_data::street_contract::BikeSeparationKind;
use eo_streetscape::StreetscapeWorld;
use eo_streetscape::contract::{DrivableLane, TrafficGraph, TurnMovement};
use eo_streetscape::heights::FlatElevation;
use eo_streetscape::ingest::{
    GlobalFrame, LaneRoleHint, SourceNetwork, SourceOneway, SourceTurnRestriction, SourceWay,
};
use eo_streetscape::section::{StripKind, TaperKind};

fn source() -> SourceNetwork {
    SourceNetwork::empty(
        "network proof",
        "us-ca-sf",
        GlobalFrame::at_lat_lon(37.7749, -122.4194, 1.0),
    )
}

fn build(source: &SourceNetwork) -> StreetscapeWorld {
    let rules = Rulebook::bundled("us-ca-sf").unwrap();
    StreetscapeWorld::build_with_rulebook(source, &rules, &FlatElevation(10.0)).unwrap()
}

fn road(id: &str, start: f64, end: f64, n: u32) -> SourceWay {
    let mut way = SourceWay::simple(id, "Test Road", "secondary", vec![[start, 0.0], [end, 0.0]]);
    way.oneway = SourceOneway::Forward;
    way.lanes = Some(n);
    way.lanes_forward = Some(n);
    way
}

fn lanes<'a>(graph: &'a TrafficGraph, id: &str, direction: i8) -> Vec<&'a DrivableLane> {
    graph
        .lanes
        .iter()
        .filter(|l| l.way_id == id && l.direction == direction)
        .collect()
}

fn through(graph: &TrafficGraph, a: &DrivableLane, b: &DrivableLane) -> bool {
    graph.turn_arcs.iter().any(|arc| {
        arc.from_lane_id == a.id
            && arc.to_lane_id == b.id
            && arc.movement == TurnMovement::Through
            && arc.legal
    })
}

#[test]
fn surface_link_climbs_the_remaining_length_between_trimmed_mouths() {
    struct Hill;
    impl eo_streetscape::heights::ElevationSampler for Hill {
        fn sample_ground(&self, x: f64, _: f64) -> f64 {
            80.0 + 0.06 * x
        }
    }
    let mut src = source();
    let mut link = road("link", -19.0, 19.0, 1);
    link.highway = "secondary_link".into();
    src.ways.push(link);
    for (i, x) in [-19.0, 19.0].into_iter().enumerate() {
        for z in [-100., 100.] {
            let mut street = SourceWay::simple(
                &format!("cross-{i}-{z}"),
                "Cross road",
                "primary",
                vec![[x, 0.0], [x, z]],
            );
            street.lanes = Some(4);
            src.ways.push(street);
        }
    }
    let rules = Rulebook::bundled("us-ca-sf").unwrap();
    let world = StreetscapeWorld::build_with_rulebook(&src, &rules, &Hill).unwrap();
    let graph = &world.contract.traffic_graph;
    let lane = lanes(graph, "link", 1)[0];
    let first = lane.centerline_3d.first().unwrap();
    let last = lane.centerline_3d.last().unwrap();
    let run = last[0] - first[0];
    assert!(
        run > 0.0 && run < 34.0,
        "the junctions must take up part of the link, got {run}"
    );
    assert!(
        (last[1] - first[1] - run * 0.06).abs() < 0.002,
        "junction setbacks must not steepen an at-grade slip lane {first:?} to {last:?}"
    );
}

#[test]
fn split_and_merge_preserve_both_routes_and_zipper() {
    let mut src = source();
    src.ways = vec![
        road("in", -180., -60., 1),
        road("wide", -60., 60., 2),
        road("out", 60., 180., 1),
    ];
    let world = build(&src);
    let graph = &world.contract.traffic_graph;
    let incoming = lanes(graph, "in", 1);
    let wide = lanes(graph, "wide", 1);
    let outgoing = lanes(graph, "out", 1);
    assert_eq!((incoming.len(), wide.len(), outgoing.len()), (1, 2, 1));
    for arc in &graph.turn_arcs {
        let from = graph
            .lanes
            .iter()
            .find(|l| l.id == arc.from_lane_id)
            .unwrap();
        let to = graph.lanes.iter().find(|l| l.id == arc.to_lane_id).unwrap();
        assert_eq!(arc.points_3d.first(), from.centerline_3d.last());
        assert_eq!(arc.points_3d.last(), to.centerline_3d.first());
        assert!(arc.points_3d.iter().all(|p| p[1] > 10.0));
    }
    for lane in &wide {
        assert!(through(graph, incoming[0], lane));
        assert!(through(graph, lane, outgoing[0]));
    }
    assert!(graph.tapers.iter().any(|t| {
        t.kind == TaperKind::Split1To2
            && t.from_lane_id == incoming[0].id
            && wide.iter().all(|l| t.to_lane_ids.contains(&l.id))
            && t.length_m > 0.0
            && t.start_s >= 0.0
    }));
    let merge = graph
        .merges
        .iter()
        .find(|m| {
            wide.iter().any(|l| l.id == m.continuing_lane_id)
                && wide.iter().any(|l| l.id == m.dropping_lane_id)
        })
        .unwrap();
    assert_ne!(merge.continuing_lane_id, merge.dropping_lane_id);
    assert!(merge.end_s > merge.start_s && merge.start_s >= 0.0);
    assert!(graph.tapers.iter().any(|t| {
        t.kind == TaperKind::Drop2To1
            && t.from_lane_id == merge.dropping_lane_id
            && t.to_lane_ids == [merge.continuing_lane_id]
    }));
}

#[test]
fn opposite_direction_keeps_its_lane_across_reversed_way() {
    let mut src = source();
    let mut a = road("west", -160., 0., 2);
    let mut b = road("east", 160., 0., 3);
    for way in [&mut a, &mut b] {
        way.oneway = SourceOneway::Both;
        way.lanes_forward = Some(1);
        way.lanes_backward = Some(way.lanes.unwrap() - 1);
    }
    src.ways = vec![a, b];
    let world = build(&src);
    let graph = &world.contract.traffic_graph;
    let west_in = lanes(graph, "west", 1);
    let west_out = lanes(graph, "west", -1);
    let east_in = lanes(graph, "east", 1);
    let east_out = lanes(graph, "east", -1);
    assert_eq!(
        (west_in.len(), west_out.len(), east_in.len(), east_out.len()),
        (1, 1, 1, 2)
    );
    assert!(through(graph, east_in[0], west_out[0]));
    for lane in east_out {
        assert!(through(graph, west_in[0], lane));
        assert!(!through(graph, lane, west_in[0]));
    }
    assert!(!through(graph, west_in[0], east_in[0]));
}

#[test]
fn through_joint_preserves_bus_and_protected_cycle_lanes() {
    let mut src = source();
    let mut a = road("in", -160., 0., 2);
    let mut b = road("out", 0., 160., 3);
    for way in [&mut a, &mut b] {
        way.bus_lane = true;
        way.bike_right = true;
        way.bike_separated = true;
        way.bike_sep_right = BikeSeparationKind::ConcreteCurb;
    }
    a.turn_lanes_forward = vec![LaneRoleHint::ThroughOnly, LaneRoleHint::BusOnly];
    b.turn_lanes_forward = vec![
        LaneRoleHint::ThroughOnly,
        LaneRoleHint::ThroughOnly,
        LaneRoleHint::BusOnly,
    ];
    src.ways = vec![a, b];
    let world = build(&src);
    let graph = &world.contract.traffic_graph;
    let incoming = lanes(graph, "in", 1);
    let outgoing = lanes(graph, "out", 1);
    for kind in [StripKind::BusOnly, StripKind::BikeOnly] {
        let a = incoming.iter().find(|l| l.kind == kind).unwrap();
        let b = outgoing.iter().find(|l| l.kind == kind).unwrap();
        assert!(through(graph, a, b));
        for lane in &outgoing {
            if lane.kind != kind {
                assert!(!through(graph, a, lane));
            }
        }
        for lane in &incoming {
            if lane.kind != kind {
                assert!(!through(graph, lane, b));
            }
        }
    }
}

#[test]
fn explicit_ban_survives_a_straight_lane_change() {
    let mut src = source();
    src.ways = vec![road("in", -160., 0., 1), road("out", 0., 160., 2)];
    src.turn_restrictions.push(SourceTurnRestriction {
        id: "ban".into(),
        via_id: 1,
        from_way: "in".into(),
        to_way: "out".into(),
        pos: [0., 0.],
        only: false,
    });
    let world = build(&src);
    let graph = &world.contract.traffic_graph;
    let incoming = lanes(graph, "in", 1);
    let outgoing = lanes(graph, "out", 1);
    assert_eq!((incoming.len(), outgoing.len()), (1, 2));
    for lane in outgoing {
        assert!(!through(graph, incoming[0], lane));
        assert!(graph.turn_arcs.iter().any(|arc| {
            arc.from_lane_id == incoming[0].id && arc.to_lane_id == lane.id && !arc.legal
        }));
    }
}

#[test]
fn bridge_and_tunnel_cross_at_distinct_levels_without_a_turn() {
    let mut src = source();
    let mut bridge = road("bridge", -180., 180., 2);
    bridge.layer = 1;
    bridge.bridge = true;
    let mut tunnel = road("tunnel", -180., 180., 2);
    tunnel.layer = -1;
    tunnel.tunnel = true;
    tunnel.points = vec![[0., -180.], [0., 180.]];
    src.ways = vec![bridge, tunnel];
    let world = build(&src);
    let graph = &world.contract.traffic_graph;
    let bridge = lanes(graph, "bridge", 1);
    let tunnel = lanes(graph, "tunnel", 1);
    assert_eq!((bridge.len(), tunnel.len()), (2, 2));
    assert!(bridge.iter().all(|l| l.level_id == 1));
    assert!(tunnel.iter().all(|l| l.level_id == -1));
    assert!(world.network.clusters.iter().all(|j| {
        j.legs
            .iter()
            .all(|leg| world.network.corridors[leg.corridor_idx].level_id == j.level_id)
    }));
    assert!(graph.turn_arcs.is_empty());
    assert!(world.network.level_seams.is_empty());
    let at_crossing = |lane: &DrivableLane, axis: usize| {
        let pair = lane
            .centerline_3d
            .windows(2)
            .find(|p| p[0][axis] <= 0.0 && p[1][axis] > 0.0)
            .unwrap();
        let t = -pair[0][axis] / (pair[1][axis] - pair[0][axis]);
        pair[0][1] + (pair[1][1] - pair[0][1]) * t
    };
    assert!(at_crossing(bridge[0], 0) > at_crossing(tunnel[0], 2));
}

#[test]
fn bus_lane_stays_exclusive_when_a_right_turn_pocket_opens() {
    let mut src = source();
    let mut a = road("in", -160., 0., 3);
    let mut b = road("out", 0., 160., 4);
    a.bus_lane = true;
    b.bus_lane = true;
    a.turn_lanes_forward = vec![
        LaneRoleHint::AllMovements,
        LaneRoleHint::AllMovements,
        LaneRoleHint::BusOnly,
    ];
    b.turn_lanes_forward = vec![
        LaneRoleHint::LeftTurnOnly,
        LaneRoleHint::ThroughOnly,
        LaneRoleHint::BusOnly,
        LaneRoleHint::RightTurnOnly,
    ];
    src.ways = vec![a, b];
    let world = build(&src);
    let graph = &world.contract.traffic_graph;
    let incoming = lanes(graph, "in", 1);
    let outgoing = lanes(graph, "out", 1);
    let bus = incoming
        .iter()
        .find(|l| l.kind == StripKind::BusOnly)
        .unwrap();
    for lane in outgoing {
        assert_eq!(through(graph, bus, lane), lane.kind == StripKind::BusOnly);
        assert!(incoming.iter().any(|l| through(graph, l, lane)));
    }
}

#[test]
fn a_shared_yield_strip_has_two_opposed_lane_paths() {
    let mut src = source();
    let mut a = road("in", -160., 0., 1);
    let mut b = road("out", 0., 160., 1);
    for way in [&mut a, &mut b] {
        way.highway = "service".into();
        way.oneway = SourceOneway::Both;
        way.lanes_forward = None;
    }
    src.ways = vec![a, b];
    let world = build(&src);
    let graph = &world.contract.traffic_graph;
    for id in ["in", "out"] {
        let forward = lanes(graph, id, 1);
        let reverse = lanes(graph, id, -1);
        assert_eq!((forward.len(), reverse.len()), (1, 1));
        assert_eq!(forward[0].kind, StripKind::SharedYield);
        assert_eq!(reverse[0].kind, StripKind::SharedYield);
        assert!(
            forward[0]
                .centerline_3d
                .iter()
                .eq(reverse[0].centerline_3d.iter().rev())
        );
    }
    assert!(through(
        graph,
        lanes(graph, "in", 1)[0],
        lanes(graph, "out", 1)[0]
    ));
    assert!(through(
        graph,
        lanes(graph, "out", -1)[0],
        lanes(graph, "in", -1)[0]
    ));
}

#[test]
fn a_center_turn_strip_is_not_a_one_way_exit_at_both_ends() {
    let mut src = source();
    let mut main = road("main", -160., 0., 5);
    main.oneway = SourceOneway::Both;
    main.lanes_forward = Some(2);
    main.lanes_backward = Some(2);
    main.lanes_both_ways = Some(1);
    let mut side = road("side", 0., 160., 2);
    side.oneway = SourceOneway::Both;
    side.lanes_forward = Some(1);
    side.lanes_backward = Some(1);
    side.points = vec![[0., 0.], [0., 160.]];
    let mut onward = side.clone();
    onward.id = "onward".into();
    onward.points = vec![[0., 0.], [160., 0.]];
    src.ways = vec![main, side, onward];
    let world = build(&src);
    let graph = &world.contract.traffic_graph;
    let center = graph
        .lanes
        .iter()
        .find(|l| l.kind == StripKind::TwoWayLeftTurn)
        .unwrap();
    assert_eq!(center.direction, 0);
    assert!(!graph.turn_arcs.is_empty());
    assert!(
        graph
            .turn_arcs
            .iter()
            .all(|a| a.from_lane_id != center.id && a.to_lane_id != center.id)
    );
}

#[test]
fn transit_word_markings_obey_the_rulebook() {
    use eo_streetscape::contract::MarkingKind;
    let book = Rulebook::bundled("us-ca-sf").unwrap();
    let (height, clear) = book.pavement_word_dimensions().unwrap().unwrap();
    assert!(
        height
            >= book
                .metric_key("word-marking-height", "guidanceMin")
                .unwrap()
    );
    // The verified ratio is dimensionless. It must never shadow a missing metric.
    assert!(book.metric("word-marking-spacing").is_err());
    assert!((clear / height - 4.).abs() < 1e-8);
    let mut src = source();
    let mut a = road("test bus", -85., 85., 3);
    a.bus_lane = true;
    src.ways = vec![a];
    let world = build(&src);
    let bus = world
        .contract
        .traffic_graph
        .lanes
        .iter()
        .find(|v| v.kind == StripKind::BusOnly)
        .unwrap();
    let center = bus.centerline_3d[0][2];
    let mut ink = Vec::new();
    for m in &world.contract.markings {
        if m.kind == MarkingKind::TurnArrow
            && m.points
                .iter()
                .all(|pt| (pt[1] - center).abs() < bus.width_m * 0.5)
        {
            for pt in &m.points {
                ink.push(pt[0]);
            }
        }
    }
    ink.sort_by(f64::total_cmp);
    let gap = ink.windows(2).map(|w| w[1] - w[0]).fold(0., f64::max);
    assert!(
        (clear..clear + 0.15 * height).contains(&gap),
        "wrong gap between BUS and ONLY: {gap}, {ink:?}"
    );
    assert!((ink.last().unwrap() - ink.first().unwrap() - gap) >= height * 1.9);
}

#[test]
fn only_an_aligned_at_grade_track_can_expand_a_transit_cross_section() {
    use eo_streetscape::ingest::{
        ObservedSection, ObservedTrackside, ParkingSideHint, RailwayKind, SourceRailTrack,
    };
    for side in [-1., 1.] {
        let mut src = source();
        let mut way = road("shared", -100., 100., 1);
        way.highway = "residential".into();
        let parking = ParkingSideHint::Parallel;
        if side > 0. {
            way.parking_left = parking;
        } else {
            way.parking_right = parking;
        }
        src.ways.push(way);
        let plain = build(&src);
        let old = &plain.sections[0];
        let width = old
            .strips
            .iter()
            .find(|s| s.kind == StripKind::Travel)
            .unwrap()
            .width();
        let left = 8.0 - 0.5 * side;
        let right = 8.0 + 0.5 * side;
        src.curb_profiles.insert(
            old.corridor_id,
            ObservedSection {
                curb_span: None,
                width_m: 16.0,
                parking: [None, None],
                samples: 24,
                divider: None,
                trackside: Some(ObservedTrackside {
                    left_m: left,
                    right_m: right,
                    axis_m: side * 3.5,
                    samples: 21,
                    track_ids: vec!["guide".into()],
                    boarding: vec![],
                }),
            },
        );
        let mut rail = SourceRailTrack {
            id: "guide".into(),
            points: vec![[-94., side * 3.5], [100., side * 3.5]],
            level_id: 0,
            gauge_m: Some(1.435),
            railway: RailwayKind::LightRail,
        };
        src.rail_tracks = vec![rail.clone()];
        let fit = build(&src);
        let sec = &fit.sections[0];
        assert!(
            (sec.carriage_left_m - left).abs() < 1e-5
                && (sec.carriage_right_m - right).abs() < 1e-5
        );
        assert_eq!(
            sec.strips
                .iter()
                .filter(|s| s.kind.is_drivable_motor_lane())
                .count(),
            1
        );
        assert_eq!(
            sec.strips
                .iter()
                .filter(|s| s.kind == StripKind::Parking)
                .count(),
            1
        );
        assert!(
            (sec.strips
                .iter()
                .find(|s| s.kind == StripKind::Travel)
                .unwrap()
                .width()
                - width)
                .abs()
                < 1e-5
        );
        let strip = sec
            .strips
            .iter()
            .find(|s| s.kind == StripKind::Tramway)
            .unwrap();
        assert!((strip.center_u() - side * 3.5).abs() < 1e-6);
        assert!(
            sec.strips
                .windows(2)
                .all(|p| (p[0].u_hi - p[1].u_lo).abs() < 1e-6)
        );
        for level in [-1, 1, 0] {
            rail.level_id = level;
            if level == 0 {
                rail.points = vec![[0., -20.], [0., 20.]];
            }
            src.rail_tracks = vec![rail.clone()];
            let rejected = build(&src);
            let actual = &rejected.sections[0];
            assert!(!actual.strips.iter().any(|s| s.kind == StripKind::Tramway));
            assert_eq!(actual.carriage_left_m, old.carriage_left_m);
            assert_eq!(actual.carriage_right_m, old.carriage_right_m);
        }
    }
}

#[test]
fn acute_fork_keeps_two_lanes_between_the_adjacent_kerbs() {
    use eo_streetscape::geom2d::{dist, project_point_to_segment, segments_strictly_cross};
    let mut src = source();
    let north = [0., 0.];
    let split = [5.4, 16.2];
    let paths = [
        ("west", "secondary", 4, vec![north, [-96., 1.4]]),
        ("east", "secondary", 4, vec![[93., -9.4], north]),
        ("north", "residential", 2, vec![[-13., -210.], north]),
        ("tail", "tertiary", 2, vec![[65., 51.], split]),
        ("flare", "tertiary", 3, vec![split, north]),
        (
            "outlet",
            "unclassified",
            2,
            vec![north, [0.1, 9.8], [-24.4, 61.8]],
        ),
    ];
    for (id, kind, count, coords) in paths {
        let mut way = SourceWay::simple(id, id, kind, coords);
        way.oneway = if id == "outlet" {
            SourceOneway::Forward
        } else {
            SourceOneway::Both
        };
        way.lanes = Some(count);
        if id == "flare" {
            way.lanes_forward = Some(2);
            way.lanes_backward = Some(1);
        }
        src.ways.push(way);
    }
    src.signals.push(north);
    let w = build(&src);
    let lane = lanes(&w.contract.traffic_graph, "outlet", 1);
    assert_eq!(lane.len(), 2);
    let eff: f64 = lane.iter().map(|l| l.width_m).sum();
    let j = w
        .junctions
        .junctions
        .iter()
        .find(|j| j.leg_mouths.len() == 5)
        .unwrap();
    let k = j
        .leg_mouths
        .iter()
        .position(|m| w.network.corridors[m.corridor_idx].id == lane[0].corridor_id)
        .unwrap();
    let left =
        &j.corner_fillets[(k + j.corner_fillets.len() - 1) % j.corner_fillets.len()].kerb_points;
    let right = &j.corner_fillets[k].kerb_points;
    assert!(dist(left[left.len() - 1], right[0]) >= eff);
    for a in left.windows(2) {
        for b in right.windows(2) {
            assert!(!segments_strictly_cross(a[0], a[1], b[0], b[1], 1e-6));
            for (p, q) in [(a, b), (b, a)] {
                for &v in p {
                    let width = project_point_to_segment(v, q[0], q[1]).2;
                    assert!(
                        width + 0.001 >= eff,
                        "only {width} m left between kerbs for {eff} m of lanes"
                    );
                }
            }
        }
    }
}

#[test]
fn registered_kerbs_control_the_crossings_and_signal_approaches() {
    use eo_data::street_contract::SignalHeadKind;
    use eo_streetscape::contract::MarkingKind;
    use eo_streetscape::geom2d::{add, dist, dot, normalize, scale, sub};
    use eo_streetscape::junction::registered::{Arm, Crossing, JunctionSurvey, Refuge};
    let mut src = source();
    src.signals.push([0., 0.]);
    for (id, tip) in [
        ("n", [0., -90.]),
        ("s", [0., 90.]),
        ("e", [90., 0.]),
        ("w", [-90., 0.]),
    ] {
        let mut way = SourceWay::simple(id, id, "secondary", vec![[0., 0.], tip]);
        way.oneway = SourceOneway::Both;
        way.lanes = Some(2);
        src.ways.push(way);
    }
    let initial = build(&src);
    let junction = initial
        .junctions
        .junctions
        .iter()
        .find(|j| j.leg_mouths.len() == 4)
        .unwrap();
    let mut survey = JunctionSurvey {
        cluster: junction.cluster_id,
        arms: Vec::new(),
        crossings: Vec::new(),
        islands: Vec::new(),
    };
    for (i, m) in junction.leg_mouths.iter().enumerate() {
        let next = &junction.leg_mouths[(i + 1) % 4];
        let corridor = initial.network.corridors[m.corridor_idx].id;
        let mut corner = vec![add(m.right_pt, scale(m.out_dir, 5.))];
        corner.extend_from_slice(&junction.corner_fillets[i].kerb_points);
        corner.push(add(next.left_pt, scale(next.out_dir, 5.)));
        survey.arms.push(Arm {
            corridor,
            extension_m: 5.,
            corner,
        });
        let dir = normalize(sub(m.right_pt, m.left_pt));
        let kerbs = [m.left_pt, m.right_pt].map(|p| add(p, scale(m.out_dir, 2.)));
        survey.crossings.push(Crossing {
            corridor,
            way: format!("walk-{i}"),
            kerbs,
            blockfaces: [10 + i as u64, 11 + i as u64],
            walk_normals: [scale(dir, -1.), dir],
        });
    }
    src.junction_surveys.push(survey.clone());
    // A cut for a measured, short (1.08 m²) median tip must have a
    // corresponding raised top, with no duplicate road underneath it.
    let mut with_nose = src.clone();
    with_nose.junction_surveys[0].islands.push(Refuge {
        blockface: 42,
        joins: None,
        trace: vec![],
        outline: vec![[0.1, 0.1], [1.3, 0.1], [1.3, 1.0], [0.1, 1.0]],
    });
    let capped = build(&with_nose);
    for probe in [[0.24, 0.31], [0.59, 0.62], [1.03, 0.38]] {
        use eo_streetscape::SurfaceKind;
        let mut tops = Vec::new();
        for t in capped.meshes.tiles.values() {
            for (ix, &kind) in t.indices.chunks_exact(3).zip(&t.surface_kinds) {
                if !matches!(kind, SurfaceKind::JunctionPad | SurfaceKind::Median) {
                    continue;
                }
                let tri: Vec<_> = ix.iter().map(|&i| t.positions[i as usize]).collect();
                let plan: Vec<_> = tri.iter().map(|p| [p[0] as f64, p[2] as f64]).collect();
                if eo_streetscape::geom2d::point_in_polygon(probe, &plan) {
                    assert!(
                        tri.iter()
                            .all(|p| p[1] as f64 > 10. + capped.heights.road_lift_m + 0.1)
                    );
                    tops.push(kind);
                }
            }
        }
        assert_eq!(tops, vec![SurfaceKind::Median], "at {probe:?}");
    }
    let w = build(&src);
    let graph = &w.contract.pedestrian_graph;
    let bars: Vec<_> = w
        .contract
        .markings
        .iter()
        .filter(|m| m.kind == MarkingKind::StopBar)
        .collect();
    assert_eq!(bars.len(), 4);
    assert_eq!(
        w.contract
            .signal_heads
            .iter()
            .filter(|h| h.junction_id == survey.cluster && h.kind == SignalHeadKind::PedCountdown)
            .count(),
        8
    );
    for (m, b) in junction.leg_mouths.iter().zip(&survey.crossings) {
        let band = graph
            .crosswalks
            .iter()
            .find(|x| x.cluster_id == survey.cluster && x.corridor_idx == m.corridor_idx)
            .unwrap();
        for p in b.kerbs {
            assert!(band.center_line.iter().any(|&q| dist(p, q) < 0.001));
            assert!(
                graph
                    .curb_ramps
                    .iter()
                    .any(|r| band.ramp_ids.contains(&Some(r.id)) && dist(r.kerb_point, p) < 0.001)
            );
        }
        let center = scale(add(b.kerbs[0], b.kerbs[1]), 0.5);
        let across = normalize(sub(b.kerbs[1], b.kerbs[0]));
        // A right-hand traffic arrival occupies the left side going out.
        assert!(bars.iter().any(|bar| bar.points.iter().all(|&p| {
            let delta = sub(p, center);
            let axis = dot(delta, m.out_dir);
            axis > band.width_m * 0.5 && axis < 5. && dot(delta, across) < 0.01
        })));
    }
    let fails = |bad: &SourceNetwork| {
        StreetscapeWorld::build_with_rulebook(
            bad,
            &Rulebook::bundled("us-ca-sf").unwrap(),
            &FlatElevation(10.),
        )
        .is_err()
    };
    src.junction_surveys[0].arms[0].corner[0][0] += 0.25;
    assert!(fails(&src));
    src.junction_surveys[0] = survey.clone();
    src.junction_surveys[0].crossings[0].kerbs[0] = [0., 0.];
    assert!(fails(&src));
    src.junction_surveys[0] = survey;
    src.junction_surveys[0].islands.push(Refuge {
        blockface: 9,
        joins: None,
        trace: vec![],
        outline: vec![[51., 51.], [53., 51.], [51., 53.]],
    });
    assert!(fails(&src));
}

#[test]
fn measured_median_can_lie_entirely_on_one_side_of_the_merged_axis() {
    use eo_streetscape::ingest::{ObservedDivider, ObservedSection};
    let mut src = source();
    for (id, x, y) in [("out", -90., 5.), ("back", 90., -5.)] {
        let mut w = road(id, x, -x, 2);
        w.points = vec![[x, y], [-x, y]];
        src.ways.push(w);
    }
    let original = build(&src);
    let section = original
        .sections
        .iter()
        .find(|s| s.strips.iter().any(|k| k.kind == StripKind::Median))
        .expect("paired carriageway");
    let key = section.corridor_id;
    let offsets = [-8.4, -1.5, -0.3, 6.7];
    src.curb_profiles.insert(
        key,
        ObservedSection {
            curb_span: None,
            width_m: 15.1,
            parking: [Some(false); 2],
            samples: 20,
            trackside: None,
            divider: Some(ObservedDivider {
                curb_reserve: None,
                median_parking: None,
                offsets_m: offsets,
                blockfaces: [1, 2, 2, 3],
                samples: 19,
            }),
        },
    );
    let w = build(&src);
    let updated = &w.sections[section.corridor_idx];
    let median = updated
        .strips
        .iter()
        .find(|t| t.kind == StripKind::Median)
        .unwrap();
    for (actual, target) in [
        -updated.carriage_left_m,
        median.u_lo,
        median.u_hi,
        updated.carriage_right_m,
    ]
    .into_iter()
    .zip(offsets)
    {
        assert!(
            (actual - target).abs() < 0.001,
            "{} differs from {}",
            actual,
            target
        );
    }
    for d in [-1, 1] {
        let lanes: Vec<_> = updated
            .strips
            .iter()
            .filter(|s| s.kind == StripKind::Travel && s.direction == d)
            .collect();
        assert_eq!(lanes.len(), 2);
        assert!(lanes.iter().all(|l| l.width() > 3.0));
    }
    // A corrupt island measurement may not exclude a through lane.
    src.curb_profiles
        .get_mut(&key)
        .unwrap()
        .divider
        .as_mut()
        .unwrap()
        .offsets_m[2] = 5.8;
    let held = build(&src);
    let retained = &held.sections[section.corridor_idx];
    assert_eq!(
        retained
            .strips
            .iter()
            .filter(|k| k.kind == StripKind::Travel)
            .count(),
        4
    );
    assert_eq!(retained.carriage_right_m, section.carriage_right_m);
}

#[test]
fn surveyed_turn_ban_is_absent_from_the_clock_but_not_the_approach() {
    let mut src = source();
    src.signals.push([0., 0.]);
    for (id, tip) in [
        ("n", [0., -90.]),
        ("s", [0., 90.]),
        ("e", [90., 0.]),
        ("w", [-90., 0.]),
    ] {
        let mut way = SourceWay::simple(id, id, "secondary", vec![[0., 0.], tip]);
        way.oneway = SourceOneway::Both;
        way.lanes = Some(2);
        src.ways.push(way);
    }
    let allowed = build(&src);
    let graph = &allowed.contract.traffic_graph;
    let west = lanes(graph, "w", -1)[0].id;
    let north = lanes(graph, "n", 1)[0].id;
    let turns = |w: &StreetscapeWorld| {
        w.contract
            .signal_plans
            .iter()
            .flat_map(|p| &p.phases)
            .flat_map(|p| {
                p.vehicle_movements
                    .iter()
                    .chain(&p.protected_turns)
                    .chain(&p.permissive_turns)
            })
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
    };
    let mut expected = turns(&allowed);
    let banned = graph
        .turn_arcs
        .iter()
        .find(|a| a.from_lane_id == west && a.to_lane_id == north)
        .unwrap();
    assert_eq!(banned.movement, TurnMovement::Left);
    assert!(expected.remove(&banned.id));
    src.turn_restrictions.push(SourceTurnRestriction {
        id: "survey-turn".into(),
        via_id: 1,
        from_way: "w".into(),
        to_way: "n".into(),
        pos: [0., 0.],
        only: false,
    });
    let restricted = build(&src);
    let graph = &restricted.contract.traffic_graph;
    assert_eq!(turns(&restricted), expected);
    assert!(
        graph
            .turn_arcs
            .iter()
            .any(|a| a.id == banned.id && !a.legal)
    );
    assert!(
        graph
            .turn_arcs
            .iter()
            .any(|a| a.from_lane_id == west && a.legal && a.movement == TurnMovement::Through)
    );
}

#[test]
fn an_unbroken_divider_keeps_its_curb_across_a_lane_count_change() {
    use eo_streetscape::geom2d::{point_in_polygon, polygon_area};
    use eo_streetscape::ingest::{ObservedDivider, ObservedSection};
    let mut src = source();
    for (id, start, end, y, n) in [
        ("out-a", -140., 0., 6., 3),
        ("out-b", 0., 140., 6., 2),
        ("back", 140., -140., -6., 2),
    ] {
        let mut w = road(id, start, end, n);
        w.points = vec![
            [start, y + (start * 0.14_f64).max(0.)],
            [end, y + (end * 0.14_f64).max(0.)],
        ];
        if start > 0. {
            w.points.insert(1, [0., y]);
        }
        src.ways.push(w);
    }
    let original = build(&src);
    let mut keys = Vec::new();
    for s in original
        .sections
        .iter()
        .filter(|s| s.strips.iter().any(|q| q.kind == StripKind::Median))
    {
        keys.push(s.corridor_id);
        let offsets = if s
            .strips
            .iter()
            .filter(|t| t.kind == StripKind::Travel && t.direction == -1)
            .count()
            == 3
        {
            [-11.7, -1.5, 1.5, 9.8]
        } else {
            [-9.8, -1.5, 1.5, 9.8]
        };
        src.curb_profiles.insert(
            s.corridor_id,
            ObservedSection {
                curb_span: None,
                width_m: offsets[3] - offsets[0],
                parking: [Some(false); 2],
                samples: 20,
                trackside: None,
                divider: Some(ObservedDivider {
                    curb_reserve: None,
                    median_parking: None,
                    offsets_m: offsets,
                    blockfaces: [1, 2, 3, 4],
                    samples: 20,
                }),
            },
        );
    }
    assert_eq!(keys.len(), 2);
    let w = build(&src);
    let junction = w
        .junctions
        .junctions
        .iter()
        .find(|j| j.leg_mouths.len() == 2)
        .unwrap();
    let island = junction
        .splitter_islands
        .iter()
        .find(|ring| point_in_polygon(junction.center, ring))
        .expect("raised continuous island");
    assert!(polygon_area(island).abs() > 1.);
    let top = w.meshes.tiles.values().any(|t| {
        t.indices
            .chunks_exact(3)
            .zip(&t.surface_kinds)
            .any(|(ix, &kind)| {
                let pts: Vec<_> = ix.iter().map(|&k| t.positions[k as usize]).collect();
                let plan: Vec<_> = pts.iter().map(|p| [p[0] as f64, p[2] as f64]).collect();
                kind == eo_streetscape::SurfaceKind::Median
                    && point_in_polygon(
                        [junction.center[0] + 0.19, junction.center[1] + 0.5],
                        &plan,
                    )
                    && pts
                        .iter()
                        .all(|p| p[1] as f64 > 10. + w.heights.road_lift_m + 0.1)
            })
    });
    assert!(
        top,
        "the common divider must have a raised top in the emitted surface"
    );
    src.curb_profiles
        .get_mut(&keys[0])
        .unwrap()
        .divider
        .as_mut()
        .unwrap()
        .blockfaces[1] = 9;
    let w = build(&src);
    assert!(
        w.junctions
            .junctions
            .iter()
            .filter(|j| j.leg_mouths.len() == 2)
            .all(|j| j.splitter_islands.is_empty()),
        "distinct median ends must stay separate"
    );
}

#[test]
fn unmarked_turn_is_scoped_to_the_matching_scheduled_trip_shape() {
    use eo_streetscape::geom2d::{add, dist, normalize, scale, sub};
    use eo_streetscape::ingest::SourceServiceTurn;
    use eo_streetscape::section::LaneRole;
    let mut s = source();
    let mut input = road("a", -110., 0., 2);
    input.turn_lanes_forward = vec![LaneRoleHint::ThroughLeft, LaneRoleHint::ThroughOnly];
    let mut branch = SourceWay::simple("b", "Lower", "secondary", vec![[0., 0.], [0., 120.]]);
    branch.oneway = SourceOneway::Forward;
    branch.lanes = Some(1);
    branch.lanes_forward = Some(1);
    s.ways.extend([input, road("c", 0., 130., 2), branch]);
    let before = build(&s);
    let g = &before.contract.traffic_graph;
    let a = lanes(g, "a", 1)
        .into_iter()
        .find(|lane| lane.role == LaneRole::ThroughOnly)
        .unwrap();
    let b = lanes(g, "b", 1)[0];
    let j = before
        .network
        .clusters
        .iter()
        .min_by(|r, s| dist(r.center, [0.; 2]).total_cmp(&dist(s.center, [0.; 2])))
        .unwrap();
    assert!(!j.signalized);
    assert!(
        !g.turn_arcs
            .iter()
            .any(|arc| arc.from_lane_id == a.id && arc.to_lane_id == b.id)
    );
    let flat = |v: [f64; 3]| [v[0], v[2]];
    let p = flat(*a.centerline_3d.last().unwrap());
    let q = flat(b.centerline_3d[0]);
    let u = normalize(sub(p, flat(a.centerline_3d[a.centerline_3d.len() - 2])));
    let v = normalize(sub(flat(b.centerline_3d[1]), q));
    let curve = [p, add(p, scale(u, 3.)), sub(q, scale(v, 3.)), q];
    let feed = "af".repeat(32);
    s.service_turns.push(SourceServiceTurn {
        id: "schedule".into(),
        agency: "Transit".into(),
        route_id: "19".into(),
        shape_id: "west".into(),
        feed_sha256: feed.clone(),
        via_id: 17,
        pos: j.center,
        junction_id: j.id,
        from_way: "a".into(),
        to_way: "b".into(),
        from_corridor_id: a.corridor_id,
        to_corridor_id: b.corridor_id,
        from_lane_id: a.id,
        to_lane_id: b.id,
        from_direction: a.direction,
        to_direction: b.direction,
        movement: TurnMovement::Right,
        handles_m: [3.; 2],
        lane_control_xz: curve,
        rear_control_xz: curve,
        rear_stations_m: [0.; 2],
    });
    let confirmed = build(&s);
    let g2 = &confirmed.contract.traffic_graph;
    let arcs: Vec<_> = g2
        .turn_arcs
        .iter()
        .filter(|arc| arc.from_lane_id == a.id && arc.to_lane_id == b.id)
        .collect();
    assert_eq!(arcs.len(), 1);
    let arc = arcs[0];
    assert!(!arc.legal);
    assert!(g2.available_to_service(arc.id, "Transit", "19", "west", &feed));
    assert!(!g2.available_to_service(arc.id, "Transit", "20", "west", &feed));
    assert!(!g2.available_to_service(arc.id, "Transit", "19", "east", &feed));
    assert!(!g2.available_to_service(arc.id, "Transit", "19", "west", &"01".repeat(32)));
    assert!(dist(flat(arc.points_3d[0]), p) < 0.001);
    assert!(dist(flat(*arc.points_3d.last().unwrap()), q) < 0.001);
    let mut stale = s.clone();
    stale.service_turns[0].lane_control_xz[0][0] += 0.30;
    assert!(
        build(&stale)
            .contract
            .traffic_graph
            .service_movements
            .is_empty()
    );
    s.turn_restrictions.push(SourceTurnRestriction {
        id: "posted".into(),
        via_id: 17,
        from_way: "a".into(),
        to_way: "b".into(),
        pos: j.center,
        only: false,
    });
    assert!(
        build(&s)
            .contract
            .traffic_graph
            .service_movements
            .is_empty()
    );
}

#[test]
fn surveyed_curbs_bound_all_moving_lanes_and_shared_loading_space() {
    use eo_streetscape::ingest::{ObservedCurbSpan, ObservedSection, ParkingSideHint};
    let mut src = source();
    let mut w = road("block", -80., 80., 2);
    w.parking_left = ParkingSideHint::Parallel;
    w.parking_right = ParkingSideHint::Parallel;
    src.ways.push(w);
    let unregistered = build(&src);
    let corridor_id = unregistered.sections[0].corridor_id;
    // A directional street can have a curb policy on both sides without
    // the width to draw two extra parking lanes. Mirror the stronger curb.
    for (offsets_m, parking_samples, side) in [
        ([-3.85, 4.85], [3, 11], 1.0),
        ([-4.85, 3.85], [11, 3], -1.0),
    ] {
        src.curb_profiles.insert(
            corridor_id,
            ObservedSection {
                samples: 12,
                width_m: offsets_m[1] - offsets_m[0],
                parking: [Some(true); 2],
                trackside: None,
                divider: None,
                curb_span: Some(ObservedCurbSpan {
                    offsets_m,
                    curb_ids: [212, 213],
                    parking_samples,
                }),
            },
        );
        let w = build(&src);
        let sec = &w.sections[0];
        assert!((sec.carriage_left_m + offsets_m[0]).abs() < 1e-6);
        assert!((sec.carriage_right_m - offsets_m[1]).abs() < 1e-6);
        let vehicles: Vec<_> = sec
            .strips
            .iter()
            .filter(|s| s.kind == StripKind::Travel)
            .collect();
        assert_eq!(vehicles.len(), 2);
        assert!(
            vehicles
                .iter()
                .all(|s| s.direction == 1 && s.width() >= eo_streetscape::validate::BUS_MIN_LANE_M)
        );
        let bays: Vec<_> = sec
            .strips
            .iter()
            .filter(|s| s.kind == StripKind::Parking && s.parking_hint != ParkingSideHint::None)
            .collect();
        assert_eq!(bays.len(), 1);
        assert!(side * bays[0].center_u() > 0.);
        assert!(eo_streetscape::validate::validate_world(&w).is_zero_error());
        assert_eq!(lanes(&w.contract.traffic_graph, "block", 1).len(), 2);
    }
}

#[test]
fn no_parking_does_not_remove_the_surveyed_roadside_or_create_extra_lanes() {
    use eo_streetscape::ingest::{ObservedCurbSpan, ObservedSection};
    let mut src = source();
    let mut block = road("block", -80., 80., 2);
    block.oneway = SourceOneway::Both;
    block.lanes_forward = Some(1);
    block.lanes_backward = Some(1);
    src.ways.push(block);
    let id = build(&src).sections[0].corridor_id;
    src.curb_profiles.insert(
        id,
        ObservedSection {
            samples: 19,
            width_m: 15.18,
            parking: [Some(false); 2],
            trackside: None,
            divider: None,
            curb_span: Some(ObservedCurbSpan {
                offsets_m: [-5.38, 9.8],
                curb_ids: [17, 18],
                parking_samples: [0, 0],
            }),
        },
    );
    let w = build(&src);
    let section = &w.sections[0];
    assert!((section.carriage_left_m - 5.38).abs() < 1e-6);
    assert!((section.carriage_right_m - 9.80).abs() < 1e-6);
    assert_eq!(lanes(&w.contract.traffic_graph, "block", 1).len(), 1);
    assert_eq!(lanes(&w.contract.traffic_graph, "block", -1).len(), 1);
    assert!(w.contract.parking_map.bays.is_empty());
    assert!(eo_streetscape::validate::validate_world(&w).is_zero_error());
}

#[test]
fn an_aisle_connected_to_a_service_road_has_no_second_cut_on_the_parallel_street() {
    use eo_streetscape::ingest::{LotStallAngle, SourceDriveway, SourceLot};
    let mut src = source();
    let mut road = SourceWay::simple(
        "public",
        "Public",
        "residential",
        vec![[-80., -12.], [80., -12.]],
    );
    road.oneway = SourceOneway::Both;
    road.lanes = Some(2);
    src.ways.push(road);
    let mouth = [0., 0.];
    src.lots.push(SourceLot {
        id: "lot".into(),
        polygon: vec![[0., -5.], [24., -5.], [24., 10.], [0., 10.]],
        stall_angle: LotStallAngle::Deg90,
        entry_point: mouth,
        aisles: vec![vec![mouth, [22., 0.]]],
    });
    src.driveways.push(SourceDriveway {
        id: "lot-mouth".into(),
        curb_point: mouth,
        inner_point: [7., 0.],
        width_m: None,
    });
    let disconnected = build(&src);
    assert!(
        disconnected
            .access
            .driveways
            .iter()
            .any(|d| d.source_id == "lot-mouth")
    );
    let mut approach = SourceWay::simple("service", "", "service", vec![[-50., 0.], mouth]);
    approach.oneway = SourceOneway::Forward;
    approach.lanes = Some(1);
    src.ways.push(approach);
    let connected = build(&src);
    assert!(
        connected
            .access
            .parking_lots
            .iter()
            .any(|l| l.source_id == "lot")
    );
    assert!(
        !connected
            .access
            .driveways
            .iter()
            .any(|d| d.source_id == "lot-mouth" || d.source_id.starts_with("entry:lot"))
    );
}

#[test]
fn signed_median_stalls_are_clear_of_traffic_and_of_the_loading_zone() {
    use eo_streetscape::contract::{MarkingKind, ParkingBayKind};
    use eo_streetscape::geom2d::{
        add, arc_lengths, polygons_strictly_overlap, right_normal, sample_polyline, scale,
    };
    use eo_streetscape::ingest::{
        MedianParking, MedianStall, ObservedDivider, ObservedSection, OuterCurbUse, ParkingFixture,
    };
    let rb = Rulebook::bundled("us-ca-sf").unwrap();
    for sign in [-1i8, 1] {
        let mut src = source();
        for (id, x, y) in [("out", -120., 5.), ("back", 120., -5.)] {
            let mut w = road(id, x, -x, 2);
            w.points = vec![[x, y], [-x, y]];
            src.ways.push(w);
        }
        let old = build(&src);
        let sec = old
            .sections
            .iter()
            .find(|s| s.strips.iter().any(|x| x.kind == StripKind::Median))
            .unwrap();
        let points = &old.network.corridors[sec.corridor_idx].points;
        let offsets = if sign < 0 {
            [-16., 3., 4.5, 15.]
        } else {
            [-15., -4.5, -3., 16.]
        };
        let row = usize::from(sign > 0);
        let fixture = |id: String, s: f64, along: f64, size_m: [f64; 2]| {
            let (pt, t) = sample_polyline(points, &arc_lengths(points), s + along);
            ParkingFixture {
                asset: id,
                point: add(
                    pt,
                    scale(right_normal(t), offsets[1 + row] + 0.55 * sign as f64),
                ),
                size_m,
            }
        };
        let fixtures = [96., 99.3, 105.2, 108.45]
            .into_iter()
            .enumerate()
            .map(|(i, s)| MedianStall {
                number: i as u32 + 1,
                post: fixture(format!("post-{i}"), s, -1., [0.305, 0.61]),
                stop: fixture(format!("stop-{i}"), s, 0., [0.915, 0.203]),
            })
            .collect();
        let owner = MedianParking {
            side: sign,
            zone: 1,
            fixtures,
            outer: [
                OuterCurbUse {
                    zone: 2,
                    loading: row != 0,
                },
                OuterCurbUse {
                    zone: 3,
                    loading: row != 1,
                },
            ],
        };
        src.curb_profiles.insert(
            sec.corridor_id,
            ObservedSection {
                samples: 12,
                width_m: offsets[3] - offsets[0],
                parking: [Some(row == 0), Some(row == 1)],
                curb_span: None,
                trackside: None,
                divider: Some(ObservedDivider {
                    curb_reserve: None,
                    samples: 12,
                    offsets_m: offsets,
                    blockfaces: [1, 2, 3, 4],
                    median_parking: Some(owner),
                }),
            },
        );
        let w = build(&src);
        let section = &w.sections[sec.corridor_idx];
        let median = section
            .strips
            .iter()
            .find(|s| s.kind == StripKind::Median)
            .unwrap();
        assert!((median.width() - 1.5).abs() < 1e-6);
        assert!(
            section
                .strips
                .iter()
                .filter(|b| b.kind == StripKind::Travel)
                .all(|s| s.width() >= 3.048)
        );
        let stalls = w
            .contract
            .parking_map
            .bays
            .iter()
            .filter(|b| b.kind == ParkingBayKind::AccessibleStall)
            .collect::<Vec<_>>();
        assert_eq!(stalls.len(), 4);
        let min = rb.parking_accessible_space().unwrap();
        for (i, &b) in stalls.iter().enumerate() {
            assert!(b.length_m >= min.length && b.width_m >= min.car_width);
            let adj = w
                .contract
                .traffic_graph
                .lanes
                .iter()
                .find(|l| l.id == b.adjacent_lane_id)
                .unwrap();
            assert_eq!(adj.direction, sign);
            assert!(
                w.contract
                    .parking_map
                    .no_park_masks
                    .iter()
                    .all(|m| !polygons_strictly_overlap(&m.polygon_2d, &b.polygon_2d, 0.02))
            );
            assert!(stalls[..i].iter().all(|o| !polygons_strictly_overlap(
                &o.polygon_2d,
                &b.polygon_2d,
                0.02
            )));
        }
        assert!(
            w.contract
                .markings
                .iter()
                .filter(
                    |s| s.kind == MarkingKind::ParkingStallTick && s.color_rgb[2] > s.color_rgb[0]
                )
                .count()
                > 8
        );
        assert!(
            !w.contract
                .parking_map
                .bays
                .iter()
                .filter(|b| b.kind == ParkingBayKind::ParallelCurbBay)
                .any(|b| b.curb_side != 1
                    || w.contract
                        .traffic_graph
                        .lanes
                        .iter()
                        .any(|l| l.id == b.adjacent_lane_id && l.direction != sign))
        );
        let p = src
            .curb_profiles
            .get_mut(&sec.corridor_id)
            .unwrap()
            .divider
            .as_mut()
            .unwrap()
            .median_parking
            .as_mut()
            .unwrap();
        p.fixtures[2].stop.asset = p.fixtures[0].stop.asset.clone();
        assert!(StreetscapeWorld::build_with_rulebook(&src, &rb, &FlatElevation(10.)).is_err());
    }
}

#[test]
fn measured_median_rows_preserve_both_arms_of_a_nearly_straight_t() {
    use eo_streetscape::contract::ParkingBayKind;
    use eo_streetscape::geom2d::polyline_length;
    use eo_streetscape::ingest::{MedianCurbReserve, ObservedDivider, ObservedSection};
    for drift in [-0.012, 0.01] {
        let mut src = source();
        for (id, a, b) in [
            ("western", [-100., 0.], [0., 0.]),
            ("eastern", [0., 0.], [100., drift]),
        ] {
            let mut w = SourceWay::simple(id, "Avenue", "secondary", vec![a, b]);
            w.lanes = Some(4);
            w.lanes_forward = Some(2);
            w.lanes_backward = Some(2);
            w.median_width_m = Some(7.);
            src.ways.push(w);
        }
        src.ways.push(SourceWay::simple(
            "spur",
            "Branch",
            "residential",
            vec![[0., 0.], [0., 80.]],
        ));
        let base = build(&src);
        let mut ids = Vec::new();
        for c in &base.network.corridors {
            if c.divided_median_m <= 0. {
                continue;
            }
            ids.push(c.id);
            let right = if ids.len() == 1 { 16. } else { 18. };
            src.curb_profiles.insert(
                c.id,
                ObservedSection {
                    samples: 16,
                    width_m: right + 15.,
                    parking: [Some(true); 2],
                    curb_span: None,
                    trackside: None,
                    divider: Some(ObservedDivider {
                        offsets_m: [-15., -4.5, -3., right],
                        samples: 16,
                        blockfaces: [2, 3, 5, 7],
                        median_parking: None,
                        curb_reserve: Some(MedianCurbReserve {
                            edge: 5,
                            zone: 15,
                            outer: [12, 17],
                        }),
                    }),
                },
            );
        }
        assert_eq!(ids.len(), 2);
        let built = build(&src);
        let mut count = 0;
        for c in &built.junctions.trimmed_corridors {
            if !ids.contains(&c.corridor_id) {
                continue;
            }
            count += 1;
            assert!(
                polyline_length(&c.centerline) > 65.,
                "trim {}, {}",
                c.trim_start_m,
                c.trim_end_m
            );
            let strips = &built.sections[c.corridor_idx].strips;
            let median = strips.iter().find(|s| s.kind == StripKind::Median).unwrap();
            assert!((median.width() - 1.5).abs() < 1e-6);
            assert!(strips.iter().any(|s| s.kind == StripKind::Parking
                && (s.u_lo - median.u_hi).abs() < 1e-5
                && s.width() > 5.));
        }
        assert_eq!(count, 2);
        // A signed curb without wheel-stop pairs is not an inventoried stall.
        assert!(
            built
                .contract
                .parking_map
                .bays
                .iter()
                .all(|s| s.kind != ParkingBayKind::AccessibleStall)
        );
    }
}

#[test]
fn ramp_handoff_obeys_structure_evidence() {
    use eo_streetscape::structures_handoff::StructureRegime as Regime;
    let mut src = source();
    for (id, at, bridge, tunnel) in [
        ("surface", 0., false, false),
        ("over", 60., true, false),
        ("under", 120., false, true),
    ] {
        let mut r = road(id, -90., 90., 1);
        r.points = vec![[-90., at], [90., at]];
        r.highway = "secondary_link".into();
        r.bridge = bridge;
        r.tunnel = tunnel;
        src.ways.push(r);
    }
    let scene = build(&src);
    for (id, want) in [
        ("surface", Regime::Ground),
        ("over", Regime::Deck),
        ("under", Regime::Tunnel),
    ] {
        let spec = scene
            .handoff
            .corridors
            .iter()
            .find(|c| c.way_id == id)
            .unwrap();
        assert_eq!(spec.regime, want, "{id}");
    }
}
