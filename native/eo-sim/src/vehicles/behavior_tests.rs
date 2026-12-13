use super::*;
use crate::network::{LaneBuild, LanePass, NetworkBuild, VehicleEnvelope};
use crate::standards::{SignalTiming, Standards};

fn road(paint: bool) -> Network {
    straight_road(paint, false)
}

fn straight_road(paint: bool, native: bool) -> Network {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let lane = |key: &str, segment: &str, start: f64, end: f64, z: f64| LaneBuild {
        key: key.into(),
        segment: segment.into(),
        street: "Synthetic through road".into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 4.0,
        points: vec![[start, z], [end, z]],
        start_node: [start, 0.0],
        end_node: [end, 0.0],
        max_speed: 12.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    let mut surfaces = vec![(0, vec![[0.0, 0.0], [240.0, 24.0]]), (1, vec![[0.0, 0.0], [240.0, 24.0]])];
    if native {
        surfaces.extend([(2, vec![[0.0, 24.0], [160.0, 40.0]]), (3, vec![[0.0, 24.0], [160.0, 40.0]])]);
    }
    net.add(NetworkBuild {
        lanes: vec![
            lane("right", "midblock", 0.0, 240.0, 2.0),
            lane("left", "midblock", 0.0, 240.0, -2.0),
            lane("right-out", "outbound", 240.0, 400.0, 2.0),
            lane("left-out", "outbound", 240.0, 400.0, -2.0),
        ],
        passing: if paint { vec![(0, LanePass { to: 1, span: [15.0, 225.0] })] } else { vec![] },
        lane_surfaces: surfaces,
        following_time_gap_s: Some(3.0),
        continuous_lane_heading: native,
        ..Default::default()
    });
    net
}

fn put(fleet: &mut Fleet, net: &Network, rng: &mut Mulberry32, lane: LaneId, arc: f64, speed: f64) {
    assert!(fleet.spawn(net, &[lane], rng, 1));
    let i = fleet.len() - 1;
    fleet.cars[i].kind = 0;
    (fleet.cars[i].len, fleet.cars[i].wid) = presented(0);
    fleet.place(net, i, lane, arc, speed);
}

#[test]
fn drivers_yield_where_paved_lanes_cross_between_routing_nodes() {
    let mut net = Network::new(road(false).timing);
    let lane = |key: &str, points: Vec<P2>, max_speed| LaneBuild {
        key: key.into(), segment: key.into(), street: key.into(), highway: "secondary".into(),
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 3.8125,
        start_node: points[0], end_node: *points.last().unwrap(), points, max_speed,
        control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![
            lane("bend", vec![[-5.07683, 28.50245], [2.11251, 35.86366], [231.36501, 176.92320]], 7.2),
            lane("through", vec![[-50.75168, 116.18467], [-9.18918, 62.37217], [32.37332, 8.55967]], 12.0),
        ],
        ..Default::default()
    });
    let mut rng = Mulberry32::new(1);
    let mut fleet = Fleet::default();
    put(&mut fleet, &net, &mut rng, 0, 4.841552, 3.304379);
    put(&mut fleet, &net, &mut rng, 1, 82.624525, 4.218671);
    for (i, (len, wid, cap)) in [(4.869338, 2.050000, 6.720406), (4.089998, 2.124918, 12.0)].into_iter().enumerate() {
        (fleet.cars[i].len, fleet.cars[i].wid, fleet.cars[i].max_speed) = (len, wid, cap);
        fleet.write_pose(&net, i);
    }
    let grid = Grid::new(PERSON_CELL_M);
    for step in 0..360 {
        let ctx = StepCtx {
            net: &net, time: step as f64 * FIXED_STEP_S, seed_int: 1,
            homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true,
        };
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        let body = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
        assert_eq!(geom::obb_penetration(body(0), body(1)), 0.0, "bodies touch at step {step}");
    }
    assert!(fleet.cars[0].arc > 24.0 && fleet.cars[1].arc > 100.0, "both cars must clear the crossing");
}

#[test]
fn a_turn_reserves_space_against_the_receiving_roads_opposing_lane() {
    let mut net = Network::new(road(false).timing);
    let lane = |key: &str, segment: &str, points, start_node, end_node| LaneBuild {
        key: key.into(), segment: segment.into(), street: segment.into(), highway: "secondary".into(),
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 3.8125,
        points, start_node, end_node, max_speed: 7.2, control: ControlKind::None,
        outgoing: None, legal: None, tile: None, level: 0,
    };
    let node = [-0.08, 8.62];
    let far = [-71.0, -157.0];
    net.add(NetworkBuild {
        lanes: vec![
            lane("approach", "cross street", vec![[237.45817, -95.08937], [-1.26292, 7.04824]], [237.0, -95.0], node),
            lane("exit", "receiving", vec![[1.67270, 7.87267], [-69.30023, -158.45860]], node, far),
            lane("opposing", "receiving", vec![[-72.80685, -156.96234], [-1.83392, 9.36893]], far, node),
            lane("continues", "continuation", vec![[-1.83754, 9.37047], [191.31453, 462.03921]], node, [191.0, 462.0]),
        ],
        ..Default::default()
    });
    let mut rng = Mulberry32::new(1);
    let mut fleet = Fleet::default();
    put(&mut fleet, &net, &mut rng, 0, 245.0, 0.0);
    put(&mut fleet, &net, &mut rng, 2, 159.0, 3.0);
    for i in 0..2 {
        fleet.cars[i].kind = 3;
        (fleet.cars[i].len, fleet.cars[i].wid) = (12.690001, 3.120000);
        fleet.write_pose(&net, i);
    }
    let approach = &net.lanes[0];
    let turn = approach.links.iter().position(|link| link.to == 1 && link.movement == Movement::Right).unwrap() as u16;
    let movement = net.movement_index(approach.end_node, 0, turn).unwrap();
    fleet.take_claim(0, approach.end_node, movement);
    let gap = fleet.reserved_turn_gap(&net, 1);
    assert!((0.0..7.0).contains(&gap), "the opposing bus can run into the turn sweep: {gap}");
    fleet.release_claim(0);
    assert!(fleet.reserved_turn_gap(&net, 1).is_infinite());
}

#[test]
fn a_driver_brakes_for_a_red_bar_far_upstream_of_the_junction() {
    use eo_data::sim_source::{Oneway, SimRoad, SimSource, TrafficLimitLine, TrafficPlan};
    use crate::native::{NativeSource, tiles_around};

    let paths = eo_data::DataPaths::discover().unwrap();
    let base = crate::native::load(&paths).unwrap();
    let make = |id: &str, points| SimRoad {
        id: id.into(), name: id.into(), highway: "secondary".into(), oneway: Oneway::Forward,
        lanes: Some(1), maxspeed: "25 mph".into(), sidewalk: "both".into(),
        bridge: false, tunnel: false, layer: 0, points,
    };
    let node = [130.0, 0.0];
    let roads = vec![make("main", vec![[0.0, 0.0], node, [220.0, 0.0]]),
        make("cross", vec![[130.0, -100.0], node, [130.0, 100.0]])];
    let source = NativeSource::new(SimSource { roads, signals: vec![node] }, base.dims, base.timing)
        .with_traffic_plan(TrafficPlan {
            limit_lines: vec![TrafficLimitLine {
                way: "main".into(), junction: node,
                edges: [[[45.5, 5.0], [45.5, -5.0]], [[45.0, 5.0], [45.0, -5.0]]],
            }],
            ..Default::default()
        });
    let mut net = Network::new(source.timing.clone());
    net.add(source.build(&tiles_around(100.0, 0.0, 190.0)));
    let incoming = net.lane_by_key("nmain:0-forward-1").unwrap();
    let lane = &net.lanes[incoming as usize];
    let ControlKind::Signal { junction, axis, stop_offset_m, .. } = lane.control else { panic!("no signal") };
    assert!(stop_offset_m > SIGNAL_LOOKAHEAD);
    let bar = lane.length - stop_offset_m;
    let signal = &net.junctions[junction as usize];
    let red = (0..signal.cycle_s.ceil() as u32).map(f64::from)
        .find(|&t| signal.aspect_at(axis as usize, t) == RED).unwrap();

    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(1);
    put(&mut fleet, &net, &mut rng, incoming, bar - 15.0, 8.0);
    let next = lane.links.iter().position(|l| l.movement == Movement::Through).unwrap();
    fleet.cars[0].next = next as u16;
    let grid = Grid::new(PERSON_CELL_M);
    let ctx = StepCtx {
        net: &net, time: red, seed_int: 1, homing_focus: None,
        visible: &|_, _| true, landing_clear: &|_| true,
    };
    for step in 0..480 {
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        let car = &fleet.cars[0];
        assert_eq!(car.lane, incoming);
        assert!(car.arc + car.len / 2.0 <= bar, "the nose crossed a red bar on step {step}");
    }
    let car = &fleet.cars[0];
    assert!(car.speed <= STALL_SPEED_MS && bar - (car.arc + car.len / 2.0) < 0.5);
}

#[test]
fn a_bus_checks_between_sweep_samples_for_a_stopped_van() {
    let mut net = Network::new(road(false).timing);
    // The measured approach and receiving lanes from the overlap at tile 0,5,
    // expressed in the bus's approach frame.
    let lane = |key: &str, segment: &str, points: Vec<P2>, start_node, end_node| LaneBuild {
        key: key.into(), segment: segment.into(), street: segment.into(), highway: "secondary".into(),
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 3.8125,
        points, start_node, end_node, max_speed: 11.176, control: ControlKind::None,
        outgoing: None, legal: None, tile: None, level: 0,
    };
    let start = [0.0, -84.490846];
    let junction = [0.0, 0.0];
    net.add(NetworkBuild {
        lanes: vec![
            lane("bus", "approach", vec![start, junction], start, junction),
            lane("van", "approach", vec![[3.8125, start[1]], [3.8125, 0.0]], start, junction),
            lane("exit", "receiving", vec![[6.353064, 3.571600], [-114.223611, 3.350713]], junction, [-114.0, 0.0]),
        ],
        ..Default::default()
    });
    let mut rng = Mulberry32::new(1);
    let mut fleet = Fleet::default();
    put(&mut fleet, &net, &mut rng, 0, 70.0, 0.0);
    put(&mut fleet, &net, &mut rng, 1, 74.765297, 0.0);
    (fleet.cars[0].len, fleet.cars[0].wid) = (12.690001, 3.120000);
    (fleet.cars[1].len, fleet.cars[1].wid) = (5.541000, 2.551597);
    fleet.write_pose(&net, 0);
    fleet.write_pose(&net, 1);
    let grid = Grid::new(PERSON_CELL_M);
    let turn = net.lanes[0].links.iter().position(|link| link.to == 2).unwrap();
    assert_eq!(net.lanes[0].links[turn].movement, Movement::Right);
    fleet.sense(&net, &[], &[], &grid, &[]);
    assert!(!fleet.turn_path_clear(&net, 0, turn));

    fleet.place(&net, 1, 1, 65.0, 0.0);
    fleet.sense(&net, &[], &[], &grid, &[]);
    assert!(fleet.turn_path_clear(&net, 0, turn));
}

#[test]
fn a_turning_bus_yields_when_its_tail_would_swing_into_a_walker() {
    let mut net = Network::new(road(false).timing);
    let lane = |key: &str, a, b| LaneBuild {
        key: key.into(), segment: key.into(), street: key.into(), highway: "residential".into(),
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 4.0,
        points: vec![a, b], start_node: a, end_node: b, max_speed: 10.0,
        control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![lane("approach", [0.0, -45.0], [0.0, 0.0]), lane("exit", [0.0, 0.0], [-45.0, 0.0])],
        ..Default::default()
    });
    let mut rng = Mulberry32::new(3);
    let mut fleet = Fleet::default();
    put(&mut fleet, &net, &mut rng, 0, 24.0, 4.0);
    let car = &mut fleet.cars[0];
    car.kind = 3;
    (car.len, car.wid) = presented(3);
    car.corner_from = 0;
    car.corner_link = 0;
    car.lane = 1;
    let beside_tail = [0.0, -car.len / 2.0 - PERSON_CAPSULE_R_M / 2.0];
    assert!(person_sweep_gap(beside_tail, PERSON_CAPSULE_R_M, car, 1.0, &|d| (0.0, d, 0.0)) > 0.0);
    assert_eq!(person_sweep_gap(beside_tail, PERSON_CAPSULE_R_M, car, 1.0, &|d| (0.0, -d, 0.0)), 0.0);
    let plan = car.corner_plan(&net).unwrap();
    let motion = MovementPose::new(&net.lanes[0], &net.lanes[1], plan, car.len);
    let (sx, sz, heading) = motion.at(plan.arc_len * 0.40);
    let (sin, cos) = heading.sin_cos();
    let rear = car.len * 0.44;
    let side = car.wid * 0.44;
    let (wx, wz) = (sx - sin * rear + cos * side, sz - cos * rear - sin * side);
    fleet.write_pose(&net, 0);
    assert!(wz < fleet.z[0]);
    assert!(geom::obb_clearance(wx, wz, (fleet.x[0], fleet.z[0], fleet.yaw[0], fleet.cars[0].len, fleet.cars[0].wid)) > PERSON_CAPSULE_R_M);

    let mut grid = Grid::new(PERSON_CELL_M);
    grid.build(&[wx], &[wz], PERSON_CELL_M, |_| true);
    fleet.sense(&net, &[wx], &[wz], &grid, &[]);
    assert!(fleet.person_gap[0].is_finite(), "the walker is behind the forward sensor");
    let ctx = StepCtx { net: &net, time: 1.0, seed_int: 3, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
    for step in 1..=120 {
        fleet.sense(&net, &[wx], &[wz], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        assert!(geom::obb_clearance(wx, wz, (fleet.x[0], fleet.z[0], fleet.yaw[0], fleet.cars[0].len, fleet.cars[0].wid)) >= PERSON_CAPSULE_R_M - 1e-9);
    }
    assert_eq!(fleet.spd[0], 0.0);
    let stopped = fleet.cars[0].corner_s;
    let clear = Grid::new(PERSON_CELL_M);
    fleet.sense(&net, &[], &[], &clear, &[]);
    fleet.sense_person(&net, TrafficObstacle {
        pos: [wx, wz], yaw: 0.0, length: PERSON_CAPSULE_R_M * 2.0, width: PERSON_CAPSULE_R_M * 2.0, level: 0,
    });
    assert!(fleet.person_gap[0].is_finite(), "the local player gets the same clearance check");
    fleet.sense(&net, &[], &[], &clear, &[]);
    fleet.act(&ctx, FIXED_STEP_S, &mut rng, 121);
    assert!(fleet.cars[0].corner_s > stopped);
}

#[test]
fn a_car_sees_a_player_beyond_a_tangent_lane_join() {
    let mut net = Network::new(road(false).timing);
    let lane = |key: &str, points: Vec<P2>| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: "Bend".into(),
        highway: "residential".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.5,
        start_node: points[0],
        end_node: *points.last().unwrap(),
        points,
        max_speed: 8.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![
            lane("approach", vec![[0.0, -20.0], [0.0, 0.0]]),
            lane("bend", vec![[0.0, 0.0], [0.0, 2.0], [1.0, 4.0], [3.0, 5.0], [15.0, 5.0]]),
        ],
        continuous_lane_heading: true,
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(7);
    put(&mut fleet, &net, &mut rng, 0, 16.0, 5.0);
    let link = &net.lanes[0].links[0];
    assert_eq!(link.plan.as_ref().unwrap().arc_len, 0.0);
    fleet.cars[0].next = 0;
    fleet.cars[0].claim_node = net.lanes[0].end_node;
    let grid = Grid::new(PERSON_CELL_M);
    fleet.sense(&net, &[], &[], &grid, &[]);
    let person = TrafficObstacle {
        pos: [3.0, 5.0],
        yaw: 0.0,
        length: PERSON_CAPSULE_R_M * 2.0,
        width: PERSON_CAPSULE_R_M * 2.0,
        level: 0,
    };
    let car = &fleet.cars[0];
    assert!(cross_corridor_gap(
        fleet.x[0], fleet.z[0], fleet.yaw[0], car.len, car.wid,
        person.pos[0], person.pos[1], person.yaw, person.length, person.width, 20.0,
    ).is_none());
    fleet.sense_person(&net, person);
    assert!(fleet.person_gap[0].is_finite(), "sense the player before crossing the lane join");
}

#[test]
fn aligned_native_lanes_hand_off_without_holding_the_car_at_the_join() {
    let net = straight_road(false, true);
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(7);
    put(&mut fleet, &net, &mut rng, 0, 220.0, 8.0);
    let index = net.lanes[0].links.iter().position(|l| l.to == 2).unwrap();
    fleet.cars[0].next = index as u16;
    let movement = net.lanes[0].links[index].plan.as_ref().unwrap();
    assert_eq!(movement.arc_len, 0.0);
    assert!(movement.pose_at(0.0).2.is_finite());
    let grid = Grid::new(PERSON_CELL_M);
    let mut crossed = false;
    for step in 1..=240 {
        let x = fleet.x[0];
        let ctx = StepCtx { net: &net, time: step as f64 * FIXED_STEP_S, seed_int: 7, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        if fleet.cars[0].lane == 2 {
            assert!(!fleet.cars[0].cornering());
            let expected = x + fleet.spd[0] * FIXED_STEP_S;
            assert!((fleet.x[0] - expected).abs() < 1e-8);
            assert!(fleet.surface_y[0] >= 24.0);
            crossed = true;
            break;
        }
    }
    assert!(crossed, "pilot never reached the aligned lane");
}

fn short_straight_join(gap: f64, receiving_length: f64, receiving_control: ControlKind, exit_height: Option<f64>) -> Network {
    let mut net = Network::new(road(false).timing);
    let lane = |key: &str, start, end, start_node, end_node, control| LaneBuild {
        key: key.into(), segment: key.into(), street: "Through road".into(), highway: "secondary".into(),
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 4.0,
        points: vec![[start, 0.0], [end, 0.0]], start_node: [start_node, 0.0], end_node: [end_node, 0.0],
        max_speed: 8.0, control, outgoing: None, legal: None, tile: None, level: 0,
    };
    let receiving_end = gap + receiving_length;
    let mut lane_surfaces = vec![(0, vec![[0.0, 0.0], [120.0, 0.0]])];
    if let Some(height) = exit_height {
        lane_surfaces.push((1, vec![[0.0, height], [receiving_length, height]]));
    }
    net.add(NetworkBuild {
        lanes: vec![
            lane("approach", -120.0, 0.0, -120.0, 0.0, ControlKind::None),
            lane("receiving", gap, receiving_end, 0.0, receiving_end.max(0.5), receiving_control),
            lane("onward", receiving_end + 0.02, 300.0, receiving_end.max(0.5), 300.0, ControlKind::None),
        ],
        lane_surfaces,
        continuous_lane_heading: true,
        ..Default::default()
    });
    net
}

#[test]
fn short_straight_join_preserves_travel_on_entry_and_exit() {
    let net = short_straight_join(0.02, 120.0, ControlKind::None, Some(0.0));
    let plan = net.lanes[0].links[0].plan.as_ref().unwrap();
    assert_eq!(plan.kind, PlanKind::Line);
    assert_eq!(plan.arc_len, 0.02);
    let grid = Grid::new(PERSON_CELL_M);
    let ctx = StepCtx {
        net: &net, time: 0.0, seed_int: 7, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true,
    };
    for (approach, finishing_step) in [(0.04, 1), (0.125, 2)] {
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(7);
        put(&mut fleet, &net, &mut rng, 0, net.lanes[0].length - approach, 8.0);
        fleet.cars[0].pace = 1.0;
        fleet.cars[0].max_speed = 8.0;
        for step in 1..=finishing_step {
            let x = fleet.x[0];
            let travelled = fleet.cars[0].travelled;
            fleet.sense(&net, &[], &[], &grid, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet.settle_claims(&net);
            let car = &fleet.cars[0];
            let distance = car.speed * FIXED_STEP_S;
            assert_eq!(car.lane, 1);
            assert_eq!(car.cornering(), step < finishing_step);
            assert_eq!(car.claim_node, net.lanes[0].end_node);
            assert!(car.speed > 7.5);
            assert!((fleet.x[0] - x - distance).abs() < 1e-9);
            assert!((car.travelled - travelled - distance).abs() < 1e-9);
        }
    }
}

#[test]
fn short_straight_join_carry_respects_the_next_stop_station() {
    let net = short_straight_join(0.02, 0.07, ControlKind::MappedStop {
        id: 1, all_way: true, stop_offset_m: 0.0, bar_depth_m: 0.5,
    }, Some(0.0));
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(7);
    put(&mut fleet, &net, &mut rng, 0, net.lanes[0].length - 0.03, 8.0);
    let grid = Grid::new(PERSON_CELL_M);
    let ctx = StepCtx {
        net: &net, time: 0.0, seed_int: 7, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true,
    };
    for step in 1..=2 {
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        let car = &fleet.cars[0];
        assert_eq!(car.lane, 1);
        assert!(!car.cornering());
        assert_eq!(car.arc, stops::stop_station(&net, car).unwrap());
        assert_eq!(car.claim_node, net.lanes[0].end_node);
        assert!(fleet.slot(net.lanes[1].end_node).is_none());
    }
    assert_eq!(fleet.cars[0].speed, 0.0);
}

#[test]
fn short_straight_join_requires_compatible_measured_heights() {
    for (gap, height) in [(0.02, Some(0.8)), (0.02, None), (0.0, Some(0.8))] {
        let net = short_straight_join(gap, 120.0, ControlKind::None, height);
        let plan = net.lanes[0].links[0].plan.as_ref().unwrap();
        assert_eq!(plan.kind, PlanKind::Line);
        assert_eq!(plan.arc_len, geom::LEGACY_LINE_MIN_M);
    }
}

#[test]
fn replacement_reserves_the_incoming_models_dimensions() {
    let simulation_footprints = ["sedan", "taxi", "truck", "bus"].map(|kind| serde_json::json!({
        "kind": kind, "catalogue_models": ["short", "long"],
    }));
    let json = serde_json::json!({
        "avatar_height_m": 1.75,
        "vehicles": [
            {"model":"short", "chassis_contact":{"min_xz_m":[-0.9,-2.0],"max_xz_m":[0.9,2.0]}},
            {"model":"long", "chassis_contact":{"min_xz_m":[-1.4,-5.75],"max_xz_m":[1.4,6.0]}}
        ],
        "simulation_footprints": simulation_footprints,
    });
    let report = std::sync::Arc::new(crate::vehicle_catalogue::ScaleReport::read(json.to_string().as_bytes()).unwrap());
    let seed = (1..500).find(|&seed| {
        report.vehicle(seed, 0, 0).unwrap().model == "short" && report.vehicle(seed, 2, 0).unwrap().model == "long"
    }).unwrap();
    let net = road(false).with_model_footprints(report.clone(), None);
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(1);
    assert!(fleet.spawn(&net, &[0], &mut rng, seed));
    let car = &fleet.cars[0];
    assert_eq!(Some((car.len, car.wid)), report.driving_dimensions(seed, car.id, car.kind));
    put(&mut fleet, &net, &mut rng, 0, 98.5, 0.0);
    fleet.cars[0].kind = 0;
    (fleet.cars[0].len, fleet.cars[0].wid) = report.driving_dimensions(seed, 0, 0).unwrap();
    fleet.place(&net, 0, 0, 40.0, 0.0);

    assert!(!fleet.insert_blocked(&net, 0, 90.0, 0));
    let landing = fleet.prepare_landing(&net, 0, Some(seed));
    assert!(fleet.landing_blocked(&net, 0, 90.0, landing));
    assert!(!fleet.landing_blocked(&net, 0, 60.0, landing));
    fleet.replace(&net, 0, 0, 60.0, 0.0, seed);
    let c = &fleet.cars[0];
    assert_eq!((c.id, c.len, c.wid), (2, 12.0, 2.8));
}

#[test]
fn measured_clearance_filters_insertions_and_routes_by_vehicle_dimensions() {
    let mut net = Network::new(road(false).timing);
    let lane = |key: &str, a: geom::P2, b: geom::P2| LaneBuild {
        key: key.into(), segment: key.into(), street: key.into(), highway: "residential".into(),
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 4.0,
        points: vec![a, b], start_node: a, end_node: b, max_speed: 10.0,
        control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
    };
    let envelope = VehicleEnvelope::new(6.0, 2.6).unwrap();
    assert!(VehicleEnvelope::new(6.0, f64::NAN).is_none());
    net.add(NetworkBuild {
        lanes: vec![
            lane("approach", [0.0, 0.0], [100.0, 0.0]),
            lane("restricted", [100.0, 0.0], [200.0, 0.0]),
            lane("alternate", [100.0, 0.0], [180.0, 60.0]),
            lane("restricted-exit", [200.0, 0.0], [300.0, 0.0]),
            lane("alternate-exit", [180.0, 60.0], [260.0, 120.0]),
        ],
        vehicle_envelopes: vec![(1, envelope)],
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(4);
    put(&mut fleet, &net, &mut rng, 0, 75.0, 6.0);
    let restricted = net.lanes[0].links.iter().position(|l| l.to == 1).unwrap();
    let alternate = net.lanes[0].links.iter().position(|l| l.to == 2).unwrap();
    assert!(net.lanes[0].links[alternate].drivable);
    let ctx = StepCtx { net: &net, time: 0.0, seed_int: 4, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
    for (length, width) in [(7.0, 2.3), (5.0, 2.9)] {
        fleet.cars[0].len = length;
        fleet.cars[0].wid = width;
        assert!(fleet.insert_blocked(&net, 1, 40.0, 0));
        assert!(fleet.landing_unfit(&net, 1, 40.0, 0, 3.0));
        assert!(fleet.repair_insert(&net, 1, 40.0, 0).is_none());
        assert_eq!(fleet.choose_next(&ctx, 0, &mut rng), alternate as u16);
        fleet.cars[0].next = restricted as u16;
        assert!(!fleet.begin_corner(&net, 0, 1, 0.0, 0.1, FIXED_STEP_S));
        assert_eq!(fleet.cars[0].lane, 0);
    }
    fleet.cars[0].len = 6.0;
    fleet.cars[0].wid = 2.6;
    assert!(!fleet.insert_blocked(&net, 1, 40.0, 0));
    assert!(!fleet.landing_unfit(&net, 1, 40.0, 0, 3.0));
    assert!(fleet.begin_corner(&net, 0, 1, 0.0, 0.1, FIXED_STEP_S));
}

fn stop_junction(controls: [bool; 4]) -> Network {
    let mut net = Network::new(road(false).timing);
    let arms: [geom::P2; 4] = [[0.0, 60.0], [60.0, 0.0], [0.0, -60.0], [-60.0, 0.0]];
    let mut lanes = Vec::new();
    for outgoing in [false, true] {
        for (side, &arm) in arms.iter().enumerate() {
            let (start, end) = if outgoing { ([0.0, 0.0], arm) } else { (arm, [0.0, 0.0]) };
            let dx = (end[0] - start[0]) / 60.0;
            let dz = (end[1] - start[1]) / 60.0;
            let offset = |p: geom::P2| [p[0] - 1.8 * dz, p[1] + 1.8 * dx];
            let control = if !outgoing && controls[side] {
                ControlKind::MappedStop { id: side as u64, all_way: controls == [true; 4], stop_offset_m: 6.5, bar_depth_m: 0.4 }
            } else {
                ControlKind::None
            };
            let key = format!("stop-fixture-{}", lanes.len());
            lanes.push(LaneBuild {
                key: key.clone(), segment: key, street: format!("Axis {}", side % 2), highway: "residential".into(),
                role: geom::LaneRole::Through, painted_through_mapped: false, width: 3.6,
                points: vec![offset(start), offset(end)], start_node: start, end_node: end, max_speed: 11.0,
                control, outgoing: None, legal: None, tile: None, level: 0,
            });
        }
    }
    net.add(NetworkBuild { lanes, ..Default::default() });
    net
}

fn stop_driver(fleet: &mut Fleet, net: &Network, rng: &mut Mulberry32, lane: LaneId, gap: f64, speed: f64) {
    put(fleet, net, rng, lane, 20.0, speed);
    let i = fleet.len() - 1;
    let next = net.lanes[lane as usize].links.iter().position(|link| link.to == 4 + (lane + 2) % 4).unwrap() as u16;
    fleet.cars[i].next = next;
    let station = stops::stop_station(net, &fleet.cars[i]).unwrap_or(net.lanes[lane as usize].length);
    fleet.place(net, i, lane, station - gap, speed);
    fleet.cars[i].next = next;
}

#[test]
fn a_mapped_minor_stop_is_complete_and_yields_to_cross_traffic() {
    let net = stop_junction([true, false, false, false]);
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(5);
    stop_driver(&mut fleet, &net, &mut rng, 0, 9.0, 7.0);
    stop_driver(&mut fleet, &net, &mut rng, 1, 24.0, 8.0);
    let station = stops::stop_station(&net, &fleet.cars[0]).unwrap();
    let grid = Grid::new(PERSON_CELL_M);
    let mut order = Vec::new();
    let mut stopped_at_line = false;
    for step in 1..=720 {
        let ctx = StepCtx { net: &net, time: step as f64 * FIXED_STEP_S, seed_int: 5, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        let side = &fleet.cars[0];
        if side.stop_arrival.is_none() && side.lane == 0 && !side.cornering() {
            assert!(side.arc <= station + 1e-8);
            stopped_at_line |= side.speed == 0.0 && (side.arc - station).abs() < 0.001;
        }
        for (i, car) in fleet.cars.iter().enumerate() {
            if car.cornering() && !order.contains(&i) {
                order.push(i);
            }
        }
        let body = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
        assert_eq!(geom::obb_penetration(body(0), body(1)), 0.0);
        if order.len() == 2 {
            break;
        }
    }
    assert!(stopped_at_line);
    assert_eq!(fleet.stats.stop_sign_stops, 1);
    assert_eq!(order, [1, 0]);
}

#[test]
fn all_way_stops_resolve_earlier_arrival_right_hand_ties_and_four_way_ties() {
    let net = stop_junction([true; 4]);
    let grid = Grid::new(PERSON_CELL_M);
    for (approaches, earlier, expected_first) in [(2, Some(0), 0), (2, None, 1), (4, None, 0)] {
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(5);
        for arm in 0..approaches {
            let gap = if earlier.is_some() && earlier != Some(arm) { 1.0 } else { 0.0 };
            stop_driver(&mut fleet, &net, &mut rng, arm, gap, 0.0);
        }
        let mut order = Vec::new();
        for step in 1..=1200 {
            let ctx = StepCtx { net: &net, time: step as f64 * FIXED_STEP_S, seed_int: 5, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
            fleet.sense(&net, &[], &[], &grid, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet.settle_claims(&net);
            for (i, car) in fleet.cars.iter().enumerate() {
                if car.cornering() && !order.contains(&i) {
                    order.push(i);
                }
            }
            if order.len() == approaches as usize {
                break;
            }
        }
        assert_eq!(order.first(), Some(&expected_first), "approaches={approaches}, earlier={earlier:?}, order={order:?}");
        assert_eq!(order.len(), approaches as usize, "timed out with order {order:?}");
        assert_eq!(fleet.stats.stop_sign_stops, approaches as u64);
    }
}

#[test]
fn a_driver_waits_at_the_stop_until_the_pedestrian_clears_the_crossing() {
    let net = stop_junction([true; 4]);
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(5);
    stop_driver(&mut fleet, &net, &mut rng, 0, 0.0, 0.0);
    let station = stops::stop_station(&net, &fleet.cars[0]).unwrap();
    let crossing = [Band { a: [-4.0, 2.6], b: [4.0, 2.6] }];
    let grid = Grid::new(PERSON_CELL_M);
    for step in 1..=600 {
        let occupied = if step <= 120 { &crossing[..] } else { &[] };
        let ctx = StepCtx { net: &net, time: step as f64 * FIXED_STEP_S, seed_int: 5, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, occupied);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        let car = &fleet.cars[0];
        if !occupied.is_empty() {
            assert!(fleet.crossing_hold[0].is_finite());
            assert_eq!(car.arc, station);
            assert_eq!(car.speed, 0.0);
            assert_eq!(car.claim_node, NONE);
        } else if car.cornering() {
            assert_eq!(fleet.stats.stop_sign_stops, 1);
            return;
        }
    }
    panic!("driver did not cross after the pedestrian cleared");
}

#[test]
fn neighboring_junctions_share_a_bus_sweep_across_a_short_block() {
    let mut net = Network::new(road(false).timing);
    let north = [1.58, 10.69];
    let south = [0.87, -4.54];
    let lane = |key: &str, street: &str, start_node, end_node, points| LaneBuild {
        key: key.into(), segment: key.into(), street: street.into(), highway: "residential".into(),
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 3.8,
        points, start_node, end_node, max_speed: 11.0, control: ControlKind::None,
        outgoing: None, legal: None, tile: None, level: 0,
    };
    // Two neighboring junctions in the city replay, translated to a local origin.
    net.add(NetworkBuild { lanes: vec![
        lane("north", "Main", [15.1, 253.0], north, vec![[13.333, 253.146], [6.569, 131.957], [-0.195, 10.767]]),
        lane("middle", "Main", north, south, vec![[-0.221, 10.781], [-0.596, 3.156], [-0.971, -4.469]]),
        lane("west", "Side", [-120.7, 2.2], south, vec![[-120.645, 4.028], [-61.708, 0.778], [-2.77, -2.472]]),
        lane("south", "Main", south, [-0.1, -20.2], vec![[-0.973, -4.496], [-1.473, -12.371], [-1.973, -20.246]]),
    ], ..Default::default() });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(5);
    let approaches = [(0, 1), (2, 3)];
    let mut claims = [(NONE, 0); 2];
    for (i, (from, to)) in approaches.into_iter().enumerate() {
        let lane = &net.lanes[from as usize];
        let ix = lane.links.iter().position(|link| link.to == to && link.drivable).unwrap();
        let entry = lane.length - lane.links[ix].plan.as_ref().unwrap().entry_setback;
        put(&mut fleet, &net, &mut rng, from, entry, 0.0);
        fleet.cars[i].next = ix as u16;
        claims[i] = (lane.end_node, net.movement_index(lane.end_node, from, ix as u16).unwrap());
    }
    fleet.cars[0].kind = 3;
    (fleet.cars[0].len, fleet.cars[0].wid) = presented(3);
    let [(north, through), (south, left)] = claims;
    assert_ne!(north, south);
    fleet.take_claim(0, north, through);
    assert!(!fleet.swept_claims_clear(&net, south, left, 1));
    fleet.release_claim(0);
    assert!(fleet.swept_claims_clear(&net, south, left, 1));
    fleet.take_claim(1, south, left);
    assert!(!fleet.swept_claims_clear(&net, north, through, 0));
}

#[test]
fn a_replacement_waits_for_the_receiving_lane_of_an_active_turn() {
    let net = stop_junction([false; 4]);
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(5);
    let approach = &net.lanes[0];
    let ix = approach.links.iter().position(|link| link.movement == Movement::Right && link.drivable).unwrap();
    let link = &approach.links[ix];
    let plan = link.plan.as_ref().unwrap();
    put(&mut fleet, &net, &mut rng, 0, approach.length - plan.entry_setback, 1.0);
    fleet.cars[0].next = ix as u16;
    assert!(fleet.begin_corner(&net, 0, link.to, 0.0, 0.0, FIXED_STEP_S));
    fleet.write_pose(&net, 0);

    let (len, wid) = presented(0);
    let exit_lane = &net.lanes[link.to as usize];
    let (x, z, yaw) = exit_lane.vehicle_pose(plan.exit_arc, len);
    assert_eq!(geom::obb_penetration((x, z, yaw, len, wid), (fleet.x[0], fleet.z[0], fleet.yaw[0], len, wid)), 0.0);
    assert!(fleet.slot_occupied(&net, link.to, plan.exit_arc, (len, wid), None));
    assert!(!fleet.slot_occupied(&net, link.to, plan.exit_arc + 20.0, (len, wid), None));
}

#[test]
fn a_replacement_fits_its_whole_body_inside_the_approach() {
    let net = road(false);
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(5);
    put(&mut fleet, &net, &mut rng, 0, 70.0, 1.0);
    let half = fleet.cars[0].len / 2.0;
    assert_eq!(fleet.landing_arc(&net.lanes[1], -8.0, 0), Some(half));
    assert_eq!(fleet.landing_arc(&net.lanes[1], 240.0, 0), Some(net.lanes[1].length - half));
    assert!(fleet.landing_unfit(&net, 1, half - 0.001, 0, 2.0));
    assert!(!fleet.landing_unfit(&net, 1, half, 0, 2.0));
}

#[test]
fn a_replacement_tries_another_slot_when_a_pedestrian_is_in_its_footprint() {
    use crate::pedestrians::Crowd;

    let net = road(false);
    let mut fleet = Fleet::default();
    put(&mut fleet, &net, &mut Mulberry32::new(5), 0, 70.0, 1.0);
    let mut rng = Mulberry32::new(0);
    let ctx = StepCtx {
        net: &net, time: 0.0, seed_int: 7, homing_focus: Some([120.0, 0.0]),
        visible: &|_, _| false, landing_clear: &|_| true,
    };
    assert!(fleet.respawn(&ctx, 0, &mut rng));
    let first = fleet.landing_body(&net.lanes[fleet.cars[0].lane as usize], fleet.cars[0].arc, 0);
    let person = [
        first.pos[0] + first.yaw.sin() * (first.length / 2.0 + PERSON_CAPSULE_R_M / 2.0),
        first.pos[1] + first.yaw.cos() * (first.length / 2.0 + PERSON_CAPSULE_R_M / 2.0),
    ];
    let crowd = Crowd { x: vec![person[0]], z: vec![person[1]], ..Default::default() };
    assert!(!crowd.traffic_landing_clear(first, None));
    let deck = TrafficObstacle { level: 1, ..first };
    assert!(crowd.traffic_landing_clear(deck, None));
    let player = TrafficObstacle { pos: person, ..deck };
    assert!(!crowd.traffic_landing_clear(deck, Some(player)));

    fleet.place(&net, 0, 0, 70.0, 1.0);
    let landing_clear = |body| crowd.traffic_landing_clear(body, None);
    let ctx = StepCtx { landing_clear: &landing_clear, ..ctx };
    assert!(fleet.respawn(&ctx, 0, &mut Mulberry32::new(0)));
    let car = &fleet.cars[0];
    assert!(landing_clear(fleet.landing_body(&net.lanes[car.lane as usize], car.arc, 0)));
}

#[test]
fn a_lane_joins_both_sides_of_a_gap_in_the_junction_pad() {
    use crate::network::JunctionSurface;
    use eo_data::sim_source::TrafficJunction;
    use std::sync::Arc;

    let mut net = Network::new(road(false).timing);
    let pad = JunctionSurface::from_drawn(&TrafficJunction {
        covered_ways: vec![],
        ways: vec![], center: [0.0, 100.0, 0.0],
        triangles: vec![],
        rim: vec![[-10.0, 100.0, -8.0], [10.0, 100.0, -8.0], [2.0, 100.0, 0.0],
            [10.0, 100.0, 8.0], [-10.0, 100.0, 8.0]],
    }).unwrap();
    net.add(NetworkBuild {
        lanes: vec![LaneBuild {
            key: "notch".into(), segment: "notch".into(), street: "Notch".into(), highway: "residential".into(),
            role: geom::LaneRole::Through, painted_through_mapped: false, width: 4.0,
            points: vec![[6.0, -10.0], [6.0, 10.0]], start_node: [6.0, -10.0], end_node: [6.0, 10.0],
            max_speed: 10.0, control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
        }],
        lane_surfaces: vec![(0, vec![[0.0, 104.0], [10.0, 105.0], [20.0, 104.0]])],
        lane_junctions: vec![(0, [Some(Arc::new(pad)), None])],
        ..Default::default()
    });
    let lane = &net.lanes[0];
    assert_eq!(lane.surface_at(4.0), Some(100.0));
    assert_eq!(lane.surface_at(10.0), Some(105.0));
    assert_eq!(lane.surface_at(16.0), Some(100.0));
    for seam in [2.0, 6.0, 14.0, 18.0] {
        let before = lane.surface_at(seam - 0.001).unwrap();
        let after = lane.surface_at(seam + 0.001).unwrap();
        assert!((before - after).abs() < 0.003, "gap at {seam}: {before} to {after}");
    }
}

#[test]
fn an_overlapping_far_junction_cannot_take_the_near_approach_grade() {
    use crate::network::JunctionSurface;
    use eo_data::sim_source::TrafficJunction;
    use std::sync::Arc;

    let mut net = Network::new(road(false).timing);
    let pad = |center: [f32; 3], rim| Arc::new(JunctionSurface::from_drawn(&TrafficJunction {
        covered_ways: vec![],
        ways: vec![], center, rim, triangles: vec![],
    }).unwrap());
    let start = pad([0., 102., 0.], vec![
        [-2., 102.75, -2.], [8., 99., -2.], [8., 99., 2.], [-2., 102.75, 2.],
    ]);
    let end = pad([20., 99., 0.], vec![
        [2., 99., -2.], [22., 99., -2.], [22., 99., 2.], [2., 99., 2.],
    ]);
    net.add(NetworkBuild {
        lanes: vec![LaneBuild {
            key: "short".into(), segment: "short".into(), street: "short".into(), highway: "residential".into(),
            role: geom::LaneRole::Through, painted_through_mapped: false, width: 4.0,
            points: vec![[0., 0.], [20., 0.]], start_node: [0., 0.], end_node: [20., 0.],
            max_speed: 10.0, control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
        }],
        lane_surfaces: vec![(0, vec![[0., 99.], [8., 99.], [13., 99.], [20., 99.]])],
        lane_carriageway_spans: vec![(0, vec![[8., 13.]])],
        lane_junctions: vec![(0, [Some(start), Some(end)])],
        ..Default::default()
    });
    let lane = &net.lanes[0];
    assert_eq!(lane.surface_at(1.99), Some(101.25375));
    assert_eq!(lane.surface_at(3.0), Some(100.875));
    assert_eq!(lane.surface_at(8.0), Some(99.0));
    assert_eq!(lane.surface_at(15.0), Some(99.0));
}

#[test]
fn a_turn_and_its_approaches_share_the_drawn_junction_grade() {
    use crate::network::JunctionSurface;
    use eo_data::sim_source::TrafficJunction;
    use std::sync::Arc;

    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let lane = |key: &str, a, b| LaneBuild {
        key: key.into(), segment: key.into(), street: key.into(), highway: "residential".into(),
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 4.0,
        points: vec![a, b], start_node: a, end_node: b, max_speed: 10.0,
        control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
    };
    let pad = Arc::new(JunctionSurface::from_drawn(&TrafficJunction {
        covered_ways: vec![],
        ways: vec![], center: [0.0, 100.0, 0.0],
        triangles: vec![],
        rim: vec![[-10.0, 99.0, -10.0], [10.0, 101.0, -10.0], [10.0, 101.0, 10.0], [-10.0, 99.0, 10.0]],
    }).unwrap());
    net.add(NetworkBuild {
        lanes: vec![lane("approach", [-30.0, 0.0], [0.0, 0.0]), lane("exit", [0.0, 0.0], [0.0, -30.0])],
        lane_surfaces: vec![(0, vec![[0.0, 106.0], [30.0, 106.0]]), (1, vec![[0.0, 98.0], [30.0, 98.0]])],
        lane_junctions: vec![(0, [None, Some(Arc::clone(&pad))]), (1, [Some(pad), None])],
        surface_clearance_m: Some(standards.metric("structure-vertical-clearance-local").unwrap()),
        ..Default::default()
    });
    let (from, to) = (&net.lanes[0], &net.lanes[1]);
    assert_eq!(from.surface_at(0.0), Some(106.0));
    assert!((from.surface_at(25.0).unwrap() - 99.5).abs() < 1e-8);
    assert_eq!(to.surface_at(5.0), Some(100.0));
    assert_eq!(to.surface_at(30.0), Some(98.0));
    assert!((from.surface_at(19.999).unwrap() - from.surface_at(20.001).unwrap()).abs() < 0.001);
    let plan = from.links[0].plan.as_ref().unwrap();
    let (x, z, _) = plan.pose_at(plan.arc_len / 2.0);
    let height = CornerSurface::new(from, to, plan).at([x, z], 0.5).unwrap();
    assert!((height - (100.0 + x / 10.0)).abs() < 1e-8);

    // A vehicle can come to rest across the sweep after the turn was claimed.
    let entry = from.length - plan.entry_setback;
    let node = from.end_node;
    let movement = net.movement_index(node, 0, 0).unwrap();
    net.add(NetworkBuild { lanes: vec![lane("crossing", [x - 40.0, z], [x + 40.0, z])], ..Default::default() });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(3);
    put(&mut fleet, &net, &mut rng, 0, entry, 1.0);
    put(&mut fleet, &net, &mut rng, 2, 40.0, 0.0);
    fleet.cars[0].next = 0;
    fleet.take_claim(0, node, movement);
    let ctx = StepCtx { net: &net, time: 0.0, seed_int: 3, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
    let walkers = Grid::new(PERSON_CELL_M);
    fleet.sense(&net, &[], &[], &walkers, &[]);
    // Isolate the curved sweep from the straight-line emergency sensor.
    fleet.cross_gap[0] = f64::INFINITY;
    fleet.step_car(&ctx, 0, FIXED_STEP_S, &mut rng);
    assert!(!fleet.cars[0].cornering());
    assert_eq!(fleet.cars[0].arc, entry);
    fleet.place(&net, 1, 2, 75.0, 0.0);
    fleet.sense(&net, &[], &[], &walkers, &[]);
    fleet.step_car(&ctx, 0, FIXED_STEP_S, &mut rng);
    assert!(fleet.cars[0].cornering());

    let mut narrow = Network::new(net.timing.clone());
    let pad = Arc::new(JunctionSurface::from_drawn(&TrafficJunction {
        covered_ways: vec![],
        ways: vec![], center: [0.0, 100.0, 0.0],
        triangles: vec![],
        rim: vec![[-3.0, 100.0, -3.0], [3.0, 100.0, -3.0], [3.0, 100.0, 3.0], [-3.0, 100.0, 3.0]],
    }).unwrap());
    narrow.add(NetworkBuild {
        lanes: vec![lane("in", [-30.0, 0.0], [0.0, 0.0]), lane("out", [0.0, 0.0], [0.0, -30.0])],
        lane_surfaces: vec![(0, vec![[0.0, 106.0], [30.0, 106.0]]), (1, vec![[0.0, 98.0], [30.0, 98.0]])],
        lane_junctions: vec![(0, [None, Some(Arc::clone(&pad))]), (1, [Some(pad), None])],
        ..Default::default()
    });
    let (from, to) = (&narrow.lanes[0], &narrow.lanes[1]);
    let plan = geom::corner_fillet(&from.pts, from.length, &to.pts, to.length, 6.0).unwrap();
    let surface = CornerSurface::new(from, to, &plan);
    let heights: Vec<_> = (0..=500).map(|i| {
        let fraction = i as f64 / 500.0;
        let (x, z, _) = plan.pose_at(fraction * plan.arc_len);
        surface.at([x, z], fraction).unwrap()
    }).collect();
    assert_eq!(Some(heights[0]), from.surface_at(from.length - plan.entry_setback));
    assert_eq!(heights[250], 100.0);
    assert_eq!(heights.last().copied(), to.surface_at(plan.exit_arc));
    assert!(heights.windows(2).all(|pair| (pair[0] - pair[1]).abs() < 0.02));

    let mut through = Network::new(net.timing.clone());
    let short_pad = Arc::new(JunctionSurface::from_drawn(&TrafficJunction {
        covered_ways: vec![],
        ways: vec![], center: [0.0, 100.0, 0.0],
        triangles: vec![],
        rim: vec![[-2.0, 100.0, -2.0], [0.25, 100.0, -2.0], [0.25, 100.0, 2.0], [-2.0, 100.0, 2.0]],
    }).unwrap());
    through.add(NetworkBuild {
        lanes: vec![lane("in", [-30.0, 0.0], [0.0, 0.0]), lane("out", [0.0, 0.0], [30.0, 8.0])],
        lane_surfaces: vec![(0, vec![[0.0, 103.0], [30.0, 103.0]]), (1, vec![[0.0, 98.0], [30.0, 98.0]])],
        lane_junctions: vec![(0, [None, Some(Arc::clone(&short_pad))]), (1, [Some(short_pad), None])],
        ..Default::default()
    });
    let (from, to) = (&through.lanes[0], &through.lanes[1]);
    let plan = geom::corner_fillet(&from.pts, from.length, &to.pts, to.length, 6.0).unwrap();
    let outside = plan.arc_len - 0.12;
    let (x, z, _) = plan.pose_at(outside);
    assert!(x > 0.25, "the through movement continues beyond the pad");
    let grade = CornerSurface::new(from, to, &plan).at([x, z], outside / plan.arc_len);
    assert!((grade.unwrap() - to.surface_at(plan.exit_arc - 0.12).unwrap()).abs() < 1e-8);

    let mut offset = Network::new(net.timing.clone());
    let pad = Arc::new(JunctionSurface::from_drawn(&TrafficJunction {
        covered_ways: vec![],
        ways: vec![], center: [0.0, 100.0, 0.0], triangles: vec![],
        rim: vec![[-1.8, 100.0, -2.0], [3.0, 100.0, -2.0], [3.0, 100.0, 8.0], [-1.8, 100.0, 8.0]],
    }).unwrap());
    offset.add(NetworkBuild {
        lanes: vec![lane("in", [-41.64, -39.53], [-1.64, 1.60]), lane("out", [0.0, 0.0], [13.875, 22.375])],
        lane_surfaces: vec![(0, vec![[0.0, 103.0], [56.0, 103.0]]), (1, vec![[0.0, 98.0], [26.0, 98.0]])],
        lane_junctions: vec![(0, [None, Some(Arc::clone(&pad))]), (1, [Some(pad), None])],
        ..Default::default()
    });
    let (from, to) = (&offset.lanes[0], &offset.lanes[1]);
    let plan = geom::corner_fillet(&from.pts, from.length, &to.pts, to.length, 6.0).unwrap();
    let surface = CornerSurface::new(from, to, &plan);
    let (x, z, _) = plan.pose_at(0.0);
    assert!(surface.through_exit);
    assert!(surface.pad.unwrap().height_near([x, z], 100.0).is_none());
    assert!(plan.exit_arc >= plan.arc_len);
    let approach = from.surface_at(from.length - plan.entry_setback).unwrap();
    assert!((approach - to.surface_at(plan.exit_arc - plan.arc_len).unwrap()).abs() > 0.1);
    assert_eq!(surface.at([x, z], 0.0), Some(approach));
}

#[test]
fn opposing_cars_clear_an_internal_bend_without_contact_or_a_heading_snap() {
    let mut net = Network::new(road(false).timing);
    let extended = |[a, b, c]: [geom::P2; 3]| {
        let extend = |p: geom::P2, from: geom::P2| {
            let (dx, dz) = (p[0] - from[0], p[1] - from[1]);
            let span = 30.0 / dx.hypot(dz);
            [p[0] + dx * span, p[1] + dz * span]
        };
        vec![extend(a, b), a, b, c, extend(c, b)]
    };
    let lane = |key: &str, a: f64, b: f64, points: Vec<geom::P2>| LaneBuild {
        key: key.into(),
        segment: "bend".into(),
        street: "Bend fixture".into(),
        highway: "service".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.8,
        points,
        start_node: [a, 0.0],
        end_node: [b, 0.0],
        max_speed: 6.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    // The shape of the recorded bend, with straight approaches on both ends.
    net.add(NetworkBuild {
        lanes: vec![
            lane("west", 120.0, 0.0, extended([[3.195, 0.849], [1.769, 5.002], [-71.616, 14.359]])),
            lane("east", 0.0, 120.0, extended([[-71.134, 18.141], [2.481, 8.748], [6.555, 2.651]])),
        ],
        continuous_lane_heading: true,
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(3);
    put(&mut fleet, &net, &mut rng, 0, 33.831, 2.7);
    put(&mut fleet, &net, &mut rng, 1, 109.596, 1.9);
    let grid = Grid::new(PERSON_CELL_M);
    for step in 1..=360 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 3, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        let yaw = fleet.yaw[0];
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        let delta = fleet.yaw[0] - yaw;
        assert!(delta.sin().atan2(delta.cos()).abs() < 0.1, "tick {step}: yaw changed by {delta}");
        let pose = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
        assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "tick {step}");
    }
    assert!(fleet.cars[0].arc > 43.0 && fleet.cars[1].arc > 119.0, "both cars must clear the bend");
}

#[test]
fn a_follower_keeps_body_clearance_when_the_same_lane_folds_back() {
    let end = [54.14, -7.26];
    let lane = |key: &str, points: Vec<P2>| LaneBuild {
        key: key.into(), segment: key.into(), street: "Hairpin".into(), highway: "service".into(),
        start_node: points[0], end_node: points[points.len() - 1], points,
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 3.8,
        max_speed: 8.0, control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
    };
    let mut net = Network::new(road(false).timing);
    net.add(NetworkBuild {
        lanes: vec![
            lane("bend", vec![[0.0, 0.0], [-19.92, -16.88], [16.90, -7.28], end]),
            lane("exit", vec![end, [110.0, -7.24]]),
        ],
        continuous_lane_heading: true,
        bend_braking: true,
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(3);
    put(&mut fleet, &net, &mut rng, 0, 28.13, 0.0);
    put(&mut fleet, &net, &mut rng, 0, 13.0, 6.0);
    fleet.cars[0].max_speed = 0.0;
    let walkers = Grid::new(PERSON_CELL_M);
    for step in 1..=600 {
        if step == 121 {
            fleet.cars[0].max_speed = 8.0;
        }
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 3, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        let pose = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
        assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "body contact at {time:.3} s");
    }
    assert!(fleet.cars.iter().all(|c| c.lane != 0 || c.arc > 42.0), "both cars clear the bend");
}

#[test]
fn a_bus_and_sedan_clear_the_same_bend_on_adjacent_lanes() {
    let start = [5.06, 45.09];
    let junction = [25.02, -7.29];
    let lane = |key: &str, approach, points| LaneBuild {
        key: key.into(),
        segment: if approach { "bend" } else { "exit" }.into(),
        street: "Mendosa bend".into(),
        highway: "residential".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.8125,
        points,
        start_node: if approach { start } else { junction },
        end_node: if approach { junction } else { [108.0, 16.0] },
        max_speed: 7.2,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    let mut net = Network::new(road(false).timing);
    net.add(NetworkBuild {
        lanes: vec![
            lane("outside", true, vec![[6.949, 45.344], [-0.337, 0.115], [25.034, -5.438]]),
            lane("inside", true, vec![[3.171, 44.834], [-3.921, -1.184], [24.173, -9.152]]),
            lane("exit", false, vec![[24.7, -5.442], [66.199, 5.181], [107.697, 15.804]]),
        ],
        continuous_lane_heading: true,
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(3);
    put(&mut fleet, &net, &mut rng, 0, 28.216, 7.068);
    put(&mut fleet, &net, &mut rng, 1, 28.899, 6.412);
    fleet.cars[0].kind = 3;
    (fleet.cars[0].len, fleet.cars[0].wid) = presented(3);
    fleet.cars[0].max_speed = 7.068;
    fleet.cars[1].max_speed = 6.412;
    fleet.write_pose(&net, 0);
    let grid = Grid::new(PERSON_CELL_M);
    for step in 1..=1_200 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 3, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        let pose = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
        assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "body contact at {time:.3} s");
        if fleet.cars.iter().all(|c| c.lane == 2 && c.arc > 10.0 && !c.cornering()) {
            return;
        }
    }
    panic!(
        "both vehicles should clear the bend and leave the junction, got {:?}",
        fleet.cars.iter().map(|c| (c.lane, c.arc, c.speed)).collect::<Vec<_>>(),
    );
}

#[test]
fn a_vehicle_waits_outside_a_loop_with_a_shared_entrance_and_exit() {
    let node = [0.0, 0.0];
    let lane = |key: &str, start_node, end_node, points| LaneBuild {
        key: key.into(), segment: key.into(), street: "Loop".into(), highway: "residential".into(),
        start_node, end_node, points,
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 3.8125,
        max_speed: 6.706, control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
    };
    let mut net = Network::new(road(false).timing);
    net.add(NetworkBuild {
        lanes: vec![
            lane("loop", node, node, vec![[-0.542, -0.608], [13.681, 2.797], [11.189, 17.565], [-5.056, 14.078], [-0.978, -0.353]]),
            lane("exit", node, [-42.0, -302.0], vec![[1.259, -0.532], [-17.358, -124.719], [-42.0, -302.0]]),
            lane("entry", [-21.0, -162.0], node, vec![[-21.28, -162.244], [-21.142, -124.281], [-2.509, 0.032]]),
        ],
        continuous_lane_heading: true,
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(3);
    put(&mut fleet, &net, &mut rng, 0, 14.0, 5.73);
    put(&mut fleet, &net, &mut rng, 2, 140.66, 0.0);
    fleet.cars[0].kind = 3;
    (fleet.cars[0].len, fleet.cars[0].wid) = presented(3);
    fleet.cars[0].max_speed = 5.73;
    fleet.cars[0].next = 0;
    fleet.write_pose(&net, 0);
    let node = net.lanes[0].end_node;
    let entrance = net.lanes[2].links.iter().position(|link| link.to == 0 && link.drivable).unwrap();
    fleet.cars[1].next = entrance as u16;
    let movement = net.movement_index(node, 2, entrance as u16).unwrap();
    fleet.take_claim(0, node, movement);
    let grid = Grid::new(PERSON_CELL_M);
    for step in 1..=3_600 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 3, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        let pose = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
        assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "body contact at {time:.3} s");
        if fleet.cars[1].lane == 0 {
            assert_eq!(fleet.cars[0].lane, 1, "entrant uses mouth while the bus is on the loop");
        }
        if fleet.cars.iter().all(|c| c.lane == 1 && !c.cornering()) {
            return;
        }
    }
    panic!(
        "both vehicles should leave the loop, got {:?}",
        fleet.cars.iter().map(|c| (c.lane, c.arc, c.speed)).collect::<Vec<_>>(),
    );
}

#[test]
fn a_local_trip_does_not_start_on_a_lane_without_an_exit() {
    let net = road(false);
    let mut rng = Mulberry32::new(19);
    let mut fleet = Fleet::default();
    let terminal = net.lane_by_key("right-out").unwrap();
    assert!(net.lanes[terminal as usize].terminus);
    assert!(!fleet.spawn_near(&net, &[terminal], &mut rng, 1, Some(([300.0, 0.0], 240.0))));
    assert!(fleet.is_empty());
}

#[test]
fn adjacent_merges_wait_until_the_receiving_bend_clears() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let dims = crate::standards::StreetDims::from_standards(&standards).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let lane = |key: &str, incoming, points| LaneBuild {
        key: key.into(), segment: if incoming { "incoming" } else { "receiving" }.into(), street: "Merge".into(),
        highway: "secondary".into(), role: geom::LaneRole::Through, painted_through_mapped: false,
        width: dims.city_lane_m, points, max_speed: 7.2, control: ControlKind::None,
        start_node: if incoming { [48.0, 29.0] } else { [0.0, 0.0] },
        end_node: if incoming { [0.0, 0.0] } else { [148.0, -269.0] },
        outgoing: None, legal: None, tile: None, level: 0,
    };
    // The two lanes in the Presidio replay, translated to a local origin.
    net.add(NetworkBuild {
        lanes: vec![
            lane("in-1", true, vec![[47.386, 30.878], [23.199, 16.191], [-0.989, 1.503]]),
            lane("in-2", true, vec![[49.364, 27.622], [25.176, 12.934], [0.989, -1.753]]),
            lane("out-1", false, vec![[-1.264, 1.982], [-8.495, -2.877], [-8.622, -15.988], [146.178, -269.945]]),
            lane("out-2", false, vec![[0.697, -1.287], [-5.011, -4.425], [-5.329, -14.067], [149.393, -267.897]]),
        ],
        merge_max_lateral_m: dims.city_lane_m,
        continuous_lane_heading: true,
        ..Default::default()
    });

    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(7);
    put(&mut fleet, &net, &mut rng, 0, 2.5, 2.7);
    put(&mut fleet, &net, &mut rng, 1, 2.64, 3.5);
    fleet.cars[0].kind = 2;
    (fleet.cars[0].len, fleet.cars[0].wid) = presented(2);
    fleet.cars[0].max_speed = 6.7;
    fleet.cars[1].max_speed = 7.2;
    for i in 0..2 {
        fleet.cars[i].next = net.lanes[i].links.iter().position(|l| l.to as usize == i + 2 && l.drivable).unwrap() as u16;
        fleet.write_pose(&net, i);
    }

    let walkers = Grid::new(PERSON_CELL_M);
    for step in 1..=1800 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 7, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        let headings = [fleet.yaw[0], fleet.yaw[1]];
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        for (i, heading) in headings.into_iter().enumerate() {
            assert!(geom::wrap_pi(fleet.yaw[i] - heading).abs() < 0.1, "vehicle {i} snapped at {time} s");
        }
        let pose = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
        assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "contact at {time} s");
    }
    assert!(fleet.sweep_conflicts.values().any(Option::is_some));
    assert!(fleet.cars.iter().all(|c| c.lane >= 2 && c.arc > 25.0 && c.claim_node == NONE));
}

#[test]
fn a_local_trip_retries_a_slot_occupied_by_a_long_vehicle() {
    let net = road(false);
    let lane = net.lane_by_key("right").unwrap();
    let mut probe = Fleet::default();
    assert!(probe.spawn(&net, &[lane], &mut Mulberry32::new(7), 1));
    let first = probe.cars[0].arc;
    assert!((7.0..220.0).contains(&first));

    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(23);
    put(&mut fleet, &net, &mut rng, lane, first + 8.0, 0.0);
    fleet.cars[0].kind = 3;
    (fleet.cars[0].len, fleet.cars[0].wid) = presented(3);
    fleet.write_pose(&net, 0);
    assert!(fleet.spawn_near(&net, &[lane], &mut Mulberry32::new(7), 1, Some(([120.0, 0.0], 240.0))));
    assert!(!fleet.insert_blocked(&net, lane, fleet.cars[1].arc, 1));
    assert_ne!(fleet.cars[1].arc, first);
}

#[test]
fn a_slow_moving_leader_can_be_passed_without_a_jump_or_contact() {
    let net = road(true);
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(19);
    put(&mut fleet, &net, &mut rng, 0, 88.0, 4.0);
    fleet.cars[0].max_speed = 4.0;
    put(&mut fleet, &net, &mut rng, 0, 72.0, 4.0);
    let walkers = Grid::new(PERSON_CELL_M);
    let mut signalled = false;
    let mut overtook = false;
    let mut transit = false;
    for step in 1..721 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 1, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        let prev = [fleet.x[1], fleet.z[1]];
        let prev_y = fleet.surface_y[1];
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        signalled |= fleet.cars[1].turn_side == 1 && fleet.cars[1].lane == 0;
        transit |= fleet.cars[1].passing();
        overtook |= fleet.cars[1].lane == 1 && !fleet.cars[1].passing() && fleet.x[1] > fleet.x[0] + fleet.cars[0].len;
        assert!((prev[0] - fleet.x[1]).hypot(prev[1] - fleet.z[1]) <= 12.1 * FIXED_STEP_S);
        assert!((prev_y - fleet.surface_y[1]).abs() <= 0.03, "surface changed abruptly at {time} s");
        let pose = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
        assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "{time}");
    }
    assert!(signalled && transit && overtook, "signal={signalled}, transit={transit}, overtook={overtook}");
    assert_eq!(fleet.stats.passes_started, 1);
    assert_eq!(fleet.stats.hazard_horns, 0);
}

#[test]
fn passing_waits_for_people_rear_traffic_paint_and_junction_clearance() {
    for case in ["walker", "rear", "unpainted", "junction"] {
        let net = road(case != "unpainted");
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(19);
        let a = if case == "junction" { 220.0 } else { 72.0 };
        put(&mut fleet, &net, &mut rng, 0, a + 16.0, 4.0);
        fleet.cars[0].max_speed = 4.0;
        put(&mut fleet, &net, &mut rng, 0, a, 4.0);
        if case == "rear" {
            put(&mut fleet, &net, &mut rng, 1, a - 18.0, 12.0);
        }
        let (xs, zs): (&[f64], &[f64]) = if case == "walker" { (&[90.0], &[-2.0]) } else { (&[], &[]) };
        let mut walkers = Grid::new(PERSON_CELL_M);
        walkers.build(xs, zs, PERSON_CELL_M, |_| true);
        fleet.sense(&net, xs, zs, &walkers, &[]);
        assert!(fleet.pass_window(&net, 1).is_none(), "{case}");
    }
}

#[test]
fn horns_warn_of_a_closing_hazard_and_stay_quiet_for_safe_yielding() {
    let net = road(false);
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(19);
    put(&mut fleet, &net, &mut rng, 0, 60.0, 2.0);
    put(&mut fleet, &net, &mut rng, 0, 50.0, 0.0);
    let mut walkers = Grid::new(PERSON_CELL_M);
    fleet.sense(&net, &[], &[], &walkers, &[]);
    fleet.warn_of_hazard(1, 1.0);
    assert!(!fleet.horn_active(1, 1.0));
    fleet.cars[1].speed = 10.0;
    fleet.warn_of_hazard(1, 2.0);
    assert!(fleet.horn_active(1, 2.0));
    fleet.warn_of_hazard(1, 2.1);
    assert_eq!(fleet.stats.hazard_horns, 1);

    fleet.place(&net, 1, 0, 70.0, 10.0);
    let zs = [2.0];
    let far = [90.0];
    walkers.build(&far, &zs, PERSON_CELL_M, |_| true);
    fleet.sense(&net, &far, &zs, &walkers, &[]);
    fleet.warn_of_hazard(1, 3.0);
    assert!(!fleet.horn_active(1, 3.0));
    let close = [76.0];
    walkers.build(&close, &zs, PERSON_CELL_M, |_| true);
    fleet.sense(&net, &close, &zs, &walkers, &[]);
    fleet.warn_of_hazard(1, 4.0);
    assert!(fleet.horn_active(1, 4.0));
    assert_eq!(fleet.stats.hazard_horns, 2);
}

#[test]
fn lht_mirrors_lane_offsets_passing_side_blinker_and_contract_ingestion() {
    use crate::contract::{
        ContractLaneRole, DrivableLane, DrivingSide, EmergencyCorridorRule, EmergencyShoulder,
        StreetContract, StripKind, TrafficGraph, VehicleEnvelope as ContractEnvelope,
    };
    use eo_data::sim_source::{Oneway, SimRoad, SimSource};

    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let dims = crate::standards::StreetDims::from_standards(&standards).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();

    // 1. Two-way road heading North (dx=0, dz=-1):
    //    RHT forward lane sits on East (+x); LHT forward lane mirrors onto West (-x).
    let mk_source = || SimSource {
        roads: vec![SimRoad {
            id: "r1".into(),
            name: "Symmetry Ave".into(),
            highway: "secondary".into(),
            oneway: Oneway::Both,
            lanes: Some(2),
            maxspeed: String::new(),
            sidewalk: "both".into(),
            bridge: false,
            tunnel: false,
            layer: 0,
            points: vec![[0.0, 100.0], [0.0, 0.0]],
        }],
        signals: vec![],
    };
    let tile = crate::TileKey::of(0.0, 0.0);
    let rht_src = crate::native::NativeSource::new(mk_source(), dims.clone(), timing.clone())
        .with_driving_side(DrivingSide::Right);
    let lht_src = crate::native::NativeSource::new(mk_source(), dims.clone(), timing.clone())
        .with_driving_side(DrivingSide::Left);
    let mut rht_net = rht_src.new_network();
    rht_net.add(rht_src.build(&[tile]));
    let mut lht_net = lht_src.new_network();
    lht_net.add(lht_src.build(&[tile]));
    let rht_fwd = &rht_net.lanes[rht_net.lane_by_key("n r1".trim()).unwrap_or_else(|| rht_net.lane_by_key("nr1:0-forward-1").unwrap()) as usize];
    let lht_fwd = &lht_net.lanes[lht_net.lane_by_key("nr1:0-forward-1").unwrap() as usize];
    assert!(rht_fwd.pts[0][0] > 0.0, "RHT northbound lane sits on East (+x)");
    assert!(lht_fwd.pts[0][0] < 0.0, "LHT northbound lane sits on West (-x)");
    assert!((rht_fwd.pts[0][0] + lht_fwd.pts[0][0]).abs() < 1e-6, "exact mirror offset");

    // 2. StreetContract LHT corridor with right-side passing lane, BusOnly lane, and BikeOnly lane.
    let w = dims.state_lane_m;
    let env = ContractEnvelope { max_length_m: 13.0, max_width_m: dims.vehicle_width_max_m, max_height_m: 4.2, min_turn_radius_m: 12.0 };
    let contract = StreetContract {
        driving_side: DrivingSide::Left,
        rulebook_id: "lht-test".into(),
        traffic_graph: TrafficGraph {
            lanes: vec![
                // LHT slow/curb lane on left (-z) traveling East (+x), passing legal to the RIGHT (+z).
                DrivableLane {
                    id: 1, corridor_id: 1, way_id: "A1".into(), level_id: 0,
                    kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                    centerline_3d: vec![[0.0, 0.0, -w * 0.5], [260.0, 0.0, -w * 0.5]],
                    width_m: w, speed_limit_mps: 14.0, envelope: env,
                    left_change_legal: false, right_change_legal: true,
                    approach_control: Default::default(), in_roundabout: false,
                    roundabout_id: None, no_lane_change_zones: vec![],
                },
                // LHT passing lane on right (+z) traveling East (+x).
                DrivableLane {
                    id: 2, corridor_id: 1, way_id: "A1".into(), level_id: 0,
                    kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                    centerline_3d: vec![[0.0, 0.0, w * 0.5], [260.0, 0.0, w * 0.5]],
                    width_m: w, speed_limit_mps: 14.0, envelope: env,
                    left_change_legal: true, right_change_legal: false,
                    approach_control: Default::default(), in_roundabout: false,
                    roundabout_id: None, no_lane_change_zones: vec![],
                },
                // Downstream continuations so lanes are non-terminal.
                DrivableLane {
                    id: 3, corridor_id: 2, way_id: "A1".into(), level_id: 0,
                    kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                    centerline_3d: vec![[260.0, 0.0, -w * 0.5], [400.0, 0.0, -w * 0.5]],
                    width_m: w, speed_limit_mps: 14.0, envelope: env,
                    left_change_legal: false, right_change_legal: false,
                    approach_control: Default::default(), in_roundabout: false,
                    roundabout_id: None, no_lane_change_zones: vec![],
                },
                DrivableLane {
                    id: 4, corridor_id: 2, way_id: "A1".into(), level_id: 0,
                    kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                    centerline_3d: vec![[260.0, 0.0, w * 0.5], [400.0, 0.0, w * 0.5]],
                    width_m: w, speed_limit_mps: 14.0, envelope: env,
                    left_change_legal: false, right_change_legal: false,
                    approach_control: Default::default(), in_roundabout: false,
                    roundabout_id: None, no_lane_change_zones: vec![],
                },
                // BusOnly and BikeOnly lanes.
                DrivableLane {
                    id: 5, corridor_id: 3, way_id: "Busway".into(), level_id: 0,
                    kind: StripKind::BusOnly, role: ContractLaneRole::BusOnly, direction: 1,
                    centerline_3d: vec![[0.0, 0.0, -w * 1.5], [260.0, 0.0, -w * 1.5]],
                    width_m: w, speed_limit_mps: 12.0, envelope: env,
                    left_change_legal: false, right_change_legal: false,
                    approach_control: Default::default(), in_roundabout: false,
                    roundabout_id: None, no_lane_change_zones: vec![],
                },
                DrivableLane {
                    id: 6, corridor_id: 4, way_id: "Cycleway".into(), level_id: 0,
                    kind: StripKind::BikeOnly, role: ContractLaneRole::BikeOnly, direction: 1,
                    centerline_3d: vec![[0.0, 0.0, -w * 2.3], [260.0, 0.0, -w * 2.3]],
                    width_m: dims.bike_lane_min_m, speed_limit_mps: 6.0, envelope: env,
                    left_change_legal: false, right_change_legal: false,
                    approach_control: Default::default(), in_roundabout: false,
                    roundabout_id: None, no_lane_change_zones: vec![],
                },
            ],
            turn_arcs: vec![],
            tapers: vec![],
            merges: vec![],
            conflicts: vec![],
            emergency_corridor: EmergencyCorridorRule::CurbPullOver,
            emergency_shoulders: vec![EmergencyShoulder {
                lane_id: 1, curb_side: -1, offset_m: w * 0.5 + dims.shoulder_left_m * 0.5,
                width_m: dims.shoulder_left_m, level_id: 0,
            }],
            ..Default::default()
        },
        parking_map: Default::default(),
        pedestrian_graph: Default::default(),
        signal_plans: vec![],
        signs: vec![],
        signal_heads: vec![],
    };
    let mut net = Network::new(timing);
    let ids = net.add_contract(&contract, &dims);
    assert_eq!(net.driving_side, DrivingSide::Left);
    let slow_lane = ids[&1];
    let pass_lane = ids[&2];
    let bus_lane = ids[&5];
    let bike_lane = ids[&6];
    assert_eq!(net.lanes[slow_lane as usize].passing.map(|p| p.to), Some(pass_lane));
    assert!(net.lanes[slow_lane as usize].shoulder.is_some());

    // Modal lane enforcement: BusOnly admits buses/emergency, rejects sedans; BikeOnly admits only bicycles.
    assert!(!net.lanes[bus_lane as usize].allows_vehicle(crate::output::KIND_SEDAN, 4.5, 1.9));
    assert!(net.lanes[bus_lane as usize].allows_vehicle(crate::output::KIND_BUS, 11.5, 2.5));
    assert!(!net.lanes[bike_lane as usize].allows_vehicle(crate::output::KIND_SEDAN, 4.5, 1.9));
    assert!(net.lanes[bike_lane as usize].allows_vehicle(crate::output::KIND_BICYCLE, 1.8, 0.65));

    // LHT passing: slow leader on left lane, faster follower signals RIGHT (turn_side == -1)
    // and passes smoothly into the right-hand passing lane with zero overlap.
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(31);
    put(&mut fleet, &net, &mut rng, slow_lane, 64.0, 5.0);
    fleet.cars[0].max_speed = 5.0;
    put(&mut fleet, &net, &mut rng, slow_lane, 46.0, 5.0);
    fleet.cars[1].max_speed = 13.0;
    let walkers = Grid::new(PERSON_CELL_M);
    let mut saw_right_blinker = false;
    for step in 1..=900 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 31, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        if fleet.cars[1].turn_side < 0 {
            saw_right_blinker = true;
        }
        let pose = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
        assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "LHT pass overlap at {time:.2}s");
    }
    assert!(saw_right_blinker, "LHT passing car must signal RIGHT (turn_side < 0)");
    assert_eq!(fleet.stats.passes_started, 1);
    assert_eq!(fleet.cars[1].lane, pass_lane, "LHT passing car must complete into right-hand passing lane");
    assert!(fleet.cars[1].arc > fleet.cars[0].arc + 10.0);
}

#[test]
fn turn_pocket_preselects_upstream_and_enforces_pocket_role_in_rht_and_lht() {
    use crate::contract::{
        ContractLaneRole, DrivableLane, DrivingSide, EmergencyCorridorRule, MergePriority,
        StreetContract, StripKind, TaperKind, TaperTransition, TrafficGraph, TurnArc, TurnMovement,
        VehicleEnvelope as ContractEnvelope,
    };

    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let dims = crate::standards::StreetDims::from_standards(&standards).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let w = dims.city_lane_m;
    let taper_m = dims.turn_bay_taper_m;
    let storage_m = dims.turn_bay_storage_min_m;
    let env = ContractEnvelope {
        max_length_m: 13.0,
        max_width_m: dims.vehicle_width_max_m,
        max_height_m: 4.2,
        min_turn_radius_m: 12.0,
    };

    for side in [DrivingSide::Right, DrivingSide::Left] {
        // Main lane runs East (+x) at z = 0; median turn pocket sits on the passing/median side
        // (-z = left in RHT, +z = right in LHT) and opens at x = 40..40+taper_m, then solid storage to x = 40+taper_m+storage_m.
        let s = side.sign(); // +1 RHT, -1 LHT
        let pocket_z = -w * s;
        let pocket_start = 40.0;
        let solid_start = pocket_start + taper_m;
        let junc_x = solid_start + storage_m;
        let pocket_role = match side {
            DrivingSide::Right => ContractLaneRole::LeftTurnOnly,
            DrivingSide::Left => ContractLaneRole::RightTurnOnly,
        };
        let turn_move = match side {
            DrivingSide::Right => TurnMovement::Left,
            DrivingSide::Left => TurnMovement::Right,
        };
        // Receiving turn lane heads North (-z) in RHT or South (+z) in LHT.
        let turn_exit_pts = vec![[junc_x + 4.0, -8.0 * s], [junc_x + 4.0, -90.0 * s]];

        let contract = StreetContract {
            driving_side: side,
            rulebook_id: "pocket-test".into(),
            traffic_graph: TrafficGraph {
                lanes: vec![
                    DrivableLane {
                        id: 1, corridor_id: 1, way_id: "Main".into(), level_id: 0,
                        kind: StripKind::Travel, role: ContractLaneRole::ThroughOnly, direction: 1,
                        centerline_3d: vec![[0.0, 0.0, 0.0], [junc_x, 0.0, 0.0]],
                        width_m: w, speed_limit_mps: 11.0, envelope: env,
                        left_change_legal: side == DrivingSide::Right,
                        right_change_legal: side == DrivingSide::Left,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                    DrivableLane {
                        id: 2, corridor_id: 1, way_id: "Main".into(), level_id: 0,
                        kind: StripKind::TurnOnly, role: pocket_role, direction: 1,
                        centerline_3d: vec![[pocket_start, 0.0, pocket_z], [junc_x, 0.0, pocket_z]],
                        width_m: w, speed_limit_mps: 9.0, envelope: env,
                        left_change_legal: false, right_change_legal: false,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                    DrivableLane {
                        id: 3, corridor_id: 2, way_id: "Main".into(), level_id: 0,
                        kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                        centerline_3d: vec![[junc_x + 12.0, 0.0, 0.0], [junc_x + 112.0, 0.0, 0.0]],
                        width_m: w, speed_limit_mps: 11.0, envelope: env,
                        left_change_legal: false, right_change_legal: false,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                    DrivableLane {
                        id: 4, corridor_id: 3, way_id: "Cross".into(), level_id: 0,
                        kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                        centerline_3d: vec![
                            [turn_exit_pts[0][0], 0.0, turn_exit_pts[0][1]],
                            [turn_exit_pts[1][0], 0.0, turn_exit_pts[1][1]],
                        ],
                        width_m: w, speed_limit_mps: 10.0, envelope: env,
                        left_change_legal: false, right_change_legal: false,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                ],
                turn_arcs: vec![
                    TurnArc {
                        id: 10, junction_id: 1, from_lane_id: 1, to_lane_id: 3, movement: TurnMovement::Through,
                        points_3d: vec![[junc_x, 0.0, 0.0], [junc_x + 12.0, 0.0, 0.0]],
                        envelope: env, yields_to_crosswalks: vec![],
                        yields_to_crossbikes: vec![], protected_arrow_only: false, legal: true,
                    },
                    TurnArc {
                        id: 11, junction_id: 1, from_lane_id: 2, to_lane_id: 4, movement: turn_move,
                        points_3d: vec![[junc_x, 0.0, pocket_z], [turn_exit_pts[0][0], 0.0, turn_exit_pts[0][1]]],
                        envelope: env, yields_to_crosswalks: vec![],
                        yields_to_crossbikes: vec![], protected_arrow_only: false, legal: true,
                    },
                ],
                tapers: vec![TaperTransition {
                    from_lane_id: 1,
                    to_lane_ids: vec![2],
                    kind: TaperKind::TurnPocket,
                    start_s: pocket_start,
                    length_m: taper_m,
                    merge_priority: MergePriority::ZipperAlternate,
                }],
                merges: vec![],
                conflicts: vec![],
                emergency_corridor: EmergencyCorridorRule::CurbPullOver,
                emergency_shoulders: vec![],
                ..Default::default()
            },
            parking_map: Default::default(),
            pedestrian_graph: Default::default(),
            signal_plans: vec![],
            signs: vec![],
            signal_heads: vec![],
        };

        let mut net = Network::new(timing.clone());
        let ids = net.add_contract(&contract, &dims);
        let main_lane = ids[&1];
        let pocket_lane = ids[&2];
        let straight_exit = ids[&3];
        let turn_exit = ids[&4];

        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(41);
        put(&mut fleet, &net, &mut rng, main_lane, 24.0, 8.0);
        fleet.cars[0].intended_movement = Some(side.median_turn());
        put(&mut fleet, &net, &mut rng, main_lane, 8.0, 8.0);
        fleet.cars[1].intended_movement = Some(Movement::Through);

        let walkers = Grid::new(PERSON_CELL_M);
        let mut car0_entered_pocket_before_solid = false;
        let mut saw_pocket_signal = false;
        for step in 1..=1200 {
            let time = step as f64 * FIXED_STEP_S;
            let ctx = StepCtx { net: &net, time, seed_int: 41, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
            let prev_yaw = [fleet.yaw[0], fleet.yaw[1]];
            fleet.sense(&net, &[], &[], &walkers, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet.settle_claims(&net);
            if fleet.cars[0].lane == pocket_lane && fleet.x[0] <= solid_start + 15.0 {
                car0_entered_pocket_before_solid = true;
            }
            if fleet.cars[0].turn_side == (if s > 0.0 { 1 } else { -1 }) {
                saw_pocket_signal = true;
            }
            for k in 0..2 {
                assert!(geom::wrap_pi(fleet.yaw[k] - prev_yaw[k]).abs() < 0.12, "{side:?} car {k} snapped");
            }
            let pose = |k: usize| (fleet.x[k], fleet.z[k], fleet.yaw[k], fleet.cars[k].len, fleet.cars[k].wid);
            assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "{side:?} overlap at {time:.2}s");
        }
        assert!(saw_pocket_signal, "{side:?} turning car must signal toward turn pocket");
        assert!(car0_entered_pocket_before_solid, "{side:?} turning car must pre-select pocket before solid line");
        assert_eq!(fleet.stats.pocket_entries, 1, "{side:?} only the turning car enters the pocket");
        assert_eq!(fleet.cars[0].lane, turn_exit, "{side:?} pocket car must legally complete the turn");
        assert_eq!(fleet.cars[1].lane, straight_exit, "{side:?} through car must stay in ThroughOnly and exit straight");
    }
}

#[test]
fn zipper_merge_alternates_two_lanes_into_one_with_zero_overlaps_and_no_overshoot() {
    use crate::contract::{
        ContractLaneRole, DrivableLane, DrivingSide, EmergencyCorridorRule, MergePriority,
        MergeZone, StreetContract, StripKind, TrafficGraph, VehicleEnvelope as ContractEnvelope,
    };

    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let dims = crate::standards::StreetDims::from_standards(&standards).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let w = dims.city_lane_m;
    let speed = 11.0;
    let taper_len = dims.lane_drop_taper_m(w, speed);
    let merge_start = 60.0;
    let merge_end = merge_start + taper_len;
    let env = ContractEnvelope {
        max_length_m: 13.0,
        max_width_m: dims.vehicle_width_max_m,
        max_height_m: 4.2,
        min_turn_radius_m: 12.0,
    };

    for side in [DrivingSide::Right, DrivingSide::Left] {
        // Dropping outer lane sits on the curb side (+w*sign in z), merging into continuing lane at z = 0.
        let drop_z = w * side.sign();
        let contract = StreetContract {
            driving_side: side,
            rulebook_id: "zipper-test".into(),
            traffic_graph: TrafficGraph {
                lanes: vec![
                    DrivableLane {
                        id: 1, corridor_id: 1, way_id: "Arterial".into(), level_id: 0,
                        kind: StripKind::Travel, role: ContractLaneRole::ThroughOnly, direction: 1,
                        centerline_3d: vec![[0.0, 0.0, 0.0], [merge_end + 160.0, 0.0, 0.0]],
                        width_m: w, speed_limit_mps: speed, envelope: env,
                        left_change_legal: false, right_change_legal: false,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                    DrivableLane {
                        id: 2, corridor_id: 1, way_id: "Arterial".into(), level_id: 0,
                        kind: StripKind::Travel, role: ContractLaneRole::ThroughOnly, direction: 1,
                        centerline_3d: vec![[0.0, 0.0, drop_z], [merge_end, 0.0, drop_z]],
                        width_m: w, speed_limit_mps: speed, envelope: env,
                        left_change_legal: side == DrivingSide::Right,
                        right_change_legal: side == DrivingSide::Left,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                    // Downstream continuation so continuing lane stays non-terminal.
                    DrivableLane {
                        id: 3, corridor_id: 2, way_id: "Arterial".into(), level_id: 0,
                        kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                        centerline_3d: vec![[merge_end + 160.0, 0.0, 0.0], [merge_end + 320.0, 0.0, 0.0]],
                        width_m: w, speed_limit_mps: speed, envelope: env,
                        left_change_legal: false, right_change_legal: false,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                ],
                turn_arcs: vec![],
                tapers: vec![],
                merges: vec![MergeZone {
                    id: 1,
                    dropping_lane_id: 2,
                    continuing_lane_id: 1,
                    start_s: merge_start,
                    end_s: merge_end,
                    priority: MergePriority::ZipperAlternate,
                }],
                conflicts: vec![],
                emergency_corridor: EmergencyCorridorRule::CurbPullOver,
                emergency_shoulders: vec![],
                ..Default::default()
            },
            parking_map: Default::default(),
            pedestrian_graph: Default::default(),
            signal_plans: vec![],
            signs: vec![],
            signal_heads: vec![],
        };

        let mut net = Network::new(timing.clone());
        let ids = net.add_contract(&contract, &dims);
        let cont_lane = ids[&1];
        let drop_lane = ids[&2];

        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(53);
        // 3 cars on continuing lane, 3 interleaved cars on dropping lane.
        for &(lane, arc) in &[
            (cont_lane, 54.0),
            (cont_lane, 34.0),
            (cont_lane, 14.0),
            (drop_lane, 46.0),
            (drop_lane, 26.0),
            (drop_lane, 6.0),
        ] {
            put(&mut fleet, &net, &mut rng, lane, arc, 8.5);
        }
        let walkers = Grid::new(PERSON_CELL_M);
        let expected_signal: i8 = if side == DrivingSide::Right { 1 } else { -1 };
        let mut saw_merge_signal = false;
        for step in 1..=1800 {
            let time = step as f64 * FIXED_STEP_S;
            let ctx = StepCtx { net: &net, time, seed_int: 53, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
            let prev_yaws: Vec<f64> = fleet.yaw.clone();
            fleet.sense(&net, &[], &[], &walkers, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet.settle_claims(&net);
            for k in 0..fleet.cars.len() {
                assert!(geom::wrap_pi(fleet.yaw[k] - prev_yaws[k]).abs() < 0.15, "{side:?} car {k} heading jump at {time:.2}s");
                if fleet.cars[k].lane == drop_lane && !fleet.cars[k].cornering() {
                    assert!(
                        fleet.cars[k].arc <= merge_end - fleet.cars[k].len * 0.5 + 0.1,
                        "{side:?} dropping car {k} overshot taper end at arc {:.2} > {:.2}",
                        fleet.cars[k].arc,
                        merge_end
                    );
                    if fleet.cars[k].turn_side == expected_signal {
                        saw_merge_signal = true;
                    }
                }
            }
            for a in 0..fleet.cars.len() {
                for b in (a + 1)..fleet.cars.len() {
                    let pa = (fleet.x[a], fleet.z[a], fleet.yaw[a], fleet.cars[a].len, fleet.cars[a].wid);
                    let pb = (fleet.x[b], fleet.z[b], fleet.yaw[b], fleet.cars[b].len, fleet.cars[b].wid);
                    assert_eq!(geom::obb_penetration(pa, pb), 0.0, "{side:?} zipper overlap between {a} and {b} at {time:.2}s");
                }
            }
        }
        assert!(saw_merge_signal, "{side:?} merging cars must signal toward continuing lane");
        assert_eq!(fleet.stats.merges_completed, 3, "{side:?} all 3 dropping-lane cars must zipper merge");
        for (k, car) in fleet.cars.iter().enumerate() {
            assert_ne!(car.lane, drop_lane, "{side:?} car {k} must have cleared the dropping lane");
            assert!(fleet.x[k] > merge_end + 10.0, "{side:?} car {k} must progress smoothly past the taper");
        }
    }
}

#[test]
fn vehicle_holds_indefinitely_without_timeout_creep_for_slow_pedestrian() {
    let net = road(false);
    let lane = net.lane_by_key("right").unwrap();
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(61);
    put(&mut fleet, &net, &mut rng, lane, 40.0, 9.0);
    let walker_x = [75.0];
    let walker_z = [fleet.z[0]];
    let mut grid = Grid::new(PERSON_CELL_M);
    grid.build(&walker_x, &walker_z, PERSON_CELL_M, |_| true);
    let mut max_decel = 0.0f64;
    let mut stopped_arc: Option<f64> = None;
    // Hold for 30 full seconds (well past the removed 4 s PERSON_HOLD_MAX_S timeout).
    for step in 1..=1800 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 61, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        let prev_speed = fleet.cars[0].speed;
        fleet.sense(&net, &walker_x, &walker_z, &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        let decel = (prev_speed - fleet.cars[0].speed) / FIXED_STEP_S;
        max_decel = max_decel.max(decel);
        assert!(
            geom::obb_clearance(walker_x[0], walker_z[0], (fleet.x[0], fleet.z[0], fleet.yaw[0], fleet.cars[0].len, fleet.cars[0].wid))
                >= PERSON_CAPSULE_R_M - 1e-6,
            "vehicle encroached on walker at {time:.2}s"
        );
        if fleet.cars[0].speed == 0.0 {
            let arc = fleet.cars[0].arc;
            if let Some(prev) = stopped_arc {
                assert!((arc - prev).abs() < 1e-6, "vehicle crept after stopping at {time:.2}s ({prev:.3} -> {arc:.3})");
            } else {
                stopped_arc = Some(arc);
            }
        }
    }
    assert!(stopped_arc.is_some(), "vehicle must come to a full stop before pedestrian");
    assert_eq!(fleet.cars[0].speed, 0.0, "vehicle must remain stopped after 30 s with zero timeout-creep");
    assert!(max_decel <= DECEL + 0.05, "deceleration {max_decel:.2} m/s^2 exceeded physical brake limit");

    // Once the walker clears, the vehicle smoothly resumes.
    let empty = Grid::new(PERSON_CELL_M);
    for step in 1801..=2000 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 61, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &empty, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
    }
    assert!(fleet.cars[0].arc > walker_x[0] + 5.0, "vehicle must resume cleanly after pedestrian clears");
}

#[test]
fn permissive_turn_yields_to_occupied_exit_crosswalk() {
    let mut net = Network::new(road(false).timing);
    let lane = |key: &str, a, b| LaneBuild {
        key: key.into(), segment: key.into(), street: key.into(), highway: "residential".into(),
        role: geom::LaneRole::Through, painted_through_mapped: false, width: 3.5,
        points: vec![a, b], start_node: a, end_node: b, max_speed: 9.0,
        control: ControlKind::None, outgoing: None, legal: None, tile: None, level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![
            lane("in", [0.0, 0.0], [40.0, 0.0]),
            lane("right_out", [40.0, 0.0], [40.0, 50.0]),
        ],
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(71);
    put(&mut fleet, &net, &mut rng, 0, 26.0, 4.0);
    fleet.cars[0].next = 0;
    // Occupied pedestrian crosswalk across the exit leg at z = 6.0.
    let cw = [Band { a: [36.0, 6.0], b: [44.0, 6.0] }];
    let grid = Grid::new(PERSON_CELL_M);
    for step in 1..=360 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 71, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, &cw);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        let nose_z = fleet.z[0] + fleet.yaw[0].cos() * fleet.cars[0].len * 0.5;
        assert!(nose_z < 5.5, "permissive turn entered occupied exit crosswalk (nose_z={nose_z:.2}) at {time:.2}s");
    }
    assert_eq!(fleet.cars[0].speed, 0.0, "turning car must hold safely until exit crosswalk clears");
    // Release crosswalk -> car completes turn.
    for step in 361..=900 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 71, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
    }
    assert_eq!(fleet.cars[0].lane, 1);
    assert!(fleet.z[0] > 12.0, "turning car completes exit once crosswalk clears");
}

#[test]
fn curb_turning_car_yields_to_cyclist_on_bikeway_in_rht_and_lht() {
    use crate::contract::{
        ContractLaneRole, DrivableLane, DrivingSide, EmergencyCorridorRule, StreetContract,
        StripKind, TrafficGraph, TurnArc, TurnMovement, VehicleEnvelope as ContractEnvelope,
    };

    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let dims = crate::standards::StreetDims::from_standards(&standards).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let w = dims.city_lane_m;
    let bw = dims.bike_lane_min_m;
    let env = ContractEnvelope {
        max_length_m: 13.0,
        max_width_m: dims.vehicle_width_max_m,
        max_height_m: 4.2,
        min_turn_radius_m: 12.0,
    };
    let bike_env = ContractEnvelope {
        max_length_m: 2.4,
        max_width_m: bw,
        max_height_m: 2.5,
        min_turn_radius_m: 3.0,
    };

    for side in [DrivingSide::Right, DrivingSide::Left] {
        let s = side.sign(); // +1 RHT (curb at +z), -1 LHT (curb at -z)
        let bike_z = (w * 0.5 + bw * 0.5) * s;
        let turn_move = if side == DrivingSide::Right { TurnMovement::Right } else { TurnMovement::Left };
        let contract = StreetContract {
            driving_side: side,
            rulebook_id: "bike-yield-test".into(),
            traffic_graph: TrafficGraph {
                lanes: vec![
                    // Motor approach heading East (+x) at z = 0.
                    DrivableLane {
                        id: 1, corridor_id: 1, way_id: "Main".into(), level_id: 0,
                        kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                        centerline_3d: vec![[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]],
                        width_m: w, speed_limit_mps: 11.0, envelope: env,
                        left_change_legal: false, right_change_legal: false,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                    // Adjacent curb-side BikeOnly lane heading East (+x).
                    DrivableLane {
                        id: 2, corridor_id: 1, way_id: "Main".into(), level_id: 0,
                        kind: StripKind::BikeOnly, role: ContractLaneRole::BikeOnly, direction: 1,
                        centerline_3d: vec![[0.0, 0.0, bike_z], [50.0, 0.0, bike_z]],
                        width_m: bw, speed_limit_mps: crate::bikes::BICYCLE_PROFILE.cruise_mps, envelope: bike_env,
                        left_change_legal: false, right_change_legal: false,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                    // Curb-side turn exit for motor vehicle (South +z in RHT, North -z in LHT).
                    DrivableLane {
                        id: 3, corridor_id: 2, way_id: "Side".into(), level_id: 0,
                        kind: StripKind::Travel, role: ContractLaneRole::AllMovements, direction: 1,
                        centerline_3d: vec![[50.0, 0.0, 0.0], [50.0, 0.0, 60.0 * s]],
                        width_m: w, speed_limit_mps: 10.0, envelope: env,
                        left_change_legal: false, right_change_legal: false,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                    // Straight bikeway continuation across the intersection.
                    DrivableLane {
                        id: 4, corridor_id: 3, way_id: "Main".into(), level_id: 0,
                        kind: StripKind::BikeOnly, role: ContractLaneRole::BikeOnly, direction: 1,
                        centerline_3d: vec![[50.0, 0.0, bike_z], [110.0, 0.0, bike_z]],
                        width_m: bw, speed_limit_mps: crate::bikes::BICYCLE_PROFILE.cruise_mps, envelope: bike_env,
                        left_change_legal: false, right_change_legal: false,
                        approach_control: Default::default(), in_roundabout: false,
                        roundabout_id: None, no_lane_change_zones: vec![],
                    },
                ],
                turn_arcs: vec![
                    TurnArc {
                        id: 10, junction_id: 1, from_lane_id: 1, to_lane_id: 3, movement: turn_move,
                        points_3d: vec![[50.0, 0.0, 0.0], [50.0, 0.0, 10.0 * s]],
                        envelope: env, yields_to_crosswalks: vec![],
                        yields_to_crossbikes: vec![], protected_arrow_only: false, legal: true,
                    },
                    TurnArc {
                        id: 11, junction_id: 1, from_lane_id: 2, to_lane_id: 4, movement: TurnMovement::Through,
                        points_3d: vec![[50.0, 0.0, bike_z], [60.0, 0.0, bike_z]],
                        envelope: bike_env, yields_to_crosswalks: vec![],
                        yields_to_crossbikes: vec![], protected_arrow_only: false, legal: true,
                    },
                ],
                tapers: vec![],
                merges: vec![],
                conflicts: vec![],
                emergency_corridor: EmergencyCorridorRule::CurbPullOver,
                emergency_shoulders: vec![],
                ..Default::default()
            },
            parking_map: Default::default(),
            pedestrian_graph: Default::default(),
            signal_plans: vec![],
            signs: vec![],
            signal_heads: vec![],
        };

        let mut net = Network::new(timing.clone());
        let ids = net.add_contract(&contract, &dims);
        let motor_in = ids[&1];
        let bike_in = ids[&2];
        let motor_out = ids[&3];
        let bike_out = ids[&4];

        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(83);
        // Sedan cannot spawn on BikeOnly; bicycle can.
        assert!(fleet.spawn_kind(&net, bike_in, 20.0, 5.0, crate::output::KIND_SEDAN, 83).is_none());
        let car_i = fleet.spawn_kind(&net, motor_in, 34.0, 6.0, crate::output::KIND_SEDAN, 83).unwrap();
        let bike_i = fleet.spawn_kind(&net, bike_in, 36.0, 5.0, crate::output::KIND_BICYCLE, 83).unwrap();
        let moto_i = fleet.spawn_kind(&net, motor_in, 12.0, 6.0, crate::output::KIND_MOTORCYCLE, 83).unwrap();
        fleet.cars[car_i].intended_movement = Some(side.curb_turn());
        fleet.cars[moto_i].intended_movement = Some(side.curb_turn());

        let grid = Grid::new(PERSON_CELL_M);
        let mut car_yielded_to_bike = false;
        let mut bike_cleared_step = None;
        let mut car_turned_step = None;
        for step in 1..=1200 {
            let time = step as f64 * FIXED_STEP_S;
            let ctx = StepCtx { net: &net, time, seed_int: 83, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
            fleet.sense(&net, &[], &[], &grid, &[]);
            if fleet.cyclist_curb_turn_conflict(&net, car_i) {
                car_yielded_to_bike = true;
            }
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            fleet.settle_claims(&net);
            if bike_cleared_step.is_none() && fleet.cars[bike_i].lane == bike_out && !fleet.cars[bike_i].cornering() {
                bike_cleared_step = Some(step);
            }
            if car_turned_step.is_none() && fleet.cars[car_i].lane == motor_out && !fleet.cars[car_i].cornering() {
                car_turned_step = Some(step);
            }
            for a in 0..fleet.cars.len() {
                for b in (a + 1)..fleet.cars.len() {
                    let pa = (fleet.x[a], fleet.z[a], fleet.yaw[a], fleet.cars[a].len, fleet.cars[a].wid);
                    let pb = (fleet.x[b], fleet.z[b], fleet.yaw[b], fleet.cars[b].len, fleet.cars[b].wid);
                    assert_eq!(geom::obb_penetration(pa, pb), 0.0, "{side:?} bike/car overlap ({a},{b}) at {time:.2}s");
                }
            }
        }
        assert!(car_yielded_to_bike, "{side:?} curb-turning car must detect and yield to cyclist");
        assert!(bike_cleared_step.is_some(), "{side:?} cyclist must clear intersection");
        assert!(car_turned_step.is_some(), "{side:?} turning car must complete turn after cyclist passes");
        assert!(
            bike_cleared_step.unwrap() <= car_turned_step.unwrap(),
            "{side:?} cyclist must pass before turning car completes turn"
        );
        assert_eq!(fleet.cars[moto_i].lane, motor_out, "{side:?} motorcycle must complete legal motor turn");
    }
}

#[test]
fn native_source_with_sourced_sf_bikeways_builds_folsom_bike_lanes() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let bikeways = std::sync::Arc::new(eo_data::bikeways::Bikeways::load(&paths).unwrap());
    let src = crate::native::load(&paths).unwrap().with_bikeways(bikeways);
    let [x, z] = eo_data::groundscale::plan([1503.0, -350.0]);
    let tiles = src.resident_tiles(x, z, 260.0);
    let mut net = src.new_network();
    net.add(src.build(&tiles));

    let bike_lanes: Vec<LaneId> = net
        .alive_lanes()
        .filter(|&id| net.lanes[id as usize].role == geom::LaneRole::BikeOnly)
        .collect();
    assert!(!bike_lanes.is_empty(), "sourced sf-bikeways.json.gz must generate BikeOnly lanes on SoMa streets");

    let mut fleet = Fleet::default();
    let sample = bike_lanes[0];
    assert!(fleet.spawn_kind(&net, sample, 5.0, 4.0, crate::output::KIND_SEDAN, 1).is_none());
    let bi = fleet.spawn_kind(&net, sample, 5.0, 4.0, crate::output::KIND_BICYCLE, 1).unwrap();
    let mut rng = Mulberry32::new(1);
    let grid = Grid::new(PERSON_CELL_M);
    for step in 1..=120 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 1, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
    }
    assert!(fleet.cars[bi].travelled > 3.0, "cyclist rides smoothly along sourced SF bikeway");
}

#[test]
fn un_noded_split_seam_crossing_and_grazing_bend_yield_without_overlap() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let dims = crate::standards::StreetDims::from_standards(&standards).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let lane_w = dims.city_lane_m;
    let mk_lane = |key: &str, pts: Vec<P2>, max_speed: f64| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: lane_w,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };

    // Case 1: A bus approaches a mid-block straight polyline split 5.8 m before an
    // un-noded perpendicular crossing while a fast sedan approaches from the side.
    let mut net = Network::new(timing.clone());
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("north-1", vec![[0.0, 60.0], [0.0, 5.8]], 7.2),
            mk_lane("north-2", vec![[0.0, 5.8], [0.0, -60.0]], 7.2),
            mk_lane("west", vec![[60.0, 0.0], [-60.0, 0.0]], 9.0),
        ],
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let bus_i = fleet.spawn_kind(&net, 0, 32.0, 6.2, crate::output::KIND_BUS, 1).unwrap();
    let car_i = fleet.spawn_kind(&net, 2, 24.0, 8.9, crate::output::KIND_SEDAN, 1).unwrap();
    let mut rng = Mulberry32::new(7);
    let grid = Grid::new(PERSON_CELL_M);
    for step in 1..=600 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 7, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &grid, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        let pa = (fleet.x[bus_i], fleet.z[bus_i], fleet.yaw[bus_i], fleet.cars[bus_i].len, fleet.cars[bus_i].wid);
        let pb = (fleet.x[car_i], fleet.z[car_i], fleet.yaw[car_i], fleet.cars[car_i].len, fleet.cars[car_i].wid);
        assert_eq!(geom::obb_penetration(pa, pb), 0.0, "split-seam crossing overlap at {time:.2}s");
    }
    assert!(fleet.cars[bus_i].travelled > 35.0 && fleet.cars[car_i].travelled > 35.0, "both vehicles clear the crossing");

    // Case 2: A sharp bend on a separate segment grazes within 2.15 m of a straight
    // lane without crossing centerlines; swept bend detection must prevent corner contact.
    let mut net2 = Network::new(timing);
    net2.add(NetworkBuild {
        lanes: vec![
            mk_lane("straight", vec![[80.0, 0.0], [-80.0, 0.0]], 6.5),
            mk_lane("graze", vec![[40.0, 30.0], [30.0, 12.0], [0.0, 2.15], [-2.0, 24.0]], 6.5),
        ],
        ..Default::default()
    });
    let mut fleet2 = Fleet::default();
    let straight_i = fleet2.spawn_kind(&net2, 0, 50.0, 6.5, crate::output::KIND_SEDAN, 1).unwrap();
    let bend_i = fleet2.spawn_kind(&net2, 1, 22.0, 4.5, crate::output::KIND_SEDAN, 1).unwrap();
    let mut rng2 = Mulberry32::new(7);
    for step in 1..=600 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net2, time, seed_int: 7, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet2.sense(&net2, &[], &[], &grid, &[]);
        fleet2.act(&ctx, FIXED_STEP_S, &mut rng2, step);
        fleet2.settle_claims(&net2);
        let pa = (fleet2.x[straight_i], fleet2.z[straight_i], fleet2.yaw[straight_i], fleet2.cars[straight_i].len, fleet2.cars[straight_i].wid);
        let pb = (fleet2.x[bend_i], fleet2.z[bend_i], fleet2.yaw[bend_i], fleet2.cars[bend_i].len, fleet2.cars[bend_i].wid);
        assert_eq!(geom::obb_penetration(pa, pb), 0.0, "grazing bend overlap at {time:.2}s");
    }
    assert!(fleet2.cars[straight_i].travelled > 30.0, "straight car clears grazing bend");
}

#[test]
fn replacement_spawn_respects_claimed_turn_sweep_and_pedestrian_braking_corridor() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let dims = crate::standards::StreetDims::from_standards(&standards).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let lane_w = dims.city_lane_m;
    let mk_lane = |key: &str, pts: Vec<P2>| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: lane_w,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };

    // 1. Replacement spawn must reject a slot crossing another car's claimed turn sweep.
    let mut net = Network::new(timing.clone());
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("approach", vec![[0.0, 50.0], [0.0, 6.0]]),
            mk_lane("left-exit", vec![[-6.0, 0.0], [-50.0, 0.0]]),
            mk_lane("cross-lane", vec![[-2.0, 1.0], [-2.0, 40.0]]),
        ],
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let turner = fleet.spawn_kind(&net, 0, 38.0, 4.0, crate::output::KIND_SEDAN, 1).unwrap();
    let probe = fleet.spawn_kind(&net, 1, 25.0, 4.0, crate::output::KIND_SEDAN, 1).unwrap();
    fleet.cars[turner].next = 0;
    fleet.cars[turner].claim_node = net.lanes[0].end_node;
    assert!(
        fleet.insert_blocked(&net, 2, 3.0, probe),
        "replacement slot crossing an active claimed left-turn sweep must be rejected"
    );

    // 2. Pedestrian landing check must reject spawning within forward braking room of a walker.
    let mut crowd = crate::pedestrians::Crowd::default();
    crowd.x.push(0.0);
    crowd.z.push(14.5); // 4.5 m ahead of car center (1.55 m ahead of front bumper)
    let landing_body = TrafficObstacle {
        pos: [0.0, 10.0],
        yaw: 0.0,
        length: f64::from(PRESENTED_LENGTH[0]),
        width: f64::from(PRESENTED_WIDTH[0]),
        level: 0,
    };
    assert!(
        !crowd.traffic_landing_clear(landing_body, None),
        "car spawning up to 4.5 m/s must not land inside braking distance of a walker ahead"
    );
    let far_clear_body = TrafficObstacle { pos: [0.0, 4.0], ..landing_body };
    assert!(
        crowd.traffic_landing_clear(far_clear_body, None),
        "car with full stopping room ahead of walker may spawn"
    );
}

#[test]
fn mutual_stop_deadlock_and_overlap_escape_resolve_deterministically() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let mk_lane = |key: &str, pts: Vec<P2>| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("east", vec![[-60.0, 0.0], [60.0, 0.0]]),
            mk_lane("north", vec![[0.0, 60.0], [0.0, -60.0]]),
        ],
        ..Default::default()
    });

    // Part A: Mutual stop (`speed <= 0.5` for both) must break deterministically
    // via `priority_yields` (claim holder first, then lower `id`) instead of freezing both.
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(7);
    put(&mut fleet, &net, &mut rng, 0, 54.0, 0.0); // id = 1, 6 m before (0, 0)
    put(&mut fleet, &net, &mut rng, 1, 54.0, 0.0); // id = 2, 6 m before (0, 0)
    assert!(!yields_to(&fleet.cars[0], &fleet.cars[1]), "lower id gets priority when both stopped");
    assert!(yields_to(&fleet.cars[1], &fleet.cars[0]), "higher id yields when both stopped");

    fleet.cars[1].claim_node = 0;
    assert!(yields_to(&fleet.cars[0], &fleet.cars[1]), "claim holder gets priority over lower id");
    assert!(!yields_to(&fleet.cars[1], &fleet.cars[0]), "claim holder does not yield when both stopped");
    fleet.cars[1].claim_node = NONE;

    let walkers = Grid::new(PERSON_CELL_M);
    for step in 1..=600 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 7, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        let p0 = (fleet.x[0], fleet.z[0], fleet.yaw[0], fleet.cars[0].len, fleet.cars[0].wid);
        let p1 = (fleet.x[1], fleet.z[1], fleet.yaw[1], fleet.cars[1].len, fleet.cars[1].wid);
        assert_eq!(geom::obb_penetration(p0, p1), 0.0, "mutual-stop resolution overlap at {time:.2}s");
    }
    assert!(fleet.cars[0].arc > 80.0 && fleet.cars[1].arc > 80.0, "both cars must clear crossing from mutual stop");

    // Part B: Overlap-escape: when two cars already overlap at rest, the priority car
    // creeps forward along its path while the yielding car holds until separated.
    let mut fleet2 = Fleet::default();
    let mut rng2 = Mulberry32::new(11);
    put(&mut fleet2, &net, &mut rng2, 0, 59.0, 0.0); // id = 1, overlapping at (0, 0)
    put(&mut fleet2, &net, &mut rng2, 1, 59.0, 0.0); // id = 2, overlapping at (0, 0)
    let pen0 = geom::obb_penetration(
        (fleet2.x[0], fleet2.z[0], fleet2.yaw[0], fleet2.cars[0].len, fleet2.cars[0].wid),
        (fleet2.x[1], fleet2.z[1], fleet2.yaw[1], fleet2.cars[1].len, fleet2.cars[1].wid),
    );
    assert!(pen0 > 0.0, "test setup must begin overlapping");

    fleet2.sense(&net, &[], &[], &walkers, &[]);
    assert!(fleet2.overlap_escape[0], "priority car enters overlap-escape mode");
    assert!(!fleet2.overlap_escape[1], "yielding car does not enter overlap-escape mode");
    assert_eq!(fleet2.cross_gap[1], 0.0, "yielding car holds while overlapping");

    let mut separated_step = None;
    let initial_arc1 = fleet2.cars[1].arc;
    for step in 1..=600 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 11, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet2.sense(&net, &[], &[], &walkers, &[]);
        fleet2.act(&ctx, FIXED_STEP_S, &mut rng2, step);
        fleet2.settle_claims(&net);
        let pen = geom::obb_penetration(
            (fleet2.x[0], fleet2.z[0], fleet2.yaw[0], fleet2.cars[0].len, fleet2.cars[0].wid),
            (fleet2.x[1], fleet2.z[1], fleet2.yaw[1], fleet2.cars[1].len, fleet2.cars[1].wid),
        );
        if separated_step.is_none() {
            if pen == 0.0 {
                separated_step = Some(step);
            } else {
                assert!(
                    (fleet2.cars[1].arc - initial_arc1).abs() < 1e-6,
                    "yielding car must hold while priority car creeps clear"
                );
            }
        } else {
            assert_eq!(pen, 0.0, "cars must stay separated after overlap escape at {time:.2}s");
        }
    }
    assert!(separated_step.is_some(), "overlapping cars must separate cleanly");
    assert!(fleet2.cars[0].arc > 80.0 && fleet2.cars[1].arc > 80.0, "both cars clear after overlap escape");
}

#[test]
fn mid_corner_stalled_claim_expires_and_unblocks_junction() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let mk_lane = |key: &str, pts: Vec<P2>, start_node: P2, end_node: P2| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node,
        end_node,
        points: pts,
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("south-in", vec![[2.0, 60.0], [2.0, 0.0]], [0.0, 60.0], [0.0, 0.0]),
            mk_lane("west-out", vec![[0.0, -2.0], [-60.0, -2.0]], [0.0, 0.0], [-60.0, 0.0]),
            mk_lane("west-in", vec![[-60.0, 2.0], [0.0, 2.0]], [-60.0, 0.0], [0.0, 0.0]),
            mk_lane("east-out", vec![[0.0, 2.0], [60.0, 2.0]], [0.0, 0.0], [60.0, 0.0]),
        ],
        ..Default::default()
    });
    let from_lane = net.lane_by_key("south-in").unwrap();
    let to_lane = net.lane_by_key("west-out").unwrap();
    let cross_in = net.lane_by_key("west-in").unwrap();
    let cross_out = net.lane_by_key("east-out").unwrap();
    let node = net.lanes[from_lane as usize].end_node;
    let link_ix = net.lanes[from_lane as usize].links.iter().position(|l| l.to == to_lane).unwrap();
    let turn_m = net.movement_index(node, from_lane, link_ix as u16).unwrap();
    let cross_link = net.lanes[cross_in as usize].links.iter().position(|l| l.to == cross_out).unwrap();
    let cross_m = net.movement_index(node, cross_in, cross_link as u16).unwrap();

    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(13);
    put(&mut fleet, &net, &mut rng, from_lane, 50.0, 0.0);
    put(&mut fleet, &net, &mut rng, cross_in, 35.0, 0.0);
    fleet.cars[0].next = link_ix as u16;
    fleet.take_claim(0, node, turn_m);
    assert!(fleet.begin_corner(&net, 0, to_lane, 0.0, 0.0, FIXED_STEP_S));
    assert!(fleet.cars[0].cornering());
    fleet.write_pose(&net, 0);
    assert!(!fleet.box_compatible(&net, node, cross_m, 1), "active claim initially blocks crossing movement");

    // Place a stationary obstacle directly ahead of Car 0's mid-corner pose so it stalls mid-turn.
    let (s, c) = fleet.yaw[0].sin_cos();
    let dist = fleet.cars[0].len * 0.5 + 2.4 + 0.15;
    let blocker = TrafficObstacle {
        pos: [fleet.x[0] + s * dist, fleet.z[0] + c * dist],
        yaw: fleet.yaw[0],
        length: 4.8,
        width: 2.0,
        level: 0,
    };
    let walkers = Grid::new(PERSON_CELL_M);
    let steps = ((CLAIM_STALL_S + 1.0) / FIXED_STEP_S).ceil() as u64;
    for step in 1..=steps {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 13, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.sense_obstacle(&net, blocker);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
    }
    assert!(fleet.cars[0].cornering(), "car remained mid-corner behind obstacle");
    assert_eq!(fleet.cars[0].claim_node, NONE, "mid-corner stalled claim must expire after CLAIM_STALL_S");
    assert!(fleet.stats.claims_expired >= 1, "expired claim must be recorded in stats");
    assert!(fleet.box_compatible(&net, node, cross_m, 1), "crossing movement unblocked once stalled claim expires");
}

#[test]
fn mapped_stop_proceeds_when_priority_car_is_stopped_in_queue() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let mk_lane = |key: &str, pts: Vec<P2>, start_node: P2, end_node: P2, control: ControlKind| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node,
        end_node,
        points: pts,
        max_speed: 10.0,
        control,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("main-in", vec![[-80.0, 2.0], [-6.0, 2.0]], [-80.0, 0.0], [0.0, 0.0], ControlKind::None),
            mk_lane("main-out", vec![[6.0, 2.0], [80.0, 2.0]], [0.0, 0.0], [80.0, 0.0], ControlKind::None),
            mk_lane(
                "minor-in",
                vec![[2.0, 60.0], [2.0, 6.0]],
                [0.0, 60.0],
                [0.0, 0.0],
                ControlKind::MappedStop { id: 1, stop_offset_m: 6.0, bar_depth_m: 0.5, all_way: false },
            ),
            mk_lane("minor-out", vec![[2.0, -6.0], [2.0, -60.0]], [0.0, 0.0], [0.0, -60.0], ControlKind::None),
        ],
        ..Default::default()
    });
    let main_in = net.lane_by_key("main-in").unwrap();
    let main_out = net.lane_by_key("main-out").unwrap();
    let minor_in = net.lane_by_key("minor-in").unwrap();
    let minor_out = net.lane_by_key("minor-out").unwrap();
    let node = net.lanes[minor_in as usize].end_node;
    let minor_link = net.lanes[minor_in as usize].links.iter().position(|l| l.to == minor_out).unwrap();
    let minor_m = net.movement_index(node, minor_in, minor_link as u16).unwrap();
    let main_link = net.lanes[main_in as usize].links.iter().position(|l| l.to == main_out).unwrap();
    let main_m = net.movement_index(node, main_in, main_link as u16).unwrap();
    assert!(net.movements_conflict(node, minor_m, main_m), "fixture movements must conflict in the box");

    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(17);
    // Priority car stopped in a queue 14 m upstream of the intersection (`gap > 0`, `speed = 0.0`).
    put(&mut fleet, &net, &mut rng, main_in, 60.0, 0.0);
    fleet.cars[0].next = main_link as u16;
    // Minor-road car stopped at the mapped stop bar and ready (`stop_arrival = Some(0.0)`).
    put(&mut fleet, &net, &mut rng, minor_in, 40.0, 0.0);
    let minor_station = stops::stop_station(&net, &fleet.cars[1]).unwrap();
    fleet.place(&net, 1, minor_in, minor_station, 0.0);
    fleet.cars[1].next = minor_link as u16;
    fleet.cars[1].stop_arrival = Some(0.0);

    let walkers = Grid::new(PERSON_CELL_M);
    fleet.sense(&net, &[], &[], &walkers, &[]);
    let ctx = StepCtx { net: &net, time: 2.0, seed_int: 17, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
    assert!(
        fleet.mapped_stop_clear(&ctx, 1, minor_m),
        "minor-road stop must NOT starve when priority car is sitting stopped upstream in a queue"
    );

    // When the priority car is actually moving toward the junction, minor road must still yield.
    fleet.cars[0].speed = 8.0;
    fleet.sense(&net, &[], &[], &walkers, &[]);
    assert!(
        !fleet.mapped_stop_clear(&ctx, 1, minor_m),
        "minor-road stop must still yield to a moving priority vehicle"
    );

    // Step simulation while priority car is held in its upstream queue; minor car must clear cleanly.
    fleet.cars[0].speed = 0.0;
    let queue_blocker = TrafficObstacle { pos: [-12.0, 2.0], yaw: std::f64::consts::FRAC_PI_2, length: 4.5, width: 2.0, level: 0 };
    for step in 1..=360 {
        let time = 2.0 + step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 17, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.sense_obstacle(&net, queue_blocker);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
    }
    assert_eq!(fleet.cars[1].lane, minor_out, "minor car must proceed through intersection past stopped priority queue");
}

#[test]
fn stop_bar_holds_behind_upstream_edge_and_clamps_without_breaking_yellow_commitment() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let stop_offset = 14.0;
    let bar_depth = 0.6;
    let upstream_edge_from_end = stop_offset + bar_depth * 0.5;
    let build_net = || {
        let mut net = Network::new(timing.clone());
        let mk_lane = |key: &str, pts: Vec<P2>, start_node: P2, end_node: P2, control: ControlKind| LaneBuild {
            key: key.into(),
            segment: key.into(),
            street: key.into(),
            highway: "secondary".into(),
            role: geom::LaneRole::Through,
            painted_through_mapped: false,
            width: 3.6,
            start_node,
            end_node,
            points: pts,
            max_speed: 12.0,
            control,
            outgoing: None,
            legal: None,
            tile: None,
            level: 0,
        };
        let mk_member = |lane: u32| crate::signals::MemberInput {
            lane,
            highway: "secondary".into(),
            posted_mps: 11.176,
            recorded_mps: None,
            stop_offset_m: stop_offset,
            carriageway_half_m: Some(3.6),
        };
        net.add(NetworkBuild {
            lanes: vec![
                mk_lane(
                    "eb-in",
                    vec![[-100.0, 2.0], [0.0, 2.0]],
                    [-100.0, 0.0],
                    [0.0, 0.0],
                    ControlKind::Signal { junction: 0, axis: 0, stop_offset_m: stop_offset, bar_depth_m: bar_depth, drawn: true, turn_on_red: false },
                ),
                mk_lane("eb-out", vec![[0.0, 2.0], [80.0, 2.0]], [0.0, 0.0], [80.0, 0.0], ControlKind::None),
                mk_lane(
                    "nb-in",
                    vec![[2.0, 80.0], [2.0, 0.0]],
                    [0.0, 80.0],
                    [0.0, 0.0],
                    ControlKind::Signal { junction: 0, axis: 1, stop_offset_m: stop_offset, bar_depth_m: bar_depth, drawn: true, turn_on_red: false },
                ),
                mk_lane("nb-out", vec![[2.0, 0.0], [2.0, -80.0]], [0.0, 0.0], [0.0, -80.0], ControlKind::None),
            ],
            junctions: vec![crate::signals::JunctionInput {
                signal_ids: vec!["s0".into()],
                centre: [0.0, 0.0],
                phase_offset: 0.0,
                orphan: false,
                axes: vec![
                    crate::signals::AxisInput { bearing: std::f64::consts::FRAC_PI_2, members: vec![mk_member(0)] },
                    crate::signals::AxisInput { bearing: 0.0, members: vec![mk_member(2)] },
                ],
                crossing_m: vec![0.0, 0.0],
                tile: None,
            }],
            ..Default::default()
        });
        net
    };

    let net = build_net();
    let eb_in = net.lane_by_key("eb-in").unwrap();
    let eb_out = net.lane_by_key("eb-out").unwrap();
    let nb_in = net.lane_by_key("nb-in").unwrap();
    let lane_len = net.lanes[eb_in as usize].length;
    let walkers = Grid::new(PERSON_CELL_M);

    // Find a RED time, a GREEN time, and a YELLOW time for axis 0.
    let find_time = |want: u8| -> f64 {
        (0..1200)
            .map(|k| k as f64 * 0.25)
            .find(|&t| net.junctions[0].aspect_at(0, t) == want)
            .expect("signal aspect exists in cycle")
    };
    let red_t = find_time(RED);
    let green_t = find_time(GREEN);
    let yellow_t = find_time(YELLOW);

    // Case A: Fast approach to RED painted stop bar must hold strictly behind the upstream bar edge.
    let mut fleet_red = Fleet::default();
    let mut rng_red = Mulberry32::new(21);
    put(&mut fleet_red, &net, &mut rng_red, eb_in, 55.0, 11.5);
    for step in 1..=480 {
        let ctx = StepCtx { net: &net, time: red_t, seed_int: 21, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_red.sense(&net, &[], &[], &walkers, &[]);
        fleet_red.act(&ctx, FIXED_STEP_S, &mut rng_red, step);
        fleet_red.settle_claims(&net);
        let front_rem = lane_len - (fleet_red.cars[0].arc + fleet_red.cars[0].len * 0.5);
        assert!(
            front_rem >= upstream_edge_from_end - 1e-5,
            "red-light stop must not overshoot upstream edge of painted bar: rem={front_rem:.3} < {upstream_edge_from_end:.3}"
        );
    }
    assert!(fleet_red.cars[0].speed <= STALL_SPEED_MS, "car must come to a full stop at red bar");
    assert_eq!(fleet_red.stats.red_entries, 0);

    // Case B: GREEN signal but box occupied — car must wait BEHIND the painted bar (geometric_hold.max(bar_hold)).
    let mut fleet_box = Fleet::default();
    let mut rng_box = Mulberry32::new(22);
    put(&mut fleet_box, &net, &mut rng_box, eb_in, 58.0, 8.0);
    put(&mut fleet_box, &net, &mut rng_box, nb_in, 60.0, 0.0);
    let node = net.lanes[eb_in as usize].end_node;
    let nb_m = net.movement_index(node, nb_in, 0).unwrap();
    fleet_box.take_claim(1, node, nb_m);
    for step in 1..=240 {
        let ctx = StepCtx { net: &net, time: green_t, seed_int: 22, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        // Keep Car 1 holding the conflicting claim throughout this brief wait window.
        fleet_box.cars[1].claim_stall = 0.0;
        fleet_box.sense(&net, &[], &[], &walkers, &[]);
        fleet_box.act(&ctx, FIXED_STEP_S, &mut rng_box, step);
        fleet_box.settle_claims(&net);
        let front_rem = lane_len - (fleet_box.cars[0].arc + fleet_box.cars[0].len * 0.5);
        assert!(
            front_rem >= upstream_edge_from_end - 1e-5,
            "car waiting for occupied box on green must stay behind painted bar: rem={front_rem:.3} < {upstream_edge_from_end:.3}"
        );
    }

    // Case C: Fast approach past braking distance on YELLOW commits cleanly through the intersection.
    let mut fleet_yel = Fleet::default();
    let mut rng_yel = Mulberry32::new(23);
    let nose = presented(0).0 * 0.5;
    let start_arc = lane_len - (upstream_edge_from_end + nose + 2.5); // 2.5 m before bar at 11 m/s (braking ~11.6 m)
    put(&mut fleet_yel, &net, &mut rng_yel, eb_in, start_arc, 11.0);
    for step in 1..=240 {
        let time = yellow_t + (step as f64 * FIXED_STEP_S).min(2.0);
        let ctx = StepCtx { net: &net, time, seed_int: 23, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_yel.sense(&net, &[], &[], &walkers, &[]);
        fleet_yel.act(&ctx, FIXED_STEP_S, &mut rng_yel, step);
        fleet_yel.settle_claims(&net);
    }
    assert_eq!(fleet_yel.cars[0].lane, eb_out, "vehicle past braking distance on yellow must commit and clear");
}

#[test]
fn priority_car_emergency_brakes_and_nearby_node_claims_prevent_overlap() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let mk_lane = |key: &str, pts: Vec<P2>| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed: 12.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };

    // Part A: Priority car (`id = 1`) must NOT ignore a yielding car (`id = 2`) that is
    // already inside its immediate braking distance.
    let mut net = Network::new(timing.clone());
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("east", vec![[-60.0, 0.0], [60.0, 0.0]]),
            mk_lane("north", vec![[0.0, 60.0], [0.0, -60.0]]),
        ],
        ..Default::default()
    });
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(29);
    put(&mut fleet, &net, &mut rng, 0, 48.0, 9.0); // id = 1, priority, 12 m from crossing (brake ~9.6 m)
    put(&mut fleet, &net, &mut rng, 1, 58.0, 0.8); // id = 2, creeping right across the crossing
    let walkers = Grid::new(PERSON_CELL_M);
    fleet.sense(&net, &[], &[], &walkers, &[]);
    assert!(
        fleet.cross_gap[0].is_finite(),
        "priority car must sense yielding car already inside immediate braking distance"
    );
    for step in 1..=480 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 29, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        let p0 = (fleet.x[0], fleet.z[0], fleet.yaw[0], fleet.cars[0].len, fleet.cars[0].wid);
        let p1 = (fleet.x[1], fleet.z[1], fleet.yaw[1], fleet.cars[1].len, fleet.cars[1].wid);
        assert_eq!(geom::obb_penetration(p0, p1), 0.0, "priority emergency braking overlap at {time:.2}s");
    }

    // Part B: Cornering car senses crossing body via `corner_sweep_gap` and brakes cleanly.
    let mut net_c = Network::new(timing.clone());
    net_c.add(NetworkBuild {
        lanes: vec![
            LaneBuild { end_node: [0.0, 0.0], ..mk_lane("in", vec![[2.0, 60.0], [2.0, 0.0]]) },
            LaneBuild { start_node: [0.0, 0.0], ..mk_lane("out", vec![[0.0, -2.0], [-60.0, -2.0]]) },
            mk_lane("cross", vec![[-3.0, -40.0], [-3.0, 40.0]]),
        ],
        ..Default::default()
    });
    let mut fleet_c = Fleet::default();
    let mut rng_c = Mulberry32::new(30);
    put(&mut fleet_c, &net_c, &mut rng_c, 0, 52.0, 4.0);
    put(&mut fleet_c, &net_c, &mut rng_c, 2, 38.0, 0.0); // parked right across the left-turn sweep at (-3, -2)
    fleet_c.cars[0].next = 0;
    assert!(fleet_c.begin_corner(&net_c, 0, 1, 0.0, 0.0, FIXED_STEP_S));
    fleet_c.write_pose(&net_c, 0);
    fleet_c.sense(&net_c, &[], &[], &walkers, &[]);
    assert!(fleet_c.cross_gap[0].is_finite(), "cornering vehicle must sense obstacle along curved sweep");

    // Part C: `swept_claims_clear` checks spatially nearby (< 20 m) non-adjacent split-junction nodes.
    let mut net_near = Network::new(timing);
    net_near.add(NetworkBuild {
        lanes: vec![
            // Node A at (0, 0)
            mk_lane("a-in", vec![[0.0, 50.0], [0.0, 0.0]]),
            mk_lane("a-out", vec![[0.0, 0.0], [-50.0, 0.0]]),
            // Node B at (-10, 0) — 10 m away (< NEARBY_CLAIM_NODE_M = 20 m), completely disjoint topology
            mk_lane("b-in", vec![[-10.0, -50.0], [-10.0, 0.0]]),
            mk_lane("b-out", vec![[-10.0, 0.0], [40.0, 0.0]]),
        ],
        ..Default::default()
    });
    let a_in = net_near.lane_by_key("a-in").unwrap();
    let b_in = net_near.lane_by_key("b-in").unwrap();
    let node_a = net_near.lanes[a_in as usize].end_node;
    let node_b = net_near.lanes[b_in as usize].end_node;
    assert_ne!(node_a, node_b);
    let move_a = net_near.movement_index(node_a, a_in, 0).unwrap();
    let move_b = net_near.movement_index(node_b, b_in, 0).unwrap();

    let mut fleet_n = Fleet::default();
    let mut rng_n = Mulberry32::new(31);
    put(&mut fleet_n, &net_near, &mut rng_n, a_in, 40.0, 4.0);
    put(&mut fleet_n, &net_near, &mut rng_n, b_in, 40.0, 4.0);
    fleet_n.cars[0].next = 0;
    fleet_n.cars[1].next = 0;
    fleet_n.take_claim(0, node_a, move_a);
    assert!(
        !fleet_n.swept_claims_clear(&net_near, node_b, move_b, 1),
        "spatially nearby (< 20 m) non-adjacent node claim must block conflicting sweep"
    );
}

#[test]
fn blocked_driver_honks_behind_player_and_stays_quiet_at_red_light() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let mk_lane = |key: &str, pts: Vec<P2>, control: ControlKind| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed: 12.0,
        control,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };

    // Part A: Blocked behind stopped player on open single lane -> honks after 2.5-4.5 s
    // (deterministically varied by `car.id`), with short duration (0.35-0.6 s) and 8-15 s cooldown.
    let mut net = Network::new(timing.clone());
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("open", vec![[0.0, 0.0], [160.0, 0.0]], ControlKind::None),
            mk_lane("open-out", vec![[160.0, 0.0], [260.0, 0.0]], ControlKind::None),
        ],
        ..Default::default()
    });
    let walkers = Grid::new(PERSON_CELL_M);
    let mut trigger_times = Vec::new();
    for car_id in [1u32, 2u32] {
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(41);
        put(&mut fleet, &net, &mut rng, 0, 51.8, 0.0);
        fleet.cars[0].id = car_id;
        let player = TrafficObstacle { pos: [59.0, 0.0], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 };
        let mut first_horn_t = None;
        let mut first_horn_dur = None;
        let mut second_horn_t = None;
        let mut was_honking = false;
        for step in 1..=(22 * 60) {
            let time = step as f64 * FIXED_STEP_S;
            let ctx = StepCtx { net: &net, time, seed_int: 41, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
            fleet.sense(&net, &[], &[], &walkers, &[]);
            fleet.sense_obstacle(&net, player);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            let active = fleet.horn_active(0, time);
            if active && !was_honking {
                if first_horn_t.is_none() {
                    first_horn_t = Some(time);
                    first_horn_dur = Some(fleet.cars[0].horn_until - time);
                } else if second_horn_t.is_none() {
                    second_horn_t = Some(time);
                }
            }
            was_honking = active;
        }
        let t1 = first_horn_t.unwrap_or_else(|| {
            panic!(
                "blocked car behind player must honk (id={car_id} lane={} term={} arc={:.2} spd={:.2} ext_gap={:.2} imp={:.2} ready={:.2} horns={})",
                fleet.cars[0].lane,
                net.lanes[fleet.cars[0].lane as usize].terminus,
                fleet.cars[0].arc,
                fleet.cars[0].speed,
                fleet.external_gap[0],
                fleet.cars[0].impatience_timer,
                fleet.cars[0].horn_ready_at,
                fleet.stats.hazard_horns,
            )
        });
        let dur = first_horn_dur.unwrap();
        assert!((2.5..=4.7).contains(&t1), "impatience honk time {t1:.2}s must be within 2.5-4.5s");
        assert!((0.35..=0.61).contains(&dur), "impatience horn duration {dur:.2}s must be 0.35-0.6s");
        if let Some(t2) = second_horn_t {
            let gap = t2 - t1;
            assert!(gap >= 8.0 - 1e-6, "cooldown between impatience honks ({gap:.2}s) must be >= 8 s");
        }
        trigger_times.push(t1);
    }
    assert!(
        (trigger_times[0] - trigger_times[1]).abs() > 0.05,
        "different car IDs should honk at deterministically varied delays: {trigger_times:?}"
    );

    // Part B: Quiet at RED light AND quiet when held by a legal pedestrian.
    let mut net_sig = Network::new(timing);
    net_sig.add(NetworkBuild {
        lanes: vec![
            mk_lane(
                "sig-in",
                vec![[0.0, 0.0], [100.0, 0.0]],
                ControlKind::Signal { junction: 0, axis: 0, stop_offset_m: 10.0, bar_depth_m: 0.5, drawn: true, turn_on_red: false },
            ),
            mk_lane("sig-out", vec![[100.0, 0.0], [180.0, 0.0]], ControlKind::None),
        ],
        junctions: vec![crate::signals::JunctionInput {
            signal_ids: vec!["s0".into()],
            centre: [100.0, 0.0],
            phase_offset: 0.0,
            orphan: false,
            axes: vec![
                crate::signals::AxisInput {
                    bearing: std::f64::consts::FRAC_PI_2,
                    members: vec![crate::signals::MemberInput {
                        lane: 0,
                        highway: "secondary".into(),
                        posted_mps: 11.176,
                        recorded_mps: None,
                        stop_offset_m: 10.0,
                        carriageway_half_m: Some(3.6),
                    }],
                },
                crate::signals::AxisInput {
                    bearing: 0.0,
                    members: vec![crate::signals::MemberInput {
                        lane: 1,
                        highway: "secondary".into(),
                        posted_mps: 11.176,
                        recorded_mps: None,
                        stop_offset_m: 10.0,
                        carriageway_half_m: Some(3.6),
                    }],
                },
            ],
            crossing_m: vec![0.0, 0.0],
            tile: None,
        }],
        ..Default::default()
    });
    let red_t = (0..1200)
        .map(|k| k as f64 * 0.25)
        .find(|&t| net_sig.junctions[0].aspect_at(0, t) == RED)
        .unwrap();
    let mut fleet_red = Fleet::default();
    let mut rng_red = Mulberry32::new(42);
    put(&mut fleet_red, &net_sig, &mut rng_red, 0, 80.0, 0.0);
    let blocker_red = TrafficObstacle { pos: [88.0, 0.0], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 };
    for step in 1..=(8 * 60) {
        let ctx = StepCtx { net: &net_sig, time: red_t, seed_int: 42, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_red.sense(&net_sig, &[], &[], &walkers, &[]);
        fleet_red.sense_obstacle(&net_sig, blocker_red);
        fleet_red.act(&ctx, FIXED_STEP_S, &mut rng_red, step);
    }
    assert_eq!(fleet_red.stats.hazard_horns, 0, "car stopped at red light must NOT honk");

    // Pedestrian hold (stopped at safe stop margin / occupied crosswalk) stays quiet.
    let mut fleet_ped = Fleet::default();
    let mut rng_ped = Mulberry32::new(43);
    put(&mut fleet_ped, &net, &mut rng_ped, 0, 50.0, 0.0);
    let ped = TrafficObstacle { pos: [54.8, 0.0], yaw: 0.0, length: 0.6, width: 0.5, level: 0 };
    let crosswalk = [Band { a: [55.0, -4.0], b: [55.0, 4.0] }];
    for step in 1..=(8 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 43, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_ped.sense(&net, &[], &[], &walkers, &crosswalk);
        fleet_ped.sense_person(&net, ped);
        fleet_ped.act(&ctx, FIXED_STEP_S, &mut rng_ped, step);
    }
    assert_eq!(fleet_ped.stats.hazard_horns, 0, "car yielding to a pedestrian must NOT honk");

    // Part C: Sudden hard braking (`decel > 3.5 m/s^2`) for a cut-off external vehicle triggers a brief warning horn.
    let mut fleet_cut = Fleet::default();
    let mut rng_cut = Mulberry32::new(44);
    put(&mut fleet_cut, &net, &mut rng_cut, 0, 40.0, 11.0);
    // Inject a cutting-in obstacle 9.5 m ahead (strictly inside braking distance, forcing hard braking).
    let cutoff = TrafficObstacle { pos: [50.0, 0.0], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 };
    let mut honked_on_cutoff = false;
    for step in 1..=10 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 44, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_cut.sense(&net, &[], &[], &walkers, &[]);
        fleet_cut.sense_obstacle(&net, cutoff);
        fleet_cut.act(&ctx, FIXED_STEP_S, &mut rng_cut, step);
        if fleet_cut.horn_active(0, time) {
            honked_on_cutoff = true;
            break;
        }
    }
    assert!(honked_on_cutoff, "sudden hard braking for a cut-off must trigger a warning horn");
}

#[test]
fn multi_lane_and_single_lane_stopped_obstacle_bypass() {
    let walkers = Grid::new(PERSON_CELL_M);

    // Part A: Multi-lane same-direction road (`paint = false`, so NO `lane.passing` link!) —
    // stopped car (`speed = 0`) behind stopped player on right lane (0) signals LEFT and switches to lane 1.
    let net_multi = road(false);
    let mut fleet_left = Fleet::default();
    let mut rng = Mulberry32::new(51);
    put(&mut fleet_left, &net_multi, &mut rng, 0, 60.0, 0.0);
    let obs_right = TrafficObstacle { pos: [69.0, 2.0], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 };
    let mut saw_left_signal = false;
    for step in 1..=(18 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net_multi, time, seed_int: 51, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_left.sense(&net_multi, &[], &[], &walkers, &[]);
        fleet_left.sense_obstacle(&net_multi, obs_right);
        fleet_left.act(&ctx, FIXED_STEP_S, &mut rng, step);
        if fleet_left.cars[0].turn_side > 0 {
            saw_left_signal = true;
        }
        let pen = geom::obb_penetration(
            (fleet_left.x[0], fleet_left.z[0], fleet_left.yaw[0], fleet_left.cars[0].len, fleet_left.cars[0].wid),
            (obs_right.pos[0], obs_right.pos[1], obs_right.yaw, obs_right.length, obs_right.width),
        );
        assert_eq!(pen, 0.0, "left-lane bypass must not touch stopped obstacle at {time:.2}s");
    }
    assert!(saw_left_signal, "car bypassing to left adjacent lane must signal left");
    assert_eq!(fleet_left.cars[0].lane, 1, "car must switch onto left adjacent same-direction lane");
    assert!(fleet_left.x[0] > obs_right.pos[0] + 15.0, "car must drive cleanly past obstacle");

    // Part B: Bypass to RIGHT adjacent same-direction lane from lane 1 -> lane 0,
    // AND verify an external obstacle occupying lane 0 blocks the bypass safely.
    let mut fleet_right = Fleet::default();
    let mut rng2 = Mulberry32::new(52);
    put(&mut fleet_right, &net_multi, &mut rng2, 1, 60.0, 0.0);
    let obs_left = TrafficObstacle { pos: [69.0, -2.0], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 };
    let mut saw_right_signal = false;
    for step in 1..=(18 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net_multi, time, seed_int: 52, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_right.sense(&net_multi, &[], &[], &walkers, &[]);
        fleet_right.sense_obstacle(&net_multi, obs_left);
        fleet_right.act(&ctx, FIXED_STEP_S, &mut rng2, step);
        if fleet_right.cars[0].turn_side < 0 {
            saw_right_signal = true;
        }
        let pen = geom::obb_penetration(
            (fleet_right.x[0], fleet_right.z[0], fleet_right.yaw[0], fleet_right.cars[0].len, fleet_right.cars[0].wid),
            (obs_left.pos[0], obs_left.pos[1], obs_left.yaw, obs_left.length, obs_left.width),
        );
        assert_eq!(pen, 0.0, "right-lane bypass must not touch stopped obstacle at {time:.2}s");
    }
    assert!(saw_right_signal, "car bypassing to right adjacent lane must signal right");
    assert_eq!(fleet_right.cars[0].lane, 0, "car must switch onto right adjacent same-direction lane");
    assert!(fleet_right.x[0] > obs_left.pos[0] + 15.0, "car must drive past obstacle on right lane");

    // Both lanes blocked by external obstacles -> must NOT switch into the occupied target lane!
    let mut fleet_both_blocked = Fleet::default();
    let mut rng_blk = Mulberry32::new(53);
    put(&mut fleet_both_blocked, &net_multi, &mut rng_blk, 0, 60.0, 0.0);
    let obs_adj = TrafficObstacle { pos: [65.0, -2.0], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 };
    for step in 1..=(8 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net_multi, time, seed_int: 53, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_both_blocked.sense(&net_multi, &[], &[], &walkers, &[]);
        fleet_both_blocked.sense_obstacle(&net_multi, obs_right);
        fleet_both_blocked.sense_obstacle(&net_multi, obs_adj);
        fleet_both_blocked.act(&ctx, FIXED_STEP_S, &mut rng_blk, step);
        for obs in [obs_right, obs_adj] {
            let pen = geom::obb_penetration(
                (fleet_both_blocked.x[0], fleet_both_blocked.z[0], fleet_both_blocked.yaw[0], fleet_both_blocked.cars[0].len, fleet_both_blocked.cars[0].wid),
                (obs.pos[0], obs.pos[1], obs.yaw, obs.length, obs.width),
            );
            assert_eq!(pen, 0.0, "car must not collide when adjacent lane also holds an external obstacle");
        }
    }
    assert_eq!(fleet_both_blocked.cars[0].lane, 0, "car must hold in lane 0 while lane 1 is occupied by external obstacle");

    // Part C: Single-lane 2-way road fallback — lateral ease-around within carriageway bounds
    // when oncoming sightline is clear, smoothly recentering once past; holds when oncoming traffic is near.
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net_two_way = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let mk_lane = |key: &str, seg: &str, pts: Vec<P2>| LaneBuild {
        key: key.into(),
        segment: seg.into(),
        street: "Two-way street".into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    net_two_way.add(NetworkBuild {
        lanes: vec![
            mk_lane("eb", "street", vec![[0.0, 1.8], [220.0, 1.8]]),
            mk_lane("wb", "street", vec![[220.0, -1.8], [0.0, -1.8]]),
            mk_lane("eb-out", "out", vec![[220.0, 1.8], [320.0, 1.8]]),
            mk_lane("wb-out", "out-w", vec![[0.0, -1.8], [-100.0, -1.8]]),
        ],
        ..Default::default()
    });
    let eb = net_two_way.lane_by_key("eb").unwrap();
    let wb = net_two_way.lane_by_key("wb").unwrap();
    let obs_eb = TrafficObstacle { pos: [70.0, 1.8], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 };

    // C1: Clear oncoming sightline -> eases laterally, passes with zero overlap, and recenters.
    let mut fleet_lat = Fleet::default();
    let mut rng_lat = Mulberry32::new(54);
    put(&mut fleet_lat, &net_two_way, &mut rng_lat, eb, 60.0, 0.0);
    let mut max_lat = 0.0_f64;
    for step in 1..=(24 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net_two_way, time, seed_int: 54, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_lat.sense(&net_two_way, &[], &[], &walkers, &[]);
        fleet_lat.sense_obstacle(&net_two_way, obs_eb);
        fleet_lat.act(&ctx, FIXED_STEP_S, &mut rng_lat, step);
        max_lat = max_lat.max(fleet_lat.cars[0].lateral_offset.abs());
        // Must stay strictly inside the two-lane paved carriageway (-3.6..+3.6 in z).
        assert!(
            fleet_lat.z[0].abs() + fleet_lat.cars[0].wid * 0.5 <= 3.6 + 1e-3,
            "single-lane bypass must stay inside carriageway asphalt: z={:.2}",
            fleet_lat.z[0]
        );
        let pen = geom::obb_penetration(
            (fleet_lat.x[0], fleet_lat.z[0], fleet_lat.yaw[0], fleet_lat.cars[0].len, fleet_lat.cars[0].wid),
            (obs_eb.pos[0], obs_eb.pos[1], obs_eb.yaw, obs_eb.length, obs_eb.width),
        );
        assert_eq!(pen, 0.0, "single-lane lateral bypass touched obstacle at {time:.2}s");
    }
    assert!(max_lat > 1.5, "car must ease laterally around obstacle on single-lane road (max_lat={max_lat:.2})");
    assert!(fleet_lat.x[0] > obs_eb.pos[0] + 15.0, "car must clear past the obstacle");
    assert!(
        fleet_lat.cars[0].lateral_offset.abs() < 0.05,
        "car must recenter smoothly after passing obstacle (lat={:.2})",
        fleet_lat.cars[0].lateral_offset
    );

    // C2: Oncoming car within sightline -> holds until oncoming passes, zero overlap.
    let mut fleet_onc = Fleet::default();
    let mut rng_onc = Mulberry32::new(55);
    put(&mut fleet_onc, &net_two_way, &mut rng_onc, eb, 60.0, 0.0);
    // Oncoming car starts 30 m ahead on wb (`x = 90`, arc = 220 - 90 = 130) moving west at 6 m/s.
    put(&mut fleet_onc, &net_two_way, &mut rng_onc, wb, 130.0, 6.0);
    for step in 1..=(6 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net_two_way, time, seed_int: 55, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_onc.sense(&net_two_way, &[], &[], &walkers, &[]);
        fleet_onc.sense_obstacle(&net_two_way, obs_eb);
        fleet_onc.act(&ctx, FIXED_STEP_S, &mut rng_onc, step);
        // While oncoming car is still approaching (`x > 55`), bypasser must NOT pull into oncoming lane.
        if fleet_onc.x[1] > fleet_onc.x[0] - 2.0 {
            assert!(
                fleet_onc.cars[0].lateral_offset.abs() < 0.05,
                "car must hold for oncoming traffic at {time:.2}s (lat={:.2}, onc_x={:.1})",
                fleet_onc.cars[0].lateral_offset,
                fleet_onc.x[1]
            );
        }
        let p0 = (fleet_onc.x[0], fleet_onc.z[0], fleet_onc.yaw[0], fleet_onc.cars[0].len, fleet_onc.cars[0].wid);
        let p1 = (fleet_onc.x[1], fleet_onc.z[1], fleet_onc.yaw[1], fleet_onc.cars[1].len, fleet_onc.cars[1].wid);
        assert_eq!(geom::obb_penetration(p0, p1), 0.0, "no overlap with oncoming car at {time:.2}s");
    }
}

#[test]
fn async_sim_set_traffic_observations_streams_live_obstacles() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let mut net = Network::new(timing);
    net.add(NetworkBuild {
        lanes: vec![LaneBuild {
            key: "single".into(),
            segment: "single".into(),
            street: "Single".into(),
            highway: "secondary".into(),
            role: geom::LaneRole::Through,
            painted_through_mapped: false,
            width: 3.6,
            start_node: [0.0, 0.0],
            end_node: [200.0, 0.0],
            points: vec![[0.0, 0.0], [200.0, 0.0]],
            max_speed: 10.0,
            control: ControlKind::None,
            outgoing: None,
            legal: None,
            tile: None,
            level: 0,
        }],
        ..Default::default()
    });
    let mut cfg = crate::RegionConfig::game_default(61);
    cfg.vehicle_pool = 0;
    cfg.people = crate::People::None;
    cfg.local_life = false;
    let focus = crate::Focus { x: 60.0, z: 0.0, yaw: 0.0 };
    let mut region = crate::Region::new(&net, 0, cfg, focus);
    let mut rng = Mulberry32::new(61);
    put(&mut region.fleet, &net, &mut rng, 0, 40.0, 9.0);
    let car_id = region.fleet.cars[0].id;
    let mut world = crate::World::new(net);
    world.regions.push(region);
    let mut sim = crate::AsyncSim::start(world);

    // Stream a physical chassis directly ahead at x = 62 m via `set_traffic_observations`.
    let obs = TrafficObservation {
        obstacle: TrafficObstacle { pos: [62.0, 0.0], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 },
        fleet_id: None,
        surface_y: 0.0,
    };
    sim.set_traffic_observations(vec![obs]);

    let mut stopped_before_obs = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    for _ in 0..300 {
        sim.post(FIXED_STEP_S, &[(0, focus)]);
        std::thread::sleep(std::time::Duration::from_millis(2));
        let frame = sim.latest();
        if let Some(v) = frame.regions[0].vehicles.iter().find(|v| v.id == car_id) {
            assert!(v.pos[0] < 62.0 - 4.0, "sim car must stop clear of streamed TrafficObservation (x={:.2})", v.pos[0]);
            if v.speed <= 0.1 && v.pos[0] > 48.0 {
                stopped_before_obs = true;
                break;
            }
        }
        assert!(std::time::Instant::now() < deadline, "timed out waiting for sim car to brake");
    }
    assert!(stopped_before_obs, "sim car must brake to a stop behind streamed TrafficObservation");

    // Clear observations and confirm the sim car accelerates past x = 62 m cleanly.
    sim.set_traffic_observations(vec![]);
    let mut resumed_past = false;
    for _ in 0..400 {
        sim.post(FIXED_STEP_S, &[(0, focus)]);
        std::thread::sleep(std::time::Duration::from_millis(2));
        let frame = sim.latest();
        if let Some(v) = frame.regions[0].vehicles.iter().find(|v| v.id == car_id) {
            if v.pos[0] > 70.0 && v.speed > 2.0 {
                resumed_past = true;
                break;
            }
        }
        assert!(std::time::Instant::now() < deadline, "timed out waiting for sim car to resume");
    }
    assert!(resumed_past, "sim car must resume driving once traffic observations are cleared");
}

#[test]
fn stopped_car_between_bar_and_larger_geometric_hold_stays_stopped_on_red() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let stop_offset = 4.0;
    let bar_depth = 0.6;
    let mut net = Network::new(timing);
    let mk_lane = |key: &str, pts: Vec<P2>, start_node: P2, end_node: P2, control: ControlKind| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node,
        end_node,
        points: pts,
        max_speed: 12.0,
        control,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    let mk_member = |lane: u32| crate::signals::MemberInput {
        lane,
        highway: "secondary".into(),
        posted_mps: 11.176,
        recorded_mps: None,
        stop_offset_m: stop_offset,
        carriageway_half_m: Some(7.2),
    };
    // Wide 3-lane cross street + left-turn setback ensures `geometric_hold` / `entry_setback` > `bar_hold`.
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane(
                "eb-in",
                vec![[-100.0, 2.0], [0.0, 2.0]],
                [-100.0, 0.0],
                [0.0, 0.0],
                ControlKind::Signal { junction: 0, axis: 0, stop_offset_m: stop_offset, bar_depth_m: bar_depth, drawn: true, turn_on_red: false },
            ),
            mk_lane("eb-out", vec![[0.0, 2.0], [80.0, 2.0]], [0.0, 0.0], [80.0, 0.0], ControlKind::None),
            mk_lane("nb-out", vec![[2.0, 0.0], [2.0, -80.0]], [0.0, 0.0], [0.0, -80.0], ControlKind::None),
            mk_lane(
                "sb-cross-1",
                vec![[-5.4, -80.0], [-5.4, 0.0]],
                [0.0, -80.0],
                [0.0, 0.0],
                ControlKind::Signal { junction: 0, axis: 1, stop_offset_m: 12.0, bar_depth_m: 0.6, drawn: true, turn_on_red: false },
            ),
            mk_lane("sb-cross-out", vec![[-5.4, 0.0], [-5.4, 80.0]], [0.0, 0.0], [0.0, 80.0], ControlKind::None),
            mk_lane(
                "sb-cross-2",
                vec![[-9.0, -80.0], [-9.0, 0.0]],
                [0.0, -80.0],
                [0.0, 0.0],
                ControlKind::Signal { junction: 0, axis: 1, stop_offset_m: 12.0, bar_depth_m: 0.6, drawn: true, turn_on_red: false },
            ),
            mk_lane("sb-cross-2-out", vec![[-9.0, 0.0], [-9.0, 80.0]], [0.0, 0.0], [0.0, 80.0], ControlKind::None),
        ],
        junctions: vec![crate::signals::JunctionInput {
            signal_ids: vec!["s0".into()],
            centre: [0.0, 0.0],
            phase_offset: 0.0,
            orphan: false,
            axes: vec![
                crate::signals::AxisInput { bearing: std::f64::consts::FRAC_PI_2, members: vec![mk_member(0)] },
                crate::signals::AxisInput { bearing: 0.0, members: vec![mk_member(3), mk_member(5)] },
            ],
            crossing_m: vec![0.0, 0.0],
            tile: None,
        }],
        ..Default::default()
    });
    let eb_in = net.lane_by_key("eb-in").unwrap();
    let nb_out = net.lane_by_key("nb-out").unwrap();
    let lane = &net.lanes[eb_in as usize];
    let left_ix = lane.links.iter().position(|l| l.to == nb_out).unwrap();
    let nose = presented(0).0 * 0.5;
    let bar_hold = stop_offset + bar_depth * 0.5 + nose;
    let geom_hold = lane.hold_for(0);
    let setback = lane.links[left_ix].plan.as_ref().map_or(0.0, |p| p.entry_setback);
    let outer_hold = geom_hold.max(setback);
    assert!(
        outer_hold > bar_hold + 1.0,
        "fixture must have geometric_hold/entry_setback ({outer_hold:.2}) > bar_hold ({bar_hold:.2})"
    );
    let red_t = (0..1200)
        .map(|k| k as f64 * 0.25)
        .find(|&t| net.junctions[0].aspect_at(0, t) == RED)
        .unwrap();

    // Place stationary unclaiming car strictly behind `bar_hold` yet downstream of `outer_hold`.
    let start_rem = (bar_hold + outer_hold) * 0.5;
    let start_arc = lane.length - start_rem;
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(71);
    put(&mut fleet, &net, &mut rng, eb_in, start_arc, 0.0);
    fleet.cars[0].next = left_ix as u16;
    let walkers = Grid::new(PERSON_CELL_M);
    for step in 1..=240 {
        let ctx = StepCtx { net: &net, time: red_t, seed_int: 71, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
        assert_eq!(fleet.cars[0].lane, eb_in, "stopped car behind red bar must not enter on step {step}");
        assert_eq!(fleet.cars[0].claim_node, NONE, "stopped car behind red bar must not claim on RED");
        assert!(fleet.cars[0].speed <= STALL_SPEED_MS, "stopped car behind red bar must stay stopped on RED");
        assert!((fleet.cars[0].arc - start_arc).abs() < 1e-6, "stopped car behind red bar must not creep forward");
    }
    assert_eq!(fleet.stats.red_entries, 0);
    assert_eq!(fleet.stats.committed_on_red, 0);
}

#[test]
fn stopped_cornering_car_clears_over_stopped_non_cornering_car_without_deadlock() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let mk_lane = |key: &str, pts: Vec<P2>, start_node: P2, end_node: P2| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node,
        end_node,
        points: pts,
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("south-in", vec![[2.0, 60.0], [2.0, 0.0]], [0.0, 60.0], [0.0, 0.0]),
            mk_lane("west-out", vec![[0.0, -2.0], [-60.0, -2.0]], [0.0, 0.0], [-60.0, 0.0]),
            mk_lane("west-in", vec![[-60.0, 2.0], [0.0, 2.0]], [-60.0, 0.0], [0.0, 0.0]),
            mk_lane("east-out", vec![[0.0, 2.0], [60.0, 2.0]], [0.0, 0.0], [60.0, 0.0]),
        ],
        ..Default::default()
    });
    let south_in = net.lane_by_key("south-in").unwrap();
    let west_out = net.lane_by_key("west-out").unwrap();
    let west_in = net.lane_by_key("west-in").unwrap();
    let east_out = net.lane_by_key("east-out").unwrap();
    let turn_ix = net.lanes[south_in as usize].links.iter().position(|l| l.to == west_out).unwrap();
    let cross_ix = net.lanes[west_in as usize].links.iter().position(|l| l.to == east_out).unwrap();

    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(72);
    // Car 0 (`id = 1`, lower ID!) is non-cornering, stopped right before the box.
    put(&mut fleet, &net, &mut rng, west_in, 54.0, 0.0);
    fleet.cars[0].id = 1;
    fleet.cars[0].next = cross_ix as u16;
    // Car 1 (`id = 2`, higher ID, claim expired / NONE!) is stopped mid-corner inside the box.
    put(&mut fleet, &net, &mut rng, south_in, 54.0, 0.0);
    fleet.cars[1].id = 2;
    fleet.cars[1].next = turn_ix as u16;
    assert!(fleet.begin_corner(&net, 1, west_out, 0.0, 0.0, FIXED_STEP_S));
    fleet.cars[1].speed = 0.0;
    fleet.cars[1].claim_node = NONE;
    fleet.write_pose(&net, 0);
    fleet.write_pose(&net, 1);

    // Cornering Car 1 (`id = 2`, no claim) must have priority over non-cornering Car 0 (`id = 1`).
    assert!(yields_to(&fleet.cars[0], &fleet.cars[1]), "non-cornering car must yield to cornering car");
    assert!(!yields_to(&fleet.cars[1], &fleet.cars[0]), "cornering car must not yield back to stopped non-cornering car");
    // Even if Car 0 holds a claim while Car 1's claim expired mid-corner, priority stays antisymmetric.
    fleet.cars[0].claim_node = net.lanes[west_in as usize].end_node;
    assert!(yields_to(&fleet.cars[0], &fleet.cars[1]));
    assert!(!yields_to(&fleet.cars[1], &fleet.cars[0]));
    fleet.cars[0].claim_node = NONE;

    let walkers = Grid::new(PERSON_CELL_M);
    fleet.sense(&net, &[], &[], &walkers, &[]);
    assert!(fleet.cross_gap[0].is_finite(), "non-cornering car holds for cornering car obstructing the box");
    assert!(!fleet.cross_gap[1].is_finite(), "cornering car must not mutually yield to stopped non-cornering car");

    for step in 1..=600 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 72, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        fleet.settle_claims(&net);
    }
    assert_eq!(fleet.cars[1].lane, west_out, "cornering car must clear onto its exit");
    assert!(!fleet.cars[1].cornering(), "cornering car must complete its turn");
    assert_eq!(fleet.cars[0].lane, east_out, "non-cornering car must proceed after cornering car clears");
}

#[test]
fn single_lane_lateral_bypass_does_not_cross_raised_median() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let mk_lane = |key: &str, seg: &str, pts: Vec<P2>| LaneBuild {
        key: key.into(),
        segment: seg.into(),
        street: "Divided Blvd".into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    // Opposite directions on the same segment separated by a 2.4 m raised center median (`z = -1.2..+1.2`).
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("eb", "boulevard", vec![[0.0, 3.0], [220.0, 3.0]]),
            mk_lane("wb", "boulevard", vec![[220.0, -3.0], [0.0, -3.0]]),
            mk_lane("eb-out", "out-e", vec![[220.0, 3.0], [320.0, 3.0]]),
            mk_lane("wb-out", "out-w", vec![[0.0, -3.0], [-100.0, -3.0]]),
        ],
        ..Default::default()
    });
    let eb = net.lane_by_key("eb").unwrap();
    let mut fleet = Fleet::default();
    let mut rng = Mulberry32::new(73);
    put(&mut fleet, &net, &mut rng, eb, 60.0, 0.0);

    let (bound_left, bound_right) = fleet.carriageway_lateral_bounds(&net, 0);
    assert!(
        bound_left <= 1.8 - fleet.cars[0].wid * 0.5,
        "raised median must cap left lateral bound inside own lane (got {bound_left:.2})"
    );
    assert!(
        bound_right <= 1.8 - fleet.cars[0].wid * 0.5,
        "right lateral bound must stay inside own lane (got {bound_right:.2})"
    );

    let obs = TrafficObstacle { pos: [70.0, 3.0], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 };
    let walkers = Grid::new(PERSON_CELL_M);
    for step in 1..=(12 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 73, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet.sense(&net, &[], &[], &walkers, &[]);
        fleet.sense_obstacle(&net, obs);
        fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
        assert!(
            fleet.cars[0].lateral_offset.abs() < 0.05,
            "car must not initiate lateral bypass over a raised median at {time:.2}s (lat={:.2})",
            fleet.cars[0].lateral_offset
        );
        assert!(
            fleet.z[0] - fleet.cars[0].wid * 0.5 >= 1.2 - 1e-3,
            "car body must never mount the raised median at z <= 1.2 (left edge = {:.2})",
            fleet.z[0] - fleet.cars[0].wid * 0.5
        );
    }
}

#[test]
fn moving_traffic_passes_on_the_right_and_picks_higher_idm_gain() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let mk_lane = |key: &str, segment: &str, start: f64, end: f64, z: f64| LaneBuild {
        key: key.into(),
        segment: segment.into(),
        street: "Three-lane avenue".into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 4.0,
        points: vec![[start, z], [end, z]],
        start_node: [start, 0.0],
        end_node: [end, 0.0],
        max_speed: 12.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    // Three eastbound lanes: left (0, z=-4), middle (1, z=0), right (2, z=+4).
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("left", "mid", 0.0, 240.0, -4.0),
            mk_lane("mid", "mid", 0.0, 240.0, 0.0),
            mk_lane("right", "mid", 0.0, 240.0, 4.0),
            mk_lane("left-out", "out", 240.0, 400.0, -4.0),
            mk_lane("mid-out", "out", 240.0, 400.0, 0.0),
            mk_lane("right-out", "out", 240.0, 400.0, 4.0),
        ],
        passing: vec![
            (1, LanePass { to: 0, span: [15.0, 225.0] }),
            (2, LanePass { to: 1, span: [15.0, 225.0] }),
        ],
        passing_right: vec![
            (0, LanePass { to: 1, span: [15.0, 225.0] }),
            (1, LanePass { to: 2, span: [15.0, 225.0] }),
        ],
        lane_surfaces: vec![
            (0, vec![[0.0, 0.0], [240.0, 0.0]]),
            (1, vec![[0.0, 0.0], [240.0, 0.0]]),
            (2, vec![[0.0, 0.0], [240.0, 0.0]]),
        ],
        following_time_gap_s: Some(3.0),
        ..Default::default()
    });

    // Part A: Middle-lane car sees a slower car on the left lane ahead and an open
    // right lane -> pass_window picks the right lane (higher IDM acceleration gain).
    {
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(31);
        put(&mut fleet, &net, &mut rng, 1, 88.0, 4.0);
        fleet.cars[0].max_speed = 4.0;
        put(&mut fleet, &net, &mut rng, 1, 72.0, 4.0);
        // Slower car in left lane (0) far enough ahead to permit entry, but lowering IDM gain vs open right lane (2).
        put(&mut fleet, &net, &mut rng, 0, 122.0, 6.0);
        fleet.cars[2].max_speed = 6.0;
        let walkers = Grid::new(PERSON_CELL_M);
        fleet.sense(&net, &[], &[], &walkers, &[]);
        let (target, _, _) = fleet.pass_window(&net, 1).expect("right pass window must open");
        assert_eq!(target, 2, "must pick open right lane with higher IDM acceleration gain over slower left lane");
    }

    // Part B: Leftmost lane (no `passing`, only `passing_right`) overtakes a slow moving
    // leader on the right with right blinker (`turn_side == -1`) and zero overlap.
    {
        let mut fleet = Fleet::default();
        let mut rng = Mulberry32::new(19);
        put(&mut fleet, &net, &mut rng, 0, 88.0, 4.0);
        fleet.cars[0].max_speed = 4.0;
        put(&mut fleet, &net, &mut rng, 0, 72.0, 4.0);
        let walkers = Grid::new(PERSON_CELL_M);
        let mut signalled_right = false;
        let mut transit = false;
        let mut overtook = false;
        for step in 1..721 {
            let time = step as f64 * FIXED_STEP_S;
            let ctx = StepCtx { net: &net, time, seed_int: 1, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
            fleet.sense(&net, &[], &[], &walkers, &[]);
            fleet.act(&ctx, FIXED_STEP_S, &mut rng, step);
            signalled_right |= fleet.cars[1].turn_side == -1 && fleet.cars[1].lane == 0;
            transit |= fleet.cars[1].passing();
            overtook |= fleet.cars[1].lane == 1 && !fleet.cars[1].passing() && fleet.x[1] > fleet.x[0] + fleet.cars[0].len;
            let pose = |i: usize| (fleet.x[i], fleet.z[i], fleet.yaw[i], fleet.cars[i].len, fleet.cars[i].wid);
            assert_eq!(geom::obb_penetration(pose(0), pose(1)), 0.0, "right pass overlap at {time:.2} s");
        }
        assert!(signalled_right && transit && overtook, "signal={signalled_right}, transit={transit}, overtook={overtook}");
        assert_eq!(fleet.stats.passes_started, 1);
    }
}

#[test]
fn slow_priority_car_holds_for_obstructing_car_and_overlap_escape_never_deepens() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let timing = SignalTiming::from_standards(&standards).unwrap();
    let mk_lane = |key: &str, pts: Vec<P2>| LaneBuild {
        key: key.into(),
        segment: key.into(),
        street: key.into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    let walkers = Grid::new(PERSON_CELL_M);

    // Part A: Head-on opposing lanes within `MIN_BUMPER_GAP` where both cars are slow/stopped.
    // Priority car (`id = 1`) must NOT drop stationary car (`id = 2`) and drive into its nose.
    let mut net_headon = Network::new(timing.clone());
    net_headon.add(NetworkBuild {
        lanes: vec![
            mk_lane("east", vec![[-60.0, 0.0], [60.0, 0.0]]),
            mk_lane("west", vec![[60.0, 0.0], [-60.0, 0.0]]),
        ],
        ..Default::default()
    });
    let mut fleet_a = Fleet::default();
    let mut rng_a = Mulberry32::new(81);
    // Centers 6.4 m apart with `len = 5.89 m` -> bumper gap = 0.51 m < MIN_BUMPER_GAP.
    put(&mut fleet_a, &net_headon, &mut rng_a, 0, 56.8, 0.0); // id = 1, x = -3.2
    put(&mut fleet_a, &net_headon, &mut rng_a, 1, 56.8, 0.0); // id = 2, x = +3.2
    fleet_a.sense(&net_headon, &[], &[], &walkers, &[]);
    assert!(fleet_a.cross_gap[0].is_finite(), "priority car must keep cross_gap for obstructing car within MIN_BUMPER_GAP");
    assert!(fleet_a.cross_gap[1].is_finite(), "yielding car must keep cross_gap");
    for step in 1..=300 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net_headon, time, seed_int: 81, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_a.sense(&net_headon, &[], &[], &walkers, &[]);
        fleet_a.act(&ctx, FIXED_STEP_S, &mut rng_a, step);
        let p0 = (fleet_a.x[0], fleet_a.z[0], fleet_a.yaw[0], fleet_a.cars[0].len, fleet_a.cars[0].wid);
        let p1 = (fleet_a.x[1], fleet_a.z[1], fleet_a.yaw[1], fleet_a.cars[1].len, fleet_a.cars[1].wid);
        assert_eq!(geom::obb_penetration(p0, p1), 0.0, "head-on stopped priority car overlapped at {time:.2}s");
    }

    // Part B: Nose-into-side grazing overlap where priority car (`id = 1`, heading +x) has its
    // nose 0.08 m into Car 1's side (`id = 2`, heading -z). Moving Car 0 forward would deepen
    // penetration, so Car 0 must hold while Car 1 escapes cleanly without increasing overlap.
    let mut net_cross = Network::new(timing);
    net_cross.add(NetworkBuild {
        lanes: vec![
            mk_lane("east", vec![[-60.0, 0.0], [60.0, 0.0]]),
            mk_lane("south", vec![[0.0, 60.0], [0.0, -60.0]]),
        ],
        ..Default::default()
    });
    let mut fleet_b = Fleet::default();
    let mut rng_b = Mulberry32::new(82);
    // Car 0 half_len = 2.945, Car 1 half_wid = 1.015 -> sum = 3.96. At x = -3.88, pen = 0.08 m.
    put(&mut fleet_b, &net_cross, &mut rng_b, 0, 56.12, 0.0); // id = 1, x = -3.88, z = 0.0
    put(&mut fleet_b, &net_cross, &mut rng_b, 1, 60.5, 0.0);  // id = 2, x = 0.0, z = -0.5 (past center)
    let pen_init = geom::obb_penetration(
        (fleet_b.x[0], fleet_b.z[0], fleet_b.yaw[0], fleet_b.cars[0].len, fleet_b.cars[0].wid),
        (fleet_b.x[1], fleet_b.z[1], fleet_b.yaw[1], fleet_b.cars[1].len, fleet_b.cars[1].wid),
    );
    assert!(pen_init > 0.05 && pen_init < 0.12, "expected ~0.08 m grazing overlap, got {pen_init:.3}");

    fleet_b.sense(&net_cross, &[], &[], &walkers, &[]);
    assert!(!fleet_b.overlap_escape[0], "priority car whose forward move deepens overlap must NOT escape");
    assert_eq!(fleet_b.cross_gap[0], 0.0, "priority car must hold while non-deepening car separates");
    assert!(fleet_b.overlap_escape[1], "car whose forward move clears without deepening must escape");

    let mut max_pen = pen_init;
    let mut separated = false;
    for step in 1..=480 {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net_cross, time, seed_int: 82, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_b.sense(&net_cross, &[], &[], &walkers, &[]);
        fleet_b.act(&ctx, FIXED_STEP_S, &mut rng_b, step);
        let pen = geom::obb_penetration(
            (fleet_b.x[0], fleet_b.z[0], fleet_b.yaw[0], fleet_b.cars[0].len, fleet_b.cars[0].wid),
            (fleet_b.x[1], fleet_b.z[1], fleet_b.yaw[1], fleet_b.cars[1].len, fleet_b.cars[1].wid),
        );
        max_pen = max_pen.max(pen);
        if pen == 0.0 {
            separated = true;
            break;
        }
    }
    assert!(separated, "overlapping pair must separate cleanly");
    assert!(max_pen <= pen_init + 1e-3, "overlap escape must not drive deeper into other car (max {max_pen:.3} > init {pen_init:.3})");
}

#[test]
fn generic_queued_leader_stays_in_lane_and_stalled_mode2_bypass_aborts_and_recenters() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let standards = Standards::load(&paths).unwrap();
    let mut net = Network::new(SignalTiming::from_standards(&standards).unwrap());
    let mk_lane = |key: &str, seg: &str, pts: Vec<P2>| LaneBuild {
        key: key.into(),
        segment: seg.into(),
        street: "Two-way street".into(),
        highway: "secondary".into(),
        role: geom::LaneRole::Through,
        painted_through_mapped: false,
        width: 3.6,
        start_node: pts[0],
        end_node: *pts.last().unwrap(),
        points: pts,
        max_speed: 10.0,
        control: ControlKind::None,
        outgoing: None,
        legal: None,
        tile: None,
        level: 0,
    };
    net.add(NetworkBuild {
        lanes: vec![
            mk_lane("eb", "street", vec![[0.0, 1.8], [220.0, 1.8]]),
            mk_lane("wb", "street", vec![[220.0, -1.8], [0.0, -1.8]]),
            mk_lane("eb-out", "out-e", vec![[220.0, 1.8], [320.0, 1.8]]),
            mk_lane("wb-out", "out-w", vec![[0.0, -1.8], [-100.0, -1.8]]),
        ],
        ..Default::default()
    });
    let eb = net.lane_by_key("eb").unwrap();
    let walkers = Grid::new(PERSON_CELL_M);

    // Part A: Generic stopped non-hazard, non-parked leader (even with high `gridlock_stall`)
    // must NOT trigger Mode 2 opposing-lane bypass.
    let mut fleet_q = Fleet::default();
    let mut rng_q = Mulberry32::new(83);
    put(&mut fleet_q, &net, &mut rng_q, eb, 70.0, 0.0); // leader
    put(&mut fleet_q, &net, &mut rng_q, eb, 61.5, 0.0); // follower
    for step in 1..=(8 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        fleet_q.cars[0].speed = 0.0;
        fleet_q.cars[0].arc = 70.0;
        fleet_q.cars[0].gridlock_stall = 10.0;
        fleet_q.write_pose(&net, 0);
        let ctx = StepCtx { net: &net, time, seed_int: 83, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_q.sense(&net, &[], &[], &walkers, &[]);
        fleet_q.act(&ctx, FIXED_STEP_S, &mut rng_q, step);
        assert!(
            fleet_q.cars[1].lateral_offset.abs() < 0.05,
            "generic non-hazard stopped queue must not trigger lateral bypass at {time:.2}s (lat={:.2})",
            fleet_q.cars[1].lateral_offset
        );
    }

    // Part B: Genuine external obstacle triggers Mode 2 lateral bypass; if a second obstacle
    // then stalls the shifted car before `bypass_end_arc`, the stall-abort timer recenters it.
    let mut fleet_abort = Fleet::default();
    let mut rng_abort = Mulberry32::new(84);
    put(&mut fleet_abort, &net, &mut rng_abort, eb, 60.0, 0.0);
    let obs_eb = TrafficObstacle { pos: [70.0, 1.8], yaw: std::f64::consts::FRAC_PI_2, length: 4.8, width: 2.0, level: 0 };
    let mut shifted_out = false;
    let mut recentered = false;
    let mut block_at: Option<TrafficObstacle> = None;
    for step in 1..=(18 * 60) {
        let time = step as f64 * FIXED_STEP_S;
        let ctx = StepCtx { net: &net, time, seed_int: 84, homing_focus: None, visible: &|_, _| true, landing_clear: &|_| true };
        fleet_abort.sense(&net, &[], &[], &walkers, &[]);
        fleet_abort.sense_obstacle(&net, obs_eb);
        if !shifted_out && fleet_abort.cars[0].lateral_offset.abs() > 1.5 {
            shifted_out = true;
            // Block progress in the opposing lane directly ahead of the shifted car (with clear
            // bumper separation so the car stops without overlap before `obs_eb`).
            block_at = Some(TrafficObstacle {
                pos: [fleet_abort.x[0] + 6.8, fleet_abort.z[0]],
                yaw: std::f64::consts::FRAC_PI_2,
                length: 4.8,
                width: 2.0,
                level: 0,
            });
        }
        if let Some(blk) = block_at {
            fleet_abort.sense_obstacle(&net, blk);
        }
        fleet_abort.act(&ctx, FIXED_STEP_S, &mut rng_abort, step);
        if shifted_out && fleet_abort.cars[0].lateral_offset.abs() < 0.05 && fleet_abort.cars[0].bypass_lane == NONE {
            recentered = true;
            break;
        }
    }
    assert!(shifted_out, "car must initiate Mode 2 bypass around genuine external obstacle");
    assert!(recentered, "stalled Mode 2 bypass must abort after stall timer and smoothly recenter to 0.0");
}
