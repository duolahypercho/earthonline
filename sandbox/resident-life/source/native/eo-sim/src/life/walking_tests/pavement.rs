//! Boundary retries, street crossings and one-stride motion.
use super::*;

// The only door used is the town fixture's real office, place 41 at [20, 14].
fn restart_fixture(near_end: P2, far_start: P2) -> (Network, LifeSim) {
    let (mut net, mut life, _, _) = crate::cafe::tests::town_seed(0., 5);
    life.enable_cafe_life = true;
    life.enable_behavior = false;
    life.enable_vehicles = false;
    life.set_route_encounters(true);
    life.citizens.truncate(1);
    let c = &mut life.citizens[0];
    c.materialized = true;
    c.pos = [0., near_end[1]];
    c.cruise_speed = 1.2;
    c.speed = 0.;
    c.dog = None;
    c.last_social = SocialDirective::default();
    let id = c.id;
    assert_eq!(life.places.get(41).unwrap().door.pos, [20., 14.]);
    net.add(NetworkBuild {
        footways: vec![
            sidewalk([0., near_end[1]], near_end, ["origin", "near"]),
            sidewalk(far_start, [30., 14.], ["far", "work"]),
        ],
        ..Default::default()
    });
    life.walk_searches_left = 2;
    assert!(life.dispatch_citizen_to(&net, id, 41));
    let CitizenLeg::Walking {
        route: Some(route), ..
    } = &life.citizens[0].leg
    else {
        panic!("expected a reachable partial route");
    };
    assert_eq!(route.steps.len(), 1);
    assert_eq!(route.steps[0].footway, 0);
    assert_ne!(route.steps[0].exit_end, 2);
    (net, life)
}

fn restart_step(net: &Network, life: &mut LifeSim, tick: usize) {
    let old = life.citizens[0].pos;
    life.walk_searches_left = 2;
    life.step_citizen(
        net,
        &Fleet::default(),
        &[],
        &[],
        None,
        0,
        tick as f64 * 0.1,
        0.1,
    );
    let pos = life.citizens[0].pos;
    assert!(
        (pos[0] - old[0]).hypot(pos[1] - old[1]) <= 0.12 + 1e-8,
        "more than one walking stride at tick {tick}: {old:?} to {pos:?}"
    );
}

#[test]
fn partial_route_cannot_authorize_a_door_across_a_gap() {
    let near = [19., 11.];
    let far = [19., 14.];
    let (mut net, mut life) = restart_fixture(near, far);
    let started = life.stats.trips_started;
    let completed = life.stats.trips_completed;
    let mut retries = 0;
    for tick in 0..360 {
        restart_step(&net, &mut life, tick);
        let c = &life.citizens[0];
        assert!(
            c.pos[0] <= near[0] + 1e-8 && (c.pos[1] - near[1]).abs() < 0.01,
            "crossed the missing connection at tick {tick}: {:?}",
            c.pos
        );
        assert_eq!(life.stats.trips_completed, completed);
        if tick >= 200 {
            retries += 2 - life.walk_searches_left;
        }
    }
    let c = &life.citizens[0];
    assert!(c.pos[0] > 18.6 && c.speed == 0.);
    assert!(matches!(
        c.leg,
        CitizenLeg::Walking {
            route: None,
            purpose: WalkPurpose::ToPlace(41),
            goal: [20., 14.],
            ..
        }
    ));
    assert!(
        (1..=9).contains(&retries),
        "unexpected search count: {retries}"
    );

    // A real connector shares both existing end keys. The same trip must
    // traverse it before approaching the door from the other sidewalk.
    net.add(NetworkBuild {
        footways: vec![sidewalk(near, far, ["near", "far"])],
        ..Default::default()
    });
    life.network_changed(&net);
    let mut crossed = false;
    for tick in 360..540 {
        restart_step(&net, &mut life, tick);
        let c = &life.citizens[0];
        if (11.5..13.5).contains(&c.pos[1]) {
            assert!((c.pos[0] - near[0]).abs() < 0.35);
            assert!(matches!(c.leg, CitizenLeg::Walking { footway: 2, .. }));
            crossed = true;
        }
        if life.stats.trips_completed == completed + 1 {
            assert!(crossed);
            assert_eq!(life.stats.trips_started, started);
            assert!(matches!(
                c.leg,
                CitizenLeg::EnterBuilding { place_id: 41, .. }
            ));
            assert!((c.pos[0] - 20.).hypot(c.pos[1] - 14.) <= 0.30 + 1e-8);
            return;
        }
    }
    panic!("the streamed connection did not complete the original trip");
}

#[test]
fn a_closer_disconnected_sidewalk_cannot_take_over_a_retry() {
    let (net, mut life) = restart_fixture([9., 12.8], [7., 14.]);
    let completed = life.stats.trips_completed;
    // A sidestep towards the kerb changes the nearest projection. The
    // original leg still owns the accessible side of the gap.
    life.citizens[0].last_social.avoidance_shift_m = 0.82;
    for tick in 0..120 {
        restart_step(&net, &mut life, tick);
    }
    let c = &life.citizens[0];
    assert!(c.pos[0] > 8.6 && c.pos[0] <= 9.);
    assert_eq!(
        nearest_footway(&net, c.pos, 6.).unwrap().footway,
        1,
        "the fixture must place the nearer projection on the other bank"
    );
    assert!(matches!(c.leg, CitizenLeg::Walking { route: None, .. }));
    let held = (c.pos, c.gait);
    life.citizens[0].last_social.avoidance_shift_m = 0.;
    let mut retries = 0;
    for tick in 120..240 {
        restart_step(&net, &mut life, tick);
        retries += 2 - life.walk_searches_left;
        let c = &life.citizens[0];
        assert_eq!((c.pos, c.gait), held, "jumped banks at tick {tick}");
        assert_eq!(c.speed, 0.);
        assert_eq!(life.stats.trips_completed, completed);
        assert!(matches!(
            c.leg,
            CitizenLeg::Walking {
                route: None,
                purpose: WalkPurpose::ToPlace(41),
                ..
            }
        ));
    }
    assert!(
        (1..=7).contains(&retries),
        "unexpected search count: {retries}"
    );
}

#[test]
fn crossing_exit_spends_one_stride_before_the_next_sidewalk() {
    let dt = 1. / 60.;
    let fleet = Fleet::default();
    for encounters in [false, true] {
        let (mut net, mut life, _, _) = crate::cafe::tests::town(9.);
        life.enable_cafe_life = true;
        life.enable_behavior = false;
        life.set_route_encounters(encounters);
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.pos = [15.7, 6.];
        c.cruise_speed = 1.2;
        c.speed = 0.;
        c.gait = 0.4;
        c.last_social = SocialDirective::default();

        // A three-arm junction permits an unsignalized crossing.
        // The far kerb is at arc 16, four metres short of the office.
        let mut near = sidewalk([0., 6.], [20., 6.], ["a", "b"]);
        near.road_side = -1;
        near.ends[1].kerb_trim = 4.;
        near.ends[1].crossing_arc = 4.;
        near.ends[1].no_crossing = false;
        near.cross_index[1] = Some(1);
        let mut far = sidewalk([0., 14.], [20., 14.], ["c", "b"]);
        far.normal = [0., -1.];
        far.cross_index[1] = Some(0);
        let branch = sidewalk([20., 6.], [30., 6.], ["b", "d"]);
        net.add(NetworkBuild {
            footways: vec![near, far, branch],
            ..Default::default()
        });
        life.walk_searches_left = 1;
        let goal = [20., 14.];
        life.start_walk_leg(&net, 0, goal, WalkPurpose::ToPlace(41));
        let CitizenLeg::Walking {
            route: Some(route), ..
        } = &life.citizens[0].leg
        else {
            panic!("missing route");
        };
        assert_eq!(route.steps.len(), 2);
        let entry = route.steps[1];
        assert_eq!(entry.transition, FootTransition::Cross);

        let mut exit = None;
        for tick in 0..600 {
            let c = &life.citizens[0];
            let crossing = matches!(
                c.leg,
                CitizenLeg::Walking {
                    crossing_leg: Some(_),
                    ..
                }
            );
            let (before, gait) = (c.pos, c.gait);
            let time = tick as f64 * dt;
            life.step_citizen(&net, &fleet, &[], &[], None, 0, time, dt);
            if !crossing {
                continue;
            }
            let c = &life.citizens[0];
            let CitizenLeg::Walking {
                crossing_leg: None,
                kerb_wait: None,
                step_idx: 1,
                route: Some(route),
                arc,
                footway,
                dir,
                goal: target,
                purpose: WalkPurpose::ToPlace(41),
            } = &c.leg
            else {
                continue;
            };
            assert_eq!(*target, goal);
            assert_eq!(route.steps[1], entry);
            assert_eq!(
                (*footway, *dir, *arc),
                (entry.footway, entry.dir, entry.enter_arc)
            );
            let travel = geom::hypot(c.pos[0] - before[0], c.pos[1] - before[1]);
            assert!(
                travel > 0. && travel <= c.cruise_speed * dt + 1e-8,
                "crossing exit travelled {travel} m in one tick"
            );
            assert!((travel / dt - c.speed).abs() < 1e-8);
            let phase = std::f64::consts::PI * crate::pedestrians::cadence_for_speed(c.speed) * dt;
            assert!((c.gait - gait - phase).abs() < 1e-8);
            exit = Some(time);
            break;
        }
        let time = exit.expect("never cleared the crossing");
        life.step_citizen(&net, &fleet, &[], &[], None, 0, time + dt, dt);
        assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking {
            step_idx: 1, crossing_leg: None, kerb_wait: None, arc, ..
        } if arc > entry.enter_arc));
    }
}

#[test]
fn survey_requires_a_continuous_clear_strip_and_current_tiles() {
    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![
            sidewalk([0., 0.], [10., 0.], ["a", "b"]),
            sidewalk([12., 0.], [22., 0.], ["c", "d"]),
        ],
        ..Default::default()
    });
    let path = |net: &Network| find_footway_route(net, 0, 2., 1, 7., 512);
    assert!(path(&net).is_none());
    assert!(
        net.survey_sidewalk_seams(|[x, z]| z.abs() < 0.2 || (x - 11.).abs() > 0.1)
            .is_empty()
    );
    assert!(path(&net).is_none());
    assert_eq!(net.survey_sidewalk_seams(|_| true), vec![((0, 1), (1, 0))]);
    let route = path(&net).unwrap();
    assert_eq!(route.steps[1].transition, FootTransition::Corner);
    assert_eq!(route.total_length_m, 17.);
    assert!(find_footway_route(&net, 1, 7., 0, 2., 512).is_some());
    net.add(NetworkBuild::default());
    assert!(path(&net).is_none());
    Arc::get_mut(net.walk_map.as_mut().unwrap())
        .unwrap()
        .blocked = Some(Arc::new(|p| (p[0] - 11.).abs() < 0.1));
    assert!(net.survey_sidewalk_seams(|_| true).is_empty());
    {
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.blocked = Some(Arc::new(|_| false));
        map.elevation = Some(Arc::new(|p| if p[0] > 11. { 2. } else { 0. }));
    }
    assert!(net.survey_sidewalk_seams(|_| true).is_empty());
}

#[test]
fn road_permission_is_local_to_the_crossing_and_never_opens_a_wall() {
    let mut map = crate::navigation::WalkMap::default();
    map.pavement = Some(Arc::new(|p| (p[0] - 1.).abs() > 0.05));
    map.blocked = Some(Arc::new(|p| (p[0] - 3.).abs() < 0.05));
    assert!(map.street_stride([0., 0.], [0.9, 0.], false));
    assert!(!map.street_stride([0., 0.], [2., 0.], false));
    assert!(map.street_stride([0., 0.], [2., 0.], true));
    assert!(!map.street_stride([2., 0.], [4., 0.], true));
}

#[test]
fn a_surveyed_turn_can_cross_at_the_near_end_but_cannot_skip_a_closed_bank() {
    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    net.walk_map = Some(Arc::new(map));
    let mut near = sidewalk([0., 6.], [20., 6.], ["a", "b"]);
    let mut far = sidewalk([0., 14.], [20., 14.], ["c", "b"]);
    for (index, way) in [&mut near, &mut far].into_iter().enumerate() {
        way.ends[1].kerb_trim = 4.;
        way.ends[1].crossing_arc = 4.;
        way.ends[1].no_crossing = false;
        way.cross_index[1] = Some((1 - index) as u32);
    }
    near.road_side = -1;
    let feeder = sidewalk([17., 6.], [30., 6.], ["e", "f"]);
    let third = sidewalk([40., 6.], [50., 6.], ["b", "d"]);
    net.add(NetworkBuild {
        footways: vec![near, far, feeder, third],
        ..Default::default()
    });
    let path = |net: &Network| find_footway_route(net, 2, 4., 1, 10., 512);
    assert!(path(&net).is_none());
    net.survey_sidewalk_seams(|_| true);
    let route = path(&net).expect("approach the near kerb from the feeder");
    assert_eq!(route.steps.len(), 3);
    let turn = route.steps[1];
    assert_eq!(turn.transition, FootTransition::Corner);
    assert_eq!((turn.enter_end, turn.exit_end), (1, 1));
    assert_eq!(turn.enter_arc, turn.exit_arc);
    assert_eq!(route.steps[2].transition, FootTransition::Cross);
    net.footways[1].ends[1].no_crossing = true;
    assert!(path(&net).is_none());
    net.footways[1].ends[1].no_crossing = false;
    net.footways[2].activity.deck_height_m = 4.;
    assert!(net.survey_sidewalk_seams(|_| true).is_empty());
    assert!(path(&net).is_none());
}

#[test]
fn exterior_threshold_requires_an_open_supported_strip_outside_the_wall() {
    let mut map = crate::navigation::WalkMap::default();
    let door = [0., 0.];
    let outward = [0., 1.];
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|[_, z]| z <= 0.));
    assert_eq!(map.exterior_threshold(door, outward), None);

    map.sidewalk = Some(Arc::new(|_| true));
    assert_eq!(map.exterior_threshold(door, [0., 2.]), Some([0., 0.001]));
    assert_eq!(map.exterior_threshold(door, [0., -1.]), None);

    // The centreline is free, but one shoulder would clip the obstruction.
    map.blocked = Some(Arc::new(|[x, z]| z <= 0. || (x > 0.25 && z > 0.15)));
    assert_eq!(map.exterior_threshold(door, outward), None);

    map.blocked = Some(Arc::new(|[_, z]| z <= 0.));
    map.sidewalk = Some(Arc::new(|[_, z]| z < 0.18 || z > 0.22));
    assert_eq!(map.exterior_threshold(door, outward), None);
}

#[test]
fn portal_departure_resolves_only_the_origin_and_keeps_the_work_goal() {
    let (mut net, mut life, _, _) = crate::cafe::tests::town(0.);
    life.enable_cafe_life = true;
    life.enable_vehicles = false;
    life.walk_searches_left = 2;
    let home = life.citizens[0].home_place;
    let work = life.citizens[0].work_place;
    let door = life.places.get(home).unwrap().door;
    let goal = life.places.get(work).unwrap().door.pos;
    let [x, z] = door.pos;
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.sidewalk = Some(Arc::new(|_| true));
    map.blocked = Some(Arc::new(move |[px, pz]| (px - x).abs() < 1. && pz <= z));
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![sidewalk([-63., z + 0.3], [30., z + 0.3], ["a", "b"])],
        ..Default::default()
    });
    let c = &mut life.citizens[0];
    c.materialized = true;
    c.pos = door.pos;
    c.leg = CitizenLeg::InsidePortal {
        place_id: home,
        place_kind: PlaceKind::Home,
        macro_dest: None,
        macro_progress: 0.,
    };
    life.begin_trip_to(&net, 0, work, PlaceKind::Workplace, goal);
    let c = &life.citizens[0];
    assert_eq!(c.pos, [x, z + 0.001]);
    assert_eq!(life.places.get(home).unwrap().door, door);
    assert!(matches!(&c.leg, CitizenLeg::Walking {
        purpose: WalkPurpose::ToPlace(id), goal: target, route: Some(_), ..
    } if *id == work && *target == goal));

    // Retargeting a walker at the same coordinate is not a portal exit.
    life.citizens[0].pos = door.pos;
    life.begin_trip_to(&net, 0, work, PlaceKind::Workplace, goal);
    assert_eq!(life.citizens[0].pos, door.pos);
}

#[test]
fn surveyed_near_end_is_a_frontier_until_a_real_connector_opens() {
    let landing = [19., 11.];
    let opposite = [19., 14.];
    let goal = [20., 14.];
    let (mut net, mut life) = restart_fixture([16., 11.], opposite);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    let banks = |[_, z]: P2| z <= 11.5 || z >= 13.5;
    map.pavement = Some(Arc::new(banks));
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![sidewalk(landing, [19., -9.], ["landing", "away"])],
        ..Default::default()
    });
    net.survey_sidewalk_seams(banks);
    assert!(find_footway_route(&net, 0, 0., 1, 1., 512).is_none());
    life.walk_searches_left = 2;
    life.start_walk_leg(&net, 0, goal, WalkPurpose::ToPlace(41));
    let CitizenLeg::Walking {
        route: Some(route), ..
    } = &life.citizens[0].leg
    else {
        panic!("missing partial route");
    };
    assert_eq!(route.steps.len(), 2);
    let turn = route.steps[1];
    assert_eq!(turn.transition, FootTransition::Corner);
    assert_eq!((turn.footway, turn.enter_end, turn.exit_end), (2, 0, 0));
    assert_eq!(
        (turn.enter_arc, turn.exit_arc, route.total_length_m),
        (0., 0., 19.)
    );

    let completed = life.stats.trips_completed;
    for tick in 0..300 {
        restart_step(&net, &mut life, tick);
        assert!((life.citizens[0].pos[1] - landing[1]).abs() < 1e-8);
        assert_eq!(life.stats.trips_completed, completed);
    }
    let c = &life.citizens[0];
    assert!((c.pos[0] - landing[0]).abs() < 0.18 && c.speed == 0.);
    assert!(matches!(
        c.leg,
        CitizenLeg::Walking {
            route: None,
            step_idx: 0,
            footway: 2,
            purpose: WalkPurpose::ToPlace(41),
            ..
        }
    ));

    Arc::get_mut(net.walk_map.as_mut().unwrap())
        .unwrap()
        .pavement = Some(Arc::new(move |[x, z]| {
        banks([x, z]) || (x - 19.).abs() < 0.5
    }));
    net.add(NetworkBuild {
        footways: vec![sidewalk(landing, opposite, ["landing", "far"])],
        ..Default::default()
    });
    net.survey_sidewalk_seams(banks);
    life.network_changed(&net);
    let mut traversed = false;
    for tick in 300..400 {
        restart_step(&net, &mut life, tick);
        let c = &life.citizens[0];
        if (12.0..13.0).contains(&c.pos[1]) {
            assert!(matches!(c.leg, CitizenLeg::Walking { footway: 3, .. }));
            traversed = true;
        }
        if life.stats.trips_completed == completed + 1 {
            assert!(traversed);
            assert!(matches!(
                c.leg,
                CitizenLeg::EnterBuilding { place_id: 41, .. }
            ));
            return;
        }
    }
    panic!("the connector did not complete the original trip");
}

#[test]
fn a_pinch_point_splits_the_span_but_preserves_its_open_ends() {
    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.pavement = Some(Arc::new(|_| true));
    map.sidewalk = Some(Arc::new(|_| true));
    map.blocked = Some(Arc::new(|[x, _]| (4.0..=6.0).contains(&x)));
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![sidewalk([0., 0.], [10., 0.], ["a", "b"])],
        ..Default::default()
    });
    let path = |n: &Network, from, to| find_footway_route(n, 0, from, 0, to, 512).is_some();
    assert!(path(&net, 2., 8.));
    assert!(!net.survey_narrow_walks().is_empty());
    assert!(path(&net, 1., 3.) && path(&net, 9., 7.));
    assert!(!path(&net, 2., 8.) && !path(&net, 8., 2.));
    // A clear strip around the centerline obstruction may permit local steering.
    Arc::get_mut(net.walk_map.as_mut().unwrap())
        .unwrap()
        .blocked = Some(Arc::new(|[x, z]| (4.0..=6.0).contains(&x) && z < 0.6));
    assert!(net.survey_narrow_walks().is_empty());
    assert!(path(&net, 2., 8.));
}

#[test]
fn a_partial_walk_waits_before_the_crossing_without_creeping_on_retry() {
    use crate::routing::continue_resident_route;
    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    net.walk_map = Some(Arc::new(map));
    let mut near = sidewalk([0., 6.], [20., 6.], ["a", "b"]);
    let mut far = sidewalk([0., 14.], [20., 14.], ["c", "b"]);
    for (index, way) in [&mut near, &mut far].into_iter().enumerate() {
        way.ends[1].kerb_trim = 4.;
        way.ends[1].crossing_arc = 4.;
        way.ends[1].no_crossing = false;
        way.cross_index[1] = Some((1 - index) as u32);
    }
    near.road_side = -1;
    net.add(NetworkBuild {
        // An unsignalled two-end node does not authorize a crossing.
        footways: vec![near, far, sidewalk([-10., 6.], [-20., 6.], ["b", "d"])],
        ..Default::default()
    });
    net.survey_sidewalk_seams(|_| true);
    assert_eq!(crate::routing::crossing_legal(&net, 0, 1), Some(1));
    let partial = |arc| continue_resident_route(&net, 0, arc, [100., 5.], 512);
    let walk = partial(2.).expect("a reachable waiting point");
    let stop = walk.steps[0].exit_arc;
    assert_eq!(walk.steps.len(), 1);
    assert_eq!(stop, 14.75);
    assert_eq!(walk.total_length_m, stop - 2.);
    assert!(partial(stop).is_none());
    let through = continue_resident_route(&net, 0, stop, [8., 14.], 512).unwrap();
    assert_eq!(through.steps[0].exit_arc, 16.);
    assert_eq!(through.steps[1].transition, FootTransition::Cross);
}

#[test]
fn a_divided_sidewalk_stops_both_directions_until_the_gap_clears() {
    use crate::routing::continue_resident_route;

    // Mirror the obstruction about the same office door to exercise
    // both travel directions without changing the resident's destination.
    for (start, wall, dir) in [(10., 16.0..=18.0, 1_i8), (30., 22.0..=24.0, -1)] {
        let (mut net, mut life, _, _) = crate::cafe::tests::town(0.);
        life.enable_cafe_life = true;
        life.enable_vehicles = false;
        life.enable_behavior = false;
        life.set_route_encounters(true);
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.pos = [start, 14.];
        c.cruise_speed = 1.2;
        c.speed = 0.;
        c.dog = None;
        c.last_social = SocialDirective::default();
        let id = c.id;
        let goal = life.places.get(41).unwrap().door.pos;
        assert_eq!(goal, [20., 14.]);

        let mut map = crate::navigation::WalkMap::default();
        map.elevation = Some(Arc::new(|_| 0.));
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(|_| true));
        let obstruction = wall.clone();
        map.blocked = Some(Arc::new(move |[x, _]| obstruction.contains(&x)));
        net.walk_map = Some(Arc::new(map));
        net.add(NetworkBuild {
            footways: vec![sidewalk([8., 14.], [32., 14.], ["a", "b"])],
            ..Default::default()
        });
        net.survey_sidewalk_seams(|_| true);
        let gaps = net.survey_narrow_walks();
        assert!(!gaps.is_empty());
        let first = if dir == 1 {
            gaps[0].1
        } else {
            gaps.last().unwrap().1
        };
        let from = start - 8.;
        assert!(find_footway_route(&net, 0, from, 0, 12., 512).is_none());
        let partial = continue_resident_route(&net, 0, from, goal, 512).unwrap();
        assert_eq!(partial.steps.len(), 1);
        let stop = partial.steps[0];
        assert_eq!(stop.transition, FootTransition::Start);
        assert_eq!(
            (stop.footway, stop.dir, stop.enter_end, stop.exit_end),
            (0, dir, 2, 3)
        );
        assert_eq!(stop.exit_arc, first - f64::from(dir) * 1.25);
        assert_eq!(partial.total_length_m, (stop.exit_arc - from).abs());
        assert!(continue_resident_route(&net, 0, stop.exit_arc, goal, 512).is_none());
        let reverse = continue_resident_route(&net, 0, 12., [start, 14.], 512).unwrap();
        let other = if dir == 1 {
            gaps.last().unwrap().1
        } else {
            gaps[0].1
        };
        assert_eq!(reverse.steps.len(), 1);
        assert_eq!(reverse.steps[0].exit_end, 3);
        assert_eq!(reverse.steps[0].exit_arc, other + f64::from(dir) * 1.25);
        assert!(
            continue_resident_route(&net, 0, reverse.steps[0].exit_arc, [start, 14.], 512)
                .is_none()
        );

        assert!(life.dispatch_citizen_to(&net, id, 41));
        let started = life.stats.trips_started;
        let completed = life.stats.trips_completed;
        for tick in 0..100 {
            restart_step(&net, &mut life, tick);
            let x = life.citizens[0].pos[0];
            assert!(if dir == 1 {
                x < *wall.start()
            } else {
                x > *wall.end()
            });
            assert_eq!(life.stats.trips_completed, completed);
        }
        let c = &life.citizens[0];
        let CitizenLeg::Walking {
            route: None,
            step_idx: 0,
            footway: 0,
            arc,
            kerb_wait: None,
            crossing_leg: None,
            ..
        } = c.leg
        else {
            panic!("expected a terminal stop on the original sidewalk");
        };
        assert!((arc - stop.exit_arc).abs() <= 0.35 + 1e-8);
        assert_eq!(c.speed, 0.);
        let held = (c.pos, c.gait);
        let mut retries = 0;
        for tick in 100..170 {
            restart_step(&net, &mut life, tick);
            retries += 2 - life.walk_searches_left;
            let c = &life.citizens[0];
            assert_eq!((c.pos, c.gait, c.speed), (held.0, held.1, 0.));
            assert_eq!(life.stats.trips_completed, completed);
        }
        assert!(retries >= 2);

        Arc::get_mut(net.walk_map.as_mut().unwrap())
            .unwrap()
            .blocked = Some(Arc::new(|_| false));
        assert!(net.survey_narrow_walks().is_empty());
        let through = continue_resident_route(&net, 0, arc, goal, 512).unwrap();
        assert_eq!(through.steps.len(), 1);
        assert_eq!(
            (through.steps[0].exit_end, through.steps[0].exit_arc),
            (2, 12.)
        );
        life.network_changed(&net);
        for tick in 170..270 {
            restart_step(&net, &mut life, tick);
            if life.stats.trips_completed == completed + 1 {
                assert_eq!(life.stats.trips_started, started);
                assert!(matches!(
                    life.citizens[0].leg,
                    CitizenLeg::EnterBuilding { place_id: 41, .. }
                ));
                break;
            }
        }
        assert_eq!(life.stats.trips_completed, completed + 1);
    }
}

#[test]
fn only_stable_exterior_support_can_release_an_embedded_origin() {
    use crate::routing::resident_footway_route;
    let (mut net, _, _, _) = crate::cafe::tests::town(0.);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|[_, z]| if z > 0.075 { -0.513 } else { 0. }));
    map.blocked = Some(Arc::new(|[_, z]| z <= 0.));
    map.pavement = Some(Arc::new(|_| true));
    map.sidewalk = Some(Arc::new(|_| true));
    let door = [5., 0.];
    assert!(map.exterior_threshold(door, [0., 1.]).is_none());
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![sidewalk([0., 1.], [18., 1.], ["a", "b"])],
        ..Default::default()
    });
    for _ in 0..2 {
        assert!(resident_footway_route(&net, door, [14., 1.], 512).is_none());
    }
    let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
    map.elevation = Some(Arc::new(|_| 0.));
    let exit = map.exterior_threshold(door, [0., 1.]).unwrap();
    assert!(resident_footway_route(&net, exit, [14., 1.], 512).is_some());
}

#[test]
fn an_isolated_block_can_only_progress_as_far_as_the_supported_projection() {
    use crate::routing::resident_footway_route;
    let (mut net, _, _, _) = crate::cafe::tests::town(0.);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    map.pavement = Some(Arc::new(|_| true));
    map.sidewalk = Some(Arc::new(|_| true));
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![
            sidewalk([0., 0.], [50., 0.], ["a", "b"]),
            sidewalk([0., 14.], [50., 14.], ["c", "d"]),
        ],
        ..Default::default()
    });
    net.survey_sidewalk_seams(|_| true);
    let walk = |n: &Network, from| resident_footway_route(n, from, [25., 14.], 512);
    let short = walk(&net, [12., 0.]).unwrap();
    assert_eq!(short.steps.len(), 1);
    let step = short.steps[0];
    assert_eq!((step.footway, step.exit_arc, step.exit_end), (0, 25., 3));
    assert!(walk(&net, [25., 0.]).is_none());
    Arc::get_mut(net.walk_map.as_mut().unwrap())
        .unwrap()
        .sidewalk = Some(Arc::new(|[x, z]| !(x > 15. && z > 0.25)));
    assert!(walk(&net, [12., 0.]).is_none());
}

#[test]
fn a_driveway_bypass_requires_both_shoulders_and_a_clear_return() {
    let (mut net, _, _, _) = crate::cafe::tests::town(0.);
    let mut map = crate::navigation::WalkMap::default();
    map.blocked = Some(Arc::new(|_| false));
    map.elevation = Some(Arc::new(|_| 0.));
    let clear = |[x, z]: P2| !(10.0..=13.0).contains(&x) || z > 1.06;
    map.pavement = Some(Arc::new(clear));
    map.sidewalk = Some(Arc::new(clear));
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![sidewalk([0., 0.], [25., 0.], ["a", "b"])],
        ..Default::default()
    });
    net.survey_sidewalk_seams(clear);
    net.survey_narrow_walks();
    assert!(net.sidewalk_offset(0, 11., 13.) >= 1.34);
    assert_eq!(
        net.sidewalk_offset(0, 11., 13.),
        net.sidewalk_offset(0, 13., 11.)
    );
    assert_eq!(net.sidewalk_offset(0, 20., 22.), 0.);
    Arc::get_mut(net.walk_map.as_mut().unwrap())
        .unwrap()
        .sidewalk = Some(Arc::new(move |p| clear(p) && p[1] < 1.55));
    net.survey_narrow_walks();
    assert_eq!(net.sidewalk_offset(0, 11., 13.), 0.);
    Arc::get_mut(net.walk_map.as_mut().unwrap())
        .unwrap()
        .sidewalk = Some(Arc::new(clear));
    net.survey_narrow_walks();
    net.add(NetworkBuild::default());
    assert_eq!(net.sidewalk_offset(0, 11., 13.), 0.);
}

#[test]
fn a_lip_must_be_removed_before_the_first_exterior_stride() {
    let mut map = crate::navigation::WalkMap::default();
    map.blocked = Some(Arc::new(|_| false));
    map.sidewalk = Some(Arc::new(|_| true));
    let resolve = |m: &crate::navigation::WalkMap| m.exterior_threshold([0., 0.], [0., 1.]);
    map.elevation = Some(Arc::new(|[_, z]| if z < 0.015 { 1. } else { 0. }));
    assert_eq!(resolve(&map), None);
    map.elevation = Some(Arc::new(|[_, z]| if z < 0.07 { 1. } else { 0. }));
    assert!(resolve(&map).is_none());
    map.elevation = Some(Arc::new(|[x, z]| if z < 0.015 || x < -0.2 { 1. } else { 0. }));
    assert!(resolve(&map).is_none());
    map.elevation = Some(Arc::new(|[_, z]| if z == 0.001 { f64::INFINITY } else { 0. }));
    assert!(resolve(&map).is_none());
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|[x, z]| x > 0.25 && (0.01..0.02).contains(&z)));
    assert!(resolve(&map).is_none());
    map.blocked = Some(Arc::new(|_| false));
    assert_eq!(resolve(&map), Some([0., 0.]));
}

#[test]
fn unsupported_door_waits_indoors_until_a_real_floor_arrives() {
    let (mut net, mut life, _, _) = crate::cafe::tests::town(0.);
    life.enable_cafe_life = true;
    life.enable_vehicles = false;
    life.walk_searches_left = 2;
    let home = life.citizens[0].home_place;
    let work = life.citizens[0].work_place;
    let door = life.places.get(home).unwrap().door;
    let goal = life.places.get(work).unwrap().door.pos;
    let z = door.pos[1];
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(move |p| if p[1] > z + 0.07 { -0.51 } else { 0. }));
    map.sidewalk = Some(Arc::new(|_| true));
    map.blocked = Some(Arc::new(|_| false));
    map.pavement = Some(Arc::new(|_| true));
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![sidewalk([-63., z + 0.3], [30., z + 0.3], ["a", "b"])],
        ..Default::default()
    });
    let c = &mut life.citizens[0];
    c.materialized = true;
    c.pos = door.pos;
    c.leg = CitizenLeg::InsidePortal {
        place_id: home,
        place_kind: PlaceKind::Home,
        macro_dest: None,
        macro_progress: 0.,
    };
    // A return trip starts where the resident previously stopped.
    let retained = [door.pos[0], door.pos[1]+0.20];
    c.pos = retained;
    let (id, gait, started) = (c.id, c.gait, life.stats.trips_started);
    life.begin_trip_to(&net, 0, work, PlaceKind::Workplace, goal);
    for time in [0., 1., 2., 4.] {
        life.last_time = time;
        life.retry_exit(&net, 0, time);
        let c = &life.citizens[0];
        assert!(matches!(&c.leg, CitizenLeg::InsidePortal { macro_dest: None, .. }));
        assert_eq!(life.pending_exit(id), Some((work, goal)));
        assert_eq!((c.pos, c.gait, c.speed), (retained, gait, 0.));
        assert_eq!(life.stats.trips_started, started);
    }
    Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().elevation = Some(Arc::new(|_| 0.));
    life.network_changed(&net);
    life.retry_exit(&net, 0, 4.);
    life.retry_exit(&net, 0, 5.);
    assert!(life.pending_exit(id).is_none());
    assert_eq!(life.stats.trips_started, started + 1);
    assert!(matches!(&life.citizens[0].leg,
        CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(pid), goal: target, route: Some(_), .. }
        if *pid == work && *target == goal));
}

#[test]
fn a_missing_route_does_not_reserve_the_threshold_or_outlive_the_schedule() {
    let (mut net, mut life, _, _) = crate::cafe::tests::town(0.);
    life.enable_cafe_life = true;
    life.enable_vehicles = false;
    life.walk_searches_left = 2;
    let home = life.citizens[0].home_place;
    let work = life.citizens[0].work_place;
    let door = life.places.get(home).unwrap().door;
    let goal = life.places.get(work).unwrap().door.pos;
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    map.sidewalk = Some(Arc::new(|_| true));
    map.pavement = Some(Arc::new(|_| true));
    net.walk_map = Some(Arc::new(map));
    for way in &mut net.footways {
        way.routable = false;
    }
    let c = &mut life.citizens[0];
    c.materialized = true;
    c.pos = door.pos;
    c.leg = CitizenLeg::InsidePortal {
        place_id: home, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
    };
    let id = c.id;
    let started = life.stats.trips_started;
    life.begin_trip_to(&net, 0, work, PlaceKind::Workplace, goal);
    assert_eq!(life.pending_exit(id), Some((work, goal)));
    assert_eq!(life.citizens[0].pos, door.pos);
    assert!(matches!(life.citizens[0].leg, CitizenLeg::InsidePortal { macro_dest: None, .. }));
    life.citizens[0].active_block += 1;
    life.retry_exit(&net, 0, 4.);
    assert!(life.pending_exit(id).is_none());
    assert_eq!(life.stats.trips_started, started);
}

#[test]
fn turns_stay_outside_the_facade_while_emerging() {
    for a in [0_f64, 1.3, -2.1, std::f64::consts::PI] {
        let (nx, nz) = a.sin_cos();
        let door = eo_data::places::DoorAnchor { pos: [0., 0.], normal: [nx, nz] };
        for i in 0..=35 {
            let d = i as f64 * 0.01;
            for delta in [-1.4, -0.4, 0., 0.9, 1.55] {
                let heading = exit_heading(&door, [nx * d, nz * d], a + delta);
                assert!(d - 0.29 * (heading - a).sin().abs() >= -1e-9);
                if d > 0.30 { assert_eq!(heading, a + delta); }
            }
        }
    }
}

#[test]
fn no_departure_across_a_road_between_apron_and_route() {
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    map.sidewalk = Some(Arc::new(|[_, z]| !(0.60..=0.90).contains(&z)));
    map.pavement = map.sidewalk.clone();
    assert_eq!(map.exterior_threshold([0., 0.], [0., 1.]), Some([0., 0.]));
    assert!(!map.entrance_link([0., 0.], [0., 1.]));
    assert!(map.entrance_link([0., 0.], [0., 0.50]));
}

fn crossing_bank(reverse: bool) -> (Network, LifeSim) {
    let (mut net, mut life, _, _) = crate::cafe::tests::town(9.);
    life.enable_cafe_life = true;
    life.enable_behavior = false;
    life.set_route_encounters(true);
    life.citizens.truncate(1);
    let c = &mut life.citizens[0];
    c.materialized = true;
    c.pos = [14., 6.];
    c.cruise_speed = 1.2;
    c.speed = 0.;
    c.dog = None;
    c.last_social = SocialDirective::default();
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    map.pavement = Some(Arc::new(|_| true));
    map.sidewalk = Some(Arc::new(|_| true));
    net.walk_map = Some(Arc::new(map));
    let mut near = sidewalk([0., 6.], [20., 6.], ["a", "b"]);
    let mut far = sidewalk([0., 14.], [20., 14.], ["c", "b"]);
    near.road_side = -1;
    for (i, side) in [&mut near, &mut far].into_iter().enumerate() {
        if reverse {
            side.points.reverse();
            side.node_keys.as_mut().unwrap().reverse();
        }
        let end = usize::from(!reverse);
        side.ends[end].kerb_trim = 3.;
        side.ends[end].crossing_arc = 4.;
        side.ends[end].no_crossing = false;
        side.cross_index[end] = Some(1 - i as u32);
    }
    net.add(NetworkBuild {
        footways: vec![near, far, sidewalk([-10., 6.], [-20., 6.], ["b", "d"])],
        ..Default::default()
    });
    net.survey_sidewalk_seams(|_| true);
    (net, life)
}

#[test]
fn crossing_wait_needs_an_open_shoulder_and_a_vacant_position() {
    for reverse in [true, false] {
        let (mut net, _) = crossing_bank(reverse);
        let end = u8::from(!reverse);
        let cross = crate::routing::FootStep {
            footway: 1,
            dir: if reverse { -1 } else { 1 },
            enter_arc: if reverse { 4. } else { 16. },
            exit_arc: if reverse { 3. } else { 17. },
            transition: FootTransition::Cross,
            enter_end: end,
            exit_end: end,
        };
        let from = [16., 14.];
        let wall = [0., 1.];
        let first = net.crossing_wait_arc(&cross, from, wall, |_| true).unwrap();
        let second = net
            .crossing_wait_arc(&cross, from, wall, |p| p[0] > 13.)
            .unwrap();
        assert!((first - second).abs() > 1.2);
        assert!(
            net.crossing_wait_arc(&cross, from, wall, |_| false)
                .is_none()
        );
        for exit_end in [2, 1 - end, crate::routing::PARTIAL_STOP] {
            let pass = crate::routing::FootStep { exit_end, ..cross };
            assert!(net.crossing_wait_arc(&pass, from, wall, |_| true).is_none());
        }
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.sidewalk = Some(Arc::new(|p| p[1] >= 14.));
        assert!(
            net.crossing_wait_arc(&cross, from, wall, |_| true)
                .is_none()
        );
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.sidewalk = Some(Arc::new(|_| true));
        map.elevation = Some(Arc::new(|p| if p[0] < 15.5 { 0.5 } else { 0. }));
        assert!(
            net.crossing_wait_arc(&cross, from, wall, |_| true)
                .is_none()
        );
    }
}

#[test]
fn a_wait_on_the_far_bank_survives_a_block_and_retries_until_a_real_route_opens() {
    let (mut net, mut life) = crossing_bank(false);
    let goal = [80., 50.];
    let route = crate::routing::continue_resident_route(&net, 0, 14., goal, 512).unwrap();
    assert_eq!(route.steps.len(), 2);
    assert_eq!(route.steps[1].transition, FootTransition::Cross);
    let crossing = route.steps[1];
    life.install_walk_leg(0, goal, WalkPurpose::ToPlace(41), Some(route));
    let mut reached = None;
    for tick in 0..130 {
        restart_step(&net, &mut life, tick);
        if let CitizenLeg::Walking {
            crossing_leg: None,
            kerb_wait: None,
            step_idx: 1,
            arc,
            dir,
            route: Some(r),
            ..
        } = &life.citizens[0].leg
        {
            assert_eq!(*arc, crossing.enter_arc);
            assert_eq!(*dir, r.steps[1].dir);
            assert_eq!(r.steps[1].exit_end, crate::routing::CROSSING_WAIT);
            reached = Some(tick);
            break;
        }
    }
    let start = reached.expect("never reached the other bank") + 1;
    let bank = life.citizens[0].pos;
    let phase = life.citizens[0].gait;
    Arc::get_mut(net.walk_map.as_mut().unwrap())
        .unwrap()
        .blocked = Some(Arc::new(move |p| p != bank));
    for tick in start..start + 32 {
        restart_step(&net, &mut life, tick);
        assert_eq!(life.citizens[0].pos, bank);
        assert_eq!(life.citizens[0].gait, phase);
        assert!(
            matches!(&life.citizens[0].leg,CitizenLeg::Walking{arc,route:Some(r),..}
            if *arc==crossing.enter_arc && r.steps[1].exit_end==crate::routing::CROSSING_WAIT)
        );
    }
    Arc::get_mut(net.walk_map.as_mut().unwrap())
        .unwrap()
        .blocked = Some(Arc::new(|_| false));
    for tick in start + 32..start + 90 {
        restart_step(&net, &mut life, tick);
    }
    let waiting = life.citizens[0].pos;
    assert!(waiting[0] < 12.3 && waiting[1] > 14.75, "{waiting:?}");
    for tick in start + 90..start + 190 {
        restart_step(&net, &mut life, tick);
        assert_eq!(life.citizens[0].pos, waiting);
    }
    net.add(NetworkBuild {
        footways: vec![sidewalk([17., 14.], goal, ["b", "work"])],
        ..Default::default()
    });
    for tick in start + 190..start + 230 {
        restart_step(&net, &mut life, tick);
    }
    assert!(
        matches!(&life.citizens[0].leg, CitizenLeg::Walking{route:Some(r),goal:g,..}
        if *g==goal && r.steps.last().unwrap().exit_end==2)
    );
}

#[test]
fn painted_crossings_shift_both_resident_approaches_in_either_direction() {
    use crate::routing::continue_resident_route;

    for reverse in [false, true] {
        let (mut net, _) = crossing_bank(reverse);
        let end = u8::from(!reverse);
        let arc = |x| if reverse { 20. - x } else { x };
        let bands = [([14., 10.], [0., 1.])];
        let ramp = |[_, z]: P2| Some(z <= 6.4 || z >= 13.6);
        let route = |net: &Network, from| {
            let goal = [8., if from == 0 { 14. } else { 6. }];
            continue_resident_route(net, from, arc(8.), goal, 512).unwrap()
        };
        let original = route(&net, 0);
        assert_eq!(
            net.survey_painted_crossings(&bands, ramp),
            vec![(0, 1, end, arc(14.), arc(14.))]
        );
        for from in [0, 1] {
            let path = route(&net, from);
            assert_eq!(path.steps.len(), 2);
            let (near, far) = (path.steps[0], path.steps[1]);
            assert_eq!((near.footway, far.footway), (from, 1 - from));
            assert_eq!(far.transition, FootTransition::Cross);
            assert_eq!((near.exit_end, far.enter_end), (end, end));
            assert_eq!((near.exit_arc, far.enter_arc), (arc(14.), arc(14.)));
            assert_eq!((near.dir, far.dir), if reverse { (-1, 1) } else { (1, -1) });
            assert_eq!((far.exit_arc, far.exit_end), (arc(8.), 2));
            // The two approaches shorten by 3 m and 2 m. The road is unchanged.
            assert!((path.total_length_m - original.total_length_m + 5.).abs() < 1e-8);
        }
        net.survey_sidewalk_seams(|_| true);
        assert_eq!(route(&net, 0).steps, original.steps);
    }
}

#[test]
fn painted_crossings_require_both_shoulders_ramps_and_reciprocal_permission() {
    let (mut net, _) = crossing_bank(false);
    let bands = [([14., 10.], [0., 1.])];
    let ramp = |[_, z]: P2| Some(z <= 6.4 || z >= 13.6);
    assert_eq!(net.survey_painted_crossings(&bands, ramp).len(), 1);
    let missing = |[x, z]: P2| {
        if x > 14.2 && (9.9..=10.1).contains(&z) { None } else { ramp([x, z]) }
    };
    assert!(net.survey_painted_crossings(&bands, missing).is_empty());
    assert!(net.crossing_ramps.is_empty());
    assert!(net.survey_painted_crossings(&bands, |[_, z]| Some(z <= 6.4)).is_empty());
    let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
    map.elevation = Some(Arc::new(|[x, z]| if x < 13.8 && z >= 10. { 0.09 } else { 0. }));
    assert!(net.survey_painted_crossings(&bands, ramp).is_empty());
    Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().elevation = Some(Arc::new(|_| 0.));
    assert_eq!(net.survey_painted_crossings(&bands, ramp).len(), 1);
    net.footways[1].ends[1].no_crossing = true;
    assert_eq!(crate::routing::crossing_legal(&net, 0, 1), None);
    assert!(net.survey_painted_crossings(&bands, ramp).is_empty());
    assert!(net.crossing_ramps.is_empty());
}

#[test]
fn reserved_seams_allow_through_trips_but_keep_partial_trips_on_the_approach() {
    use crate::routing::continue_resident_route;

    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![
            sidewalk([0., 0.], [10., 0.], ["a", "b"]),
            sidewalk([12., 0.], [22., 0.], ["c", "d"]),
        ],
        ..Default::default()
    });
    let seam = vec![((0, 1), (1, 0))];
    assert_eq!(net.survey_sidewalk_seams(|_| true), seam);
    let partial = |net: &Network, from, arc, goal| {
        continue_resident_route(net, from, arc, [goal, 0.], 512).unwrap()
    };
    assert_eq!(partial(&net, 0, 2., 100.).steps.len(), 2);
    assert_eq!(net.reserve_through_links(|a, b| a == [10., 0.] && b == [12., 0.]), seam);
    for (from, arc, goal, beyond, end, stop) in [
        (0, 2., 20., 100., 1, 10.),
        (1, 8., 2., -100., 0, 0.),
    ] {
        let full = partial(&net, from, arc, goal);
        assert_eq!(full.steps.len(), 2);
        assert_eq!(full.steps[1].transition, FootTransition::Corner);
        assert_eq!(full.steps[1].exit_end, 2);
        assert_eq!(full.total_length_m, 18.);
        let waiting = partial(&net, from, arc, beyond);
        assert_eq!(waiting.steps.len(), 1);
        assert_eq!((waiting.steps[0].footway, waiting.steps[0].exit_end), (from, end));
        assert_eq!(waiting.steps[0].exit_arc, stop);
        assert_eq!(waiting.total_length_m, 8.);
    }
    assert!(net.reserve_through_links(|_, _| false).is_empty());
    assert_eq!(partial(&net, 0, 2., 100.).steps.len(), 2);
}

#[test]
fn service_walk_turn_uses_both_surveyed_joins_and_cannot_skip_a_missing_one() {
    use crate::routing::continue_resident_route;
    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    net.walk_map = Some(Arc::new(map));
    net.add(NetworkBuild {
        footways: vec![
            sidewalk([0., 0.], [10., 0.], ["a", "b"]),
            sidewalk([14., 0.], [50., 0.], ["c", "d"]),
            sidewalk([14., 5.], [14., 18.], ["e", "f"]),
        ],
        ..Default::default()
    });
    assert_eq!(net.survey_sidewalk_seams(|_| true).len(), 2);
    assert_eq!(net.reserve_through_links(|_, b| b[1] > 0.).len(), 1);
    for (from, arc, goal, dest) in [(0, 1., [14., 17.], 2), (2, 12., [1., 0.], 0)] {
        let path = continue_resident_route(&net, from, arc, goal, 512).unwrap();
        assert_eq!(path.steps.len(), 3);
        assert_eq!(path.steps[1].footway, 1);
        assert_eq!(path.steps[1].exit_arc, path.steps[1].enter_arc);
        assert_eq!(path.steps[2].footway, dest);
        assert_eq!(path.steps[2].exit_end, 2);
        assert!((path.total_length_m - 30.).abs() < 1e-6);
    }
    net.survey_sidewalk_seams(|p| p[1] < 2. || p[1] > 3.);
    assert!(net.through_links.is_empty());
    let stop = continue_resident_route(&net, 0, 1., [14., 17.], 512).unwrap();
    assert_ne!(stop.steps.last().unwrap().exit_end, 2);
}

#[test]
fn a_single_ramp_cannot_borrow_permission_from_either_junction() {
    let (mut net, _) = crossing_bank(false);
    let start = net.footways[0].ends[0].node;
    let finish = net.footways[0].ends[1].node;
    assert_ne!(start, finish);
    net.foot_nodes[start as usize].signal = 5;
    net.foot_nodes[finish as usize].signal = 6;
    for way in 0..2 {
        let f = &mut net.footways[way];
        f.ends[0].node = start;
        f.ends[0].no_crossing = false;
        f.ends[0].zebra_only = false;
        f.cross[0] = (1 - way) as u32;
        f.ends[0].crossing_arc = 8.;
        f.ends[1].crossing_arc = 8.;
    }
    let band = [([10., 10.], [0., 1.])];
    let ramp = |[_, z]: P2| Some(z <= 6.4 || z >= 13.6);
    for end in 0..2 {
        assert_eq!(crate::routing::crossing_legal(&net, 0, end), Some(1));
    }
    assert!(net.survey_painted_crossings(&band, ramp).is_empty());
    assert!(net.crossing_ramps.is_empty());
    net.footways[0].ends[0].crossing_arc = 1.;
    assert_eq!(net.survey_painted_crossings(&band, ramp), vec![(0, 1, 1, 10., 10.)]);
}

#[test]
fn two_service_turns_require_the_middle_seam_and_stop_at_three_links() {
    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    net.walk_map = Some(Arc::new(map));
    // The two intermediate sidewalks meet the route at their near ends.
    // Their other ends are isolated, so a trip cannot turn around there.
    net.add(NetworkBuild {
        footways: vec![
            sidewalk([-20., 0.], [0., 0.], ["a", "b"]),
            sidewalk([4., 0.], [4., -20.], ["c", "d"]),
            sidewalk([8., 0.], [8., 20.], ["e", "f"]),
            sidewalk([12., 0.], [12., -20.], ["g", "h"]),
            sidewalk([16., 0.], [36., 0.], ["i", "j"]),
        ],
        ..Default::default()
    });
    let reserve = |a: P2, b: P2| a[0] != 4. || b[0] != 8.;
    assert_eq!(net.survey_sidewalk_seams(|_| true).len(), 4);
    assert_eq!(net.reserve_through_links(reserve).len(), 3);
    let route = |net: &Network, from, to| find_footway_route(net, from, 10., to, 10., 512);
    for (from, to, order) in [(0, 3, [0, 1, 2, 3]), (3, 0, [3, 2, 1, 0])] {
        let path = route(&net, from, to).expect("both reserved joins and the middle seam");
        assert_eq!(path.steps.len(), 4);
        assert_eq!(path.total_length_m, 32.);
        for (step, way) in path.steps.iter().zip(order) {
            assert_eq!(step.footway, way);
            if way != from {
                assert_eq!(step.transition, FootTransition::Corner);
            }
            if way == 1 || way == 2 {
                assert_eq!((step.enter_end, step.exit_end), (0, 0));
                assert_eq!((step.enter_arc, step.exit_arc), (0., 0.));
            }
        }
        assert_eq!(path.steps[3].exit_end, 2);
    }
    assert!(route(&net, 0, 4).is_none() && route(&net, 4, 0).is_none());
    assert_eq!(net.survey_sidewalk_seams(|[x, _]| !(5.0..=7.0).contains(&x)).len(), 3);
    net.reserve_through_links(reserve);
    assert!(route(&net, 0, 3).is_none() && route(&net, 3, 0).is_none());
}

#[test]
fn stationary_search_reuses_only_the_same_residents_latest_request() {
    let (mut net, _) = crossing_bank(false);
    let from = [8., 6.];
    let goal = [8., 14.];
    let query = |net: &Network| net.resident_search(7, from, None, goal);
    net.begin_stationary_walks(false);
    let expected = query(&net).unwrap();
    let expanded = net.stationary_walk_counts()[3];
    assert!(expanded > 0);
    assert_eq!(query(&net).unwrap().steps, expected.steps);
    assert_eq!(net.stationary_walk_counts(), [2, 1, 0, 2 * expanded]);

    net.begin_stationary_walks(true);
    let mut copy = query(&net).unwrap();
    copy.steps.clear();
    let hit = query(&net).unwrap();
    assert_eq!(hit.steps, expected.steps);
    assert_eq!(hit.total_length_m, expected.total_length_m);
    assert_eq!(net.stationary_walk_counts(), [2, 1, 1, expanded]);
    assert!(net.resident_search(8, from, None, goal).is_some());
    assert!(net.resident_search(7, [9., 6.], None, goal).is_some());
    assert!(net.resident_search(7, [9., 6.], Some((0, 9.)), goal).is_some());
    assert!(net.resident_search(7, [9., 6.], Some((0, 8.)), goal).is_some());
    assert!(net.resident_search(7, [9., 6.], Some((0, 8.)), [9., 14.]).is_some());
    assert_eq!(query(&net).unwrap().steps, expected.steps);
    let searched = net.stationary_walk_counts()[3];
    assert_eq!(net.stationary_walk_counts(), [8, 1, 1, searched]);
    assert!(searched > expanded);
    let missing = |net: &Network| net.resident_search(7, [1000., 1000.], None, goal);
    assert!(missing(&net).is_none() && missing(&net).is_none());
    assert_eq!(net.stationary_walk_counts(), [10, 2, 2, searched]);
}

#[test]
fn stationary_search_discards_stale_surveys_tiles_and_map_identity() {
    let (mut net, _) = crossing_bank(false);
    let route = |net: &Network| net.resident_search(7, [8., 6.], None, [8., 14.]);
    let prime = |net: &mut Network| {
        net.begin_stationary_walks(true);
        assert!(route(net).is_some() && route(net).is_some());
        assert_eq!(net.stationary_walk_counts()[2], 1);
    };
    prime(&mut net);
    net.survey_painted_crossings(&[([14., 10.], [0., 1.])], |[_, z]| Some(z <= 6.4 || z >= 13.6));
    assert_eq!(net.stationary_walk_counts(), [0; 4]);
    assert_eq!(route(&net).unwrap().steps[0].exit_arc, 14.);
    prime(&mut net);
    net.reserve_through_links(|_, _| true);
    assert_eq!(net.stationary_walk_counts(), [0; 4]);
    prime(&mut net);
    net.survey_narrow_walks();
    assert_eq!(net.stationary_walk_counts(), [0; 4]);
    prime(&mut net);
    net.survey_sidewalk_seams(|_| true);
    assert_eq!(net.stationary_walk_counts(), [0; 4]);
    prime(&mut net);
    let original = net.walk_map.take().unwrap();
    let mut replacement = crate::navigation::WalkMap::default();
    replacement.sidewalk = Some(Arc::new(|_| true));
    replacement.pavement = Some(Arc::new(|_| true));
    replacement.blocked = Some(Arc::new(|_| true));
    net.walk_map = Some(Arc::new(replacement));
    assert!(route(&net).is_none());
    net.walk_map = Some(original);
    prime(&mut net);
    net.add(NetworkBuild::default());
    assert_eq!(net.stationary_walk_counts(), [0; 4]);
    net.survey_sidewalk_seams(|_| true);
    prime(&mut net);
    let tile = net.footways[0].tile;
    net.remove_tile(tile);
    assert_eq!(net.stationary_walk_counts(), [0; 4]);
    assert!(route(&net).is_none());
}

#[test]
fn grazing_portal_requires_a_supported_wait_and_preserves_the_goal() {
    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    net.add(NetworkBuild {
        footways: vec![sidewalk([-12., 0.], [12., 0.], ["a", "b"])],
        ..Default::default()
    });
    let goal = [0., 5.];
    let query = |n: &Network, x| n.resident_search(7, [x, 0.], Some((0, x + 12.)), goal);
    for (width, clear) in [(2., false), (0.8, false), (0.2, false), (2., true)] {
        let mut map = crate::navigation::WalkMap::default();
        map.elevation = Some(Arc::new(|_| 0.));
        map.blocked = Some(Arc::new(|_| false));
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(move |p| clear || p[1].abs() < width));
        net.walk_map = Some(Arc::new(map));
        net.survey_sidewalk_seams(|_| true);
        net.begin_stationary_walks(true);
        assert_eq!(query(&net, -8.).unwrap().steps[0].exit_end, 2);
        net.survey_frontages([(goal, [1., 0.])]);
        for x in [-8., 8.] {
            let result = query(&net, x);
            if clear {
                assert_eq!(result.unwrap().steps[0].exit_end, 2);
            } else if width < 0.36 {
                assert!(result.is_none());
            } else {
                let path = result.unwrap();
                let expected = if width < 1. { crate::routing::PARTIAL_STOP } else { crate::routing::FRONTAGE_WAIT };
                assert_eq!(path.steps[0].exit_end, expected);
                assert!((path.steps[0].exit_arc - 12.78).abs() < 1e-6);
                assert!((path.total_length_m - (0.78 - x).abs()).abs() < 1e-6);
                assert!(query(&net, 0.75).is_none());
            }
        }
    }
}

#[test]
fn surveyed_frontage_leaves_room_for_a_shoulder_and_a_square_turn() {
    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    let door = [0., 0.];
    for narrow in [true, false] {
        let mut map = crate::navigation::WalkMap::default();
        map.elevation = Some(Arc::new(|_| 0.));
        map.blocked = Some(Arc::new(|p| p[0] >= 2. && p[1] < 0.7));
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(move |p| !narrow || p[1] < 1.4));
        net.walk_map = Some(Arc::new(map));
        net.survey_sidewalk_seams(|_| true);
        net.begin_stationary_walks(true);
        let corner = |n: &Network| n.clear_facade(door, [4., 1.], [2., 1.], [0., -1.]);
        assert_eq!(corner(&net), None);
        net.survey_frontages([(door, [0., 1.])]);
        if narrow {
            assert_eq!(corner(&net), None);
        } else {
            assert_eq!(corner(&net), Some([2., 1.28]));
        }
        assert_eq!(net.face_portal(door, [1.2, 0.5], 1.3), Some([0., 0.55]));
        assert_eq!(net.face_portal(door, [0., 1.], 1.), None);
        assert_eq!(net.face_portal(door, [0., -1.], 1.), None);
        assert_eq!(net.face_portal(door, [0.4, 0.3], 0.5), None);
        net.end_stationary_walks();
        assert_eq!(corner(&net), None);
    }
}

// The street runs across the end of a narrow passage. Its closest point
// to the door is on the wall line, not in the middle of the passage.
fn side_entry_fixture(street_x: f64, map: crate::navigation::WalkMap) -> Network {
    let (mut net, _, _, _) = crate::cafe::tests::town(9.);
    net.add(NetworkBuild {
        footways: vec![sidewalk([street_x, -8.], [street_x, 8.], ["a", "b"])],
        ..Default::default()
    });
    net.walk_map = Some(Arc::new(map));
    net.survey_sidewalk_seams(|_| true);
    net.begin_stationary_walks(true);
    net.survey_frontages([([0., 0.], [0., 1.])]);
    net
}

fn passage_floor() -> crate::navigation::WalkMap {
    let mut map = crate::navigation::WalkMap::default();
    map.elevation = Some(Arc::new(|_| 33.17));
    map.pavement = Some(Arc::new(|_| true));
    map.sidewalk = Some(Arc::new(|_| true));
    map.blocked = Some(Arc::new(|[x, z]| x.abs() < 4.5 && !(0.0..1.4).contains(&z)));
    map
}

#[test]
fn side_entry_centers_the_last_link_and_rechecks_cached_routes() {
    let mut net = side_entry_fixture(5.5, passage_floor());
    let door = [0., 0.];
    let query = |net: &Network, z: f64| {
        net.resident_search(7, [5.5, z], Some((0, z + 8.)), door).unwrap()
    };
    assert_eq!(query(&net, -4.).steps[0].exit_arc, 8.);
    assert_eq!(query(&net, -4.).steps[0].exit_arc, 8.);
    assert_eq!(net.stationary_walk_counts()[2], 1);
    assert!(net.survey_side_entry(door, 4.75));
    assert!(!net.side_entry([0.001, 0.]));
    for z in [-4., 4., 0.3] {
        let route = query(&net, z);
        let last = route.steps.last().unwrap();
        assert_eq!(last.exit_end, 2);
        assert_eq!(last.dir, if z < 0.70 { 1 } else { -1 });
        assert!((last.exit_arc - 8.70).abs() < 1e-9);
        assert!((route.total_length_m - (0.70 - z).abs()).abs() < 1e-9);
    }
    assert_eq!(net.face_portal(door, [5.5, 0.70], 5.55), Some([0., 0.70]));
    assert_eq!(net.face_portal(door, [0.1, 0.4], 0.41), None);
    assert!(!net.survey_side_entry(door, 6.01));
    assert!(!net.side_entry(door));
    assert_eq!(query(&net, -4.).steps[0].exit_arc, 8.);
    assert!(net.survey_side_entry(door, 4.75));
    net.survey_frontages([(door, [0., 1.])]);
    assert!(!net.side_entry(door));
    assert!(net.survey_side_entry(door, 4.75));
    net.walk_map = Some(Arc::new(passage_floor()));
    assert!(!net.side_entry(door));
}

#[test]
fn side_entry_requires_paving_and_clearance_across_the_passage_and_turn() {
    let door = [0., 0.];
    let mut map = passage_floor();
    map.sidewalk = Some(Arc::new(|[x, z]| !(x > 1.8 && x < 2.1 && z > 1.2)));
    assert!(map.entrance_link([0., 0.7], [4.75, 0.7]));
    let mut net = side_entry_fixture(5.5, map);
    assert!(!net.survey_side_entry(door, 4.75));
    assert!(!net.side_entry(door));

    let mut map = passage_floor();
    map.blocked = Some(Arc::new(|[x, z]| x < -0.35 && z < 0.12));
    assert!(map.entrance_link([0., 0.7], [0., 0.02]));
    let mut net = side_entry_fixture(5.5, map);
    assert!(!net.survey_side_entry(door, 4.75));

    let mut map = passage_floor();
    map.elevation = Some(Arc::new(|[x, _]| if x < 2. { 33.17 } else { 33.30 }));
    let mut net = side_entry_fixture(5.5, map);
    assert!(!net.survey_side_entry(door, 4.75));

    let mut map = passage_floor();
    map.add_barrier(&[[3., 0.1], [3.01, 0.1], [3.01, 0.3], [3., 0.3]], 0.);
    let mut net = side_entry_fixture(5.5, map);
    assert!(!net.survey_side_entry(door, 4.75));
}

#[test]
fn side_entry_rejects_the_wrong_bank_and_an_unsupported_join_beyond_the_survey() {
    let door = [0., 0.];
    let mut map = passage_floor();
    map.sidewalk = Some(Arc::new(|[x, z]| !(x > 4.8 && x < 5.1 && z > 1.2)));
    assert!(map.entrance_link([5.5, 0.7], [0., 0.7]));
    let mut net = side_entry_fixture(5.5, map);
    assert!(net.survey_side_entry(door, 4.75));
    assert!(net.resident_search(7, [5.5, 4.], Some((0, 12.)), door).is_none());

    let mut net = side_entry_fixture(-5.5, passage_floor());
    assert!(net.survey_side_entry(door, 4.75));
    assert!(net.resident_search(7, [-5.5, 4.], Some((0, 12.)), door).is_none());
}
