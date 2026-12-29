use super::*;
use crate::interaction::DoorLeaf;

// The ordinary day loop owns the schedule, player obstacle, interior leg and
// street transition. Start on the last part of an actual fitted chair exit.
fn crossing() -> (Network, LifeSim, VenueId, Vec<[f64; 3]>) {
    let (net, mut life, _, frame) = crate::cafe::tests::town(9.);
    life.enable_cafe_life = true;
    life.citizens.truncate(1);
    let mut room = crate::cafe::tests::record();
    room.fit_entry(1., 0.2).unwrap();
    let [left, right, front, back, height] = room.solid[0];
    room.counter_geometry = crate::interaction::CounterGeometry::measure(
        &room,
        frame.mirrored,
        [[[left, height, front], [right, height, front], [left, height, back]]],
    );
    room.service_floor = vec![
        [0.7955, 1.2641, 3.345, 3.755, 0.94],
        [-1.4414, -0.9586, 3.9771, 4.4628, 0.75],
        [-2.16, 1.81, 4.506, 5.256, 1.06],
    ];
    let mut layout = room.layout("cafe", "Corner cafe", &frame);
    layout.fit_service().unwrap();
    let venue = life.venues.register(layout);
    assert!(life.require_scheduled_cafe_staff(0));
    // Enable the controller before placing the exiting walker. This is an
    // existing departure, not a new guest admitted by a cold mode switch.
    life.sync_cafe_mode(0.);
    let v = life.venues.get(venue).unwrap();
    let route = v.slots.iter()
        .filter(|s| s.kind == SmartSlotKind::CafeSeat)
        .map(|s| v.find_path(s.pos, v.entrance_outside))
        .find(|p| v.surveyed_exit(p))
        .expect("no fitted chair exit");
    let c = &mut life.citizens[0];
    c.materialized = true;
    c.dog = None;
    c.held_prop = HeldPropKind::None;
    c.pos = [v.entrance_inside[0], v.entrance_inside[2]];
    c.y = v.floor_y;
    c.yaw = v.door_normal[0].atan2(v.door_normal[1]);
    c.speed = 0.;
    c.cruise_speed = 1.2;
    c.work_place = 41;
    c.active_block = 0;
    let home = ScheduleBlock {
        start_hour: 0.,
        place_id: c.home_place,
        place_kind: PlaceKind::Home,
        is_cashier_shift: false,
        is_dog_walk: false,
    };
    let work = ScheduleBlock {
        start_hour: 9. + 2. / 3600.,
        place_id: 41,
        place_kind: PlaceKind::Workplace,
        ..home
    };
    c.schedule = vec![
        home,
        work,
        ScheduleBlock { start_hour: 9. + 3. / 3600., ..home },
        ScheduleBlock { start_hour: 9. + 4. / 3600., ..work },
    ];
    c.leg = CitizenLeg::InVenue {
        venue_id: venue,
        place_id: 0,
        stage: VenueStage::ExitVenue,
        nav_path: route.clone(),
        nav_idx: route.len() - 2,
        slot_id: None,
        dwell_s: 0.,
        shelves_left: 0,
        checkout_lane: None,
    };
    (net, life, venue, route)
}

#[test]
fn two_schedule_changes_and_a_brief_clearance_keep_the_blocked_exit() {
    for hz in [30, 60, 120] {
        let (net, mut life, venue, route) = crossing();
        let fleet = Fleet::default();
        let player = *route.last().unwrap();
        let focus = [player[0], player[2]];
        let id = life.citizens[0].id;
        let home = life.citizens[0].home_place;
        let dt = 1. / f64::from(hz);
        let mut planted = None;
        let mut departed = false;
        for tick in 0..10 * hz {
            let time = f64::from(tick) * dt;
            // A missing sample for 100 ms must not start a step through
            // the player. The second real appointment is still pending.
            let brief_gap = (3 * hz..3 * hz + hz / 10).contains(&tick);
            life.player_pos = (tick < 5 * hz && !brief_gap).then_some(player);
            let before = life.citizens[0].pos;
            let speed = life.citizens[0].speed;
            life.step(&net, &fleet, focus, 9. + time / 3600., time, dt, &[]);
            let c = &life.citizens[0];
            let stride = (c.pos[0] - before[0]).hypot(c.pos[1] - before[1]);
            assert!(stride <= 1.02 * dt + 1e-7, "{hz} Hz tick {tick}");
            assert!((c.speed - speed).abs() <= (3.5 * dt).max(0.07) + 1e-6);
            if tick < 5 * hz {
                assert!(matches!(&c.leg, CitizenLeg::InVenue {
                    venue_id, stage: VenueStage::ExitVenue, nav_path, ..
                } if *venue_id == venue && nav_path == &route));
                assert!((c.pos[0] - focus[0]).hypot(c.pos[1] - focus[1]) >= 0.97 - 1e-6);
                if tick == 2 * hz {
                    assert!(life.waiting_for_player(id).is_some());
                    planted = Some((c.pos, c.gait));
                }
                if let Some((feet, gait)) = planted {
                    assert_eq!(c.pos, feet);
                    assert_eq!(c.gait, gait);
                    assert_eq!(c.speed, 0.);
                    let expected = if (3 * hz..4 * hz).contains(&tick) { home } else { 41 };
                    assert_eq!(life.after_exit[&id].0, expected);
                }
            } else if matches!(c.leg, CitizenLeg::Walking {
                purpose: WalkPurpose::ToPlace(41), ..
            }) {
                assert_eq!(c.pos, focus);
                assert!(!life.after_exit.contains_key(&id));
                assert!(life.waiting_for_player(id).is_none());
                departed = true;
                break;
            }
        }
        assert!(departed, "latest appointment was lost at {hz} Hz");
    }
}

#[test]
fn blocked_leaf_cannot_pull_a_walker_into_a_player_at_the_latch() {
    for hz in [30, 60, 120] {
        let (net, mut life, venue, route) = crossing();
        let fleet = Fleet::default();
        let v = life.venues.get(venue).unwrap();
        let [x, y, z] = v.door_center;
        let [nx, nz] = v.door_normal;
        let latch = [x + 0.36 * nz, y + 1., z - 0.36 * nx];
        let mut leaf = DoorLeaf {
            latch,
            closed_latch: latch,
            normal: [nx, 0., nz],
            clearance: 0.,
            pulls_out: false,
            locked: false,
            blocked: true,
        };
        // The player stands just outside the free edge. The nominal grip
        // stance is only 0.89 m from them, inside the 0.92 m walking gap.
        let player = [x + 0.21 * nz + 0.42 * nx, y, z - 0.21 * nx + 0.42 * nz];
        let focus = [player[0], player[2]];
        let initial = life.citizens[0].pos;
        assert!((initial[0] - focus[0]).hypot(initial[1] - focus[1]) > 0.97);
        let dt = 1. / f64::from(hz);
        for tick in 0..3 * hz {
            if tick == hz {
                leaf.blocked = false;
                leaf.clearance = 0.9;
            }
            life.interactions.present_door(venue, Some(leaf));
            life.player_pos = Some(player);
            let time = f64::from(tick) * dt;
            life.step(&net, &fleet, focus, 9. + time / 3600., time, dt, &[]);
            let c = &life.citizens[0];
            let gap = (c.pos[0] - focus[0]).hypot(c.pos[1] - focus[1]);
            assert!(gap >= 0.92 - 1e-6, "{hz} Hz tick {tick}: {gap} m at the latch");
            assert!(matches!(&c.leg, CitizenLeg::InVenue {
                stage: VenueStage::ExitVenue, nav_path, ..
            } if nav_path == &route));
            if tick < hz {
                assert_eq!(c.pos, initial, "stepped aside toward a blocked handle at {hz} Hz");
                assert!(life.waiting_for_player(c.id).is_some());
            }
            if tick >= 2 * hz {
                assert_eq!(c.speed, 0.);
                assert!(life.waiting_for_player(c.id).is_some());
            }
        }
    }
}
