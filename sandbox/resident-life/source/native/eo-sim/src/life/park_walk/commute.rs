//! Exercise the same archive boundary with two independently owned modes.
use super::*;
use travel_choice::Mode;

pub(in crate::life) fn schedule(life: &mut LifeSim) {
    // The base town includes an autonomous cafe at [0.4, 0.0]. This fixture
    // models a residential street and an office, without a second destination.
    life.venues = crate::venues::VenueRegistry::new();
    configure_schedule(life);
}

fn configure_schedule(life: &mut LifeSim) {
    let c = &mut life.citizens[0];
    c.profile.age_group = AgeGroup::Adult;
    c.profile.is_unhoused = false;
    c.profile.child_id = None;
    c.dog = None;
    c.held_prop = HeldPropKind::None;
    c.home_place = 1;
    c.work_place = 41;
    c.active_block = 0;
    c.cruise_speed = 1.2;
    let block = |start_hour, place_id, place_kind| ScheduleBlock {
        start_hour,
        place_id,
        place_kind,
        is_cashier_shift: false,
        is_dog_walk: false,
    };
    c.schedule = vec![
        block(0., 1, PlaceKind::Home),
        block(8., 41, PlaceKind::Workplace),
        block(18., 1, PlaceKind::Home),
    ];
    life.enable_routines = true;
    life.enable_travel_choices();
    life.enable_planner(crate::world_mind::WorldMindConfig::with_endpoint(
        "http://127.0.0.1:17838/v1/chat/completions",
    ))
    .unwrap();
    life.planner_limits(0, 10.);
}

fn station(life: &LifeSim) -> (u32, P2) {
    let c = &life.citizens[0];
    if let Some(car) = &c.owned_car {
        assert!(life.cycle_report().is_none());
        assert_eq!(car.current_stall, car.home_stall);
        assert_eq!(life.stalls.claimed_stall_ids().len(), 1);
        (car.vehicle_id, car.pos)
    } else {
        let bike = life.cycle_report().unwrap();
        assert_eq!(bike.owner, c.id);
        assert_eq!(bike.phase, "parked_home");
        assert!(life.stalls.claimed_stall_ids().is_empty());
        (bike.bike, [bike.position[0], bike.position[2]])
    }
}

pub(in crate::life) fn round_trip(fixture: impl Fn() -> (Network, LifeSim), mode: Mode) {
    let (net, mut life) = fixture();
    let id = life.citizens[0].id;
    let path = std::env::temp_dir().join(format!(
        "eo-commute-{}-{:?}.json",
        std::process::id(),
        std::thread::current().id(),
    ));
    life.begin_resident_day(&[id], None, 0.).unwrap();
    assert!(life.set_cafe_balance(id, 731));
    let (vehicle, home) = station(&life);
    life.save_resident_memory(&path).unwrap();
    let prior = std::fs::read(&path).unwrap();
    let transport = if mode == Mode::Bike { "bicycle" } else { "car" };
    let fleet = Fleet::default();
    for (hour, dest) in [(8., 41), (18., 1)] {
        let mut moving = false;
        let mut arrived = false;
        // Establish the preceding clock tick before each schedule boundary.
        for tick in -1..7200 {
            let time = hour * 3600. + tick as f64 / 60.;
            life.step(&net, &fleet, [0., 0.], time / 3600., time, 1. / 60., &[]);
            let c = &life.citizens[0];
            let driving = matches!(c.leg, CitizenLeg::Driving { .. })
                || life.cycle_report().is_some_and(|r| r.riding);
            if driving && !moving {
                moving = true;
                let err = life.save_resident_memory(&path).unwrap_err();
                assert!(err.to_string().contains(transport), "{err}");
            }
            if matches!(c.leg, CitizenLeg::InsidePortal { place_id, macro_dest: None, .. } if place_id == dest)
            {
                arrived = true;
                break;
            }
        }
        assert!(
            moving && arrived,
            "dest={dest} choice={:?} bike={:?} park={:?} feet={:?}",
            life.travel_choice_report(id),
            life.cycle_report(),
            life.park_walk_report(id),
            life.citizens[0].pos
        );
        let choice = life.travel_choice_report(id).unwrap();
        assert_eq!(choice.destination, dest);
        assert_eq!(choice.applied, Some(mode));
        assert_eq!(choice.decision.reason, "lowest_adjusted_cost");
        assert!(choice.decision.walk.estimate.is_some());
        if dest == 41 {
            let err = life.save_resident_memory(&path).unwrap_err();
            assert!(err.to_string().contains(transport), "{err}");
            assert_eq!(std::fs::read(&path).unwrap(), prior);
        }
    }
    let (returned, parked) = station(&life);
    assert_eq!(returned, vehicle);
    assert!(distance(parked, home) <= 0.015);
    assert!(life.transport_home(&life.citizens[0]));
    assert_eq!(
        life.cycle_report()
            .map_or(life.stats.drive_legs_completed as usize, |r| r.completed),
        2
    );
    life.save_resident_memory(&path).unwrap();
    let (_, mut fresh) = fixture();
    fresh.begin_resident_day(&[id], Some(&path), 0.).unwrap();
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(saved["resident_calendar"]["day"], 0);
    assert_eq!(fresh.resident_date(0., 0.), 1);
    assert_eq!(fresh.resident_balance_cents(id), Some(731));
    assert_eq!(station(&fresh), (vehicle, home));
    assert!(fresh.transport_home(&fresh.citizens[0]));
    assert!(fresh.travel_choice_report(id).is_none());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn pending_commute_survives_an_unreachable_cafe_offer() {
    let (net, mut life) = super::tests::street_with_loop(true);
    life.enable_surveyed_driving(Arc::new(|_| Some(0.)), Arc::new(|_| Some(0.))).unwrap();
    configure_schedule(&mut life);
    let c = &life.citizens[0];
    let id = c.id;
    let work = c.work_place;
    let vehicle = c.owned_car.as_ref().unwrap().vehicle_id;
    let work_door = life.places.get(work).unwrap().door.pos;
    let cafe = life.fitted_cafe(c.favorite_cafe).unwrap();
    let cafe_door = [cafe.door_center[0], cafe.door_center[2]];
    assert!(!net.walk_map.as_ref().unwrap().street_support(cafe_door));
    life.begin_resident_day(&[id], None, 0.).unwrap();
    assert!(life.set_cafe_balance(id, 731));
    let fleet = Fleet::default();
    let mut arrived = false;
    let mut moved = false;
    for tick in 0..7200 {
        let time = 8. * 3600. + tick as f64 / 60.;
        life.step(&net, &fleet, [0., 0.], time / 3600., time, 1. / 60., &[]);
        let c = &life.citizens[0];
        if tick == 0 {
            let choice = life.travel_choice_report(id).unwrap();
            let scan = life.cafe_diagnostics().candidates;
            assert_eq!(choice.applied, None);
            assert_eq!(choice.decision.walk.status, "proposal");
            assert_eq!(choice.decision.car.status, "verified");
            assert_eq!(life.pending_exit(id), Some((work, work_door)),
                "lost work goal during offer: {scan:?} cafe={:?} return={:?} park={:?}",
                life.cafe_decision(id), life.after_exit.get(&id), life.park_walk_report(id));
            assert!(scan.venues > 0 && scan.occupied > 0, "no committed-departure refusal: {scan:?}");
        }
        assert!(!life.cafe_active(id) && !life.after_exit.contains_key(&id),
            "unsupported detour at tick {tick}: {:?} {:?}", life.cafe_decision(id), life.pending_exit(id));
        assert_eq!(c.owned_car.as_ref().unwrap().vehicle_id, vehicle);
        moved |= c.speed > 0.;
        if matches!(c.leg, CitizenLeg::InsidePortal { place_id, macro_dest: None, .. } if place_id == work) {
            arrived = true;
            break;
        }
    }
    let choice = life.travel_choice_report(id).unwrap();
    let c = &life.citizens[0];
    assert!(moved && arrived && distance(c.pos, work_door) <= 0.30,
        "work arrival failed: choice={choice:?} feet={:?} park={:?} pending={:?} cafe={:?}",
        c.pos, life.park_walk_report(id), life.pending_exit(id), life.cafe_diagnostics());
    assert_eq!(choice.destination, work);
    let car = c.owned_car.as_ref().unwrap();
    let stall = life.stalls.get(car.current_stall.unwrap()).unwrap();
    assert!(car.parked && car.pos == stall.pos);
    assert_eq!(stall.status, StallStatus::Occupied { citizen_id: id, vehicle_id: vehicle });
    assert_eq!(life.stalls.claimed_stall_ids().len(), 1);
    match choice.applied {
        Some(Mode::Car) => {
            assert!(choice.decision.car.estimate.is_some());
            assert_eq!(life.stats.drive_legs_completed, 1);
            assert_eq!(life.park_walk_report(id).unwrap().phase, "threshold");
        }
        Some(Mode::Walk) => {
            assert!(choice.decision.walk.estimate.is_some());
            assert_eq!(car.current_stall, car.home_stall);
            assert_eq!(life.stats.drive_legs_completed, 0);
        }
        other => panic!("unexpected commute {other:?}: {choice:?}"),
    }
    assert_eq!(life.resident_balance_cents(id), Some(731));
}
