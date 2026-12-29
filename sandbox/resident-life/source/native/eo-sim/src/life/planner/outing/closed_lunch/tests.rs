use super::*;
use std::sync::mpsc;

fn approach() -> (LifeSim, Network) {
    approach_with_staffed_menu(false)
}

fn student_approach() -> (LifeSim, Network) {
    let (mut life, mut net) = approach();
    let mut places = life.places.all().to_vec();
    let mut employer = places[41].clone();
    employer.id = 44;
    employer.building_id = "employment".into();
    employer.door.pos = [4., 16.];
    places.push(employer);
    places[41].kind = PlaceKind::School;
    life.places = Arc::new(PlaceIndex::from_places(places));
    Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places = Some(life.places.clone());
    let c = &mut life.citizens[0];
    c.profile.age_group = AgeGroup::Adult;
    c.profile.occupation = Occupation::Student;
    c.profile.school_place = Some(41);
    c.work_place = 44;
    for block in [0, 2] {
        c.schedule[block].place_kind = PlaceKind::School;
    }
    let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
    o.catalog = life.places.clone();
    o.residents[0].workplace = c.work_place;
    o.closed_lunch.book(0, c, 0, 1, 42);
    life.set_lunch_closed(42, true).unwrap();
    (life, net)
}

#[test]
fn a_closed_student_lunch_returns_to_class_and_keeps_private_school_memory() {
    let (mut life, net) = student_approach();
    life.step_closed_lunch(&net, 12., 43200.);
    let c = &life.citizens[0];
    let id = c.id;
    let mut survey = Survey::new(&life, &net, c, 42, Some(43)).unwrap();
    let row = (0..64).find_map(|_| match survey.advance(&life, &net, c, 12., 13.) {
        std::task::Poll::Ready(rows) => rows.first().copied(),
        std::task::Poll::Pending => None,
    }).expect("supported lunch alternative");
    let (tx, rx) = mpsc::channel();
    tx.send(ChoiceResult::Selected(1)).unwrap();
    let decision = survey::test_decision(survey, row, rx);
    let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
    o.closed_lunch.trips.get_mut(&0).unwrap().phase = Phase::Decision(decision);
    life.step_closed_lunch(&net, 12., 43200.01);
    assert!(walking(&life.citizens[0], 41));
    assert!(!walking(&life.citizens[0], 44));
    assert!(life.take_outing_events().iter().any(|e| {
        e["event"] == "lunch_recovery_reply" && e["choice"] == "class" && e["place"] == 41
    }));
    let c = &mut life.citizens[0];
    c.yaw = 0.;
    assert!(life.closed_lunch_turn(0, WalkPurpose::ToPlace(41), [-1., 0.], 1. / 60.));

    // A door arrival is insufficient. Only a physically occupied class seat
    // and a corresponding contact can certify the return.
    let mut layout = crate::venues::house_layout("office", "Class", [20., 16.], [0., 1.], 0.);
    layout.kind = VenueKind::Office;
    let venue = life.venues.register(layout);
    let room = life.venues.get_mut(venue).unwrap();
    let seat = room.slots.iter_mut().find(|s| s.kind == SmartSlotKind::CafeSeat).unwrap();
    let slot = seat.id;
    let pos = seat.pos;
    seat.occupant = id;
    let c = &mut life.citizens[0];
    c.active_block = 2;
    c.pos = [pos[0], pos[2]];
    c.y = pos[1];
    c.speed = 0.;
    c.leg = CitizenLeg::InVenue {
        venue_id: venue, place_id: 41, stage: VenueStage::CafeSeated,
        nav_path: vec![], nav_idx: 0, slot_id: Some(slot), dwell_s: 30.,
        shelves_left: 0, checkout_lane: None,
    };
    life.step_closed_lunch(&net, 13., 46800.);
    let records = &life.outing_memory().unwrap().closed_lunch.records;
    assert!(!serde_json::to_value(records).unwrap()[0]["returned"].as_bool().unwrap());
    life.interactions.sync_venue(life.venues.get(venue).unwrap());
    life.step_closed_lunch(&net, 13., 46800.1);
    let records = &life.outing_memory().unwrap().closed_lunch.records;
    validate(&life, &[id], records).unwrap();
    assert!(recall(records, id, 5, 42).unwrap().contains("back to class"));
    assert!(records[0].tellable(&life, &life.citizens[0], &life.citizens[1], 4).is_none());
    let mut saved = serde_json::to_value(records).unwrap();
    assert_eq!(saved[0]["work"]["place"], 41);
    saved[0]["work"]["place"] = json!(44);
    let bad: Vec<Record> = serde_json::from_value(saved).unwrap();
    assert!(validate(&life, &[id], &bad).is_err());
}

#[test]
fn an_ordinary_closed_school_lunch_uses_the_real_school_and_rejects_a_changed_block() {
    let (mut life, net) = student_approach();
    life.disable_planner();
    assert!(life.closed_lunch_entry(&net, 0, 42, 12., 43200.));
    assert!(walking(&life.citizens[0], 41));

    let (mut life, net) = student_approach();
    life.citizens[0].schedule[2].place_id = 44;
    life.step_closed_lunch(&net, 12., 43200.);
    let state = &life.outing_memory().unwrap().closed_lunch;
    assert!(state.trips.is_empty() && state.records.is_empty());
}

fn approach_with_staffed_menu(staffed: bool) -> (LifeSim, Network) {
    let (mut life, net) = dining::tests::town_with_staffed_menu(staffed);
    // The shared survey fixture uses staffed layouts. These two rooms are
    // ordinary posted tables in the closure experiment.
    for place in [42, 43] {
        let venue = life
            .venues
            .by_building(&life.places.get(place).unwrap().building_id)
            .unwrap();
        let room = life.venues.get_mut(venue).unwrap();
        room.counter = None;
        room.cafe = None;
    }
    life.set_lunch_disruptions(true).unwrap();
    let c = &mut life.citizens[0];
    c.materialized = true;
    c.active_block = 1;
    c.pos = [44., 14.];
    c.speed = 0.;
    c.held_prop = HeldPropKind::None;
    c.leg = CitizenLeg::Walking {
        purpose: WalkPurpose::ToPlace(42),
        goal: [44., 16.],
        route: None,
        step_idx: 0,
        footway: 0,
        arc: 44.,
        dir: 1,
        crossing_leg: None,
        kerb_wait: None,
    };
    let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
    o.day_offset = 4;
    o.residents[0].active = Some((0, 1, 42));
    o.closed_lunch.book(0, c, 0, 1, 42);
    (life, net)
}

#[test]
fn unstaffed_table_service_can_admit_its_opening_worker_before_the_first_sale() {
    let (mut life, net) = approach_with_staffed_menu(true);
    let venue = life.fitted_cafe(0).unwrap().id;
    let c = &mut life.citizens[0];
    c.work_place = 0;
    c.profile.age_group = AgeGroup::Adult;
    c.profile.is_unhoused = false;
    c.schedule[1].is_cashier_shift = true;
    let id = c.id;
    assert!(closed(&life, 0, 12.));
    assert!(life.cafe_employee_entry(0, 0, 12.));
    assert!(!life.cafe_employee_entry(0, 42, 12.));
    assert!(!life.cafe_employee_entry(0, 0, 11.99));
    assert!(!life.cafe_employee_entry(0, 0, 13.));
    assert!(!life.closed_lunch_entry(&net, 0, 0, 12., 43200.));
    assert!(!life.table_service_staffed(venue, 12.));
    assert!(!life.table_ordered(id, venue));
    life.citizens[0].schedule[1].is_cashier_shift = false;
    assert!(!life.cafe_employee_entry(0, 0, 12.));
    assert!(life.closed_lunch_entry(&net, 0, 0, 12., 43200.));
}

#[test]
fn unstaffed_table_service_is_discovered_only_at_its_door() {
    let (mut life, net) = approach_with_staffed_menu(true);
    let venue = life.fitted_cafe(0).unwrap().id;
    assert!(!life.table_service_staffed(venue, 12.));
    let c = &mut life.citizens[0];
    c.leg = CitizenLeg::Walking {
        purpose: WalkPurpose::ToPlace(0), goal: [32., 16.], route: None,
        step_idx: 0, footway: 0, arc: 44., dir: -1, crossing_leg: None, kerb_wait: None,
    };
    let outings = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
    outings.residents[0].active = Some((0, 1, 0));
    outings.closed_lunch.book(0, c, 0, 1, 0);
    life.step_closed_lunch(&net, 12., 43200.);
    assert!(life.outing_memory().unwrap().closed_lunch.records.is_empty());
    life.citizens[0].pos = [32., 14.];
    life.step_closed_lunch(&net, 12., 43200.1);
    assert!(life.hold_closed_lunch(0));
    assert_eq!(life.outing_memory().unwrap().closed_lunch.records.len(), 1);
    assert!(!life.table_ordered(life.citizens[0].id, venue));
}

#[test]
fn recovery_cannot_book_an_unstaffed_alternative() {
    let (mut life, net) = approach_with_staffed_menu(true);
    life.set_lunch_closed(42, true).unwrap();
    life.step_closed_lunch(&net, 12., 43200.);
    let c = &life.citizens[0];
    let mut survey = Survey::new(&life, &net, c, 42, Some(0)).unwrap();
    let options = (0..64).find_map(|_| match survey.advance(&life, &net, c, 12., 13.) {
        std::task::Poll::Ready(rows) => Some(rows),
        std::task::Poll::Pending => None,
    }).unwrap();
    assert!(options.is_empty());
    let record = &life.outing_memory().unwrap().closed_lunch.records[0];
    assert!(serde_json::to_value(record).unwrap()["alternative"].is_null());
    assert!(!life.table_ordered(c.id, life.fitted_cafe(0).unwrap().id));
}

#[test]
fn a_closed_sign_stops_only_the_booked_diner_and_survives_as_private_memory() {
    let (mut life, net) = approach();
    let id = life.citizens[0].id;
    assert!(!life.lunch_closed(42));
    life.step_closed_lunch(&net, 12., 43200.);
    assert!(!life.hold_closed_lunch(0));
    life.set_lunch_closed(42, true).unwrap();
    life.citizens[0].pos[0] = 40.;
    life.step_closed_lunch(&net, 12., 43200.);
    assert!(!life.hold_closed_lunch(0));
    life.citizens[0].pos[0] = 44.;
    life.citizens[0].speed = 1.;
    life.step_closed_lunch(&net, 12., 43200.);
    assert!(life.hold_closed_lunch(0));
    life.step_closed_lunch(&net, 12., 43200.);
    let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
    assert!(matches!(o.closed_lunch.trips[&0].phase, Phase::Brake));
    let records = &o.closed_lunch.records;
    assert_eq!(records.len(), 1);
    validate(&life, &[id], records).unwrap();
    let mut corrupted = serde_json::to_value(records).unwrap();
    corrupted[0]["notice"] = json!([0., 0.]);
    let bad: Vec<Record> = serde_json::from_value(corrupted).unwrap();
    assert!(validate(&life, &[id], &bad).is_err());
    assert!(recall(records, id, 4, 42).is_none());
    assert!(recall(records, id, 5, 42).unwrap().contains("1 day(s) ago"));
    assert!(matches!(observation(records, id, 5, 42),
        Some((_, memory::Observation::ClosedHere, 1, false))));
    assert!(observation(records, id + 1, 5, 42).is_none());
    assert!(recall(records, id, 5, 43).is_none());
    assert!(recall(records, id + 1, 5, 42).is_none());
    assert!(recall(records, id, 12, 42).is_none());
    let (other, _) = approach();
    assert!(!other.lunch_closed(42));
}

#[test]
fn an_ordinary_guest_cannot_enter_a_closed_room_or_drop_a_paid_prop() {
    let (mut life, net) = approach();
    life.disable_planner();
    life.set_lunch_closed(42, true).unwrap();
    assert!(life.posted_meal(42).is_none());
    let before = life.citizens[0].pos;
    life.citizens[0].held_prop = HeldPropKind::GroceryBag;
    assert!(life.closed_lunch_entry(&net, 0, 42, 12., 43200.));
    assert_eq!(life.citizens[0].held_prop, HeldPropKind::GroceryBag);
    assert!(walking(&life.citizens[0], 42));
    life.citizens[0].held_prop = HeldPropKind::None;
    assert!(life.closed_lunch_entry(&net, 0, 42, 12., 43200.));
    assert!(walking(&life.citizens[0], 41));
    assert_eq!(life.citizens[0].pos, before);
    life.set_lunch_closed(42, false).unwrap();
    assert!(life.posted_meal(42).is_some());
}

#[test]
fn changing_destination_on_the_sidewalk_does_not_supply_a_briefcase() {
    for held in [HeldPropKind::None, HeldPropKind::Briefcase, HeldPropKind::GroceryBag] {
        let (mut life, net) = approach();
        let id = life.citizens[0].id;
        assert!(life.daily_resident(id));
        let before = life.citizens[0].pos;
        life.citizens[0].held_prop = held;
        let door = life.places.get(41).unwrap().door.pos;
        life.begin_trip_to(&net, 0, 41, PlaceKind::Workplace, door);
        assert!(walking(&life.citizens[0], 41));
        assert_eq!(life.citizens[0].pos, before);
        assert_eq!(life.citizens[0].held_prop, held);
    }
}

#[test]
fn a_buffered_result_is_rechecked_from_the_same_feet_before_dispatch() {
    let (mut life, net) = approach();
    life.set_lunch_closed(42, true).unwrap();
    life.step_closed_lunch(&net, 12., 43200.);
    let c = &life.citizens[0];
    let mut survey = Survey::new(&life, &net, c, 42, Some(43)).unwrap();
    let row = (0..64)
        .find_map(|_| match survey.advance(&life, &net, c, 12., 13.) {
            std::task::Poll::Ready(rows) => Some(rows[0]),
            std::task::Poll::Pending => None,
        })
        .expect("survey did not settle");
    let (tx, rx) = mpsc::channel();
    tx.send(ChoiceResult::Selected(0)).unwrap();
    let decision = survey::test_decision(survey, row, rx);
    let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
    o.closed_lunch.trips.get_mut(&0).unwrap().phase = Phase::Decision(decision);
    life.step_closed_lunch(&net, 12., 43200.01);
    life.set_lunch_closed(43, true).unwrap();
    for tick in 2..=20 {
        life.step_closed_lunch(&net, 12., 43200. + f64::from(tick) / 60.);
    }
    assert!(walking(&life.citizens[0], 41));
    assert!(!life.lunch_recovery_pending());
    assert_eq!(life.citizens[0].pos, [44., 14.]);
    assert_eq!(life.resident_balance_cents(life.citizens[0].id), Some(900));
}
