use super::*;
use crate::{behavior::CitizenDrives, venues::{SlotSpec, house_layout}, vehicles::Fleet};
use std::sync::mpsc;

const HOUR: f64 = 16.8;
const TIME: f64 = HOUR * 3600.;
const DEPART: f64 = 17. * 3600.;
const PRICE: u32 = 475;

// Use the ordinary office/market/home fixture. Commission one counter-free
// pickup case with the same physical geometry used by the native pickup tests.
fn fixture(school: bool) -> (LifeSim, Network, PlaceId, VenueId) {
    let (mut life, mut net) = after_work::tests::fixture(false);
    let id = life.citizens[0].id;
    let mut places = life.places.all().to_vec();
    let mut site = places[42].clone();
    site.id = places.len() as u32;
    site.building_id = "pickup".into();
    site.door.pos = [27., 16.];
    site.centroid = site.door.pos;
    let place = site.id;
    let [x, z] = site.door.pos;
    let mut room = house_layout(&site.building_id, "Lunch", site.door.pos, site.door.normal, 0.);
    room.kind = VenueKind::Cafe;
    let slot = |kind, dx, dz, heading| SlotSpec {
        kind, pos: [x + dx, 0., z + dz], heading, group: 0, queue_order: 0, duration_s: 300.,
    };
    room.slots = vec![
        slot(SmartSlotKind::CafeSeat, -1.5, -4.15, std::f64::consts::PI),
        slot(SmartSlotKind::CafeSeat, 1.5, -4.15, std::f64::consts::PI),
        slot(SmartSlotKind::ShelfBrowseSlot, -1.65, -1.1, 0.),
        slot(SmartSlotKind::CheckoutQueueSlot, 1.65, -1.1, -std::f64::consts::FRAC_PI_2),
    ];
    places.push(site);
    let venue = life.venues.register(room);
    let c = &mut life.citizens[0];
    // The shared fixture installs a workplace schedule on a generated
    // resident. This scenario needs a housed adult with an assigned shift.
    c.profile.is_unhoused = false;
    c.profile.occupation = Occupation::OfficeWorker;
    c.schedule.remove(2);
    c.schedule[2].start_hour = 20.;
    if school {
        // Retain the generated workplace as a separate, unused address.
        let mut classroom = places[41].clone();
        classroom.id = places.len() as PlaceId;
        classroom.kind = PlaceKind::School;
        places[41].building_id = "unused-workplace".into();
        c.profile.occupation = Occupation::Student;
        c.profile.school_place = Some(classroom.id);
        c.schedule[0].place_id = classroom.id;
        c.schedule[0].place_kind = PlaceKind::School;
        let CitizenLeg::InVenue { venue_id, place_id, stage, slot_id: Some(slot), .. } = &mut c.leg
            else { panic!("missing station") };
        *place_id = classroom.id;
        places.push(classroom);
        let chair = &mut life.venues.get_mut(*venue_id).unwrap().slots[*slot as usize];
        chair.kind = SmartSlotKind::CafeSeat;
        c.y = chair.pos[1];
        *stage = VenueStage::CafeSeated;
        life.interactions.sync_venue(life.venues.get(*venue_id).unwrap());
    }
    life.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
    Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places = Some(life.places.clone());
    for (chair, dx) in [(0, -1.5), (1, 1.5)] {
        life.register_table_meal(venue, chair, [x + dx, 0.79, z - 4.57], PRICE).unwrap();
    }
    life.register_lunch_pickup(venue, 2, [x - 1.65, 1.012, z - 0.66], 1).unwrap();
    life.enable_take_home();
    let home = life.venues.by_building(&life.places.get(1).unwrap().building_id).unwrap();
    let prep = &life.venues.get(home).unwrap().slots[2];
    let (sin, cos) = prep.heading.sin_cos();
    let counter = [prep.pos[0] + 0.52*sin - 0.42*cos, 0.926, prep.pos[2] + 0.52*cos + 0.42*sin];
    life.register_home_storage(home, 2, counter).unwrap();
    // The shared fixture starts with a delivered basket. restore_household
    // deliberately refuses to replace an existing ledger. Start a fresh
    // test household instead of trying to overwrite its purchase history.
    life.households = Default::default();
    life.set_households(&[id], 1600, 625).unwrap();
    assert_eq!(life.household(id).unwrap().pantry, 0);
    life.behavior.restore_drives(id, CitizenDrives { hunger: 0.71, ..Default::default() });
    assert!(life.set_cafe_balance(id, 541));
    life.set_outing_residents(&[id]).unwrap();
    assert_eq!(life.basket_blocker(&life.citizens[0], life.citizens[0].schedule[1]),
        Some("basket_unaffordable"));
    let c = &life.citizens[0];
    let r = Receipt::new(c, 1, 0).expect("assigned origin, grocery block and home");
    assert!(station(&life, c, r), "missing occupied origin");
    assert!(life.daily_drives(id).is_some_and(|d| d.hunger >= HUNGER), "missing hunger");
    assert_eq!(c.held_prop, HeldPropKind::None);
    assert!(!life.resident_interrupted(id) && !life.is_boarding(id) && !life.cafe_active(id));
    assert!(!life.meal_in_progress(id) && !life.lunch_pickup_active(id) && life.kitchen_action(id).is_none());
    assert!(life.pending_exit(id).is_none() && !life.after_exit.contains_key(&id));
    assert!(!c.rest_hours().includes(HOUR) && !c.rest_hours().includes(17.));
    assert!(c.cruise_speed >= 0.5);
    assert!(eligible(&life, c, r, HOUR), "resident is unavailable for a budget meal");
    assert_eq!(life.posted_meal(place), Some((PRICE, 1)));
    assert!(quote(&life, &net, place, 17., 541).is_some(), "missing affordable pickup");
    assert!(usable(&life, &net, r.origin) && usable(&life, &net, r.home));
    let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
    assert!(o.accepting && Arc::ptr_eq(&o.catalog, &life.places));
    assert!(o.residents[0].matches(c) && !o.on_social_trip(id) && o.leisure_departure(id).is_none());
    let origin = life.places.get(r.origin).unwrap().door.pos;
    assert!(life.places.places_of_kind_in_radius(PlaceKind::Restaurant, origin[0], origin[1], SEARCH_RADIUS)
        .contains(&place));
    (life, net, place, venue)
}

fn offer(life: &mut LifeSim, net: &Network) -> Plan {
    life.set_budget_meals(true).unwrap();
    let mut planner = life.planner.take().unwrap();
    let o = planner.outings.as_mut().unwrap();
    let mut budget = std::mem::take(&mut o.budget);
    let mut survey = budget.discover(o, life, net, HOUR, TIME).unwrap();
    assert!(budget.discover(o, life, net, HOUR, TIME + 1.).is_none());
    for _ in 0..256 {
        match survey.advance(life, net) {
            Poll::Pending => continue,
            Poll::Ready(true) => {
                assert!(survey.plan.lengths.iter().all(|&m| m > 0.));
                o.budget = budget;
                life.planner = Some(planner);
                return survey.plan;
            }
            Poll::Ready(false) => panic!("missing supported route"),
        }
    }
    panic!("survey did not terminate")
}

fn answer(life: &mut LifeSim, net: &Network, plan: Plan, result: ChoiceResult, delay_s: f64) {
    let (tx, reply) = mpsc::channel();
    tx.send(result).unwrap();
    let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
    o.budget.pending = Some(Work::Asking(Request {
        plan, reply, _owner: Arc::new(()), sent: Instant::now(), requested: TIME,
    }));
    assert!(life.budget_meal_pending());
    life.step_budget_meals(net, HOUR + delay_s/3600., TIME + delay_s);
    assert!(!life.budget_meal_pending());
}

#[test]
fn disabled_or_ineligible_never_creates_a_meal() {
    let (mut life, net, _, _) = fixture(true);
    let id = life.citizens[0].id;
    life.step_budget_meals(&net, HOUR, TIME);
    assert!(!life.budget_meal_pending());
    assert!(life.budget_meal_target(&net, 0, 1, 17., DEPART).is_none());
    life.set_budget_meals(true).unwrap();
    assert!(life.set_cafe_balance(id, PRICE - 1));
    life.step_budget_meals(&net, HOUR, TIME);
    let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
    assert!(o.budget.issued.is_empty());
    assert!(life.set_cafe_balance(id, 541));
    life.behavior.restore_drives(id, CitizenDrives { hunger: 0.2, ..Default::default() });
    life.step_budget_meals(&net, HOUR, TIME + 1.);
    let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
    assert!(o.budget.issued.is_empty());
}

#[test]
fn an_unsupported_return_path_cannot_authorize_a_one_way_meal() {
    let (mut life, mut net, _, _) = fixture(false);
    life.set_budget_meals(true).unwrap();
    // Only the return toward the home door crosses this strip.
    Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().sidewalk =
        Some(Arc::new(|[x, _]| !(12. ..16.).contains(&x)));
    let planner = life.planner.as_ref().unwrap();
    let o = planner.outings.as_ref().unwrap();
    let mut budget = Budget { enabled: true, ..Budget::default() };
    let mut survey = budget.discover(o, &life, &net, HOUR, TIME).unwrap();
    for _ in 0..256 {
        if let Poll::Ready(ok) = survey.advance(&life, &net) {
            assert!(!ok);
            assert_eq!(survey.leg, 1);
            assert!(survey.plan.lengths[0] > 0.);
            return;
        }
    }
    panic!("unsupported return did not terminate");
}

#[test]
fn decline_abstention_timeout_and_changed_facts_leave_home_in_charge() {
    for (answer_kind, delay) in [
        (ChoiceResult::Selected(1), 1.), (ChoiceResult::Abstained, 1.),
        (ChoiceResult::Selected(0), 60.), (ChoiceResult::Late, 1.),
    ] {
        let (mut life, net, _, _) = fixture(false);
        let plan = offer(&mut life, &net);
        answer(&mut life, &net, plan, answer_kind, delay);
        assert_eq!(life.budget_meal_target(&net, 0, 1, 17., DEPART), None);
        assert_eq!(life.resident_balance_cents(life.citizens[0].id), Some(541));
    }
    for change in 0..4 {
        let (mut life, net, place, _) = fixture(false);
        let plan = offer(&mut life, &net);
        answer(&mut life, &net, plan, ChoiceResult::Selected(0), 1.);
        let id = life.citizens[0].id;
        match change {
            0 => { assert!(life.set_cafe_balance(id, PRICE - 1)); }
            1 => { life.set_lunch_closed(place, true).unwrap(); }
            2 => life.citizens[0].pos[0] += 0.10,
            _ => life.citizens[0].schedule[2].start_hour += 0.01,
        }
        let wallet = life.resident_balance_cents(id);
        assert_eq!(life.budget_meal_target(&net, 0, 1, 17., DEPART), None);
        assert_eq!(life.resident_balance_cents(id), wallet);
        let events = life.take_outing_events();
        let cancels: Vec<_> = events.iter().filter(|e| e["event"] == "budget_cancel").collect();
        assert_eq!(cancels.len(), 1);
        assert_eq!(cancels[0]["reason"], [
            "wallet_changed", "closed", "origin_unoccupied", "resident_or_schedule_changed",
        ][change]);
    }
}

#[test]
fn schedule_dispatch_keeps_the_accepted_meal_across_a_fractional_boundary() {
    // The observed student transition occurred 1.166 ms before the exact
    // block time. Preserve that phase on this fixture's 17:00 clock.
    let dt = 1. / 60.;
    let (mut life, net, place, venue) = fixture(true);
    let id = life.citizens[0].id;
    let focus = life.citizens[0].pos;
    life.citizens[0].schedule[1].start_hour = 17. + 0.001166 / 3600.;
    let plan = offer(&mut life, &net);
    answer(&mut life, &net, plan, ChoiceResult::Selected(0), 1.);
    let fleet = Fleet::default();
    let before = DEPART - dt;
    life.step(&net, &fleet, focus, before / 3600., before, dt, &[]);
    assert_eq!(life.citizens[0].active_block, 0);
    assert_eq!(life.budget_meal_goal(0, before / 3600., before), None);

    for time in [DEPART, DEPART + dt] {
        let hour = time / 3600.;
        life.step(&net, &fleet, focus, hour, time, dt, &[]);
        assert_eq!(life.citizens[0].active_block, 1);
        assert_eq!(life.budget_meal_goal(0, hour, time), Some(place));
    }
    let events = life.take_outing_events();
    let departures: Vec<_> = events.iter().filter(|e| e["event"] == "budget_departure").collect();
    assert_eq!(departures.len(), 1);
    assert_eq!(departures[0]["time"], DEPART);
    assert_eq!(departures[0]["place"], place);
    assert!(!events.iter().any(|e| e["event"] == "budget_cancel"));
    assert_eq!(life.resident_balance_cents(id), Some(541));
    assert_eq!(life.lunch_stock(venue), 1);

    // Continue the ordinary path through the threshold. Calling lunch_station
    // directly once an InVenue leg has been installed misses the case where
    // step_citizen temporarily owns that leg while room_station runs.
    let mut admitted = false;
    let mut charged = false;
    let mut paused = false;
    let mut purchase = None;
    let mut finished = None;
    let mut home = false;
    let mut log = Vec::new();
    let mut balance = 541;
    let step = 0.1;
    for tick in 1..=9000 {
        let now = DEPART + dt + f64::from(tick) * step;
        life.step(&net, &fleet, focus, now / 3600., now, step, &[]);
        let c = &life.citizens[0];
        if life.lunch_pickup_active(id) {
            assert!(matches!(c.leg, CitizenLeg::InVenue { venue_id, place_id, slot_id: Some(_), .. }
                if venue_id == venue && place_id == place));
            admitted = true;
        }
        let wallet = life.resident_balance_cents(id).unwrap();
        if wallet != balance {
            assert!(admitted && !charged, "unexpected second wallet change at {now}");
            assert_eq!(wallet, 541 - PRICE);
            assert_eq!(life.lunch_stock(venue), 0);
            charged = true;
            balance = wallet;
            let food = life.lunch_food(id).expect("paid pickup without food");
            assert!(food.2);
            purchase = Some(food);
            assert!(life.interrupt_resident(id));
        }
        if charged && life.resident_interrupted(id) {
            paused = true;
            assert_eq!(life.lunch_food(id), purchase);
            assert_eq!(life.resident_balance_cents(id), Some(541 - PRICE));
        }
        if let Some((object, _, _)) = life.lunch_food(id).filter(|_| charged) {
            assert_eq!(Some(object), purchase.map(|food| food.0));
        }
        if let Some(cue) = life.table_meal(id).filter(|m| m.done && m.paid && m.served) {
            assert!(charged && !cue.home && !cue.unavailable);
            assert_eq!((cue.eaten, cue.mouthfuls), (3, 15));
            assert_eq!(Some(cue.object), purchase.map(|food| food.0));
            finished = Some(cue.object);
        }
        log.extend(life.take_outing_events());
        if crate::life::household::at_home(&life, &life.citizens[0]) {
            home = true;
            if log.iter().any(|e| e["event"] == "budget_home") { break; }
        }
    }
    assert!(admitted && charged && paused && home,
        "admitted={admitted}, charged={charged}, paused={paused}, home={home}, leg={:?}, events={log:?}",
        life.citizens[0].leg);
    let object = finished.expect("missing completed paid meal");
    let returns: Vec<_> = log.iter().filter(|e| e["event"] == "budget_return").collect();
    assert_eq!(returns.len(), 1);
    assert_eq!(returns[0]["completed"], true);
    assert_eq!(returns[0]["object"], object);
    assert_eq!(returns[0]["home"], 1);
    assert_eq!(log.iter().filter(|e| e["event"] == "budget_home").count(), 1);
    assert_eq!(life.resident_balance_cents(id), Some(541 - PRICE));
    assert_eq!(life.lunch_stock(venue), 0);
    assert_eq!(life.household(id).unwrap().pantry, 0);
    assert!(!life.lunch_pickup_active(id));
    assert!(!life.budget_meal_at(&life.citizens[0], place));
    // A completed cue can also be reported on departure. Count distinct
    // servings by object identity, never by repeated cue samples.
    assert!(life.recent_table_meals().all(|(cid, _, cue)| cid != id || cue.object == object));
}

#[test]
fn a_skipped_schedule_dispatch_expires_the_choice_once_with_a_reason() {
    let (mut life, net, place, _) = fixture(false);
    let plan = offer(&mut life, &net);
    answer(&mut life, &net, plan, ChoiceResult::Selected(0), 1.);
    life.enable_routines = false;
    let focus = life.citizens[0].pos;
    let fleet = Fleet::default();
    for time in [DEPART, DEPART + 1.] {
        life.step(&net, &fleet, focus, time / 3600., time, 1. / 60., &[]);
    }
    let events = life.take_outing_events();
    let cancels: Vec<_> = events.iter().filter(|e| e["event"] == "budget_cancel").collect();
    assert_eq!(cancels.len(), 1);
    assert_eq!(cancels[0]["place"], place);
    assert_eq!(cancels[0]["reason"], "missed_departure");
}

#[test]
fn saved_attempt_blocks_a_second_offer_but_never_restores_a_trip() {
    let (mut life, net, _, _) = fixture(false);
    let plan = offer(&mut life, &net);
    let calendar = Some((0, HOUR));
    let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
    let entries = o.budget.snapshot(calendar).unwrap();
    let bytes = serde_json::to_vec(&entries).unwrap();
    let restored = Budget::restore(&life, &o.residents, calendar, serde_json::from_slice(&bytes).unwrap()).unwrap();
    assert_eq!(entries, restored);
    assert!(Budget::restore(&life, &o.residents, calendar, vec![entries[0], entries[0]]).is_err());
    assert!(Budget::restore(&life, &o.residents, Some((1,HOUR)), entries.clone()).is_err());
    let mut stale = entries[0];
    stale.walker ^= 1;
    assert!(Budget::restore(&life, &o.residents, calendar, vec![stale]).is_err());
    let mut fresh = Budget { enabled: true, ..Budget::default() };
    fresh.install(restored);
    assert!(fresh.discover(o, &life, &net, HOUR, TIME).is_none());
    assert!(fresh.ready.is_empty() && fresh.pending.is_none() && fresh.trips.is_empty());
    assert!(fresh.discover(o, &life, &net, HOUR, TIME + 86400.).is_some());
    drop(plan);
}

#[test]
fn pickup_is_the_only_debit_and_completion_returns_home_once() {
    for school in [false, true] {
        let (mut life, net, place, venue) = fixture(school);
        let id = life.citizens[0].id;
        let plan = offer(&mut life, &net);
        answer(&mut life, &net, plan, ChoiceResult::Selected(0), 1.);
        assert_eq!(life.budget_meal_target(&net, 0, 1, 17., DEPART), Some(place));
        assert!(life.budget_meal_target(&net, 0, 1, 17., DEPART).is_none());
        assert_eq!(life.resident_balance_cents(id), Some(541));
        assert_eq!(life.lunch_stock(venue), 1);
        let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert!(o.budget.snapshot(Some((0, 17.))).is_err());
        let c = &mut life.citizens[0];
        // The test skips the walk. Release the old station as an ordinary
        // departure does, so the student does not hold two chairs at once.
        let CitizenLeg::InVenue { venue_id: origin, slot_id: Some(station), .. } = c.leg
            else { panic!("missing origin") };
        let old = life.venues.get_mut(origin).unwrap();
        assert_eq!(old.slots[station as usize].occupant, id);
        old.release_slot(station, id);
        life.interactions.sync_venue(old);
        c.active_block = 1;
        c.pos = [27., 15.];
        c.y = 0.;
        c.leg = CitizenLeg::InVenue {
            venue_id: venue, place_id: place, stage: VenueStage::LeisureSeat, slot_id: None,
            nav_path: vec![], nav_idx: 0, dwell_s: 0., shelves_left: 0, checkout_lane: None,
        };
        life.service_clock = (17., DEPART);
        assert!(life.budget_meal_at(&life.citizens[0], place));
        assert!(!life.budget_meal_at(&life.citizens[0], 42));
        assert!(life.budget_meal_goal(0, 17., DEPART + 86400.).is_none());
        let (slot, nav_path) = life.lunch_station(0, venue, place).unwrap();
        let CitizenLeg::InVenue { slot_id, nav_path: path, .. } = &mut life.citizens[0].leg
            else { panic!("missing pickup") };
        *slot_id = Some(slot);
        *path = nav_path;
        assert!(life.budget_meal_at(&life.citizens[0], place));
        let dt = 0.1;
        let fleet = Fleet::default();
        let mut returned = false;
        for tick in 1..=5000 {
            let now = DEPART + f64::from(tick) * dt;
            let hour = now / 3600.;
            life.service_clock = (hour, now);
            life.step_citizen(&net, &fleet, &[], &[], None, 0, now, dt);
            life.sync_interactions(dt);
            life.update_table_meals(now, dt);
            life.step_lunch_pickups(hour, now, dt);
            life.step_budget_meals(&net, hour, now);
            if life.budget_meal_goal(0, hour, now) == Some(1) {
                returned = true;
                life.step_budget_meals(&net, hour, now);
                break;
            }
        }
        let c = &life.citizens[0];
        let outing = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
        assert!(returned, "school={school}, pos={:?}, block={}, held={:?}, stage={:?}, stock={}, wallet={:?}, pickup={}, trips={}, notices={:?}, meal={:?}",
            c.pos, c.active_block, c.held_prop, c.leg, life.lunch_stock(venue),
            life.resident_balance_cents(id), life.lunch_pickup_active(id), outing.budget.trips.len(), outing.events,
            life.table_meal(id).map(|m| (m.done, m.paid, m.served, m.mouthfuls, m.total_mouthfuls)));
        assert_eq!(life.resident_balance_cents(id), Some(541 - PRICE));
        assert_eq!(life.lunch_stock(venue), 0);
        assert_eq!(life.household(id).unwrap().pantry, 0);
        let o = life.planner.as_ref().unwrap().outings.as_ref().unwrap();
        let events: Vec<_> = o.events.iter().filter(|v| v["event"] == "budget_return").collect();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["completed"], true);
    }
}
