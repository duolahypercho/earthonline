use super::*;
use crate::{navigation::WalkMap, venues::house_layout};
use eo_data::places::PlaceIndex;
use std::sync::mpsc;
mod shift;

pub(in crate::life::planner::outing) fn fixture(dinner: bool) -> (LifeSim, Network) {
    let (mut life, mut net) = dining::tests::town();
    life.set_daily_residents(&[]).unwrap();
    let mut places = life.places.all().to_vec();
    places[1].door.pos = [9., 16.];
    places[1].centroid = places[1].door.pos;
    let mut store = places[41].clone();
    store.kind = PlaceKind::Supermarket;
    store.id = places.len() as u32;
    let market = store.id;
    store.building_id = "grocer".into();
    store.door.pos = [38., 16.];
    store.centroid = store.door.pos;
    store.open_hours = [7., 21.];
    places.push(store);
    let install = |id: PlaceId| {
        let p = &places[id as usize];
        house_layout(&p.building_id, &p.name, p.door.pos, p.door.normal, 0.)
    };
    let mut office = install(41);
    office.kind = VenueKind::Office;
    let office = life.venues.register(office);
    let mut room = install(1);
    room.slots[2].kind = SmartSlotKind::ShelfBrowseSlot;
    let seat = &room.slots[1];
    let plate = [
        seat.pos[0] + 0.42 * seat.heading.sin(),
        0.79,
        seat.pos[2] + 0.42 * seat.heading.cos(),
    ];
    let room = life.venues.register(room);
    let mut shop = crate::venues::bay_market_layout(1., 0.);
    shop.building_id = places[market as usize].building_id.clone();
    let [x, _, z] = shop.door_center;
    let [nx, nz] = shop.door_normal;
    let move_to_door = |[u, y, w]: [f64; 3]| {
        [
            38. + (u - x) * nz - (w - z) * nx,
            y,
            16. + (u - x) * nx + (w - z) * nz,
        ]
    };
    for node in &mut shop.nav_nodes {
        node.pos = move_to_door(node.pos)
    }
    for slot in &mut shop.slots {
        slot.pos = move_to_door(slot.pos);
        slot.heading -= nx.atan2(nz);
    }
    shop.door_center = [38., 0., 16.];
    shop.door_normal = [0., 1.];
    shop.entrance_inside = move_to_door(shop.entrance_inside);
    shop.entrance_outside = move_to_door(shop.entrance_outside);
    life.venues.register(shop);
    life.places = Arc::new(PlaceIndex::from_places(places));
    let mut map = WalkMap::default();
    map.places = Some(life.places.clone());
    map.sidewalk = Some(Arc::new(|_| true));
    map.pavement = Some(Arc::new(|_| true));
    map.elevation = Some(Arc::new(|_| 0.));
    map.blocked = Some(Arc::new(|_| false));
    net.walk_map = Some(Arc::new(map));
    life.register_kitchen(room, 2, 1, plate).unwrap();
    let c = &mut life.citizens[0];
    let id = c.id;
    c.profile.age_group = AgeGroup::Adult;
    c.home_place = 1;
    c.held_prop = HeldPropKind::None;
    c.materialized = true;
    c.speed = 0.;
    c.y = 0.;
    let b = |start_hour, place_id, place_kind| ScheduleBlock {
        start_hour,
        place_id,
        place_kind,
        is_cashier_shift: false,
        is_dog_walk: false,
    };
    c.schedule = vec![
        b(13., 41, PlaceKind::Workplace),
        b(17., market, PlaceKind::Supermarket),
        b(19., 42, PlaceKind::Restaurant),
        b(21., 1, PlaceKind::Home),
    ];
    c.active_block = usize::from(dinner);
    let (venue_id, place_id, stage, kind) = if dinner {
        (room, 1, VenueStage::HomeRest, SmartSlotKind::HomeBed)
    } else {
        (
            office,
            41,
            VenueStage::LeisureSeat,
            SmartSlotKind::OfficeDesk,
        )
    };
    let seat = life
        .venues
        .get_mut(venue_id)
        .unwrap()
        .slots
        .iter_mut()
        .find(|s| s.kind == kind)
        .unwrap();
    seat.occupant = id;
    c.pos = [seat.pos[0], seat.pos[2]];
    c.yaw = seat.heading;
    c.leg = CitizenLeg::InVenue {
        venue_id,
        place_id,
        stage,
        slot_id: Some(seat.id),
        nav_path: vec![],
        nav_idx: 0,
        dwell_s: 0.,
        shelves_left: 0,
        checkout_lane: None,
    };
    let h=serde_json::from_value(json!({"id":id,"walker":c.walker_id,"household":c.profile.household_id,
        "home":1,"work":41,"wage_cents_per_hour":1600,"basket_cents":625,"pantry":2,"carrying":false,
        "earned_cents":0,"purchases":1,"deliveries":1,"consumed":0,"remainder":0.})).unwrap();
    life.check_household(id, Some(h)).unwrap();
    life.restore_household(0, h);
    life.set_daily_residents(&[id]).unwrap();
    assert!(life.set_cafe_balance(id, 1400));
    life.set_outing_residents(&[id]).unwrap();
    life.set_after_work_choices(true, false).unwrap();
    (life, net)
}

pub(super) fn ready(l: &LifeSim, net: &Network, hour: f64, reverse: bool) -> Plan {
    let mut s = Survey::new(l, net, 0, &l.citizens[0], hour, hour * 3600., reverse).unwrap();
    for _ in 0..200 {
        match s.advance(net) {
            Poll::Pending => continue,
            Poll::Ready(ok) => {
                assert!(ok);
                assert!(s.plan.available(l, net, &l.citizens[0], hour));
                return s.plan;
            }
        }
    }
    panic!("unbounded trip survey")
}

fn deliver(
    l: &mut LifeSim,
    net: &Network,
    hour: f64,
    plan: Plan,
    result: ChoiceResult,
    expired: bool,
) {
    let (tx, channel) = mpsc::sync_channel(1);
    tx.send(result).unwrap();
    let mut p = l.planner.take().unwrap();
    let o = p.outings.as_mut().unwrap();
    let mut a = o.after_work.take().unwrap();
    a.pending = Some(Request {
        plan,
        _owner: Arc::new(()),
        channel: Mutex::new(channel),
        submitted: Instant::now() - Duration::from_secs(if expired { 9 } else { 0 }),
    });
    a.poll(o, l, net, hour, hour * 3600.);
    o.after_work = Some(a);
    l.planner = Some(p);
}

#[test]
fn home_choice_consumed_only_at_the_right_time_and_without_a_purchase() {
    for reverse in [false, true] {
        let (mut life, net) = fixture(false);
        let plan = ready(&life, &net, 16.8, reverse);
        let usual = plan.away;
        let label = plan.labels.iter().position(|s| *s == "home").unwrap();
        let schedule = life.citizens[0].schedule.clone();
        let id = life.citizens[0].id;
        deliver(
            &mut life,
            &net,
            16.9,
            plan,
            ChoiceResult::Selected(label),
            false,
        );
        assert!(!life.after_work_pending());
        assert_eq!(life.outing_target(&net, 0, 1, usual, 17., 61200.), Some(1));
        assert_eq!(life.outing_target(&net, 0, 1, usual, 17., 61200.), None);
        life.citizens[0].active_block = 1;
        assert_eq!(life.active_outing(&net, 0, 17.1, 61560.), Some(1));
        assert_eq!(life.active_outing(&net, 0, 19., 68400.), None);
        assert_eq!(life.citizens[0].schedule, schedule);
        assert_eq!(life.household(id).unwrap().pantry, 2);
        assert_eq!(life.resident_balance_cents(id), Some(1400));
        let log = life.take_outing_events();
        assert_eq!(
            log.iter()
                .filter(|v| v["event"] == "after_work_applied")
                .count(),
            1
        );
        assert!(log.iter().all(|v| v["event"] != "after_work_arrival"));
    }
}

#[test]
fn abstentions_late_invalid_and_replaced_workers_leave_the_schedule_in_charge() {
    for (result, expired) in [
        (ChoiceResult::Abstained, false),
        (ChoiceResult::Late, false),
        (ChoiceResult::Failed, false),
        (ChoiceResult::Selected(2), false),
        (ChoiceResult::Selected(0), true),
    ] {
        let (mut l, n) = fixture(false);
        let p = ready(&l, &n, 16.8, false);
        let usual = p.away;
        deliver(&mut l, &n, 16.9, p, result, expired);
        assert_eq!(l.outing_target(&n, 0, 1, usual, 17., 61200.), None);
    }
    let (mut l, n) = fixture(false);
    let p = ready(&l, &n, 16.8, false);
    let usual = p.away;
    l.citizens[0].walker_id ^= 1;
    deliver(&mut l, &n, 16.9, p, ChoiceResult::Selected(0), false);
    assert_eq!(l.outing_target(&n, 0, 1, usual, 17., 61200.), None);
}

#[test]
fn dinner_uses_a_real_kitchen_and_meal_and_declines_a_changed_balance_or_surface() {
    for mode in 0..7 {
        let (mut l, mut n) = fixture(true);
        let id = l.citizens[0].id;
        let p = ready(&l, &n, 18.8, false);
        assert_eq!(p.purpose, Purpose::Dinner);
        let usual = p.away;
        assert_eq!(p.labels, ["out", "home"]);
        let (prompt, facts) = p
            .question(
                &l,
                &l.citizens[0],
                true,
                &l.planner
                    .as_ref()
                    .unwrap()
                    .outings
                    .as_ref()
                    .unwrap()
                    .residents[0],
                18.8,
            )
            .unwrap();
        assert!(prompt.contains("2 portions"));
        assert_eq!(facts["price"], 450);
        assert!(facts["outward_m"].as_f64().unwrap() > 30.);
        deliver(&mut l, &n, 18.9, p, ChoiceResult::Selected(1), false);
        match mode {
            0 => {}
            1 => assert!(l.set_cafe_balance(id, 200)),
            2 => n.walk_map = None,
            3 => l.citizens[0].schedule[2].start_hour = 19.5,
            4 => l.citizens[0].pos[1] += 0.6,
            5 => assert!(l.set_cafe_balance(id, 700)),
            _ => l.citizens[0].schedule[2].is_cashier_shift = true,
        }
        assert_eq!(
            l.outing_target(&n, 0, 2, usual, 19., 68400.),
            (mode == 0).then_some(1)
        );
        assert_eq!(l.household(id).unwrap().consumed, 0);
    }
}

#[test]
fn no_survey_while_absent_or_on_duty_as_a_cashier_or_on_an_unverified_path() {
    let (mut l, mut net) = fixture(false);
    let c = &mut l.citizens[0];
    c.schedule[1].is_cashier_shift = true;
    assert!(survey::window(c, 1).is_none());
    c.schedule[1].is_cashier_shift = false;
    c.materialized = false;
    assert!(Survey::new(&l, &net, 0, &l.citizens[0], 16.8, 60480., false).is_none());
    l.citizens[0].materialized = true;
    let mut plan = Survey::new(&l, &net, 0, &l.citizens[0], 16.8, 60480., false).unwrap();
    net.walk_map = None;
    assert!(matches!(plan.advance(&net), Poll::Ready(false)));
}

#[test]
fn a_store_without_a_live_lane_and_a_worker_off_their_mark_cannot_admit_an_offer() {
    let (mut l, n) = fixture(false);
    let p = ready(&l, &n, 16.8, false);
    let c = &l.citizens[0];
    let v = l
        .venues
        .by_building(&l.places.get(p.away).unwrap().building_id)
        .unwrap();
    l.venues.get_mut(v).unwrap().checkout_lanes.clear();
    assert!(!p.available(&l, &n, c, 16.8));
    assert!(Survey::new(&l, &n, 0, c, 16.8, 60480., false).is_none());
    let (mut l, n) = fixture(false);
    l.citizens[0].speed = 0.25;
    assert!(Survey::new(&l, &n, 0, &l.citizens[0], 16.8, 60480., false).is_none());
}

#[test]
fn a_later_wage_carry_is_not_a_second_purchase() {
    let (mut l, n) = fixture(false);
    let p = ready(&l, &n, 16.8, false);
    let id = l.citizens[0].id;
    for tick in 0..180 {
        let now = 60480. + f64::from(tick) / 60.;
        l.step_households(now / 3600., now, 1. / 60.);
    }
    assert_eq!(l.household(id).unwrap().earned_cents, 1);
    assert_eq!(l.resident_balance_cents(id), Some(1401));
    assert!(p.available(&l, &n, &l.citizens[0], 16.85));
    assert!(l.set_cafe_balance(id, 1400));
    assert!(!p.available(&l, &n, &l.citizens[0], 16.85));
}

#[test]
fn a_busy_worker_can_defer_one_same_block_submission_only() {
    let mut s = State::default();
    let k = (2, 1);
    s.surveyed = Some(k);
    assert!(s.defer_busy(k, 100., 800.));
    assert!(!s.may_scan(k, 119.99));
    assert!(s.may_scan(k, 120.));
    s.surveyed = Some(k);
    assert!(!s.defer_busy(k, 120., 780.));
    assert!(!s.may_scan(k, 400.));
    assert!(s.may_scan((2, 2), 400.));
    s.surveyed = Some((2, 2));
    assert!(!s.defer_busy((2, 2), 400., 129.));
    assert!(s.may_scan((3, 1), 400.));
}

#[test]
fn archive_day_labels_do_not_change_the_live_schedule_match() {
    for offset in [2, 3] {
        let (mut life, net) = fixture(true);
        life.planner.as_mut().unwrap().outings.as_mut().unwrap().day_offset = offset;
        let plan = ready(&life, &net, 18.8, false);
        assert_eq!(plan.day, 0);
        let usual = plan.away;
        deliver(&mut life, &net, 18.9, plan, ChoiceResult::Selected(1), false);
        assert_eq!(life.outing_target(&net, 0, 2, usual, 19., 68400.), Some(1));
        life.citizens[0].active_block = 2;
        assert_eq!(life.active_outing(&net, 0, 19.1, 68760.), Some(1));
        assert_eq!(life.active_outing(&net, 0, 19.1, 68760. + 86400.), None);
        let mut planner = life.planner.take().unwrap();
        let outings = planner.outings.as_mut().unwrap();
        outings.after_shift(&life, &net, &planner.worker, 19.1, 68760.);
        life.planner = Some(planner);
        let events = life.take_outing_events();
        for name in ["after_work_reply", "after_work_applied", "after_work_arrival"] {
            let event = events.iter().find(|entry| entry["event"] == name).unwrap();
            assert_eq!(event["day"], offset);
        }
    }
}

#[test]
fn midnight_closes_the_old_ballot_without_repeating_an_offer() {
    let (mut life, net) = fixture(true);
    life.set_independent_after_work(true).unwrap();
    let mut planner = life.planner.take().unwrap();
    planner.worker.hold_jobs();
    let outings = planner.outings.as_mut().unwrap();
    outings.day_offset = 2;
    for tick in 0..200 {
        let time = 18.8 * 3600. + f64::from(tick) / 60.;
        outings.after_shift(&life, &net, &planner.worker, time / 3600., time);
        if outings.after_work.as_ref().unwrap().ballot.is_some() {
            break;
        }
    }
    assert!(outings.after_work.as_ref().unwrap().ballot.is_some());
    outings.after_shift(&life, &net, &planner.worker, 0., 86400.);
    assert!(outings.after_work.as_ref().unwrap().ballot.is_none());
    let state = &outings.after_work.as_ref().unwrap().slots[0];
    assert!(!state.may_scan((0, 2), 86400.));
    assert!(state.may_scan((1, 2), 86400.));
    life.planner = Some(planner);
    let events = life.take_outing_events();
    for name in ["after_work_offer", "after_work_reply"] {
        let records: Vec<_> = events.iter().filter(|entry| entry["event"] == name).collect();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["day"], 2);
    }
    assert_eq!(events.last().unwrap()["status"], "stale");
    assert!(!life.after_work_pending());
}

#[test]
fn worker_pause_keeps_started_trips_but_never_applies_a_buffered_vote() {
    for underway in [false,true] {
        let (mut l,n)=fixture(false);
        let plan=ready(&l,&n,16.8,false);
        let usual=plan.away;
        deliver(&mut l,&n,16.9,plan,ChoiceResult::Selected(1),false);
        if underway {
            assert_eq!(l.outing_target(&n,0,1,usual,17.,61200.),Some(1));
            l.citizens[0].active_block=1;
        }
        l.planner_limits(0, 10.);
        if underway {
            assert_eq!(l.active_outing(&n,0,17.1,61560.),Some(1));
        }
        l.planner_limits(1, 10.);
        assert_eq!(l.outing_target(&n,0,1,usual,17.,61200.),None);
        assert!(!l.after_work_pending());
    }
}
