use super::*;
use crate::cafe::{Placing, tests::record};

fn worker() -> (LifeSim, Network, VenueId) {
    let (mut life, net) = fixture(false);
    life.citizens.truncate(1);
    life.prefer_scheduled_venues(true);
    let mut cafe = record();
    cafe.hours = [8., 20.];
    let vid = life.venues.register(cafe.layout(
        "cafe",
        "Counter",
        &Placing {
            origin: [32., 0., 16.],
            into: [0., -1.],
            mirrored: false,
        },
    ));
    let [x, y, z] = life.venues.get(vid).unwrap().entrance_inside;
    let c = &mut life.citizens[0];
    c.profile.is_unhoused = false;
    c.schedule[0].place_id = 0;
    c.schedule[0].place_kind = PlaceKind::Cafe;
    c.schedule[0].is_cashier_shift = true;
    c.schedule.remove(2);
    c.pos = [x, z];
    c.y = y;
    c.leg = CitizenLeg::InVenue {
        venue_id: vid,
        place_id: 0,
        stage: VenueStage::CafeEnter,
        slot_id: None,
        nav_path: vec![],
        nav_idx: 0,
        dwell_s: 0.,
        shelves_left: 0,
        checkout_lane: None,
    };
    assert!(life.require_scheduled_cafe_staff(0));
    life.sync_cafe_mode(16.7 * 3600.);
    life.tend_autonomous_cafes(&net, [x, z], 16.7, 16.7 * 3600., 1. / 60.);
    life.arrive_at_cafe(0, vid);
    life.tend_autonomous_cafes(&net, [x, z], 16.7, 16.7 * 3600., 1. / 60.);
    let mut stage = VenueStage::CafeEnter;
    let mut path = Vec::new();
    let mut cursor = 0;
    let mut slot = None;
    let mut dwell = 0.;
    let mut lane = None;
    for _ in 0..2 {
        life.decide_cafe_action(
            0,
            1. / 60.,
            vid,
            &mut stage,
            &mut path,
            &mut cursor,
            &mut slot,
            &mut dwell,
            &mut lane,
        );
        assert_eq!(stage, VenueStage::CafeWork);
        let mark = &life.venues.get(vid).unwrap().slots[slot.unwrap() as usize];
        let c = &mut life.citizens[0];
        c.pos = [mark.pos[0], mark.pos[2]];
        c.yaw = mark.heading;
        cursor = path.len();
    }
    life.citizens[0].leg = CitizenLeg::InVenue {
        venue_id: vid,
        place_id: 0,
        stage,
        slot_id: slot,
        nav_path: path,
        nav_idx: cursor,
        dwell_s: dwell,
        shelves_left: 0,
        checkout_lane: lane,
    };
    let room = life.venues.get_mut(vid).unwrap();
    room.counter.as_mut().unwrap().left = 0.;
    life.interactions.sync_venue(room);
    assert!(life.table_service_staffed(vid, 16.8));
    (life, net, vid)
}

#[test]
fn cafe_shift_uses_its_own_door_and_only_the_service_handoff_can_apply_a_vote() {
    for reverse in [false, true] {
        for choice in ["home", "shop"] {
            let (mut life, net, vid) = worker();
            let plan = ready(&life, &net, 16.8, reverse);
            let c = &life.citizens[0];
            let me = &life
                .planner
                .as_ref()
                .unwrap()
                .outings
                .as_ref()
                .unwrap()
                .residents[0];
            let (prompt, facts) = plan.question(&life, c, true, me, 16.8).unwrap();
            assert!(prompt.contains("café counter"));
            assert_eq!(facts["shift_place"], 0);
            assert_eq!(facts["shift_venue"], vid);
            assert!(!prompt.contains("desk"));
            let id = c.id;
            let schedule = c.schedule.clone();
            let usual = plan.away;
            let label = plan.labels.iter().position(|s| *s == choice).unwrap();
            let expected = plan.selected(label);
            deliver(
                &mut life,
                &net,
                16.9,
                plan,
                ChoiceResult::Selected(label),
                false,
            );
            assert!(life.table_service_staffed(vid, 16.9));
            assert_eq!(
                life.after_cafe_shift_target(&net, 0, vid, 16.9, 60840.),
                None
            );
            assert_eq!(life.outing_target(&net, 0, 1, usual, 17., 61200.), None);
            assert_eq!(
                life.after_cafe_shift_target(&net, 0, vid + 1, 17., 61200.),
                None
            );
            assert_eq!(
                life.after_cafe_shift_target(&net, 0, vid, 17., 61200.),
                expected
            );
            assert_eq!(
                life.after_cafe_shift_target(&net, 0, vid, 17., 61200.),
                None
            );
            assert_eq!(life.citizens[0].schedule, schedule);
            assert_eq!(life.citizens[0].active_block, 0);
            assert_eq!(life.resident_balance_cents(id), Some(1400));
            assert_eq!(life.household(id).unwrap().pantry, 2);
            assert_eq!(
                life.venues
                    .get(vid)
                    .unwrap()
                    .counter
                    .as_ref()
                    .unwrap()
                    .barista,
                id
            );
        }
    }
}

#[test]
fn cafe_shift_needs_a_live_worker_and_a_quiet_station_for_both_decision_boundaries() {
    let (mut life, net, vid) = worker();
    let plan = ready(&life, &net, 16.8, false);
    let room = life.venues.get_mut(vid).unwrap();
    room.counter.as_mut().unwrap().at_till = Some(100);
    assert!(Survey::new(&life, &net, 0, &life.citizens[0], 16.8, 60480., false).is_none());
    deliver(
        &mut life,
        &net,
        16.9,
        plan,
        ChoiceResult::Selected(1),
        false,
    );
    assert_eq!(life.take_outing_events().last().unwrap()["status"], "stale");
    assert_eq!(
        life.after_cafe_shift_target(&net, 0, vid, 17., 61200.),
        None
    );
    assert_eq!(
        life.venues
            .get(vid)
            .unwrap()
            .counter
            .as_ref()
            .unwrap()
            .at_till,
        Some(100)
    );
    let (mut life, net, vid) = worker();
    let plan = ready(&life, &net, 16.8, false);
    deliver(
        &mut life,
        &net,
        16.9,
        plan,
        ChoiceResult::Selected(1),
        false,
    );
    life.venues.get_mut(vid).unwrap().checkout_lanes[0].active_shopper_id = 100;
    assert_eq!(
        life.after_cafe_shift_target(&net, 0, vid, 17., 61200.),
        None
    );
    assert_eq!(
        life.venues.get(vid).unwrap().checkout_lanes[0].active_shopper_id,
        100
    );
}

#[test]
fn cafe_shift_rechecks_the_employee_claim_and_route_before_departure() {
    for change in 0..5 {
        let (mut life, mut net, vid) = worker();
        let plan = ready(&life, &net, 16.8, false);
        deliver(
            &mut life,
            &net,
            16.9,
            plan,
            ChoiceResult::Selected(1),
            false,
        );
        match change {
            0 => life.citizens[0].walker_id += 1,
            1 => life.citizens[0].pos[0] += 0.2,
            2 => life.venues.get_mut(vid).unwrap().checkout_lanes[0].cashier_id = 123,
            3 => net.walk_map = None,
            _ => life.citizens[0].schedule[1].is_cashier_shift = true,
        }
        assert_eq!(
            life.after_cafe_shift_target(&net, 0, vid, 17., 61200.),
            None
        );
    }
}
