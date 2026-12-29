use super::*;
use crate::{cafe::tests::town_seed, venues::house_layout};
use serde_json::json;

const DT: f64 = 0.1;
const HOUR: f64 = 18.;

// Restore a settled account through the same validation used at restart.
// The kitchen must never create a basket or charge the wallet again.
fn kitchen(stocked: bool, hunger: f32) -> (LifeSim, Network, u32, u32) {
    kitchen_with_delivery(stocked, hunger, false)
}

pub(in crate::life) fn kitchen_with_delivery(
    stocked: bool,
    hunger: f32,
    carry: bool,
) -> (LifeSim, Network, u32, u32) {
    let (net, mut life, _, _) = town_seed(9., 5);
    life.citizens.truncate(1);
    life.enable_cafe_life = true;
    let c = &mut life.citizens[0];
    let id = c.id;
    c.profile.age_group = AgeGroup::Adult;
    c.home_place = 1;
    c.work_place = 41;
    c.active_block = 0;
    c.schedule = vec![ScheduleBlock {
        start_hour: 0.,
        place_id: 1,
        place_kind: PlaceKind::Home,
        is_dog_walk: false,
        is_cashier_shift: false,
    }];
    let home = life.places.get(1).unwrap();
    c.pos = home.door.pos;
    c.materialized = true;
    c.held_prop = HeldPropKind::None;
    c.leg = CitizenLeg::InsidePortal {
        place_id: 1,
        place_kind: PlaceKind::Home,
        macro_dest: None,
        macro_progress: 0.,
    };
    let mut layout = house_layout(
        &home.building_id,
        "Home",
        home.door.pos,
        home.door.normal,
        0.,
    );
    layout.slots[2].kind = SmartSlotKind::ShelfBrowseSlot;
    let seat = &layout.slots[1];
    let plate = [
        seat.pos[0] + 0.42 * seat.heading.sin(),
        0.79,
        seat.pos[2] + 0.42 * seat.heading.cos(),
    ];
    let venue = life.venues.register(layout);
    let baskets = u32::from(stocked);
    let saved = serde_json::from_value(json!({
        "id":id, "walker":c.walker_id, "household":c.profile.household_id,
        "home":1, "work":41, "wage_cents_per_hour":1800, "basket_cents":500,
        "pantry":2*baskets, "carrying":false, "earned_cents":0,
        "purchases":baskets, "deliveries":baskets, "consumed":0, "remainder":0.
    }))
    .unwrap();
    life.check_household(id, Some(saved)).unwrap();
    life.restore_household(0, saved);
    life.set_daily_residents(&[id]).unwrap();
    life.behavior.restore_drives(
        id,
        CitizenDrives {
            hunger,
            ..Default::default()
        },
    );
    assert!(life.set_cafe_balance(id, 125));
    if carry {
        let prep = &life.venues.get(venue).unwrap().slots[2];
        let board = [
            prep.pos[0] + 0.46 * prep.heading.sin(),
            1.012,
            prep.pos[2] + 0.46 * prep.heading.cos(),
        ];
        assert!(
            life.register_kitchen_carry(venue, 2, 1, [f64::NAN; 3], plate)
                .is_err()
        );
        assert!(
            life.register_kitchen_carry(venue, 2, 1, plate, plate)
                .is_err()
        );
        life.register_kitchen_carry(venue, 2, 1, board, plate)
            .unwrap();
    } else {
        life.register_kitchen(venue, 2, 1, plate).unwrap();
    }
    life.settle_household(id).unwrap();
    life.sync_cafe_mode(0.);
    life.sync_interactions(DT);
    (life, net, id, venue)
}

pub(in crate::life) fn delivery_tick(life: &mut LifeSim, net: &Network, now: f64) {
    life.step_citizen(net, &Fleet::default(), &[], &[], None, 0, now, DT);
    life.sync_interactions(DT);
    life.step_households(HOUR, now, DT);
    life.update_table_meals(now, DT);
    life.step_kitchens(net, HOUR, now, DT);
}

#[test]
fn prepared_food_travels_to_the_table_and_is_adopted_once() {
    let (mut life, net, id, venue) = kitchen_with_delivery(true, 0.9, true);
    let carry = life.kitchens.rooms[&venue].carry.unwrap();
    let mut object = None;
    let mut last = None;
    let mut moved = 0;
    let mut lowered = false;
    let mut placed = false;
    let mut eaten = false;
    for tick in 1..=7000 {
        delivery_tick(&mut life, &net, f64::from(tick) * DT);
        if let Some((item, position, held)) = life.kitchen_food(id) {
            assert!(life.table_meal(id).is_none());
            assert_eq!(life.household(id).unwrap().pantry, 2);
            assert_eq!(life.interactions.get(item).unwrap().owner, Some(id));
            assert_eq!(
                life.interactions.get(item).unwrap().occupant,
                held.then_some(id)
            );
            let mut pose = None;
            life.kitchen_carry_pose(&life.citizens[0], [0.; 2], &mut pose);
            let hand = pose.unwrap().hand.unwrap();
            assert_eq!(hand.object_id, item);
            if held {
                assert_eq!(hand.action, HandAction::Grip);
                assert!(distance(hand.point.map(f64::from), position) < 1e-5);
            }
            if let Some(prior) = last {
                assert!(distance(position, prior) < 0.3);
            } else {
                assert!(!held && position == carry.board);
                assert_eq!(
                    life.interactions.request(id + 1, item, Use::Carry),
                    crate::interaction::Claim::Unavailable
                );
            }
            assert_eq!(*object.get_or_insert(item), item);
            last = Some(position);
            moved += usize::from(held && life.citizens[0].speed > 0.1);
            lowered |= life.kitchens.active[&id].stage == Stage::SettingDown && held;
            if position == carry.plate && !held {
                assert_eq!(life.interactions.on_surface(item), Some(item + 1));
                assert_eq!(hand.action, HandAction::Release);
                placed = true;
            }
        } else if let Some(cue) = life.table_meal(id) {
            assert!(placed && cue.served && cue.home && !cue.paid);
            assert_eq!(Some(cue.object), object);
            assert!(life.interactions.get(cue.object + 1).is_none());
            assert_eq!(life.household(id).unwrap().pantry, 1);
        }
        // The kitchen starts the rise on the same tick as the last release.
        // The completed serving is then in the terminal ledger, with no
        // longer an occupied dining pose eligible for table_meal().
        if let Some((_, at, cue)) = life.recent_table_meals().find(|(who, _, _)| *who == id) {
            assert!(
                placed && cue.served && cue.home && !cue.paid && cue.done,
                "tick {tick}: {cue:?}"
            );
            assert_eq!(Some(cue.object), object);
            assert_eq!(cue.eaten, 3);
            assert_eq!(cue.mouthfuls, cue.total_mouthfuls);
            assert_eq!(at, f64::from(tick) * DT);
            assert_eq!(life.kitchens.active[&id].stage, Stage::Returning);
            assert!(life.table_meal(id).is_none());
            assert!(life.interactions.get(cue.object + 1).is_none());
            assert_eq!(life.household(id).unwrap().pantry, 1);
            eaten = true;
            break;
        }
    }
    assert!(
        moved > 10 && lowered && placed && eaten,
        "moved={moved} lowered={lowered} placed={placed} eaten={eaten} object={object:?} \
         last={last:?} job={:?} leg={:?} events={:?}",
        life.kitchens.active.get(&id),
        life.citizens[0].leg,
        life.kitchens.events
    );
    assert!(life.interactions.get(object.unwrap()).is_none());
    assert_eq!(life.resident_balance_cents(id), Some(125));
    let legacy = life.household_events().find(|e| e.kind == "serving").unwrap();
    assert!(legacy.pack.is_none() && legacy.food_object.is_none());
    assert_eq!(
        life.household_events()
            .filter(|e| e.kind == "serving")
            .count(),
        1
    );
}

#[test]
fn interrupted_delivery_frees_only_its_own_food_and_never_consumes_stock() {
    for stage in [Stage::PickingUp, Stage::ToChair, Stage::Releasing] {
        let (mut life, net, id, venue) = kitchen_with_delivery(true, 0.9, true);
        let mut time = 0.;
        for tick in 1..=1000 {
            time = f64::from(tick) * DT;
            delivery_tick(&mut life, &net, time);
            if life
                .kitchens
                .active
                .get(&id)
                .is_some_and(|job| job.stage == stage)
            {
                break;
            }
        }
        assert_eq!(life.kitchens.active[&id].stage, stage);
        let (item, _, _) = life.kitchen_food(id).unwrap();
        life.interactions.interrupt(id);
        life.update_table_meals(time + DT, DT);
        life.step_kitchens(&net, HOUR, time + DT, DT);
        life.interactions.resume(id);
        assert!(life.kitchen_food(id).is_none());
        assert!(life.interactions.get(item).is_none());
        assert!(life.interactions.get(item + 1).is_none());
        assert!(life.interactions.on_surface(item).is_none());
        assert!(life.table_meal(id).is_none());
        assert_eq!(life.household(id).unwrap().pantry, 2);
        assert_eq!(life.household_events().count(), 0);
        assert_eq!(life.resident_balance_cents(id), Some(125));
        let room = life.kitchens.rooms[&venue];
        assert!(
            life.venues.get(venue).unwrap().slots[room.bed as usize].occupant == id
                || life.kitchens.active[&id].stage == Stage::Returning
        );
    }
}

#[test]
fn only_an_enrolled_resident_can_start_or_claim_a_prepared_serving() {
    let (mut life, net, id, venue) = kitchen(true, 0.8);
    let room = life.kitchens.rooms[&venue];
    let c = &life.citizens[0];
    assert!(!life.prepared_serving(c, venue, room.seat));
    assert!(life.settle_household(id).is_err());
    life.set_daily_residents(&[]).unwrap();
    life.step_kitchens(&net, HOUR, 0., DT);
    assert!(life.kitchen_action(id).is_none());
    life.set_daily_residents(&[id]).unwrap();
    life.citizens[0].walker_id += 1;
    life.step_kitchens(&net, HOUR, 3., DT);
    assert!(life.kitchen_action(id).is_none());
    life.citizens[0].walker_id -= 1;
    life.citizens[0].held_prop = HeldPropKind::GroceryBag;
    life.step_kitchens(&net, HOUR, 6., DT);
    assert!(life.kitchen_action(id).is_none());
    assert_eq!(life.household(id).unwrap().pantry, 2);
    assert_eq!(
        life.venues.get(venue).unwrap().slots[room.bed as usize].occupant,
        id
    );
    assert!(life.take_kitchen_events().is_empty());
}

#[test]
fn fullness_satiety_empty_stock_and_imminent_departures_prevent_preparation() {
    let (mut life, net, id, _) = kitchen(true, 0.54);
    life.step_kitchens(&net, HOUR, 0., DT);
    assert!(life.kitchen_action(id).is_none());
    life.behavior.restore_drives(
        id,
        CitizenDrives {
            hunger: 0.9,
            ..Default::default()
        },
    );
    // The completed paid-meal path sets this same satiety timer. A high
    // hunger reading alone must not trigger a second dinner.
    life.mark_full_meal(0);
    life.step_kitchens(&net, HOUR, 3., DT);
    assert!(life.kitchen_action(id).is_none());
    assert_eq!(life.household(id).unwrap().pantry, 2);
    let (mut empty, net, id, _) = kitchen(false, 0.9);
    empty.step_kitchens(&net, HOUR, 0., DT);
    assert!(empty.kitchen_action(id).is_none());
    let c = &mut empty.citizens[0];
    c.schedule.push(ScheduleBlock {
        start_hour: 18.1,
        place_id: 41,
        place_kind: PlaceKind::Workplace,
        is_dog_walk: false,
        is_cashier_shift: false,
    });
    assert!(!appetite(c, HOUR, 0.9, 0.));
    c.schedule[1].start_hour = 19.;
    assert!(appetite(c, HOUR, 0.9, 0.));
    c.schedule[1].place_kind = PlaceKind::Restaurant;
    c.schedule[1].place_id = 0;
    assert!(!appetite(c, HOUR, 0.9, 0.));
    assert!(!appetite(c, 23., 1., 0.));
}

#[test]
fn a_due_supper_keeps_the_kitchen_idle_through_a_flexible_departure() {
    for kind in [PlaceKind::Restaurant, PlaceKind::Cafe] {
        let (mut life, net, id, venue) = kitchen_with_delivery(true, 0.9, true);
        let mut places = life.places.all().to_vec();
        places[0].kind = kind;
        life.places = std::sync::Arc::new(eo_data::places::PlaceIndex::from_places(places));
        let c = &mut life.citizens[0];
        c.personality.punctuality = 0.;
        let home = c.schedule[0];
        c.schedule.extend([
            ScheduleBlock {
                start_hour: 19.25,
                place_id: 0,
                place_kind: kind,
                ..home
            },
            ScheduleBlock {
                start_hour: 21.,
                ..home
            },
        ]);
        life.set_flexible_evenings(&[id]).unwrap();
        let start = 19.25 * 3600.;
        assert!(life.prepare_evening(0, 1, 19.25, start));
        let room = life.kitchens.rooms[&venue];
        for offset in [-3., 0., 3., 6.] {
            let now = start + offset;
            life.step_kitchens(&net, now / 3600., now, DT);
            assert!(life.kitchen_action(id).is_none());
            assert!(home_occupant(&life.citizens[0], venue, room.bed));
            let slots = &life.venues.get(venue).unwrap().slots;
            assert_eq!(slots[room.bed as usize].occupant, id);
            assert!(slots[room.prep as usize].is_free());
            assert!(slots[room.seat as usize].is_free());
        }
        assert!(life.getting_ready(&life.citizens[0], 1, start + 6.));
        assert!(life.take_kitchen_events().is_empty());
        assert!(life.kitchen_food(id).is_none());
        assert!(life.table_meal(id).is_none());
        assert_eq!(life.household(id).unwrap().pantry, 2);
        assert_eq!(life.household(id).unwrap().consumed, 0);
        assert_eq!(life.resident_balance_cents(id), Some(125));

        // A changed timetable supersedes the old delay. Staying home
        // leaves the resident free to prepare a real pantry serving.
        let c = &mut life.citizens[0];
        c.schedule[1] = ScheduleBlock {
            start_hour: 19.25,
            ..home
        };
        c.active_block = 1;
        life.step_kitchens(&net, (start + 9.) / 3600., start + 9., DT);
        assert_eq!(life.kitchen_action(id), Some("approaching counter"));
    }
}

#[test]
fn kitchen_respects_private_board_or_chair_and_revocation_during_preparation() {
    use crate::life::lunch_pickup::tests::station_policy;
    for denied in [Some(1), Some(2), None] {
        let (mut life, net, id, venue) = kitchen(true, 0.9);
        let room = life.kitchens.rooms[&venue];
        station_policy(&mut life, 1, venue, denied);
        life.step_kitchens(&net, HOUR, 0., DT);
        if denied.is_none() {
            assert!(life.kitchen_action(id).is_some());
            assert_eq!(life.venues.get(venue).unwrap().slots[room.prep as usize].occupant, id);
            assert!(life.unload_property_space(1, 1));
            life.step_kitchens(&net, HOUR, DT, DT);
        } else {
            assert!(home_occupant(&life.citizens[0], venue, room.bed));
        }
        assert!(life.kitchen_action(id).is_none());
        assert!(life.venues.get(venue).unwrap().slots[room.prep as usize].is_free());
        assert!(life.venues.get(venue).unwrap().slots[room.seat as usize].is_free());
        assert!(life.kitchen_food(id).is_none());
        assert_eq!(life.household(id).unwrap().pantry, 2);
        assert_eq!(life.resident_balance_cents(id), Some(125));
    }
}

#[test]
fn a_busy_chair_or_board_keeps_the_resident_at_their_bed() {
    let (mut life, net, id, venue) = kitchen(true, 0.9);
    let room = life.kitchens.rooms[&venue];
    for (i, target) in [room.seat, room.prep].into_iter().enumerate() {
        life.venues.get_mut(venue).unwrap().slots[target as usize].occupant = id + 1;
        life.sync_interactions(DT);
        life.step_kitchens(&net, HOUR, i as f64 * SCAN_S, DT);
        assert!(life.kitchen_action(id).is_none());
        assert!(home_occupant(&life.citizens[0], venue, room.bed));
        let v = life.venues.get_mut(venue).unwrap();
        assert_eq!(v.slots[room.bed as usize].occupant, id);
        assert_eq!(v.slots[target as usize].occupant, id + 1);
        v.release_slot(target, id + 1);
    }
    life.sync_interactions(DT);
    life.step_kitchens(&net, HOUR, 2. * SCAN_S, DT);
    assert_eq!(life.kitchen_action(id), Some("approaching counter"));
    let v = life.venues.get(venue).unwrap();
    assert!(v.slots[room.bed as usize].is_free());
    assert_eq!(v.slots[room.prep as usize].occupant, id);
    assert!(v.slots[room.seat as usize].is_free());
    assert_eq!(life.household(id).unwrap().pantry, 2);
}

#[test]
fn suspended_prep_resumes_and_a_single_serving_replaces_no_cash() {
    let (mut life, net, id, venue) = kitchen(true, 0.9);
    let room = life.kitchens.rooms[&venue];
    let fleet = Fleet::default();
    let mut now = 0.;
    life.step_kitchens(&net, HOUR, now, DT);
    for _ in 0..200 {
        now += DT;
        life.step_citizen(&net, &fleet, &[], &[], None, 0, now, DT);
        life.sync_interactions(DT);
        life.step_kitchens(&net, HOUR, now, DT);
        if life.kitchens.active[&id].stage == Stage::Preparing {
            break;
        }
    }
    let job = life.kitchens.active[&id];
    assert_eq!(job.stage, Stage::Preparing);
    assert!(job.contact > 0. && job.contact < job.prep_seconds);
    assert_eq!(life.household(id).unwrap().pantry, 2);
    life.interactions.interrupt(id);
    assert!(
        life.interactions
            .get(fixture(venue, room.prep))
            .unwrap()
            .suspended
    );
    for _ in 0..10 {
        now += DT;
        life.step_kitchens(&net, HOUR, now, DT);
    }
    assert_eq!(life.kitchens.active[&id].contact, job.contact);
    assert_eq!(life.household(id).unwrap().pantry, 2);
    life.interactions.resume(id);
    for _ in 0..7000 {
        now += DT;
        life.step_citizen(&net, &fleet, &[], &[], None, 0, now, DT);
        life.sync_interactions(DT);
        life.step_households(HOUR, now, DT);
        life.update_table_meals(now, DT);
        life.step_kitchens(&net, HOUR, now, DT);
        if life.kitchen_action(id).is_none() && home_occupant(&life.citizens[0], venue, room.bed) {
            break;
        }
    }
    let events = life.take_kitchen_events();
    let names: Vec<_> = events
        .iter()
        .map(|e| e["event"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "kitchen_start",
            "kitchen_contact",
            "kitchen_ready",
            "kitchen_served",
            "kitchen_finished",
            "kitchen_return",
        ]
    );
    assert!(events[2]["prep_s"].as_f64().unwrap() >= job.prep_seconds);
    assert!(home_occupant(&life.citizens[0], venue, room.bed));
    let v = life.venues.get(venue).unwrap();
    assert!(v.slots[room.prep as usize].is_free());
    assert!(v.slots[room.seat as usize].is_free());
    let account = life.household(id).unwrap();
    assert_eq!((account.pantry, account.consumed), (1, 1));
    assert!(account.satiety_s > 0.);
    assert_eq!(life.resident_balance_cents(id), Some(125));
    assert_eq!(
        life.household_events()
            .filter(|e| e.kind == "serving")
            .count(),
        1
    );
    assert!(life.daily_drives(id).unwrap().hunger < 0.9);
}

#[test]
fn a_morning_meal_waits_for_the_residents_alarm_and_respects_a_changed_shift() {
    let (mut life, _, _, _) = kitchen(true, 0.9);
    let c = &mut life.citizens[0];
    c.schedule.push(ScheduleBlock {
        start_hour: 7.5,
        place_id: 41,
        place_kind: PlaceKind::Workplace,
        is_dog_walk: false,
        is_cashier_shift: false,
    });
    let a = c.rest_hours();
    assert!(a.includes(0.) && a.includes(a.wake - 0.1));
    assert!(!a.includes(a.wake) && !a.includes(a.breakfast));
    assert!(!appetite(c, a.wake, 0.9, 0.));
    assert!(appetite(c, a.breakfast + 0.01, 0.9, 0.));
    c.schedule[1].start_hour += 0.5;
    let b = c.rest_hours();
    assert!(b.breakfast > a.breakfast + 0.1);
    assert!(!appetite(c, a.breakfast, 0.9, 0.));
    assert!(!appetite(c, 7.98, 0.9, 0.));
}

#[test]
fn only_an_occupied_aligned_bed_receives_a_reversible_contact() {
    let (mut life, _, id, venue) = kitchen(true, 0.9);
    let room = life.kitchens.rooms[&venue];
    let c = &life.citizens[0];
    assert!(life.resident_bed(c, [0.; 2]).is_none());
    let yaw = c.yaw;
    let foot = [
        c.pos[0] - yaw.sin() * 0.37,
        c.y + 0.5,
        c.pos[1] - yaw.cos() * 0.37,
    ];
    let origin = [c.pos[0] - 3., c.pos[1] - 2.];
    assert!(
        life.register_resident_bed(venue, room.prep, foot, 1.65, 2.)
            .is_err()
    );
    assert!(
        life.register_resident_bed(venue, room.bed, [f64::NAN; 3], 1.65, 2.)
            .is_err()
    );
    life.register_resident_bed(venue, room.bed, foot, 1.65, 2.)
        .unwrap();
    assert!(
        life.register_resident_bed(venue, room.bed, foot, 1.65, 2.)
            .is_err()
    );
    if let CitizenLeg::InVenue { dwell_s, .. } = &mut life.citizens[0].leg {
        *dwell_s = 60.;
    }
    let c = &life.citizens[0];
    let rest = c.rest_hours();
    for (h, expected) in [
        (rest.bedtime + 3. / 3600., 0.5_f32),
        (2., 1.),
        (rest.wake - 3. / 3600., 0.5),
    ] {
        life.beds.local_hour = h;
        let bed = life
            .interaction_pose(c, origin)
            .and_then(|p| p.bed)
            .unwrap();
        assert!((bed.progress - expected).abs() < 0.001);
        assert!((bed.point[0] as f64 + origin[0] - foot[0]).abs() < 1e-6);
    }
    life.beds.local_hour = rest.wake;
    assert!(life.resident_bed(c, origin).is_none());
    life.beds.local_hour = 2.;
    life.venues
        .get_mut(venue)
        .unwrap()
        .release_slot(room.bed, id);
    assert!(life.resident_bed(c, origin).is_none());
}
