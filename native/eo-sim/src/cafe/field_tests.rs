//! Cross-system checks using the same residents, layout, venue and fixed step as play.
use super::{
    tests::{record, town_seed},
    *,
};
use crate::{
    interaction::{Claim, Contact, Use, fixture},
    social::{RelationKind, RelationshipEdge},
    vehicles::Fleet,
};
use std::{mem::size_of, sync::Arc, time::Instant};

const START: f64 = 9.0;
const DT: f64 = 0.1;
const FOCUS: P2 = [0.0; 2];

fn tick(life: &mut LifeSim, net: &Network, frame: usize) {
    let t = frame as f64 * DT;
    life.step(
        net,
        &Fleet::default(),
        FOCUS,
        START + t / 3600.0,
        t,
        DT,
        &[],
    );
}

#[test]
fn nearby_service_prepares_actual_lines_before_they_are_audible() {
    use std::collections::BTreeMap;
    let (net, mut life, _, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    let mut prepared = BTreeMap::new();
    let mut leads = [None; 3];
    let mut last = None;
    for frame in 0..3000 {
        tick(&mut life, &net, frame);
        for e in life.recent_dialogue_events() {
            if last.is_some_and(|seq| seq >= e.utterance_id) {
                continue;
            }
            last = Some(e.utterance_id);
            if !e.exchange || e.text.is_empty() {
                continue;
            }
            let key = (e.speaker_id, e.listener_id, e.text.clone(), e.emotion_tag);
            if e.lookahead_prebuffer {
                prepared.entry(key).or_insert(frame);
                continue;
            }
            let Some(start) = prepared.remove(&key) else {
                continue;
            };
            let stage = if e.text.starts_with("Your ") {
                2
            } else if e.text.starts_with("One ") {
                1
            } else if e.text.contains("please") {
                0
            } else {
                continue;
            };
            let lead = (frame - start) as f64 * DT;
            if lead >= 1.0 {
                leads[stage].get_or_insert(lead);
            }
        }
        if leads.iter().all(Option::is_some) {
            break;
        }
    }
    eprintln!("native service cache lead, order/confirmation/ready in seconds {leads:?}");
    assert!(
        leads.iter().all(Option::is_some),
        "missing real turns with at least 1 s of preparation: {leads:?}"
    );
}

fn add_cafe(life: &mut LifeSim, x: f64) -> (VenueId, u32) {
    let mut place = life.places.get(0).unwrap().clone();
    place.building_id = format!("shop-{x}");
    place.door.pos[0] += x;
    place.centroid = place.door.pos;
    let at = Placing {
        origin: [x, 1.5, 0.0],
        into: [0.0, -1.0],
        mirrored: false,
    };
    let venue = life
        .venues
        .register(record().layout(&place.building_id, &place.name, &at));
    let pid = Arc::make_mut(&mut life.places).push_place(place);
    (venue, pid)
}

fn first_adult(life: &LifeSim) -> usize {
    life.citizens
        .iter()
        .position(|c| c.profile.age_group == AgeGroup::Adult && !c.profile.is_unhoused)
        .unwrap()
}

#[test]
fn scheduled_employee_walks_to_the_counter_and_resumes_the_next_appointment() {
    use crate::life::Occupation;
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    life.citizens.truncate(1);
    let worker = &mut life.citizens[0];
    let id = worker.id;
    let home = 20;
    let start = life.places.get(home).unwrap().door.pos;
    let workplace = 41;
    worker.profile.occupation = Occupation::BaristaChef;
    worker.home_place = home;
    worker.work_place = 0;
    worker.active_block = 0;
    worker.pos = start;
    worker.schedule = vec![
        ScheduleBlock {
            start_hour: 0.0,
            place_id: home,
            place_kind: PlaceKind::Home,
            is_cashier_shift: false,
            is_dog_walk: false,
        },
        ScheduleBlock {
            start_hour: 9.0,
            place_id: 0,
            place_kind: PlaceKind::Cafe,
            is_cashier_shift: true,
            is_dog_walk: false,
        },
        ScheduleBlock {
            start_hour: 9.25,
            place_id: workplace,
            place_kind: PlaceKind::Workplace,
            is_cashier_shift: false,
            is_dog_walk: false,
        },
    ];
    worker.leg = CitizenLeg::InsidePortal {
        place_id: home,
        place_kind: PlaceKind::Home,
        macro_dest: None,
        macro_progress: 0.0,
    };
    worker.materialized = true;
    let mut previous = start;
    let mut walked = false;
    let mut served = false;
    let mut checked = false;
    let mut entered = false;
    let mut cover = ID_NONE;
    for frame in 0..600 {
        tick(&mut life, &net, frame);
        let staff = &life.citizens[0];
        assert_eq!(staff.id, id);
        assert_eq!(life.citizens.len(), 2);
        let v = life.venues.get(vid).unwrap();
        let owner = v.counter.as_ref().unwrap().barista;
        if frame == 0 {
            cover = owner;
            assert_ne!(cover, id, "a commuter at home cannot open the register");
        }
        assert_eq!(life.active_cafe_decisions().filter(|d| d.staff && d.venue == vid).count(), 1);
        let d = life.cafe_decision(id).unwrap();
        assert!(life.cafe_active(id));
        assert!(matches!(
            d.intent,
            CafeIntent::Approach | CafeIntent::Enter | CafeIntent::Work
        ));
        let moved = geom::hypot(staff.pos[0] - previous[0], staff.pos[1] - previous[1]);
        assert!(moved < 0.4, "worker skipped {moved:.2} m at frame {frame}");
        previous = staff.pos;
        walked |= bound_for(staff, 0) && moved > 0.0;
        let just_entered = !entered && in_venue(staff, vid);
        entered |= just_entered;
        if life.cafe_decision(cover).unwrap().interrupted {
            assert_eq!(owner, cover, "an interrupted employee retained the register");
        }
        if !entered {
            assert_eq!(owner, cover);
            assert!(!d.staff);
        }
        if matches!(
            staff.leg,
            CitizenLeg::InVenue {
                stage: VenueStage::CafeWork,
                slot_id: Some(_),
                ..
            }
        ) {
            assert_eq!(owner, id);
            assert!(d.staff);
            assert_eq!(v.checkout_lanes[0].cashier_id, id);
            assert_eq!(life.cafe_decision(cover).unwrap().intent, CafeIntent::Leave);
            served = true;
            break;
        }
        if just_entered {
            assert_eq!(owner, cover);
            assert!(life.interrupt_cafe(cover));
        }
        if !checked {
            checked = true;
            assert!(life.set_cafe_balance(id, 1_203));
        }
    }
    assert!(walked && entered && served);
    assert_eq!(life.cafe_diagnostics().resumed, 1);
    assert_eq!(life.cafe_diagnostics().orders, 0);
    assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 1_203);
    let fleet = Fleet::default();
    for frame in 600..900 {
        let time = frame as f64 * DT;
        life.step(&net, &fleet, FOCUS, 9.25 + time / 3600.0, time, DT, &[]);
        let staff = &life.citizens[0];
        assert_eq!(staff.id, id);
        if bound_for(staff, workplace) {
            assert!(!life.cafe_active(id));
            assert_eq!(staff.active_block, 2);
            assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 1_203);
            assert!(
                life.venues
                    .get(vid)
                    .unwrap()
                    .slots
                    .iter()
                    .all(|s| s.occupant != id)
            );
            // The same opening employee returns. No second copy is needed
            // when the ordinary shift finishes before the venue closes.
            for next in frame + 1..frame + 200 {
                let time = next as f64 * DT;
                life.step(&net, &fleet, FOCUS, 9.25 + time / 3600.0, time, DT, &[]);
                assert_eq!(life.citizens.len(), 2);
                let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
                if counter.barista == cover && life.cafe_active(cover) {
                    assert!(life.cafe_decision(cover).unwrap().staff);
                    assert_eq!(life.cafe_diagnostics().orders, 0);
                    assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 1_203);
                    return;
                }
            }
            panic!("the original opening employee did not return");
        }
    }
    panic!("scheduled employee remained at the counter after the shift");
}

#[test]
fn assigned_employee_at_the_workplace_enters_once_without_buying() {
    use crate::life::Occupation;
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    life.citizens.truncate(1);
    let worker = &mut life.citizens[0];
    let id = worker.id;
    worker.profile.occupation = Occupation::BaristaChef;
    worker.materialized = true;
    worker.pos = life.places.get(0).unwrap().door.pos;
    worker.active_block = 0;
    worker.leg = CitizenLeg::InsidePortal {
        place_id: 0,
        place_kind: PlaceKind::Cafe,
        macro_dest: None,
        macro_progress: 0.0,
    };
    worker.schedule = vec![ScheduleBlock {
        start_hour: 0.0,
        place_id: 0,
        place_kind: PlaceKind::Cafe,
        is_cashier_shift: true,
        is_dog_walk: false,
    }];
    let mut last = worker.pos;
    assert!(life.set_cafe_balance(id, 713));
    let mut entered = false;
    for frame in 0..500 {
        tick(&mut life, &net, frame);
        let c = &life.citizens[0];
        let v = life.venues.get(vid).unwrap();
        assert_eq!(life.citizens.len(), 2);
        assert_eq!(c.id, id);
        assert!((last[0] - c.pos[0]).hypot(last[1] - c.pos[1]) < 0.4);
        last = c.pos;
        entered |= in_venue(c, vid);
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 713);
        assert_eq!(life.cafe_diagnostics().payments, 0);
        if v.checkout_lanes[0].cashier_id == id {
            assert!(entered && life.cafe_decision(id).unwrap().staff);
            assert_eq!(v.counter.as_ref().unwrap().barista, id);
            assert_eq!(life.active_cafe_decisions().filter(|d| d.staff).count(), 1);
            return;
        }
    }
    panic!("employee stayed at the workplace portal");
}

#[test]
fn reopening_waits_for_the_same_employee_to_reach_the_counter() {
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.citizens.clear();
    life.enable_cafe_life = true;
    tick(&mut life, &net, 0);
    let id = life.venues.get(vid).unwrap().counter.as_ref().unwrap().barista;
    let fleet = Fleet::default();
    let mut frame = 1;
    // Close the day and let the employee finish cleaning, walk out and go home.
    for _ in 0..14_000 {
        let t = frame as f64 * DT;
        life.step(&net, &fleet, FOCUS, 20.0, t, DT, &[]);
        frame += 1;
        if !life.cafe_active(id) && matches!(life.citizens[0].leg, CitizenLeg::InsidePortal { place_kind: PlaceKind::Home, .. }) {
            break;
        }
    }
    assert!(!life.cafe_active(id));
    let mut approaching = false;
    for n in frame..frame + 1_200 {
        tick(&mut life, &net, n);
        let c = &life.citizens[0];
        let v = life.venues.get(vid).unwrap();
        let counter = v.counter.as_ref().unwrap();
        assert_eq!(life.citizens.len(), 1);
        assert_eq!(counter.barista, id);
        approaching |= bound_for(c, 0);
        if counter.day == Day::Open {
            assert!(approaching && in_venue(c, vid));
            assert!(matches!(c.leg, CitizenLeg::InVenue { stage: VenueStage::CafeWork, .. }));
            assert_eq!(v.checkout_lanes[0].cashier_id, id);
            return;
        }
        assert_eq!(counter.day, Day::Shut);
    }
    panic!("the original opening employee did not return");
}

#[test]
fn an_unpaid_customer_leaves_a_stalled_register_without_a_charge() {
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    life.citizens.truncate(1);
    let guest = life.citizens[0].id;
    assert!(life.dispatch_citizen_to(&net, guest, 0));
    let mut order = None;
    for frame in 0..2_600 {
        tick(&mut life, &net, frame);
        let v = life.venues.get(vid).unwrap();
        let worker = v.counter.as_ref().unwrap().barista;
        let Some(d) = life.cafe_decision(guest) else { continue };
        if d.intent == CafeIntent::Order {
            order.get_or_insert((frame, d.balance_cents, d.patience_s));
        }
        let Some((start, balance, patience)) = order else { continue };
        assert_eq!(d.balance_cents, balance);
        assert_eq!(life.cafe_diagnostics().payments, 0);
        if d.intent == CafeIntent::Leave {
            assert_eq!(d.outcome, CafeOutcome::QueueTooLong);
            assert!((frame - start) as f64 * DT <= patience + 0.2);
            assert!(v.checkout_slot_for(guest).is_none());
            assert_eq!(v.counter.as_ref().unwrap().at_till, None);
            assert_eq!(life.cafe_diagnostics().long_queues, 1);
            return;
        }
        if !life.cafe_decision(worker).unwrap().interrupted {
            assert!(life.interrupt_cafe(worker));
        }
    }
    panic!("the guest never left a stalled till");
}

#[test]
fn a_cafe_keeps_service_marks_clear_even_between_orders() {
    use crate::{cafe_life::claim_seat, venues::SmartSlotKind as Slot};

    let (_, mut life, vid, _) = town_seed(START, 5);
    let v = life.venues.get_mut(vid).unwrap();
    let mut taken = 0;
    while let Some(seat) = claim_seat(v, 100 + taken, taken as usize) {
        let chair = &v.slots[seat as usize];
        for mark in v.slots.iter().filter(|s| {
            matches!(s.kind, Slot::CheckoutRegisterShopper | Slot::CheckoutQueueSlot)
                || s.kind == Slot::CafePickup && s.group == 0
        }) {
            assert!((chair.pos[0] - mark.pos[0]).hypot(chair.pos[2] - mark.pos[2]) >= 0.75);
        }
        taken += 1;
    }
    // The shipped floorplan has one chair by the line and one stool
    // by the pickup. The other chair and stool at those tables stay usable.
    assert_eq!(taken, 8);
    assert_eq!(v.slots.iter().filter(|s| s.kind == Slot::CafeSeat && s.is_free()).count(), 2);
    assert!(v.join_checkout_queue(99, 1, 90.).is_some());
    assert!(v.claim_in_group(Slot::CafePickup, 0, 98).is_some());
}

#[test]
fn a_friend_can_use_a_clear_chair_but_cannot_displace_a_waiting_customer() {
    use crate::{cafe_life::claim_seat, venues::SmartSlotKind as Slot};

    let (_, mut life, _, _) = town_seed(START, 5);
    let mut layout = record();
    layout.pickup = [0., 4.];
    layout.waiting = vec![[-1.5, 3., 0.]];
    layout.seats = vec![
        [-0.75, 4., 0., 0.46, 0.],  // exactly at clearance
        [0.70, 4., 0., 0.46, 0.],   // too close to pickup and the line
        [-1.5, 2.8, 90., 0.46, 0.], // beside the waiting mark
    ];
    let pose = Placing { origin: [20., 1., 15.], into: [1., 0.], mirrored: true };
    let vid = life.venues.register(layout.layout("test", "Corner", &pose));
    let v = life.venues.get_mut(vid).unwrap();
    let waiting = v.claim_in_group(Slot::CafePickup, 1, 41).unwrap();
    let seat = claim_seat(v, 42, 0).unwrap();
    assert_eq!(v.slots[seat as usize].pos, pose.point(-0.75, 4.));
    v.counter.as_mut().unwrap().friends.push([42, 43]);
    assert_eq!(claim_seat(v, 43, 0), None);
    v.release_slot(waiting, 41);
    let seat = claim_seat(v, 43, 0).unwrap();
    assert_eq!(v.slots[seat as usize].pos, pose.point(-1.5, 2.8));
}

#[test]
fn a_customer_carrying_a_drink_cannot_reserve_a_route_through_an_occupied_till() {
    use crate::{cafe_life::walk_to_seat, venues::SmartSlotKind as Slot};
    let (_, mut life, _, _) = town_seed(START, 5);
    let mut room = record();
    room.tables.clear();
    // Stand clear of the bench corner so the seat itself is the final mark.
    room.seats = vec![[2.05, 4.22, 0., 0.46, 0.]];
    let at = Placing { origin: [12., 0., -14.], into: [1., 0.], mirrored: true };
    let from = at.point(room.pickup[0], room.pickup[1]);
    let mut layout = room.layout("one-aisle", "Corner", &at);
    layout.nav_nodes.clear();
    layout.nav_edges.clear();
    let vid = life.venues.register(layout);
    let venue = life.venues.get_mut(vid).unwrap();
    let till = venue.slots.iter().find(|s| s.kind == Slot::CheckoutRegisterShopper).unwrap().id;
    let seat = venue.slots.iter().find(|s| s.kind == Slot::CafeSeat).unwrap().id;
    let goal = venue.slots[seat as usize].pos;
    assert!(venue.walk_clear([from[0], from[2]], [goal[0], goal[2]]));
    let pay = venue.slots[till as usize].pos;
    assert!(crate::geom::dist_to_polyline(
        &[[from[0], from[2]], [goal[0], goal[2]]], pay[0], pay[2],
    ) < crate::venues::SERVICE_CLEARANCE);
    venue.slots[till as usize].occupant = 82;
    assert!(walk_to_seat(venue, from, 24, 0).is_none());
    assert!(venue.slots[seat as usize].is_free());
    assert_eq!(venue.slots[till as usize].occupant, 82);
    venue.release_slot(till, 82);
    let (claimed, path) = walk_to_seat(venue, from, 24, 0).unwrap();
    assert_eq!(claimed, seat);
    assert_eq!(path.last(), Some(&venue.slots[seat as usize].pos));
}

#[test]
fn a_friend_beyond_a_blocked_aisle_cannot_reserve_an_unreachable_seat() {
    use crate::{cafe_life::walk_to_seat, venues::{InteriorNavNode, SmartSlotKind as Slot}};
    let (_, mut life, _, _) = town_seed(START, 5);
    let mut record = record();
    record.tables.clear();
    record.seats = vec![
        [0.2, 5.62, 0., 0.46, 0.],
        [1.2, 5.62, 0., 0.46, 0.],
        [-1.9, 2.7, 0., 0.46, 1.],
    ];
    let at = Placing { origin: [0.; 3], into: [0., 1.], mirrored: false };
    let mut layout = record.layout("aisle", "Corner", &at);
    let from = at.point(1.2, 4.1);
    let far = at.point(1.2, 5.62);
    layout.nav_edges = vec![(0, 1)];
    layout.nav_nodes = vec![InteriorNavNode { pos: from }, InteriorNavNode { pos: far }];
    let vid = life.venues.register(layout);
    let v = life.venues.get_mut(vid).unwrap();
    assert!(v.find_path(from, far).is_empty());
    let seats: Vec<_> = v.slots.iter().filter(|s| s.kind == Slot::CafeSeat).map(|s| s.id).collect();
    v.slots[seats[0] as usize].occupant = 42;
    v.counter.as_mut().unwrap().friends.push([42, 43]);
    let (seat, route) = walk_to_seat(v, from, 43, 0).unwrap();
    assert_eq!(seat, seats[2]);
    assert_eq!(route.last(), Some(&v.slots[seat as usize].pos));
    assert_eq!(walk_to_seat(v, from, 44, 0), None);
    assert!(v.slots[seats[1] as usize].is_free());
}

#[test]
fn a_blocked_pickup_releases_a_paid_order_without_a_second_charge() {
    use crate::{interaction::belonging, venues::SmartSlotKind as Slot};

    // The customer can be blocked before claiming the stand or after
    // claiming it, when another body enters the collection area.
    for occupied in [true, false] {
        let (net, mut life, vid, _) = town_seed(START, 5);
        life.enable_cafe_life = true;
        life.citizens.truncate(1);
        let guest = life.citizens[0].id;
        assert!(life.dispatch_citizen_to(&net, guest, 0));
        let v = life.venues.get_mut(vid).unwrap();
        let pickup = v.slots.iter().find(|s| s.kind == Slot::CafePickup && s.group == 0).unwrap();
        let (slot, point) = (pickup.id, pickup.pos);
        if occupied {
            assert_eq!(v.claim_in_group(Slot::CafePickup, 0, 99), Some(slot));
        }
        let mut blocked = None;
        for frame in 0..3_000 {
            tick(&mut life, &net, frame);
            let Some(d) = life.cafe_decision(guest) else { continue };
            if blocked.is_none()
                && (occupied && d.intent == CafeIntent::Wait && d.outcome == CafeOutcome::Served
                    || !occupied && d.intent == CafeIntent::Collect)
            {
                assert_eq!(life.cafe_diagnostics().payments, 1);
                blocked = Some((frame, d.patience_s, d.balance_cents));
                if !occupied {
                    life.set_player_kinematics(point, [0.; 3], 0.);
                }
                continue;
            }
            let Some((start, patience, balance)) = blocked else { continue };
            assert_eq!(d.balance_cents, balance);
            if d.intent != CafeIntent::Leave {
                continue;
            }
            assert_eq!(d.outcome, CafeOutcome::QueueTooLong);
            assert!(((frame - start) as f64 * DT - patience).abs() < 0.3);
            assert_eq!(life.cafe_diagnostics().payments, 1);
            let v = life.venues.get(vid).unwrap();
            assert!(v.slots.iter().all(|s| s.occupant != guest));
            assert!(!v.counter.as_ref().unwrap().is_ready(guest));
            assert!(life.interactions.get(belonging(guest, Use::Carry)).is_none());
            let contact = life.interactions.get(fixture(vid, slot)).unwrap();
            assert_ne!(contact.reserved, Some(guest));
            assert_ne!(contact.occupant, Some(guest));
            break;
        }
        assert_eq!(life.cafe_diagnostics().long_queues, 1);
    }
}

#[test]
fn dormant_venue_opens_for_a_followed_resident_without_copying_staff() {
    let (net, mut life, near, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    let (far, _) = add_cafe(&mut life, 900.0);
    let idx = first_adult(&life);
    let id = life.citizens[idx].id;
    let mut home = life
        .places
        .get(life.citizens[idx].home_place)
        .unwrap()
        .clone();
    home.building_id = "across-town".into();
    home.door.pos = [910.0, 14.0];
    home.centroid = home.door.pos;
    let home_id = Arc::make_mut(&mut life.places).push_place(home);
    let c = &mut life.citizens[idx];
    c.pos = [910.0, 14.0];
    c.home_place = home_id;
    c.leg = CitizenLeg::InsidePortal {
        place_id: home_id,
        place_kind: PlaceKind::Home,
        macro_dest: None,
        macro_progress: 0.0,
    };
    c.schedule = vec![ScheduleBlock {
        start_hour: 0.0,
        place_id: home_id,
        place_kind: PlaceKind::Home,
        is_cashier_shift: false,
        is_dog_walk: false,
    }];
    c.active_block = 0;
    tick(&mut life, &net, 0);
    let counter = |life: &LifeSim, vid| {
        let c = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
        (c.day, c.barista)
    };
    let front = counter(&life, near);
    assert_eq!(front.0, Day::Open);
    assert_eq!(counter(&life, far), (Day::Unseen, ID_NONE));
    assert!(!life.cafe_active(id));
    let before = life.citizens.len();
    assert!(life.follow_citizen(Some(id)));
    tick(&mut life, &net, 1);
    let remote = counter(&life, far);
    assert_eq!(remote.0, Day::Open);
    assert_ne!(remote.1, front.1);
    assert_eq!(life.citizens.len(), before + 1);
    assert!(life.cafe_active(remote.1));
    assert!(life.citizens[idx].materialized);
    assert!(life.follow_citizen(None));
    for frame in 2..25 {
        tick(&mut life, &net, frame);
    }
    assert!(life.follow_citizen(Some(id)));
    tick(&mut life, &net, 25);
    assert_eq!(counter(&life, near), front);
    assert_eq!(counter(&life, far), remote);
    assert_eq!(life.citizens.len(), before + 1);
}

#[test]
fn scheduled_door_wins_over_a_closer_optional_cafe() {
    let (net, mut life, near, _) = town_seed(START, 5);
    let (far, place) = add_cafe(&mut life, 175.0);
    life.enable_cafe_life = true;
    let idx = first_adult(&life);
    let id = life.citizens[idx].id;
    let c = &mut life.citizens[idx];
    c.favorite_cafe = 0;
    c.schedule = vec![ScheduleBlock {
        start_hour: 0.0,
        place_id: place,
        place_kind: PlaceKind::Cafe,
        is_cashier_shift: false,
        is_dog_walk: false,
    }];
    c.active_block = 0;
    assert!(life.dispatch_citizen_to(&net, id, place));
    tick(&mut life, &net, 0);
    let d = life.cafe_decision(id).unwrap();
    assert_eq!(d.venue, far);
    assert_eq!(d.intent, CafeIntent::Approach);
    assert_eq!(d.target, life.venues.get(far).unwrap().door_center);
    assert_ne!(d.target, life.venues.get(near).unwrap().door_center);
    assert!(bound_for(&life.citizens[idx], place));
}

#[test]
fn known_friends_pair_without_enrolling_a_newcomer() {
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    let adults: Vec<_> = life
        .citizens
        .iter()
        .filter(|c| c.profile.age_group == AgeGroup::Adult && !c.profile.is_unhoused)
        .map(|c| c.id)
        .collect();
    let (a, b, visitor) = (adults[0], adults[1], adults[2]);
    let stranger = RelationshipEdge {
        affinity: 0.0,
        familiarity: 0.0,
        kind: RelationKind::Stranger,
        grievance: 0.0,
        last_interaction_s: f64::NEG_INFINITY,
    };
    for &id in &adults {
        for actor in [a, b, visitor] {
            life.social.graph.set_edge(actor, id, stranger);
        }
    }
    life.social.graph.set_edge(
        a,
        b,
        RelationshipEdge {
            kind: RelationKind::Friend,
            affinity: 0.9,
            familiarity: 0.8,
            ..stranger
        },
    );
    for id in [a, b, visitor] {
        assert!(life.dispatch_citizen_to(&net, id, 0));
    }
    tick(&mut life, &net, 0);
    let counter = life.venues.get(vid).unwrap().counter.as_ref().unwrap();
    assert_eq!(counter.friend_of(a), Some(b));
    assert_eq!(counter.friend_of(b), Some(a));
    assert_eq!(counter.friend_of(visitor), None);
    assert_eq!(life.cafe_decision(a).unwrap().partner, Some(b));
    assert_eq!(life.cafe_decision(b).unwrap().partner, Some(a));
    assert!(life.cafe_active(visitor));
    assert_eq!(life.cafe_decision(visitor).unwrap().partner, None);
}

#[test]
fn a_departing_guest_can_answer_without_blocking_the_exit() {
    let (net, mut life, _, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    for frame in 0..3_000 {
        tick(&mut life, &net, frame);
        let now = frame as f64 * DT;
        let Some(d) = life.active_cafe_decisions().find(|d| {
            !d.staff && d.intent == CafeIntent::Leave
                && matches!(life.citizens[d.actor_index].leg,
                    CitizenLeg::InVenue { stage: VenueStage::ExitVenue, .. })
                && !life.recent_dialogue_events().iter().any(|e| {
                    e.speaker_id == d.cid && !e.lookahead_prebuffer
                        && now < e.started_at_s + f64::from(e.est_duration_s)
                })
        }).cloned() else { continue };
        let id = d.cid;
        let pos = life.citizens[d.actor_index].pos;
        let interrupts = life.cafe_diagnostics().interruptions;
        assert!(life.follow_citizen(Some(id)));
        let [x, y, z] = life.followed_position().unwrap();
        life.set_dialogue_listener(Some([x + 1., y + 1.62, z]));
        assert!(!life.interrupt_resident(id));
        assert!(life.wave_at_followed(id, now));
        assert!(!life.wave_at_followed(id, now));
        assert!(!life.resident_interrupted(id));
        assert_eq!(life.cafe_decision(id).unwrap().intent, CafeIntent::Leave);
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, d.balance_cents);
        assert_eq!(life.cafe_diagnostics().interruptions, interrupts);
        assert_eq!(life.behavior_stats().player_waves, 1);
        assert!(life.follow_citizen(None));
        for later in frame + 1..=frame + 30 {
            tick(&mut life, &net, later);
        }
        assert_ne!(life.citizens[d.actor_index].pos, pos);
        assert!(!life.resident_interrupted(id));
        assert_eq!(life.behavior_stats().player_waves, 1);
        return;
    }
    panic!("no unoccupied guest reached the exit");
}

#[test]
fn a_wave_from_the_follow_camera_is_heard_once_at_the_counter() {
    use crate::behavior::{MemoryKind, PLAYER_ACTOR_ID};
    let (net, mut life, _, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    for frame in 0..2400 {
        tick(&mut life, &net, frame);
        let Some(d) = life
            .active_cafe_decisions()
            .find(|d| d.intent == CafeIntent::Order)
            .cloned()
        else {
            continue;
        };
        let id = d.cid;
        let now = frame as f64 * DT;
        assert!(life.follow_citizen(Some(id)));
        let [x, y, z] = life.followed_position().unwrap();
        let eye = [x + 1., y + 1.55, z];
        life.set_dialogue_listener(Some([x + 80., y + 1.55, z]));
        assert!(!life.wave_at_followed(id, now));
        life.set_dialogue_listener(Some(eye));
        assert!(!life.wave_at_followed(id + 1, now));
        assert!(life.wave_at_followed(id, now));
        assert!(!life.wave_at_followed(id, now));
        tick(&mut life, &net, frame + 1);
        assert_eq!(life.citizens[d.actor_index].last_social.look_at_world, eye);
        assert_eq!(life.cafe_diagnostics().interruptions, 1);
        assert!(
            life.citizen_memories(id)
                .iter()
                .any(|m| m.actor_id == PLAYER_ACTOR_ID && m.kind == MemoryKind::FriendlyGreeting)
        );
        assert!(
            life.recent_dialogue_events()
                .iter()
                .any(|e| e.speaker_id == id && !e.exchange && !e.text.is_empty())
        );
        for f in frame + 2..frame + 45 {
            tick(&mut life, &net, f);
        }
        assert!(!life.resident_interrupted(id));
        assert_eq!(life.cafe_diagnostics().resumed, 1);
        assert_eq!(life.cafe_decision(id).unwrap().item, d.item);
        return;
    }
    panic!("no customer reached the register");
}

#[test]
fn payment_needs_an_owned_uninterrupted_press_before_the_balance_changes() {
    use crate::interaction::HandAction;
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    let mut target = None;
    let mut interrupted = false;
    let mut resumed = false;
    let mut pressed = false;
    let mut paid = None;
    for frame in 0..2_400 {
        tick(&mut life, &net, frame);
        if target.is_none() {
            target = life.active_cafe_decisions()
                .find(|d| d.intent == CafeIntent::Order)
                .map(|d| (d.cid, d.balance_cents, d.slot.unwrap()));
        }
        let Some((id, before, slot)) = target else { continue };
        let d = life.cafe_decision(id).unwrap().clone();
        let c = &life.citizens[d.actor_index];
        let hand = life.interaction_pose(c, [0., 0.]).and_then(|pose| pose.hand)
            .filter(|h| h.action == HandAction::Press);
        if let Some(balance) = paid {
            assert_eq!(d.balance_cents, balance);
            if d.intent == CafeIntent::Wait {
                assert!(hand.is_none());
                return;
            }
            continue;
        }
        if d.intent == CafeIntent::Pay {
            assert!(interrupted && resumed && pressed);
            assert!(d.balance_cents < before);
            paid = Some(d.balance_cents);
            continue;
        }
        assert_eq!(d.balance_cents, before);
        if d.interrupted {
            assert!(hand.is_none());
            assert!(!pressed);
            continue;
        }
        if let Some(h) = hand {
            assert_eq!(h.object_id, fixture(vid, slot));
            let contact = life.interactions.get(h.object_id).unwrap();
            assert_eq!(contact.occupant, Some(id));
            assert!(!contact.suspended);
            if !interrupted && h.weight >= 0.99 {
                assert!(life.interrupt_cafe(id));
                interrupted = true;
            } else if interrupted {
                if h.weight < 0.9 {
                    resumed = true;
                }
                pressed |= h.weight >= 0.99;
            }
        }
    }
    panic!("the interrupted payment did not complete");
}

#[test]
fn a_paused_order_keeps_exclusive_use_of_the_terminal() {
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    for frame in 0..2_400 {
        tick(&mut life, &net, frame);
        let Some(order) = life
            .active_cafe_decisions()
            .find(|d| d.intent == CafeIntent::Order)
            .cloned()
        else {
            continue;
        };
        let id = order.cid;
        let (_, slot, registered) = life.venues.get(vid).unwrap().checkout_slot_for(id).unwrap();
        assert!(registered);
        let terminal = fixture(vid, slot);
        let c = life.interactions.get(terminal).unwrap();
        assert_eq!(c.action, Use::Pay);
        assert_eq!(c.occupant, Some(id));
        let point = c.point;
        assert!(life.interrupt_cafe(id));
        let other = life
            .citizens
            .iter()
            .find(|c| c.id != id && !life.cafe_active(c.id))
            .unwrap()
            .id;
        let queued = life.interactions.request(other, terminal, Use::Pay);
        assert!(matches!(queued, Claim::Queued(_)));
        assert_eq!(life.interactions.request(other, terminal, Use::Pay), queued);
        assert_eq!(
            life.interactions.engage(other, terminal, point),
            Claim::Unavailable
        );
        assert_eq!(
            life.interactions.engage(id, terminal, point),
            Claim::Unavailable
        );
        life.interactions.release(other, terminal);
        tick(&mut life, &net, frame + 1);
        let c = life.interactions.get(terminal).unwrap();
        assert!(c.suspended && c.reserved == Some(id) && c.occupant == Some(id));
        assert!(!c.waiting.contains(&other));
        assert_eq!(
            life.cafe_decision(id).unwrap().balance_cents,
            order.balance_cents
        );
        for later in frame + 2..frame + 500 {
            tick(&mut life, &net, later);
            let d = life.cafe_decision(id).unwrap();
            if d.intent == CafeIntent::Pay {
                assert!(d.balance_cents < order.balance_cents);
                assert_eq!(d.item, order.item);
                assert!(!life.interactions.get(terminal).unwrap().suspended);
                assert_eq!(
                    (
                        life.cafe_diagnostics().interruptions,
                        life.cafe_diagnostics().resumed
                    ),
                    (1, 1)
                );
                return;
            }
        }
        panic!("guest {id} did not resume the pending purchase");
    }
    panic!("no customer reached a terminal");
}

#[test]
fn an_appointment_after_payment_keeps_the_sale_and_cancels_the_wait() {
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    for frame in 0..2_400 {
        tick(&mut life, &net, frame);
        let Some(sale) = life
            .active_cafe_decisions()
            .find(|d| d.intent == CafeIntent::Pay)
            .cloned()
        else {
            continue;
        };
        let id = sale.cid;
        let c = &mut life.citizens[sale.actor_index];
        let workplace = c.work_place;
        c.schedule = vec![
            ScheduleBlock {
                start_hour: 0.,
                place_id: c.home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            },
            ScheduleBlock {
                start_hour: START + (frame as f64 * DT + 18.) / 3600.,
                place_id: workplace,
                place_kind: PlaceKind::Workplace,
                is_cashier_shift: false,
                is_dog_walk: false,
            },
        ];
        c.active_block = 0;
        let before = life.cafe_diagnostics().early_departures;
        for later in frame + 1..frame + 600 {
            tick(&mut life, &net, later);
            let d = life.cafe_decision(id).unwrap();
            assert_eq!(d.balance_cents, sale.balance_cents);
            assert_ne!(d.intent, CafeIntent::Collect);
            if !life.cafe_active(id) {
                assert!(life.cafe_diagnostics().early_departures > before);
                let v = life.venues.get(vid).unwrap();
                assert!(v.checkout_slot_for(id).is_none());
                assert!(v.slots.iter().all(|s| s.occupant != id));
                let counter = v.counter.as_ref().unwrap();
                assert!(!counter.is_ready(id));
                assert!(
                    counter
                        .ordered
                        .iter()
                        .chain(&counter.making)
                        .all(|cup| cup.guest != id)
                );
                assert!(life.interactions.contacts().all(|o| o.occupant != Some(id)
                    && o.reserved != Some(id)
                    && !o.waiting.contains(&id)));
                assert!(bound_for(&life.citizens[sale.actor_index], workplace));
                return;
            }
        }
        panic!("paid guest {id} missed the next trip");
    }
    panic!("no payment");
}

#[test]
fn an_interrupted_sip_satisfies_hunger_only_after_resuming() {
    let (net, mut life, _, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    for frame in 0..7_000 {
        tick(&mut life, &net, frame);
        let Some(start) = life
            .active_cafe_decisions()
            .find(|d| {
                d.intent == CafeIntent::Drink
                    && d.age_s < DT
                    && d.hunger > 0.06
                    && d.commitment_s > 45.0
            })
            .cloned()
        else {
            continue;
        };
        let id = start.cid;
        let seat = start.slot.unwrap();
        let position = life.citizens[start.actor_index].pos;
        assert!(life.interrupt_cafe(id));
        for later in frame + 1..frame + 120 {
            tick(&mut life, &net, later);
            let d = life.cafe_decision(id).unwrap();
            assert_eq!(d.slot, Some(seat));
            assert_eq!(life.citizens[d.actor_index].pos, position);
            assert_eq!(d.balance_cents, start.balance_cents);
            if d.interrupted {
                assert_eq!(d.intent, CafeIntent::Pause);
                assert!(d.hunger >= start.hunger);
            } else if d.hunger < start.hunger {
                assert!(later - frame >= 50, "a pause counted toward the sip");
                assert!(d.hunger < start.hunger - 0.04);
                assert!(d.fatigue <= start.fatigue);
                assert_eq!(life.cafe_diagnostics().resumed, 1);
                println!(
                    "guest {id} hunger {:.3} to {:.3}, sip completed in {} steps",
                    start.hunger,
                    d.hunger,
                    later - frame
                );
                return;
            }
        }
        panic!("guest {id} never finished the interrupted sip");
    }
    panic!("no hungry guest drank at a table");
}

/// Release only. Instant brackets just the synchronous CPU simulation. It includes
/// scheduler preemption, excludes setup, reporting and sorting, and does not use
/// a renderer or model worker. Use /usr/bin/time -l on the test binary for RSS.
// Compare the simulation thread's CPU time to wall time for the same step.
// Both matter on a loaded host. This is only linked into the macOS test.
#[cfg(target_os = "macos")]
fn thread_nanos() -> u64 {
    unsafe extern "C" {
        fn clock_gettime_nsec_np(clock: u32) -> u64;
    }
    // SAFETY: Darwin <time.h> defines this thread CPU clock as 16.
    // The function takes no pointers and only reads the calling thread.
    const CLOCK_THREAD_CPUTIME_ID: u32 = 16;
    unsafe { clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) }
}

#[test]
#[ignore = "measure release CPU cost with --ignored --nocapture --test-threads=1"]
fn cafe_step_cpu_ab_ba() {
    const SEED: u32 = 5;
    const WARMUP: usize = 120;
    const SAMPLES: usize = 900;
    let mut population = None;
    let mut totals = [None, None];
    for (round, order) in [[false, true], [true, false]].into_iter().enumerate() {
        for enabled in order {
            let (net, mut life, _, _) = town_seed(START, SEED);
            life.populate_near(&net, FOCUS, 300., 180, START);
            for x in [70.0, 135.0, 215.0, 900.0] {
                add_cafe(&mut life, x);
            }
            life.enable_cafe_life = enabled;
            let fleet = Fleet::default();
            let residents = life.citizens.len();
            assert_eq!(*population.get_or_insert(residents), residents);
            let mut times = Vec::with_capacity(SAMPLES);
            #[cfg(target_os = "macos")]
            let mut thread_times = Vec::with_capacity(SAMPLES);
            for frame in 0..WARMUP + SAMPLES {
                let t = frame as f64 * DT;
                #[cfg(target_os = "macos")]
                let cpu = thread_nanos();
                let before = Instant::now();
                std::hint::black_box(life.step(&net, &fleet, FOCUS, START + t / 3600., t, DT, &[]));
                let elapsed = before.elapsed();
                if frame >= WARMUP {
                    #[cfg(target_os = "macos")]
                    thread_times.push(thread_nanos() - cpu);
                    times.push(elapsed.as_nanos());
                }
            }
            #[cfg(target_os = "macos")]
            {
                let wall_peak = (0..SAMPLES).max_by_key(|&i| times[i]).unwrap();
                let cpu_peak = (0..SAMPLES).max_by_key(|&i| thread_times[i]).unwrap();
                let at_peak = thread_times[wall_peak];
                thread_times.sort_unstable();
                let us = |n: u64| n as f64 / 1_000.;
                println!(
                    "round={} enabled={enabled} thread_us p50={:.2} p95={:.2} max={:.2} cpu_peak_frame={} wall_peak_frame={} cpu_at_wall_peak_us={:.2}",
                    round + 1,
                    us(thread_times[SAMPLES.div_ceil(2) - 1]),
                    us(thread_times[(SAMPLES * 95).div_ceil(100) - 1]),
                    us(thread_times[SAMPLES - 1]),
                    cpu_peak + WARMUP,
                    wall_peak + WARMUP,
                    us(at_peak)
                );
            }
            times.sort_unstable();
            let quantile =
                |percent: usize| times[(SAMPLES * percent).div_ceil(100) - 1] as f64 / 1_000.0;
            let near = life
                .citizens
                .iter()
                .filter(|c| {
                    (c.pos[0] - FOCUS[0]).hypot(c.pos[1] - FOCUS[1])
                        <= crate::life::MATERIALIZE_RADIUS_M
                })
                .count();
            let materialized = life.citizens.iter().filter(|c| c.materialized).count();
            let ledger = life
                .citizens
                .iter()
                .filter(|c| life.cafe_decision(c.id).is_some())
                .count();
            let active = life.active_cafe_decisions().count();
            let contacts = life.interactions.contacts().count();
            // Lower bound on retained payload. Excludes heap members, account
            // internals, allocator overhead and the rest of the simulation.
            let shallow_bytes = life.citizens.capacity() * size_of::<Citizen>()
                + ledger * size_of::<CafeDecision>()
                + contacts * size_of::<Contact>();
            let stats = life.cafe_diagnostics();
            let summary = (
                near,
                materialized,
                ledger,
                active,
                contacts,
                stats.visits,
                stats.payments,
            );
            assert_eq!(*totals[enabled as usize].get_or_insert(summary), summary);
            assert!(near > 0 && materialized > 0);
            if enabled {
                assert!(stats.visits > 0 && ledger >= active && active > 0 && contacts > 0);
            } else {
                assert_eq!((ledger, active, contacts), (0, 0, 0));
            }
            println!(
                "round={} enabled={} seed={} warmup={} samples={} step_us p50={:.2} p95={:.2} max={:.2} residents={} near={} materialized={} ledger={} active={} contacts={} shallow_bytes={} visits={} orders={} payments={} served={}",
                round + 1,
                enabled,
                SEED,
                WARMUP,
                SAMPLES,
                quantile(50),
                quantile(95),
                quantile(100),
                residents,
                near,
                materialized,
                ledger,
                active,
                contacts,
                shallow_bytes,
                stats.visits,
                stats.orders,
                stats.payments,
                stats.served
            );
        }
    }
}

#[test]
fn locked_door_releases_the_latch_and_turns_the_guest_away() {
    use crate::interaction::DoorLeaf;
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    life.citizens.truncate(1);
    let id = life.citizens[0].id;
    let home = life.citizens[0].home_place;
    let v = life.venues.get(vid).unwrap();
    let [x, y, z] = v.door_center;
    let [nx, nz] = v.door_normal;
    let latch = [x + 0.36 * nz, y + 1.0, z - 0.36 * nx];
    let leaf = DoorLeaf {
        latch,
        closed_latch: latch,
        normal: [nx, 0., nz],
        clearance: 0.,
        pulls_out: false,
        locked: true,
        blocked: true,
    };
    life.interactions.present_door(vid, Some(leaf));
    assert!(life.dispatch_citizen_to(&net, id, 0));
    let mut held = false;
    let mut patience_started = None;
    for frame in 0..3_000 {
        tick(&mut life, &net, frame);
        let c = &life.citizens[0];
        let request = life.interactions.present_door(vid, Some(leaf));
        let depth = (c.pos[0] - x) * nx + (c.pos[1] - z) * nz;
        if in_venue(c, vid) {
            assert!(depth >= 0.25, "the guest crossed the locked leaf");
        }
        if request.actor == Some(id) {
            held = true;
            assert!(!request.open);
        }
        let d = life.cafe_decision(id).unwrap();
        if life.cafe_active(id) && (c.pos[0] - x).hypot(c.pos[1] - z) < 1.6 {
            patience_started.get_or_insert(frame);
        }
        if d.outcome == CafeOutcome::Closed {
            let elapsed = (frame - patience_started.unwrap()) as f64 * DT;
            assert!((elapsed - d.patience_s).abs() < 0.25);
            assert!(held && !life.cafe_active(id));
            assert_ne!(request.actor, Some(id));
            assert!(bound_for(c, home));
            assert_eq!(life.cafe_diagnostics().orders, 0);
            assert_eq!(life.cafe_diagnostics().closed, 1);
            return;
        }
    }
    panic!("a locked door held the guest indefinitely");
}

#[test]
fn residents_wait_for_the_physical_leaf_and_release_the_latch() {
    use crate::interaction::{DoorLeaf, Use};
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    let v = life.venues.get(vid).unwrap();
    let [x, y, z] = v.door_center;
    let [nx, nz] = v.door_normal;
    let handle = [x + 0.36 * nz, y + 1.0, z - 0.36 * nx];
    let mut leaf = DoorLeaf {
        latch: handle,
        closed_latch: handle,
        normal: [nx, 0., nz],
        clearance: 0.,
        pulls_out: false,
        locked: false,
        blocked: true,
    };
    let mut grip = None;
    let mut open = None;
    let mut crossed = false;
    let mut released = false;
    let mut saw_hand = false;
    for frame in 0..1600 {
        let request = life.interactions.present_door(vid, Some(leaf));
        if let Some(cid) = request.actor {
            let d = life.cafe_decision(cid).unwrap();
            let c = &life.citizens[d.actor_index];
            if !d.staff && grip.is_none() {
                grip = Some((cid, frame));
            }
            saw_hand |= life
                .interaction_pose(c, [0.; 2])
                .and_then(|p| p.hand)
                .is_some_and(|h| {
                    life.interactions
                        .get(h.object_id)
                        .is_some_and(|o| o.action == Use::Open && o.point == handle)
                });
            if request.open
                && let Some((id, start)) = grip
                && cid == id
            {
                assert!(
                    frame >= start + 2,
                    "door started before the hand reached the latch"
                );
                open.get_or_insert(frame);
            }
        }
        if let Some((id, _)) = grip {
            let c = &life.citizens[life.cafe_decision(id).unwrap().actor_index];
            let depth = (c.pos[0] - x) * nx + (c.pos[1] - z) * nz;
            if leaf.blocked {
                assert!(depth >= 0.25, "crossed a blocked doorway at {depth}m");
            } else {
                crossed |= depth < -0.30;
                released |= request.actor != Some(id);
            }
        }
        if open.is_some_and(|start| frame >= start + 16) {
            leaf.clearance = 0.93;
            leaf.blocked = false;
            leaf.latch = [x - 0.33 * nz - nx * 0.80, y + 1., z + 0.33 * nx - nz * 0.80];
        }
        tick(&mut life, &net, frame);
        if crossed && released && life.cafe_diagnostics().orders > 0 {
            break;
        }
    }
    println!(
        "leaf grip={grip:?} requested={open:?} hand={saw_hand} crossed={crossed} released={released}"
    );
    assert!(saw_hand && open.is_some() && crossed && released);
    assert!(life.cafe_diagnostics().orders > 0);
    life.interactions.present_door(vid, None);
    assert!(life.interactions.door_request(vid).is_none());
}

#[test]
fn a_distant_district_starts_with_the_configured_population_only_once() {
    let (net, mut life, _, _) = town_seed(5.5, 5);
    let initial = life.citizens.len();
    life.enable_district_streaming = true;
    life.enable_cafe_life = true;
    let mut home = life.places.get(1).unwrap().clone();
    home.door.pos = [1900., 12.];
    home.centroid = home.door.pos;
    home.building_id = "remote-home".into();
    Arc::make_mut(&mut life.places).push_place(home);
    let focus = [1900., 0.];
    life.ensure_populated_around(&net, focus, 5.5);
    assert_eq!(life.citizens.len(), 2 * initial);
    life.ensure_populated_around(&net, FOCUS, 5.5);
    life.ensure_populated_around(&net, focus, 5.5);
    assert_eq!(life.resident_count(), 2 * initial);
}

#[test]
fn a_new_district_draws_local_residents_when_the_first_cohort_is_full() {
    use crate::life::{MAX_RETAINED_CITIZENS, MAX_STREAMED_CITIZENS};
    let (net, mut life, _, _) = town_seed(START, 5);
    life.populate_near(&net, FOCUS, 300.0, 88, START);
    life.enable_cafe_life = true;
    life.enable_district_streaming = true;
    life.rain_intensity = 0.5;
    let idx = life
        .citizens
        .iter()
        .position(|c| {
            matches!(
                c.leg,
                CitizenLeg::InsidePortal {
                    place_kind: PlaceKind::Home | PlaceKind::Workplace,
                    ..
                }
            ) && c.profile.age_group == AgeGroup::Adult
        })
        .unwrap();
    let first = life.citizens[idx].id;
    let home = life.citizens[idx].home_place;
    assert!(life.set_cafe_balance(first, 1_927));
    let mut sample = life.places.get(home).unwrap().clone();
    // Six ordinary districts, each with a mixture of dwelling and office
    // entrances. No guest is dispatched, placed in a café or given a target.
    for district in 1..=6 {
        let x = 900.0 * f64::from(district);
        for i in 0..16 {
            sample.building_id = format!("block-{district}-{i}");
            sample.door.pos = [x + 3.0 * f64::from(i) - 24.0, 18.0];
            sample.centroid = sample.door.pos;
            sample.kind = if i % 2 == 0 {
                PlaceKind::Home
            } else {
                PlaceKind::Workplace
            };
            sample.residential_units = u32::from(sample.kind == PlaceKind::Home);
            Arc::make_mut(&mut life.places).push_place(sample.clone());
        }
    }
    let (vid, _) = add_cafe(&mut life, 5_400.0);
    let fleet = Fleet::default();
    let run = |life: &mut LifeSim, n: usize, x: f64| {
        let t = n as f64 * DT;
        life.step(&net, &fleet, [x, 0.0], START + t / 3600.0, t, DT, &[]);
    };
    for n in 0..=5 {
        run(&mut life, n, 900.0 * n as f64);
    }
    let before = life.citizens.len();
    assert!(
        before >= MAX_STREAMED_CITIZENS,
        "retained only {before} residents"
    );
    assert!(life.citizens.iter().all(
        |c| c.pos[0] < 5_000.0 || c.profile.occupation == crate::life::Occupation::BaristaChef
    ));
    run(&mut life, 6, 5_400.0);
    let count = life.citizens.len();
    assert!(count > before && count <= MAX_RETAINED_CITIZENS);
    let local = life.citizens[before..]
        .iter()
        .filter(|c| {
            life.places
                .get(c.home_place)
                .is_some_and(|p| (p.door.pos[0] - 5_400.0).abs() < 50.0)
        })
        .count();
    assert!(local > 0);
    let mut peak = 0;
    let mut first_guest = None;
    for n in 7..=2_000 {
        run(&mut life, n, 5_400.0);
        peak = peak.max(life.citizens.iter().filter(|c| c.materialized).count());
        if first_guest.is_none() {
            first_guest = life
                .active_cafe_decisions()
                .find(|d| d.venue == vid && !d.staff)
                .map(|d| d.cid);
        }
        if life
            .venues
            .get(vid)
            .unwrap()
            .counter
            .as_ref()
            .unwrap()
            .served
            > 0
        {
            break;
        }
    }
    let served = life
        .venues
        .get(vid)
        .unwrap()
        .counter
        .as_ref()
        .unwrap()
        .served;
    let stats = life.cafe_diagnostics();
    println!(
        "districts: before={before} retained={count} local={local} peak={peak} first_guest={first_guest:?} served={served} {stats:?}"
    );
    assert!(first_guest.is_some() && served > 0);
    assert!(peak <= MAX_STREAMED_CITIZENS);
    assert!(stats.candidates.nearby_adults > 0 && stats.candidates.venues == 1);
    assert_eq!(life.citizens.len(), count);
    assert_eq!(life.citizens[idx].id, first);
    assert_eq!(life.citizens[idx].home_place, home);
    assert_eq!(life.cafe_decision(first).unwrap().balance_cents, 1_927);
    run(&mut life, 2_001, 0.0);
    run(&mut life, 2_002, 5_400.0);
    assert_eq!(life.citizens.len(), count);
}

#[test]
fn resident_roster_retries_a_full_district_after_pins_release_while_still() {
    use crate::life::{MAX_RETAINED_CITIZENS, MAX_STREAMED_CITIZENS};
    let dawn = 5.5;
    let (net, mut life, _, _) = town_seed(dawn, 5);
    life.enable_cafe_life = true;
    life.enable_district_streaming = true;
    let initial = life.citizens.len();
    life.populate_near(&net, FOCUS, 300.0, MAX_RETAINED_CITIZENS - initial, dawn);
    let first = life.citizens[first_adult(&life)].id;
    let mut sample = life.places.get(1).unwrap().clone();
    // Build the initial household block, then fill every extended slot
    // with a retained resident while the first block is sleeping.
    let mut original = Vec::new();
    for district in 1..=11 {
        let x = f64::from(district) * 900.0;
        for kind in [PlaceKind::Home, PlaceKind::Workplace] {
            sample.building_id = format!("reentry-{district}-{kind:?}");
            sample.door.pos = [x, 12.0];
            sample.centroid = sample.door.pos;
            sample.kind = kind;
            sample.residential_units = u32::from(kind == PlaceKind::Home);
            Arc::make_mut(&mut life.places).push_place(sample.clone());
        }
        life.ensure_populated_around(&net, [x, 0.0], dawn);
        let cohort = &life.citizens[MAX_RETAINED_CITIZENS..];
        if district == 1 {
            original.extend(cohort.iter().map(|c| c.id));
        } else {
            life.pinned_citizens.extend(cohort.iter().map(|c| c.id));
        }
    }
    assert_eq!(
        life.citizens.len(),
        MAX_RETAINED_CITIZENS + MAX_STREAMED_CITIZENS
    );
    assert_eq!(life.pinned_citizens.len(), MAX_STREAMED_CITIZENS);
    let id = original[0];
    let saved = life.citizen_pos(id).unwrap();
    assert!(life.dormant_citizen(id).is_some());
    assert!(life.set_cafe_balance(id, 1_729));
    life.social.graph.set_edge(
        id,
        first,
        RelationshipEdge {
            kind: RelationKind::Friend,
            familiarity: 0.8,
            affinity: 0.9,
            grievance: 0.0,
            last_interaction_s: 0.0,
        },
    );
    let known = life.resident_count();
    let focus = [900.0, 0.0];
    let fleet = Fleet::default();
    let step = |life: &mut LifeSim, n: usize| {
        let t = DT * n as f64;
        life.step(&net, &fleet, focus, dawn + t / 3600.0, t, DT, &[]);
    };
    step(&mut life, 0);
    assert!(
        life.dormant_citizen(id).is_some(),
        "no slot was free on arrival"
    );
    life.pinned_citizens.clear();
    for n in 1..=30 {
        step(&mut life, n);
        if life.dormant_citizen(id).is_none() {
            break;
        }
    }
    let restored = life
        .citizens
        .iter()
        .position(|c| c.id == id)
        .expect("stationary reentry starved");
    assert!(life.citizens[restored].materialized);
    assert_eq!(life.citizen_pos(id), Some(saved));
    assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 1_729);
    assert_eq!(life.cafe_decision(id).unwrap().actor_index, restored);
    assert_eq!(
        life.social.graph.get(id, first).unwrap().kind,
        RelationKind::Friend
    );
    assert_eq!(life.resident_count(), known);
    assert_eq!(
        life.citizens.len(),
        MAX_RETAINED_CITIZENS + MAX_STREAMED_CITIZENS
    );
}

#[test]
fn resident_roster_keeps_households_and_wallets_across_district_revisits() {
    use crate::life::{MAX_RETAINED_CITIZENS, MAX_STREAMED_CITIZENS};
    use crate::stalls::{StallInput, StallKind, StallStatus};
    use std::collections::HashSet;

    let (net, mut life, venue, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    life.enable_district_streaming = true;
    life.enable_vehicles = true;
    let first = first_adult(&life);
    let landmark = life.citizens[first].id;
    let landmark_home = life.citizens[first].home_place;
    life.pin_citizen(landmark);
    let mut sample = life.places.get(landmark_home).unwrap().clone();
    let fleet = Fleet::default();
    let mut step = 0;
    let mut visit = |life: &mut LifeSim, x: f64| {
        let t = step as f64 * DT;
        step += 1;
        life.step(&net, &fleet, [x, 0.0], START + t / 3600.0, t, DT, &[]);
    };
    visit(&mut life, 0.0);
    let staff = life
        .venues
        .get(venue)
        .unwrap()
        .counter
        .as_ref()
        .unwrap()
        .barista;
    let staff_index = life.citizens.iter().position(|c| c.id == staff).unwrap();
    let mut seen = HashSet::new();
    let mut remembered = Vec::new();
    let mut peak = 0;
    // Some doors are close enough to be in view. Others are on the next
    // block, with ordinary commuter trips and parked cars still present.
    for district in 1..=24 {
        let x = f64::from(district) * 900.0;
        let mut stalls = Vec::new();
        for i in 0..24 {
            sample.building_id = format!("roster-{district}-{i}");
            let dx = if i < 18 {
                f64::from(i) - 9.0
            } else {
                90.0 + f64::from(i)
            };
            sample.door.pos = [x + dx, 14.0];
            sample.centroid = sample.door.pos;
            sample.kind = if i % 3 == 0 {
                PlaceKind::Workplace
            } else {
                PlaceKind::Home
            };
            sample.residential_units = u32::from(sample.kind == PlaceKind::Home);
            Arc::make_mut(&mut life.places).push_place(sample.clone());
            stalls.push(StallInput {
                stall_id: (district * 100 + i) as u64,
                pos: [x + 7.0 * f64::from(i) - 40.0, 22.0],
                heading: 0.0,
                length: 6.0,
                width: 2.5,
                kind: StallKind::CurbParallel,
                street_key: format!("district-{district}"),
            });
        }
        life.stalls.ingest_stalls(&net, &stalls);
        let old_population = life.resident_count();
        visit(&mut life, x);
        assert!(
            life.resident_count() > old_population,
            "no new residents in district {district}"
        );
        let local: Vec<_> = life
            .citizens
            .iter()
            .filter(|c| {
                life.places
                    .get(c.home_place)
                    .is_some_and(|p| (p.door.pos[0] - x).abs() < 160.0)
            })
            .map(|c| c.id)
            .collect();
        assert!(!local.is_empty());
        assert!(local.iter().all(|&cid| seen.insert(cid)));
        peak = peak.max(life.citizens.iter().filter(|c| c.materialized).count());
        assert_eq!(life.citizens[first].id, landmark);
        assert_eq!(life.citizens[first].home_place, landmark_home);
        assert_eq!(life.citizens[staff_index].id, staff);
        assert_eq!(life.cafe_decision(staff).unwrap().actor_index, staff_index);
        assert_eq!(
            life.citizens
                .iter()
                .map(|c| c.id)
                .collect::<HashSet<_>>()
                .len(),
            life.citizens.len()
        );
        if old_population > MAX_RETAINED_CITIZENS && district <= 21 {
            for cid in local {
                let c = life.citizens.iter().find(|c| c.id == cid).unwrap();
                if c.profile.age_group != AgeGroup::Adult
                    || !matches!(
                        c.leg,
                        CitizenLeg::InsidePortal {
                            macro_dest: None,
                            ..
                        }
                    )
                {
                    continue;
                }
                let Some(car) = c.owned_car.as_ref().filter(|car| car.parked) else {
                    continue;
                };
                let record = (
                    cid,
                    c.home_place,
                    c.profile.household_id,
                    c.profile.child_id,
                    c.walker_id,
                    c.schedule.len(),
                    car.vehicle_id,
                    car.current_stall.unwrap(),
                    x,
                );
                assert!(life.set_cafe_balance(cid, 1_927));
                life.social.graph.set_edge(
                    cid,
                    landmark,
                    RelationshipEdge {
                        kind: RelationKind::Friend,
                        familiarity: 0.8,
                        affinity: 0.9,
                        grievance: 0.0,
                        last_interaction_s: 0.0,
                    },
                );
                remembered.push(record);
            }
        }
    }
    assert!(life.resident_count() > MAX_RETAINED_CITIZENS);
    assert!(life.resident_count() > life.citizens.len());
    assert!(life.citizens.len() <= MAX_RETAINED_CITIZENS + MAX_STREAMED_CITIZENS);
    assert!(peak <= MAX_STREAMED_CITIZENS);
    let &(cid, home, household, child, walker, blocks, vehicle, stall, x) = remembered
        .iter()
        .find(|(id, ..)| life.dormant_citizen(*id).is_some())
        .expect("parked household asleep");
    assert_eq!(life.cafe_decision(cid).unwrap().balance_cents, 1_927);
    assert!(life.set_cafe_balance(cid, 2_031));
    let saved = life.citizen_pos(cid).unwrap();
    assert_eq!(
        life.stalls.get(stall).unwrap().status,
        StallStatus::Occupied {
            citizen_id: cid,
            vehicle_id: vehicle,
        }
    );
    assert!(life.follow_citizen(Some(cid)));
    assert_eq!(life.followed_position(), Some(saved));
    let index = life.citizens.iter().position(|c| c.id == cid).unwrap();
    let c = &life.citizens[index];
    assert_eq!(
        (c.home_place, c.profile.household_id, c.profile.child_id),
        (home, household, child)
    );
    assert_eq!((c.walker_id, c.schedule.len()), (walker, blocks));
    assert_eq!(c.owned_car.as_ref().unwrap().vehicle_id, vehicle);
    assert_eq!(life.cafe_decision(cid).unwrap().actor_index, index);
    assert_eq!(life.cafe_decision(cid).unwrap().balance_cents, 2_031);
    assert_eq!(
        life.social.graph.get(cid, landmark).unwrap().kind,
        RelationKind::Friend
    );
    let total = life.resident_count();
    let peer = remembered
        .iter()
        .find(|(id, ..)| *id != cid && life.dormant_citizen(*id).is_some())
        .expect("second district resident asleep");
    visit(&mut life, peer.8);
    assert!(
        life.citizens
            .iter()
            .any(|c| c.id == peer.0 && c.materialized)
    );
    assert_eq!(life.followed_citizen(), Some(cid));
    assert_eq!(life.citizens[index].id, cid);
    assert!(life.follow_citizen(None));
    visit(&mut life, x);
    assert_eq!(life.resident_count(), total);
    assert_eq!(life.cafe_decision(cid).unwrap().balance_cents, 2_031);
    assert!(life.pinned_citizens.contains(&landmark));
    assert_eq!(life.citizens[staff_index].id, staff);
    println!(
        "districts=24 known={total} retained={} peak={peak} revived={cid}",
        life.citizens.len()
    );
}

#[test]
fn a_parked_car_does_not_cancel_an_optional_walk_to_the_cafe() {
    use crate::life::{OwnedVehicle, RESIDENT_VEHICLE_ID_BASE};
    use crate::output::VehicleBodyHint;
    use crate::stalls::{StallInput, StallKind};
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.citizens.truncate(1);
    life.enable_cafe_life = true;
    life.enable_vehicles = true;
    life.rain_intensity = 0.8;
    let c = &mut life.citizens[0];
    let id = c.id;
    let home = 1;
    let pos = life.places.get(home).unwrap().door.pos;
    c.pos = pos;
    c.home_place = home;
    c.active_block = 0;
    c.schedule = vec![ScheduleBlock {
        start_hour: 0.0,
        place_id: home,
        place_kind: PlaceKind::Home,
        is_cashier_shift: false,
        is_dog_walk: false,
    }];
    c.leg = CitizenLeg::InsidePortal {
        place_id: home,
        place_kind: PlaceKind::Home,
        macro_dest: None,
        macro_progress: 0.0,
    };
    let input = StallInput {
        stall_id: 77,
        pos: [pos[0], pos[1] + 5.0],
        heading: 0.0,
        length: 6.0,
        width: 2.5,
        kind: StallKind::CurbParallel,
        street_key: "residential".into(),
    };
    assert_eq!(life.stalls.ingest_stalls(&net, &[input]), 1);
    let vehicle_id = RESIDENT_VEHICLE_ID_BASE + id;
    assert!(life.stalls.occupy(77, id, vehicle_id));
    let stall = life.stalls.get(77).unwrap();
    c.owned_car = Some(OwnedVehicle {
        vehicle_id,
        kind: 0,
        body_hint: VehicleBodyHint::Sedan,
        len: 4.6,
        wid: 1.9,
        home_stall: Some(77),
        current_stall: Some(77),
        pos: stall.pos,
        heading: stall.heading,
        speed: 0.0,
        travelled: 0.0,
        lane: stall.lane,
        arc: stall.lane_arc,
        braking: false,
        turn_side: 0,
        driver_door_open: 0.0,
        passenger_door_open: 0.0,
        lock_flash: false,
        parked: true,
        stop_hold_s: 0.0,
        stop_released: false,
        horn_timer_s: 0.0,
    });
    for n in 0..400 {
        tick(&mut life, &net, n);
        if life.cafe_active(id) {
            assert!(bound_for(&life.citizens[0], 0));
            assert_eq!(life.after_exit[&id].0, home);
            let d = life.cafe_decision(id).unwrap();
            assert_eq!(d.venue, vid);
            assert_eq!(d.intent, CafeIntent::Approach);
            assert!(life.citizens[0].owned_car.as_ref().unwrap().parked);
            assert!(life.stalls.claimed_stall_ids().contains(&77));
            tick(&mut life, &net, n + 1);
            assert!(life.cafe_active(id));
            assert_eq!(life.cafe_diagnostics().departures, 0);
            return;
        }
    }
    panic!("the resident did not take shelter");
}

#[test]
fn an_existing_cafe_block_uses_the_room_after_it_streams_in() {
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.enable_cafe_life = true;
    life.citizens.truncate(1);
    let c = &mut life.citizens[0];
    let id = c.id;
    c.schedule = vec![ScheduleBlock {
        start_hour: 8.0,
        place_id: 0,
        place_kind: PlaceKind::Cafe,
        is_cashier_shift: false,
        is_dog_walk: false,
    }];
    c.active_block = 0;
    c.leg = CitizenLeg::InsidePortal {
        place_id: 0,
        place_kind: PlaceKind::Cafe,
        macro_dest: None,
        macro_progress: 0.0,
    };
    c.pos = life.places.get(0).unwrap().door.pos;
    let before = c.pos;
    tick(&mut life, &net, 0);
    assert_eq!(life.cafe_diagnostics().candidates.scheduled, 1);
    assert_eq!(life.cafe_decision(id).unwrap().venue, vid);
    assert!(
        geom::hypot(
            life.citizens[0].pos[0] - before[0],
            life.citizens[0].pos[1] - before[1]
        ) < 0.4
    );
    for frame in 1..100 {
        tick(&mut life, &net, frame);
        if in_venue(&life.citizens[0], vid) {
            assert!(life.cafe_active(id));
            return;
        }
    }
    panic!("the existing appointment never reached the fitted room");
}

#[test]
fn a_passing_resident_can_pause_a_homeward_walk_and_keep_the_destination() {
    let (net, mut life, vid, _) = town_seed(START, 5);
    life.citizens.truncate(1);
    life.enable_cafe_life = true;
    life.rain_intensity = 0.8;
    let id = life.citizens[0].id;
    let home = 1;
    let end = life.places.get(home).unwrap().door.pos;
    let c = &mut life.citizens[0];
    c.pos = [5.0, 14.0];
    c.home_place = home;
    c.schedule = vec![ScheduleBlock {
        start_hour: 0.0,
        place_id: home,
        place_kind: PlaceKind::Home,
        is_cashier_shift: false,
        is_dog_walk: false,
    }];
    c.active_block = 0;
    assert!(life.dispatch_citizen_to(&net, id, home));
    for frame in 0..300 {
        let previous = life.citizens[0].pos;
        tick(&mut life, &net, frame);
        if life.cafe_active(id) {
            let d = life.cafe_decision(id).unwrap();
            assert_eq!(d.venue, vid);
            assert!(life.cafe_diagnostics().candidates.passing > 0);
            assert_eq!(life.after_exit[&id], (home, PlaceKind::Home, end));
            let pos = life.citizens[0].pos;
            assert!(geom::hypot(pos[0] - previous[0], pos[1] - previous[1]) < 0.4);
            return;
        }
        assert!(bound_for(&life.citizens[0], home));
    }
    panic!("the passer-by did not evaluate the open venue");
}
