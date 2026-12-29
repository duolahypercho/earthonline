//! The physical reach is necessary but does not grant a station claim.
use super::*;
use crate::cafe::{Cup, Work, tests::town_seed};

fn fixture_at_serve(pair: bool) -> (Venue, Citizen, Interactions) {
    let (_, life, vid, _) = town_seed(9., 5);
    let mut worker = life.citizens[0].clone();
    let mut v = life.venues.get(vid).unwrap().clone();
    let mark = v.slots.iter_mut().find(|s| {
        s.kind == Slot::CafeCounter && s.group == Work::Serve as u16
    }).unwrap();
    mark.occupant = worker.id;
    let mark = mark.clone();
    worker.materialized = true;
    worker.held_prop = HeldPropKind::CoffeeCup;
    worker.pos = [mark.pos[0], mark.pos[2]];
    worker.y = v.floor_y;
    worker.yaw = mark.heading;
    worker.speed = 0.;
    worker.leg = CitizenLeg::InVenue {
        venue_id: vid, place_id: 0, stage: VenueStage::CafeWork,
        nav_path: vec![mark.pos], nav_idx: 1, slot_id: Some(mark.id),
        dwell_s: 0., shelves_left: 0, checkout_lane: None,
    };
    let counter = v.counter.as_mut().unwrap();
    counter.barista = worker.id;
    counter.work = Work::Serve;
    counter.left = 0.01;
    counter.making = Some(Cup { guest: 80, milk: false });
    if pair {
        counter.ordered.push_back(Cup { guest: 81, milk: false });
        counter.paired_guest = Some(81);
    }
    let mut objects = Interactions::default();
    for other in [false, true].into_iter().take(if pair { 2 } else { 1 }) {
        let shoulder = station_point(&mark, [if other { 0.18 } else { -0.18 }, 1.37, 0.]);
        let point = release_point(&objects, &v, shoulder, pair, other).unwrap();
        let id = belonging(80 + u32::from(other), Use::Carry);
        let mut cup = Contact::new(id, vid, Use::Carry, point, [0., 1., 0.], CUP_RADIUS, 0.8);
        cup.owner = Some(worker.id);
        assert!(objects.advertise(cup));
        assert_eq!(objects.request(worker.id, id, Use::Carry), Claim::Ready);
        assert_eq!(objects.engage(worker.id, id, shoulder), Claim::Ready);
    }
    assert!(objects.can_release_drink(&v, &worker));
    (v, worker, objects)
}

#[test]
fn both_pads_require_live_cups_and_the_current_serve_claim() {
    let (mut v, worker, mut objects) = fixture_at_serve(true);
    let first = belonging(80, Use::Carry);
    let second = belonging(81, Use::Carry);
    assert_ne!(objects.get(first).unwrap().point, objects.get(second).unwrap().point);
    for id in [first, second] {
        let original = objects.get(id).unwrap().clone();
        objects.objects.get_mut(&id).unwrap().venue = v.id + 1;
        assert!(!objects.can_release_drink(&v, &worker));
        objects.objects.get_mut(&id).unwrap().venue = v.id;
        objects.objects.get_mut(&id).unwrap().suspended = true;
        assert!(!objects.can_release_drink(&v, &worker));
        objects.objects.insert(id, original);
        assert!(objects.can_release_drink(&v, &worker));
    }
    let mark = v.slots.iter_mut().find(|s| s.group == Work::Serve as u16 && s.kind == Slot::CafeCounter).unwrap();
    let slot = mark.id as usize;
    let shoulder = standing_right_shoulder(worker.pos, worker.yaw, v.floor_y);
    for owner in [ID_NONE, worker.id + 1] {
        v.slots[slot].occupant = owner;
        assert!(serving_grip(&objects, &v, &worker, shoulder).is_none());
        assert!(!objects.can_release_drink(&v, &worker));
        assert!(v.counter.as_ref().unwrap().ready.is_empty());
    }
    v.slots[slot].occupant = worker.id;
    assert!(objects.can_release_drink(&v, &worker));
    v.counter.as_mut().unwrap().step(0.1);
    objects.handover(&v, 0.1);
    let pads = [first, second].map(|id| objects.on_surface(id).unwrap());
    assert_ne!(pads[0], pads[1]);
    for (guest, pad) in [80, 81].into_iter().zip(pads) {
        assert_eq!(objects.get(pad).unwrap().occupant, Some(guest));
    }
}

#[test]
fn a_reached_cup_cannot_be_released_from_another_job_or_venue() {
    let (mut v, worker, objects) = fixture_at_serve(false);
    let shoulder = standing_right_shoulder(worker.pos, worker.yaw, v.floor_y);
    let denied = |actor: &Citizen, room: &Venue| {
        assert!(serving_grip(&objects, room, actor, shoulder).is_none());
        assert!(!objects.can_release_drink(room, actor));
    };
    let mut other = worker.clone();
    other.id += 1;
    denied(&other, &v);
    v.counter.as_mut().unwrap().barista = other.id;
    denied(&worker, &v);
    denied(&other, &v);
    v.counter.as_mut().unwrap().barista = worker.id;
    v.counter.as_mut().unwrap().work = Work::Brew;
    denied(&worker, &v);
    v.counter.as_mut().unwrap().work = Work::Serve;
    for field in 0..4 {
        let mut actor = worker.clone();
        let CitizenLeg::InVenue { venue_id, stage, nav_idx, slot_id, .. } = &mut actor.leg else { unreachable!() };
        match field {
            0 => *venue_id += 1,
            1 => *stage = VenueStage::CafeSeated,
            2 => *nav_idx = 0,
            _ => *slot_id = v.slots.iter().find(|s| s.kind == Slot::CafeCounter && s.group == Work::Brew as u16)
                .map(|s| s.id),
        }
        denied(&actor, &v);
    }
    let mut actor = worker.clone();
    actor.materialized = false;
    denied(&actor, &v);
    let mut actor = worker.clone();
    actor.y += 0.09;
    denied(&actor, &v);
    let mut actor = worker.clone();
    actor.pos[0] += 0.13;
    denied(&actor, &v);
    let mut actor = worker.clone();
    actor.speed = 0.09;
    denied(&actor, &v);
    let mut actor = worker.clone();
    actor.yaw = f64::NAN;
    denied(&actor, &v);
    assert!(objects.can_release_drink(&v, &worker));
}
