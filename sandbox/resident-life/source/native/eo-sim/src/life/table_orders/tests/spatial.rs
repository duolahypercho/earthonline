use super::*;
use crate::{
    property::Action,
    spatial::{
        Destination, Phase, Space, Survey, mesh::Mesh, perception::{Cue, Kind}, solid::Solids,
    },
};
use std::sync::Arc;

fn visit() -> (Lunch, Arc<Survey>, Destination, MeasuredChair) {
    let mut lunch = Lunch::with_chair(true);
    let id = lunch.id;
    private_seat(&mut lunch, id);
    let life = &lunch.life;
    let room = life.venues.get(lunch.venue).unwrap();
    let site = life.observed_property(0).unwrap();
    let seat = &room.slots[lunch.slot as usize];
    let (chair, pan) = room.measured_pan(lunch.slot).unwrap();
    let mark = room.chair_aisle(lunch.slot).unwrap().0;
    let space = Space { address: site.at.clone(), source: site.witness.clone() };
    let slot = site.slots.iter().find(|s| s.slot == chair.slot).unwrap();
    let target = Space { address: slot.at.clone(), source: slot.witness.clone() };
    let c = &life.citizens[1];
    assert_eq!(c.pos, [room.entrance_outside[0], room.entrance_outside[2]]);
    assert!(matches!(c.leg, CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(0), .. }));

    // Follow the same physical aisle used by the seated controller. Split
    // long interior segments only to satisfy the survey mesh's arc limit.
    let mut route = vec![room.entrance_outside, room.door_center, room.entrance_inside];
    route.extend(room.find_path(room.entrance_inside, seat.pos));
    route.dedup();
    assert_eq!(route.last(), Some(&mark));
    let mut points = vec![route[0]];
    let mut zones = vec![0];
    for pair in route.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let n = ((a[0] - b[0]).hypot(a[2] - b[2]) / 0.6).ceil() as usize;
        for i in 1..=n {
            let t = i as f64 / n as f64;
            points.push(if i == n { b } else {
                std::array::from_fn(|j| a[j] + t * (b[j] - a[j]))
            });
            zones.push(1);
        }
    }
    let landing = points.len() as u32 - 1;
    let arcs = (0..landing).map(|i| [i, i + 1]).collect();
    let mesh = Mesh::new(points, zones, arcs).unwrap();
    let mut sign = room.door_center;
    sign[1] += 1.6;
    let mut survey = Survey::new(
        life.property_registry().unwrap().scope().clone(), site.revision, mesh,
        vec![space], vec![Cue { id: 81, at: sign, kind: Kind::Entrance }],
        Vec::new(), Solids::new(Vec::new()).unwrap(), Vec::new(), 0.36, 1.72,
    ).unwrap();
    survey.bind_entrance(81, &site.at.building).unwrap();
    let destination = Destination { target, action: Action::Sit, frontage: 0, entrance: 81, landing, face: pan };
    (lunch, Arc::new(survey), destination, chair)
}

#[test]
fn spatial_table_arrival_hands_the_uncharged_order_to_one_native_controller() {
    let (mut lunch, survey, target, chair) = visit();
    let (id, venue) = (lunch.id, lunch.venue);
    let mark = survey.mesh.point(target.landing);
    let life = &mut lunch.life;
    life.start_spatial_table_walk(id, 0, survey, target, 0, chair).unwrap();
    let mut travelled = 0.;
    let mut entered = false;
    let mut prior = life.citizens[1].pos;
    for tick in 1..=900 {
        let dt = 1. / 60.;
        let time = 32400. + f64::from(tick) * dt;
        life.step(&lunch.net, &Fleet::default(), [0.; 2], time / 3600., time, dt, &[]);
        let c = &life.citizens[1];
        let moved = (c.pos[0] - prior[0]).hypot(c.pos[1] - prior[1]);
        assert!(moved <= c.cruise_speed * dt + 1e-6, "double movement at {tick}");
        travelled += moved;
        prior = c.pos;
        assert_eq!(life.resident_balance_cents(id), Some(900));
        assert!(life.table_meal(id).is_none());
        if let Some(snapshot) = life.spatial_visit(id) {
            assert_ne!(snapshot.phase, Phase::Denied);
            assert_ne!(snapshot.phase, Phase::Unreachable);
            assert_eq!([c.pos[0], c.y, c.pos[1]], snapshot.pose.pos);
            assert!(matches!(c.leg, CitizenLeg::Walking { .. }));
            assert!(life.venues.get(venue).unwrap().slots[chair.slot as usize].is_free());
            entered |= snapshot.zone == 1;
            continue;
        }
        assert!(entered && travelled > 0.5);
        assert_eq!([c.pos[0], c.y, c.pos[1]], mark);
        assert_eq!(c.speed, 0.);
        assert!(matches!(&c.leg, CitizenLeg::InVenue {
            venue_id, place_id: 0, stage: VenueStage::LeisureSeat, nav_idx: 1,
            slot_id: Some(s), nav_path, ..
        } if *venue_id == venue && *s == chair.slot && nav_path.as_slice() == [mark]));
        assert!(life.table_claim_intact(&life.table_orders.live[&id], id, chair.slot));
        return;
    }
    panic!("no native handoff");
}

#[test]
fn spatial_table_walk_refuses_a_changed_pin_or_a_sit_grant_without_an_order() {
    let (mut lunch, survey, target, chair) = visit();
    let (id, life) = (lunch.id, &mut lunch.life);
    let feet = life.citizens[1].pos;
    let wrong = MeasuredChair { generation: chair.generation + 1, ..chair };
    assert!(life.start_spatial_table_walk(id, 0, survey.clone(), target.clone(), 0, wrong).is_err());
    assert!(life.spatial_visit(id).is_none());
    life.abandon_table_order(1);
    assert!(life.start_spatial_table_walk(id, 0, survey, target, 0, chair).is_err());
    assert!(life.spatial_visit(id).is_none());
    assert_eq!(life.citizens[1].pos, feet);
    assert!(life.venues.get(chair.venue).unwrap().slots[chair.slot as usize].is_free());
    assert_eq!(life.resident_balance_cents(id), Some(900));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RestEnd {
    Timer,
    Closing,
    Revoked,
    Interrupted,
    ChangedNext,
    ChangedBlock,
}

fn rest_trip(end: RestEnd) {
    let (mut lunch, survey, target, chair) = visit();
    let (id, venue) = (lunch.id, lunch.venue);
    let life = &mut lunch.life;
    let mark = survey.mesh.point(target.landing);
    let mut onward = life.citizens[1].schedule[1].place_id;
    let feet = life.citizens[1].pos;
    let walker = life.citizens[1].walker_id;
    assert!(life.daily_resident(id));
    life.abandon_table_order(1);
    assert_eq!(life.citizens[1].pos, feet);
    life.start_spatial_rest_walk(id, 0, survey, target, 0, chair, 180, onward).unwrap();
    assert_eq!(life.citizens[1].pos, feet);
    assert!(life.spatial_resting(id));
    let contact = fixture(venue, chair.slot);
    let dt = 1. / 30.;
    let mut seated_at = None;
    let mut rose_at = None;
    let mut exited = false;
    let mut walking_onward = false;
    let mut previous = feet;
    for tick in 1..=30 * 270 {
        let time = 32400. + f64::from(tick) * dt;
        life.step(&lunch.net, &Fleet::default(), [0.; 2], time / 3600., time, dt, &[]);
        let c = &life.citizens[1];
        assert_eq!((c.id, c.walker_id), (id, walker));
        assert_eq!(c.held_prop, HeldPropKind::None);
        assert_eq!(life.resident_balance_cents(id), Some(900));
        assert!(
            !life.cafe_active(id) && !life.food_guest(id),
            "{end:?} at tick {tick} started a service visit (food={}, rest={}): {:?}, {:?}",
            life.food_guest(id), life.spatial_resting(id), life.cafe_decision(id), c.leg
        );
        assert!(!life.table_orders.purchased.contains_key(&id));
        assert!(life.table_meal(id).is_none());
        let distance = (c.pos[0] - previous[0]).hypot(c.pos[1] - previous[1]);
        assert!(distance <= c.cruise_speed * dt + 1e-6, "jump at {tick}: {:?}", c.leg);
        previous = c.pos;
        if let Some(snapshot) = life.spatial_visit(id) {
            assert!(!matches!(snapshot.phase, Phase::Denied | Phase::Unreachable));
            assert!(life.spatial_resting(id));
            assert!(life.venues.get(venue).unwrap().slots[chair.slot as usize].is_free());
            continue;
        }
        match c.leg {
            CitizenLeg::InVenue { stage, venue_id, slot_id, .. } => {
                assert_eq!(venue_id, venue);
                assert!(life.spatial_resting(id));
                if stage == VenueStage::ExitVenue {
                    assert!(rose_at.is_some());
                    assert!(slot_id.is_none());
                    assert!(life.venues.get(venue).unwrap().slots[chair.slot as usize].is_free());
                    exited = true;
                    continue;
                }
                assert_eq!(slot_id, Some(chair.slot));
                let item = life.interactions.get(contact).unwrap();
                assert_eq!((item.reserved, item.occupant), (Some(id), Some(id)));
                match stage {
                    VenueStage::LeisureSeat => assert_eq!([c.pos[0], c.y, c.pos[1]], mark),
                    VenueStage::CafeSitDown => {}
                    VenueStage::CafeSeated => {
                        let start = *seated_at.get_or_insert(tick);
                        let elapsed = f64::from(tick - start) * dt;
                        if end == RestEnd::Interrupted && tick > start + 30 {
                            assert!(life.resident_interrupted(id), "rest resumed after the interruption");
                        } else {
                            assert!((life.remaining_rest_seconds(id).unwrap() - (180. - elapsed)).abs() < 1e-6);
                        }
                        if tick == start + 30 {
                            match end {
                                RestEnd::Timer => {}
                                RestEnd::Closing => {
                                    let room = life.venues.get_mut(venue).unwrap();
                                    Arc::make_mut(room.cafe.as_mut().unwrap()).hours = [6., 8.];
                                }
                                RestEnd::Revoked => assert!(life.unload_property_space(0, 1)),
                                RestEnd::Interrupted => assert!(life.interrupt_resident(id)),
                                RestEnd::ChangedNext | RestEnd::ChangedBlock => {
                                    let start = if end == RestEnd::ChangedBlock {
                                        life.enable_routines = true;
                                        9.
                                    } else {
                                        life.citizens[1].schedule[1].start_hour
                                    };
                                    let c = &mut life.citizens[1];
                                    onward = c.home_place;
                                    c.schedule[1] = block(start, onward, PlaceKind::Home);
                                }
                            }
                        }
                    }
                    VenueStage::CafeStandUp => {
                        let rise = *rose_at.get_or_insert(tick);
                        let duration = f64::from(rise - seated_at.unwrap()) * dt;
                        let expected = if end == RestEnd::Timer { 180. } else { 1. };
                        if end == RestEnd::Interrupted {
                            assert!((1. ..=6.).contains(&duration), "{end:?}: {duration}s");
                            assert!(!life.resident_interrupted(id));
                        } else if end == RestEnd::ChangedNext {
                            // A future edit may end the rest now or at its normal
                            // deadline. It must never use the withdrawn workplace.
                            assert!((duration - 1.).abs() <= dt + 1e-6
                                || (duration - 180.).abs() <= dt + 1e-6);
                        } else {
                            assert!((duration - expected).abs() <= dt + 1e-6, "{end:?}: {duration}s");
                        }
                    }
                    _ => panic!("unexpected cafe activity at {tick}: {stage:?}"),
                }
            }
            CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(place), .. } => {
                assert!(exited && !life.spatial_resting(id));
                assert_eq!(place, onward);
                walking_onward = true;
            }
            CitizenLeg::EnterBuilding { place_id, .. } => assert_eq!(place_id, onward),
            CitizenLeg::InsidePortal { place_id, macro_dest: None, .. } => {
                assert!(walking_onward && exited);
                assert_eq!(place_id, onward);
                assert!(!life.spatial_resting(id));
                assert_eq!(life.remaining_rest_seconds(id), None);
                assert!(life.interactions.get(contact).is_none_or(|item| {
                    item.occupant.is_none() && item.reserved.is_none()
                }));
                return;
            }
            _ => panic!("unexpected rest leg at {tick}: {:?}", c.leg),
        }
    }
    panic!("{end:?}: no return to work: {:?}", life.citizens[1].leg);
}

#[test]
fn spatial_rest_waits_180_seconds_then_returns_to_the_scheduled_workplace() {
    rest_trip(RestEnd::Timer);
}

#[test]
fn spatial_rest_ends_early_on_closing_or_revocation_without_a_charge() {
    rest_trip(RestEnd::Closing);
    rest_trip(RestEnd::Revoked);
}

#[test]
fn spatial_rest_releases_after_an_interruption_and_uses_the_live_schedule() {
    rest_trip(RestEnd::Interrupted);
    rest_trip(RestEnd::ChangedNext);
    rest_trip(RestEnd::ChangedBlock);
}

fn pending_rest() -> Lunch {
    let (mut lunch, survey, target, chair) = visit();
    let life = &mut lunch.life;
    let onward = life.citizens[1].schedule[1].place_id;
    life.abandon_table_order(1);
    life.start_spatial_rest_walk(lunch.id, 0, survey, target, 0, chair, 180, onward).unwrap();
    lunch
}

fn close_room(lunch: &mut Lunch) {
    let room = lunch.life.venues.get_mut(lunch.venue).unwrap();
    Arc::make_mut(room.cafe.as_mut().unwrap()).hours = [6., 8.];
}

#[test]
fn spatial_rest_closed_before_entry_denies_the_exterior_tick() {
    let mut lunch = pending_rest();
    let feet = lunch.life.citizens[1].pos;
    close_room(&mut lunch);
    lunch.step();
    let visit = lunch.life.spatial_visit(lunch.id).unwrap();
    assert_eq!(visit.phase, Phase::Denied);
    assert!(visit.cancelled.is_some());
    assert_eq!(visit.zone, 0);
    assert_eq!(lunch.life.citizens[1].pos, feet);
    assert!(lunch.life.venues.get(lunch.venue).unwrap().slots[lunch.slot as usize].is_free());
    lunch.step();
    assert!(!lunch.life.spatial_resting(lunch.id));
    assert!(matches!(lunch.life.citizens[1].leg, CitizenLeg::Walking {
        purpose: WalkPurpose::ToPlace(41), ..
    }));
}

#[test]
fn spatial_rest_closed_at_arrival_exits_without_claiming_a_seat() {
    let mut lunch = pending_rest();
    let (id, venue, slot) = (lunch.id, lunch.venue, lunch.slot);
    // Observe terminal arrival before the normal step attempts the handoff.
    for _ in 0..600 {
        let phase = lunch.life.advance_spatial_walk(id, 1. / 60., |_, _, _| true).unwrap();
        if phase == Phase::Arrived { break; }
        assert!(!matches!(phase, Phase::Denied | Phase::Unreachable));
    }
    let arrival = lunch.life.spatial_visit(id).unwrap();
    assert_eq!(arrival.phase, Phase::Arrived);
    assert_eq!(arrival.zone, 1);
    close_room(&mut lunch);
    let mut exited = false;
    let mut previous = lunch.life.citizens[1].pos;
    for _ in 0..300 {
        lunch.step();
        let life = &lunch.life;
        let c = &life.citizens[1];
        let room = life.venues.get(venue).unwrap();
        assert!(room.slots[slot as usize].is_free());
        assert!(life.interactions.get(fixture(venue, slot)).is_none_or(|s| {
            s.occupant.is_none() && s.reserved.is_none()
        }));
        assert!(!life.food_guest(id) && !life.cafe_active(id));
        assert!(c.pos[0].is_finite() && c.pos[1].is_finite());
        assert!((c.pos[0] - previous[0]).hypot(c.pos[1] - previous[1]) <= 0.12 + 1e-6);
        previous = c.pos;
        match &c.leg {
            CitizenLeg::InVenue { stage: VenueStage::ExitVenue, nav_path, slot_id: None, .. } => {
                assert!(room.surveyed_exit(nav_path));
                exited = true;
            }
            CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(41), .. } if exited => {
                assert!(!life.spatial_resting(id));
                assert!(life.spatial_visit(id).is_none());
                return;
            }
            CitizenLeg::Walking { .. } if !exited && life.spatial_visit(id).is_some() => {}
            _ => panic!("unexpected abort leg: {:?}", c.leg),
        }
    }
    panic!("closed room kept the resident at the landing");
}

#[test]
fn spatial_rest_retains_no_claim_for_a_replaced_walker() {
    let mut lunch = pending_rest();
    let (id, venue, slot) = (lunch.id, lunch.venue, lunch.slot);
    for _ in 0..300 {
        lunch.step();
        if matches!(lunch.life.citizens[1].leg, CitizenLeg::InVenue {
            stage: VenueStage::CafeSeated, ..
        }) { break; }
    }
    let life = &mut lunch.life;
    assert!(life.spatial_resting(id) && life.after_exit.contains_key(&id));
    assert_eq!(life.venues.get(venue).unwrap().slots[slot as usize].occupant, id);
    let c = &mut life.citizens[1];
    c.walker_id = c.walker_id.wrapping_add(1);
    c.leg = CitizenLeg::InsidePortal {
        place_id: c.home_place, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
    };
    let feet = c.pos;
    lunch.step();
    let life = &lunch.life;
    assert_eq!(life.citizens[1].pos, feet);
    assert!(!life.after_exit.contains_key(&id));
    assert!(life.venues.get(venue).unwrap().slots[slot as usize].is_free());
    assert!(life.interactions.get(fixture(venue, slot)).is_none_or(|item| {
        item.occupant.is_none() && item.reserved.is_none()
    }));
    assert!(!life.spatial_resting(id));
}
