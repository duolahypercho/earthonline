use super::*;
use crate::{
    cafe::tests::town_seed,
    venues::{SlotSpec, house_layout},
};

const DT: f64 = 0.1;
const HOUR: f64 = 12.5;
const PRICE: u32 = 400;

pub(in crate::life) fn station_policy(
    life: &mut LifeSim, place: PlaceId, venue: VenueId, denied: Option<SlotId>,
) {
    use crate::{
        life::property_access::{LoadedProperty, LoadedSlot},
        property::{Access, Action, Actor, Address, Document, Node, Principal, Registry, SCHEMA, Scope, Tag},
    };
    let room = life.venues.get(venue).unwrap();
    let building = Address::building(room.building_id.clone());
    let floor = Address { level: Some(0), ..building.clone() };
    let space = Address { room: Some("main".into()), ..floor.clone() };
    let node = |at: Address, name: &str, action: Action| Node {
        at, name: name.into(), kind: name.into(), asset: None,
        plan: Some("measured".into()), possible: vec![action],
    };
    let mut nodes = vec![
        node(building, "building", Action::Enter), node(floor, "floor", Action::Enter),
        node(space.clone(), "room", Action::Enter),
    ];
    let mut public = Tag::new(&nodes[0]);
    public.access = Access::Public;
    let mut tags = vec![public];
    let mut slots = Vec::new();
    for s in &room.slots {
        let at = Address { object: Some(format!("slot-{}", s.id)), ..space.clone() };
        let action = match s.kind {
            SmartSlotKind::CafeSeat => Action::Sit,
            SmartSlotKind::HomeBed => Action::Sleep,
            SmartSlotKind::HomeDoor => Action::Open,
            _ => Action::Use,
        };
        let station = node(at.clone(), "station", action);
        if denied == Some(s.id) {
            let mut tag = Tag::new(&station);
            tag.access = Access::Private;
            tag.owner = life.citizens.get(1).map(|c| Principal::Resident(c.id));
            tags.push(tag);
        }
        slots.push(LoadedSlot { slot: s.id, at, witness: station.witness(), kind: s.kind, pos: s.pos });
        nodes.push(station);
    }
    let site = LoadedProperty { place, venue, revision: 1, at: space, witness: nodes[2].witness(), slots };
    let actors: Vec<_> = life.citizens.iter().map(|c| Actor {
        resident: c.id, household: c.profile.household_id,
    }).collect();
    let scope = Scope { map: "fixture".into(), world: 0, seed: life.seed };
    let doc = Document { version: SCHEMA, scope: scope.clone(), tags };
    let registry = Registry::compile(doc, &scope, nodes, &actors).unwrap();
    life.install_properties(registry, &scope).unwrap();
    life.bind_property_space(site).unwrap();
}

fn lunch(stock: u32) -> (LifeSim, Network, VenueId) {
    let (net, mut life, _, _) = town_seed(9., 5);
    life.citizens.truncate(2);
    life.enable_cafe_life = true;
    let place = life.places.get(0).unwrap();
    let mut layout = house_layout(
        &place.building_id,
        "Café",
        place.door.pos,
        place.door.normal,
        0.,
    );
    layout.kind = VenueKind::Cafe;
    let [x, z] = place.door.pos;
    let mark = |kind, dx, dz, heading| SlotSpec {
        kind,
        pos: [x + dx, 0., z + dz],
        heading,
        group: 0,
        queue_order: 0,
        duration_s: 300.,
    };
    layout.slots = vec![
        mark(SmartSlotKind::CafeSeat, -1.5, -4.15, std::f64::consts::PI),
        mark(SmartSlotKind::CafeSeat, 1.5, -4.15, std::f64::consts::PI),
        mark(SmartSlotKind::ShelfBrowseSlot, -1.65, -1.1, 0.),
        mark(
            SmartSlotKind::CheckoutQueueSlot,
            1.65,
            -1.1,
            -std::f64::consts::FRAC_PI_2,
        ),
    ];
    let venue = life.venues.register(layout);
    let board = [x - 1.65, 1.012, z - 0.66];
    life.register_table_meal(venue, 0, [x - 1.5, 0.79, z - 4.57], PRICE)
        .unwrap();
    assert!(life.register_lunch_pickup(venue, 2, board, stock).is_err());
    life.register_table_meal(venue, 1, [x + 1.5, 0.79, z - 4.57], PRICE)
        .unwrap();
    assert!(life.register_lunch_pickup(venue, 2, board, 0).is_err());
    assert!(
        life.register_lunch_pickup(venue, 2, [f64::NAN; 3], stock)
            .is_err()
    );
    life.register_lunch_pickup(venue, 2, board, stock).unwrap();
    assert!(life.register_lunch_pickup(venue, 2, board, stock).is_err());
    let mut ids = Vec::new();
    for c in &mut life.citizens {
        ids.push(c.id);
        c.profile.age_group = AgeGroup::Adult;
        c.materialized = true;
        c.speed = 0.;
        c.y = 0.;
        c.yaw = 0.;
        c.pos = [x, z - 1.];
        c.held_prop = HeldPropKind::None;
        c.work_place = 41;
        c.active_block = 0;
        c.schedule = vec![ScheduleBlock {
            start_hour: 12.,
            place_id: 0,
            place_kind: PlaceKind::Cafe,
            is_cashier_shift: false,
            is_dog_walk: false,
        }];
        c.leg = CitizenLeg::InVenue {
            venue_id: venue,
            place_id: 0,
            stage: VenueStage::LeisureSeat,
            slot_id: None,
            nav_idx: 0,
            nav_path: vec![],
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
    }
    life.set_daily_residents(&ids).unwrap();
    for id in ids {
        assert!(life.set_cafe_balance(id, 900));
    }
    life.sync_interactions(DT);
    (life, net, venue)
}

fn start(life: &mut LifeSim, index: usize, venue: VenueId) -> SlotId {
    let (slot, nav_path) = life.room_station(index, venue, 0).unwrap();
    life.citizens[index].leg = CitizenLeg::InVenue {
        venue_id: venue,
        place_id: 0,
        stage: VenueStage::LeisureSeat,
        slot_id: Some(slot),
        nav_idx: 0,
        nav_path,
        dwell_s: 0.,
        shelves_left: 0,
        checkout_lane: None,
    };
    slot
}

fn step(life: &mut LifeSim, time: f64) {
    life.sync_interactions(DT);
    life.update_table_meals(time, DT);
    life.step_lunch_pickups(HOUR, time, DT);
}

fn walk(life: &mut LifeSim, net: &Network, tick: u32) {
    let now = f64::from(tick) * DT;
    life.step_citizen(net, &Fleet::default(), &[], &[], None, 0, now, DT);
    step(life, now);
}

#[test]
fn public_lunch_skips_a_private_chair_before_reservation_and_payment() {
    let (mut life, _, venue) = lunch(2);
    station_policy(&mut life, 0, venue, Some(0));
    let id = life.citizens[0].id;
    assert!(life.property_allows(&life.citizens[0], 0));
    assert!(!life.property_station(&life.citizens[0], 0, venue, 0));
    let other = life.citizens[1].id;
    life.venues.get_mut(venue).unwrap().slots[1].occupant = other;
    assert!(life.room_station(0, venue, 0).is_none());
    assert!(!life.lunch_pickup_active(id));
    assert!(life.venues.get(venue).unwrap().slots[0].is_free());
    assert!(life.venues.get(venue).unwrap().slots[2].is_free());
    assert_eq!(life.lunch_stock(venue), 2);
    assert_eq!(life.resident_balance_cents(id), Some(900));
    life.venues.get_mut(venue).unwrap().release_slot(1, other);
    assert_eq!(start(&mut life, 0, venue), 2);
    assert_eq!(life.lunch_pickups.jobs[&id].seat, 1);
    assert!(life.venues.get(venue).unwrap().slots[0].is_free());
}

#[test]
fn lunch_unload_before_or_after_payment_releases_both_stations_and_refunds_once() {
    for paid in [false, true] {
        let (mut life, net, venue) = lunch(1);
        station_policy(&mut life, 0, venue, Some(0));
        let id = life.citizens[0].id;
        start(&mut life, 0, venue);
        for tick in 1..=300 {
            walk(&mut life, &net, tick);
            if life.lunch_pickups.jobs.get(&id).is_some_and(|j| {
                if paid { j.paid } else { j.stage == Stage::Reaching }
            }) { break; }
        }
        let job = life.lunch_pickups.jobs[&id];
        assert_eq!(job.paid, paid);
        assert_eq!(job.seat, 1);
        let item = job.object.unwrap();
        assert_eq!(life.resident_balance_cents(id), Some(if paid { 500 } else { 900 }));
        assert!(life.unload_property_space(0, 1));
        for time in [31., 31.1, 31.2] {
            step(&mut life, time);
        }
        assert!(!life.lunch_pickup_active(id));
        assert!(life.venues.get(venue).unwrap().slots.iter().all(|s| s.is_free()));
        assert!(life.interactions.get(item).is_none());
        assert!(life.lunch_pickups.delivered.is_empty());
        assert_eq!(life.lunch_stock(venue), 1);
        assert_eq!(life.resident_balance_cents(id), Some(900));
    }
}

#[test]
fn paid_sandwich_keeps_one_identity_from_case_to_last_bite() {
    let (mut life, net, venue) = lunch(1);
    let id = life.citizens[0].id;
    assert_eq!(life.posted_meal(0), Some((PRICE, 1)));
    assert_eq!(start(&mut life, 0, venue), 2);
    assert_eq!(life.posted_meal(0), None);
    let mut object = None;
    let mut carried = false;
    let mut lowered = false;
    let mut deposited = false;
    let mut done = false;
    for tick in 1..=5000 {
        walk(&mut life, &net, tick);
        if let Some((item, point, held)) = life.lunch_food(id) {
            let job = life.lunch_pickups.jobs[&id];
            assert_eq!(*object.get_or_insert(item), item);
            assert!(life.table_meal(id).is_none());
            assert_eq!(
                life.resident_balance_cents(id),
                Some(if job.paid { 500 } else { 900 })
            );
            assert_eq!(
                life.interactions.get(item).unwrap().occupant,
                held.then_some(id)
            );
            let hand = life
                .interaction_pose(&life.citizens[0], [0.; 2])
                .unwrap()
                .hand
                .unwrap();
            assert_eq!(hand.object_id, item);
            if held {
                assert!(job.paid);
                assert!(distance(hand.point.map(f64::from), point) < 1e-5);
                carried |= life.citizens[0].speed > 0.1;
                lowered |= job.stage == Stage::Lowering;
            } else if job.stage == Stage::Releasing {
                assert_eq!(point, job.plate);
                deposited = true;
            } else {
                assert_eq!(point, life.lunch_pickups.rooms[&venue].board);
                assert!(!job.paid);
            }
        } else if let Some(cue) = life.table_meal(id) {
            assert!(deposited && cue.paid && cue.served && !cue.home);
            assert_eq!(Some(cue.object), object);
            assert_eq!(life.resident_balance_cents(id), Some(500));
            if cue.done {
                assert_eq!((cue.eaten, cue.mouthfuls), (3, 15));
                done = true;
                break;
            }
        }
    }
    assert!(
        carried && lowered && deposited && done,
        "job={:?} leg={:?} object={object:?}",
        life.lunch_pickups.jobs.get(&id),
        life.citizens[0].leg
    );
    assert!(life.interactions.get(object.unwrap()).is_none());
    assert!(!life.lunch_pickup_active(id));
    assert_eq!(life.lunch_pickups.rooms[&venue].stock, 0);
    assert_eq!(life.resident_balance_cents(id), Some(500));
}

#[test]
fn a_delivered_meal_blocks_only_the_same_owner_day_and_block() {
    let (mut life, net, venue) = lunch(4);
    let id = life.citizens[0].id;
    let initial = life.citizens[0].clone();
    let mut dinner = initial.schedule[0];
    dinner.start_hour = 19.;
    life.citizens[0].schedule.push(dinner);
    life.service_clock = (HOUR, HOUR * 3600.);
    start(&mut life, 0, venue);
    for tick in 1..=5000 {
        walk(&mut life, &net, tick);
        if life.table_meal(id).is_some_and(|cue| cue.done) {
            break;
        }
    }
    assert!(life.table_meal(id).is_some_and(|cue| cue.done && cue.paid));
    let CitizenLeg::InVenue { slot_id: Some(seat), .. } = life.citizens[0].leg else {
        panic!("missing occupied chair");
    };
    life.venues.get_mut(venue).unwrap().release_slot(seat, id);
    life.citizens[0].pos = initial.pos;
    life.citizens[0].leg = initial.leg;
    step(&mut life, 510.);
    assert!(!life.lunch_pickup_active(id));
    assert!(life.room_station(0, venue, 0).is_none());
    assert_eq!(life.lunch_stock(venue), 3);
    assert_eq!(life.resident_balance_cents(id), Some(500));
    assert!(life.venues.get(venue).unwrap().slots.iter().all(|slot| slot.is_free()));

    let owner = life.pickup_owner(&life.citizens[0]).unwrap();
    let mut replacement = life.citizens[0].clone();
    replacement.walker_id += 1;
    assert!(!life.pickup_settled(&replacement, life.pickup_owner(&replacement).unwrap()));
    replacement.walker_id = owner.walker;
    replacement.profile.household_id += 1;
    assert!(!life.pickup_settled(&replacement, life.pickup_owner(&replacement).unwrap()));

    life.citizens[0].active_block = 1;
    life.service_clock = (19., 19. * 3600.);
    assert_eq!(start(&mut life, 0, venue), 2);
    life.citizens[0].materialized = false;
    step(&mut life, 511.);
    assert!(!life.lunch_pickup_active(id));
    assert!(free(&life, venue, 2), "aborted pickup left the board occupied");
    life.citizens[0].materialized = true;
    life.citizens[0].active_block = 0;
    life.service_clock = (HOUR, HOUR * 3600.);
    assert!(life.room_station(0, venue, 0).is_none());
    life.service_clock = (HOUR, HOUR * 3600. + 86400.);
    assert_eq!(start(&mut life, 0, venue), 2);
    assert_eq!(life.resident_balance_cents(id), Some(500));
}

#[test]
fn waiting_diner_keeps_a_different_seat_and_retries_only_on_cadence() {
    let (mut life, _, venue) = lunch(2);
    let id = life.citizens[1].id;
    assert_eq!(start(&mut life, 0, venue), 2);
    assert_eq!(start(&mut life, 1, venue), 3);
    let first = life.lunch_pickups.jobs[&life.citizens[0].id];
    let second = life.lunch_pickups.jobs[&id];
    assert_ne!(first.seat, second.seat);
    assert_eq!(life.lunch_stock(venue), 0);
    let wait = &life.venues.get(venue).unwrap().slots[3];
    let c = &mut life.citizens[1];
    c.pos = [wait.pos[0], wait.pos[2]];
    c.yaw = wait.heading;
    if let CitizenLeg::InVenue {
        nav_idx, nav_path, ..
    } = &mut c.leg
    {
        *nav_idx = nav_path.len();
    }
    step(&mut life, DT);
    assert_eq!(life.lunch_pickups.jobs[&id].stage, Stage::Waiting);
    life.citizens[0].materialized = false;
    for tick in 2..5 {
        step(&mut life, f64::from(tick) * DT);
        assert_eq!(life.lunch_pickups.jobs[&id].stage, Stage::Waiting);
    }
    step(&mut life, 0.5);
    assert_eq!(life.lunch_pickups.jobs[&id].stage, Stage::Approaching);
    assert_eq!(life.venues.get(venue).unwrap().slots[2].occupant, id);
    assert!(life.venues.get(venue).unwrap().slots[3].is_free());
    assert!(life.lunch_pickups.rooms[&venue].waiting.is_empty());
    assert_eq!(life.resident_balance_cents(id), Some(900));
}

#[test]
fn paid_interruption_preserves_grip_and_lost_chair_refunds_once() {
    let (mut life, net, venue) = lunch(1);
    let id = life.citizens[0].id;
    start(&mut life, 0, venue);
    for tick in 1..=300 {
        walk(&mut life, &net, tick);
        if life.lunch_food(id).is_some_and(|(_, _, held)| held) {
            break;
        }
    }
    let (item, point, held) = life.lunch_food(id).unwrap();
    assert!(held);
    assert_eq!(life.resident_balance_cents(id), Some(500));
    life.interactions.interrupt(id);
    step(&mut life, 31.);
    assert_eq!(life.lunch_food(id), Some((item, point, true)));
    assert_eq!(life.resident_balance_cents(id), Some(500));
    life.interactions.resume(id);
    let chair = life.lunch_pickups.jobs[&id].seat;
    let other = life.citizens[1].id;
    life.venues.get_mut(venue).unwrap().slots[chair as usize].occupant = other;
    for n in 0..3 {
        step(&mut life, 32. + f64::from(n) * DT);
        assert_eq!(life.resident_balance_cents(id), Some(900));
    }
    assert_eq!(life.lunch_pickups.rooms[&venue].stock, 1);
    assert!(life.lunch_food(id).is_none());
    assert!(life.interactions.get(item).is_none());
    assert_eq!(
        life.venues.get(venue).unwrap().slots[chair as usize].occupant,
        other
    );
    // A successful refund leaves no delivery receipt. The same diner can
    // retry this block and still has a different free chair available.
    assert!(life.lunch_pickups.delivered.is_empty());
    assert_eq!(start(&mut life, 0, venue), 2);
    assert_eq!(life.resident_balance_cents(id), Some(900));
}

#[test]
fn a_seated_guest_without_pickup_cannot_create_a_second_serving() {
    let (mut life, _, venue) = lunch(2);
    let c = &mut life.citizens[0];
    let id = c.id;
    let chair = &mut life.venues.get_mut(venue).unwrap().slots[0];
    chair.occupant = id;
    c.pos = [chair.pos[0], chair.pos[2]];
    c.yaw = chair.heading;
    c.leg = CitizenLeg::InVenue {
        venue_id: venue,
        place_id: 0,
        stage: VenueStage::CafeSeated,
        slot_id: Some(0),
        nav_idx: 0,
        nav_path: vec![],
        dwell_s: 0.,
        shelves_left: 0,
        checkout_lane: None,
    };
    step(&mut life, DT);
    assert!(life.table_meal(id).is_none());
    assert_eq!(life.resident_balance_cents(id), Some(900));
    assert_eq!(life.lunch_pickups.rooms[&venue].stock, 2);
    assert!(life.lunch_pickups.delivered.is_empty());
}
