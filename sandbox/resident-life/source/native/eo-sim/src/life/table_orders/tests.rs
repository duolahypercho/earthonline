use super::*;
use crate::{cafe::tests::town_seed, interaction::DoorLeaf};

mod spatial;

struct Lunch {
    life: LifeSim,
    net: Network,
    venue: VenueId,
    id: CitizenId,
    slot: SlotId,
    tick: u32,
}

fn block(start_hour: f64, place_id: PlaceId, place_kind: PlaceKind) -> ScheduleBlock {
    ScheduleBlock {
        start_hour,
        place_id,
        place_kind,
        is_cashier_shift: false,
        is_dog_walk: false,
    }
}

impl Lunch {
    fn new() -> Self {
        Self::with_chair(false)
    }

    fn with_chair(measured: bool) -> Self {
        let (net, mut life, venue, frame) = town_seed(9., 5);
        if measured {
            use crate::interaction::SeatSupport;
            let mut record = crate::cafe::tests::record();
            record.fit_entry(1., 0.2).unwrap();
            let [x, z, _, height, _] = record.seats[0];
            record.service_floor = vec![[x - 0.23, x + 0.23, z - 0.20, z + 0.20, 0.92]];
            record.seat_support = vec![SeatSupport::Fixed; record.seats.len()];
            record.seat_support[0] = SeatSupport::Chair(5);
            assert_eq!(life.venues.register(record.layout("cafe", "Corner cafe", &frame)), venue);
            let room = life.venues.get_mut(venue).unwrap();
            let seat = room.slots.iter().find(|s| s.kind == SmartSlotKind::CafeSeat).unwrap();
            let (slot, yaw) = (seat.id, seat.heading);
            let mut pan = seat.pos;
            pan[1] += height;
            assert!(room.register_clear_chair_aisle(slot, 1., Some(5)));
            assert!(room.bind_measured_chair(slot, 5, 3, pan, yaw));
        }
        life.enable_cafe_life = true;
        life.citizens.truncate(2);
        let mut diner = life.citizens.pop().unwrap();
        let room = life.venues.get(venue).unwrap();
        let entrance = room.entrance_inside;
        let outside = room.entrance_outside;
        let chair = room
            .slots
            .iter()
            .find(|s| {
                s.kind == SmartSlotKind::CafeSeat
                    && (!measured || room.measured_pan(s.id).is_some())
                    && s.group != u16::MAX
                    && crate::cafe_life::clear_of_service(room, s)
                    && !room.find_path(entrance, s.pos).is_empty()
            })
            .unwrap();
        let slot = chair.id;
        let (sin, cos) = chair.heading.sin_cos();
        let plate = [
            chair.pos[0] + 0.42 * sin,
            room.floor_y + 0.79,
            chair.pos[2] + 0.42 * cos,
        ];
        life.register_staffed_table_service(venue, &[(slot, plate)], 450)
            .unwrap();
        assert!(life.require_scheduled_cafe_staff(0));
        let worker = &mut life.citizens[0];
        worker.materialized = true;
        worker.profile.age_group = AgeGroup::Adult;
        worker.profile.is_unhoused = false;
        worker.held_prop = HeldPropKind::None;
        worker.work_place = 0;
        worker.active_block = 0;
        worker.schedule = vec![
            ScheduleBlock {
                is_cashier_shift: true,
                ..block(8., 0, PlaceKind::Cafe)
            },
            block(12., worker.home_place, PlaceKind::Home),
        ];
        worker.pos = [entrance[0], entrance[2]];
        worker.y = entrance[1];
        worker.speed = 0.;
        worker.leg = CitizenLeg::InVenue {
            venue_id: venue,
            place_id: 0,
            stage: VenueStage::CafeEnter,
            nav_path: vec![entrance],
            nav_idx: 1,
            slot_id: None,
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        for tick in 0..=300 {
            let time = 32370. + f64::from(tick) * 0.1;
            life.step(
                &net,
                &Fleet::default(),
                [0.; 2],
                time / 3600.,
                time,
                0.1,
                &[],
            );
        }
        assert!(
            life.table_service_staffed(venue, 9.),
            "worker: {:?}",
            life.citizens[0].leg
        );
        let id = diner.id;
        diner.work_place = 41;
        diner.materialized = true;
        diner.profile.age_group = AgeGroup::Adult;
        diner.profile.is_unhoused = false;
        diner.held_prop = HeldPropKind::None;
        diner.active_block = 0;
        diner.schedule = vec![
            block(8., 0, PlaceKind::Cafe),
            block(12., 41, PlaceKind::Workplace),
        ];
        diner.pos = [outside[0], outside[2]];
        diner.speed = 0.;
        diner.cruise_speed = 1.2;
        diner.leg = CitizenLeg::InsidePortal {
            place_id: 41,
            place_kind: PlaceKind::Workplace,
            macro_dest: None,
            macro_progress: 0.,
        };
        life.citizens.push(diner);
        life.set_daily_residents(&[id]).unwrap();
        assert!(life.set_cafe_balance(id, 900));
        assert!(life.commit_table_order(1, 0, 0, 0, 450));
        let door = life.places.get(0).unwrap().door.pos;
        life.begin_trip_to(&net, 1, 0, PlaceKind::Cafe, door);
        Self {
            life,
            net,
            venue,
            id,
            slot,
            tick: 0,
        }
    }

    fn step(&mut self) {
        self.tick += 1;
        let time = 32400. + f64::from(self.tick) * 0.1;
        self.life.step(
            &self.net,
            &Fleet::default(),
            [0.; 2],
            time / 3600.,
            time,
            0.1,
            &[],
        );
        assert!(!self.life.cafe_active(self.id));
        assert_eq!(self.life.citizens[1].held_prop, HeldPropKind::None);
        assert_eq!(self.life.resident_balance_cents(self.id), Some(900));
        assert!(self.life.table_meal(self.id).is_none());
    }

    fn wait_for_claim(&mut self, stage: VenueStage) {
        for _ in 0..240 {
            self.step();
            if matches!(self.life.citizens[1].leg, CitizenLeg::InVenue {
                stage: current, slot_id: Some(s), ..
            } if current == stage && s == self.slot)
            {
                assert_eq!(
                    self.life
                        .interactions
                        .get(fixture(self.venue, self.slot))
                        .unwrap()
                        .occupant,
                    Some(self.id)
                );
                return;
            }
        }
        panic!(
            "no table claim in {stage:?}: {:?}",
            self.life.citizens[1].leg
        );
    }

    fn wait_for_exit(&mut self) {
        for _ in 0..240 {
            self.step();
            if !self.life.food_guest(self.id) {
                assert!(
                    self.life
                        .recent_table_meals()
                        .all(|(id, _, _)| id != self.id)
                );
                assert!(
                    self.life
                        .interactions
                        .door_request(self.venue)
                        .is_none_or(|r| r.actor != Some(self.id))
                );
                return;
            }
        }
        panic!("table order never cleared: {:?}", self.life.citizens[1].leg);
    }
}

#[test]
fn table_guest_uses_the_live_latch_both_ways_without_a_coffee_account() {
    let mut lunch = Lunch::new();
    let room = lunch.life.venues.get(lunch.venue).unwrap();
    let [x, y, z] = room.door_center;
    let [nx, nz] = room.door_normal;
    let latch = [x + 0.36 * nz, y + 1., z - 0.36 * nx];
    let mut leaf = DoorLeaf {
        latch,
        closed_latch: latch,
        normal: [nx, 0., nz],
        clearance: 0.,
        pulls_out: false,
        locked: false,
        blocked: false,
    };
    for entering in [true, false] {
        leaf.locked = !entering;
        leaf.clearance = 0.;
        let mut requested = false;
        for _ in 0..120 {
            lunch
                .life
                .interactions
                .present_door(lunch.venue, Some(leaf));
            lunch.step();
            let c = &lunch.life.citizens[1];
            let depth = (c.pos[0] - x) * nx + (c.pos[1] - z) * nz;
            assert!(if entering {
                depth >= -0.01
            } else {
                depth <= 0.01
            });
            let request = lunch.life.interactions.door_request(lunch.venue).unwrap();
            if request.open {
                assert_eq!(request.actor, Some(lunch.id));
                assert!(!request.staff);
                assert_eq!(request.egress, !entering);
                requested = true;
                break;
            }
        }
        assert!(
            requested,
            "no opening request for entering={entering}: {:?}",
            lunch.life.citizens[1].leg
        );
        leaf.clearance = 0.9;
        lunch
            .life
            .interactions
            .present_door(lunch.venue, Some(leaf));
        if entering {
            lunch.wait_for_claim(VenueStage::LeisureSeat);
            assert_eq!(
                lunch
                    .life
                    .interactions
                    .door_request(lunch.venue)
                    .unwrap()
                    .actor,
                None
            );
            let work = lunch.life.places.get(41).unwrap().door.pos;
            lunch
                .life
                .begin_trip_to(&lunch.net, 1, 41, PlaceKind::Workplace, work);
        } else {
            lunch.wait_for_exit();
        }
    }
}

#[test]
fn lost_table_claim_on_approach_or_descent_preserves_the_new_occupant() {
    for stage in [VenueStage::LeisureSeat, VenueStage::CafeSitDown] {
        let mut lunch = Lunch::new();
        lunch.wait_for_claim(stage);
        let replacement = lunch.id + 100;
        let room = lunch.life.venues.get_mut(lunch.venue).unwrap();
        room.slots[lunch.slot as usize].occupant = replacement;
        lunch.life.interactions.sync_venue(room);
        lunch.wait_for_exit();
        let room = lunch.life.venues.get(lunch.venue).unwrap();
        assert_eq!(room.slots[lunch.slot as usize].occupant, replacement);
        let contact = lunch
            .life
            .interactions
            .get(fixture(lunch.venue, lunch.slot))
            .unwrap();
        assert_eq!(
            (contact.occupant, contact.reserved),
            (Some(replacement), Some(replacement))
        );
    }
}

#[test]
fn a_displaced_table_mark_cancels_the_order_before_the_diner_can_pay() {
    let mut lunch = Lunch::new();
    lunch.wait_for_claim(VenueStage::LeisureSeat);
    lunch.life.venues.get_mut(lunch.venue).unwrap().slots[lunch.slot as usize].pos[0] += 0.1;
    lunch.wait_for_exit();
    assert!(lunch.life.venues.get(lunch.venue).unwrap().slots[lunch.slot as usize].is_free());
    assert_eq!(
        lunch
            .life
            .interactions
            .get(fixture(lunch.venue, lunch.slot))
            .unwrap()
            .occupant,
        None
    );
}

// Reuse the staffed café, pinning only its measured chair. Counter and
// register actions are separate from the permission to sit.
fn private_seat(lunch: &mut Lunch, owner: CitizenId) -> crate::life::property_access::LoadedProperty {
    use crate::{
        life::property_access::{LoadedProperty, LoadedSlot},
        property::{Access, Action, Actor, Address, Document, Node, Principal, Registry, SCHEMA, Scope, Tag},
    };
    let life = &mut lunch.life;
    let room = life.venues.get(lunch.venue).unwrap();
    let seat = &room.slots[lunch.slot as usize];
    let building = Address::building(room.building_id.clone());
    let level = Address { level: Some(0), ..building.clone() };
    let space = Address { room: Some("main".into()), ..level.clone() };
    let chair = Address { object: Some("chair".into()), ..space.clone() };
    let node = |at: Address, kind: &str, action| Node {
        at, kind: kind.into(), name: kind.into(), asset: None,
        plan: Some("measured".into()), possible: vec![action],
    };
    let nodes = vec![
        node(building, "building", Action::Enter),
        node(level, "floor", Action::Enter),
        node(space.clone(), "room", Action::Enter),
        node(chair.clone(), "chair", Action::Sit),
    ];
    let mut tag = Tag::new(&nodes[3]);
    tag.access = Access::Private;
    tag.owner = Some(Principal::Resident(owner));
    let site = |revision| LoadedProperty {
        place: 0, venue: lunch.venue, revision, at: space.clone(), witness: nodes[2].witness(),
        slots: vec![LoadedSlot {
            slot: seat.id, at: chair.clone(), witness: nodes[3].witness(), kind: seat.kind, pos: seat.pos,
        }],
    };
    let (first, replacement) = (site(1), site(2));
    let actors: Vec<_> = life.citizens.iter().map(|c| Actor {
        resident: c.id, household: c.profile.household_id,
    }).collect();
    let scope = Scope { map: "fixture".into(), world: 0, seed: life.seed };
    let doc = Document { version: SCHEMA, scope: scope.clone(), tags: vec![tag] };
    let registry = Registry::compile(doc, &scope, nodes, &actors).unwrap();
    life.install_properties(registry, &scope).unwrap();
    life.bind_property_space(first).unwrap();
    replacement
}

#[test]
fn private_chair_cannot_be_booked_by_a_meal_or_drink_guest() {
    let mut lunch = Lunch::new();
    let owner = lunch.life.citizens[0].id;
    private_seat(&mut lunch, owner);
    let life = &mut lunch.life;
    assert!(life.property_allows(&life.citizens[1], 0));
    assert!(!life.table_access(&life.citizens[1], 0, lunch.venue, lunch.slot));
    assert!(life.walk_to_order(1, lunch.venue, 0).is_none());
    life.abandon_table_order(1);
    assert!(!life.commit_table_order(1, 0, 0, 0, 450));
    for clearing in [false, true] {
        if clearing {
            life.enable_table_clearing();
        }
        let room = life.venues.get(lunch.venue).unwrap();
        let eligible = life.drink_seats(&life.citizens[1], room).unwrap();
        assert!(!eligible.contains(&lunch.slot));
        assert!(room.slots[lunch.slot as usize].is_free());
    }
    assert_eq!(life.resident_balance_cents(lunch.id), Some(900));
}

#[test]
fn revoked_table_before_payment_cancels_the_approach() {
    let mut lunch = Lunch::new();
    let id = lunch.id;
    private_seat(&mut lunch, id);
    lunch.wait_for_claim(VenueStage::CafeSitDown);
    assert!(lunch.life.unload_property_space(0, 1));
    lunch.wait_for_exit();
    assert!(lunch.life.venues.get(lunch.venue).unwrap().slots[lunch.slot as usize].is_free());
}

#[test]
fn revoked_table_during_a_meal_stops_consumption_without_a_second_charge() {
    let mut lunch = Lunch::new();
    let id = lunch.id;
    let replacement = private_seat(&mut lunch, id);
    lunch.wait_for_claim(VenueStage::CafeSitDown);
    for _ in 0..100 {
        lunch.tick += 1;
        let time = 32400. + f64::from(lunch.tick) * 0.1;
        lunch.life.step(&lunch.net, &Fleet::default(), [0.; 2], time / 3600., time, 0.1, &[]);
        if lunch.life.meal_in_progress(id) {
            break;
        }
    }
    let life = &mut lunch.life;
    let meal = life.table_meal(id).expect("owner was served");
    assert!(meal.paid && meal.served && !meal.done);
    assert_eq!(life.resident_balance_cents(id), Some(450));
    assert!(life.unload_property_space(0, 1));
    assert!(life.table_meal(id).is_none());
    life.bind_property_space(replacement).unwrap();
    assert!(life.table_access(&life.citizens[1], 0, lunch.venue, lunch.slot));
    assert!(life.table_meal(id).is_none());
    life.update_table_meals(32460., 30.);
    let (_, _, stopped) = life.recent_table_meals().find(|(cid, _, _)| *cid == id).unwrap();
    assert!(stopped.unavailable && !stopped.served && !stopped.held);
    assert_eq!(stopped.mouthfuls, meal.mouthfuls);
    assert!(life.interactions.get(meal.object).is_none());
    life.refresh_table_orders();
    assert!(life.table_orders.live[&id].cancelled);
    assert_eq!(life.resident_balance_cents(id), Some(450));
}

#[test]
fn measured_table_arrival_keeps_the_feet_and_claims_only_the_ordered_chair() {
    let mut lunch = Lunch::with_chair(true);
    let id = lunch.id;
    private_seat(&mut lunch, id);
    let life = &mut lunch.life;
    let room = life.venues.get(lunch.venue).unwrap();
    let (chair, pan) = room.measured_pan(lunch.slot).unwrap();
    let (mark, _) = room.chair_aisle(lunch.slot).unwrap();
    let contact = fixture(chair.venue, chair.slot);
    assert!(life.can_claim_table(1, 0, chair));
    assert!(!life.claim_arrived_table(1, 0, chair));
    let c = &mut life.citizens[1];
    c.pos = [mark[0], mark[2]];
    c.y = mark[1];
    c.yaw = (pan[0] - mark[0]).atan2(pan[2] - mark[2]);
    c.speed = 0.;
    let yaw = c.yaw;
    assert!(!life.claim_arrived_table(1, 1, chair));
    assert!(!life.claim_arrived_table(1, 0, MeasuredChair { generation: 4, ..chair }));
    assert_eq!(life.interactions.request(life.citizens[0].id, contact, Use::Sit), crate::interaction::Claim::Ready);
    assert!(!life.claim_arrived_table(1, 0, chair));
    life.interactions.release(life.citizens[0].id, contact);
    assert!(life.venues.get(chair.venue).unwrap().slots[chair.slot as usize].is_free());
    assert_eq!(life.table_orders.live[&id].slot, None);
    assert!(life.claim_arrived_table(1, 0, chair));
    assert!(!life.claim_arrived_table(1, 0, chair));
    let c = &life.citizens[1];
    assert_eq!([c.pos[0], c.y, c.pos[1]], mark);
    assert_eq!(c.yaw, yaw);
    assert!(matches!(&c.leg, CitizenLeg::InVenue {
        stage: VenueStage::LeisureSeat, nav_path, nav_idx: 1, slot_id: Some(s), ..
    } if *s == chair.slot && nav_path.as_slice() == [mark]));
    assert!(life.table_claim_intact(&life.table_orders.live[&id], id, chair.slot));
    assert_eq!(life.resident_balance_cents(id), Some(900));
    assert!(life.table_meal(id).is_none());
}

#[test]
fn measured_table_rejects_a_revoked_expired_or_missing_order_without_a_claim() {
    let mut lunch = Lunch::with_chair(true);
    let id = lunch.id;
    private_seat(&mut lunch, id);
    let life = &mut lunch.life;
    let room = life.venues.get(lunch.venue).unwrap();
    let (chair, pan) = room.measured_pan(lunch.slot).unwrap();
    let (mark, _) = room.chair_aisle(lunch.slot).unwrap();
    let c = &mut life.citizens[1];
    c.pos = [mark[0], mark[2]];
    c.y = mark[1];
    c.yaw = (pan[0] - mark[0]).atan2(pan[2] - mark[2]);
    c.speed = 0.;
    let now = life.service_clock;
    life.service_clock.1 += 86400.;
    assert!(!life.claim_arrived_table(1, 0, chair));
    life.service_clock = now;
    assert!(life.unload_property_space(0, 1));
    assert!(!life.claim_arrived_table(1, 0, chair));
    life.abandon_table_order(1);
    assert!(!life.claim_arrived_table(1, 0, chair));
    assert!(life.venues.get(chair.venue).unwrap().slots[chair.slot as usize].is_free());
    assert_eq!(life.interactions.get(fixture(chair.venue, chair.slot)).unwrap().occupant, None);
    assert_eq!(life.resident_balance_cents(id), Some(900));
}

#[test]
fn measured_rest_claims_only_at_the_mark_without_a_ticket_or_barista() {
    let mut lunch = Lunch::with_chair(true);
    let id = lunch.id;
    private_seat(&mut lunch, id);
    let life = &mut lunch.life;
    let room = life.venues.get(lunch.venue).unwrap();
    let (chair, pan) = room.measured_pan(lunch.slot).unwrap();
    let mark = room.chair_aisle(lunch.slot).unwrap().0;
    assert!(!life.can_claim_rest(1, 0, chair));
    life.abandon_table_order(1);
    life.venues.get_mut(chair.venue).unwrap().counter.as_mut().unwrap().barista = ID_NONE;
    assert!(!life.table_service_staffed(chair.venue, 9.));
    assert!(life.can_claim_rest(1, 0, chair));
    assert!(!life.claim_arrived_rest(1, 0, chair));
    let c = &mut life.citizens[1];
    c.pos = [mark[0], mark[2]];
    c.y = mark[1];
    c.yaw = (pan[0] - mark[0]).atan2(pan[2] - mark[2]);
    c.speed = 0.;
    let yaw = c.yaw;
    let gait = c.gait;
    assert!(life.claim_arrived_rest(1, 0, chair));
    assert!(!life.claim_arrived_rest(1, 0, chair));
    let c = &life.citizens[1];
    assert_eq!([c.pos[0], c.y, c.pos[1]], mark);
    assert_eq!((c.yaw, c.gait), (yaw, gait));
    assert!(matches!(&c.leg, CitizenLeg::InVenue {
        stage: VenueStage::LeisureSeat, nav_path, nav_idx: 1, slot_id: Some(s), ..
    } if *s == chair.slot && nav_path.as_slice() == [mark]));
    let claim = life.interactions.get(fixture(chair.venue, chair.slot)).unwrap();
    assert_eq!((claim.occupant, claim.reserved), (Some(id), Some(id)));
    assert_eq!(life.resident_balance_cents(id), Some(900));
    assert!(!life.food_guest(id) && !life.cafe_active(id));
    assert!(!life.table_orders.purchased.contains_key(&id));
    assert!(life.table_meal(id).is_none());
}

#[test]
fn measured_rest_rejects_changed_actor_shift_party_and_stale_seat() {
    let mut lunch = Lunch::with_chair(true);
    let id = lunch.id;
    private_seat(&mut lunch, id);
    let life = &mut lunch.life;
    life.abandon_table_order(1);
    let chair = life.venues.get(lunch.venue).unwrap().measured_pan(lunch.slot).unwrap().0;
    assert!(life.can_claim_rest(1, 0, chair));
    assert!(!life.can_claim_rest(1, 0, MeasuredChair { generation: 4, ..chair }));
    life.citizens[1].schedule[0].is_cashier_shift = true;
    assert!(!life.can_claim_rest(1, 0, chair));
    life.citizens[1].schedule[0].is_cashier_shift = false;
    let other = life.citizens[0].id;
    let counter = life.venues.get_mut(chair.venue).unwrap().counter.as_mut().unwrap();
    counter.friends.push([id, other]);
    assert!(!life.can_claim_rest(1, 0, chair));
    let counter = life.venues.get_mut(chair.venue).unwrap().counter.as_mut().unwrap();
    counter.friends.pop();
    counter.day = crate::cafe::Day::Shut;
    assert!(!life.can_claim_rest(1, 0, chair));
    life.venues.get_mut(chair.venue).unwrap().counter.as_mut().unwrap().day = crate::cafe::Day::Open;
    let walker = life.citizens[1].walker_id;
    life.citizens[1].walker_id = walker.wrapping_add(1);
    assert!(!life.can_claim_rest(1, 0, chair));
    life.citizens[1].walker_id = walker;
    assert!(life.can_claim_rest(1, 0, chair));
    assert!(life.unload_property_space(0, 1));
    assert!(!life.can_claim_rest(1, 0, chair));
    assert!(life.venues.get(chair.venue).unwrap().slots[chair.slot as usize].is_free());
    assert_eq!(life.interactions.get(fixture(chair.venue, chair.slot)).unwrap().occupant, None);
    assert_eq!(life.resident_balance_cents(id), Some(900));
}
