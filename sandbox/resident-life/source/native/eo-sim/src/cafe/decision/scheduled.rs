//! A fitted shop can require an actual employee rather than a generated opener.
use super::*;

/// A trip to the address alone conveys no employment authority.
pub(super) fn employee(c: &Citizen, place: u32, hour: f64) -> bool {
    c.materialized
        && c.profile.age_group == AgeGroup::Adult
        && !c.profile.is_unhoused
        && hour.is_finite()
        && on_shift(c, place, hour)
        && c.schedule
            .get(crate::life::active_schedule_block(&c.schedule, hour))
            .is_some_and(|block| {
                block.place_kind == PlaceKind::Cafe
                    && !block.is_dog_walk
                    && block.start_hour <= hour.rem_euclid(24.) + 1e-6
            })
}

impl LifeSim {
    /// The opening worker must be able to cross a closed service threshold
    /// before any diner can order. Only the current roster and matching
    /// commute authorize entry. No counter, lane, ticket or wage is granted.
    pub(crate) fn cafe_employee_entry(&self, index: usize, place: u32, hour: f64) -> bool {
        let Some(c) = self.citizens.get(index) else { return false };
        if !employee(c, place, hour) || self.resident_interrupted(c.id) || self.spatial_resting(c.id) {
            return false;
        }
        let Some(room) = self.fitted_cafe(place) else { return false };
        if !self.has_table_service(room.id) || self.table_customer(c.id, room.id) {
            return false;
        }
        // The scan may be a step behind a new commuter. An existing guest
        // account cannot switch roles by waiting for its owner's next shift.
        self.cafe_decisions.accounts.get(&c.id).is_none_or(|a| {
            !a.active || (a.duty && !a.decision.interrupted
                && a.decision.actor_index == index && a.decision.cid == c.id
                && a.decision.venue == room.id && a.decision.intent == CafeIntent::Approach)
        })
    }

    /// The staffing scan checks the worker against the *inside* entrance.
    /// Have the final approach use workstation precision, including when the
    /// regular visitor could finish just outside that radius.
    pub(crate) fn scheduled_entrance_mark(&self, index: usize, place: u32, venue: VenueId) -> bool {
        self.cafe_decisions.scheduled_staff.contains(&venue)
            && self.citizens.get(index).is_some_and(|c| employee(c, place, self.cafe_decisions.hour))
    }

    /// A table order needs a live, physically staffed room. The lane alone
    /// can still carry its previous cashier while someone walks to a mark.
    pub(crate) fn table_service_staffed(&self, venue: u32, hour: f64) -> bool {
        let Some(v) = self.venues.get(venue) else { return false };
        let Some(place) = cafe_place(&self.places, v) else { return false };
        let Some(counter) = v.counter.as_ref() else { return false };
        let id = counter.barista;
        if !hour.is_finite()
            || v.kind != crate::venues::VenueKind::Cafe
            || !v.floor_y.is_finite()
            || self.fitted_cafe(place).is_none_or(|room| room.id != venue)
            || id == ID_NONE
            || counter.day != Day::Open
            || !self.places.get(place).is_some_and(|p| p.is_open(hour))
            || !v.cafe.as_ref().is_some_and(|day| day.open_at(hour))
            || !v.checkout_lanes.iter().any(|lane| lane.cashier_id == id)
            || self.cafe_decisions.scheduled_staff.contains(&venue) && !self.scheduled_service(v, hour)
        {
            return false;
        }
        let Some(a) = self.cafe_decisions.accounts.get(&id) else { return false };
        let Some(c) = self.citizens.get(a.decision.actor_index) else { return false };
        let CitizenLeg::InVenue {
            venue_id, place_id, stage: VenueStage::CafeWork, slot_id, ..
        } = c.leg else { return false };
        let opening_worker = self.cafe_decisions.stock.get(&venue)
            .is_some_and(|stock| stock.opening_worker == Some(id))
            && c.work_place == place
            && !c.schedule.iter().any(|b| b.is_cashier_shift);
        c.id == id
            && venue_id == venue
            && place_id == place
            && a.active
            && a.duty
            && a.decision.cid == id
            && a.decision.venue == venue
            && a.decision.staff
            && !a.decision.interrupted
            && a.decision.intent == CafeIntent::Work
            && a.decision.slot == slot_id
            && (opening_worker || employee(c, place, hour))
            && (c.y - v.floor_y).abs() <= 0.08
            && reached_counter(v, c, slot_id)
    }

    /// Opt in before opening the shop. A non-fitted tenant, an already
    /// staffed counter or a live visit cannot be switched into this mode.
    pub fn require_scheduled_cafe_staff(&mut self, place: u32) -> bool {
        let Some(v) = self.fitted_cafe(place) else {
            return false;
        };
        let vid = v.id;
        let Some(counter) = v.counter.as_ref() else {
            return false;
        };
        if v.cafe.is_none()
            || counter.barista != ID_NONE
            || counter.at_till.is_some()
            || counter.making.is_some()
            || !counter.ordered.is_empty()
            || !counter.ready.is_empty()
            || v.checkout_lanes.is_empty()
            || v.checkout_lanes.iter().any(|lane| {
                lane.cashier_id != ID_NONE
                    || lane.active_shopper_id != ID_NONE
                    || !lane.queue.is_empty()
            })
            || self
                .cafe_decisions
                .accounts
                .values()
                .any(|a| a.active && a.decision.venue == vid)
            || self
                .cafe_decisions
                .stock
                .get(&vid)
                .is_some_and(|s| s.opening_worker.is_some())
        {
            return false;
        }
        self.cafe_decisions.scheduled_staff.insert(vid);
        true
    }

    /// A role assignment at the door is only a commute. Admission starts
    /// when the worker actually reaches a counter mark and owns the lane.
    pub(super) fn scheduled_service(&self, v: &Venue, hour: f64) -> bool {
        let Some(place) = cafe_place(&self.places, v) else {
            return false;
        };
        let Some(counter) = v.counter.as_ref() else {
            return false;
        };
        if counter.day != Day::Open
            || counter.barista == ID_NONE
            || !self.places.get(place).is_some_and(|p| p.is_open(hour))
            || !v.cafe.as_ref().is_some_and(|day| day.open_at(hour))
            || !v
                .checkout_lanes
                .iter()
                .any(|lane| lane.cashier_id == counter.barista)
        {
            return false;
        }
        self.cafe_decisions
            .accounts
            .get(&counter.barista)
            .is_some_and(|a| {
                a.active
                    && a.duty
                    && a.decision.staff
                    && !a.decision.interrupted
                    && a.decision.venue == v.id
                    && a.decision.intent == CafeIntent::Work
                    && self.citizens.get(a.decision.actor_index).is_some_and(|c| {
                        c.id == counter.barista
                            && employee(c, place, hour)
                            && matches!(c.leg, CitizenLeg::InVenue {
                            venue_id, place_id, stage: VenueStage::CafeWork, ..
                        } if venue_id == v.id && place_id == place)
                    })
            })
    }
}

pub(super) fn reached_counter(v: &Venue, c: &Citizen, slot: Option<SlotId>) -> bool {
    let Some(mark) = slot.and_then(|s| v.slots.get(s as usize)) else {
        return false;
    };
    mark.kind == SmartSlotKind::CafeCounter
        && mark.occupant == c.id
        && c.materialized
        && c.y.is_finite()
        && c.speed.abs() <= 0.08
        && distance(c.pos, [mark.pos[0], mark.pos[2]]) <= 0.12
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cafe::tests::town_seed,
        interaction::fixture,
        life::ScheduleBlock,
        vehicles::Fleet,
    };

    fn room() -> (Network, LifeSim, VenueId) {
        let (net, mut life, vid, _) = town_seed(9., 5);
        life.enable_cafe_life = true;
        life.citizens.truncate(2);
        for (i, c) in life.citizens.iter_mut().enumerate() {
            c.materialized = true;
            c.profile.age_group = AgeGroup::Adult;
            c.profile.is_unhoused = false;
            c.held_prop = HeldPropKind::None;
            c.active_block = 0;
            c.schedule = vec![
                ScheduleBlock {
                    start_hour: 8.,
                    place_id: 0,
                    place_kind: PlaceKind::Cafe,
                    is_cashier_shift: i == 0,
                    is_dog_walk: false,
                },
                ScheduleBlock {
                    start_hour: 12.,
                    place_id: c.home_place,
                    place_kind: PlaceKind::Home,
                    is_cashier_shift: false,
                    is_dog_walk: false,
                },
            ];
        }
        assert!(!life.require_scheduled_cafe_staff(41));
        assert!(life.require_scheduled_cafe_staff(0));
        life.sync_cafe_mode(0.);
        life.cafe_decisions.hour = 9.;
        (net, life, vid)
    }

    fn arrive(life: &mut LifeSim, vid: VenueId, index: usize) {
        let [x, y, z] = life.venues.get(vid).unwrap().entrance_inside;
        let actor = &mut life.citizens[index];
        actor.pos = [x, z];
        actor.y = y;
        actor.speed = 0.;
        actor.leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: 0,
            stage: VenueStage::CafeEnter,
            nav_path: vec![[x, y, z]],
            nav_idx: 1,
            slot_id: None,
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        life.arrive_at_cafe(index, vid);
    }

    fn act(life: &mut LifeSim, vid: VenueId, index: usize) -> VenueStage {
        let CitizenLeg::InVenue {
            mut stage,
            mut nav_path,
            mut nav_idx,
            mut slot_id,
            mut dwell_s,
            mut checkout_lane,
            ..
        } = life.citizens[index].leg.clone()
        else {
            panic!("expected a fitted café")
        };
        // Mirror step_one. It lends the venue leg to the stage handler and
        // leaves a portal placeholder in the resident until the handler returns.
        let home = life.citizens[index].home_place;
        life.citizens[index].leg = CitizenLeg::InsidePortal {
            place_id: home,
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.,
        };
        life.decide_cafe_action(
            index,
            1. / 60.,
            vid,
            &mut stage,
            &mut nav_path,
            &mut nav_idx,
            &mut slot_id,
            &mut dwell_s,
            &mut checkout_lane,
        );
        life.citizens[index].leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: 0,
            stage,
            nav_path,
            nav_idx,
            slot_id,
            dwell_s,
            shelves_left: 0,
            checkout_lane,
        };
        stage
    }

    const PRICE: u32 = 475;
    const BALANCE: u32 = 900;

    struct TableRun {
        net: Network,
        life: LifeSim,
        vid: VenueId,
        slot: SlotId,
        id: u32,
        tick: u32,
    }

    impl TableRun {
        fn new() -> Self {
            let (net, mut life, vid) = room();
            let mut diner = life.citizens.pop().unwrap();
            arrive(&mut life, vid, 0);
            life.start_cafe_shift(&net, vid, 0, [0.; 2], 9.);
            assert_eq!(act(&mut life, vid, 0), VenueStage::CafeWork);
            let worker = &mut life.citizens[0];
            let CitizenLeg::InVenue {
                slot_id: Some(slot), ref nav_path, ref mut nav_idx, ..
            } = worker.leg else { panic!("no counter assignment") };
            *nav_idx = nav_path.len();
            let mark = &life.venues.get(vid).unwrap().slots[slot as usize];
            worker.pos = [mark.pos[0], mark.pos[2]];
            worker.yaw = mark.heading;
            assert_eq!(act(&mut life, vid, 0), VenueStage::CafeWork);
            assert!(life.table_service_staffed(vid, 9.));

            let room = life.venues.get(vid).unwrap();
            let chair = room.slots.iter().find(|s| {
                s.kind == SmartSlotKind::CafeSeat
                    && s.group != u16::MAX
                    && crate::cafe_life::clear_of_service(room, s)
                    && !room.find_path(room.entrance_inside, s.pos).is_empty()
            }).expect("no reachable table");
            let slot = chair.id;
            let (sin, cos) = chair.heading.sin_cos();
            let plate = [
                chair.pos[0] + 0.42 * sin,
                room.floor_y + 0.79,
                chair.pos[2] + 0.42 * cos,
            ];
            let [x, _, z] = room.entrance_outside;
            assert_eq!(life.register_staffed_table_service(vid, &[(slot, plate)], PRICE).unwrap(), 1);

            // Establish the world clock before offering a ticket. No planner
            // or model is involved, and the diner has no prior café account.
            life.step(&net, &Fleet::default(), [0.; 2], 9., 32400., 0.1, &[]);
            let id = diner.id;
            diner.work_place = 41;
            diner.pos = [x, z];
            diner.speed = 0.;
            diner.cruise_speed = 1.2;
            diner.leg = CitizenLeg::InsidePortal {
                place_id: 41, place_kind: PlaceKind::Workplace,
                macro_dest: None, macro_progress: 0.,
            };
            life.citizens.push(diner);
            life.set_daily_residents(&[id]).unwrap();
            life.behavior.restore_drives(id, CitizenDrives { hunger: 0.82, ..Default::default() });
            assert!(life.set_cafe_balance(id, BALANCE));
            assert_eq!(life.posted_meal(0), Some((PRICE, 1)));
            Self { net, life, vid, slot, id, tick: 0 }
        }

        fn order(&mut self) {
            assert!(self.life.commit_table_order(1, 0, 0, 0, PRICE));
            assert!(self.life.table_ordered(self.id, self.vid));
            assert!(!self.life.commit_table_order(1, 0, 0, 0, PRICE));
            assert_eq!(self.life.resident_balance_cents(self.id), Some(BALANCE));
            assert!(self.life.venues.get(self.vid).unwrap().slots[self.slot as usize].is_free());
            let door = self.life.places.get(0).unwrap().door.pos;
            self.life.begin_trip_to(&self.net, 1, 0, PlaceKind::Cafe, door);
        }

        fn step(&mut self) {
            self.tick += 1;
            let elapsed = f64::from(self.tick) * 0.1;
            self.life.step(&self.net, &Fleet::default(), [0.; 2],
                9. + elapsed / 3600., 32400. + elapsed, 0.1, &[]);
            let guest = &self.life.citizens[1];
            assert!(!self.life.cafe_active(self.id));
            assert!(self.life.venues.get(self.vid).unwrap().checkout_slot_for(self.id).is_none());
            assert_ne!(guest.held_prop, HeldPropKind::CoffeeCup);
            assert_eq!(self.life.cafe_diagnostics().payments, 0);
        }

        fn expect_unpaid_exit(&mut self) {
            for _ in 0..600 {
                self.step();
                assert_eq!(self.life.resident_balance_cents(self.id), Some(BALANCE));
                assert!(self.life.table_meal(self.id).is_none());
                if !self.life.food_guest(self.id) {
                    assert!(self.life.recent_table_meals().all(|(id, _, _)| id != self.id));
                    return;
                }
            }
            panic!("unpaid diner never left: {:?}", self.life.citizens[1].leg);
        }
    }

    #[test]
    fn direct_ticket_walks_to_the_table_pays_once_and_finishes_a_daily_meal() {
        let mut run = TableRun::new();
        run.order();
        let mut walked = false;
        let mut sitting = false;
        let mut object = None;
        let mut bites = 0;
        let mut held = false;
        for _ in 0..4600 {
            run.step();
            let life = &run.life;
            let guest = &life.citizens[1];
            let room = life.venues.get(run.vid).unwrap();
            if let CitizenLeg::InVenue { stage, slot_id: Some(slot), .. } = guest.leg {
                assert_eq!(slot, run.slot);
                assert_eq!(room.slots[slot as usize].occupant, run.id);
                walked |= stage == VenueStage::LeisureSeat && guest.speed > 0.08;
                sitting |= stage == VenueStage::CafeSitDown;
                let (manner, put) = life.manner(guest);
                assert!(manner.is_nan() && put.iter().all(|p| p.is_nan()));
            }
            let Some(meal) = life.table_meal(run.id) else {
                assert!(object.is_none(), "the paid serving disappeared");
                assert_eq!(life.resident_balance_cents(run.id), Some(BALANCE));
                continue;
            };
            assert!(walked && sitting && meal.served && meal.paid && !meal.unavailable);
            assert_eq!(life.resident_balance_cents(run.id), Some(BALANCE - PRICE));
            assert_eq!(*object.get_or_insert(meal.object), meal.object);
            assert_eq!(life.interactions.get(fixture(run.vid, run.slot)).unwrap().occupant, Some(run.id));
            assert!(meal.mouthfuls >= bites);
            bites = meal.mouthfuls;
            held |= meal.held;
            if meal.done {
                assert!(held && bites > 0 && bites == meal.total_mouthfuls);
                assert_eq!(meal.eaten, 3);
                assert!(life.daily_drives(run.id).unwrap().hunger < 0.82);
                assert!(life.interactions.get(meal.object).is_none());
                assert_eq!(life.recent_table_meals().filter(|(id, _, cue)| *id == run.id && cue.done).count(), 1);
                return;
            }
            assert_eq!(life.interactions.get(meal.object).unwrap().occupant, Some(run.id));
        }
        panic!("meal did not finish: {:?} / {:?}", run.life.citizens[1].leg, run.life.table_meal(run.id));
    }

    #[test]
    fn a_registered_table_does_not_turn_an_ordinary_coffee_visit_into_a_meal() {
        let mut run = TableRun::new();
        arrive(&mut run.life, run.vid, 1);
        assert_eq!(act(&mut run.life, run.vid, 1), VenueStage::CheckoutQueue);
        assert!(run.life.current_menu(run.id).is_some());
        assert!(!run.life.commit_table_order(1, 0, 0, 0, PRICE));
        assert!(!run.life.food_guest(run.id));
        assert!(run.life.table_meal(run.id).is_none());
        assert_eq!(run.life.resident_balance_cents(run.id), Some(BALANCE));
    }

    #[test]
    fn the_last_chair_can_be_taken_after_the_ticket_without_a_charge() {
        let mut run = TableRun::new();
        run.order();
        let (_, town, _, _) = town_seed(9., 5);
        let mut other = town.citizens[2].clone();
        let room = run.life.venues.get_mut(run.vid).unwrap();
        let seat = &mut room.slots[run.slot as usize];
        seat.occupant = other.id;
        other.pos = [seat.pos[0], seat.pos[2]];
        other.y = room.floor_y;
        other.yaw = seat.heading;
        other.speed = 0.;
        other.materialized = true;
        other.profile.age_group = AgeGroup::Adult;
        other.held_prop = HeldPropKind::CoffeeCup;
        other.schedule = run.life.citizens[1].schedule.clone();
        other.active_block = 0;
        other.leg = CitizenLeg::InVenue {
            venue_id: run.vid, place_id: 0, stage: VenueStage::CafeSeated,
            nav_path: vec![], nav_idx: 0, slot_id: Some(run.slot),
            dwell_s: 120., shelves_left: 0, checkout_lane: None,
        };
        let other_id = other.id;
        run.life.citizens.push(other);
        assert!(run.life.posted_meal(0).is_none());
        run.expect_unpaid_exit();
        assert_eq!(run.life.venues.get(run.vid).unwrap().slots[run.slot as usize].occupant, other_id);
        assert!(run.life.table_meal(other_id).is_none());
    }

    #[test]
    fn withdrawal_before_arrival_or_lost_staff_after_claim_cannot_debit() {
        let mut run = TableRun::new();
        assert!(run.life.commit_table_order(1, 0, 0, 0, PRICE));
        run.life.abandon_table_order(1);
        assert!(!run.life.food_guest(run.id));
        assert_eq!(run.life.resident_balance_cents(run.id), Some(BALANCE));
        run.order();
        for _ in 0..300 {
            run.step();
            if let CitizenLeg::InVenue { stage: VenueStage::CafeSitDown, .. } = run.life.citizens[1].leg {
                run.life.citizens[0].materialized = false;
                assert!(!run.life.table_service_staffed(run.vid, 9.));
                run.expect_unpaid_exit();
                assert!(run.life.venues.get(run.vid).unwrap().slots[run.slot as usize].is_free());
                return;
            }
        }
        panic!("no chair transition before withdrawal: {:?}", run.life.citizens[1].leg);
    }

    #[test]
    fn absent_worker_cannot_be_replaced_or_sell_to_an_appointment() {
        let (net, mut life, vid) = room();
        life.citizens[0].materialized = false;
        arrive(&mut life, vid, 1);
        let guest = life.citizens[1].id;
        let balance = life.resident_balance_cents(guest);
        life.start_cafe_shift(&net, vid, 0, [0.; 2], 9.);
        assert_eq!(life.citizens.len(), 2);
        assert_eq!(
            life.venues
                .get(vid)
                .unwrap()
                .counter
                .as_ref()
                .unwrap()
                .barista,
            ID_NONE
        );
        assert_eq!(act(&mut life, vid, 1), VenueStage::ExitVenue);
        assert_eq!(
            life.cafe_decision(guest).unwrap().outcome,
            CafeOutcome::Closed
        );
        assert_eq!(life.resident_balance_cents(guest), balance);
        assert_eq!(life.cafe_diagnostics().payments, 0);
        assert!(
            life.venues
                .get(vid)
                .unwrap()
                .checkout_slot_for(guest)
                .is_none()
        );
    }

    #[test]
    fn sole_opening_worker_finishes_entering_before_the_next_shift_scan() {
        let (net, mut life, vid) = room();
        arrive(&mut life, vid, 0);
        assert!(life.scheduled_entrance_mark(0, 0, vid));
        assert!(!life.scheduled_entrance_mark(1, 0, vid));
        // The old visitor radius of 22 cm stopped a real worker here.
        life.citizens[0].pos[1] += 0.2064467276481261;
        assert!(life.arriving_worker(vid, 0, 9.).is_none());
        life.citizens[0].pos[1] -= 0.2064467276481261;
        assert_eq!(act(&mut life, vid, 0), VenueStage::CafeEnter);
        assert_eq!(life.arriving_worker(vid, 0, 9.), Some(0));
        assert!(!life.table_service_staffed(vid, 9.));
        life.start_cafe_shift(&net, vid, 0, [0.;2], 9.);
        assert_eq!(act(&mut life, vid, 0), VenueStage::CafeWork);
        assert!(!life.table_service_staffed(vid, 9.));
    }

    #[test]
    fn scheduled_worker_must_reach_the_counter_before_guests_can_queue() {
        let (net, mut life, vid) = room();
        arrive(&mut life, vid, 0);
        let worker = life.citizens[0].id;
        life.citizens[0].pos[0] += 1.;
        assert!(life.arriving_worker(vid, 0, 9.).is_none());
        life.citizens[0].pos[0] -= 1.;
        assert!(life.arriving_worker(vid, 0, 13.).is_none());
        life.start_cafe_shift(&net, vid, 0, [0.; 2], 9.);
        assert_eq!(
            life.venues
                .get(vid)
                .unwrap()
                .counter
                .as_ref()
                .unwrap()
                .barista,
            worker
        );
        assert!(!life.require_scheduled_cafe_staff(0));
        assert_eq!(act(&mut life, vid, 0), VenueStage::CafeWork);
        assert!(!life.table_service_staffed(vid, 9.));
        arrive(&mut life, vid, 1);
        let guest = life.citizens[1].id;
        assert_eq!(act(&mut life, vid, 1), VenueStage::CafeEnter);
        assert!(
            life.venues
                .get(vid)
                .unwrap()
                .checkout_slot_for(guest)
                .is_none()
        );
        let CitizenLeg::InVenue {
            ref nav_path,
            ref mut nav_idx,
            slot_id: Some(slot),
            ..
        } = life.citizens[0].leg
        else {
            panic!("missing work assignment")
        };
        *nav_idx = nav_path.len();
        let mark = &life.venues.get(vid).unwrap().slots[slot as usize];
        life.citizens[0].pos = [mark.pos[0], mark.pos[2]];
        life.citizens[0].yaw = mark.heading;
        assert_eq!(act(&mut life, vid, 0), VenueStage::CafeWork);
        let venue = life.venues.get(vid).unwrap();
        assert!(life.scheduled_service(venue, 9.));
        assert!(!life.scheduled_service(venue, 13.));
        assert!(!life.scheduled_service(venue, 23.));
        assert!(life.table_service_staffed(vid, 9.));
        assert!(!life.table_service_staffed(vid, 13.));
        assert!(!life.table_service_staffed(vid, f64::NAN));
        life.citizens[0].y += 0.2;
        assert!(!life.table_service_staffed(vid, 9.));
        life.citizens[0].y = life.venues.get(vid).unwrap().floor_y;
        life.venues.get_mut(vid).unwrap().slots[slot as usize].occupant = ID_NONE;
        assert!(!life.table_service_staffed(vid, 9.));
        life.venues.get_mut(vid).unwrap().slots[slot as usize].occupant = worker;
        assert_eq!(act(&mut life, vid, 1), VenueStage::CheckoutQueue);
        let venue = life.venues.get(vid).unwrap();
        assert!(venue.checkout_slot_for(guest).is_some());
        assert!(
            venue
                .checkout_lanes
                .iter()
                .all(|lane| lane.cashier_id == worker)
        );
        assert!(!life.cafe_decision(guest).unwrap().staff);
        assert_eq!(life.cafe_diagnostics().payments, 0);
        assert_eq!(life.citizens.len(), 2);
    }
}
