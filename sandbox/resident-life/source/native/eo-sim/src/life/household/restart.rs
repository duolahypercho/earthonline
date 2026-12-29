//! One receipt per household, valid only for the completed block on its
//! original logical day. A receipt can redirect an ordinary schedule
//! transition home. It never performs a sale, serves food or moves a body.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
enum Completion {
    Delivered { purchase: u32 },
    Supper { home: bool, bites: u8, consumed: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(in crate::life) struct Receipt {
    day: i64,
    block: usize,
    place: PlaceId,
    kind: u8,
    // Retain the exact authored boundaries across JSON round trips.
    start_bits: u64,
    end_bits: u64,
    observed_bits: u64,
    completion: Completion,
}

fn window(c: &Citizen, block: usize) -> Option<(ScheduleBlock, ScheduleBlock)> {
    let current = *c.schedule.get(block)?;
    let next = *c.schedule.get(block.checked_add(1)?)?;
    if !(0. ..24.).contains(&current.start_hour)
        || !(current.start_hour..24.).contains(&next.start_hour)
        || current.start_hour >= next.start_hour
        || current.is_cashier_shift || current.is_dog_walk
    {
        return None;
    }
    match current.place_kind {
        PlaceKind::Supermarket => Some((current, next)),
        PlaceKind::Cafe | PlaceKind::Restaurant
            if (16. ..22.).contains(&current.start_hour)
                && next.place_kind == PlaceKind::Home && next.place_id == c.home_place
                && !next.is_cashier_shift && !next.is_dog_walk => Some((current, next)),
        _ => None,
    }
}

impl Receipt {
    fn in_window(self, day: i64, hour: f64) -> bool {
        let start = f64::from_bits(self.start_bits);
        let end = f64::from_bits(self.end_bits);
        let observed = f64::from_bits(self.observed_bits);
        self.day == day && (-1..=i64::from(u32::MAX)).contains(&day)
            && (0. ..24.).contains(&start) && (start..end).contains(&observed)
            && observed <= hour && hour < end && end < 24.
    }

    fn matches(self, life: &LifeSim, c: &Citizen, state: HouseholdState) -> bool {
        let Some((current, next)) = window(c, self.block) else { return false };
        if !state.matches(c)
            || self.place != current.place_id || self.kind != current.place_kind as u8
            || self.start_bits != current.start_hour.to_bits()
            || self.end_bits != next.start_hour.to_bits()
            || !life.places.get(self.place).is_some_and(|p| {
                p.id == self.place && p.kind == current.place_kind
            })
        {
            return false;
        }
        match self.completion {
            Completion::Delivered { purchase } => {
                current.place_kind == PlaceKind::Supermarket && purchase > 0
                    && purchase == state.purchases && purchase == state.deliveries && !state.carrying
            }
            Completion::Supper { home, bites, consumed } => {
                matches!(current.place_kind, PlaceKind::Cafe | PlaceKind::Restaurant)
                    && (1..=64).contains(&bites) && consumed == state.consumed
                    && (!home || consumed > 0)
            }
        }
    }
}

impl HouseholdState {
    pub(super) fn validate_settled(self, life: &LifeSim, c: &Citizen) -> Result<()> {
        if let Some(receipt) = self.settled {
            ensure!(receipt.in_window(receipt.day, f64::from_bits(receipt.observed_bits))
                && receipt.matches(life, c, self), "invalid settled household block");
        }
        Ok(())
    }

    pub(in crate::life) fn validate_settled_day(self, day: i64, hour: f64) -> Result<()> {
        ensure!(self.settled.is_none_or(|receipt| receipt.in_window(day, hour)),
            "settled household block disagrees with resident calendar");
        Ok(())
    }
}

impl LifeSim {
    /// Run after the household and table controllers. Only a new physical
    /// completion on this tick can create a receipt. A previous sale or a
    /// meal still in progress cannot settle a scheduled outing.
    pub(in crate::life) fn observe_settled_blocks(&mut self, day: i64, hour: f64, time: f64) {
        if !time.is_finite() || !(0. ..24.).contains(&hour)
            || !(-1..=i64::from(u32::MAX)).contains(&day)
        {
            return;
        }
        for i in 0..self.households.residents.len() {
            let resident = &self.households.residents[i];
            let Some(index) = resident.lookup(self) else { continue };
            let c = &self.citizens[index];
            let state = resident.state;
            let serving = resident.serving;
            if let Some(old) = state.settled {
                if old.in_window(day, hour) && old.matches(self, c, state) {
                    continue;
                }
                self.households.residents[i].state.settled = None;
            }
            let block = c.active_block;
            let Some((current, next)) = window(c, block) else { continue };
            if !(current.start_hour..next.start_hour).contains(&hour)
                || crate::life::active_schedule_block(&c.schedule, hour) != block
                || !c.materialized || state.carrying
            {
                continue;
            }
            let completion = match current.place_kind {
                PlaceKind::Supermarket => {
                    let events = &self.households.events;
                    if !events.iter().rev().take_while(|e| e.s == time).any(|e| {
                        e.id == c.id && e.kind == "delivery" && e.place == c.home_place
                    }) {
                        continue;
                    }
                    // Tie the delivery to the paid checkout for this block,
                    // not a basket bought at a different store or yesterday.
                    let elapsed = (hour - current.start_hour) * 3600.;
                    let paid = events.iter().rev().find(|e| e.id == c.id && e.kind == "purchase");
                    if !paid.is_some_and(|e| {
                        e.place == current.place_id && e.amount_cents == -i64::from(state.basket_cents)
                            && (0. ..=elapsed + 1e-6).contains(&(time - e.s))
                    }) {
                        continue;
                    }
                    Completion::Delivered { purchase: state.purchases }
                }
                PlaceKind::Cafe | PlaceKind::Restaurant => {
                    let CitizenLeg::InVenue { stage: VenueStage::CafeSeated, place_id, .. } = c.leg
                        else { continue };
                    let Some((_, _, cue)) = self.recent_table_meals().find(|&(id, at, cue)| {
                        id == c.id && at == time && cue.served && cue.done && !cue.unavailable
                            && !cue.held && cue.eaten == 3 && cue.mouthfuls > 0
                            && cue.mouthfuls == cue.total_mouthfuls && cue.paid != cue.home
                    }) else { continue };
                    let place = if cue.home { c.home_place } else { current.place_id };
                    let room = if cue.home { VenueKind::House } else { VenueKind::Cafe };
                    let Some(seat) = station(self, c, place, room, SmartSlotKind::CafeSeat)
                        else { continue };
                    if place_id != place || self.table_meal(c.id) != Some(cue)
                        || (cue.home && serving != Some(seat))
                    {
                        continue;
                    }
                    Completion::Supper { home: cue.home, bites: cue.mouthfuls, consumed: state.consumed }
                }
                _ => continue,
            };
            let receipt = Receipt {
                day, block, place: current.place_id, kind: current.place_kind as u8,
                start_bits: current.start_hour.to_bits(), end_bits: next.start_hour.to_bits(),
                observed_bits: hour.to_bits(), completion,
            };
            if receipt.matches(self, c, state) {
                self.households.residents[i].state.settled = Some(receipt);
            }
        }
    }

    /// Match the requested schedule block, not the fresh resident's initial
    /// home block. The normal transition still owns all movement and claims.
    pub(in crate::life) fn settled_block_home(
        &self, c: &Citizen, block: usize, day: i64, hour: f64,
    ) -> Option<PlaceId> {
        let state = self.household(c.id)?;
        let receipt = state.settled?;
        (receipt.block == block && receipt.in_window(day, hour)
            && crate::life::active_schedule_block(&c.schedule, hour) == block
            && receipt.matches(self, c, state)).then_some(c.home_place)
    }

    /// A kitchen can release the chair before the next planner step. Only
    /// the resident's own completed home serving in this active block can
    /// bridge that gap. A debit or a grocery delivery is insufficient.
    pub(in crate::life) fn settled_home_supper(
        &self, c: &Citizen, day: i64, hour: f64,
    ) -> Option<u8> {
        let state = self.household(c.id)?;
        let Completion::Supper { home: true, bites, .. } = state.settled?.completion
            else { return None };
        (!state.carrying && self.settled_block_home(c, c.active_block, day, hour) == Some(c.home_place))
            .then_some(bites)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::venues::{bay_market_layout, house_layout};

    const SHOP: f64 = 17. * 3600.;
    const SUPPER: f64 = 19. * 3600.;

    fn fixture() -> (LifeSim, CitizenId) {
        let (_, mut life, _, _) = crate::cafe::tests::town(9.);
        life.citizens.truncate(1);
        life.enable_cafe_life = true;
        life.venues = VenueRegistry::new();
        let layout = bay_market_layout(1., 0.);
        let mut places = life.places.all().to_vec();
        let mut shop = places[0].clone();
        shop.id = places.len() as u32;
        shop.kind = PlaceKind::Supermarket;
        shop.building_id = layout.building_id.clone();
        let market = shop.id;
        places.push(shop);
        life.places = Arc::new(PlaceIndex::from_places(places));
        life.venues.register(layout);
        let home = life.places.get(1).unwrap();
        life.venues.register(house_layout(&home.building_id, "Home", home.door.pos, home.door.normal, 0.));
        let c = &mut life.citizens[0];
        c.home_place = 1;
        c.work_place = 41;
        c.materialized = true;
        c.profile.age_group = AgeGroup::Adult;
        c.held_prop = HeldPropKind::None;
        c.speed = 0.;
        let block = |start_hour, place_id, place_kind| ScheduleBlock {
            start_hour, place_id, place_kind, is_cashier_shift: false, is_dog_walk: false,
        };
        c.schedule = vec![
            block(8., 41, PlaceKind::Workplace),
            block(17., market, PlaceKind::Supermarket),
            block(19., 0, PlaceKind::Cafe),
            block(21., 1, PlaceKind::Home),
        ];
        c.active_block = 1;
        let id = c.id;
        life.set_daily_residents(&[id]).unwrap();
        life.set_households(&[id], 1800, 500).unwrap();
        assert!(life.set_cafe_balance(id, 1000));
        (life, id)
    }

    fn checkout(life: &mut LifeSim, id: CitizenId) {
        let c = &mut life.citizens[0];
        let place_id = c.schedule[1].place_id;
        let venue_id = life.venues.by_building(&life.places.get(place_id).unwrap().building_id).unwrap();
        let room = life.venues.get_mut(venue_id).unwrap();
        let (lane, slot) = room.join_checkout_queue(id, 2, 30.).unwrap();
        let [x, y, z] = room.slots[slot as usize].pos;
        c.pos = [x, z];
        c.y = y;
        c.leg = CitizenLeg::InVenue {
            venue_id, place_id, stage: VenueStage::CheckoutRegister, nav_path: vec![],
            nav_idx: 0, slot_id: Some(slot), dwell_s: 0., shelves_left: 0, checkout_lane: Some(lane),
        };
        let mut events = Vec::new();
        for dt in [1.1, 1.05] {
            room.step_with_checkout_arrival(dt, &[c.pos], &mut events, |_, _| Some(c.pos));
        }
        assert!(matches!(events.last(), Some(VenueEvent::ShopperCheckoutComplete { .. })));
        assert!(life.household_checkout(venue_id, lane, id, SHOP + 90.));
    }

    fn home_station(life: &mut LifeSim, kind: SmartSlotKind) -> (VenueId, SlotId) {
        let c = &mut life.citizens[0];
        let venue_id = life.venues.by_building(&life.places.get(c.home_place).unwrap().building_id).unwrap();
        let room = life.venues.get_mut(venue_id).unwrap();
        if let CitizenLeg::InVenue { venue_id: old_room, slot_id: Some(old_slot), .. } = c.leg
            && old_room == venue_id
        {
            room.release_slot(old_slot, c.id);
        }
        let slot = room.claim_free_slot(kind, c.id, 0).unwrap();
        let mark = &room.slots[slot as usize];
        c.pos = [mark.pos[0], mark.pos[2]];
        c.y = mark.pos[1];
        c.yaw = mark.heading;
        let stage = if kind == SmartSlotKind::HomeBed { VenueStage::HomeRest } else { VenueStage::CafeSeated };
        c.leg = CitizenLeg::InVenue {
            venue_id, place_id: c.home_place, stage, nav_path: vec![], nav_idx: 0,
            slot_id: Some(slot), dwell_s: 600., shelves_left: 0, checkout_lane: None,
        };
        life.interactions.sync_venue(room);
        (venue_id, slot)
    }

    fn deliver(life: &mut LifeSim) {
        home_station(life, SmartSlotKind::HomeBed);
        life.citizens[0].held_prop = HeldPropKind::GroceryBag;
        let time = SHOP + 150.;
        life.step_households(time / 3600., time, 1.);
        life.observe_settled_blocks(4, time / 3600., time);
    }

    #[test]
    fn only_a_paid_delivery_suppresses_the_same_block_after_restore() {
        let (mut life, id) = fixture();
        checkout(&mut life, id);
        life.observe_settled_blocks(4, (SHOP + 90.) / 3600., SHOP + 90.);
        assert!(life.household(id).unwrap().settled.is_none());
        deliver(&mut life);
        let saved = life.saved_household(id).unwrap().unwrap();
        assert_eq!((saved.purchases, saved.deliveries, saved.pantry), (1, 1, 2));
        let bytes = serde_json::to_vec(&saved).unwrap();
        let saved: HouseholdState = serde_json::from_slice(&bytes).unwrap();
        let (mut fresh, _) = fixture();
        fresh.households = Households::default();
        fresh.check_household(id, Some(saved)).unwrap();
        fresh.restore_household(0, saved);
        fresh.citizens[0].active_block = 0;
        let c = &fresh.citizens[0];
        assert_eq!(fresh.settled_block_home(c, 1, 4, 18.), Some(c.home_place));
        assert_eq!(fresh.settled_block_home(c, 1, 5, 18.), None);
        assert_eq!(fresh.settled_block_home(c, 2, 4, 19.), None);
        assert_eq!(fresh.settled_block_home(c, 1, 4, 17.), None);
        assert_eq!(fresh.household(id), Some(saved));
        assert!(saved.validate_settled_day(4, 18.).is_ok());
        assert!(saved.validate_settled_day(4, 19.).is_err());
        assert!(saved.validate_settled_day(5, 18.).is_err());
        fresh.citizens[0].schedule[1].start_hour = 16.99;
        assert!(fresh.check_household(id, Some(saved)).is_err());
        assert_eq!(fresh.settled_block_home(&fresh.citizens[0], 1, 4, 18.), None);
    }

    #[test]
    fn a_changed_market_or_unrelated_duty_cannot_consume_the_receipt() {
        let (mut life, id) = fixture();
        checkout(&mut life, id);
        deliver(&mut life);
        let saved = life.saved_household(id).unwrap().unwrap();
        for change in 0..4 {
            let mut changed = life.citizens[0].clone();
            match change {
                0 => changed.schedule[1].place_id = 0,
                1 => changed.schedule[1].is_cashier_shift = true,
                2 => changed.schedule[1].is_dog_walk = true,
                _ => changed.schedule[2].start_hour = 19.5,
            }
            assert!(saved.validate_settled(&life, &changed).is_err());
            assert_eq!(life.settled_block_home(&changed, 1, 4, 18.), None);
        }
        life.observe_settled_blocks(5, 18., 86400. + 18. * 3600.);
        assert!(life.household(id).unwrap().settled.is_none());
    }

    fn complete_meal(life: &mut LifeSim, id: CitizenId) {
        for tick in 1..=6000 {
            let time = SUPPER + f64::from(tick) * 0.1;
            life.update_table_meals(time, 0.1);
            life.observe_settled_blocks(4, time / 3600., time);
            let cue = life.table_meal(id).unwrap();
            if cue.done {
                break;
            }
            assert!(life.household(id).unwrap().settled.is_none());
        }
        assert!(life.table_meal(id).unwrap().done);
    }

    fn stocked_home_supper() -> (LifeSim, CitizenId) {
        let (mut life, id) = fixture();
        checkout(&mut life, id);
        deliver(&mut life);
        life.citizens[0].active_block = 2;
        let (venue, seat) = home_station(&mut life, SmartSlotKind::CafeSeat);
        let c = &life.citizens[0];
        let plate = [c.pos[0] + 0.5 * c.yaw.sin(), c.y + 0.79, c.pos[1] + 0.5 * c.yaw.cos()];
        life.register_home_meal(venue, seat, plate).unwrap();
        (life, id)
    }

    #[test]
    fn supper_requires_the_last_mouthful_and_never_consumes_twice() {
        let (mut life, id) = stocked_home_supper();
        complete_meal(&mut life, id);
        let bites = life.table_meal(id).unwrap().mouthfuls;
        assert!(crate::cafe_life::rise(&mut life.citizens[0].leg));
        assert!(life.table_meal(id).is_none());
        life.observe_settled_blocks(4, 20., 20. * 3600.);
        let saved = life.saved_household(id).unwrap().unwrap();
        assert_eq!((saved.pantry, saved.consumed), (1, 1));
        assert_eq!(life.settled_home_supper(&life.citizens[0], 4, 20.), Some(bites));
        assert_eq!(life.settled_block_home(&life.citizens[0], 2, 4, 20.), Some(1));
        assert_eq!(life.settled_block_home(&life.citizens[0], 2, 5, 20.), None);
        assert_eq!(life.resident_balance_cents(id), Some(500));
        assert_eq!(life.household(id), Some(saved));
    }

    #[test]
    fn home_supper_restart_checks_the_person_block_and_original_interval() {
        let (mut life, id) = stocked_home_supper();
        complete_meal(&mut life, id);
        let bites = life.table_meal(id).unwrap().mouthfuls;
        let saved = life.saved_household(id).unwrap().unwrap();
        let bytes = serde_json::to_vec(&saved).unwrap();
        let saved: HouseholdState = serde_json::from_slice(&bytes).unwrap();
        let (mut fresh, _) = fixture();
        fresh.households = Households::default();
        fresh.check_household(id, Some(saved)).unwrap();
        fresh.restore_household(0, saved);
        fresh.citizens[0].active_block = 0;
        let c = &fresh.citizens[0];
        assert_eq!(fresh.settled_block_home(c, 2, 4, 20.), Some(c.home_place));
        assert_eq!(fresh.settled_home_supper(c, 4, 20.), None);
        fresh.citizens[0].active_block = 2;
        let c = &fresh.citizens[0];
        assert_eq!(fresh.settled_home_supper(c, 4, 20.), Some(bites));
        for (day, hour) in [(3, 20.), (5, 20.), (4, 19.), (4, 21.), (4, f64::NAN)] {
            assert_eq!(fresh.settled_home_supper(c, day, hour), None);
        }
        let mut replacement = c.clone();
        replacement.walker_id ^= 1;
        assert_eq!(fresh.settled_home_supper(&replacement, 4, 20.), None);
        replacement = c.clone();
        replacement.profile.household_id ^= 1;
        assert_eq!(fresh.settled_home_supper(&replacement, 4, 20.), None);
        assert_eq!(fresh.household(id), Some(saved));
    }

    #[test]
    fn home_supper_rejects_an_interrupted_serving_and_a_stale_table_cue() {
        for interrupted in [true, false] {
            let (mut life, id) = stocked_home_supper();
            let mut time = SUPPER;
            for tick in 1..=6000 {
                time = SUPPER + f64::from(tick) * 0.1;
                life.update_table_meals(time, 0.1);
                let cue = life.table_meal(id).unwrap();
                if interrupted && cue.mouthfuls > 0 {
                    life.interactions.interrupt(id);
                    time += 0.1;
                    life.update_table_meals(time, 0.1);
                    break;
                }
                if cue.done {
                    // The terminal cue is retained but no longer fresh.
                    time += 0.1;
                    break;
                }
            }
            assert_eq!(life.household(id).unwrap().consumed, 1);
            assert!(life.recent_table_meals().any(|(who, _, cue)| {
                who == id && if interrupted { !cue.served } else { cue.done && cue.served }
            }));
            life.observe_settled_blocks(4, time / 3600., time);
            assert_eq!(life.settled_home_supper(&life.citizens[0], 4, 20.), None);
            assert_eq!(life.settled_block_home(&life.citizens[0], 2, 4, 20.), None);
        }
    }

    #[test]
    fn a_paid_supper_is_distinct_from_a_pantry_serving() {
        let (mut life, id) = fixture();
        let place = life.places.get(0).unwrap();
        let mut layout = house_layout(&place.building_id, "Dinner", place.door.pos, place.door.normal, 0.);
        layout.kind = VenueKind::Cafe;
        let venue_id = life.venues.register(layout);
        let room = life.venues.get_mut(venue_id).unwrap();
        let slot = room.claim_free_slot(SmartSlotKind::CafeSeat, id, 0).unwrap();
        let mark = &room.slots[slot as usize];
        let c = &mut life.citizens[0];
        c.active_block = 2;
        c.pos = [mark.pos[0], mark.pos[2]];
        c.y = mark.pos[1];
        c.yaw = mark.heading;
        c.leg = CitizenLeg::InVenue {
            venue_id, place_id: 0, stage: VenueStage::CafeSeated, nav_path: vec![],
            nav_idx: 0, slot_id: Some(slot), dwell_s: 600., shelves_left: 0, checkout_lane: None,
        };
        let plate = [c.pos[0] + 0.5 * c.yaw.sin(), c.y + 0.79, c.pos[1] + 0.5 * c.yaw.cos()];
        life.interactions.sync_venue(room);
        life.register_table_meal(venue_id, slot, plate, 450).unwrap();
        complete_meal(&mut life, id);
        let saved = life.saved_household(id).unwrap().unwrap();
        assert_eq!(saved.consumed, 0);
        assert_eq!(life.settled_home_supper(&life.citizens[0], 4, 20.), None);
        assert_eq!(life.resident_balance_cents(id), Some(550));
        assert_eq!(life.settled_block_home(&life.citizens[0], 2, 4, 20.), Some(1));
        let (net, _, _, _) = crate::cafe::tests::town(9.);
        assert_eq!(life.active_outing(&net, 0, 20., 116. * 3600.), Some(1));
        assert_eq!(life.active_outing(&net, 0, 20., 140. * 3600.), None);
        assert_eq!(life.active_outing(&net, 0, 21., 117. * 3600.), None);
        assert_eq!(life.resident_balance_cents(id), Some(550));
    }
}
