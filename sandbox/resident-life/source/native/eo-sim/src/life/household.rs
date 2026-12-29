//! Opt-in household provisions and wages. The café account remains the
//! sole cash balance. A bag is visual evidence, never proof of purchase.
use super::*;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

pub(super) mod restart;

const LIMIT: usize = 16;
const LOG_LIMIT: usize = 256;
const SERVINGS: u32 = 2;
pub(super) const SATIETY_S: f64 = 3. * 3600.;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HouseholdState {
    pub id: u32,
    walker: u32,
    household: u32,
    home: u32,
    work: u32,
    pub wage_cents_per_hour: u32,
    pub basket_cents: u32,
    pub pantry: u32,
    pub carrying: bool,
    pub earned_cents: u64,
    pub purchases: u32,
    pub deliveries: u32,
    pub consumed: u32,
    /// Remaining time until another full meal makes sense, measured from
    /// the last mouthful whether it was at home or out.
    #[serde(default, with = "fraction")]
    pub satiety_s: f64,
    /// Fractional cents earned but not yet credited.
    #[serde(with = "fraction")]
    pub remainder: f64,
    /// Present only when the last observed step accrued wages. A checkpoint
    /// can be restored at the same instant or on a new local clock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wage_tick: Option<WageTick>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    settled: Option<restart::Receipt>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct WageTick {
    #[serde(with = "fraction")]
    time_s: f64,
    #[serde(with = "fraction")]
    hour: f64,
}

// serde_json's fast numeric reader is not necessarily exact for a long
// decimal fraction. Use Rust's round-tripping decimal for the carry. Keep
// older numeric saves readable. Integer prices and balances stay integers.
mod fraction {
    use serde::{Deserialize, Deserializer, Serializer};
    pub(super) fn serialize<S: Serializer>(value: &f64, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(value)
    }
    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Saved {
            Decimal(String),
            Legacy(f64),
        }
        match Saved::deserialize(d)? {
            Saved::Decimal(v) => v.parse().map_err(serde::de::Error::custom),
            Saved::Legacy(v) => Ok(v),
        }
    }
    #[cfg(test)]
    #[test]
    fn carries_keep_their_last_bit_between_processes() {
        #[derive(serde::Serialize, serde::Deserialize)]
        struct Check(#[serde(with = "super::fraction")] f64);
        let before = 0.9851851851870697_f64;
        let bytes = serde_json::to_vec(&Check(before)).unwrap();
        let after: Check = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(before.to_bits(), after.0.to_bits());
        let old: Check = serde_json::from_str("0.125").unwrap();
        assert_eq!(old.0, 0.125);
    }
}

impl HouseholdState {
    fn new(c: &Citizen, wage: u32, basket: u32) -> Self {
        Self {
            id: c.id,
            walker: c.walker_id,
            household: c.profile.household_id,
            home: c.home_place,
            work: c.work_place,
            wage_cents_per_hour: wage,
            basket_cents: basket,
            pantry: 0,
            carrying: false,
            earned_cents: 0,
            purchases: 0,
            deliveries: 0,
            consumed: 0,
            satiety_s: 0.,
            remainder: 0.,
            wage_tick: None,
            settled: None,
        }
    }

    fn matches(self, c: &Citizen) -> bool {
        self.id == c.id
            && self.walker == c.walker_id
            && self.household == c.profile.household_id
            && self.home == c.home_place
            && self.work == c.work_place
    }

    fn validate(self, life: &LifeSim, c: &Citizen) -> Result<()> {
        ensure!(
            self.matches(c)
                && self.id < PLAYER_ACTOR_ID
                && self.walker != ID_NONE
                && c.profile.age_group == AgeGroup::Adult
                && life
                    .places
                    .get(self.home)
                    .is_some_and(|p| p.kind == PlaceKind::Home)
                && life
                    .places
                    .get(self.work)
                    .is_some_and(|p| p.kind == PlaceKind::Workplace),
            "invalid household resident"
        );
        ensure!(
            self.wage_cents_per_hour > 0
                && self.basket_cents > 0
                && (0. ..1.).contains(&self.remainder)
                && (0. ..=SATIETY_S).contains(&self.satiety_s)
                && !self.carrying
                && self.purchases == self.deliveries
                && self
                    .deliveries
                    .checked_mul(SERVINGS)
                    .is_some_and(|total| { self.pantry.checked_add(self.consumed) == Some(total) }),
            "invalid or unsettled household stock"
        );
        self.validate_settled(life, c)?;
        ensure!(
            self.wage_tick
                .is_none_or(|tick| { tick.time_s.is_finite() && (0. ..24.).contains(&tick.hour) }),
            "invalid household wage timestamp"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct HouseholdEvent {
    pub id: u32,
    pub s: f64,
    pub kind: &'static str,
    pub place: u32,
    pub amount_cents: i64,
    pub balance_cents: u32,
    pub pantry: u32,
    /// Native carton snapshot in world metres. A serving records the count
    /// before the debit, even when this was the last portion of the carton.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pack: Option<MarketPack>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub food_object: Option<u64>,
}

#[derive(Clone, Copy)]
struct Resident {
    state: HouseholdState,
    index: usize,
    last: Option<f64>,
    last_sale: Option<f64>,
    shift: Option<usize>,
    serving: Option<(u32, u32)>,
}

impl Resident {
    fn new(index: usize, state: HouseholdState) -> Self {
        Self {
            state,
            index,
            last: None,
            last_sale: None,
            shift: None,
            serving: None,
        }
    }

    fn lookup(&self, life: &LifeSim) -> Option<usize> {
        if life
            .citizens
            .get(self.index)
            .is_some_and(|c| self.state.matches(c))
        {
            Some(self.index)
        } else {
            life.citizens.iter().position(|c| self.state.matches(c))
        }
    }
}

#[derive(Default)]
pub(super) struct Households {
    residents: Vec<Resident>,
    events: VecDeque<HouseholdEvent>,
}

impl Households {
    fn find(&self, id: u32) -> Option<usize> {
        self.residents.iter().position(|r| r.state.id == id)
    }
}

/// Require the actual station, including a completed path and a live claim.
pub(super) fn station(
    life: &LifeSim,
    c: &Citizen,
    place: u32,
    room: VenueKind,
    kind: SmartSlotKind,
) -> Option<(u32, u32)> {
    let CitizenLeg::InVenue {
        venue_id,
        place_id,
        slot_id: Some(slot),
        nav_path,
        nav_idx,
        ..
    } = &c.leg
    else {
        return None;
    };
    let v = life.venues.get(*venue_id)?;
    let s = v.slots.get(*slot as usize)?;
    if !c.materialized
        || *place_id != place
        || !life.property_station(c, place, *venue_id, *slot)
        || v.kind != room
        || life.places.get(place)?.building_id != v.building_id
        || *nav_idx < nav_path.len()
        || s.id != *slot
        || s.kind != kind
        || s.occupant != c.id
        || !c.y.is_finite()
        || !(c.speed.abs() <= 0.08)
        || !((c.pos[0] - s.pos[0]).hypot(c.pos[1] - s.pos[2]) <= 0.08)
        || life.is_boarding(c.id)
        || life.resident_interrupted(c.id)
        || life
            .interactions
            .get(crate::interaction::fixture(*venue_id, *slot))
            .is_some_and(|claim| claim.suspended || claim.occupant != Some(c.id))
    {
        return None;
    }
    Some((*venue_id, *slot))
}

/// A café worker moves between work marks while retaining the till. A market
/// cashier stands at the register itself. Both need a live lane assignment.
fn staff_station(life: &LifeSim, c: &Citizen, block: &ScheduleBlock, hour: f64) -> Option<()> {
    let place = life.places.get(block.place_id)?;
    if place.kind != block.place_kind || !place.is_open(hour) {
        return None;
    }
    let CitizenLeg::InVenue {
        stage,
        checkout_lane,
        ..
    } = &c.leg
    else {
        return None;
    };
    let (room, kind) = match (block.place_kind, stage) {
        (PlaceKind::Cafe, VenueStage::CafeWork) => (VenueKind::Cafe, SmartSlotKind::CafeCounter),
        (PlaceKind::Supermarket, VenueStage::CashierDuty) => (
            VenueKind::Supermarket,
            SmartSlotKind::CheckoutRegisterCashier,
        ),
        _ => return None,
    };
    let (venue, slot) = station(life, c, place.id, room, kind)?;
    let v = life.venues.get(venue)?;
    let mark = v.slots.get(slot as usize)?;
    if !((mark.pos[1] - c.y).abs() <= 0.08) {
        return None;
    }
    let owns_lane = |lane: &crate::venues::CheckoutLane| {
        lane.cashier_id == c.id
            && v.slots
                .get(lane.cashier_slot as usize)
                .is_some_and(|register| {
                    register.kind == SmartSlotKind::CheckoutRegisterCashier
                        && register.occupant == c.id
                })
    };
    if room == VenueKind::Supermarket {
        let lane = v.checkout_lanes.get((*checkout_lane)? as usize)?;
        return (lane.cashier_slot == slot && owns_lane(lane)).then_some(());
    }
    let counter = v.counter.as_ref()?;
    let decision = life.cafe_decision(c.id)?;
    (life.fitted_cafe(place.id)?.id == venue
        && v.cafe.as_ref()?.open_at(hour)
        && counter.day == crate::cafe::Day::Open
        && counter.barista == c.id
        && mark.group == counter.work as u16
        && life.cafe_active(c.id)
        && decision.staff
        && !decision.interrupted
        && decision.intent == crate::cafe::CafeIntent::Work
        && decision.venue == venue
        && decision.slot == Some(slot)
        && life
            .citizens
            .get(decision.actor_index)
            .is_some_and(|actor| actor.id == c.id)
        && v.checkout_lanes.iter().any(owns_lane))
    .then_some(())
}

/// Return the workplace actually earning this tick. A staff shift can be at
/// a different address from the resident's assigned office.
fn on_duty(life: &LifeSim, c: &Citizen, hour: f64) -> Option<u32> {
    let b = c.schedule.get(c.active_block)?;
    if !life.daily_resident(c.id)
        || c.active_block != active_schedule_block(&c.schedule, hour)
        || !(b.start_hour <= hour.rem_euclid(24.))
        || b.is_dog_walk
    {
        return None;
    }
    if b.is_cashier_shift {
        staff_station(life, c, b, hour)?;
    } else {
        if b.place_id != c.work_place
            || b.place_kind != PlaceKind::Workplace
            || !matches!(
                c.leg,
                CitizenLeg::InVenue {
                    stage: VenueStage::LeisureSeat,
                    ..
                }
            )
        {
            return None;
        }
        station(
            life,
            c,
            c.work_place,
            VenueKind::Office,
            SmartSlotKind::OfficeDesk,
        )?;
    }
    Some(b.place_id)
}

pub(super) fn at_home(life: &LifeSim, c: &Citizen) -> bool {
    matches!(
        c.leg,
        CitizenLeg::InVenue {
            stage: VenueStage::HomeRest,
            ..
        }
    ) && station(
        life,
        c,
        c.home_place,
        VenueKind::House,
        SmartSlotKind::HomeBed,
    )
    .is_some()
}

impl LifeSim {
    /// Configure the price of one two-serving basket and the hourly wage.
    /// Restore first, then register the same cohort and rates.
    pub fn set_households(
        &mut self,
        ids: &[u32],
        wage_cents_per_hour: u32,
        basket_cents: u32,
    ) -> Result<()> {
        ensure!(
            !ids.is_empty() && ids.len() <= LIMIT,
            "invalid household cohort size"
        );
        ensure!(
            self.households
                .residents
                .iter()
                .all(|r| ids.contains(&r.state.id)),
            "cannot discard household records"
        );
        let mut roster = Vec::with_capacity(ids.len());
        for &id in ids {
            let mut matches = self.citizens.iter().enumerate().filter(|(_, c)| c.id == id);
            let (index, c) = matches.next().context("missing household resident")?;
            ensure!(
                matches.next().is_none()
                    && self.daily_resident(id)
                    && !roster
                        .iter()
                        .any(|r: &Resident| r.state.id == id || r.state.walker == c.walker_id),
                "duplicate or unenrolled household resident"
            );
            let initial = HouseholdState::new(c, wage_cents_per_hour, basket_cents);
            initial.validate(self, c)?;
            if let Some(existing) = self.households.find(id) {
                let r = &self.households.residents[existing];
                ensure!(
                    r.state.matches(c)
                        && r.state.wage_cents_per_hour == wage_cents_per_hour
                        && r.state.basket_cents == basket_cents,
                    "household terms changed"
                );
                roster.push(Resident { index, ..*r });
            } else {
                roster.push(Resident::new(index, initial));
            }
        }
        self.households.residents = roster;
        Ok(())
    }

    pub(crate) fn mark_full_meal(&mut self, index: usize) {
        if let Some(c) = self.citizens.get(index)
            && let Some(i) = self.households.find(c.id)
            && self.households.residents[i].state.matches(c)
        {
            self.households.residents[i].state.satiety_s = SATIETY_S;
        }
    }

    pub(super) fn household_count(&self) -> usize {
        self.households.residents.len()
    }
    pub(super) fn household_index(&self, n: usize) -> Option<usize> {
        self.households.residents.get(n)?.lookup(self)
    }
    pub fn household(&self, id: u32) -> Option<HouseholdState> {
        let r = &self.households.residents[self.households.find(id)?];
        r.lookup(self).map(|_| r.state)
    }

    /// Only retain an existing bag for the resident who paid. A basket,
    /// a returning cart or a receipt alone cannot supply a held prop.
    pub(super) fn carrying_groceries(&self, c: &Citizen) -> bool {
        c.held_prop == HeldPropKind::GroceryBag
            && self.households.find(c.id).is_some_and(|i| {
                let state = self.households.residents[i].state;
                state.carrying && state.matches(c)
            })
    }

    /// Skip only a personal grocery run that could not be paid for or
    /// delivered. Staff, ordinary shopping and other errands are independent.
    pub(super) fn basket_blocker(&self, c: &Citizen, block: ScheduleBlock) -> Option<&'static str> {
        if !self.carts.take_home_enabled() || block.is_cashier_shift || block.is_dog_walk
            || !matches!(block.place_kind, PlaceKind::Supermarket | PlaceKind::Convenience)
        {
            return None;
        }
        let basket = self.household(c.id)?;
        if basket.carrying {
            return Some("delivery_in_progress");
        }
        if let Some(reason) = self.home_storage_blocker(c) {
            return Some(reason);
        }
        (self.resident_balance_cents(c.id)? < basket.basket_cents).then_some("basket_unaffordable")
    }

    pub(super) fn record_skipped_basket(
        &mut self, id: CitizenId, time: f64, place: PlaceId, reason: &'static str,
    ) {
        if let Some(i) = self.households.find(id) {
            self.log_household(i, time, reason, place, 0, false, None);
        }
    }

    pub fn household_events(&self) -> impl Iterator<Item = &HouseholdEvent> {
        self.households.events.iter()
    }

    fn log_household(
        &mut self,
        i: usize,
        s: f64,
        kind: &'static str,
        place: u32,
        amount_cents: i64,
        extend: bool,
        receipt: Option<(MarketPack, Option<u64>)>,
    ) {
        let state = self.households.residents[i].state;
        let Some(balance_cents) = self.resident_balance_cents(state.id) else {
            return;
        };
        let log = &mut self.households.events;
        if extend
            && let Some(event) = log.iter_mut().rev().find(|e| e.id == state.id)
            && event.kind == kind
            && event.place == place
        {
            event.s = s;
            event.amount_cents += amount_cents;
            event.balance_cents = balance_cents;
            return;
        }
        if log.len() == LOG_LIMIT {
            log.pop_front();
        }
        log.push_back(HouseholdEvent {
            id: state.id,
            s,
            kind,
            place,
            amount_cents,
            balance_cents,
            pantry: state.pantry,
            pack: receipt.map(|(pack, _)| pack),
            food_object: receipt.and_then(|(_, object)| object),
        });
    }

    pub(super) fn step_households(&mut self, hour: f64, time: f64, dt: f64) {
        if !hour.is_finite() || !time.is_finite() || !dt.is_finite() || dt <= 0. {
            return;
        }
        let tick = WageTick {
            time_s: time,
            hour: hour.rem_euclid(24.),
        };
        for i in 0..self.households.residents.len() {
            let r = &self.households.residents[i];
            let Some(index) = r.lookup(self) else {
                continue;
            };
            if r.last.is_some_and(|last| time <= last) {
                continue;
            }
            // Only the first step after loading can repeat the checkpoint.
            // A new process may restart at a smaller local time, including
            // midnight. Never use the prior clock as a lower bound there.
            if r.last.is_none() && r.state.wage_tick == Some(tick) {
                self.households.residents[i].last = Some(time);
                continue;
            }
            let gap = r.last.map_or(dt, |last| time - last);
            // Preserve telescoping clock differences across fixed-rate ticks.
            // A clock jump cannot pay for unobserved work.
            let elapsed = if gap <= dt + 1e-8 { gap } else { dt };
            let carrying = r.state.carrying;
            self.leave_storage(index);
            let c = &self.citizens[index];
            let work = on_duty(self, c, hour);
            let shift = work.map(|_| c.active_block);
            let id = c.id;
            let direct = carrying && self.carrying_carton(c);
            let storage = if direct
                && matches!(
                    c.leg,
                    CitizenLeg::InVenue {
                        stage: VenueStage::HomeRest,
                        ..
                    }
                ) {
                station(
                    self,
                    c,
                    c.home_place,
                    VenueKind::House,
                    SmartSlotKind::ShelfBrowseSlot,
                )
            } else {
                None
            };
            let bag = carrying
                && !self.carts.take_home_enabled()
                && c.held_prop == HeldPropKind::GroceryBag
                && at_home(self, c);
            let seated = matches!(
                c.leg,
                CitizenLeg::InVenue {
                    stage: VenueStage::CafeSeated,
                    ..
                }
            );
            let deliver = bag
                || storage.is_some_and(|(venue, slot)| {
                    self.set_down_carton(index, venue, slot, elapsed, SERVINGS)
                });
            let r = &mut self.households.residents[i];
            r.index = index;
            r.last = Some(time);
            r.state.wage_tick = None;
            r.state.satiety_s = (r.state.satiety_s - gap).max(0.);
            if !seated {
                r.serving = None;
            }
            if deliver {
                r.state.carrying = false;
                r.state.deliveries += 1;
                r.state.pantry += SERVINGS;
                self.carts.deliver_pack(id);
                self.citizens[index].held_prop = HeldPropKind::None;
                let home = r.state.home;
                let receipt = storage
                    .and_then(|(venue, _)| self.stored_carton(venue, [0.; 2]))
                    .map(|pack| (pack, None));
                self.log_household(i, time, "delivery", home, 0, false, receipt);
            }
            let r = &mut self.households.residents[i];
            let extend = shift.is_some() && shift == r.shift;
            r.shift = shift;
            let Some(work) = work else {
                continue;
            };
            let due = r.state.remainder + elapsed * f64::from(r.state.wage_cents_per_hour) / 3600.;
            let cents = (due + 1e-9).floor();
            if cents > f64::from(u32::MAX) {
                continue;
            }
            let cents = cents as u32;
            if cents > 0 {
                let Some(total) = r.state.earned_cents.checked_add(u64::from(cents)) else {
                    continue;
                };
                // An active café visit locks ordinary transactions, including
                // the worker's wallet. Only a certified CafeWork shift can
                // credit that live account without opening a second wallet.
                let paid = if matches!(
                    self.citizens[index].leg,
                    CitizenLeg::InVenue {
                        stage: VenueStage::CafeWork,
                        ..
                    }
                ) {
                    self.resident_balance_cents(id)
                        .and_then(|balance| balance.checked_add(cents))
                        .is_some_and(|balance| self.set_cafe_balance(id, balance))
                } else {
                    self.transact_resident(index, i64::from(cents))
                };
                if !paid {
                    continue;
                }
                let r = &mut self.households.residents[i];
                r.state.earned_cents = total;
                r.state.remainder = (due - f64::from(cents)).max(0.);
                r.state.wage_tick = Some(tick);
                self.log_household(i, time, "wage", work, i64::from(cents), extend, None);
            } else {
                r.state.remainder = due;
                r.state.wage_tick = Some(tick);
            }
        }
    }

    /// Only called for a completed scan, before the shopper exits the till.
    /// The venue releases the register to the next shopper before this hook.
    pub(super) fn household_checkout(
        &mut self,
        venue_id: u32,
        lane: u16,
        shopper_id: u32,
        time: f64,
    ) -> bool {
        // The ordinary scan timer is not proof of an item, instrument or
        // authorized debit at a surveyed checkout.
        if self.venues.get(venue_id).is_some_and(|v|v.market_floor.is_some()) { return false; }
        let Some(i) = self.households.find(shopper_id) else {
            return !self.carts.take_home_enabled();
        };
        let r = &self.households.residents[i];
        let Some(index) = r.lookup(self) else {
            return false;
        };
        let c = &self.citizens[index];
        let CitizenLeg::InVenue {
            venue_id: room,
            place_id,
            stage: VenueStage::CheckoutRegister,
            slot_id: Some(slot),
            checkout_lane: Some(line),
            nav_path,
            nav_idx,
            ..
        } = &c.leg
        else {
            return false;
        };
        let Some(v) = self.venues.get(venue_id) else {
            return false;
        };
        let Some(register) = v.slots.get(*slot as usize) else {
            return false;
        };
        if !time.is_finite()
            || r.last_sale.is_some_and(|last| time <= last)
            || !c.materialized
            || !c.y.is_finite()
            || !(c.speed.abs() <= 0.05)
            || *room != venue_id
            || *line != lane
            || *nav_idx < nav_path.len()
            || v.kind != VenueKind::Supermarket
            || v.counter.is_some()
            || !v.checkout_lanes.get(lane as usize).is_some_and(|l| {
                l.lane_index == lane && l.shopper_slot == *slot && l.active_shopper_id != shopper_id
            })
            || !self
                .places
                .get(*place_id)
                .is_some_and(|p| p.kind == PlaceKind::Supermarket && p.building_id == v.building_id)
            || !((c.pos[0] - register.pos[0]).hypot(c.pos[1] - register.pos[2]) <= 0.22)
        {
            return false;
        }
        let place = *place_id;
        let price = i64::from(r.state.basket_cents);
        let can_buy = !r.state.carrying
            && r.state.purchases < u32::MAX / SERVINGS
            && self.can_sell_carton(c, venue_id);
        self.households.residents[i].last_sale = Some(time);
        if !can_buy || !self.transact_resident(index, -price) {
            self.log_household(i, time, "declined", place, 0, false, None);
            return false;
        }
        let state = &mut self.households.residents[i].state;
        state.carrying = true;
        state.purchases += 1;
        self.carts.bind_sale(shopper_id, state.purchases);
        // Settlement runs after checkout. The item is still on the flap
        // here, but its newly assigned purchase key proves the debit.
        let receipt = self.market_pack(&self.citizens[index], [0.; 2])
            .filter(|pack| pack.purchase.is_some())
            .map(|pack| (pack, None));
        self.log_household(i, time, "purchase", place, -price, false, receipt);
        true
    }

    #[cfg(test)]
    pub(crate) fn consume_home_serving(&mut self, index: usize, time: f64) -> bool {
        self.consume_serving(index, time, None)
    }

    /// Called once when the table has secured this exact food object.
    pub(crate) fn consume_home_food(&mut self, index: usize, time: f64, object: u64) -> bool {
        self.consume_serving(index, time, Some(object))
    }

    fn consume_serving(&mut self, index: usize, time: f64, food: Option<u64>) -> bool {
        let Some(c) = self.citizens.get(index) else {
            return false;
        };
        let Some(i) = self.households.find(c.id) else {
            return false;
        };
        let r = &self.households.residents[i];
        if !time.is_finite()
            || !r.state.matches(c)
            || r.state.pantry == 0
            || !matches!(
                c.leg,
                CitizenLeg::InVenue {
                    stage: VenueStage::CafeSeated,
                    ..
                }
            )
        {
            return false;
        }
        let Some(seat) = station(
            self,
            c,
            c.home_place,
            VenueKind::House,
            SmartSlotKind::CafeSeat,
        ) else {
            return false;
        };
        if !self.prepared_serving(c, seat.0, seat.1) || r.serving == Some(seat) {
            return false;
        }
        if let Some(object) = food
            && (!self.kitchen_food_contact(c.id, seat.0, object).is_some_and(|(_, held)| held)
                || (self.kitchen_uses_carry(seat.0, seat.1)
                    && self.kitchen_delivery(c, seat.0, seat.1) != Some(object)))
        {
            return false;
        }
        let receipt = self.serving_carton(c, seat.0, r.state.pantry)
            .map(|pack| (pack, food));
        let home = c.home_place;
        let r = &mut self.households.residents[i];
        r.serving = Some(seat);
        r.state.pantry -= 1;
        r.state.consumed += 1;
        self.carts.consume_stored_carton(seat.0, r.state.pantry);
        self.log_household(i, time, "serving", home, 0, false, receipt);
        true
    }

    pub(crate) fn saved_household(&self, id: u32) -> Result<Option<HouseholdState>> {
        let Some(i) = self.households.find(id) else {
            return Ok(None);
        };
        let r = &self.households.residents[i];
        let index = r.lookup(self).context("household resident changed")?;
        r.state.validate(self, &self.citizens[index])?;
        Ok(Some(r.state))
    }

    pub(crate) fn check_household(&self, id: u32, saved: Option<HouseholdState>) -> Result<()> {
        if let Some(state) = saved {
            let c = self
                .citizens
                .iter()
                .find(|c| c.id == id)
                .context("missing household resident")?;
            state.validate(self, c)?;
            ensure!(
                self.households.find(id).is_some() || self.households.residents.len() < LIMIT,
                "too many household residents"
            );
        }
        let current = self.saved_household(id)?;
        ensure!(
            current.is_none() || current == saved,
            "different household history"
        );
        Ok(())
    }

    pub(crate) fn restore_household(&mut self, index: usize, saved: HouseholdState) {
        if self.households.find(saved.id).is_none() {
            self.households.residents.push(Resident::new(index, saved));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::venues::house_layout;

    fn town() -> (LifeSim, u32) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let c = &mut life.citizens[0];
        let id = c.id;
        c.work_place = 41;
        c.profile.age_group = AgeGroup::Adult;
        c.materialized = true;
        c.speed = 0.;
        c.y = 0.;
        c.schedule = vec![ScheduleBlock {
            start_hour: 8.,
            place_kind: PlaceKind::Workplace,
            place_id: 41,
            is_cashier_shift: false,
            is_dog_walk: false,
        }];
        c.active_block = 0;
        life.set_daily_residents(&[id]).unwrap();
        life.set_households(&[id], 1800, 500).unwrap();
        assert!(life.set_cafe_balance(id, 1000));
        (life, id)
    }

    fn occupy(
        life: &mut LifeSim,
        place: u32,
        kind: VenueKind,
        slot_kind: SmartSlotKind,
        stage: VenueStage,
    ) {
        let p = life.places.get(place).unwrap();
        let mut layout = house_layout(&p.building_id, "test", p.door.pos, p.door.normal, 0.);
        layout.kind = kind;
        layout.slots.retain(|s| s.kind == SmartSlotKind::HomeBed);
        layout.slots[0].kind = slot_kind;
        let venue_id = life.venues.register(layout);
        let c = &mut life.citizens[0];
        let v = life.venues.get_mut(venue_id).unwrap();
        v.slots[0].occupant = c.id;
        let [x, y, z] = v.slots[0].pos;
        c.pos = [x, z];
        c.y = y;
        c.leg = CitizenLeg::InVenue {
            venue_id,
            place_id: place,
            stage,
            nav_path: vec![],
            nav_idx: 0,
            slot_id: Some(0),
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
    }

    #[test]
    fn paid_only_for_observed_desk_time_at_both_rates() {
        for hz in [30, 60] {
            let (mut life, id) = town();
            occupy(
                &mut life,
                41,
                VenueKind::Office,
                SmartSlotKind::OfficeDesk,
                VenueStage::LeisureSeat,
            );
            let dt = 1. / f64::from(hz);
            for tick in 1..=hz * 12 {
                let now = f64::from(tick) * dt;
                life.step_households(9., now, dt);
                life.step_households(9., now, dt);
            }
            assert_eq!(life.resident_balance_cents(id), Some(1006));
            assert_eq!(life.household(id).unwrap().earned_cents, 6);
            assert_eq!(life.household_events().count(), 1);
            life.citizens[0].materialized = false;
            life.step_households(9., 30., 2.);
            life.citizens[0].materialized = true;
            life.citizens[0].pos[0] += 0.2;
            life.step_households(9., 31., 1.);
            life.citizens[0].pos[0] -= 0.2;
            life.step_households(9., 300., 1.);
            assert_eq!(life.resident_balance_cents(id), Some(1006));
            let saved = life.saved_household(id).unwrap().unwrap();
            assert!((saved.remainder - 0.5).abs() < 1e-8);
            life.citizens[0].walker_id += 1;
            assert!(life.saved_household(id).is_err());
            life.step_households(9., 301., 1.);
            assert_eq!(life.resident_balance_cents(id), Some(1006));
        }
    }

    #[test]
    fn restored_work_does_not_pay_the_checkpoint_tick_twice() {
        let desk = |life: &mut LifeSim| {
            life.citizens[0].schedule[0].start_hour = 0.;
            occupy(
                life,
                41,
                VenueKind::Office,
                SmartSlotKind::OfficeDesk,
                VenueStage::LeisureSeat,
            );
        };
        for dt in [2., 1. / 60.] {
            let (mut original, id) = town();
            desk(&mut original);
            let time = 86_400. - dt;
            let hour = time / 3600.;
            original.step_households(hour, time, dt);
            let saved = original.saved_household(id).unwrap().unwrap();
            let bytes = serde_json::to_vec(&saved).unwrap();
            let restored: HouseholdState = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(restored, saved);
            let balance = original.resident_balance_cents(id).unwrap();
            let resume = || {
                let (mut fresh, _) = town();
                fresh.households = Households::default();
                fresh.check_household(id, Some(restored)).unwrap();
                fresh.restore_household(0, restored);
                assert!(fresh.set_cafe_balance(id, balance));
                desk(&mut fresh);
                fresh
            };

            let mut repeated = resume();
            repeated.step_households(hour, time, dt);
            repeated.step_households(hour, time, dt);
            assert_eq!(repeated.household(id), Some(saved));
            assert_eq!(repeated.resident_balance_cents(id), Some(balance));
            assert_eq!(repeated.household_events().count(), 0);
            repeated.step_households(0., 86_400., dt);
            original.step_households(0., 86_400., dt);
            assert_eq!(repeated.household(id), original.household(id));
            assert_eq!(
                repeated.resident_balance_cents(id),
                original.resident_balance_cents(id)
            );

            // No replay of the checkpoint. The next real tick earns its full
            // share, even if a new process begins at local midnight.
            for now in [86_400., 0.] {
                let mut next = resume();
                next.step_households(0., now, dt);
                let state = next.household(id).unwrap();
                let earned = (state.earned_cents - saved.earned_cents) as f64 + state.remainder
                    - saved.remainder;
                assert!((earned - dt * 0.5).abs() < 1e-9);
                assert_eq!(
                    next.resident_balance_cents(id),
                    Some(balance + (dt * 0.5) as u32)
                );
            }
        }
        let (mut cold, id) = town();
        desk(&mut cold);
        cold.step_households(0., 0., 2.);
        assert_eq!(cold.resident_balance_cents(id), Some(1001));
    }

    #[test]
    fn register_wages_require_the_actual_cashier_lane_and_claim() {
        let (mut life, id) = town();
        let (venue, lane) = completed_scan(&mut life, id);
        let CitizenLeg::InVenue { place_id, .. } = life.citizens[0].leg else {
            panic!("expected market");
        };
        let shift = &mut life.citizens[0].schedule[0];
        shift.place_kind = PlaceKind::Supermarket;
        shift.place_id = place_id;
        shift.is_cashier_shift = true;
        // A customer at the other side of the till is not earning wages.
        life.step_households(9., 2., 2.);
        let v = life.venues.get_mut(venue).unwrap();
        let slot = v.assign_cashier(lane as usize, id).unwrap();
        let [x, y, z] = v.slots[slot as usize].pos;
        let c = &mut life.citizens[0];
        c.pos = [x, z];
        c.y = y;
        c.leg = CitizenLeg::InVenue {
            venue_id: venue,
            place_id,
            stage: VenueStage::CashierDuty,
            nav_path: vec![[x, y, z]],
            nav_idx: 0,
            slot_id: Some(slot),
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: Some(lane),
        };
        life.step_households(9., 4., 2.);
        let CitizenLeg::InVenue {
            ref mut nav_idx, ..
        } = life.citizens[0].leg
        else {
            unreachable!();
        };
        *nav_idx = 1;
        life.step_households(9., 6., 2.);
        life.step_households(9., 6., 2.);
        life.citizens[0].y += 1.;
        life.step_households(9., 8., 2.);
        life.citizens[0].y = y;
        life.venues.get_mut(venue).unwrap().checkout_lanes[lane as usize].cashier_id = ID_NONE;
        life.step_households(9., 10., 2.);
        assert_eq!(life.household(id).unwrap().earned_cents, 1);
        assert_eq!(life.resident_balance_cents(id), Some(1001));
        let event = life.household_events().next().unwrap();
        assert_eq!((event.place, event.s), (place_id, 6.));
    }

    #[test]
    fn cafe_wages_start_only_after_counter_arrival_and_stop_on_lost_authority() {
        let (net, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        let id = c.id;
        c.work_place = 41;
        c.profile.age_group = AgeGroup::Adult;
        c.profile.is_unhoused = false;
        c.materialized = true;
        c.speed = 0.;
        c.held_prop = HeldPropKind::None;
        c.active_block = 0;
        c.schedule = vec![ScheduleBlock {
            start_hour: 8.,
            place_id: 0,
            place_kind: PlaceKind::Cafe,
            is_cashier_shift: true,
            is_dog_walk: false,
        }];
        let [x, y, z] = life.venues.get(vid).unwrap().entrance_inside;
        c.pos = [x, z];
        c.y = y;
        c.leg = CitizenLeg::InVenue {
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
        life.enable_cafe_life = true;
        assert!(life.require_scheduled_cafe_staff(0));
        life.sync_cafe_mode(0.);
        life.set_daily_residents(&[id]).unwrap();
        life.set_households(&[id], 1800, 500).unwrap();
        assert!(life.set_cafe_balance(id, 1000));
        life.tend_autonomous_cafes(&net, [x, z], 9., 0., 1. / 60.);
        life.arrive_at_cafe(0, vid);
        life.tend_autonomous_cafes(&net, [x, z], 9., 2., 1. / 60.);
        life.step_households(9., 2., 2.);
        let act = |life: &mut LifeSim| {
            let mut leg = life.citizens[0].leg.clone();
            let CitizenLeg::InVenue {
                stage,
                nav_path,
                nav_idx,
                slot_id,
                dwell_s,
                checkout_lane,
                ..
            } = &mut leg
            else {
                panic!("expected café");
            };
            life.decide_cafe_action(
                0,
                1. / 60.,
                vid,
                stage,
                nav_path,
                nav_idx,
                slot_id,
                dwell_s,
                checkout_lane,
            );
            assert_eq!(*stage, VenueStage::CafeWork);
            life.citizens[0].leg = leg;
        };
        act(&mut life);
        life.step_households(9., 4., 2.);
        let c = &mut life.citizens[0];
        let CitizenLeg::InVenue {
            nav_path,
            nav_idx,
            slot_id: Some(slot),
            ..
        } = &mut c.leg
        else {
            panic!("expected counter assignment");
        };
        let mark = &life.venues.get(vid).unwrap().slots[*slot as usize];
        let [x, y, z] = mark.pos;
        c.pos = [x, z];
        c.y = y;
        c.yaw = mark.heading;
        *nav_idx = nav_path.len();
        act(&mut life);
        life.interactions.sync_venue(life.venues.get(vid).unwrap());
        life.step_households(9., 6., 2.);
        life.step_households(9., 6., 2.);
        life.venues
            .get_mut(vid)
            .unwrap()
            .counter
            .as_mut()
            .unwrap()
            .barista = ID_NONE;
        life.step_households(9., 8., 2.);
        assert_eq!(life.household(id).unwrap().earned_cents, 1);
        assert_eq!(life.resident_balance_cents(id), Some(1001));
        let event = life.household_events().next().unwrap();
        assert_eq!((event.place, event.s), (0, 6.));
    }

    fn completed_scan(life: &mut LifeSim, id: u32) -> (u32, u16) {
        let layout = crate::venues::bay_market_layout(1., 0.);
        let mut places = life.places.all().to_vec();
        let mut market = places[0].clone();
        market.id = places.len() as u32;
        market.kind = PlaceKind::Supermarket;
        market.building_id = layout.building_id.clone();
        let place_id = market.id;
        places.push(market);
        life.places = Arc::new(PlaceIndex::from_places(places));
        let venue_id = life.venues.register(layout);
        let v = life.venues.get_mut(venue_id).unwrap();
        let (lane, slot) = v.join_checkout_queue(id, 2, 30.).unwrap();
        let [x, y, z] = v.slots[slot as usize].pos;
        let c = &mut life.citizens[0];
        c.pos = [x, z];
        c.y = y;
        c.leg = CitizenLeg::InVenue {
            venue_id,
            place_id,
            stage: VenueStage::CheckoutRegister,
            nav_path: vec![],
            nav_idx: 0,
            slot_id: Some(slot),
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: Some(lane),
        };
        let mut events = Vec::new();
        for dt in [1.1, 1.05] {
            v.step_with_checkout_arrival(dt, &[c.pos], &mut events, |_, _| Some(c.pos));
        }
        assert!(matches!(
            events.last(),
            Some(VenueEvent::ShopperCheckoutComplete { .. })
        ));
        (venue_id, lane)
    }

    #[test]
    fn only_a_paid_delivery_fills_the_pantry_and_survives_restore() {
        let (mut life, id) = town();
        let home = life.citizens[0].home_place;
        occupy(
            &mut life,
            home,
            VenueKind::House,
            SmartSlotKind::HomeBed,
            VenueStage::HomeRest,
        );
        life.citizens[0].held_prop = HeldPropKind::GroceryBag;
        life.step_households(18., 1., 1.);
        assert_eq!(life.household(id).unwrap().pantry, 0);
        let (venue, lane) = completed_scan(&mut life, id);
        assert!(life.household_checkout(venue, lane, id, 2.));
        assert!(!life.household_checkout(venue, lane, id, 2.));
        assert_eq!(life.resident_balance_cents(id), Some(500));
        assert!(life.saved_household(id).is_err());
        life.step_households(18., 3., 1.);
        assert_eq!(life.household(id).unwrap().pantry, 0);
        let room = life
            .venues
            .by_building(&life.places.get(home).unwrap().building_id)
            .unwrap();
        let [x, y, z] = life.venues.get(room).unwrap().slots[0].pos;
        let c = &mut life.citizens[0];
        c.pos = [x, z];
        c.y = y;
        c.held_prop = HeldPropKind::GroceryBag;
        c.leg = CitizenLeg::InVenue {
            venue_id: room,
            place_id: home,
            stage: VenueStage::HomeRest,
            nav_path: vec![],
            nav_idx: 0,
            slot_id: Some(0),
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        life.step_households(18., 4., 1.);
        life.step_households(18., 5., 1.);
        let saved = life.saved_household(id).unwrap().unwrap();
        assert_eq!((saved.pantry, saved.purchases, saved.deliveries), (2, 1, 1));
        let (mut fresh, _) = town();
        fresh.households = Households::default();
        let overflow = HouseholdState {
            purchases: u32::MAX,
            deliveries: u32::MAX,
            pantry: u32::MAX,
            consumed: 1,
            ..saved
        };
        assert!(fresh.check_household(id, Some(overflow)).is_err());
        assert!(
            fresh
                .check_household(id, Some(HouseholdState { pantry: 3, ..saved }))
                .is_err()
        );
        fresh.check_household(id, Some(saved)).unwrap();
        fresh.restore_household(0, saved);
        assert_eq!(fresh.household(id), Some(saved));
        assert!(
            fresh
                .check_household(id, Some(HouseholdState { pantry: 3, ..saved }))
                .is_err()
        );
        occupy(
            &mut fresh,
            home,
            VenueKind::House,
            SmartSlotKind::CafeSeat,
            VenueStage::CafeSeated,
        );
        assert!(fresh.consume_home_serving(0, 6.));
        assert!(!fresh.consume_home_serving(0, 7.));
        assert_eq!(fresh.household(id).unwrap().pantry, 1);
    }

    #[test]
    fn a_paid_bag_stays_through_the_home_approach_and_clears_on_delivery() {
        let (mut life, id) = town();
        let (net, _, _, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_cafe_life = true;
        let home = life.citizens[0].home_place;
        let place = life.places.get(home).unwrap();
        let door = place.door.pos;
        let mut layout = house_layout(&place.building_id, "Home", door, place.door.normal, 0.);
        layout.slots.retain(|s| s.kind == SmartSlotKind::HomeBed);
        let room = life.venues.register(layout);
        let (venue, lane) = completed_scan(&mut life, id);
        assert!(life.household_checkout(venue, lane, id, 1.));
        let c = &mut life.citizens[0];
        c.held_prop = HeldPropKind::GroceryBag;
        c.pos = door;
        life.finish_walk_leg(&net, 0, WalkPurpose::ToPlace(home));
        assert!(matches!(
            life.citizens[0].leg,
            CitizenLeg::InVenue {
                stage: VenueStage::HomeRest,
                slot_id: None,
                ..
            }
        ));
        assert_eq!(life.citizens[0].held_prop, HeldPropKind::GroceryBag);
        let fleet = Fleet::default();
        let mut reached = false;
        for tick in 1..=600 {
            let time = 1. + f64::from(tick) * 0.05;
            life.step_citizen(&net, &fleet, &[], &[], None, 0, time, 0.05);
            life.sync_interactions(0.05);
            let resident = &life.citizens[0];
            assert_eq!(resident.held_prop, HeldPropKind::GroceryBag);
            assert_eq!(life.household(id).unwrap().pantry, 0);
            reached = at_home(&life, resident);
            life.step_households(18., time, 0.05);
            if reached {
                break;
            }
        }
        assert!(reached);
        assert_eq!(life.venues.get(room).unwrap().slots[0].occupant, id);
        assert_eq!(life.citizens[0].held_prop, HeldPropKind::None);
        let account = life.saved_household(id).unwrap().unwrap();
        assert_eq!((account.deliveries, account.pantry), (1, 2));
        assert_eq!(life.resident_balance_cents(id), Some(500));
        // No lingering receipt can clear another object or duplicate stock.
        life.citizens[0].held_prop = HeldPropKind::Phone;
        life.step_households(18., 60., 0.05);
        assert_eq!(life.citizens[0].held_prop, HeldPropKind::Phone);
        assert_eq!(life.household(id).unwrap().pantry, 2);
    }

    #[test]
    fn a_receipt_does_not_overwrite_a_cart_or_deliver_a_different_prop() {
        let (mut life, id) = town();
        let (venue, lane) = completed_scan(&mut life, id);
        assert!(life.household_checkout(venue, lane, id, 1.));
        let home = life.citizens[0].home_place;
        occupy(
            &mut life,
            home,
            VenueKind::House,
            SmartSlotKind::HomeBed,
            VenueStage::HomeRest,
        );
        for (tick, prop) in [
            HeldPropKind::ShoppingCart,
            HeldPropKind::ShoppingBasket,
            HeldPropKind::None,
        ]
        .into_iter()
        .enumerate()
        {
            life.citizens[0].held_prop = prop;
            life.step_households(18., tick as f64 + 2., 1.);
            assert_eq!(life.citizens[0].held_prop, prop);
            assert_eq!(life.household(id).unwrap().pantry, 0);
        }
        assert!(life.saved_household(id).is_err());
    }

    #[test]
    fn insufficient_funds_cannot_create_a_purchase() {
        let (mut life, id) = town();
        life.set_cafe_balance(id, 499);
        let (venue, lane) = completed_scan(&mut life, id);
        assert!(!life.household_checkout(venue, lane, id, 1.));
        assert_eq!(life.resident_balance_cents(id), Some(499));
        let state = life.saved_household(id).unwrap().unwrap();
        assert_eq!(state.purchases, 0);
        assert_eq!(life.household_events().next().unwrap().kind, "declined");
    }
}
