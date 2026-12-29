//! Explicit seated food orders at an otherwise working coffee counter.
//! An order is a dated intention. It never claims a chair at a distance
//! and carries no money. Payment belongs to the occupied table and hand.
use super::*;
use crate::interaction::{MeasuredChair, Use, fixture};
use std::collections::BTreeMap;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct Order {
    index: usize,
    walker: u32,
    household: u32,
    place: PlaceId,
    venue: VenueId,
    date: i64,
    block: usize,
    plan: ScheduleBlock,
    cents: u32,
    started: f64,
    slot: Option<SlotId>,
    seat: Option<([f64; 3], f64, u16)>,
    measured: Option<MeasuredChair>,
    revision: Option<u64>,
    paid: bool,
    cancelled: bool,
    finished: bool,
}

#[derive(Default)]
pub(crate) struct Orders {
    menus: BTreeMap<VenueId, (u32, Vec<SlotId>, PlaceId)>,
    live: BTreeMap<CitizenId, Order>,
    purchased: BTreeMap<CitizenId, (i64, usize)>,
}

fn date((hour, time): (f64, f64)) -> i64 {
    ((time / 3600. - hour.rem_euclid(24.)) / 24.).round() as i64
}
impl Order {
    fn owner(&self, c: &Citizen) -> bool {
        self.walker == c.walker_id && self.household == c.profile.household_id
    }
    fn valid(&self, c: &Citizen, clock: (f64, f64)) -> bool {
        self.owner(c)
            && date(clock) == self.date
            && clock.1 >= self.started
            && c.active_block == self.block
            && c.schedule.get(self.block) == Some(&self.plan)
    }
}

impl Orders {
    /// Round-robin over pending customers only. A resident outside the
    /// measured block must not prevent later customers reaching the shop.
    pub(super) fn next_approach(&self, venue: VenueId, place: PlaceId, after: Option<CitizenId>)
        -> Option<(CitizenId,usize)>
    {
        use std::ops::Bound::{Excluded,Unbounded};
        let eligible = |(_,o): &(&CitizenId,&Order)| o.venue==venue && o.place==place
            && o.slot.is_none() && !o.paid && !o.cancelled && !o.finished;
        after.and_then(|id|self.live.range((Excluded(id),Unbounded)).find(eligible))
            .or_else(||self.live.iter().find(eligible)).map(|(&id,o)|(id,o.index))
    }
}

impl LifeSim {
    pub(crate) fn has_table_service(&self, venue: VenueId) -> bool {
        self.table_orders.menus.contains_key(&venue)
    }
    pub(crate) fn publish_tables(&mut self, venue: VenueId, seats: Vec<SlotId>, cents: u32) {
        if let Some(place) = self.staffed_tenant(venue) {
            self.table_orders.menus.insert(venue, (cents, seats, place));
        }
    }
    pub(crate) fn table_slot_listed(&self, venue: VenueId, slot: SlotId) -> bool {
        self.table_orders
            .menus
            .get(&venue)
            .is_some_and(|(_, seats, _)| seats.contains(&slot))
    }
    pub(crate) fn table_duty(&self, venue: VenueId, place: PlaceId) -> bool {
        self.enable_cafe_life
            && self.table_orders.menus.get(&venue).is_some_and(|menu| menu.2 == place)
            && self.dining_tenant(venue) == Some(place)
            && !self.lunch_closed(place)
            && self.fitted_cafe(place).is_some_and(|v| v.id == venue)
            && self.table_service_staffed(venue, self.service_clock.0)
    }
    pub(crate) fn food_guest(&self, cid: CitizenId) -> bool {
        self.table_orders.live.get(&cid).is_some_and(|o| {
            self.citizens
                .get(o.index)
                .is_some_and(|c| c.id == cid && o.owner(c))
        })
    }
    pub(crate) fn table_ordered(&self, cid: CitizenId, venue: VenueId) -> bool {
        self.table_orders
            .live
            .get(&cid)
            .is_some_and(|o| o.venue == venue)
            && self.food_guest(cid)
    }
    pub(crate) fn commit_table_order(
        &mut self,
        index: usize,
        place: PlaceId,
        day: i64,
        block: usize,
        price_cents: u32,
    ) -> bool {
        let Some(c) = self.citizens.get(index) else {
            return false;
        };
        let Some(plan) = c.schedule.get(block).copied() else {
            return false;
        };
        let Some(venue) = self.fitted_cafe(place).map(|v| v.id) else {
            return false;
        };
        let cid = c.id;
        if !(c.active_block == block || c.active_block.checked_add(1) == Some(block))
            || plan.is_cashier_shift
            || plan.is_dog_walk
            || !c.materialized
            || c.profile.age_group != AgeGroup::Adult
            || !self.daily_resident(cid)
            || self.cafe_active(cid)
            || self.food_guest(cid)
            || self.table_orders.purchased.get(&cid) == Some(&(day, block))
            || self
                .table_orders
                .menus
                .get(&venue)
                .is_none_or(|(p, seats, _)| {
                    *p != price_cents || !seats.iter().any(|&s| self.table_access(c, place, venue, s))
                })
            || day != date(self.service_clock)
            || price_cents == 0
            || !self.table_duty(venue, place)
            || !self.service_clock.1.is_finite()
            || !self
                .resident_balance_cents(cid)
                .is_some_and(|v| v >= price_cents)
            || !self
                .posted_meal(place)
                .is_some_and(|(p, n)| p == price_cents && n > 0)
        {
            return false;
        }
        self.table_orders.live.insert(
            cid,
            Order {
                index,
                walker: c.walker_id,
                household: c.profile.household_id,
                place,
                venue,
                date: day,
                block,
                plan,
                cents: price_cents,
                started: self.service_clock.1,
                slot: None,
                seat: None,
                measured: None,
                revision: None,
                paid: false,
                cancelled: false,
                finished: false,
            },
        );
        true
    }
    pub(crate) fn abandon_table_order(&mut self, index: usize) {
        if let Some(c) = self.citizens.get(index)
            && self
                .table_orders
                .live
                .get(&c.id)
                .is_some_and(|o| o.index == index && o.owner(c) && !o.paid && o.slot.is_none())
        {
            if let Some(order) = self.table_orders.live.remove(&c.id) {
                self.interactions.release_table_door(order.venue, c.id);
            }
        }
    }

    /// Keep the original serving mark bound to the chair. A venue refresh or
    /// another occupant can reuse the same slot number with a different seat.
    fn table_claim_intact(&self, order: &Order, id: CitizenId, slot: SlotId) -> bool {
        let Some(v) = self.venues.get(order.venue) else { return false };
        let Some(s) = v.slots.get(slot as usize) else { return false };
        let Some(c) = self.citizens.get(order.index) else { return false };
        order.slot == Some(slot)
            && c.id == id && order.owner(c)
            && order.revision == self.observed_property(order.place).map(|site| site.revision)
            && self.table_access(c, order.place, order.venue, slot)
            && order.seat == Some((s.pos, s.heading, s.group))
            && order.measured.is_none_or(|chair| v.measured_pan(slot).is_some_and(|(id, pan)| {
                id == chair && self.interactions.get(fixture(order.venue, slot))
                    .is_some_and(|contact| contact.point == pan)
            }))
            && self.table_orders.menus.get(&order.venue)
                .is_some_and(|(price, seats, place)| *price == order.cents
                    && *place == order.place && seats.contains(&slot))
            && s.id == slot
            && s.kind == SmartSlotKind::CafeSeat
            && s.occupant == id
            && crate::cafe_life::clear_of_service(v, s)
            && self.interactions.get(fixture(order.venue, slot)).is_some_and(|claim| {
                claim.venue == order.venue && claim.action == Use::Sit
                    && claim.id == fixture(order.venue, slot) && claim.owner.is_none()
                    && claim.reserved == Some(id) && claim.occupant == Some(id)
                    && !claim.suspended
            })
    }

    /// The caller owns the temporary movement leg. Never guess from a
    /// removed leg, and never release another visitor's replacement chair.
    pub(super) fn cancel_table_approach(
        &mut self, index: usize, venue: VenueId, place: PlaceId, slot: Option<SlotId>,
    ) -> bool {
        let c = &self.citizens[index];
        let id = c.id;
        let Some(order) = self.table_orders.live.get(&id).copied() else { return false };
        if order.venue != venue || order.index != index || !order.owner(c) || order.paid {
            return false;
        }
        if !order.cancelled && order.place == place && order.valid(c, self.service_clock)
            && c.materialized && self.daily_resident(id) && !self.cafe_active(id)
            && self.table_duty(venue, place)
            && self.resident_balance_cents(id).is_some_and(|cash| cash >= order.cents)
            && order.slot == slot
            && match slot {
                Some(s) => self.table_claim_intact(&order, id, s),
                None => self.table_orders.menus.get(&venue).is_some_and(|(_, seats, _)| {
                    seats.iter().any(|&s| self.table_access(c, place, venue, s))
                }),
            }
        {
            return false;
        }
        self.table_orders.live.get_mut(&id).unwrap().cancelled = true;
        if let Some(s) = order.slot {
            if let Some(v) = self.venues.get_mut(venue) {
                v.release_slot(s, id);
            }
            self.interactions.release(id, fixture(venue, s));
        }
        self.interactions.release_table_door(venue, id);
        self.return_from_table(index);
        true
    }
    pub(super) fn refresh_table_orders(&mut self) {
        if self.table_orders.live.is_empty() {
            return;
        }
        // Observe the committed chair and meal *between* steps. The movement
        // code temporarily takes the citizen's leg while moving or sitting.
        // At that point a live table_meal() lookup cannot see the diner.
        let mut live=std::mem::take(&mut self.table_orders.live);
        for (&cid,o) in &mut live {
            if o.slot.is_none() || o.cancelled || o.finished { continue; }
            if (!o.paid && !self.table_duty(o.venue,o.place))
                || o.slot.is_some_and(|slot| !self.table_claim_intact(o, cid, slot)) {
                // A lost seat is terminal even after payment. Re-streaming
                // the same slot number cannot revive a cancelled ticket.
                o.cancelled=true;
            }
            if let Some(cue)=self.table_meal(cid) {
                o.cancelled |= cue.unavailable || (o.paid && (!cue.paid || !cue.served));
                o.finished |= o.paid && cue.done && cue.served;
            } else if o.paid {
                o.cancelled=true;
            }
        }
        self.table_orders.live=live;
        self.table_orders.live.retain(|&cid, o| {
            let Some(c) = self.citizens.get(o.index) else {
                return false;
            };
            if c.id != cid || !o.owner(c) {
                return false;
            }
            // Even if work resumes during the meal, do not turn the
            // seated diner back into a cup customer while standing up.
            if matches!(&c.leg,CitizenLeg::InVenue{venue_id,place_id,..}
                if *venue_id==o.venue && *place_id==o.place)
            {
                return true;
            }
            !o.paid
                && o.slot.is_none()
                && o.valid(c, self.service_clock)
                && c.materialized
                && self.enable_cafe_life
        });
    }
    pub(super) fn finish_table_order(&mut self, id: CitizenId, venue: VenueId) {
        if self.table_ordered(id, venue) {
            self.table_orders.live.remove(&id);
            self.interactions.release_table_door(venue, id);
        }
    }

    fn pending_order(&self, index: usize, venue: VenueId, place: PlaceId) -> Option<Order> {
        let c = self.citizens.get(index)?;
        let ticket = *self.table_orders.live.get(&c.id)?;
        if ticket.index != index
            || !c.materialized
            || c.profile.age_group != AgeGroup::Adult
            || !self.daily_resident(c.id)
            || !self.service_clock.1.is_finite()
            || !ticket.valid(c, self.service_clock)
            || ticket.place != place
            || ticket.venue != venue
            || ticket.slot.is_some()
            || ticket.paid
            || ticket.cancelled
            || ticket.finished
            || self.table_orders.purchased.get(&c.id) == Some(&(ticket.date, ticket.block))
            || !self.table_duty(venue, place)
            || self.cafe_active(c.id)
            || self.resident_balance_cents(c.id)? < ticket.cents
            || !self.posted_meal(place).is_some_and(|(price, count)| price == ticket.cents && count > 0)
        {
            return None;
        }
        Some(ticket)
    }

    fn available_table(&self, c: &Citizen, order: Order, slot: SlotId) -> bool {
        self.table_slot_listed(order.venue, slot)
            && self.free_table_contact(c, order.place, order.venue, slot)
    }

    fn free_table_contact(&self, c: &Citizen, place: PlaceId, venue: VenueId, slot: SlotId) -> bool {
        let id = fixture(venue, slot);
        self.table_access(c, place, venue, slot)
            && self.interactions.get(id).is_none_or(|a| {
                a.id == id && a.action == Use::Sit && a.venue == venue
                    && a.occupant.is_none() && a.owner.is_none() && a.reserved.is_none()
                    && a.waiting.is_empty() && !a.suspended
            })
    }

    pub(super) fn walk_to_order(
        &mut self,
        index: usize,
        venue: VenueId,
        place: PlaceId,
    ) -> Option<(SlotId, Vec<[f64; 3]>)> {
        let ticket = self.pending_order(index, venue, place)?;
        let c = &self.citizens[index];
        let available = self.table_orders.menus.get(&venue)?.1
            .iter()
            .copied()
            .filter(|&s| self.available_table(c, ticket, s))
            .collect::<Vec<_>>();
        let revision = self.observed_property(place).map(|site| site.revision);
        let room = self.venues.get_mut(venue)?;
        let from = [c.pos[0], room.floor_y, c.pos[1]];
        let result = crate::cafe_life::walk_to_table(room, from, c.id, c.id as usize, &available)?;
        let chair = &room.slots[result.0 as usize];
        let order = self.table_orders.live.get_mut(&c.id)?;
        order.slot = Some(result.0);
        order.revision = revision;
        order.seat = Some((chair.pos, chair.heading, chair.group));
        Some(result)
    }

    /// A measured visitor already has a native order and is still walking
    /// to that address. No slot or object is reserved during the approach.
    pub(super) fn can_claim_table(
        &self, index: usize, place: PlaceId, chair: MeasuredChair,
    ) -> bool {
        self.pending_order(index, chair.venue, place).is_some()
            && self.table_slot_listed(chair.venue, chair.slot)
            && self.measured_chair_ready(index, place, chair)
    }

    /// Rest is a separate intent. It cannot convert a pending order or
    /// a drink visit into an uncharged chair claim.
    pub(in crate::life) fn can_claim_rest(
        &self, index: usize, place: PlaceId, chair: MeasuredChair,
    ) -> bool {
        let Some(c) = self.citizens.get(index) else { return false };
        let Some(room) = self.venues.get(chair.venue) else { return false };
        let hour = self.service_clock.0;
        self.enable_cafe_life && c.materialized && self.daily_resident(c.id)
            && c.profile.age_group == AgeGroup::Adult && self.property_actor(c).is_some()
            && hour.is_finite() && self.service_clock.1.is_finite()
            && crate::property::cafe_tenant(&self.places, &room.building_id) == Some(place)
            && self.places.get(place).is_some_and(|p| p.is_open(hour))
            && room.cafe.as_ref().is_some_and(|day| day.open_at(hour))
            && !self.table_orders.live.contains_key(&c.id)
            && !self.cafe_active(c.id) && !self.lunch_pickup_active(c.id)
            && !self.gathering_trip(c.id)
            && !c.schedule.get(active_schedule_block(&c.schedule, hour))
                .is_some_and(|b| b.place_id == place && b.is_cashier_shift)
            && room.counter.as_ref().is_none_or(|counter| {
                counter.day == crate::cafe::Day::Open && counter.barista != c.id
                    && counter.friend_of(c.id).is_none() && counter.at_till != Some(c.id)
                    && counter.making.as_ref().is_none_or(|cup| cup.guest != c.id)
                    && !counter.ordered.iter().chain(&counter.ready).any(|cup| cup.guest == c.id)
            })
            && self.measured_chair_ready(index, place, chair)
    }

    fn measured_chair_ready(&self, index: usize, place: PlaceId, chair: MeasuredChair) -> bool {
        let MeasuredChair { venue, slot, .. } = chair;
        let c = &self.citizens[index];
        if !matches!(c.leg, CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(id), goal, kerb_wait: None, crossing_leg: None, ..
        } if id == place && (self.fitted_entrance(place) == Some(goal)
            || self.places.get(place).is_some_and(|p| p.door.pos == goal)))
            || self.is_boarding(c.id) || self.resident_interrupted(c.id)
            || c.held_prop != HeldPropKind::None || c.last_social.state != SocialState::None
            || self.after_exit.contains_key(&c.id)
            || !self.free_table_contact(c, place, venue, slot)
        {
            return false;
        }
        let Some(site) = self.observed_property(place) else { return false };
        let Some(room) = self.venues.get(venue) else { return false };
        let Some(seat) = room.slots.get(slot as usize) else { return false };
        let Some((identity, pan)) = room.measured_pan(slot) else { return false };
        let Some((mark, _)) = room.chair_aisle(slot) else { return false };
        if site.venue != venue || identity != chair
            || !site.slots.iter().any(|s| s.slot == slot && s.pos == seat.pos
                && s.kind == SmartSlotKind::CafeSeat)
            || !seat.is_free() || !crate::cafe_life::clear_of_service(room, seat)
            || !room.full_chair_target(Some(slot), Some(&mark))
            || self.interactions.get(fixture(venue, slot)).is_none_or(|a| a.point != pan)
            || !self.interactions.seat_available_for_cup(venue, slot)
            || self.interactions.door_leaf(venue).is_some_and(|leaf| leaf.blocked)
        {
            return false;
        }
        let exit = room.find_path(seat.pos, room.entrance_outside);
        exit.first() == Some(&mark) && room.surveyed_exit(&exit)
    }

    /// Called only by the owning navigator at its confirmed, stationary
    /// arrival. The completed waypoint lets the ordinary chair controller
    /// turn and sit without adding a second approach or moving the feet.
    pub(super) fn claim_arrived_table(
        &mut self, index: usize, place: PlaceId, chair: MeasuredChair,
    ) -> bool {
        self.can_claim_table(index, place, chair) && self.claim_standing_chair(index, place, chair)
    }

    pub(in crate::life) fn claim_arrived_rest(
        &mut self, index: usize, place: PlaceId, chair: MeasuredChair,
    ) -> bool {
        self.can_claim_rest(index, place, chair) && self.claim_standing_chair(index, place, chair)
    }

    /// Both predicates above have checked the same live geometry. A rest
    /// claim has no ticket. Only a pre-existing order receives a service pin.
    fn claim_standing_chair(&mut self, index: usize, place: PlaceId, chair: MeasuredChair) -> bool {
        let MeasuredChair { venue, slot, .. } = chair;
        let c = &self.citizens[index];
        let room = self.venues.get(venue).unwrap();
        let (mark, _) = room.chair_aisle(slot).unwrap();
        let (_, pan) = room.measured_pan(slot).unwrap();
        let facing = (pan[0] - c.pos[0]).atan2(pan[2] - c.pos[1]);
        let delta = facing - c.yaw;
        if c.speed != 0. || !c.yaw.is_finite()
            || delta.sin().atan2(delta.cos()).abs() >= 0.025
            || ![c.pos[0], c.y, c.pos[1]].iter().zip(mark).all(|(&a, b)| (a-b).abs() <= 1e-7)
        {
            return false;
        }
        let id = c.id;
        let revision = self.observed_property(place).unwrap().revision;
        let room = self.venues.get_mut(venue).unwrap();
        let seat = &mut room.slots[slot as usize];
        seat.occupant = id;
        if let Some(order) = self.table_orders.live.get_mut(&id) {
            order.slot = Some(slot);
            order.seat = Some((seat.pos, seat.heading, seat.group));
            order.revision = Some(revision);
            order.measured = Some(chair);
        }
        self.interactions.sync_venue(room);
        self.interactions.release_table_door(venue, id);
        self.waiting_bank.remove(&id);
        self.walk_stuck_s.remove(&id);
        self.citizens[index].leg = CitizenLeg::InVenue {
            venue_id: venue, place_id: place, stage: VenueStage::LeisureSeat,
            nav_path: vec![mark], nav_idx: 1, slot_id: Some(slot), dwell_s: 0.,
            shelves_left: 0, checkout_lane: None,
        };
        true
    }

    pub(crate) fn may_serve_order(
        &self,
        index: usize,
        venue: VenueId,
        slot: SlotId,
        cents: u32,
    ) -> bool {
        let Some(c) = self.citizens.get(index) else {
            return false;
        };
        let Some(o) = self.table_orders.live.get(&c.id) else {
            return false;
        };
        o.index == index
            && o.venue == venue
            && o.valid(c, self.service_clock)
            && o.slot == Some(slot)
            && !o.cancelled
            && o.cents == cents
            && !o.paid
            && self.table_slot_listed(venue, slot)
            && self.table_duty(venue, o.place)
            && self.table_orders.purchased.get(&c.id) != Some(&(o.date, o.block))
            && matches!(c.leg,CitizenLeg::InVenue{venue_id,place_id,stage:VenueStage::CafeSeated,
                slot_id:Some(s),..} if venue_id==venue && place_id==o.place && s==slot)
            && self.table_claim_intact(o, c.id, slot)
    }
    pub(crate) fn pay_table_order(
        &mut self,
        index: usize,
        venue: VenueId,
        slot: SlotId,
        cents: u32,
    ) -> bool {
        if !self.may_serve_order(index, venue, slot, cents) || !self.buy_table_meal(index, cents) {
            return false;
        }
        let id = self.citizens[index].id;
        let o = self
            .table_orders
            .live
            .get_mut(&id)
            .expect("checked seated order");
        o.paid = true;
        self.table_orders.purchased.insert(id, (o.date, o.block));
        true
    }
}

// Keep the chosen return leg when a resident leaves a table early.
// At a normal lunch the ALM recess owner can still leave sooner.
impl LifeSim {
    pub(super) fn return_from_table(&mut self, index: usize) {
        let c = &self.citizens[index];
        if let Some(next) = c.schedule.get(c.active_block + 1)
            && let Some(p) = self.places.get(next.place_id)
        {
            self.after_exit
                .entry(c.id)
                .or_insert((p.id, p.kind, p.door.pos));
        }
    }
    pub(super) fn leave_table_now(&self, index: usize, venue: VenueId, dwell: f64) -> bool {
        let c = &self.citizens[index];
        let Some(o) = self.table_orders.live.get(&c.id) else {
            return true;
        };
        if !o.valid(c, self.service_clock) || !self.enable_cafe_life || o.cancelled {
            return true;
        }
        if !o.paid {
            return !self.table_duty(venue, o.place) || dwell>=10.;
        }
        // Never buy a replacement while the same ticket is still here.
        // Finish what is on the table before leaving a closing room.
        o.finished && !self.table_duty(venue,o.place)
    }
}
