//! A paid shift is identified by its actual venue and worker, never by
//! the resident's nominal office address or a visit to a café.
use super::*;
use crate::cafe::{CafeIntent, Day as CafeDay};

#[derive(Clone, Copy)]
pub(super) struct Shift {
    pub venue: VenueId,
    place: PlaceId,
    citizen: CitizenId,
    walker: u32,
    household: u32,
    age_s: f64,
}

impl Shift {
    pub(super) fn new(life: &LifeSim, c: &Citizen, place: PlaceId, hour: f64) -> Option<Self> {
        let venue = life.fitted_cafe(place)?.id;
        let shift = Self {
            venue,
            place,
            citizen: c.id,
            walker: c.walker_id,
            household: c.profile.household_id,
            age_s: life.cafe_decision(c.id)?.age_s,
        };
        shift.ready(life, c, hour).then_some(shift)
    }

    pub(super) fn assigned(self, life: &LifeSim, c: &Citizen) -> bool {
        let Some(v) = life.fitted_cafe(self.place) else {
            return false;
        };
        let Some(counter) = &v.counter else {
            return false;
        };
        let Some(d) = life.cafe_decision(c.id) else {
            return false;
        };
        c.id == self.citizen
            && c.walker_id == self.walker
            && c.profile.household_id == self.household
            && c.materialized
            && v.id == self.venue
            && counter.day == CafeDay::Open
            && counter.barista == c.id
            && life.cafe_active(c.id)
            && d.staff
            && !d.interrupted
            && d.intent == CafeIntent::Work
            && d.venue == v.id
            && d.age_s >= self.age_s
            && life
                .citizens
                .get(d.actor_index)
                .is_some_and(|actor| std::ptr::eq(actor, c))
            && matches!(c.leg, CitizenLeg::InVenue {
                venue_id, place_id, stage: VenueStage::CafeWork, ..
            } if venue_id == v.id && place_id == self.place)
            && v.checkout_lanes.iter().any(|lane| {
                lane.cashier_id == c.id
                    && v.slots.get(lane.cashier_slot as usize).is_some_and(|s| {
                        s.kind == SmartSlotKind::CheckoutRegisterCashier && s.occupant == c.id
                    })
            })
    }

    pub(super) fn ready(self, life: &LifeSim, c: &Citizen, hour: f64) -> bool {
        life.table_service_staffed(self.venue, hour) && self.released(life, c)
    }

    // At the actual handoff the clock is already in the next block.
    // Recheck the live claim and empty service state rather than asking
    // the employment clock to pretend it is still before the shift end.
    pub(super) fn released(self, life: &LifeSim, c: &Citizen) -> bool {
        if !self.assigned(life, c) || life.cafe_speaking(c.id) {
            return false;
        }
        let Some((venue, slot)) = household::station(
            life,
            c,
            self.place,
            VenueKind::Cafe,
            SmartSlotKind::CafeCounter,
        ) else {
            return false;
        };
        let Some(v) = life.venues.get(venue) else {
            return false;
        };
        let Some(counter) = &v.counter else {
            return false;
        };
        venue == self.venue
            && (v.floor_y - c.y).abs() <= 0.08
            && life
                .cafe_decision(c.id)
                .is_some_and(|d| d.slot == Some(slot))
            && v.slots[slot as usize].group == counter.work as u16
            && counter.attending()
            && counter.at_till.is_none()
            && counter.ordered.is_empty()
            && counter.making.is_none()
            && counter.ready.is_empty()
            && v.checkout_lanes
                .iter()
                .all(|lane| lane.active_shopper_id == ID_NONE)
    }
}
