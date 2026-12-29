use super::{Citizen, CitizenLeg, LifeSim, MeasuredChair, SeatSupport, Use, VenueStage, fixture};
use crate::output::ID_NONE;

impl LifeSim {
    /// Resolve the live claim, never a selected destination or the last
    /// chair remembered by a visit. An interruption preserves a seated
    /// claimant's support only while both ownership records still agree.
    pub(super) fn claimed_chair(&self, c: &Citizen) -> Option<MeasuredChair> {
        let CitizenLeg::InVenue {
            venue_id, slot_id: Some(slot), stage, ref nav_path, nav_idx, ..
        } = c.leg else { return None };
        if !c.materialized || c.id == ID_NONE || nav_idx > nav_path.len()
            || self.spatial_resting(c.id) && !self.spatial_rest_supported(c.id, venue_id, Some(slot))
            || !matches!(stage, VenueStage::LeisureSeat | VenueStage::CafeSitDown
                | VenueStage::CafeSeated | VenueStage::CafeStandUp)
        {
            return None;
        }
        let room = self.venues.get(venue_id)?;
        let (identity, pan) = room.measured_pan(slot)?;
        let seat = room.slots.get(slot as usize)?;
        let contact = self.interactions.get(fixture(venue_id, slot))?;
        if room.id != venue_id || seat.occupant != c.id || contact.id != fixture(venue_id, slot)
            || contact.slot != Some(slot) || contact.venue != venue_id || contact.action != Use::Sit
            || contact.point != pan || !contact.accepts(c.id)
            || contact.occupant != Some(c.id) || contact.reserved != Some(c.id)
            || self.cafe_active(c.id) && self.cafe_decision(c.id).is_none_or(|d| {
                d.venue != venue_id || d.slot.is_some_and(|s| s != slot)
                    || d.outcome == crate::cafe::CafeOutcome::Departed
            })
        {
            return None;
        }
        let seated = stage == VenueStage::CafeSeated;
        if seated && (c.pos[0] != pan[0] || c.pos[1] != pan[2])
            || contact.suspended && !seated
            || nav_idx < nav_path.len() && (!matches!(stage, VenueStage::LeisureSeat | VenueStage::CafeSitDown)
                || !room.full_chair_target(Some(slot), nav_path.last()))
            || stage == VenueStage::LeisureSeat && !room.full_chair_target(Some(slot), nav_path.last())
        {
            return None;
        }
        // Different rooms may use the same local slot ordinal. A physical
        // placement key cannot appear in two rooms, even if only one binds.
        if self.venues.all().iter().any(|other| !std::ptr::eq(other, room)
            && (other.id == venue_id || other.building_id == room.building_id
                || other.cafe.as_ref().is_some_and(|record| {
                    record.seat_support.contains(&SeatSupport::Chair(identity.key))
                })))
        {
            return None;
        }
        Some(identity)
    }
}
