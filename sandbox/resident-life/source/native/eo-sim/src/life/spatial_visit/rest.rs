//! A deliberate, time-limited rest has no order, charge, barista or cup.
//! It uses the same measured seat and the same sit/rise motion as service.
use super::{Arc, CitizenLeg, Destination, LifeSim, Survey, Visit, WalkPurpose, current_goal};
use crate::{
    interaction::MeasuredChair,
    life::{PlaceKind, ScheduleBlock, VenueStage, active_schedule_block},
    property::Actor,
};
use anyhow::{Context, Result, ensure};

pub(super) struct Rest {
    index: usize,
    actor: Actor,
    walker: u32,
    place: u32,
    chair: MeasuredChair,
    revision: u64,
    block: usize,
    seconds: u32,
    scheduled: ScheduleBlock,
    onward: ScheduleBlock,
    interrupted: bool,
    // An aborted approach can own the exit without owning a seat.
    in_room: bool,
    queued: Option<(u32, PlaceKind, [f64; 2])>,
}
impl Rest {
    fn plan_changed(&self, life: &LifeSim) -> bool {
        let c = &life.citizens[self.index];
        c.active_block != self.block
            || c.schedule.get(self.block) != Some(&self.scheduled)
            || c.schedule.get(self.block + 1) != Some(&self.onward)
            || life.enable_routines
                && active_schedule_block(&c.schedule, life.service_clock.0) != self.block
    }

    fn next_trip(&self, life: &LifeSim) -> Option<(u32, PlaceKind, [f64; 2])> {
        let c = life.citizens.get(self.index)?;
        let current = if life.enable_routines {
            active_schedule_block(&c.schedule, life.service_clock.0)
        } else {
            c.active_block
        };
        // The clock can cross the next obligation while waiting to exit.
        // Re-read that block even when its ordinal has not changed.
        let i = if current == self.block && c.schedule.get(current) == Some(&self.scheduled) {
            current.checked_add(1)?
        } else {
            current
        };
        let place = c
            .schedule
            .get(i)
            .filter(|b| b.place_id != self.place)
            .map_or(c.home_place, |b| b.place_id);
        let dest = life.places.get(place)?;
        (place != self.place && dest.door.pos.iter().all(|x| x.is_finite())).then_some((
            place,
            dest.kind,
            dest.door.pos,
        ))
    }

    fn accepts(&self, life: &LifeSim) -> bool {
        let hour = life.service_clock.0;
        let Some(v) = life.venues.get(self.chair.venue) else {
            return false;
        };
        life.enable_cafe_life
            && !self.interrupted
            && !self.plan_changed(life)
            && life.daily_resident(self.actor.resident)
            && life.places.get(self.place).is_some_and(|p| p.is_open(hour))
            && v.cafe.as_ref().is_some_and(|day| day.open_at(hour))
            && v.counter
                .as_ref()
                .is_none_or(|s| s.day == crate::cafe::Day::Open)
            && life
                .observed_property(self.place)
                .is_some_and(|p| p.venue == self.chair.venue && p.revision == self.revision)
    }
    fn owns(&self, life: &LifeSim, id: u32) -> bool {
        self.actor.resident == id
            && life.citizens.get(self.index).is_some_and(|c| {
                c.id == id
                    && c.walker_id == self.walker
                    && self.actor.household == c.profile.household_id
            })
    }
}
impl LifeSim {
    pub fn spatial_resting(&self, id: u32) -> bool {
        !self.spatial_visits.rests.is_empty()
            && self
                .spatial_visits
                .rests
                .get(&id)
                .is_some_and(|rest| rest.owns(self, id))
    }
    pub fn spatial_rest_at(&self, id: u32, venue: u32) -> bool {
        self.spatial_visits
            .rests
            .get(&id)
            .is_some_and(|rest| rest.chair.venue == venue && rest.owns(self, id))
    }
    pub(crate) fn spatial_rest_supported(&self, id: u32, venue: u32, slot: Option<u32>) -> bool {
        self.spatial_visits.rests.get(&id).is_some_and(|rest| {
            rest.in_room
                && rest.owns(self, id)
                && rest.chair.venue == venue
                && slot == Some(rest.chair.slot)
                && self.venues.get(venue).is_some_and(|v| {
                    v.measured_pan(rest.chair.slot)
                        .is_some_and(|(chair, _)| chair == rest.chair)
                        && v.slots
                            .get(rest.chair.slot as usize)
                            .is_some_and(|s| s.occupant == id)
                })
        })
    }
    pub fn remaining_rest_seconds(&self, id: u32) -> Option<f64> {
        let rest = self.spatial_visits.rests.get(&id)?;
        if !rest.owns(self, id) {
            return None;
        }
        match self.citizens[rest.index].leg {
            CitizenLeg::InVenue {
                stage: VenueStage::CafeSeated,
                dwell_s,
                ..
            } => Some((f64::from(rest.seconds) - dwell_s).max(0.)),
            CitizenLeg::InVenue {
                stage: VenueStage::CafeStandUp | VenueStage::ExitVenue,
                ..
            } => Some(0.),
            _ => Some(f64::from(rest.seconds)),
        }
    }

    /// The caller supplies a vetted duration and an existing obligation.
    /// No route, chair occupant or cost can be supplied by the language model.
    #[allow(clippy::too_many_arguments)]
    pub fn start_spatial_rest_walk(
        &mut self,
        id: u32,
        place: u32,
        survey: Arc<Survey>,
        target: Destination,
        start: u32,
        chair: MeasuredChair,
        seconds: u32,
        onward: u32,
    ) -> Result<()> {
        ensure!(
            (1..=3600).contains(&seconds) && onward != place && self.places.get(onward).is_some(),
            "missing onward obligation or invalid rest duration"
        );
        let index = self
            .citizens
            .iter()
            .position(|c| c.id == id)
            .context("missing resting resident")?;
        let c = &self.citizens[index];
        let actor = self.property_actor(c).context("unverified resident")?;
        let site = self
            .observed_property(place)
            .context("unobserved rest address")?;
        ensure!(
            c.schedule
                .get(c.active_block + 1)
                .is_some_and(|b| b.place_id == onward)
                && !self.spatial_resting(id)
                && self.can_claim_rest(index, place, chair)
                && site.venue == chair.venue
                && site.slots.iter().any(|s| s.slot == chair.slot
                    && s.at == target.target.address
                    && s.witness == target.target.source)
                && !self
                    .spatial_visits
                    .active
                    .values()
                    .any(|v| v.controls && v.chair == Some(chair)),
            "rest or approach is no longer available"
        );
        let intent = Rest {
            index,
            actor,
            walker: c.walker_id,
            chair,
            place,
            revision: site.revision,
            block: c.active_block,
            seconds,
            scheduled: c.schedule[c.active_block],
            onward: c.schedule[c.active_block + 1],
            interrupted: false,
            in_room: false,
            queued: None,
        };
        ensure!(intent.accepts(self), "changed schedule or unavailable rest");
        self.start_spatial_walk(id, place, survey, target, start)?;
        let visit = self
            .spatial_visits
            .active
            .get_mut(&id)
            .expect("accepted walk");
        visit.chair = Some(chair);
        visit.nav.enable_door_use();
        self.spatial_visits.rests.insert(id, intent);
        Ok(())
    }

    pub(super) fn accept_rest_arrival(&mut self, id: u32) -> bool {
        let Some(rest) = self.spatial_visits.rests.get(&id) else {
            return false;
        };
        if !rest.owns(self, id) || rest.in_room || self.after_exit.contains_key(&id) {
            return false;
        }
        if !rest.accepts(self) {
            return false;
        }
        let Some(back) = rest.next_trip(self) else {
            return false;
        };
        if !self.claim_arrived_rest(rest.index, rest.place, rest.chair) {
            return false;
        }
        let rest = self.spatial_visits.rests.get_mut(&id).unwrap();
        rest.in_room = true;
        rest.queued = Some(back);
        self.after_exit.insert(id, back);
        true
    }
    pub(super) fn rest_open_on_approach(&self, id: u32) -> bool {
        self.spatial_visits
            .rests
            .get(&id)
            .is_some_and(|r| !r.in_room && r.owns(self, id) && r.accepts(self))
    }

    pub(crate) fn interrupt_spatial_rest(&mut self, id: u32) {
        if let Some(rest) = self.spatial_visits.rests.get_mut(&id) {
            rest.interrupted = true;
        }
    }

    /// A terminal refusal owns one stationary tick. No reservation is taken.
    /// Indoors, give the exact feet to a checked reverse path through the
    /// entrance. Do not treat a point in the threshold as outdoor pavement.
    pub(super) fn leave_denied_rest(&mut self, v: &Visit) -> bool {
        let id = v.nav.actor().resident;
        let Some(rest) = self.spatial_visits.rests.get(&id) else {
            return false;
        };
        if !rest.owns(self, id)
            || rest.in_room
            || self.resident_interrupted(id)
            || self.is_boarding(id)
            || self.after_exit.contains_key(&id)
        {
            return false;
        }
        let c = &self.citizens[rest.index];
        let p = v.nav.state().pos;
        if !c.materialized
            || [c.pos[0], c.y, c.pos[1]] != p
            || current_goal(c, v.place) != Some(v.goal)
        {
            return false;
        }
        let Some(back) = rest.next_trip(self) else {
            return false;
        };
        let index = rest.index;
        if v.outside() {
            self.interactions.release_table_door(v.venue, id);
            self.defer_cafe_after_rest(index);
            self.install_walk_leg(index, back.2, WalkPurpose::ToPlace(back.0), None);
            self.citizens[index].y = p[1];
            return true;
        }
        let Some(room) = self.venues.get(v.venue) else {
            return false;
        };
        let path = room.fitted_seat_exit([p[0], room.floor_y, p[2]], false);
        if !room.surveyed_exit(&path) {
            return false;
        }
        self.interactions.release_table_door(v.venue, id);
        self.after_exit.insert(id, back);
        let rest = self.spatial_visits.rests.get_mut(&id).unwrap();
        rest.in_room = true;
        rest.queued = Some(back);
        self.citizens[index].leg = CitizenLeg::InVenue {
            venue_id: v.venue,
            place_id: v.place,
            stage: VenueStage::ExitVenue,
            nav_path: path,
            nav_idx: 0,
            slot_id: None,
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        true
    }

    pub(super) fn retire_cancelled_rests(&mut self) {
        if self.spatial_visits.rests.is_empty() {
            return;
        }
        let mut rests = std::mem::take(&mut self.spatial_visits.rests);
        rests.retain(|&id, rest| {
            if !rest.in_room {
                return self.spatial_visits.active.get(&id).is_some_and(|v| {
                    v.controls && v.walker == rest.walker && v.chair == Some(rest.chair)
                });
            }
            if rest.owns(self, id)
                && matches!(
                    self.citizens[rest.index].leg,
                    CitizenLeg::InVenue { venue_id, place_id, .. }
                        if venue_id == rest.chair.venue && place_id == rest.place
                )
            {
                return true;
            }
            // Only undo reservations that this exact visit established.
            if self.after_exit.get(&id) == rest.queued.as_ref() {
                self.after_exit.remove(&id);
            }
            let (venue, slot) = (rest.chair.venue, rest.chair.slot);
            if let Some(room) = self.venues.get_mut(venue)
                && room
                    .measured_pan(slot)
                    .is_some_and(|(key, _)| key == rest.chair)
                && room
                    .slots
                    .get(slot as usize)
                    .is_some_and(|s| s.occupant == id)
            {
                room.release_slot(slot, id);
                self.interactions
                    .release(id, crate::interaction::fixture(venue, slot));
            }
            self.interactions.release_table_door(venue, id);
            false
        });
        self.spatial_visits.rests = rests;
    }

    pub(in crate::life) fn end_spatial_rest(&mut self, id: u32) {
        if let Some(rest) = self.spatial_visits.rests.remove(&id)
            && self.after_exit.get(&id) == rest.queued.as_ref()
        {
            self.after_exit.remove(&id);
            if rest.owns(self, id)
                && let Some(trip) = rest.next_trip(self)
            {
                self.defer_cafe_after_rest(rest.index);
                self.after_exit.insert(id, trip);
            }
        }
    }

    /// Check the live claim before allowing another descent or seated tick.
    /// A time change cuts the rest short; it never skips the rise.
    pub(in crate::life) fn rest_should_rise(
        &self,
        index: usize,
        place: u32,
        venue: u32,
        slot: Option<u32>,
        elapsed: f64,
    ) -> bool {
        let c = &self.citizens[index];
        let Some(rest) = self.spatial_visits.rests.get(&c.id) else {
            return true;
        };
        let Some(v) = self.venues.get(venue) else {
            return true;
        };
        !rest.in_room
            || !rest.owns(self, c.id)
            || rest.place != place
            || elapsed + 1e-8 >= f64::from(rest.seconds)
            || !c.materialized
            || self.resident_interrupted(c.id)
            || !rest.accepts(self)
            || slot != Some(rest.chair.slot)
            || v.measured_pan(rest.chair.slot)
                .is_none_or(|(chair, _)| chair != rest.chair)
            || v.slots
                .get(rest.chair.slot as usize)
                .is_none_or(|s| s.occupant != c.id)
            || !self.property_occupancy(c, place, venue, rest.chair.slot)
    }
}
