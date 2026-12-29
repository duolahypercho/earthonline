//! Last metres of a real visit. The fast walking system can adopt an existing
//! order. Neither surveying a building nor finding a chair creates a purpose.
use super::{Arc, Destination, LifeSim, Phase, Survey, current_goal};
use crate::{
    interaction::MeasuredChair,
    spatial::{cook::attach_exterior, recorded::Map},
};
use anyhow::{Context, Result, ensure};

pub(super) struct Prepared {
    map: Arc<Map>,
    venue: u32,
    slots: Arc<[(u32, Destination)]>,
    after: Option<u32>,
    next: f64,
}

impl LifeSim {
    /// Called by the native streaming consumer after checking live shell and
    /// fixture identity. The table ticket and the resident's actual position
    /// are still required at the point of dispatch.
    pub fn present_spatial_tables(
        &mut self,
        map: Arc<Map>,
        venue: u32,
        slots: Arc<[(u32, Destination)]>,
    ) -> bool {
        if self.spatial_visits.tables.as_ref().is_some_and(|old| {
            old.venue == venue && Arc::ptr_eq(&old.map, &map) && Arc::ptr_eq(&old.slots, &slots)
        }) {
            return true;
        }
        self.withdraw_spatial_tables();
        let Some(p) = self.observed_property(map.place) else {
            return false;
        };
        if p.revision != map.survey.revision
            || p.venue != venue
            || slots.is_empty()
            || slots.len() > 128
            || !slots.windows(2).all(|w| w[0].0 < w[1].0)
            || !slots.iter().all(|(slot, target)| {
                target.action == crate::property::Action::Sit
                    && target.entrance == map.door.id
                    && target.frontage == map.frontage
                    && (target.landing as usize) < map.survey.mesh.len()
                    && p.slots.iter().any(|s| {
                        s.slot == *slot
                            && s.at == target.target.address
                            && s.witness == target.target.source
                    })
            })
        {
            return false;
        }
        self.spatial_visits.tables = Some(Prepared {
            map,
            venue,
            slots,
            after: None,
            next: f64::NEG_INFINITY,
        });
        true
    }

    pub fn withdraw_spatial_tables(&mut self) {
        self.spatial_visits.tables = None;
    }

    /// A reservation, a Sit permission and a restaurant order have different
    /// semantics. The caller must supply the exact live measured chair.
    pub fn start_spatial_table_walk(
        &mut self,
        id: u32,
        place: u32,
        survey: Arc<Survey>,
        target: Destination,
        start: u32,
        chair: MeasuredChair,
    ) -> Result<()> {
        let index = self
            .citizens
            .iter()
            .position(|c| c.id == id)
            .context("unknown customer")?;
        let site = self
            .observed_property(place)
            .context("inactive restaurant")?;
        ensure!(
            site.venue == chair.venue
                && site.slots.iter().any(|s| s.slot == chair.slot
                    && s.at == target.target.address
                    && s.witness == target.target.source)
                && self.can_claim_table(index, place, chair)
                && !self
                    .spatial_visits
                    .active
                    .values()
                    .any(|v| v.controls && v.chair == Some(chair)),
            "missing order or unavailable measured chair"
        );
        self.start_spatial_walk(id, place, survey, target, start)?;
        let visit = self
            .spatial_visits
            .active
            .get_mut(&id)
            .expect("new measured walk");
        visit.chair = Some(chair);
        visit.nav.enable_door_use();
        Ok(())
    }

    /// Resolve the live ticket immediately before the interaction sync.
    /// The contact book revalidates the actual handle, access and free hand.
    pub(crate) fn spatial_table_latch(&self, id: u32) -> Option<u32> {
        let visitor = self.spatial_visits.active.get(&id)?;
        let chair = visitor.chair?;
        let c = self.citizens.get(visitor.index)?;
        let p = self.observed_property(visitor.place)?;
        let seat = self.venues.get(visitor.venue)?.measured_pan(chair.slot)?.0;
        (visitor.controls
            && visitor.cancelled.is_none()
            && visitor.venue == p.venue
            && p.revision == visitor.nav.site().revision
            && seat == chair
            && c.id == id
            && c.walker_id == visitor.walker
            && c.materialized
            && c.speed == 0.
            && !self.resident_interrupted(id)
            && current_goal(c, visitor.place) == Some(visitor.goal)
            && (visitor.ordered && self.table_ordered(id, visitor.venue)
                || self.spatial_rest_at(id, visitor.venue))
            && visitor.still_owns(self).is_ok()
            && self.interactions.door_leaf(visitor.venue).is_some_and(|leaf|!leaf.blocked && !leaf.locked && !leaf.passable())
            && self.property_station(c, visitor.place, visitor.venue, chair.slot)
            && visitor.nav.waiting_at_latch()
            && [c.pos[0], c.y, c.pos[1]] == visitor.nav.state().pos)
            .then_some(visitor.venue)
    }

    pub(in crate::life) fn dispatch_spatial_table(&mut self, time: f64) {
        if !self.enable_cafe_life || !time.is_finite() {
            return;
        }
        let Some(prepared) = self.spatial_visits.tables.as_mut() else {
            return;
        };
        if time < prepared.next && prepared.next - time < 0.25 {
            return;
        }
        prepared.next = time + 0.125;
        let venue = prepared.venue;
        let place = prepared.map.place;
        let Some((id, index)) = self
            .table_orders
            .next_approach(venue, place, prepared.after)
        else {
            return;
        };
        prepared.after = Some(id);
        let map = prepared.map.clone();
        let slots = prepared.slots.clone();
        let Some(c) = self.citizens.get(index) else {
            return;
        };
        if id != c.id
            || !c.materialized
            || self.spatial_visit(id).is_some()
            || current_goal(c, place).is_none()
            || !self.table_ordered(id, venue)
            || self
                .observed_property(place)
                .is_none_or(|p| p.venue != venue || p.revision != map.survey.revision)
            || self
                .interactions
                .door_leaf(venue)
                .is_none_or(|d| d.locked || d.blocked)
        {
            return;
        }
        let [x, z] = c.pos;
        let Some(support) = map.ground.on_foot(x, z, map.survey.radius) else {
            return;
        };
        if support.zone != 0 {
            return;
        }
        let feet = [x, if c.y.is_nan() { support.y } else { c.y }, z];
        let Some(room) = self.venues.get(venue) else {
            return;
        };
        // Stable rotation distributes equally safe alternatives among
        // simultaneous diners without drawing a city-wide random number.
        let start_at = (id as usize) % slots.len();
        let Some((chair, dest)) =
            slots[start_at..]
                .iter()
                .chain(&slots[..start_at])
                .find_map(|(slot, dest)| {
                    let (chair, _) = room.measured_pan(*slot)?;
                    (self.can_claim_table(index, place, chair)
                        && !self
                            .spatial_visits
                            .active
                            .values()
                            .any(|v| v.controls && v.chair == Some(chair)))
                    .then_some((chair, dest))
                })
        else {
            return;
        };
        let Ok((site, start)) = attach_exterior(&map.survey, &map.ground, feet) else {
            return;
        };
        // No snap, fallback point, or replacement leg on failure.
        let _ =
            self.start_spatial_table_walk(id, place, Arc::new(site), dest.clone(), start, chair);
    }

    /// Arrival consumes this walking tick even after releasing the visit.
    /// Occupancy and hand targets are made visible together before seating.
    pub(super) fn hand_off_spatial_table(&mut self, id: u32) -> bool {
        let Some(v) = self.spatial_visits.active.get(&id) else {
            return false;
        };
        let Some(chair) = v.chair else { return false };
        if v.phase() != Phase::Arrived || v.still_owns(self).is_err() {
            return false;
        }
        let claimed = if v.ordered {
            self.claim_arrived_table(v.index, v.place, chair)
        } else {
            self.accept_rest_arrival(id)
        };
        if !claimed {
            if let Some(v) = self.spatial_visits.active.get_mut(&id) && !v.ordered {
                v.cancelled = Some(super::Cancellation::ChangedIntent);
                v.fresh_events = false;
            }
            return false;
        }
        self.spatial_visits.active.remove(&id);
        true
    }
}
