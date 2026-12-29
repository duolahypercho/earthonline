//! Scheduled market staff use the ordinary door and interior walk. The
//! register slot is a reservation until the worker actually reaches it.
//! Only an arrived worker can admit sales. Wages remain in the household
//! ledger, where each paid tick needs a physical, valid duty station.
use super::*;
use crate::interaction::{Use, fixture};
use crate::venues::{CheckoutLane, Venue};
use std::collections::BTreeMap;

const WAIT_S: f64 = 60.;
const FINISH_S: f64 = 30.;
// A room handoff must obey the same rise limit as the surveyed entrance
// link. The indoor controller changes the support plane in one tick.
const MAX_SILL_STEP_M: f64 = 0.12;

#[derive(Default)]
pub(super) struct StaffShifts {
    markets: BTreeMap<VenueId, PlaceId>,
    workers: Vec<Shift>,
}

#[derive(Clone, Copy)]
struct Shift {
    id: CitizenId,
    walker: u32,
    household: u32,
    index: usize,
    venue: VenueId,
    place: PlaceId,
    lane: u16,
    slot: SlotId,
    till: SlotId,
    serving: bool,
    closing: Option<f64>,
    exit_retry: f64,
}

impl StaffShifts {
    pub(super) fn can_scan(&self, venue: VenueId, shopper: CitizenId, slot: SlotId) -> bool {
        !self.markets.contains_key(&venue)
            || self
                .workers
                .iter()
                .any(|w| w.venue == venue && w.till == slot && w.serving && w.id != shopper)
    }
}

fn registered(life: &LifeSim, place: PlaceId) -> Option<VenueId> {
    let p = life.places.get(place)?;
    let id = life.venues.by_building(&p.building_id)?;
    let v = life.venues.get(id)?;
    if p.id != place
        || p.kind != PlaceKind::Supermarket
        || p.building_id.is_empty()
        || v.id != id
        || v.kind != VenueKind::Supermarket
        || v.counter.is_some()
        || v.building_id != p.building_id
        || !life
            .places
            .by_building(&p.building_id)
            .iter()
            .copied()
            .filter(|&i| {
                life.places
                    .get(i)
                    .is_some_and(|q| q.kind == PlaceKind::Supermarket)
            })
            .eq([place])
        || v.checkout_lanes.is_empty()
    {
        return None;
    }
    Some(id)
}

fn register(v: &Venue, lane: &CheckoutLane) -> Option<[f64; 3]> {
    let staff = v.slots.get(lane.cashier_slot as usize)?;
    let till = v.slots.get(lane.shopper_slot as usize)?;
    (staff.id == lane.cashier_slot
        && staff.kind == SmartSlotKind::CheckoutRegisterCashier
        && till.id == lane.shopper_slot
        && till.kind == SmartSlotKind::CheckoutRegisterShopper
        && staff.group == lane.lane_index
        && till.group == lane.lane_index
        && staff.pos.into_iter().chain(till.pos).all(f64::is_finite)
        && staff.heading.is_finite()
        && (staff.pos[1] - v.floor_y).abs() <= 0.08
        && (staff.pos[0] - till.pos[0]).hypot(staff.pos[2] - till.pos[2]) >= 0.72)
        .then_some(staff.pos)
}

fn scheduled(life: &LifeSim, c: &Citizen, place: PlaceId, hour: f64) -> bool {
    c.profile.occupation == Occupation::Cashier
        && c.profile.age_group == AgeGroup::Adult
        && c.materialized
        && !life.is_boarding(c.id)
        && !life.resident_interrupted(c.id)
        && c.held_prop == HeldPropKind::None
        && !life.cafe_active(c.id)
        && life.household(c.id).is_none_or(|h| !h.carrying)
        && hour.is_finite()
        && c.active_block == active_schedule_block(&c.schedule, hour)
        && c.schedule.get(c.active_block).is_some_and(|b| {
            b.is_cashier_shift
                && !b.is_dog_walk
                && b.place_id == place
                && b.place_kind == PlaceKind::Supermarket
                && b.start_hour <= hour.rem_euclid(24.)
        })
        && life.places.get(place).is_some_and(|p| p.is_open(hour))
}

fn clear_claim(life: &LifeSim, venue: VenueId, slot: SlotId) -> bool {
    life.interactions
        .get(fixture(venue, slot))
        .is_none_or(|claim| {
            claim.venue == venue
                && claim.action == Use::Handle
                && !claim.suspended
                && claim.owner.is_none()
                && claim.occupant.is_none()
                && claim.reserved.is_none()
                && claim.waiting.is_empty()
        })
}

/// A cashier mark must be a node in the verified graph. A nearest-node
/// connection to a shopper mark would cut through the checkout cabinet.
fn approach(v: &Venue, start: P2, mark: [f64; 3]) -> Option<Vec<[f64; 3]>> {
    let [x, _, z] = v.entrance_inside;
    if !start.into_iter().chain(mark).all(f64::is_finite)
        || (start[0] - x).hypot(start[1] - z) > 0.30
        || !v.nav_nodes.iter().any(|n| n.pos == mark)
    {
        return None;
    }
    let mut path = v.find_path(v.entrance_inside, mark);
    if path.len() < 3 || path.first() != Some(&v.entrance_inside) || path.last() != Some(&mark) {
        return None;
    }
    // The graph returns its destination node followed by the same point.
    path.dedup();
    if path.len() < 3 {
        return None;
    }
    let mut from = start;
    for p in &path {
        let to = [p[0], p[2]];
        if !p.iter().all(|n| n.is_finite())
            || !v.route_clear(from, to)
            || (p[1] - v.floor_y).abs() > 0.08
            || v.checkout_lanes.iter().any(|l| {
                v.slots
                    .get(l.shopper_slot as usize)
                    .is_none_or(|s| geom::dist_to_polyline(&[from, to], s.pos[0], s.pos[2]) < 0.68)
            })
        {
            return None;
        }
        from = to;
    }
    Some(path)
}

/// Rejoin the cashier aisle from the current point, including a shift
/// cancelled mid-approach. Do not cut across the checkout cabinet.
pub(super) fn cashier_exit(v: &Venue, start: [f64; 3], slot: SlotId) -> Option<Vec<[f64; 3]>> {
    let mark = v.slots.get(slot as usize)?;
    if !v.scheduled_market_staff || mark.kind != SmartSlotKind::CheckoutRegisterCashier {
        return None;
    }
    let inside = v.entrance_inside;
    let mut path = approach(v, [inside[0], inside[2]], mark.pos)?;
    let (index, gap) = path
        .windows(2)
        .enumerate()
        .map(|(i, edge)| {
            let a = [edge[0][0], edge[0][2]];
            let b = [edge[1][0], edge[1][2]];
            (i, geom::dist_to_polyline(&[a, b], start[0], start[2]))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    if !(gap <= 0.40) || !v.route_clear([start[0], start[2]], [path[index][0], path[index][2]]) {
        return None;
    }
    path.truncate(index + 1);
    path.reverse();
    let out = v.find_path(inside, v.entrance_outside);
    if out.len() < 3 || out.first() != Some(&inside) || out.last() != Some(&v.entrance_outside) {
        return None;
    }
    path.extend(out.into_iter().skip(1));
    path.dedup();
    Some(path)
}

impl LifeSim {
    /// Only a staffed market uses this strict handoff. Other storefronts
    /// in the same building keep their own ordinary entrance policy.
    pub(super) fn staffed_market(&self, place: PlaceId) -> Option<&Venue> {
        let p = self.places.get(place)?;
        if p.kind != PlaceKind::Supermarket {
            return None;
        }
        let v = self.venues.get(self.venues.by_building(&p.building_id)?)?;
        v.scheduled_market_staff.then_some(v)
    }

    pub(super) fn market_threshold(&self, net: &Network, place: PlaceId, pos: P2) -> bool {
        let Some(v) = self.staffed_market(place) else {
            return false;
        };
        let [x, _, z] = v.door_center;
        let [nx, nz] = v.door_normal;
        let offset = [pos[0] - x, pos[1] - z];
        let depth = offset[0] * nx + offset[1] * nz;
        let lateral = offset[0] * nz - offset[1] * nx;
        if registered(self, place) != Some(v.id)
            || !self.places.get(place).is_some_and(|p| p.door.pos == [x, z])
            || !(0. ..=0.30).contains(&depth)
            || offset[0].hypot(offset[1]) > 0.30
            || !(lateral.abs() <= 0.20 && (nx.hypot(nz) - 1.).abs() < 0.01)
            || !v.route_clear(pos, [x, z])
        {
            return false;
        }
        let Some(map) = &net.walk_map else {
            return false;
        };
        let sill = [x + nx * 0.03, z + nz * 0.03];
        if !map.street_support(pos) || !map.street_stride(pos, sill, false) {
            return false;
        }
        let Some(height) = map.elevation.as_ref() else {
            // Older maps without a physical survey have neither probe.
            return map.sidewalk.is_none() && map.pavement.is_none();
        };
        if map.sidewalk.is_some() && !map.entrance_link(pos, sill) {
            return false;
        }
        // Check both the last actual foot position and the exterior sill.
        // A sloping link alone cannot authorize a jump to the room floor.
        [pos, sill].into_iter().all(|p| {
            let y = height(p);
            y.is_finite() && (y - v.floor_y).abs() <= MAX_SILL_STEP_M
        })
    }

    /// Turn on the staffed-lane policy for one existing market. This is
    /// idempotent and cannot take a live customer or a cashier off a lane.
    pub fn require_scheduled_market_staff(&mut self, place: PlaceId) -> bool {
        let Some(id) = registered(self, place) else {
            return false;
        };
        if self.staff_shifts.markets.get(&id) == Some(&place) {
            return true;
        }
        let v = self.venues.get(id).unwrap();
        if v.checkout_lanes.iter().enumerate().any(|(i, l)| {
            i != l.lane_index as usize
                || register(v, l).is_none()
                || l.cashier_id != ID_NONE
                || l.active_shopper_id != ID_NONE
                || !l.queue.is_empty()
                || !v.slots[l.cashier_slot as usize].is_free()
                || !v.slots[l.shopper_slot as usize].is_free()
        }) || !self.venues.require_market_staff(id)
        {
            return false;
        }
        self.staff_shifts.markets.insert(id, place);
        true
    }

    /// A resident generated during a shift can already be at the market
    /// portal. Start the ordinary approach, never a register placement.
    pub(super) fn resume_market_shift(&mut self, net: &Network, idx: usize, hour: f64, _: f64) {
        let c = &self.citizens[idx];
        let CitizenLeg::InsidePortal {
            place_id,
            place_kind: PlaceKind::Supermarket,
            macro_dest: None,
            ..
        } = c.leg
        else {
            return;
        };
        if !scheduled(self, c, place_id, hour) || self.pending_exits.contains_key(&c.id) {
            return;
        }
        let Some(venue) = registered(self, place_id) else {
            return;
        };
        if !self
            .venues
            .get(venue)
            .is_some_and(|v| v.scheduled_market_staff)
            || !self.require_scheduled_market_staff(place_id)
        {
            return;
        }
        let door = self.places.get(place_id).unwrap().door.pos;
        self.begin_trip_to(net, idx, place_id, PlaceKind::Supermarket, door);
    }

    /// Called at the end of the current interior path, before the shopper
    /// branch. The first arrival chooses a lane. The second confirms it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn market_shift_arrival(
        &mut self,
        idx: usize,
        venue: VenueId,
        place: PlaceId,
        dt: f64,
        stage: &mut VenueStage,
        nav: &mut Vec<[f64; 3]>,
        cursor: &mut usize,
        slot: &mut Option<SlotId>,
        dwell: &mut f64,
        checkout: &mut Option<u16>,
    ) -> bool {
        let c = &self.citizens[idx];
        if !self
            .venues
            .get(venue)
            .is_some_and(|v| v.scheduled_market_staff)
            || !c
                .schedule
                .get(c.active_block)
                .is_some_and(|b| b.is_cashier_shift)
        {
            return false;
        }
        let id = c.id;
        let (hour, _) = self.service_clock;
        if self.require_scheduled_market_staff(place)
            && self.staff_shifts.markets.get(&venue) == Some(&place)
            && scheduled(self, &self.citizens[idx], place, hour)
        {
            if let Some(w) = self
                .staff_shifts
                .workers
                .iter()
                .find(|w| w.id == id)
                .copied()
            {
                if w.index == idx
                    && w.venue == venue
                    && w.place == place
                    && *slot == Some(w.slot)
                    && *checkout == Some(w.lane)
                    && *cursor == nav.len()
                    && self.at_register(w, false)
                {
                    let v = self.venues.get_mut(venue).unwrap();
                    let lane = &mut v.checkout_lanes[w.lane as usize];
                    lane.cashier_id = id;
                    lane.accepting_staffed_sales = true;
                    *stage = VenueStage::CashierDuty;
                    *dwell = 0.;
                    return true;
                }
            } else if slot.is_none() && checkout.is_none() && *cursor == nav.len() {
                let c = &self.citizens[idx];
                let v = self.venues.get(venue).unwrap();
                let candidate = v.checkout_lanes.iter().find_map(|l| {
                    let mark = register(v, l)?;
                    if l.cashier_id != ID_NONE
                        || l.active_shopper_id != ID_NONE
                        || !l.queue.is_empty()
                        || !v.slots[l.cashier_slot as usize].is_free()
                        || !v.slots[l.shopper_slot as usize].is_free()
                        || !clear_claim(self, venue, l.cashier_slot)
                    {
                        return None;
                    }
                    let path = approach(v, c.pos, mark)?;
                    let w = Shift {
                        id,
                        walker: c.walker_id,
                        household: c.profile.household_id,
                        index: idx,
                        venue,
                        place,
                        lane: l.lane_index,
                        slot: l.cashier_slot,
                        till: l.shopper_slot,
                        serving: false,
                        closing: None,
                        exit_retry: 0.,
                    };
                    Some((w, path))
                });
                if let Some((w, path)) = candidate {
                    let room = self.venues.get_mut(venue).unwrap();
                    room.slots[w.slot as usize].occupant = id;
                    self.interactions.sync_venue(room);
                    self.staff_shifts.workers.push(w);
                    *slot = Some(w.slot);
                    *checkout = Some(w.lane);
                    *cursor = 0;
                    *nav = path;
                    *dwell = 0.;
                    return true;
                }
                *dwell += dt;
                if *dwell < WAIT_S {
                    return true;
                }
            }
        }
        self.release_market_shift(idx);
        let c = &self.citizens[idx];
        let v = self.venues.get(venue).unwrap();
        *nav = v.find_path([c.pos[0], v.floor_y, c.pos[1]], v.entrance_outside);
        *cursor = 0;
        *slot = None;
        *checkout = None;
        *stage = VenueStage::ExitVenue;
        true
    }

    fn at_register(&self, w: Shift, assigned: bool) -> bool {
        let Some(c) = self.citizens.get(w.index) else {
            return false;
        };
        let Some(v) = self.venues.get(w.venue) else {
            return false;
        };
        let Some(lane) = v.checkout_lanes.get(w.lane as usize) else {
            return false;
        };
        let Some(mark) = register(v, lane) else {
            return false;
        };
        c.id == w.id
            && c.walker_id == w.walker
            && c.profile.household_id == w.household
            && c.materialized
            && !self.resident_interrupted(c.id)
            && !self.is_boarding(c.id)
            && c.held_prop == HeldPropKind::None
            && c.speed.abs() <= 0.08
            && (c.y - mark[1]).abs() <= 0.08
            && (c.pos[0] - mark[0]).hypot(c.pos[1] - mark[2]) <= 0.08
            && lane.lane_index == w.lane
            && lane.cashier_slot == w.slot
            && lane.shopper_slot == w.till
            && lane.cashier_id == if assigned { w.id } else { ID_NONE }
            && v.slots[w.slot as usize].occupant == w.id
            && self
                .interactions
                .get(fixture(w.venue, w.slot))
                .is_some_and(|claim| {
                    claim.venue == w.venue
                        && claim.action == Use::Handle
                        && !claim.suspended
                        && claim.occupant == Some(w.id)
                        && claim.reserved == Some(w.id)
                        && claim.owner.is_none()
                })
    }

    /// Recheck authority before any scan. A shift that is finishing an
    /// existing sale can drain that line but cannot admit another shopper.
    pub(super) fn update_market_shifts(&mut self, hour: f64, time: f64) {
        for i in 0..self.staff_shifts.workers.len() {
            let w = self.staff_shifts.workers[i];
            let valid = self.citizens.get(w.index).is_some_and(|c| {
                matches!(&c.leg, CitizenLeg::InVenue {
                    venue_id, place_id, stage: VenueStage::CashierDuty, slot_id: Some(slot),
                    checkout_lane: Some(lane), nav_path, nav_idx, ..
                } if *venue_id == w.venue && *place_id == w.place && *slot == w.slot
                    && *lane == w.lane && *nav_idx == nav_path.len())
                    && registered(self, w.place) == Some(w.venue)
                    && self.at_register(w, true)
            });
            let open = valid
                && w.closing.is_none()
                && scheduled(self, &self.citizens[w.index], w.place, hour);
            let finishing = valid
                && w.closing
                    .is_some_and(|start| (0. ..FINISH_S).contains(&(time - start)));
            self.staff_shifts.workers[i].serving = open || finishing;
            if let Some(v) = self.venues.get_mut(w.venue)
                && let Some(l) = v.checkout_lanes.get_mut(w.lane as usize)
                && l.cashier_id == w.id
            {
                l.accepting_staffed_sales = open;
            }
        }
    }

    pub(super) fn market_shift_wait(&mut self, idx: usize, hour: f64, time: f64) -> bool {
        let Some(w) = self
            .staff_shifts
            .workers
            .iter_mut()
            .find(|w| w.index == idx)
        else {
            return false;
        };
        if !time.is_finite() || !hour.is_finite() || self.citizens[idx].id != w.id {
            return false;
        }
        let citizen = &self.citizens[idx];
        if !matches!(citizen.leg, CitizenLeg::InVenue {
            venue_id, stage: VenueStage::CashierDuty | VenueStage::EnterVestibule,
            slot_id: Some(slot), checkout_lane: Some(lane), ..
        } if venue_id == w.venue && slot == w.slot && lane == w.lane)
        {
            return false;
        }
        let Some(v) = self.venues.get_mut(w.venue) else {
            return false;
        };
        let Some(lane) = v.checkout_lanes.get_mut(w.lane as usize) else {
            return false;
        };
        if lane.cashier_id == w.id {
            lane.accepting_staffed_sales = false;
            // A blocked exit alone cannot authorize a sale. Start the
            // grace period only for an existing line and revoke it as
            // soon as that line drains, even if the exit is still blocked.
            if lane.active_shopper_id == ID_NONE && lane.queue.is_empty() {
                w.closing = None;
            } else {
                let started = *w.closing.get_or_insert(time);
                if (0. ..FINISH_S).contains(&(time - started)) {
                    return true;
                }
            }
        }
        // Keep the old block until there is a real route out. The wage
        // clock checks the current hour independently, so waiting is unpaid.
        if time < w.exit_retry {
            return true;
        }
        let start = [citizen.pos[0], v.floor_y, citizen.pos[1]];
        if cashier_exit(v, start, w.slot).is_none() {
            w.exit_retry = time + 1.;
            return true;
        }
        false
    }

    /// Release only this worker's till. A timed-out shopper is sent out
    /// through the same unpaid return path as a failed queue admission.
    /// A previously completed sale has already left the lane.
    pub(super) fn release_market_shift(&mut self, idx: usize) {
        let Some(i) = self
            .staff_shifts
            .workers
            .iter()
            .position(|w| w.index == idx)
        else {
            return;
        };
        let w = self.staff_shifts.workers.swap_remove(i);
        let Some(room) = self.venues.get_mut(w.venue) else {
            return;
        };
        let Some(lane) = room.checkout_lanes.get_mut(w.lane as usize) else {
            return;
        };
        if lane.cashier_id == w.id && lane.cashier_slot == w.slot {
            lane.accepting_staffed_sales = false;
            lane.cashier_id = ID_NONE;
            let pending: Vec<_> = std::iter::once(lane.active_shopper_id)
                .chain(lane.queue.iter().map(|m| m.citizen_id))
                .filter(|&id| id != ID_NONE)
                .collect();
            for id in pending {
                room.leave_checkout(id);
                let Some(c) = self.citizens.iter_mut().find(|c| c.id == id) else {
                    continue;
                };
                let CitizenLeg::InVenue {
                    venue_id,
                    stage,
                    slot_id,
                    checkout_lane,
                    nav_path,
                    nav_idx,
                    dwell_s,
                    ..
                } = &mut c.leg
                else {
                    continue;
                };
                if *venue_id != w.venue
                    || *checkout_lane != Some(w.lane)
                    || !matches!(
                        *stage,
                        VenueStage::CheckoutQueue | VenueStage::CheckoutRegister
                    )
                {
                    continue;
                }
                self.carts.prepare_return(id, w.venue, false);
                c.held_prop = HeldPropKind::None;
                *stage = VenueStage::ExitVenue;
                *slot_id = None;
                *checkout_lane = None;
                *dwell_s = 0.;
                *nav_path =
                    room.find_path([c.pos[0], room.floor_y, c.pos[1]], room.entrance_outside);
                *nav_idx = 0;
            }
        }
        room.release_slot(w.slot, w.id);
        self.interactions.release(w.id, fixture(w.venue, w.slot));
        self.interactions.sync_venue(room);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn market() -> (LifeSim, Network, VenueId, PlaceId) {
        let (net, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut layout = bay_market_layout(1., 0.);
        // Reproduce just the loader's verified cashier links. The legacy
        // preset has shopper nodes but no staff-side route.
        for lane in 0..3 {
            let pos = layout.slots[24 + 6 * lane].pos;
            let front = layout.nav_nodes[2 + lane].pos;
            let [nx, nz] = layout.door_normal;
            let depth = (front[0] - pos[0]) * nx + (front[2] - pos[2]) * nz;
            let turn = [pos[0] + depth * nx, pos[1], pos[2] + depth * nz];
            let node = layout.nav_nodes.len();
            layout
                .nav_nodes
                .push(crate::venues::InteriorNavNode { pos: turn });
            layout
                .nav_nodes
                .push(crate::venues::InteriorNavNode { pos });
            layout
                .nav_edges
                .extend([(2 + lane, node), (node, node + 1)]);
        }
        let mut places = life.places.all().to_vec();
        let mut p = places[0].clone();
        p.kind = PlaceKind::Supermarket;
        p.building_id = layout.building_id.clone();
        p.door.pos = [layout.door_center[0], layout.door_center[2]];
        p.door.normal = layout.door_normal;
        p.centroid = p.door.pos;
        let place = places.len() as PlaceId;
        places.push(p);
        life.places = Arc::new(PlaceIndex::from_places(places));
        let inside = layout.entrance_inside;
        let venue = life.venues.register(layout);
        life.enable_cafe_life = true;
        let c = &mut life.citizens[0];
        let id = c.id;
        c.profile.occupation = Occupation::Cashier;
        c.profile.age_group = AgeGroup::Adult;
        c.home_place = 1;
        c.work_place = 41;
        c.cruise_speed = 1.25;
        c.active_block = 0;
        c.schedule = vec![
            ScheduleBlock {
                place_id: place,
                place_kind: PlaceKind::Supermarket,
                start_hour: 7.5,
                is_cashier_shift: true,
                is_dog_walk: false,
            },
            ScheduleBlock {
                place_id: 1,
                place_kind: PlaceKind::Home,
                start_hour: 19.5,
                is_cashier_shift: false,
                is_dog_walk: false,
            },
        ];
        c.materialized = true;
        c.pos = [inside[0], inside[2]];
        c.y = inside[1];
        c.speed = 0.;
        c.held_prop = HeldPropKind::None;
        c.leg = CitizenLeg::InVenue {
            venue_id: venue,
            place_id: place,
            stage: VenueStage::EnterVestibule,
            nav_path: vec![inside],
            nav_idx: 1,
            slot_id: None,
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        life.service_clock = (9., 0.);
        life.set_daily_residents(&[id]).unwrap();
        life.set_households(&[id], 1800, 500).unwrap();
        assert!(life.set_cafe_balance(id, 1000));
        assert!(life.require_scheduled_market_staff(place));
        (life, net, venue, place)
    }

    fn arrive(life: &mut LifeSim, net: &Network) -> Shift {
        let fleet = Fleet::default();
        let dt = 1. / 60.;
        let id = life.citizens[0].id;
        for tick in 1..=1800 {
            let now = f64::from(tick) * dt;
            life.service_clock = (9., now);
            let before = life.citizens[0].pos;
            life.step_citizen(net, &fleet, &[], &[], None, 0, now, dt);
            assert!(
                geom::hypot(
                    before[0] - life.citizens[0].pos[0],
                    before[1] - life.citizens[0].pos[1]
                ) < 0.06
            );
            life.update_market_shifts(9., now);
            if matches!(
                life.citizens[0].leg,
                CitizenLeg::InVenue {
                    stage: VenueStage::CashierDuty,
                    ..
                }
            ) {
                return life.staff_shifts.workers[0];
            }
            let shift = life.staff_shifts.workers[0];
            assert!(!life.staff_shifts.can_scan(shift.venue, 99, shift.till));
            life.step_households(9., now, dt);
            assert_eq!(life.household(id).unwrap().earned_cents, 0);
        }
        panic!("cashier never reached the register");
    }

    #[test]
    fn a_stalled_walker_cannot_enter_a_market_through_the_wall_or_off_the_sill() {
        let (mut life, mut net, venue, place) = market();
        let room = life.venues.get(venue).unwrap();
        let [x, _, z] = room.door_center;
        let [nx, nz] = room.door_normal;
        let at = |depth: f64, side: f64| [x + nx * depth - nz * side, z + nz * depth + nx * side];
        let mut map = crate::navigation::WalkMap::default();
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(|_| true));
        map.elevation = Some(Arc::new(|_| 0.));
        net.walk_map = Some(Arc::new(map));
        for point in [at(1.2, 0.), at(0.1, 0.25), at(-0.1, 0.)] {
            life.citizens[0].pos = point;
            life.finish_walk_leg(&net, 0, WalkPurpose::ToPlace(place));
            assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking { .. }));
            assert!(life.staff_shifts.workers.is_empty());
        }
        let point = at(0.2, 0.);
        life.citizens[0].pos = point;
        Arc::get_mut(net.walk_map.as_mut().unwrap())
            .unwrap()
            .blocked = Some(Arc::new(|_| true));
        assert!(!life.market_threshold(&net, place, point));
        Arc::get_mut(net.walk_map.as_mut().unwrap())
            .unwrap()
            .blocked = None;
        life.finish_walk_leg(&net, 0, WalkPurpose::ToPlace(place));
        assert!(matches!(&life.citizens[0].leg, CitizenLeg::InVenue {
            stage: VenueStage::EnterVestibule, nav_path, ..
        } if nav_path == &[life.venues.get(venue).unwrap().entrance_inside]));
        assert_eq!(life.citizens[0].pos, point);
    }

    #[test]
    fn surveyed_market_rejects_an_unsafe_floor_change_before_reserving_or_paying() {
        let (mut life, mut net, venue, place) = market();
        let room = life.venues.get(venue).unwrap();
        let [x, floor, z] = room.door_center;
        let [nx, nz] = room.door_normal;
        let pos = [x + nx * 0.20, z + nz * 0.20];
        let id = life.citizens[0].id;
        life.citizens[0].pos = pos;
        life.citizens[0].y = f64::NAN;
        let mut map = crate::navigation::WalkMap::default();
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(|_| true));
        net.walk_map = Some(Arc::new(map));
        assert!(!life.market_threshold(&net, place, pos));
        for (i, delta) in [-0.40, 0.40, f64::NAN].into_iter().enumerate() {
            let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
            map.elevation = Some(Arc::new(move |_| floor + delta));
            assert!(!life.market_threshold(&net, place, pos));
            life.finish_walk_leg(&net, 0, WalkPurpose::ToPlace(place));
            assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking { .. }));
            assert_eq!(life.citizens[0].pos, pos);
            let time = (i + 1) as f64 / 60.;
            life.update_market_shifts(9., time);
            life.step_households(9., time, 1. / 60.);
            assert!(life.staff_shifts.workers.is_empty());
            assert_eq!(life.stats.trips_completed, 0);
            assert_eq!(life.household(id).unwrap().earned_cents, 0);
            assert_eq!(life.resident_balance_cents(id), Some(1000));
        }
        let map = Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap();
        map.elevation = Some(Arc::new(move |_| floor - 0.04));
        assert!(life.market_threshold(&net, place, pos));
        life.finish_walk_leg(&net, 0, WalkPurpose::ToPlace(place));
        assert!(matches!(life.citizens[0].leg, CitizenLeg::InVenue {
            stage: VenueStage::EnterVestibule, ..
        }));
    }

    #[test]
    fn blocked_shift_end_retries_without_pay_or_releasing_the_register_early() {
        let (mut life, net, venue, _) = market();
        let w = arrive(&mut life, &net);
        life.citizens.truncate(1);
        life.enable_routines = true;
        life.enable_district_streaming = false;
        let focus = life.citizens[0].pos;
        let room = life.venues.get_mut(venue).unwrap();
        let staff = room.slots[w.slot as usize].pos;
        let node = room.nav_nodes.iter().position(|n| n.pos == staff).unwrap();
        room.nav_nodes[node].pos[0] += 1.;
        let fleet = Fleet::default();
        let time = 19.5 * 3600.;
        life.step(&net, &fleet, focus, 19.5, time, 1. / 60., &[]);
        assert_eq!(life.citizens[0].active_block, 0);
        assert!(!life.staff_shifts.can_scan(venue, 99, w.till));
        assert_eq!(life.household(w.id).unwrap().earned_cents, 0);
        assert_eq!(
            life.venues.get(venue).unwrap().slots[w.slot as usize].occupant,
            w.id
        );
        life.venues.get_mut(venue).unwrap().nav_nodes[node].pos = staff;
        life.step(&net, &fleet, focus, 19.5, time + 0.5, 1. / 60., &[]);
        assert_eq!(life.citizens[0].active_block, 0);
        assert!(!life.staff_shifts.can_scan(venue, 99, w.till));
        life.step(&net, &fleet, focus, 19.5, time + 1., 1. / 60., &[]);
        assert_eq!(life.citizens[0].active_block, 1);
        assert!(matches!(
            life.citizens[0].leg,
            CitizenLeg::InVenue {
                stage: VenueStage::ExitVenue,
                ..
            }
        ));
        assert!(life.venues.get(venue).unwrap().slots[w.slot as usize].is_free());
        assert!(life.staff_shifts.workers.is_empty());
        assert_eq!(life.household(w.id).unwrap().earned_cents, 0);
    }

    #[test]
    fn interrupted_and_completed_approaches_both_return_through_the_cashier_aisle() {
        let (life, _, venue, _) = market();
        let room = life.venues.get(venue).unwrap();
        let inside = room.entrance_inside;
        for lane in &room.checkout_lanes {
            let mark = room.slots[lane.cashier_slot as usize].pos;
            let route = approach(room, [inside[0], inside[2]], mark).unwrap();
            let entry = route[route.len() - 2];
            let halfway = [
                (entry[0] + mark[0]) * 0.5,
                mark[1],
                (entry[2] + mark[2]) * 0.5,
            ];
            for start in [mark, halfway] {
                let exit = cashier_exit(room, start, lane.cashier_slot).unwrap();
                assert_eq!(exit.first(), Some(&entry));
                assert_eq!(exit.last(), Some(&room.entrance_outside));
                assert!(exit.contains(&inside));
                let mut prev = start;
                for next in exit {
                    let edge = [[prev[0], prev[2]], [next[0], next[2]]];
                    assert!(room.checkout_lanes.iter().all(|l| {
                        let pos = room.slots[l.shopper_slot as usize].pos;
                        geom::dist_to_polyline(&edge, pos[0], pos[2]) >= 0.68
                    }));
                    prev = next;
                }
            }
        }
    }

    #[test]
    fn approach_reserves_but_only_arrival_opens_and_earns() {
        let (mut life, net, venue, place) = market();
        let shopper = life.citizens[1].id;
        assert!(
            life.venues
                .get_mut(venue)
                .unwrap()
                .join_checkout_queue(shopper, 2, 20.)
                .is_none()
        );
        let w = arrive(&mut life, &net);
        assert!(life.at_register(w, true));
        assert!(life.staff_shifts.can_scan(venue, shopper, w.till));
        assert_eq!(
            life.venues
                .get_mut(venue)
                .unwrap()
                .join_checkout_queue(shopper, 2, 20.),
            Some((w.lane, w.till))
        );
        let time = life.service_clock.1;
        life.step_households(9., time + 2., 2.);
        assert_eq!(life.resident_balance_cents(w.id), Some(1001));
        assert_eq!(life.household_events().next().unwrap().place, place);
        life.interactions.interrupt(w.id);
        life.update_market_shifts(9., time + 3.);
        assert!(!life.staff_shifts.can_scan(venue, shopper, w.till));
        life.step_households(9., time + 4., 2.);
        assert_eq!(life.resident_balance_cents(w.id), Some(1001));
    }

    #[test]
    fn ending_a_shift_closes_admission_but_preserves_the_active_sale_for_a_bounded_time() {
        let (mut life, net, venue, _) = market();
        let w = arrive(&mut life, &net);
        let shopper = life.citizens[1].id;
        let v = life.venues.get_mut(venue).unwrap();
        assert!(v.join_checkout_queue(shopper, 2, 20.).is_some());
        assert!(life.market_shift_wait(0, 19.5, 36000.));
        life.update_market_shifts(19.5, 36000.);
        assert!(life.staff_shifts.can_scan(venue, shopper, w.till));
        let v = life.venues.get_mut(venue).unwrap();
        assert!(v.join_checkout_queue(99, 2, 20.).is_none());
        assert_eq!(v.checkout_lanes[w.lane as usize].cashier_id, w.id);
        life.step_households(19.5, 36000., 2.);
        assert_eq!(life.resident_balance_cents(w.id), Some(1000));
        assert!(!life.market_shift_wait(0, 19.5, 36000. + FINISH_S));
        life.release_market_shift(0);
        let v = life.venues.get(venue).unwrap();
        assert!(v.slots[w.slot as usize].is_free() && v.slots[w.till as usize].is_free());
        assert_eq!(v.checkout_lanes[w.lane as usize].cashier_id, ID_NONE);
        assert!(!life.staff_shifts.can_scan(venue, shopper, w.till));
    }

    #[test]
    fn alias_or_busy_lane_cannot_be_used_to_reassign_a_checkout() {
        let (mut life, net, venue, place) = market();
        let mut places = life.places.all().to_vec();
        let mut tenant = places[place as usize].clone();
        tenant.kind = PlaceKind::Cafe;
        places.push(tenant.clone());
        life.places = Arc::new(PlaceIndex::from_places(places.clone()));
        assert_eq!(registered(&life, place), Some(venue));
        tenant.kind = PlaceKind::Supermarket;
        places.push(tenant);
        life.places = Arc::new(PlaceIndex::from_places(places));
        assert!(!life.require_scheduled_market_staff(place));

        let (mut life, _, venue, _) = market();
        let v = life.venues.get_mut(venue).unwrap();
        for lane in &v.checkout_lanes {
            v.slots[lane.cashier_slot as usize].occupant = 99;
        }
        life.step_citizen(&net, &Fleet::default(), &[], &[], None, 0, 1., 1.);
        assert!(life.staff_shifts.workers.is_empty());
        assert!(matches!(
            life.citizens[0].leg,
            CitizenLeg::InVenue {
                stage: VenueStage::EnterVestibule,
                dwell_s: 1.,
                ..
            }
        ));
        for _ in 1..WAIT_S as usize {
            life.step_citizen(&net, &Fleet::default(), &[], &[], None, 0, 1., 1.);
        }
        assert!(matches!(
            life.citizens[0].leg,
            CitizenLeg::InVenue {
                stage: VenueStage::ExitVenue,
                ..
            }
        ));
        assert!(
            life.venues
                .get(venue)
                .unwrap()
                .checkout_lanes
                .iter()
                .all(|l| l.cashier_id == ID_NONE)
        );
    }
}
