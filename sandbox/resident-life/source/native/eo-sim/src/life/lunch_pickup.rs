//! Self-service in a counterless dining room. One purchase, one reserved
//! seat, one food object. The ordinary indoor walker owns every footstep.
use super::*;
use crate::interaction::{HandAction, HandTarget, InteractionPose, Use, fixture};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, VecDeque};

#[cfg(test)]
pub(super) mod tests;

const RETRY_S: f64 = 0.5;
const WAIT_S: f64 = 40.;
const GRASP_S: f64 = 0.55;
const LIFT_S: f64 = 1.2;
const LOWER_S: f64 = 1.25;
const RELEASE_S: f64 = 0.65;

#[derive(Default)]
pub(super) struct LunchPickups {
    rooms: BTreeMap<VenueId, Case>,
    jobs: BTreeMap<CitizenId, Job>,
    // A job owns an in-flight payment until delivery or refund. Only a
    // successful handoff needs a session receipt after the job disappears.
    delivered: BTreeMap<(CitizenId, usize), PickupOwner>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PickupOwner {
    walker: u32,
    household: u32,
    day: i64,
}

struct Case {
    place: PlaceId,
    prep: SlotId,
    board: [f64; 3],
    stock: u32,
    price: u32,
    plates: Vec<(SlotId, [f64; 3])>,
    waiting: VecDeque<CitizenId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Waiting,
    Approaching,
    Reaching,
    Lifting,
    Walking,
    Lowering,
    Releasing,
    Refund,
}

#[derive(Clone, Copy, Debug)]
struct Job {
    id: CitizenId,
    owner: PickupOwner,
    place: PlaceId,
    venue: VenueId,
    slot: SlotId,
    seat: SlotId,
    plate: [f64; 3],
    block: usize,
    stage: Stage,
    elapsed: f64,
    object: Option<u64>,
    paid: bool,
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn ease(t: f64) -> f64 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn arc(a: [f64; 3], b: [f64; 3], fraction: f64, lift: f64) -> [f64; 3] {
    let t = ease(fraction);
    if t == 1. {
        return b;
    }
    let mut point = std::array::from_fn(|i| a[i] + t * (b[i] - a[i]));
    point[1] += lift * 4. * t * (1. - t);
    point
}

fn free(life: &LifeSim, venue: VenueId, slot: SlotId) -> bool {
    life.venues
        .get(venue)
        .and_then(|v| v.slots.get(slot as usize))
        .is_some_and(|s| s.id == slot && s.is_free())
        && life
            .interactions
            .get(fixture(venue, slot))
            .is_none_or(|claim| {
                claim.reserved.is_none()
                    && claim.occupant.is_none()
                    && claim.owner.is_none()
                    && !claim.suspended
                    && claim.waiting.is_empty()
            })
}

fn path(v: &crate::venues::Venue, start: [f64; 3], target: SlotId) -> Option<Vec<[f64; 3]>> {
    let end = v.slots.get(target as usize)?.pos;
    let route = v.find_path(start, end);
    (route.last() == Some(&end) && route.iter().flatten().all(|n| n.is_finite())).then_some(route)
}

impl LifeSim {
    fn pickup_owner(&self, c: &Citizen) -> Option<PickupOwner> {
        let (hour, time) = self.service_clock;
        (hour.is_finite() && time.is_finite()).then(|| PickupOwner {
            walker: c.walker_id,
            household: c.profile.household_id,
            day: self.resident_date(hour, time),
        })
    }

    fn pickup_settled(&self, c: &Citizen, owner: PickupOwner) -> bool {
        self.lunch_pickups.delivered.get(&(c.id, c.active_block)) == Some(&owner)
            || self.settled_block_home(c, c.active_block, owner.day, self.service_clock.0).is_some()
    }

    /// Commission a stocked case for a room with registered, equally priced
    /// plates. The board marks the sandwich centre, not the surface beneath.
    pub fn register_lunch_pickup(
        &mut self,
        venue: VenueId,
        prep: SlotId,
        board: [f64; 3],
        servings: u32,
    ) -> Result<()> {
        let room = self.venues.get(venue).context("unknown dining room")?;
        let place = self.dining_tenant(venue).context("ambiguous pickup address")?;
        let station = room
            .slots
            .get(prep as usize)
            .context("unknown pickup station")?;
        let (price, plates) = self
            .pickup_menu(venue)
            .context("missing or mixed table prices")?;
        let (sin, cos) = station.heading.sin_cos();
        let handle = [
            station.pos[0] + 0.44 * sin,
            station.pos[1] + 0.98,
            station.pos[2] + 0.44 * cos,
        ];
        let shoulder = standing_right_shoulder(
            [station.pos[0], station.pos[2]],
            station.heading,
            room.floor_y,
        );
        ensure!(
            !self.residents_have_ticked()
                && !self.lunch_uses_pickup(venue)
                && room.id == venue
                && room.kind == VenueKind::Cafe
                && room.counter.is_none()
                && self.venues.by_building(&room.building_id) == Some(venue)
                && station.id == prep
                && station.kind == SmartSlotKind::ShelfBrowseSlot
                && station.is_free()
                && servings > 0
                && board.iter().all(|v| v.is_finite())
                && distance(board, handle) <= 0.12
                && distance(board, shoulder) <= 0.75
                && path(room, room.entrance_inside, prep).is_some()
                && plates.iter().all(|&(slot, plate)| {
                    distance(plate, board) > 0.3
                        && distance(station.pos, room.slots[slot as usize].pos) >= 0.9
                        && path(room, station.pos, slot).is_some()
                }),
            "invalid self-service case"
        );
        self.lunch_pickups.rooms.insert(
            venue,
            Case {
                place,
                prep,
                board,
                stock: servings,
                price,
                plates,
                waiting: VecDeque::new(),
            },
        );
        Ok(())
    }

    pub(crate) fn lunch_uses_pickup(&self, venue: VenueId) -> bool {
        self.lunch_pickups.rooms.contains_key(&venue)
    }

    pub(crate) fn lunch_stock(&self, venue: VenueId) -> usize {
        let Some(case) = self.lunch_pickups.rooms.get(&venue) else {
            return usize::MAX;
        };
        let reserved = self
            .lunch_pickups
            .jobs
            .values()
            .filter(|j| j.venue == venue && !j.paid)
            .count();
        (case.stock as usize).saturating_sub(reserved)
    }

    pub fn lunch_pickup_active(&self, id: CitizenId) -> bool {
        self.lunch_pickups.jobs.contains_key(&id)
    }

    fn lunch_permitted(&self, c: &Citizen, job: &Job) -> bool {
        self.dining_tenant(job.venue) == Some(job.place)
            && self.property_occupancy(c, job.place, job.venue, job.seat)
            && (job.slot == job.seat || self.property_occupancy(c, job.place, job.venue, job.slot))
    }

    pub(crate) fn lunch_delivery(&self, c: &Citizen, venue: VenueId, slot: SlotId) -> Option<u64> {
        let job = self.lunch_pickups.jobs.get(&c.id)?;
        (job.venue == venue
            && job.seat == slot
            && self.pickup_owner(c) == Some(job.owner)
            && job.block == c.active_block
            && self.lunch_permitted(c, job)
            && job.paid
            && job.stage == Stage::Releasing
            && job.elapsed >= RELEASE_S)
            .then_some(job.object?)
    }

    pub fn lunch_food(&self, id: CitizenId) -> Option<(u64, [f64; 3], bool)> {
        let job = self.lunch_pickups.jobs.get(&id)?;
        let object = job.object?;
        let item = self.interactions.get(object)?;
        if item.venue != job.venue
            || item.owner != Some(id)
            || item.reserved != Some(id)
            || item.action != Use::Carry
            || job.stage == Stage::Refund
        {
            return None;
        }
        let held = item.occupant == Some(id) && self.interactions.on_surface(object).is_none();
        if !held
            && (item.occupant.is_some() || self.interactions.on_surface(object) != Some(object + 1))
        {
            return None;
        }
        Some((object, item.point, held))
    }

    pub(crate) fn lunch_carry_pose(
        &self,
        c: &Citizen,
        origin: [f64; 2],
        pose: &mut Option<InteractionPose>,
    ) {
        let Some(job) = self.lunch_pickups.jobs.get(&c.id) else {
            return;
        };
        let Some((object, mut point, held)) = self.lunch_food(c.id) else {
            return;
        };
        if self.pickup_owner(c) != Some(job.owner) || !c.materialized || c.active_block != job.block
            || !self.lunch_permitted(c, job)
        {
            return;
        }
        let (action, weight) = match job.stage {
            Stage::Reaching if !held => {
                let Some(handle) = self.interactions.get(fixture(job.venue, job.slot)) else {
                    return;
                };
                point = arc(handle.point, point, job.elapsed / GRASP_S, 0.);
                (HandAction::Reach, 1.)
            }
            Stage::Releasing => (HandAction::Release, 1. - ease(job.elapsed / RELEASE_S)),
            _ if held => (HandAction::Grip, 1.),
            _ => return,
        };
        let target = pose.get_or_insert_default();
        let local = [
            (point[0] - origin[0]) as f32,
            point[1] as f32,
            (point[2] - origin[1]) as f32,
        ];
        target.hand = Some(HandTarget {
            point: local,
            normal: [-(c.yaw.sin() as f32), 0., -(c.yaw.cos() as f32)],
            up: [0., 1., 0.],
            left: false,
            radius_m: 0.032,
            object_id: object,
            action,
            weight: weight as f32,
        });
        let load = match job.stage {
            Stage::Lifting => ease(job.elapsed / LIFT_S),
            Stage::Walking => 1.,
            Stage::Lowering => 1. - ease(job.elapsed / LOWER_S),
            _ => 0.,
        };
        target.hand_mass_kg[1] = (0.18 * load) as f32;
        if job.stage != Stage::Walking {
            target.look_at = Some(local);
        }
    }

    pub(super) fn lunch_station(
        &mut self,
        index: usize,
        venue: VenueId,
        place: PlaceId,
    ) -> Option<(SlotId, Vec<[f64; 3]>)> {
        let c = self.citizens.get(index)?;
        let id = c.id;
        let room = self.venues.get(venue)?;
        let case = self.lunch_pickups.rooms.get(&venue)?;
        let p = self.places.get(place)?;
        let block = c.schedule.get(c.active_block)?;
        let owner = self.pickup_owner(c)?;
        if !self.enable_cafe_life
            || !self.daily_resident(id)
            || !c.materialized
            || c.profile.age_group != AgeGroup::Adult
            || c.held_prop != HeldPropKind::None
            || c.last_social.state != SocialState::None
            || self.resident_interrupted(id)
            || self.cafe_active(id)
            || self.is_boarding(id)
            || self.lunch_pickup_active(id)
            || self.pickup_settled(c, owner)
            || block.is_cashier_shift
            || (!matches!(block.place_kind, PlaceKind::Cafe | PlaceKind::Restaurant)
                && !self.budget_meal_at(c,place))
            || !matches!(p.kind, PlaceKind::Cafe | PlaceKind::Restaurant)
            || case.place != place || self.dining_tenant(venue) != Some(place)
            || room.kind != VenueKind::Cafe
            || room.counter.is_some()
            || self.lunch_stock(venue) == 0
            || self.resident_balance_cents(id)? < case.price
        {
            return None;
        }
        let (seat, plate) = case
            .plates
            .iter()
            .copied()
            .filter(|&(slot, _)| free(self, venue, slot) && self.property_station(c, place, venue, slot))
            .min_by(|a, b| {
                let cost = |slot: SlotId| {
                    distance(
                        room.slots[case.prep as usize].pos,
                        room.slots[slot as usize].pos,
                    )
                };
                cost(a.0).total_cmp(&cost(b.0)).then(a.0.cmp(&b.0))
            })?;
        let busy = !free(self, venue, case.prep) || !case.waiting.is_empty();
        let (slot, stage) = if busy {
            let wait = room
                .slots
                .iter()
                .find(|s| s.kind == SmartSlotKind::CheckoutQueueSlot && free(self, venue, s.id)
                    && self.property_station(c, place, venue, s.id))?;
            (wait.id, Stage::Waiting)
        } else {
            if !self.property_station(c, place, venue, case.prep) { return None; }
            (case.prep, Stage::Approaching)
        };
        let route = path(room, [c.pos[0], room.floor_y, c.pos[1]], slot)?;
        let job = Job {
            id,
            owner,
            place,
            venue,
            slot,
            seat,
            plate,
            block: c.active_block,
            stage,
            elapsed: 0.,
            object: None,
            paid: false,
        };
        let room = self.venues.get_mut(venue)?;
        room.slots[slot as usize].occupant = id;
        room.slots[seat as usize].occupant = id;
        if busy {
            self.lunch_pickups
                .rooms
                .get_mut(&venue)?
                .waiting
                .push_back(id);
        }
        self.lunch_pickups.jobs.insert(id, job);
        Some((slot, route))
    }

    fn lunch_job_step(&mut self, index: usize, job: &mut Job, hour: f64, dt: f64) -> Option<bool> {
        let c = &self.citizens[index];
        let id = job.id;
        let venue = job.venue;
        let room = self.venues.get(venue)?;
        let case = self.lunch_pickups.rooms.get(&venue)?;
        let CitizenLeg::InVenue {
            venue_id,
            place_id,
            slot_id,
            stage,
            nav_idx,
            ref nav_path,
            ..
        } = c.leg
        else {
            return None;
        };
        if !self.enable_cafe_life
            || !c.materialized
            || !self.daily_resident(id)
            || c.active_block != job.block
            || self.pickup_owner(c) != Some(job.owner)
            || venue_id != venue
            || place_id != job.place
            || slot_id != Some(job.slot)
            || !self.lunch_permitted(c, job)
            || self.after_exit.contains_key(&id)
            || room.kind != VenueKind::Cafe
            || room.counter.is_some()
            || !self
                .places
                .get(job.place)
                .is_some_and(|p| case.place == job.place && p.is_open(hour))
            || !room
                .slots
                .get(job.seat as usize)
                .is_some_and(|s| s.occupant == id)
            || !room
                .slots
                .get(job.slot as usize)
                .is_some_and(|s| s.occupant == id)
            || self.is_boarding(id)
            || self.cafe_active(id)
        {
            return None;
        }
        if job.stage == Stage::Releasing
            && job.elapsed >= RELEASE_S
            && self
                .table_meal(id)
                .is_some_and(|cue| cue.served && cue.paid && Some(cue.object) == job.object)
        {
            return Some(false);
        }
        let claim = self.interactions.get(fixture(venue, job.slot))?;
        if claim.occupant != Some(id) || claim.reserved != Some(id) || claim.venue != venue {
            return None;
        }
        if claim.suspended
            || self.resident_interrupted(id)
            || c.last_social.state != SocialState::None
        {
            return Some(true);
        }
        if c.held_prop != HeldPropKind::None
            || self.interactions.contacts().any(|other| {
                other.id != claim.id
                    && other.id != fixture(venue, job.seat)
                    && !job
                        .object
                        .is_some_and(|k| other.id == k || other.id == k + 1)
                    && (other.occupant == Some(id)
                        || other.reserved == Some(id)
                        || other.owner == Some(id)
                        || other.waiting.contains(&id))
            })
        {
            return None;
        }
        let mark = &room.slots[job.slot as usize];
        let at = [c.pos[0], room.floor_y, c.pos[1]];
        let arrived = nav_idx >= nav_path.len()
            && c.speed.abs() <= 0.08
            && distance(at, mark.pos) <= 0.08
            && (c.yaw - mark.heading).cos() >= 0.98;
        let grip = self.kitchen_grip(c, venue)?;
        let board = case.board;
        let floor = room.floor_y;
        let shoulder = standing_right_shoulder(c.pos, c.yaw, floor);
        let elapsed = job.elapsed + dt;
        match job.stage {
            Stage::Waiting => {
                if stage != VenueStage::LeisureSeat || elapsed >= WAIT_S {
                    return None;
                }
                job.elapsed = elapsed;
                if arrived
                    && (job.elapsed / RETRY_S).floor() > ((job.elapsed - dt) / RETRY_S).floor()
                    && case.waiting.front() == Some(&id)
                    && free(self, venue, case.prep)
                {
                    let prep = case.prep;
                    if !self.property_station(c, job.place, venue, prep) { return None; }
                    let route = path(room, at, prep)?;
                    self.lunch_pickups
                        .rooms
                        .get_mut(&venue)?
                        .waiting
                        .pop_front();
                    self.lunch_transfer(index, job, prep, route, Stage::Approaching);
                }
            }
            Stage::Approaching | Stage::Reaching | Stage::Lifting => {
                if stage != VenueStage::LeisureSeat
                    || claim.action != Use::Handle
                    || job.slot != case.prep
                {
                    return None;
                }
                if !arrived {
                    return (job.stage == Stage::Approaching).then_some(true);
                }
                if job.stage == Stage::Approaching {
                    if self
                        .interaction_pose(c, [0.; 2])
                        .and_then(|p| p.hand)
                        .is_none_or(|hand| hand.object_id != claim.id || hand.weight <= 0.)
                    {
                        return None;
                    }
                    job.object = Some(self.prepare_kitchen_food(id, venue, board, shoulder)?);
                    job.stage = Stage::Reaching;
                    job.elapsed = 0.;
                } else if job.stage == Stage::Reaching {
                    job.elapsed = elapsed;
                    if elapsed >= GRASP_S {
                        let object = job.object?;
                        let price = case.price;
                        if self.pickup_settled(c, job.owner)
                            || (!matches!(c.schedule.get(job.block).map(|b| b.place_kind),
                                    Some(PlaceKind::Cafe | PlaceKind::Restaurant))
                                && !self.budget_meal_at(c, job.place))
                            || case.stock == 0
                            || path(room, at, job.seat).is_none()
                            || !self.take_kitchen_food(id, venue, object, board, shoulder)
                            || !self.buy_table_meal(index, price)
                        {
                            return None;
                        }
                        self.lunch_pickups.rooms.get_mut(&venue)?.stock -= 1;
                        job.paid = true;
                        job.stage = Stage::Lifting;
                        job.elapsed = 0.;
                    }
                } else {
                    let point = arc(board, grip, elapsed / LIFT_S, 0.085);
                    if !self.move_kitchen_food(id, venue, job.object?, point) {
                        return None;
                    }
                    job.elapsed = elapsed;
                    if elapsed >= LIFT_S {
                        let seat = job.seat;
                        let route = path(self.venues.get(venue)?, at, seat)?;
                        self.lunch_transfer(index, job, seat, route, Stage::Walking);
                    }
                }
            }
            Stage::Walking => {
                if !matches!(
                    stage,
                    VenueStage::LeisureSeat | VenueStage::CafeSitDown | VenueStage::CafeSeated
                ) || !self.move_kitchen_food(id, venue, job.object?, grip)
                {
                    return None;
                }
                if stage == VenueStage::CafeSeated && arrived {
                    job.stage = Stage::Lowering;
                    job.elapsed = 0.;
                }
            }
            Stage::Lowering => {
                if !arrived || stage != VenueStage::CafeSeated {
                    return None;
                }
                let point = arc(grip, job.plate, elapsed / LOWER_S, 0.08);
                let shoulder = [
                    c.pos[0] - 0.18 * c.yaw.cos(),
                    floor + 1.03,
                    c.pos[1] + 0.18 * c.yaw.sin(),
                ];
                if !self.move_kitchen_food(id, venue, job.object?, point) {
                    return None;
                }
                job.elapsed = elapsed;
                if elapsed >= LOWER_S {
                    if !self.place_kitchen_food(id, venue, job.object?, job.plate, shoulder) {
                        return None;
                    }
                    job.stage = Stage::Releasing;
                    job.elapsed = 0.;
                }
            }
            Stage::Releasing => {
                if stage != VenueStage::CafeSeated
                    || !arrived
                    || job.elapsed >= RELEASE_S
                    || self.kitchen_food_contact(id, venue, job.object?) != Some((job.plate, false))
                {
                    return None;
                }
                job.elapsed = elapsed;
            }
            Stage::Refund => return None,
        }
        Some(true)
    }

    fn lunch_transfer(
        &mut self,
        index: usize,
        job: &mut Job,
        slot: SlotId,
        route: Vec<[f64; 3]>,
        stage: Stage,
    ) {
        let room = self.venues.get_mut(job.venue).unwrap();
        room.slots[slot as usize].occupant = job.id;
        room.release_slot(job.slot, job.id);
        job.stage = stage;
        job.slot = slot;
        job.elapsed = 0.;
        self.citizens[index].leg = CitizenLeg::InVenue {
            venue_id: job.venue,
            place_id: job.place,
            stage: VenueStage::LeisureSeat,
            nav_path: route,
            nav_idx: 0,
            slot_id: Some(slot),
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
    }

    fn step_lunch_job(&mut self, job: &mut Job, hour: f64, dt: f64) -> bool {
        let index = self
            .citizens
            .iter()
            .position(|c| c.id == job.id && c.walker_id == job.owner.walker
                && c.profile.household_id == job.owner.household);
        if let Some(result) = index.and_then(|i| self.lunch_job_step(i, job, hour, dt)) {
            if !result {
                // Only handoff returns Some(false). Prune stale days and
                // recycled accounts here, never on each movement tick.
                let mut delivered = std::mem::take(&mut self.lunch_pickups.delivered);
                delivered.retain(|&(id, _), prior| {
                    prior.day == job.owner.day && self.daily_resident(id)
                        && (id != job.id || *prior == job.owner)
                });
                delivered.insert((job.id, job.block), job.owner);
                self.lunch_pickups.delivered = delivered;
            }
            return result;
        }
        // A failed handoff cannot lose an already paid serving. Leave a
        // blocked refund attached to the original identity until it settles.
        if job.paid {
            let price = self.lunch_pickups.rooms[&job.venue].price;
            if !index.is_some_and(|i| self.transact_resident(i, i64::from(price))) {
                job.stage = Stage::Refund;
                return true;
            }
            self.lunch_pickups.rooms.get_mut(&job.venue).unwrap().stock += 1;
        }
        if let Some(object) = job.object {
            self.discard_kitchen_food(job.id, job.venue, object);
        }
        self.lunch_pickups
            .rooms
            .get_mut(&job.venue)
            .unwrap()
            .waiting
            .retain(|&id| id != job.id);
        if let Some(room) = self.venues.get_mut(job.venue) {
            room.release_slot(job.slot, job.id);
            room.release_slot(job.seat, job.id);
            // Interrupted service can finish after the normal contact pass.
            // Retire this guest's intent and physical reservation together.
            self.interactions.release(job.id, fixture(job.venue, job.slot));
            self.interactions.release(job.id, fixture(job.venue, job.seat));
            self.interactions.sync_venue(room);
        }
        if let Some(i) = index
            && let CitizenLeg::InVenue {
                venue_id,
                slot_id,
                stage,
                nav_path,
                nav_idx,
                dwell_s,
                ..
            } = &mut self.citizens[i].leg
            && *venue_id == job.venue
            && *slot_id == Some(job.slot)
        {
            *stage = VenueStage::LeisureSeat;
            *slot_id = None;
            nav_path.clear();
            *nav_idx = 0;
            *dwell_s = RETRY_S;
        }
        false
    }

    pub(super) fn step_lunch_pickups(&mut self, hour: f64, time: f64, dt: f64) {
        if self.lunch_pickups.jobs.is_empty()
            || !hour.is_finite()
            || !time.is_finite()
            || !dt.is_finite()
            || dt <= 0.
        {
            return;
        }
        let mut jobs = std::mem::take(&mut self.lunch_pickups.jobs);
        jobs.retain(|_, job| self.step_lunch_job(job, hour, dt.min(0.1)));
        self.lunch_pickups.jobs = jobs;
    }
}
