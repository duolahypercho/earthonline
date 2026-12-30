//! A resident can prepare food from a delivered basket in their own home.
//! The room owns navigation and hands. Only an engaged serving consumes stock.
use super::*;
use crate::interaction::{HandAction, HandTarget, InteractionPose, Use, fixture};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, VecDeque};

#[cfg(test)]
pub(super) mod tests;

const PREP_LIMIT: f64 = 120.;
const SCAN_S: f64 = 3.;
const MIN_WINDOW_S: f64 = 540.;
const GRASP_S: f64 = 0.55;
const LIFT_S: f64 = 1.2;
const LOWER_S: f64 = 1.25;
const RELEASE_S: f64 = 0.65;

#[derive(Debug, Clone, Copy)]
struct Carry {
    board: [f64; 3],
    plate: [f64; 3],
}

#[derive(Debug, Clone, Copy)]
struct Food {
    object: u64,
    elapsed: f64,
}

#[derive(Debug, Clone, Copy)]
struct Room {
    bed: SlotId,
    prep: SlotId,
    seat: SlotId,
    carry: Option<Carry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    ToBoard,
    Preparing,
    PickingUp,
    ToChair,
    SettingDown,
    Releasing,
    Eating,
    Returning,
}

#[derive(Debug, Clone, Copy)]
struct Job {
    id: CitizenId,
    walker: u32,
    home: PlaceId,
    venue: VenueId,
    room: Room,
    started: f64,
    contact: f64,
    prep_seconds: f64,
    stage: Stage,
    food: Option<Food>,
}

#[derive(Default)]
pub(super) struct Kitchens {
    rooms: BTreeMap<VenueId, Room>,
    active: BTreeMap<CitizenId, Job>,
    next_scan: f64,
    events: VecDeque<serde_json::Value>,
}

fn time_until_departure(c: &Citizen, hour: f64) -> Option<(f64, PlaceKind)> {
    let h = hour.rem_euclid(24.);
    c.schedule
        .iter()
        .filter(|b| b.place_id != c.home_place || b.is_cashier_shift || b.is_dog_walk)
        .map(|b| ((b.start_hour - h).rem_euclid(24.) * 3600., b.place_kind))
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

fn appetite(c: &Citizen, hour: f64, hunger: f32, satiety_s: f64) -> bool {
    let h = hour.rem_euclid(24.);
    let rest = c.rest_hours();
    if h < rest.breakfast
        || h >= rest.bedtime.min(22.5) && rest.bedtime >= 12.
        || h >= 22.5
        || !(hunger >= 0.55)
        || satiety_s > 0.
    {
        return false;
    }
    let regular = h < 9.5 || (11.5..14.).contains(&h) || (17. ..21.5).contains(&h);
    if !regular && hunger < 0.85 {
        return false;
    }
    if let Some((seconds, kind)) = time_until_departure(c, h) {
        if seconds < MIN_WINDOW_S {
            return false;
        }
        if matches!(kind, PlaceKind::Cafe | PlaceKind::Restaurant) && seconds < 2.5 * 3600. {
            return false;
        }
    }
    true
}

fn home_occupant(c: &Citizen, venue: VenueId, slot: SlotId) -> bool {
    matches!(&c.leg,CitizenLeg::InVenue{
        venue_id,place_id,stage:VenueStage::HomeRest,slot_id:Some(s),nav_path,nav_idx,..
    } if *venue_id==venue && *place_id==c.home_place && *s==slot && *nav_idx>=nav_path.len())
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

fn blend(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let t = ease(t);
    if t == 1. {
        return b;
    }
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}

fn free(life: &LifeSim, venue: VenueId, slot: SlotId) -> bool {
    life.venues
        .get(venue)
        .and_then(|v| v.slots.get(slot as usize))
        .is_some_and(|s| s.id == slot && s.is_free())
        && life.interactions.get(fixture(venue, slot)).is_none_or(|t| {
            !t.suspended
                && t.reserved.is_none()
                && t.occupant.is_none()
                && t.owner.is_none()
                && t.waiting.is_empty()
        })
}

// Reserve before releasing the previous mark. A full kitchen is a reason
// to wait, not permission to displace another person or cross a table.
fn approach(life: &mut LifeSim, index: usize, venue: VenueId, target: SlotId) -> bool {
    let c = &life.citizens[index];
    let CitizenLeg::InVenue {
        venue_id,
        place_id,
        slot_id: old,
        stage: VenueStage::HomeRest,
        ..
    } = c.leg
    else {
        return false;
    };
    if venue_id != venue || place_id != c.home_place || !free(life, venue, target)
        || !life.property_station(c, place_id, venue, target)
    {
        return false;
    }
    let Some(v) = life.venues.get_mut(venue) else {
        return false;
    };
    let pos = v.slots[target as usize].pos;
    let path = v.find_path([c.pos[0], v.floor_y, c.pos[1]], pos);
    if path.is_empty() || path.last() != Some(&pos) {
        return false;
    }
    let kind = v.slots[target as usize].kind;
    let nth = v.slots[..target as usize]
        .iter()
        .filter(|s| s.kind == kind && s.is_free())
        .count();
    let Some(chosen) = v.claim_free_slot(kind, c.id, nth) else {
        return false;
    };
    if chosen != target {
        v.release_slot(chosen, c.id);
        return false;
    }
    if let Some(previous) = old {
        v.release_slot(previous, c.id)
    }
    life.citizens[index].leg = CitizenLeg::InVenue {
        venue_id: venue,
        place_id,
        stage: VenueStage::HomeRest,
        nav_path: path,
        nav_idx: 0,
        slot_id: Some(target),
        dwell_s: 0.,
        shelves_left: 0,
        checkout_lane: None,
    };
    true
}

impl LifeSim {
    /// The public schedule continues to own the resident's next departure.
    pub fn register_kitchen(
        &mut self,
        venue: VenueId,
        prep: SlotId,
        seat: SlotId,
        plate: [f64; 3],
    ) -> Result<()> {
        let v = self.venues.get(venue).context("unknown home")?;
        let bed = v
            .slots
            .iter()
            .find(|s| s.kind == SmartSlotKind::HomeBed)
            .context("home has no rest mark")?;
        let board = v
            .slots
            .get(prep as usize)
            .context("unknown preparation station")?;
        ensure!(
            v.kind == VenueKind::House
                && v.counter.is_none()
                && v.id == venue
                && !self.kitchens.rooms.contains_key(&venue)
                && prep != seat
                && board.kind == SmartSlotKind::ShelfBrowseSlot
                && board.id == prep
                && board.pos.iter().all(|v| v.is_finite())
                && board.heading.is_finite(),
            "invalid kitchen"
        );
        let chair = v.slots.get(seat as usize).context("unknown chair")?;
        ensure!(
            chair.kind == SmartSlotKind::CafeSeat
                && chair.id == seat
                && [bed.pos, board.pos, chair.pos]
                    .into_iter()
                    .all(|p| p.into_iter().all(f64::is_finite))
                && [
                    (bed.pos, board.pos),
                    (board.pos, chair.pos),
                    (chair.pos, bed.pos)
                ]
                .into_iter()
                .all(|(a, b)| (a[0] - b[0]).hypot(a[2] - b[2]) >= 0.6
                    && v.find_path(a, b).last() == Some(&b)),
            "unconnected or overlapping kitchen marks"
        );
        let room = Room {
            bed: bed.id,
            prep,
            seat,
            carry: None,
        };
        self.register_home_meal(venue, seat, plate)?;
        self.kitchens.rooms.insert(venue, room);
        Ok(())
    }

    /// The board and plate are the food's world-space grip centres, including
    /// its half thickness. Validate the board against the real prep station
    /// before registering either end of the trip.
    pub fn register_kitchen_carry(
        &mut self,
        venue: VenueId,
        prep: SlotId,
        seat: SlotId,
        board: [f64; 3],
        plate: [f64; 3],
    ) -> Result<()> {
        let v = self.venues.get(venue).context("unknown home")?;
        let station = v
            .slots
            .get(prep as usize)
            .context("unknown preparation station")?;
        let (sin, cos) = station.heading.sin_cos();
        let handle = [
            station.pos[0] + 0.44 * sin,
            station.pos[1] + 0.98,
            station.pos[2] + 0.44 * cos,
        ];
        let shoulder =
            standing_right_shoulder([station.pos[0], station.pos[2]], station.heading, v.floor_y);
        ensure!(
            board.iter().all(|n| n.is_finite())
                && distance(board, handle) <= 0.12
                && distance(board, shoulder) <= 0.75
                && distance(board, plate) > 0.3,
            "unreachable or misplaced preparation grip"
        );
        self.register_kitchen(venue, prep, seat, plate)?;
        self.kitchens.rooms.get_mut(&venue).unwrap().carry = Some(Carry { board, plate });
        Ok(())
    }

    /// Bind a newly loaded indoor resident to the home rest mark before
    /// the first published step. Never reposition an active resident.
    pub fn settle_household(&mut self, id: CitizenId) -> Result<()> {
        ensure!(
            !self.residents_have_ticked()
                && self.daily_resident(id)
                && self.household(id).is_some_and(|r| !r.carrying),
            "household not at rest"
        );
        let i = self
            .citizens
            .iter()
            .position(|c| c.id == id)
            .context("missing resident")?;
        let c = &self.citizens[i];
        let p = self.places.get(c.home_place).context("missing home")?;
        ensure!(
            p.kind == PlaceKind::Home
                && matches!(c.leg,CitizenLeg::InsidePortal{place_id,macro_dest:None,..} if place_id==c.home_place)
                && (c.pos[0] - p.door.pos[0]).hypot(c.pos[1] - p.door.pos[1]) <= 0.10
                && c.held_prop == HeldPropKind::None,
            "resident is not inside their home"
        );
        let venue = self
            .venues
            .by_building(&p.building_id)
            .context("missing home room")?;
        let room = *self
            .kitchens
            .rooms
            .get(&venue)
            .context("kitchen not registered")?;
        ensure!(free(self, venue, room.bed) && self.property_station(c, c.home_place, venue, room.bed),
            "home rest mark unavailable");
        let v = self.venues.get_mut(venue).unwrap();
        let bed = &mut v.slots[room.bed as usize];
        bed.occupant = id;
        let c = &mut self.citizens[i];
        c.pos = [bed.pos[0], bed.pos[2]];
        c.y = v.floor_y;
        c.yaw = bed.heading;
        c.speed = 0.;
        c.leg = CitizenLeg::InVenue {
            venue_id: venue,
            place_id: c.home_place,
            stage: VenueStage::HomeRest,
            nav_path: vec![bed.pos],
            nav_idx: 1,
            slot_id: Some(room.bed),
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        self.resume_household_bed(id);
        Ok(())
    }

    pub(super) fn has_household_kitchen(&self, venue: VenueId) -> bool {
        self.kitchens.rooms.contains_key(&venue)
    }

    pub(super) fn kitchen_station(&self, venue: VenueId, slot: SlotId) -> bool {
        self.kitchens
            .rooms
            .get(&venue)
            .is_some_and(|r| r.seat == slot || r.prep == slot)
    }
    pub(crate) fn prepared_serving(&self, c: &Citizen, venue: VenueId, slot: SlotId) -> bool {
        !self.kitchen_station(venue, slot)
            || self.kitchens.active.get(&c.id).is_some_and(|j| {
                (if j.room.carry.is_some() {
                    j.stage == Stage::Releasing && j.food.is_some_and(|f| f.elapsed >= RELEASE_S)
                } else {
                    j.stage == Stage::ToChair
                }) && j.home == c.home_place
                    && j.walker == c.walker_id
                    && j.venue == venue
                    && j.room.seat == slot
                    && self.property_occupancy(c, j.home, venue, slot)
                    && j.contact >= j.prep_seconds
            })
    }

    pub(crate) fn kitchen_uses_carry(&self, venue: VenueId, slot: SlotId) -> bool {
        self.kitchens
            .rooms
            .get(&venue)
            .is_some_and(|r| r.seat == slot && r.carry.is_some())
    }

    pub(crate) fn kitchen_delivery(
        &self,
        c: &Citizen,
        venue: VenueId,
        slot: SlotId,
    ) -> Option<u64> {
        let job = self.kitchens.active.get(&c.id)?;
        (self.prepared_serving(c, venue, slot) && self.kitchen_uses_carry(venue, slot))
            .then_some(job.food?.object)
    }

    /// The live serving before table adoption. The point is world-space,
    /// including when it rests on the board or plate.
    pub fn kitchen_food(&self, id: CitizenId) -> Option<(u64, [f64; 3], bool)> {
        let job = self.kitchens.active.get(&id)?;
        let food = job.food?;
        let (point, held) = self.kitchen_food_contact(id, job.venue, food.object)?;
        Some((food.object, point, held))
    }

    pub(crate) fn kitchen_carry_pose(
        &self,
        c: &Citizen,
        origin: [f64; 2],
        pose: &mut Option<InteractionPose>,
    ) {
        let Some(job) = self.kitchens.active.get(&c.id) else {
            return;
        };
        let Some(food) = job.food else { return };
        if c.walker_id != job.walker || c.home_place != job.home || !c.materialized
            || !self.kitchen_permitted(c, *job)
        {
            return;
        }
        let Some((object, mut point, held)) = self.kitchen_food(c.id) else {
            return;
        };
        let (action, weight) = match job.stage {
            Stage::PickingUp if !held => {
                let Some(handle) = self.interactions.get(fixture(job.venue, job.room.prep)) else {
                    return;
                };
                point = blend(handle.point, point, food.elapsed / GRASP_S);
                (HandAction::Reach, 1.)
            }
            Stage::Releasing => (HandAction::Release, 1. - ease(food.elapsed / RELEASE_S)),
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
        if held {
            let load = match job.stage {
                Stage::PickingUp => ease((food.elapsed - GRASP_S) / LIFT_S),
                Stage::SettingDown => 1. - ease(food.elapsed / LOWER_S),
                _ => 1.,
            };
            target.hand_mass_kg[1] = (0.18 * load) as f32;
        }
        if job.stage != Stage::ToChair {
            target.look_at = Some(local);
        }
    }

    pub fn kitchen_action(&self, id: CitizenId) -> Option<&'static str> {
        Some(match self.kitchens.active.get(&id)?.stage {
            Stage::ToBoard => "approaching counter",
            Stage::Preparing | Stage::PickingUp => "preparing food",
            Stage::ToChair | Stage::SettingDown | Stage::Releasing => "going to table",
            Stage::Eating => "home meal",
            Stage::Returning => "leaving table",
        })
    }
    pub fn take_kitchen_events(&mut self) -> Vec<serde_json::Value> {
        self.kitchens.events.drain(..).collect()
    }

    fn kitchen_event(&mut self, job: Job, time: f64, what: &'static str) {
        let h = self.household(job.id);
        let hunger = self.daily_drives(job.id).map(|d| d.hunger);
        let log = &mut self.kitchens.events;
        if log.len() == 128 {
            log.pop_front();
        }
        log.push_back(
            serde_json::json!({"event":what,"citizen":job.id,"time":time,
            "place":job.home,"source":"needs","hunger":hunger,"pantry":h.map(|v|v.pantry),
            "prep_s":job.contact,"required_s":job.prep_seconds}),
        );
    }

    // The next-departure timer wraps at midnight. During a flexible
    // departure the dining block is already due, even while the resident
    // is still at home on the preceding block. Only a home choice already
    // applied to this block can override the scheduled dining destination.
    fn dining_commitment(&self, net: &Network, index: usize, hour: f64, time: f64) -> bool {
        let c = &self.citizens[index];
        let due = active_schedule_block(&c.schedule, hour);
        c.schedule.get(due).is_some_and(|b| {
            b.place_id != c.home_place
                && matches!(b.place_kind, PlaceKind::Restaurant | PlaceKind::Cafe)
                && (due != c.active_block
                    || self.active_outing(net, index, hour, time) != Some(c.home_place))
        })
    }

    fn begin_kitchen(
        &mut self,
        net: &Network,
        index: usize,
        hour: f64,
        time: f64,
    ) -> Option<Job> {
        let c = &self.citizens[index];
        let id = c.id;
        let CitizenLeg::InVenue {
            venue_id: venue,
            place_id,
            ..
        } = c.leg
        else {
            return None;
        };
        let room = *self.kitchens.rooms.get(&venue)?;
        let drives = self.daily_drives(id)?;
        let breakfast = if appetite(c, hour, drives.hunger, self.household(id)?.satiety_s) {
            None
        } else {
            Some(self.shift_meals.breakfast(self, index, hour, time)?)
        };
        if c.home_place != place_id
            || !c.materialized
            || !home_occupant(c, venue, room.bed)
            || !self.property_occupancy(c, place_id, venue, room.bed)
            || !self.property_station(c, place_id, venue, room.seat)
            || self.dining_commitment(net, index, hour, time)
            || c.held_prop != HeldPropKind::None
            || c.last_social.state != SocialState::None
            || self.household(id)?.pantry == 0
            || self.resident_interrupted(id)
            || self.is_boarding(id)
            || self.after_exit.contains_key(&id)
            || self.meal_in_progress(id)
            || !free(self, venue, room.seat)
        {
            return None;
        }
        let job = Job {
            id,
            walker: c.walker_id,
            home: place_id,
            room,
            venue,
            started: time,
            contact: 0.,
            prep_seconds: 24. + 28. * f64::from(c.personality.patience),
            stage: Stage::ToBoard,
            food: None,
        };
        if !approach(self, index, venue, room.prep) {
            return None;
        }
        if let Some(token) = breakfast {
            self.shift_meals.started(token);
            self.kitchen_event(job, time, "shift_breakfast");
        }
        self.kitchen_event(job, time, "kitchen_start");
        Some(job)
    }
    fn step_delivery(&mut self, index: usize, mut job: Job, time: f64, dt: f64) -> Option<Job> {
        let c = &self.citizens[index];
        let id = c.id;
        let venue = job.venue;
        let carry = job.room.carry?;
        let mut food = job.food?;
        let object = food.object;
        let floor = self.venues.get(venue)?.floor_y;
        let grip = self.kitchen_grip(c, venue)?;
        let stage = match c.leg {
            CitizenLeg::InVenue { stage, .. } => stage,
            _ => return None,
        };
        let (_, held) = self.kitchen_food_contact(id, venue, object)?;
        let age = food.elapsed + dt.min(0.1);
        match job.stage {
            Stage::PickingUp => {
                if !home_occupant(c, venue, job.room.prep) || time - job.started >= PREP_LIMIT {
                    return None;
                }
                if age >= GRASP_S && !held {
                    let shoulder = standing_right_shoulder(c.pos, c.yaw, floor);
                    if !self.take_kitchen_food(id, venue, object, carry.board, shoulder) {
                        return None;
                    }
                }
                if age >= GRASP_S {
                    let t = (age - GRASP_S) / LIFT_S;
                    let mut point = blend(carry.board, grip, t);
                    point[1] += 0.085 * 4. * ease(t) * (1. - ease(t));
                    if !self.move_kitchen_food(id, venue, object, point) {
                        return None;
                    }
                }
                food.elapsed = age;
                if age >= GRASP_S + LIFT_S && approach(self, index, venue, job.room.seat) {
                    job.stage = Stage::ToChair;
                    food.elapsed = 0.;
                    self.kitchen_event(job, time, "kitchen_ready");
                }
            }
            Stage::ToChair => {
                if !matches!(
                    stage,
                    VenueStage::HomeRest | VenueStage::CafeSitDown | VenueStage::CafeSeated
                ) || !self.move_kitchen_food(id, venue, object, grip)
                {
                    return None;
                }
                if stage == VenueStage::CafeSeated {
                    job.stage = Stage::SettingDown;
                    food.elapsed = 0.;
                }
            }
            Stage::SettingDown => {
                if stage != VenueStage::CafeSeated {
                    return None;
                }
                let t = age / LOWER_S;
                let mut point = blend(grip, carry.plate, t);
                point[1] += 0.08 * 4. * ease(t) * (1. - ease(t));
                let shoulder = [
                    c.pos[0] - 0.18 * c.yaw.cos(),
                    floor + 1.03,
                    c.pos[1] + 0.18 * c.yaw.sin(),
                ];
                if !self.move_kitchen_food(id, venue, object, point) {
                    return None;
                }
                food.elapsed = age;
                if age >= LOWER_S {
                    if !self.place_kitchen_food(id, venue, object, carry.plate, shoulder) {
                        return None;
                    }
                    job.stage = Stage::Releasing;
                    food.elapsed = 0.;
                }
            }
            Stage::Releasing => {
                if held || stage != VenueStage::CafeSeated || food.elapsed >= RELEASE_S {
                    return None;
                }
                food.elapsed = age;
            }
            _ => return None,
        }
        job.food = Some(food);
        Some(job)
    }

    fn kitchen_permitted(&self, c: &Citizen, job: Job) -> bool {
        // Keep the intended dining place authorized during preparation,
        // but don't require the released board after the serving leaves it.
        if matches!(job.stage, Stage::ToBoard | Stage::Preparing | Stage::PickingUp) {
            self.property_occupancy(c, job.home, job.venue, job.room.prep)
                && self.property_station(c, job.home, job.venue, job.room.seat)
        } else {
            self.property_occupancy(c, job.home, job.venue, job.room.seat)
        }
    }

    fn step_kitchen_job(&mut self, index: usize, mut job: Job, time: f64, dt: f64) -> Option<Job> {
        let c = self.citizens.get(index)?;
        let id = c.id;
        let (position, yaw) = (c.pos, c.yaw);
        let CitizenLeg::InVenue {
            venue_id,
            place_id,
            stage,
            slot_id,
            ..
        } = c.leg
        else {
            return None;
        };
        if c.walker_id != job.walker
            || id != job.id
            || c.home_place != job.home
            || job.started > time
            || venue_id != job.venue
            || place_id != job.home
            || self.after_exit.contains_key(&id)
            || !c.materialized
        {
            return None;
        }
        if job.stage != Stage::Returning && !self.kitchen_permitted(c, job) {
            return None;
        }
        if let Some(food) = job.food {
            let slot = if job.stage == Stage::PickingUp {
                job.room.prep
            } else {
                job.room.seat
            };
            let claim = self.interactions.get(fixture(venue_id, slot))?;
            if slot_id != Some(slot)
                || !self
                    .venues
                    .get(venue_id)?
                    .slots
                    .get(slot as usize)
                    .is_some_and(|s| s.occupant == id)
                || claim.occupant != Some(id)
                || claim.reserved != Some(id)
                || claim.suspended
                || !self.daily_resident(id)
                || self.resident_interrupted(id)
                || c.held_prop != HeldPropKind::None
                || c.last_social.state != SocialState::None
                || self.is_boarding(id)
                || time - job.started > 660.
                || self.household(id).is_none()
            {
                return None;
            }
            if job.stage == Stage::Releasing && food.elapsed >= RELEASE_S {
                let cue = self.table_meal(id)?;
                if !cue.home || !cue.served || cue.object != food.object {
                    return None;
                }
                job.food = None;
                job.stage = Stage::Eating;
                self.kitchen_event(job, time, "kitchen_served");
                return Some(job);
            }
            if self.household(id)?.pantry == 0 {
                return None;
            }
            return self.step_delivery(index, job, time, dt);
        }
        match job.stage {
            Stage::ToBoard | Stage::Preparing => {
                if stage != VenueStage::HomeRest || slot_id != Some(job.room.prep) {
                    return None;
                }
                if time - job.started >= PREP_LIMIT || self.household(id)?.pantry == 0 {
                    if approach(self, index, venue_id, job.room.bed) {
                        self.kitchen_event(job, time, "kitchen_paused");
                        return None;
                    }
                } else if home_occupant(c, venue_id, job.room.prep)
                    && !self.resident_interrupted(id)
                    && let Some(hand) = self.interaction_pose(c, [0., 0.]).and_then(|p| p.hand)
                    && hand.object_id == fixture(venue_id, job.room.prep)
                    && hand.weight > 0.
                    && self.interactions.get(hand.object_id).is_some_and(|s| {
                        s.action == Use::Handle && s.occupant == Some(id) && !s.suspended
                    })
                {
                    if job.stage == Stage::ToBoard {
                        job.stage = Stage::Preparing;
                        self.kitchen_event(job, time, "kitchen_contact");
                    }
                    job.contact += dt.min(0.1);
                    if job.contact >= job.prep_seconds {
                        if let Some(carry) = job.room.carry {
                            let shoulder = standing_right_shoulder(
                                position,
                                yaw,
                                self.venues.get(venue_id)?.floor_y,
                            );
                            if free(self, venue_id, job.room.seat)
                                && let Some(object) =
                                    self.prepare_kitchen_food(id, venue_id, carry.board, shoulder)
                            {
                                job.stage = Stage::PickingUp;
                                job.food = Some(Food {
                                    object,
                                    elapsed: 0.,
                                });
                            }
                        } else if approach(self, index, job.venue, job.room.seat) {
                            job.stage = Stage::ToChair;
                            self.kitchen_event(job, time, "kitchen_ready");
                        }
                    }
                }
            }
            Stage::ToChair | Stage::Eating => {
                if slot_id != Some(job.room.seat)
                    || !matches!(
                        stage,
                        VenueStage::HomeRest | VenueStage::CafeSitDown | VenueStage::CafeSeated
                    )
                {
                    return None;
                }
                if stage == VenueStage::CafeSeated {
                    let serving = self.table_meal(id);
                    if job.stage == Stage::ToChair
                        && serving.is_some_and(|cue| cue.home && cue.served)
                    {
                        job.stage = Stage::Eating;
                        self.kitchen_event(job, time, "kitchen_served");
                    }
                    if serving.is_some_and(|cue| cue.done || cue.unavailable || !cue.served)
                        || (time - job.started > 660. && !self.meal_in_progress(id))
                    {
                        // Only this rise returns to another point inside the house.
                        // An actual trip always retains the scheduled exit.
                        if crate::cafe_life::rise(&mut self.citizens[index].leg) {
                            job.stage = Stage::Returning;
                            let event = if serving.is_some_and(|v| v.done && v.home && v.eaten == 3)
                            {
                                "kitchen_finished"
                            } else {
                                "kitchen_interrupted"
                            };
                            self.kitchen_event(job, time, event);
                        }
                    }
                }
            }
            Stage::Returning => {
                if stage == VenueStage::ExitVenue {
                    let c = &mut self.citizens[index];
                    c.leg = CitizenLeg::InVenue {
                        venue_id,
                        place_id,
                        stage: VenueStage::HomeRest,
                        nav_path: Vec::new(),
                        nav_idx: 0,
                        slot_id: None,
                        dwell_s: 0.,
                        shelves_left: 0,
                        checkout_lane: None,
                    };
                    self.kitchen_event(job, time, "kitchen_return");
                    return None;
                }
                if stage != VenueStage::CafeStandUp {
                    return None;
                }
            }
            Stage::PickingUp | Stage::SettingDown | Stage::Releasing => return None,
        };
        Some(job)
    }
    fn after_dinner(&mut self, net: &Network, index: usize, hour: f64, time: f64) -> bool {
        let c = &self.citizens[index];
        let CitizenLeg::InVenue {
            place_id,
            stage: VenueStage::CafeSeated,
            ..
        } = c.leg
        else {
            return false;
        };
        if c.home_place == place_id
            || c.held_prop != HeldPropKind::None
            || c.last_social.state != SocialState::None
            || self.dialogue.is_citizen_speaking(c.id, time)
            || self.resident_interrupted(c.id)
            || self.after_exit.contains_key(&c.id)
            || !c.schedule.get(c.active_block).is_some_and(|b| {
                matches!(b.place_kind, PlaceKind::Cafe | PlaceKind::Restaurant)
                    && !b.is_cashier_shift
            })
            || !c.schedule.get(c.active_block + 1).is_some_and(|b| {
                b.place_id == c.home_place && b.start_hour > hour && !b.is_dog_walk
            })
        {
            return false;
        }
        let Some(cue) = self.table_meal(c.id) else {
            return false;
        };
        let Some(account) = self.household(c.id) else {
            return false;
        };
        let Some(d) = self.daily_drives(c.id) else {
            return false;
        };
        // A quiet table offers a short break, especially to a sociable,
        // well-rested guest. An active conversation always takes priority.
        let pause = 40. + f64::from(c.personality.sociability) * 160. + f64::from(d.energy) * 90.;
        if !cue.unavailable
            && !(cue.done
                && cue.paid
                && cue.eaten == 3
                && account.satiety_s > 0.
                && household::SATIETY_S - account.satiety_s >= pause)
        {
            return false;
        }
        let Some(home) = self.places.get(c.home_place) else {
            return false;
        };
        let id = c.id;
        let destination = c.home_place;
        let door = home.door.pos;
        self.begin_trip_to(net, index, destination, PlaceKind::Home, door);
        let log = &mut self.kitchens.events;
        if log.len() == 128 {
            log.pop_front();
        }
        log.push_back(serde_json::json!({"event":"after_dinner","citizen":id,"time":time,"place":place_id,
            "home":destination,"hunger":d.hunger,"source":"needs","pause_s":pause,
            "reason":if cue.unavailable {"no meal available"}else{"finished dinner, next stop home"}}));
        true
    }

    fn abort_delivery(&mut self, job: Job, time: f64) {
        if let Some(food) = job.food {
            self.discard_kitchen_food(job.id, job.venue, food.object);
        } else if job.stage == Stage::Returning || self.citizens.iter().find(|c| {
            c.id == job.id && c.walker_id == job.walker
        }).is_none_or(|c| self.kitchen_permitted(c, job)) {
            return;
        }
        self.kitchen_event(job, time, "kitchen_interrupted");
        let Some(index) = self
            .citizens
            .iter()
            .position(|c| c.id == job.id && c.walker_id == job.walker)
        else {
            return;
        };
        let c = &self.citizens[index];
        if !c.materialized || self.after_exit.contains_key(&job.id) || c.home_place != job.home {
            return;
        }
        let CitizenLeg::InVenue {
            venue_id,
            place_id,
            stage,
            slot_id: Some(slot),
            ..
        } = c.leg
        else {
            return;
        };
        if venue_id != job.venue
            || place_id != job.home
            || ![job.room.prep, job.room.seat].contains(&slot)
        {
            return;
        }
        if stage == VenueStage::HomeRest {
            if !approach(self, index, job.venue, job.room.bed) {
                // Another resident may own the bed. Yield this station and
                // let ordinary home selection find a free rest mark.
                if let Some(v) = self.venues.get_mut(job.venue) {
                    v.release_slot(slot, job.id);
                }
                if let CitizenLeg::InVenue {
                    slot_id,
                    nav_path,
                    nav_idx,
                    dwell_s,
                    ..
                } = &mut self.citizens[index].leg
                {
                    *slot_id = None;
                    nav_path.clear();
                    *nav_idx = 0;
                    *dwell_s = 0.;
                }
            }
        } else if crate::cafe_life::rise(&mut self.citizens[index].leg) {
            self.kitchens.active.insert(
                job.id,
                Job {
                    stage: Stage::Returning,
                    food: None,
                    ..job
                },
            );
        }
    }

    pub(super) fn step_kitchens(&mut self, net: &Network, hour: f64, time: f64, dt: f64) {
        if self.kitchens.rooms.is_empty()
            || !time.is_finite()
            || !hour.is_finite()
            || !dt.is_finite()
            || dt <= 0.
        {
            return;
        }
        // A resident can leave the household roster during a delivery.
        // Sweep only active kitchens, not the city or the furniture list.
        while let Some(job) = self.kitchens.active.values().copied().find(|job| {
            job.food.is_some() && (!self.enable_cafe_life || self.household(job.id).is_none())
        }) {
            self.kitchens.active.remove(&job.id);
            self.abort_delivery(job, time);
        }
        if !self.enable_cafe_life {
            return;
        }
        let scan = time >= self.kitchens.next_scan;
        if self.kitchens.active.is_empty() && !scan {
            return;
        }
        if scan {
            self.kitchens.next_scan = time + SCAN_S
        }
        // The household roster is bounded. Avoid enumerating unregistered
        // residents in other blocks and avoid removing/reinserting tree nodes.
        for n in 0..self.household_count() {
            let Some(index) = self.household_index(n) else {
                continue;
            };
            let id = self.citizens[index].id;
            if let Some(job) = self.kitchens.active.get(&id).copied() {
                if let Some(next) = self.step_kitchen_job(index, job, time, dt) {
                    *self.kitchens.active.get_mut(&id).unwrap() = next;
                } else {
                    self.kitchens.active.remove(&id);
                    self.abort_delivery(job, time);
                }
            } else if scan
                && !self.after_dinner(net, index, hour, time)
                && let Some(job) = self.begin_kitchen(net, index, hour, time)
            {
                self.kitchens.active.insert(id, job);
            }
        }
    }
}
