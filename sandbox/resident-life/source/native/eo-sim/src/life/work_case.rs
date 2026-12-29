//! An opted-in worker owns one case between two physical supports.
//! Register the verified briefcase.glb and its furniture before restoring
//! a day. Only actual occupants can move a case; routing never creates one.
use super::*;
use crate::interaction::{
    BagTarget, Claim, Contact, HandAction, HandTarget, InteractionPose, Interactions, Use, fixture,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

type Point = [f64; 3];
// Verified briefcase.glb, measured from its authored grip origin.
const FEET: f64 = 0.356;
const HALF_WIDTH: f64 = 0.057;
const HALF_LENGTH: f64 = 0.212;
const REACH: f64 = 0.80;
const REACH_TIME: f64 = 0.60;
const GRASP: f64 = 1.0;
const LAND: f64 = 2.8;
const WALK: f64 = GRASP + LAND;
const RELEASE: f64 = LAND + 0.75;
const LIFT_CLEARANCE: f64 = 0.085;
const OUTBOARD: f64 = 0.52;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Support {
    pub venue: VenueId,
    pub slot: SlotId,
    pub center: Point,
    pub size: Point,
    pub handle: Point,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Signature {
    venue: VenueId,
    slot: SlotId,
    geometry: [u64; 9],
}

impl Support {
    /// Bounding extents of the rigid case projected onto the slab's axes.
    fn clears(self, grip: Point, yaw: f64) -> bool {
        let (s, c) = yaw.sin_cos();
        let half_x = HALF_WIDTH * c.abs() + HALF_LENGTH * s.abs();
        let half_z = HALF_LENGTH * c.abs() + HALF_WIDTH * s.abs();
        grip[1] - FEET >= self.center[1] + self.size[1] * 0.5 - 0.0001
            || (grip[0] - self.center[0]).abs() >= self.size[0] * 0.5 + half_x
            || (grip[2] - self.center[2]).abs() >= self.size[2] * 0.5 + half_z
    }

    fn signature(self) -> Signature {
        let [x, y, z] = self.center;
        let [w, h, d] = self.size;
        let [a, b, c] = self.handle;
        Signature {
            venue: self.venue,
            slot: self.slot,
            geometry: [x, y, z, w, h, d, a, b, c].map(f64::to_bits),
        }
    }

    fn validate(self, life: &LifeSim, place: PlaceId, home: bool) -> Result<()> {
        let room = life.venues.get(self.venue).context("missing case room")?;
        let mark = room
            .slots
            .get(self.slot as usize)
            .context("missing case station")?;
        let p = life.places.get(place).context("missing case address")?;
        let (kind, slot, address) = if home {
            (
                VenueKind::House,
                SmartSlotKind::ShelfBrowseSlot,
                PlaceKind::Home,
            )
        } else {
            (
                VenueKind::Office,
                SmartSlotKind::OfficeDesk,
                PlaceKind::Workplace,
            )
        };
        ensure!(
            room.kind == kind
                && p.kind == address
                && room.building_id == p.building_id
                && room.counter.is_none()
                && mark.id == self.slot
                && mark.kind == slot
                && (mark.is_free())
                && (!home || life.kitchen_station(self.venue, self.slot)),
            "case station is not a free matching workplace or preparation mark"
        );
        ensure!(
            self.center
                .into_iter()
                .chain(self.size)
                .chain(self.handle)
                .chain(mark.pos)
                .all(f64::is_finite)
                && mark.heading.is_finite()
                && self.size.into_iter().all(|s| s > 0. && s <= 4.)
                && (mark.pos[1] - room.floor_y).abs() <= 0.001,
            "invalid case support geometry"
        );
        let top = self.center[1] + self.size[1] * 0.5;
        ensure!(
            (0.80..=1.06).contains(&(top - room.floor_y))
                && (self.handle[1] - top - FEET).abs() <= 0.0001,
            "case feet miss the support"
        );
        let (s, c) = mark.heading.sin_cos();
        let half_x = HALF_WIDTH * c.abs() + HALF_LENGTH * s.abs();
        let half_z = HALF_LENGTH * c.abs() + HALF_WIDTH * s.abs();
        ensure!(
            (self.handle[0] - self.center[0]).abs() + half_x <= self.size[0] * 0.5
                && (self.handle[2] - self.center[2]).abs() + half_z <= self.size[2] * 0.5,
            "case footprint extends beyond support"
        );
        let shoulder = [
            mark.pos[0] + 0.18 * c,
            room.floor_y + 1.37,
            mark.pos[2] - 0.18 * s,
        ];
        let dx = self.handle[0] - mark.pos[0];
        let dz = self.handle[2] - mark.pos[2];
        ensure!(
            dx * s + dz * c > 0. && distance(shoulder, self.handle) <= REACH,
            "case handle outside the free hand's reach"
        );
        Ok(())
    }
}

fn distance(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn blend(a: Point, b: Point, t: f64) -> Point {
    let u = smooth(t);
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * u)
}

fn walking(c: &Citizen) -> Point {
    let (s, k) = c.yaw.sin_cos();
    let y = if c.y.is_finite() { c.y } else { 0. };
    [
        c.pos[0] + 0.34 * k - 0.025 * s,
        y + 0.79,
        c.pos[1] - 0.34 * s - 0.025 * k,
    ]
}

/// Lift vertically before crossing the edge. Run the descending arc outboard
/// of the shoulder, then draw back to the ordinary walking grip. Keeping the
/// hand directly under the shoulder while it changes height folds the elbow.
/// Landing follows the same path in reverse.
fn transfer(c: &Citizen, handle: Point, t: f64) -> Point {
    let carry = walking(c);
    let high = handle[1] + LIFT_CLEARANCE;
    let above = [handle[0], high, handle[2]];
    let (s, k) = c.yaw.sin_cos();
    let side = OUTBOARD - 0.34;
    let clear = [carry[0] + side * k, high, carry[2] - side * s];
    if t < 0.18 {
        blend(handle, above, t / 0.18)
    } else if t < 0.62 {
        blend(above, clear, (t - 0.18) / 0.44)
    } else {
        blend(clear, carry, (t - 0.62) / 0.38)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum End {
    Home,
    Desk,
}

impl End {
    fn other(self) -> Self {
        match self {
            Self::Home => Self::Desk,
            Self::Desk => Self::Home,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Saved {
    guest: u32,
    walker: u32,
    household: u32,
    home_place: PlaceId,
    work_place: PlaceId,
    home: Signature,
    desk: Signature,
    at: End,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Cue {
    pub id: u32,
    pub walker: u32,
    pub object: u64,
    pub venue: VenueId,
    pub slot: SlotId,
    pub phase: &'static str,
    pub held: bool,
    pub point: Point,
    pub yaw: f64,
    pub support: Point,
}

#[derive(Clone, Copy)]
struct Trip {
    dest: PlaceId,
    kind: PlaceKind,
    goal: P2,
}

#[derive(Clone, Copy)]
enum Phase {
    Parked(End),
    Pickup(End, Trip, f64),
    Walking(End),
    Lowering(End, f64),
}

struct Case {
    saved: Saved,
    home: Support,
    desk: Support,
    phase: Phase,
    started: bool,
    /// A portable item outlives the transient room interactions. Its
    /// local registry uses the same ownership, reach and placement APIs.
    contacts: Interactions,
}

#[derive(Default)]
pub(crate) struct WorkCases {
    entries: BTreeMap<u32, Case>,
}

fn object(id: u32) -> u64 {
    0x6c00_0000_0000_0000 | u64::from(id)
}

/// Only the designated owner's case key uses the registered grip contract.
/// This is an identity test, not a substitute for the live custody ledger.
pub fn is_registered_work_case(owner: u32, key: u64) -> bool {
    owner < PLAYER_ACTOR_ID && key == object(owner)
}

fn surface(id: u32, end: End) -> u64 {
    0x6d00_0000_0000_0000 | (u64::from(id) << 1) | (end == End::Desk) as u64
}

fn ledger(id: u32, end: End, support: Support, placed: bool) -> Option<Interactions> {
    let mut book = Interactions::default();
    let mut item = Contact::new(
        object(id),
        support.venue,
        Use::Carry,
        support.handle,
        [0., 1., 0.],
        0.015,
        REACH as f32,
    );
    item.owner = Some(id);
    let mut floor = Contact::new(
        surface(id, end),
        support.venue,
        Use::SetDown,
        support.handle,
        [0., 1., 0.],
        0.057,
        REACH as f32,
    );
    floor.owner = Some(id);
    (book.advertise(item)
        && book.advertise(floor)
        && book.request(id, object(id), Use::Carry) == Claim::Ready
        && book.engage(id, object(id), support.handle) == Claim::Ready
        && (!placed || book.place(id, object(id), surface(id, end), support.handle)))
    .then_some(book)
}

impl Case {
    fn support(&self, end: End) -> Support {
        match end {
            End::Home => self.home,
            End::Desk => self.desk,
        }
    }
    fn place(&self, end: End) -> PlaceId {
        match end {
            End::Home => self.saved.home_place,
            End::Desk => self.saved.work_place,
        }
    }
    fn matches(&self, c: &Citizen) -> bool {
        self.saved.guest == c.id
            && self.saved.walker == c.walker_id
            && self.saved.household == c.profile.household_id
            && self.saved.home_place == c.home_place
            && self.saved.work_place == c.work_place
    }
    fn carrying(&self) -> bool {
        matches!(self.phase,Phase::Pickup(_,_,t) if t>=GRASP)
            || matches!(self.phase, Phase::Walking(_))
            || matches!(self.phase,Phase::Lowering(_,t) if t<LAND)
    }
    fn ready(&self, life: &LifeSim, c: &Citizen, end: End) -> bool {
        let station = self.support(end);
        let CitizenLeg::InVenue {
            venue_id,
            place_id,
            slot_id: Some(slot),
            stage,
            nav_idx,
            nav_path,
            ..
        } = &c.leg
        else {
            return false;
        };
        let Some(mark) = life
            .venues
            .get(*venue_id)
            .and_then(|v| v.slots.get(*slot as usize))
        else {
            return false;
        };
        let expected = if end == End::Home {
            VenueStage::HomeRest
        } else {
            VenueStage::LeisureSeat
        };
        self.matches(c)
            && life.daily_resident(c.id)
            && c.materialized
            && *venue_id == station.venue
            && *slot == station.slot
            && *place_id == self.place(end)
            && life.property_occupancy(c, *place_id, *venue_id, *slot)
            && *stage == expected
            && *nav_idx >= nav_path.len()
            && mark.occupant == c.id
            && c.speed.abs() <= 0.08
            && (c.y - mark.pos[1]).abs() <= 0.02
            && (c.pos[0] - mark.pos[0]).hypot(c.pos[1] - mark.pos[2]) <= 0.08
            && (c.yaw - mark.heading).cos() >= 0.9999
            && life
                .interactions
                .get(fixture(*venue_id, *slot))
                .is_some_and(|claim| {
                    claim.occupant == Some(c.id) && claim.reserved == Some(c.id) && !claim.suspended
                })
    }
    fn cue(&self, life: &LifeSim, c: &Citizen) -> Option<Cue> {
        let (end, phase, point, held) = match self.phase {
            Phase::Parked(end) => (end, "parked", self.support(end).handle, false),
            Phase::Pickup(end, _, t) if t < GRASP => (
                end,
                if t < REACH_TIME { "reach" } else { "grip" },
                self.support(end).handle,
                false,
            ),
            Phase::Pickup(end, _, t) => (
                end,
                "lift",
                transfer(c, self.support(end).handle, (t - GRASP) / (WALK - GRASP)),
                true,
            ),
            Phase::Walking(end) => (end, "carry", walking(c), true),
            Phase::Lowering(end, t) if t < LAND => (
                end,
                "lower",
                transfer(c, self.support(end).handle, 1. - t / LAND),
                true,
            ),
            Phase::Lowering(end, _) => (end, "release", self.support(end).handle, false),
        };
        let support = self.support(end);
        let yaw = if held {
            c.yaw
        } else {
            life.venues
                .get(support.venue)?
                .slots
                .get(support.slot as usize)?
                .heading
        };
        Some(Cue {
            id: c.id,
            walker: c.walker_id,
            object: object(c.id),
            venue: support.venue,
            slot: support.slot,
            phase,
            held,
            point,
            yaw,
            support: support.handle,
        })
    }
}

fn shoulder(c: &Citizen) -> Point {
    let (s, k) = c.yaw.sin_cos();
    [c.pos[0] + 0.18 * k, c.y + 1.37, c.pos[1] - 0.18 * s]
}

impl Case {
    fn free(&self, life: &LifeSim, c: &Citizen, end: End) -> bool {
        let id = c.id;
        let mark = self.support(end);
        let current = match c.leg {
            CitizenLeg::InVenue {
                venue_id,
                slot_id: Some(slot),
                ..
            } if venue_id == mark.venue => fixture(venue_id, slot),
            _ => return false,
        };
        let prop = if self.carrying() {
            HeldPropKind::Briefcase
        } else {
            HeldPropKind::None
        };
        // The lingering mood after an argument can outlast the encounter.
        // It does not occupy a hand or require the resident to stay put.
        let social = c.last_social;
        let passive_aftermath = social.state == SocialState::StormOff
            && social.partner_id == ID_NONE
            && !social.hold_position
            && social.expression.speaking == 0.;
        c.held_prop == prop
            && (social.state == SocialState::None || passive_aftermath)
            && !life.resident_interrupted(id)
            && !life.dialogue.is_citizen_speaking(id, life.last_time)
            && !life.is_boarding(id)
            && !life.cycle_busy(id)
            && !life.cafe_active(id)
            && !life.carrying_carton(c)
            && !life.meal_in_progress(id)
            && !life.lunch_pickup_active(id)
            && life.kitchen_action(id).is_none()
            && life.personal_phone_action(id).is_none()
            && life.resident_bed(c, [0.; 2]).is_none()
            && !life.interactions.contacts().any(|claim| {
                claim.id != current
                    && (claim.occupant == Some(id)
                        || claim.reserved == Some(id)
                        || claim.waiting.contains(&id))
            })
    }
    fn settled(&self) -> bool {
        matches!(self.phase,Phase::Parked(end) if end==self.saved.at
            && self.contacts.on_surface(object(self.saved.guest))==Some(surface(self.saved.guest,end)))
    }
}

impl LifeSim {
    /// Bind the verified asset to a particular worker and their own surfaces.
    /// Registration precedes archive import, including on a cold start.
    pub fn register_work_case(&mut self, id: u32, home: Support, desk: Support) -> Result<u64> {
        let c = self
            .citizens
            .iter()
            .find(|c| c.id == id)
            .context("unknown case owner")?;
        ensure!(
            self.enable_cafe_life
                && id < PLAYER_ACTOR_ID
                && c.walker_id != ID_NONE
                && !c.profile.is_unhoused
                && c.profile.age_group == AgeGroup::Adult
                && c.home_place != c.work_place
                && self
                    .citizens
                    .iter()
                    .filter(|x| x.id == id || x.walker_id == c.walker_id)
                    .count()
                    == 1
                && c.held_prop != HeldPropKind::Briefcase,
            "ineligible case owner"
        );
        home.validate(self, c.home_place, true)?;
        desk.validate(self, c.work_place, false)?;
        ensure!(
            !self
                .work_cases
                .entries
                .values()
                .any(|other| other.saved.guest == id
                    || other.saved.walker == c.walker_id
                    || other.home.venue == home.venue
                    || (other.desk.venue, other.desk.slot) == (desk.venue, desk.slot)),
            "case owner or support already registered"
        );
        let saved = Saved {
            guest: id,
            walker: c.walker_id,
            household: c.profile.household_id,
            home_place: c.home_place,
            work_place: c.work_place,
            home: home.signature(),
            desk: desk.signature(),
            at: End::Home,
        };
        let contacts = ledger(id, End::Home, home, true).context("case placement failed")?;
        self.work_cases.entries.insert(
            id,
            Case {
                saved,
                home,
                desk,
                phase: Phase::Parked(End::Home),
                started: false,
                contacts,
            },
        );
        Ok(object(id))
    }

    pub fn has_work_case(&self, id: u32) -> bool {
        self.work_cases.entries.contains_key(&id) && self.daily_resident(id)
    }

    pub fn work_case(&self, id: u32) -> Option<Cue> {
        let case = self.work_cases.entries.get(&id)?;
        let c = self.citizens.iter().find(|c| c.id == id)?;
        if !case.matches(c) || !self.daily_resident(id) {
            return None;
        }
        case.cue(self, c)
    }

    pub fn carrying_work_case(&self, c: &Citizen) -> bool {
        self.work_cases
            .entries
            .get(&c.id)
            .is_some_and(|case| case.matches(c) && case.carrying() && self.daily_resident(c.id))
    }

    pub fn work_case_waiting(&self, id: u32) -> bool {
        self.work_cases
            .entries
            .get(&id)
            .is_some_and(|case| !case.settled())
    }

    pub fn work_case_allows_desk(&self, id: u32, venue: VenueId, slot: SlotId) -> bool {
        self.work_cases.entries.values().all(|case| {
            case.saved.guest == id || (case.desk.venue, case.desk.slot) != (venue, slot)
        })
    }

    pub fn work_case_arrival(&self, c: &Citizen, venue: VenueId, place: PlaceId) -> bool {
        self.work_cases.entries.get(&c.id).is_some_and(|case| {
            case.matches(c)
                && self.daily_resident(c.id)
                && ((case.desk.venue == venue && place == case.saved.work_place)
                    || (case.home.venue == venue
                        && place == case.saved.home_place
                        && matches!(case.phase, Phase::Walking(End::Home))))
        })
    }

    /// A destination mark is either genuinely free and reachable or the
    /// caller waits. Never substitute a different seat or copy the case.
    fn case_route(&mut self, index: usize, place: PlaceId, mark: Support) -> Option<Vec<Point>> {
        let c = self.citizens.get(index)?;
        let room = self.venues.get(mark.venue)?;
        let station = room.slots.get(mark.slot as usize)?;
        if !c.materialized
            || !self.property_station(c, place, mark.venue, mark.slot)
            || !station.is_free()
            || self
                .interactions
                .get(fixture(mark.venue, mark.slot))
                .is_some_and(|claim| {
                    claim.suspended
                        || claim.reserved.is_some()
                        || claim.occupant.is_some()
                        || claim.owner.is_some()
                        || !claim.waiting.is_empty()
                })
        {
            return None;
        }
        let path = room.find_path([c.pos[0], room.floor_y, c.pos[1]], station.pos);
        if path.last() != Some(&station.pos) || !path.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        self.venues.get_mut(mark.venue)?.slots[mark.slot as usize].occupant = c.id;
        Some(path)
    }

    pub(crate) fn work_case_station(
        &mut self,
        index: usize,
        venue: VenueId,
        place: PlaceId,
        slot: Option<SlotId>,
    ) -> Option<(SlotId, Vec<Point>)> {
        let c = self.citizens.get(index)?;
        // The stepper owns the live slot while the leg in the citizen is a placeholder.
        if slot.is_some() || !self.work_case_arrival(c, venue, place) {
            return None;
        }
        let case = self.work_cases.entries.get(&c.id)?;
        let mark = if case.desk.venue == venue {
            case.desk
        } else {
            case.home
        };
        self.case_route(index, place, mark).map(|path| (mark.slot, path))
    }

    /// Defer only a direct commute with the case at its origin. A lunch,
    /// shopping or leisure detour keeps the item on its registered support.
    pub(crate) fn work_case_departure(
        &mut self,
        index: usize,
        dest: PlaceId,
        kind: PlaceKind,
        goal: P2,
    ) -> bool {
        let Some(c) = self.citizens.get(index) else {
            return false;
        };
        let id = c.id;
        let Some(case) = self.work_cases.entries.get(&id) else {
            return false;
        };
        if !self.daily_resident(id) || !case.matches(c) {
            return false;
        }
        let end = match case.phase {
            Phase::Pickup(..) | Phase::Lowering(..) => return true,
            Phase::Walking(target) => {
                return dest != case.place(target)
                    || matches!(c.leg,CitizenLeg::InVenue{place_id,..} if place_id==dest);
            }
            Phase::Parked(end) => end,
        };
        let support = case.support(end);
        let CitizenLeg::InVenue {
            venue_id,
            place_id,
            slot_id: Some(old),
            stage,
            nav_idx,
            ref nav_path,
            ..
        } = c.leg
        else {
            return false;
        };
        if dest != case.place(end.other())
            || !goal.into_iter().all(f64::is_finite)
            || self.places.get(dest).is_none_or(|p| p.kind != kind)
            || venue_id != support.venue
            || place_id != case.place(end)
            || !c.materialized
            || nav_idx < nav_path.len()
            || !case.settled()
            || !case.free(self, c, end)
        {
            return false;
        }
        if old != support.slot {
            if end != End::Home
                || stage != VenueStage::HomeRest
                || self
                    .venues
                    .get(venue_id)
                    .and_then(|v| v.slots.get(old as usize))
                    .is_none_or(|s| s.occupant != id || s.kind != SmartSlotKind::HomeBed)
            {
                return false;
            }
            let Some(path) = self.case_route(index, place_id, support) else {
                return false;
            };
            self.venues.get_mut(venue_id).unwrap().release_slot(old, id);
            if let CitizenLeg::InVenue {
                slot_id,
                nav_idx,
                nav_path,
                dwell_s,
                ..
            } = &mut self.citizens[index].leg
            {
                *slot_id = Some(support.slot);
                *nav_idx = 0;
                *nav_path = path;
                *dwell_s = 0.;
            }
        } else if !case.ready(self, c, end) {
            return false;
        }
        let case = self.work_cases.entries.get_mut(&id).unwrap();
        case.started = true;
        case.phase = Phase::Pickup(end, Trip { dest, kind, goal }, 0.);
        true
    }

    pub(crate) fn step_work_cases(&mut self, net: &Network, dt: f64) {
        if self.work_cases.entries.is_empty() || !dt.is_finite() || dt <= 0. {
            return;
        }
        let mut cases = std::mem::take(&mut self.work_cases);
        let mut trips = Vec::new();
        for case in cases.entries.values_mut() {
            let id = case.saved.guest;
            let end = match case.phase {
                Phase::Parked(_) => continue,
                Phase::Pickup(end, ..) | Phase::Walking(end) | Phase::Lowering(end, _) => end,
            };
            let Some(index) = self.citizens.iter().position(|c| c.id == id) else {
                continue;
            };
            let c = &self.citizens[index];
            let mark = case.support(end);
            let at_mark = matches!(c.leg, CitizenLeg::InVenue { venue_id, place_id, slot_id: Some(slot), .. }
                if venue_id == mark.venue && place_id == case.place(end) && slot == mark.slot);
            // Navigation can release a revoked station before this phase
            // runs. Reconcile custody even if the exit leg already began.
            if case.matches(c)
                && (at_mark || matches!(case.phase, Phase::Pickup(..) | Phase::Lowering(..)))
                && !self.property_occupancy(c, case.place(end), mark.venue, mark.slot)
            {
                if let Some(v) = self.venues.get_mut(mark.venue) {
                    v.release_slot(mark.slot, id);
                }
                self.interactions.release(id, fixture(mark.venue, mark.slot));
                if at_mark && let CitizenLeg::InVenue { slot_id, nav_path, nav_idx, dwell_s, .. }
                    = &mut self.citizens[index].leg
                {
                    *slot_id = None;
                    nav_path.clear();
                    *nav_idx = 0;
                    *dwell_s = 0.;
                }
                // Never take an ungrasped case or undo an actual placement.
                // A case already in the hand remains in the owner's custody.
                match case.phase {
                    Phase::Pickup(_, _, t) if t < GRASP => case.phase = Phase::Parked(end),
                    Phase::Pickup(_, trip, _) => {
                        case.phase = Phase::Walking(end.other());
                        trips.push((index, trip));
                    }
                    Phase::Lowering(_, t) if t >= LAND => {
                        case.saved.at = end;
                        case.phase = Phase::Parked(end);
                    }
                    Phase::Lowering(..) => case.phase = Phase::Walking(end),
                    _ => {}
                }
                continue;
            }
            if !case.ready(self, c, end) || !case.free(self, c, end) {
                continue;
            }
            let from = shoulder(c);
            // Before taking custody check the two extrema of the sweep.
            // The raised bridge is above the slab, and the descending leg
            // stays outside its footprint at the carrier's actual stance.
            let side = transfer(c, mark.handle, 0.62);
            let carry = walking(c);
            if distance(
                from,
                [
                    mark.handle[0],
                    mark.handle[1] + LIFT_CLEARANCE,
                    mark.handle[2],
                ],
            ) > REACH
                || distance(from, side) > REACH
                || distance(from, carry) > REACH
                || !mark.clears(carry, c.yaw)
            {
                continue;
            }
            let step = dt.min(1. / 30.);
            match case.phase {
                Phase::Pickup(_, trip, t) => {
                    let mut next = (t + step).min(WALK);
                    if t < GRASP && next >= GRASP {
                        if !case.contacts.retrieve(id, object(id), from) {
                            continue;
                        }
                        // The first carried frame coincides with the last
                        // supported one, even for a non-integral tick rate.
                        next = GRASP;
                        self.citizens[index].held_prop = HeldPropKind::Briefcase;
                    }
                    if next >= WALK {
                        case.phase = Phase::Walking(end.other());
                        trips.push((index, trip));
                    } else {
                        case.phase = Phase::Pickup(end, trip, next);
                    }
                }
                Phase::Walking(_) => {
                    if case
                        .contacts
                        .get(object(id))
                        .is_none_or(|o| o.occupant != Some(id))
                    {
                        continue;
                    }
                    let Some(book) = ledger(id, end, mark, false) else {
                        continue;
                    };
                    case.contacts = book;
                    case.phase = Phase::Lowering(end, 0.);
                }
                Phase::Lowering(_, t) => {
                    let mut next = (t + step).min(RELEASE);
                    if t < LAND && next >= LAND {
                        if !case.contacts.place(id, object(id), surface(id, end), from) {
                            continue;
                        }
                        next = LAND;
                        self.citizens[index].held_prop = HeldPropKind::None;
                    }
                    if next < RELEASE {
                        case.phase = Phase::Lowering(end, next);
                        continue;
                    }
                    case.saved.at = end;
                    case.phase = Phase::Parked(end);
                    if end == End::Home {
                        self.venues
                            .get_mut(mark.venue)
                            .unwrap()
                            .release_slot(mark.slot, id);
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
                }
                Phase::Parked(_) => {}
            }
        }
        self.work_cases = cases;
        for (index, trip) in trips {
            self.begin_trip_to(net, index, trip.dest, trip.kind, trip.goal);
        }
    }

    pub(crate) fn work_case_pose(
        &self,
        c: &Citizen,
        origin: P2,
        pose: &mut Option<InteractionPose>,
    ) {
        let Some(case) = self.work_cases.entries.get(&c.id) else {
            return;
        };
        if !case.matches(c)
            || !self.daily_resident(c.id)
            || !c.materialized
            || !matches!(
                c.leg,
                CitizenLeg::InVenue { .. }
                    | CitizenLeg::Walking { .. }
                    | CitizenLeg::EnterBuilding { .. }
            )
            || !origin
                .into_iter()
                .chain(c.pos)
                .chain([c.yaw])
                .all(f64::is_finite)
        {
            return;
        }
        let (action, weight) = match case.phase {
            Phase::Parked(_) => return,
            Phase::Pickup(end, ..) | Phase::Lowering(end, _)
                if !self.property_occupancy(c, case.place(end), case.support(end).venue, case.support(end).slot)
                => return,
            Phase::Pickup(_, _, t) if t <= 0. => return,
            Phase::Pickup(_, _, t) if t < REACH_TIME => (HandAction::Reach, smooth(t / REACH_TIME)),
            Phase::Pickup(_, _, t) if t < GRASP => (HandAction::Grip, 1.),
            Phase::Lowering(_, t) if t >= LAND => (
                HandAction::Release,
                1. - smooth((t - LAND) / (RELEASE - LAND)),
            ),
            _ => (HandAction::Carry, 1.),
        };
        let Some(cue) = case.cue(self, c) else { return };
        let target = pose.get_or_insert_with(InteractionPose::default);
        if target.seat.is_some()
            || target.bed.is_some()
            || target.cart.is_some()
            || target.carry.is_some()
            || target.bag.is_some()
            || target
                .hand
                .is_some_and(|h| h.left && h.object_id != fixture(cue.venue, cue.slot))
        {
            return;
        }
        if target
            .hand
            .is_some_and(|h| h.object_id == fixture(cue.venue, cue.slot))
        {
            target.hand = None;
            target.look_at = None;
        }
        let local = |p: Point| {
            [
                (p[0] - origin[0]) as f32,
                p[1] as f32,
                (p[2] - origin[1]) as f32,
            ]
        };
        target.bag = Some(BagTarget {
            kind: HeldPropKind::Briefcase,
            hand: HandTarget {
                point: local(cue.point),
                normal: [0., 1., 0.],
                up: [0., 1., 0.],
                left: true,
                radius_m: 0.015,
                action,
                weight: weight as f32,
                object_id: cue.object,
            },
            support: (!cue.held).then_some((local(cue.support), 1.)),
            measured_rest_yaw: (!cue.held).then_some(cue.yaw as f32),
        });
    }

    pub fn saved_work_case(&self, id: u32) -> Result<Option<Saved>> {
        let Some(case) = self.work_cases.entries.get(&id) else {
            return Ok(None);
        };
        let c = self
            .citizens
            .iter()
            .find(|c| c.id == id)
            .context("missing case owner")?;
        ensure!(
            case.matches(c) && case.settled() && c.held_prop != HeldPropKind::Briefcase,
            "cannot checkpoint a case in transit"
        );
        Ok(Some(case.saved))
    }

    pub fn check_work_case(&self, id: u32, saved: Option<Saved>) -> Result<()> {
        let current = self.saved_work_case(id)?;
        let Some(case) = self.work_cases.entries.get(&id) else {
            ensure!(saved.is_none(), "unregistered work case");
            return Ok(());
        };
        let record = saved.context("missing work case")?;
        let mut expected = current.unwrap();
        if !case.started {
            expected.at = record.at;
        }
        ensure!(
            record == expected,
            "work case identity, geometry or custody changed"
        );
        Ok(())
    }

    pub fn restore_work_case(&mut self, id: u32, saved: Saved) {
        if self.check_work_case(id, Some(saved)).is_err() {
            return;
        }
        let Some(case) = self.work_cases.entries.get_mut(&id) else {
            return;
        };
        let Some(book) = ledger(id, saved.at, case.support(saved.at), true) else {
            return;
        };
        case.phase = Phase::Parked(saved.at);
        case.contacts = book;
        case.saved = saved;
        case.started = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cafe::tests::town_seed, venues::house_layout};

    fn setup() -> (LifeSim, Network, u32, Support, Support) {
        let (net, mut sim, _, _) = town_seed(9., 5);
        sim.citizens.truncate(1);
        sim.enable_cafe_life = true;
        let c = &mut sim.citizens[0];
        c.home_place = 1;
        c.work_place = 41;
        c.profile.age_group = AgeGroup::Adult;
        c.profile.is_unhoused = false;
        c.materialized = true;
        c.held_prop = HeldPropKind::None;
        c.last_social = SocialDirective::default();
        let id = c.id;
        let home = sim.places.get(1).unwrap();
        let mut layout = house_layout(
            &home.building_id,
            "home",
            home.door.pos,
            home.door.normal,
            0.,
        );
        layout.slots[2].kind = SmartSlotKind::ShelfBrowseSlot;
        layout.slots[2].heading = -std::f64::consts::FRAC_PI_2;
        let seat = &layout.slots[1];
        let plate = [
            seat.pos[0] + 0.42 * seat.heading.sin(),
            0.79,
            seat.pos[2] + 0.42 * seat.heading.cos(),
        ];
        let [x, _, z] = layout.slots[2].pos;
        let venue = sim.venues.register(layout);
        sim.register_kitchen(venue, 2, 1, plate).unwrap();
        let home = Support {
            venue,
            slot: 2,
            center: [x - 0.74, 0.903, z + 0.03],
            size: [0.72, 0.046, 2.6],
            handle: [x - 0.61, 1.282, z + 0.2625],
        };
        let mut office = house_layout("office", "office", [20., 14.], [0., 1.], 0.);
        office.kind = VenueKind::Office;
        let [x, _, z] = office.slots[2].pos;
        let venue = sim.venues.register(office);
        let desk = Support {
            venue,
            slot: 2,
            center: [x, 0.948, z - 0.62],
            size: [1.55, 0.064, 0.76],
            handle: [x - 0.35, 1.336, z - 0.50],
        };
        (sim, net, id, home, desk)
    }

    fn occupy(sim: &mut LifeSim, mark: Support, place: PlaceId) {
        let c = &mut sim.citizens[0];
        let room = sim.venues.get_mut(mark.venue).unwrap();
        let slot = &mut room.slots[mark.slot as usize];
        slot.occupant = c.id;
        c.pos = [slot.pos[0], slot.pos[2]];
        c.y = slot.pos[1];
        c.yaw = slot.heading;
        c.speed = 0.;
        c.leg = CitizenLeg::InVenue {
            venue_id: mark.venue,
            place_id: place,
            stage: if place == 1 {
                VenueStage::HomeRest
            } else {
                VenueStage::LeisureSeat
            },
            nav_path: Vec::new(),
            nav_idx: 0,
            slot_id: Some(mark.slot),
            dwell_s: 1.,
            shelves_left: 0,
            checkout_lane: None,
        };
        sim.sync_interactions(1. / 60.);
    }

    #[test]
    fn rejects_bad_support_and_restores_only_the_registered_owner() {
        let (mut sim, _, id, home, desk) = setup();
        for invalid in [
            Support {
                handle: [f64::NAN, 1.282, home.handle[2]],
                ..home
            },
            Support {
                handle: [home.handle[0], 1.28, home.handle[2]],
                ..home
            },
            Support {
                size: [0.25, 0.046, 2.6],
                ..home
            },
            Support { slot: 1, ..home },
        ] {
            assert!(sim.register_work_case(id, invalid, desk).is_err());
        }
        let object = sim.register_work_case(id, home, desk).unwrap();
        assert!(sim.register_work_case(id, home, desk).is_err());
        assert!(sim.work_case(id).is_none());
        assert!(!sim.work_case_allows_desk(id + 1, desk.venue, desk.slot));
        let home_record = sim.saved_work_case(id).unwrap().unwrap();
        let record = Saved {
            at: End::Desk,
            ..home_record
        };
        let bytes = serde_json::to_vec(&record).unwrap();
        let record: Saved = serde_json::from_slice(&bytes).unwrap();
        assert!(sim.check_work_case(id, None).is_err());
        assert!(
            sim.check_work_case(
                id,
                Some(Saved {
                    walker: record.walker.wrapping_add(1),
                    ..record
                })
            )
            .is_err()
        );
        let mut changed = record;
        changed.desk.geometry[7] ^= 1;
        assert!(sim.check_work_case(id, Some(changed)).is_err());
        sim.check_work_case(id, Some(record)).unwrap();
        sim.restore_work_case(id, record);
        sim.set_daily_residents(&[id]).unwrap();
        assert_eq!(sim.work_case(id).unwrap().point, desk.handle);
        assert_eq!(sim.work_case(id).unwrap().object, object);
        assert!(sim.check_work_case(id, Some(home_record)).is_err());
        sim.restore_work_case(id, home_record);
        assert_eq!(sim.saved_work_case(id).unwrap(), Some(record));
    }

    #[test]
    fn denied_work_case_station_stays_free_and_withdrawal_keeps_the_case_parked() {
        let (mut sim, net, id, home, desk) = setup();
        sim.register_work_case(id, home, desk).unwrap();
        sim.set_daily_residents(&[id]).unwrap();
        occupy(&mut sim, home, 1);
        assert!(sim.work_case_departure(0, 41, PlaceKind::Workplace, [20., 14.]));
        sim.step_work_cases(&net, 1. / 30.);
        crate::life::carts::lock_station_room(&mut sim, 1);
        sim.step_work_cases(&net, 1. / 30.);
        assert_eq!(sim.work_case(id).unwrap().phase, "parked");
        assert!(sim.venues.get(home.venue).unwrap().slots[home.slot as usize].is_free());
        assert!(matches!(sim.citizens[0].leg, CitizenLeg::InVenue { slot_id: None, .. }));
        assert_eq!(sim.citizens[0].held_prop, HeldPropKind::None);
        assert!(sim.case_route(0, 1, home).is_none());
        assert!(sim.saved_work_case(id).is_ok());
    }

    #[test]
    fn denied_workplace_prevents_a_case_station_claim() {
        let (mut sim, _, id, home, desk) = setup();
        sim.register_work_case(id, home, desk).unwrap();
        sim.set_daily_residents(&[id]).unwrap();
        crate::life::carts::lock_station_room(&mut sim, 41);
        assert!(sim.work_case_arrival(&sim.citizens[0], desk.venue, 41));
        assert!(sim.work_case_station(0, desk.venue, 41, None).is_none());
        assert!(sim.venues.get(desk.venue).unwrap().slots[desk.slot as usize].is_free());
    }

    #[test]
    fn departure_from_a_bed_routes_to_the_counter_without_teleporting() {
        let (mut sim, net, id, home, desk) = setup();
        sim.register_work_case(id, home, desk).unwrap();
        sim.set_daily_residents(&[id]).unwrap();
        occupy(&mut sim, Support { slot: 3, ..home }, 1);
        let start = sim.citizens[0].pos;
        assert!(sim.work_case_departure(0, 41, PlaceKind::Workplace, [20., 14.]));
        assert_eq!(sim.citizens[0].pos, start);
        let v = sim.venues.get(home.venue).unwrap();
        assert!(v.slots[3].is_free());
        assert_eq!(v.slots[home.slot as usize].occupant, id);
        assert!(matches!(&sim.citizens[0].leg,
            CitizenLeg::InVenue {slot_id:Some(slot), nav_path, nav_idx:0,..}
                if *slot==home.slot && nav_path.last()==Some(&v.slots[home.slot as usize].pos)));
        for _ in 0..80 {
            sim.step_work_cases(&net, 1. / 30.);
        }
        assert_eq!(sim.work_case(id).unwrap().point, home.handle);
        assert_eq!(sim.citizens[0].held_prop, HeldPropKind::None);
    }

    #[test]
    fn desk_keeps_its_case_for_a_detour_and_busy_hands_take_priority() {
        let (mut sim, _, id, home, desk) = setup();
        sim.register_work_case(id, home, desk).unwrap();
        let saved = sim.saved_work_case(id).unwrap().unwrap();
        sim.restore_work_case(
            id,
            Saved {
                at: End::Desk,
                ..saved
            },
        );
        sim.set_daily_residents(&[id]).unwrap();
        occupy(&mut sim, desk, 41);
        assert!(!sim.work_case_departure(0, 0, PlaceKind::Cafe, [0.4, 1.]));
        assert!(!sim.work_case_departure(0, 42, PlaceKind::Supermarket, [1., 2.]));
        assert_eq!(sim.work_case(id).unwrap().point, desk.handle);
        sim.citizens[0].held_prop = HeldPropKind::CoffeeCup;
        assert!(!sim.work_case_departure(0, 1, PlaceKind::Home, [-60., 14.]));
        assert_eq!(sim.citizens[0].held_prop, HeldPropKind::CoffeeCup);
        assert!(!sim.work_case_waiting(id));
    }

    #[test]
    fn rigid_sweep_clears_both_slabs_and_avoids_the_folded_elbow() {
        let (mut sim, _, id, home, desk) = setup();
        let key = sim.register_work_case(id, home, desk).unwrap();
        assert!(is_registered_work_case(id, key));
        assert!(!is_registered_work_case(id + 1, key));
        assert!(!is_registered_work_case(id, key ^ (1 << 32)));
        for (mark, place) in [(home, 1), (desk, 41)] {
            occupy(&mut sim, mark, place);
            let actor = &sim.citizens[0];
            let from = shoulder(actor);
            let mut prev = mark.handle;
            let ticks = (LAND * 60.).round() as usize;
            for frame in 0..=ticks {
                let progress = frame as f64 / ticks as f64;
                let grip = transfer(actor, mark.handle, progress);
                assert!(
                    mark.clears(grip, actor.yaw),
                    "case crosses slab at {frame}: {grip:?}"
                );
                assert!(
                    (0.30..=REACH).contains(&distance(from, grip)),
                    "unsupported reach at {frame}: {grip:?}"
                );
                assert!(
                    distance(prev, grip) <= 0.016,
                    "large transfer step at {frame}"
                );
                prev = grip;
            }
            assert!(distance(prev, walking(actor)) < 1e-8);
        }
    }

    #[test]
    fn case_stays_on_support_when_there_is_no_clear_withdrawal() {
        let (mut sim, net, id, home, desk) = setup();
        sim.register_work_case(id, home, desk).unwrap();
        let saved = sim.saved_work_case(id).unwrap().unwrap();
        sim.restore_work_case(
            id,
            Saved {
                at: End::Desk,
                ..saved
            },
        );
        sim.set_daily_residents(&[id]).unwrap();
        occupy(&mut sim, desk, 41);
        // Still inside the station's normal 80 mm tolerance, but the
        // 424 mm case now overlaps the leading edge of the desk.
        sim.citizens[0].pos[1] -= 0.07;
        assert!(sim.work_case_departure(0, 1, PlaceKind::Home, [-60., 14.]));
        for _ in 0..40 {
            sim.step_work_cases(&net, 1. / 30.);
        }
        let cue = sim.work_case(id).unwrap();
        assert!(!cue.held);
        assert_eq!(cue.point, desk.handle);
        assert_eq!(
            sim.work_cases.entries[&id].contacts.on_surface(cue.object),
            Some(surface(id, End::Desk))
        );
        sim.citizens[0].pos[1] += 0.07;
        for _ in 0..40 {
            sim.step_work_cases(&net, 1. / 30.);
        }
        assert!(sim.work_case(id).unwrap().held);
    }

    #[test]
    fn passive_storm_off_allows_pickup_and_landing_without_clearing_the_mood() {
        let (mut sim, net, id, home, desk) = setup();
        let object = sim.register_work_case(id, home, desk).unwrap();
        sim.set_daily_residents(&[id]).unwrap();
        occupy(&mut sim, home, 1);
        assert!(sim.work_case_departure(0, 41, PlaceKind::Workplace, [20., 14.]));
        let social = &mut sim.citizens[0].last_social;
        social.state = SocialState::StormOff;
        social.speed_scale = 1.24;
        social.expression = social.emotion.expression_intent(social.state);
        for _ in 0..(WALK * 60.).ceil() as usize + 2 {
            sim.step_work_cases(&net, 1. / 60.);
        }
        let cue = sim.work_case(id).unwrap();
        assert_eq!((cue.object, cue.phase, cue.held), (object, "carry", true));
        assert_eq!(sim.citizens[0].last_social.state, SocialState::StormOff);
        occupy(&mut sim, desk, 41);
        for _ in 0..(RELEASE * 60.).ceil() as usize + 3 {
            sim.step_work_cases(&net, 1. / 60.);
        }
        let cue = sim.work_case(id).unwrap();
        assert_eq!((cue.object, cue.phase, cue.held), (object, "parked", false));
        assert_eq!(cue.point, desk.handle);
        assert_eq!(sim.saved_work_case(id).unwrap().unwrap().at, End::Desk);
        assert_eq!(sim.citizens[0].last_social.state, SocialState::StormOff);
    }

    #[test]
    fn storm_off_with_a_partner_hold_speech_or_interruption_still_blocks_pickup() {
        let (mut sim, net, id, home, desk) = setup();
        let object = sim.register_work_case(id, home, desk).unwrap();
        sim.set_daily_residents(&[id]).unwrap();
        occupy(&mut sim, home, 1);
        assert!(sim.work_case_departure(0, 41, PlaceKind::Workplace, [20., 14.]));
        let passive = SocialDirective { state: SocialState::StormOff, ..Default::default() };
        let mut speaking = passive;
        speaking.expression.speaking = 0.1;
        for active in [
            SocialDirective { partner_id: 548, ..passive },
            SocialDirective { hold_position: true, ..passive },
            speaking,
            SocialDirective { state: SocialState::ArgueListen, ..passive },
        ] {
            sim.citizens[0].last_social = active;
            sim.step_work_cases(&net, 1. / 60.);
            assert!(matches!(sim.work_cases.entries[&id].phase, Phase::Pickup(_, _, t) if t == 0.));
        }
        sim.citizens[0].last_social = passive;
        assert!(sim.interrupt_resident(id));
        sim.step_work_cases(&net, 1. / 60.);
        assert!(matches!(sim.work_cases.entries[&id].phase, Phase::Pickup(_, _, t) if t == 0.));
        assert_eq!(sim.work_cases.entries[&id].contacts.on_surface(object), Some(surface(id, End::Home)));
        sim.release_attention(sim.last_time + 4.);
        for _ in 0..61 {
            sim.step_work_cases(&net, 1. / 60.);
        }
        assert!(sim.work_case(id).unwrap().held);
        assert_eq!(sim.citizens[0].held_prop, HeldPropKind::Briefcase);
    }

    #[test]
    fn direct_commute_lifts_and_lands_the_same_case_only_under_live_claims() {
        let (mut sim, net, id, home, desk) = setup();
        let object = sim.register_work_case(id, home, desk).unwrap();
        sim.set_daily_residents(&[id]).unwrap();
        occupy(&mut sim, home, 1);
        assert!(sim.work_case_departure(0, 41, PlaceKind::Workplace, [20., 14.]));
        assert!(sim.saved_work_case(id).is_err());
        for _ in 0..20 {
            sim.step_work_cases(&net, 1. / 30.);
        }
        assert_eq!(sim.work_case(id).unwrap().phase, "grip");
        let mut pose = None;
        sim.work_case_pose(&sim.citizens[0], [0.; 2], &mut pose);
        assert_eq!(pose.unwrap().bag.unwrap().hand.object_id, object);
        sim.citizens[0].last_social.state = SocialState::ChatTalk;
        for _ in 0..40 {
            sim.step_work_cases(&net, 1. / 30.);
        }
        assert!(!sim.work_case(id).unwrap().held);
        sim.citizens[0].last_social.state = SocialState::None;
        for _ in 0..(WALK * 30.).ceil() as usize {
            sim.step_work_cases(&net, 1. / 30.);
        }
        assert!(sim.carrying_work_case(&sim.citizens[0]));
        assert_eq!(sim.work_case(id).unwrap().phase, "carry");
        assert!(sim.work_case_departure(0, 0, PlaceKind::Cafe, [0.4, 1.]));
        assert!(sim.work_case_arrival(&sim.citizens[0], desk.venue, 41));
        occupy(&mut sim, desk, 41);
        sim.venues
            .get_mut(desk.venue)
            .unwrap()
            .release_slot(desk.slot, id);
        sim.sync_interactions(1. / 30.);
        sim.step_work_cases(&net, 1. / 30.);
        assert_eq!(sim.work_case(id).unwrap().phase, "carry");
        occupy(&mut sim, desk, 41);
        for _ in 0..(LAND * 30.).ceil() as usize + 3 {
            sim.step_work_cases(&net, 1. / 30.);
        }
        assert_eq!(sim.work_case(id).unwrap().phase, "release");
        assert_eq!(sim.work_case(id).unwrap().point, desk.handle);
        assert!(sim.saved_work_case(id).is_err());
        for _ in 0..((RELEASE - LAND) * 30.).ceil() as usize {
            sim.step_work_cases(&net, 1. / 30.);
        }
        assert_eq!(sim.work_case(id).unwrap().object, object);
        assert_eq!(sim.saved_work_case(id).unwrap().unwrap().at, End::Desk);
        assert_eq!(sim.citizens[0].held_prop, HeldPropKind::None);
        assert_eq!(
            sim.venues.get(desk.venue).unwrap().slots[desk.slot as usize].occupant,
            id
        );
    }
}
