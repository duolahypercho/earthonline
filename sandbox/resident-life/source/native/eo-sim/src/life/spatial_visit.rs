//! A measured approach owns one native walking leg. Its survey is an
//! immutable observation, never a replacement for the live property owner.
mod table;
mod rest;
pub(super) mod traffic;
use super::{Citizen, CitizenLeg, LifeSim, PedObstacle, PlaceId, WalkPurpose};
use crate::{
    property::{Actor, Address},
    spatial::{
        Change, Destination, Locomotion, Navigator, Phase, Survey,
        courtesy::{Courtesy, Peer},
        mesh::Point,
        perception::{Attention, Cue, Kind},
    },
};
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, sync::Arc};

/// Upper bound on queue operations per active detailed walk, including path reconstruction.
pub const SEARCH_BUDGET: usize = 1024;

#[derive(Default)]
pub(super) struct Visits {
    active: HashMap<u32, Visit>,
    rests: HashMap<u32, rest::Rest>,
    tables: Option<table::Prepared>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cancellation {
    Requested,
    ChangedActor,
    ChangedIntent,
    ChangedScene,
    InvalidMotion,
}

struct Visit {
    index: usize,
    walker: u32,
    place: PlaceId,
    venue: u32,
    block: usize,
    scheduled: Option<super::ScheduleBlock>,
    ordered: bool,
    chair: Option<crate::interaction::MeasuredChair>,
    goal: [f64; 2],
    target: Destination,
    nav: Navigator,
    courtesy: Courtesy,
    ticks: u64,
    fresh_events: bool,
    cancelled: Option<Cancellation>,
    controls: bool,
}

/// Borrowed per-walker evidence. Events belong to the most recent advance.
/// A terminal observation remains available until explicit release. Count
/// a transition once per tick. This interface grants no interaction claims.
pub struct Snapshot<'a> {
    pub actor: Actor,
    pub walker: u32,
    pub place: PlaceId,
    pub venue: u32,
    pub revision: u64,
    pub ticks: u64,
    pub phase: Phase,
    pub cancelled: Option<Cancellation>,
    pub pose: Locomotion,
    pub zone: u32,
    pub room: Option<&'a Address>,
    pub target: &'a Address,
    pub located: bool,
    pub door_radians: Option<f64>,
    pub attention: Option<Attention>,
    pub events: &'a [Change],
    pub visible: &'a [Cue],
    pub seen: &'a [Cue],
    pub remaining: &'a [u32],
}

fn current_goal(c: &Citizen, place: PlaceId) -> Option<[f64; 2]> {
    match c.leg {
        CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(id),
            goal,
            kerb_wait: None,
            crossing_leg: None,
            ..
        } if id == place && goal.into_iter().all(f64::is_finite) => Some(goal),
        _ => None,
    }
}

fn scene(
    life: &LifeSim,
    c: &Citizen,
    place: PlaceId,
    survey: &Survey,
    target: &Destination,
) -> Option<u32> {
    let site = life.observed_property(place)?;
    let registry = life.property_registry()?;
    let actor = life.property_actor(c)?;
    if site.place != place
        || site.revision != survey.revision
        || registry.scope() != &survey.scope
        || survey.scope.seed != life.seed
        || !registry.allows(actor, &site.at, crate::property::Action::Enter)
        || !registry.allows(actor, &target.target.address, target.action)
        || !life.property_allows(c, place)
        || survey
            .spaces
            .iter()
            .any(|s| s.address != site.at || s.source != site.witness)
    {
        return None;
    }
    let at = &target.target.address;
    if at == &site.at {
        return (target.target.source == site.witness).then_some(site.venue);
    }
    let slot = site
        .slots
        .iter()
        .find(|s| &s.at == at && s.witness == target.target.source)?;
    let room = life.venues.get(site.venue)?;
    let (mark, _) = room.chair_aisle(slot.slot)?;
    let (identity, pan) = room.measured_pan(slot.slot)?;
    let contact = life
        .interactions
        .get(crate::interaction::fixture(site.venue, slot.slot))?;
    (target.action == crate::property::Action::Sit
        && slot.kind == super::SmartSlotKind::CafeSeat
        && identity.venue == site.venue
        && identity.slot == slot.slot
        && identity.generation != 0
        && (target.landing as usize) < survey.mesh.len()
        && survey.mesh.point(target.landing) == mark
        && target.face == pan
        && contact.venue == site.venue
        && contact.action == crate::interaction::Use::Sit
        && contact.point == pan
        && !contact.suspended
        && contact.occupant.is_none_or(|id| id == c.id)
        && contact.reserved.is_none_or(|id| id == c.id)
        && life.property_station(c, place, site.venue, slot.slot))
    .then_some(site.venue)
}

impl Visit {
    fn phase(&self) -> Phase {
        if self.cancelled.is_some() {
            Phase::Denied
        } else {
            self.nav.phase()
        }
    }

    fn terminal(&self) -> bool {
        matches!(
            self.phase(),
            Phase::Arrived | Phase::Denied | Phase::Unreachable
        )
    }

    fn snapshot(&self) -> Snapshot<'_> {
        let nav = &self.nav;
        let zone = nav.zone();
        let valid = self.cancelled.is_none();
        let mut pose = nav.state();
        if !valid {
            pose.speed = 0.;
        }
        Snapshot {
            door_radians: nav.door_radians(),
            actor: nav.actor(),
            walker: self.walker,
            place: self.place,
            venue: self.venue,
            revision: nav.site().revision,
            ticks: self.ticks,
            phase: self.phase(),
            cancelled: self.cancelled,
            pose,
            zone,
            room: zone
                .checked_sub(1)
                .and_then(|i| nav.site().spaces.get(i as usize))
                .map(|s| &s.address),
            target: nav.address(),
            located: nav.located(),
            attention: if valid { nav.attention() } else { None },
            events: if valid && self.fresh_events {
                nav.events()
            } else {
                &[]
            },
            visible: if valid { nav.visible() } else { &[] },
            seen: nav.seen(),
            remaining: if valid { nav.remaining() } else { &[] },
        }
    }

    fn schedule_changed(&self, c: &Citizen, hour: f64) -> bool {
        super::active_schedule_block(&c.schedule, hour) != self.block
            || c.schedule.get(self.block).copied() != self.scheduled
    }

    fn intent_changed(&self, life: &LifeSim, c: &Citizen) -> bool {
        !c.materialized
            || c.active_block != self.block
            || current_goal(c, self.place) != Some(self.goal)
            || self.ordered && !life.table_ordered(c.id, self.venue)
            || self.chair.is_some() && !self.ordered && !life.rest_open_on_approach(c.id)
            || life.is_boarding(c.id)
            || life.resident_interrupted(c.id)
    }

    fn still_owns(&self, life: &LifeSim) -> Result<(), Cancellation> {
        let c = life
            .citizens
            .get(self.index)
            .ok_or(Cancellation::ChangedActor)?;
        if life.property_actor(c) != Some(self.nav.actor()) || c.walker_id != self.walker {
            return Err(Cancellation::ChangedActor);
        }
        if self.intent_changed(life, c) {
            return Err(Cancellation::ChangedIntent);
        }
        let p = self.nav.state();
        if c.pos != [p.pos[0], p.pos[2]]
            || c.y != p.pos[1]
            || c.yaw != p.yaw
            || c.gait != p.gait
            || c.speed != p.speed
        {
            return Err(Cancellation::InvalidMotion);
        }
        if self.chair.is_some_and(|chair| {
            life.venues
                .get(self.venue)
                .and_then(|room| room.measured_pan(chair.slot))
                .is_none_or(|(identity, _)| identity != chair)
        }) || scene(life, c, self.place, self.nav.site(), &self.target) != Some(self.venue)
        {
            return Err(Cancellation::ChangedScene);
        }
        Ok(())
    }

    /// A zone changes only on reaching the next vertex. A partial stride
    /// towards the first indoor vertex can already overlap the threshold.
    fn outside(&self) -> bool {
        let mesh = &self.nav.site().mesh;
        self.nav.zone() == 0
            && (self
                .nav
                .remaining()
                .first()
                .is_some_and(|&i| mesh.zone(i) == 0)
                || mesh
                    .nearest(self.nav.state().pos, 0., |i| mesh.zone(i) == 0)
                    .is_some())
    }

    fn stop(&mut self, life: &mut LifeSim, reason: Cancellation) {
        self.cancelled = Some(reason);
        self.fresh_events = false;
        self.controls = reason != Cancellation::ChangedActor;
        if self.controls {
            life.citizens[self.index].speed = 0.;
        }
    }

    /// Keep the cancellation tick exclusive. On a later tick, only an
    /// unblocked exterior resident may resume the ordinary schedule.
    fn resume_outside(&self, life: &mut LifeSim, hour: f64) -> bool {
        let c = &life.citizens[self.index];
        let p = self.nav.state();
        if !self.outside()
            || !c.materialized
            || life.is_boarding(c.id)
            || life.resident_interrupted(c.id)
            || [c.pos[0], c.y, c.pos[1]] != p.pos
            || (self.ordered
                && !life.table_ordered(c.id, self.venue)
                && !self.schedule_changed(c, hour))
        {
            return false;
        }
        if let CitizenLeg::Walking {
            goal,
            purpose,
            kerb_wait,
            crossing_leg,
            ..
        } = c.leg
        {
            if kerb_wait.is_some()
                || crossing_leg.is_some()
                || !goal.into_iter().all(f64::is_finite)
            {
                return false;
            }
            if current_goal(c, self.place) == Some(self.goal)
                && scene(life, c, self.place, self.nav.site(), &self.target) != Some(self.venue)
            {
                return false;
            }
            life.install_walk_leg(self.index, goal, purpose, None);
            life.citizens[self.index].y = p.pos[1];
        }
        true
    }
}

/// Closest horizontal separation of two moving bodies during one step.
fn clear(a: Point, b: Point, radius: f64, other: &PedObstacle, dt: f64) -> bool {
    let dx = a[0] - other.pos[0];
    let dz = a[2] - other.pos[1];
    let vx = b[0] - a[0] - other.vel[0] * dt;
    let vz = b[2] - a[2] - other.vel[1] * dt;
    let sq = vx * vx + vz * vz;
    let t = if sq > 1e-12 {
        (-(dx * vx + dz * vz) / sq).clamp(0., 1.)
    } else {
        0.
    };
    let gap = radius + other.radius;
    (dx + vx * t).powi(2) + (dz + vz * t).powi(2) >= gap * gap
}

impl LifeSim {
    pub fn start_spatial_walk(
        &mut self,
        id: u32,
        place: PlaceId,
        survey: Arc<Survey>,
        target: Destination,
        start: u32,
    ) -> Result<()> {
        self.start_visit(id, place, survey, target, start, false)
    }

    /// Headless pilot convenience. Only an already materialized, stationary
    /// resident at their own portal can supply a replay leg. The
    /// surveyed point must coincide with the resident's existing feet.
    pub fn start_spatial_replay(
        &mut self,
        id: u32,
        place: PlaceId,
        survey: Arc<Survey>,
        target: Destination,
        start: u32,
    ) -> Result<()> {
        self.start_visit(id, place, survey, target, start, true)
    }

    fn start_visit(
        &mut self,
        id: u32,
        place: PlaceId,
        survey: Arc<Survey>,
        target: Destination,
        start: u32,
        replay: bool,
    ) -> Result<()> {
        ensure!(
            !self.spatial_visits.active.contains_key(&id),
            "resident already has a spatial visit"
        );
        let mut matches = self.citizens.iter().enumerate().filter(|(_, c)| c.id == id);
        let (index, c) = matches.next().context("missing spatial resident")?;
        ensure!(
            matches.next().is_none()
                && c.materialized
                && !self.is_boarding(id)
                && !self.resident_interrupted(id),
            "ambiguous or unavailable spatial resident"
        );
        let actor = self.property_actor(c).context("unbound spatial resident")?;
        let venue = scene(self, c, place, &survey, &target)
            .context("stale or unauthorized spatial destination")?;
        let goal = if replay {
            ensure!(
                matches!(c.leg, CitizenLeg::InsidePortal {
                place_id, macro_dest: None, .. } if place_id == c.home_place)
                    && c.speed == 0.
                    && self
                        .places
                        .get(c.home_place)
                        .is_some_and(|p| p.door.pos == c.pos),
                "expected stationary home portal"
            );
            self.places
                .get(place)
                .context("missing replay destination")?
                .door
                .pos
        } else {
            current_goal(c, place).context("no active walk to this address")?
        };
        let destination = self.places.get(place).context("missing destination")?;
        ensure!(
            goal == destination.door.pos || self.fitted_entrance(place) == Some(goal),
            "walking goal does not belong to the observed property"
        );
        ensure!(
            (start as usize) < survey.mesh.len() && survey.mesh.zone(start) == 0,
            "expected a surveyed exterior start"
        );
        let point = survey.mesh.point(start);
        ensure!(
            c.pos == [point[0], point[2]] && (c.y.is_nan() || (c.y - point[1]).abs() <= 1e-5),
            "surveyed start is not at the resident's feet"
        );
        let pose = Locomotion {
            pos: point,
            yaw: c.yaw,
            speed: c.speed,
            gait: c.gait,
        };
        let registry = self
            .property_registry()
            .context("missing spatial registry")?;
        let nav = Navigator::begin(survey, registry, actor, target.clone(), start, pose)?;
        let visit = Visit {
            index,
            walker: c.walker_id,
            place,
            venue,
            block: c.active_block,
            scheduled: c.schedule.get(c.active_block).copied(),
            ordered: self.table_ordered(c.id, venue),
            chair: None,
            goal,
            target,
            nav,
            courtesy: Courtesy::new(u64::from(c.walker_id)),
            ticks: 0,
            fresh_events: false,
            cancelled: None,
            controls: true,
        };
        let c = &mut self.citizens[index];
        if replay {
            c.leg = CitizenLeg::Walking {
                goal,
                purpose: WalkPurpose::ToPlace(place),
                route: None,
                step_idx: 0,
                footway: crate::network::NONE,
                arc: 0.,
                dir: 1,
                kerb_wait: None,
                crossing_leg: None,
            };
        }
        c.y = point[1];
        self.spatial_visits.active.insert(id, visit);
        Ok(())
    }

    pub fn spatial_visit(&self, id: u32) -> Option<Snapshot<'_>> {
        self.spatial_visits.active.get(&id).map(Visit::snapshot)
    }

    pub(crate) fn spatial_latch_candidates(&self) -> impl Iterator<Item = usize> + '_ {
        self.spatial_visits.active.values()
            .filter(|v| v.controls && v.chair.is_some())
            .map(|v| v.index)
    }

    pub(super) fn spatial_visit_controls(&self, id: u32) -> bool {
        self.spatial_visits
            .active
            .get(&id)
            .is_some_and(|v| v.controls)
    }

    /// Run before schedule and boarding skips. The current schedule block is
    /// frozen while the navigator owns the leg, so compare the live clock too.
    pub(super) fn prepare_spatial_visits(&mut self, hour: f64) {
        if self.spatial_visits.active.is_empty() {
            self.retire_cancelled_rests();
            return;
        }
        let mut visits = std::mem::take(&mut self.spatial_visits.active);
        visits.retain(|_, v| {
            if !v.controls {
                return true;
            }
            let owner = self.citizens.get(v.index).is_some_and(|c| {
                c.walker_id == v.walker && self.property_actor(c) == Some(v.nav.actor())
            });
            if !owner {
                v.stop(self, Cancellation::ChangedActor);
            } else if v.chair.is_some() && !v.ordered && (v.cancelled.is_some()
                || matches!(v.phase(),Phase::Denied|Phase::Unreachable)) {
                return !self.leave_denied_rest(v);
            } else if v.cancelled == Some(Cancellation::ChangedIntent) {
                return !v.resume_outside(self, hour);
            } else if v.cancelled.is_none() {
                let c = &self.citizens[v.index];
                if v.intent_changed(self, c) || self.enable_routines && v.schedule_changed(c, hour)
                {
                    v.stop(self, Cancellation::ChangedIntent);
                }
            }
            true
        });
        self.spatial_visits.active = visits;
        self.retire_cancelled_rests();
    }

    pub(super) fn spatial_attention(&self, id: u32, origin: [f64; 2]) -> Option<([f32; 3], f32)> {
        let v = self.spatial_visits.active.get(&id)?;
        if !v.controls || v.cancelled.is_some() {
            return None;
        }
        let attention = v.nav.attention()?;
        let [x, y, z] = attention.cue.at;
        Some((
            [(x - origin[0]) as f32, y as f32, (z - origin[1]) as f32],
            attention.weight,
        ))
    }

    /// Stop in place. A revoked room cannot send its occupant back through
    /// an old entrance. Explicit release is only safe outside the building.
    pub fn cancel_spatial_walk(&mut self, id: u32) -> bool {
        let Some(v) = self.spatial_visits.active.get_mut(&id) else {
            return false;
        };
        if v.terminal() {
            return false;
        }
        v.cancelled = Some(Cancellation::Requested);
        if let Some(c) = self.citizens.get_mut(v.index)
            && c.id == id
            && c.walker_id == v.walker
            && current_goal(c, v.place) == Some(v.goal)
        {
            c.speed = 0.;
        }
        true
    }

    /// Release a stopped exterior visit back to the ordinary walk planner.
    /// Its old route cursor is stale. Replan at the current feet on the next
    /// normal step. Indoor handoff requires a separately validated exit.
    pub fn release_spatial_walk(&mut self, id: u32) -> bool {
        let Some(v) = self.spatial_visits.active.get(&id) else {
            return false;
        };
        if !v.terminal() || v.controls && !v.outside() {
            return false;
        }
        if v.controls {
            let Some(c) = self.citizens.get(v.index) else {
                return false;
            };
            if c.id != id
                || c.walker_id != v.walker
                || self.property_actor(c) != Some(v.nav.actor())
                || current_goal(c, v.place) != Some(v.goal)
                || [c.pos[0], c.y, c.pos[1]] != v.nav.state().pos
            {
                return false;
            }
            let (index, goal, place, height) = (v.index, v.goal, v.place, c.y);
            self.install_walk_leg(index, goal, WalkPurpose::ToPlace(place), None);
            self.citizens[index].y = height;
        }
        self.spatial_visits.active.remove(&id);
        self.retire_cancelled_rests();
        true
    }

    pub fn advance_spatial_walk(
        &mut self,
        id: u32,
        dt: f64,
        free: impl FnMut(Point, Point, f64) -> bool,
    ) -> Result<Phase> {
        self.advance_visit(id, dt, None, free)
    }

    #[cfg(test)]
    fn step_spatial_visit(&mut self, index: usize, dt: f64, peds: &[PedObstacle]) -> bool {
        self.spatial_step_with_traffic(index, dt, peds, None)
    }

    pub(super) fn spatial_step_with_traffic(
        &mut self,
        index: usize,
        dt: f64,
        peds: &[PedObstacle],
        traffic: Option<&traffic::Traffic>,
    ) -> bool {
        let id = self.citizens[index].id;
        if !self.spatial_visit_controls(id) {
            return false;
        }
        if self
            .advance_visit(id, dt, Some(peds), |a, b, r| {
                traffic.is_none_or(|obstacles| obstacles.clear(a, b, r, dt))
            })
            .is_err()
        {
            self.cancel_spatial_walk(id);
        }
        self.hand_off_spatial_table(id) || self.spatial_visit_controls(id)
    }

    fn passage_peer(&self, v: &Visit, body: PedObstacle, dt: f64) -> Option<(Peer, usize)> {
        if body.is_player || body.id == v.walker || (body.radius != 0.30 && body.radius != 0.36) {
            return None;
        }
        let mut people = self
            .citizens
            .iter()
            .enumerate()
            .filter(|(_, c)| c.walker_id == body.id);
        let (index, c) = people.next()?;
        // Obstacles use walker IDs. Carts can share an ID, and an earlier
        // resident may already have advanced since the obstacle snapshot.
        if people.next().is_some()
            || !c.materialized
            || !matches!(
                c.leg,
                CitizenLeg::Walking {
                    crossing_leg: None,
                    kerb_wait: None,
                    ..
                }
            )
            || self.is_boarding(c.id)
            || !c.y.is_finite()
            || (c.pos[0] - body.pos[0]).hypot(c.pos[1] - body.pos[1]) > 3.5 * dt
        {
            return None;
        }
        let face = Cue {
            id: u64::from(c.walker_id),
            at: crate::cafe_life::partner_eye(c, c.y),
            kind: Kind::Person,
        };
        if !v.nav.sees_now(face) {
            return None;
        }
        let pose = Locomotion {
            pos: [c.pos[0], c.y, c.pos[1]],
            yaw: c.yaw,
            speed: c.speed,
            gait: c.gait,
        };
        Some((Peer { face, pose }, index))
    }

    fn observe_passage(
        &mut self,
        v: &mut Visit,
        dt: f64,
        peds: &[PedObstacle],
        blocker: Option<PedObstacle>,
    ) {
        let pose = v.nav.state();
        let events = v.nav.events();
        let body = if events.contains(&Change::Yield) {
            // A leaf can stop the walk without calling the pedestrian sweep.
            blocker
        } else {
            let distance = |p: &PedObstacle| (pose.pos[0] - p.pos[0]).hypot(pose.pos[2] - p.pos[1]);
            blocker.or_else(|| {
                peds.iter()
                    .filter(|p| p.id != v.walker && distance(p) <= 2.15)
                    .min_by(|a, b| distance(a).total_cmp(&distance(b)))
                    .copied()
            })
        };
        let observed = body.and_then(|p| self.passage_peer(v, p, dt));
        let Some((peer, other)) = observed else {
            v.courtesy.step(dt, pose, None, events, false);
            return;
        };
        let time = self.last_time;
        let a = &self.citizens[v.index];
        let b = &self.citizens[other];
        let engaged = !self.dialogue.passage_available(a.id, b.id, time)
            || [a, b].iter().any(|c| {
                c.last_social.state != crate::output::SocialState::None
                    || self.resident_interrupted(c.id)
                    || self.last_crime_directives.contains_key(&c.id)
                    || self.last_story_directives.contains_key(&c.id)
                    || self.gathering_trip(c.id)
            });
        if let Some(remark) = v.courtesy.step(dt, pose, Some(peer), events, engaged) {
            let speaker = self.dialogue_actor_input(a, time);
            let listener = self.dialogue_actor_input(b, time);
            self.dialogue
                .acknowledge_passage(&speaker, &listener, remark, time);
        }
    }

    fn advance_visit(
        &mut self,
        id: u32,
        dt: f64,
        peds: Option<&[PedObstacle]>,
        mut free: impl FnMut(Point, Point, f64) -> bool,
    ) -> Result<Phase> {
        ensure!(
            dt.is_finite() && dt > 0. && dt <= 0.1,
            "invalid spatial step"
        );
        let mut v = self
            .spatial_visits
            .active
            .remove(&id)
            .context("no spatial visit")?;
        v.fresh_events = false;
        if v.cancelled.is_none()
            && let Err(reason) = v.still_owns(self)
        {
            v.stop(self, reason);
        }
        if !v.terminal() {
            let c = &self.citizens[v.index];
            let registry = self
                .property_registry()
                .expect("validated spatial registry");
            let revision = v.nav.site().revision;
            v.nav.set_door_sample(self.interactions.door_leaf(v.venue));
            let mut blocker = None;
            let motion = v.nav.tick(
                registry,
                revision,
                dt,
                c.cruise_speed,
                SEARCH_BUDGET,
                |a, b, r| {
                    let clear_people = if let Some(peds) = peds {
                        let mut hits = peds
                            .iter()
                            .filter(|other| other.id != c.walker_id && !clear(a, b, r, other, dt));
                        let first = hits.next();
                        // Only the last failing sweep can explain this stop.
                        // Multiple overlapping bodies have no unique addressee.
                        if first.is_some() {
                            blocker = first.copied().filter(|_| hits.next().is_none());
                        }
                        first.is_none()
                    } else {
                        self.player_pos.is_none_or(|player| {
                            clear(
                                a,
                                b,
                                r,
                                &PedObstacle {
                                    id: crate::behavior::PLAYER_ACTOR_ID,
                                    pos: [player[0], player[2]],
                                    vel: [0.; 2],
                                    radius: 0.42,
                                    is_player: true,
                                },
                                dt,
                            )
                        }) && self
                            .citizens
                            .iter()
                            .filter(|other| {
                                other.materialized
                                    && other.id != id
                                    && !matches!(
                                        other.leg,
                                        CitizenLeg::InsidePortal { .. }
                                            | CitizenLeg::Driving { .. }
                                    )
                            })
                            .all(|other| {
                                let (s, z) = other.yaw.sin_cos();
                                clear(
                                    a,
                                    b,
                                    r,
                                    &PedObstacle {
                                        id: other.walker_id,
                                        pos: other.pos,
                                        vel: [s * other.speed, z * other.speed],
                                        radius: if other.profile.age_group == super::AgeGroup::Child
                                        {
                                            0.30
                                        } else {
                                            0.36
                                        },
                                        is_player: false,
                                    },
                                    dt,
                                )
                            })
                    };
                    clear_people && free(a, b, r)
                },
            );
            v.ticks = v.ticks.saturating_add(1);
            v.fresh_events = true;
            let c = &mut self.citizens[v.index];
            match motion {
                Ok(p) => {
                    c.pos = [p.pos[0], p.pos[2]];
                    c.y = p.pos[1];
                    c.yaw = p.yaw;
                    c.speed = p.speed;
                    c.gait = p.gait;
                    if self.enable_behavior
                        && let Some(peds) = peds
                    {
                        self.observe_passage(&mut v, dt, peds, blocker);
                    }
                }
                Err(_) => {
                    v.cancelled = Some(Cancellation::InvalidMotion);
                    c.speed = 0.;
                }
            }
        }
        let phase = v.phase();
        self.spatial_visits.active.insert(id, v);
        Ok(phase)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        life::property_access::LoadedProperty,
        property::{Access, Action, Document, Node, Principal, Registry, SCHEMA, Scope, Tag},
        spatial::{Space, mesh::Mesh, perception::Kind, solid::Solids},
        venues::house_layout,
    };

    fn fixture() -> (LifeSim, u32, u32, Arc<Survey>, Destination) {
        fixture_with_wall(false)
    }

    fn fixture_with_wall(wall: bool) -> (LifeSim, u32, u32, Arc<Survey>, Destination) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(0., 5);
        let citizen = &life.citizens[0];
        let id = citizen.id;
        let actor = Actor {
            resident: id,
            household: citizen.profile.household_id,
        };
        let place = citizen.home_place;
        let home = life.places.get(place).unwrap();
        let [x, z] = home.door.pos;
        let venue = life.venues.register(house_layout(
            &home.building_id,
            "home",
            home.door.pos,
            home.door.normal,
            2.,
        ));
        let building = Address::building(home.building_id.clone());
        let floor = Address {
            level: Some(0),
            ..building.clone()
        };
        let room = Address {
            room: Some("hall".into()),
            ..floor.clone()
        };
        let nodes = [building, floor, room]
            .into_iter()
            .map(|at| Node {
                at,
                name: "fixture".into(),
                kind: "space".into(),
                asset: None,
                plan: Some("fixture".into()),
                possible: vec![Action::Enter],
            })
            .collect::<Vec<_>>();
        let mut tag = Tag::new(&nodes[0]);
        tag.access = Access::Private;
        tag.residents.push(Principal::Resident(id));
        let scope = Scope {
            map: "fixture".into(),
            world: 2,
            seed: life.seed,
        };
        let doc = Document {
            version: SCHEMA,
            scope: scope.clone(),
            tags: vec![tag],
        };
        let space = Space {
            address: nodes[2].at.clone(),
            source: nodes[2].witness(),
        };
        let registry = Registry::compile(doc, &scope, nodes, &[actor]).unwrap();
        life.install_properties(registry, &scope).unwrap();
        life.bind_property_space(LoadedProperty {
            place,
            venue,
            revision: 11,
            at: space.address.clone(),
            witness: space.source.clone(),
            slots: Vec::new(),
        })
        .unwrap();
        let mesh = Mesh::new(
            vec![[x, 2., z], [x, 2., z - 0.6], [x, 2., z - 1.4]],
            vec![0, 1, 1],
            vec![[0, 1], [1, 2]],
        )
        .unwrap();
        let mut survey = Survey::new(
            scope,
            11,
            mesh,
            vec![space.clone()],
            vec![Cue {
                id: 81,
                at: [x, 3.6, z - 0.2],
                kind: Kind::Entrance,
            }],
            if wall {
                vec![crate::spatial::perception::Occluder {
                    id: 82,
                    ring: vec![[x - 1., z - 0.55], [x + 1., z - 0.55]],
                    y: [2., 4.],
                }]
            } else {
                Vec::new()
            },
            Solids::new(Vec::new()).unwrap(),
            Vec::new(),
            0.36,
            1.72,
        )
        .unwrap();
        survey.bind_entrance(81, &space.address.building).unwrap();
        let goal = Destination {
            target: space,
            action: Action::Enter,
            frontage: 0,
            entrance: 81,
            landing: 2,
            face: [x, 2., z - 2.],
        };
        assert!(life.follow_citizen(Some(id)));
        (life, id, place, Arc::new(survey), goal)
    }

    #[test]
    fn spatial_visit_checks_origin_and_keeps_the_arrival_in_the_observed_room() {
        let (mut life, id, place, survey, target) = fixture();
        assert!(
            life.start_spatial_walk(id, place, survey.clone(), target.clone(), 0)
                .is_err()
        );
        assert!(
            life.start_spatial_replay(id, place, survey.clone(), target.clone(), 1)
                .is_err()
        );
        assert!(
            life.start_spatial_replay(id, place, survey.clone(), target.clone(), 0)
                .is_ok()
        );
        assert!(
            life.start_spatial_walk(id, place, survey.clone(), target.clone(), 0)
                .is_err()
        );
        let mut arrivals = 0;
        let mut previous = life.citizens[0].pos;
        for _ in 0..900 {
            let phase = life
                .advance_spatial_walk(id, 1. / 60., |_, _, _| true)
                .unwrap();
            let state = life.spatial_visit(id).unwrap();
            let c = &life.citizens[0];
            assert_eq!([c.pos[0], c.y, c.pos[1]], state.pose.pos);
            assert!((c.pos[0] - previous[0]).hypot(c.pos[1] - previous[1]) < 0.06);
            previous = c.pos;
            arrivals += state
                .events
                .iter()
                .filter(|&&e| e == Change::Arrived)
                .count();
            if phase == Phase::Arrived {
                break;
            }
        }
        assert_eq!(arrivals, 1);
        let state = life.spatial_visit(id).unwrap();
        assert_eq!(state.room, Some(&target.target.address));
        assert_eq!(state.pose.pos, survey.mesh.point(2));
        assert_eq!(state.pose.speed, 0.);
        assert!(!life.release_spatial_walk(id));
        assert!(life.step_spatial_visit(0, 1. / 60., &[]));
        assert!(life.spatial_visit(id).unwrap().events.is_empty());
        assert_eq!(life.citizens[0].pos, previous);
    }

    #[test]
    fn spatial_visit_cancels_on_unload_and_never_moves_a_replaced_actor() {
        let (mut life, id, place, survey, target) = fixture();
        life.start_spatial_replay(id, place, survey.clone(), target.clone(), 0)
            .unwrap();
        let before = life.citizens[0].pos;
        assert!(life.unload_property_space(place, 11));
        assert_eq!(
            life.advance_spatial_walk(id, 1. / 60., |_, _, _| true)
                .unwrap(),
            Phase::Denied
        );
        assert_eq!(
            life.spatial_visit(id).unwrap().cancelled,
            Some(Cancellation::ChangedScene)
        );
        assert_eq!(life.citizens[0].pos, before);
        assert!(life.release_spatial_walk(id));
        let (mut life, id, place, survey, target) = fixture();
        life.start_spatial_replay(id, place, survey, target, 0)
            .unwrap();
        life.citizens[0].walker_id += 1;
        assert!(!life.step_spatial_visit(0, 1. / 60., &[]));
        assert_eq!(
            life.spatial_visit(id).unwrap().cancelled,
            Some(Cancellation::ChangedActor)
        );
        assert_eq!(life.citizens[0].pos, before);
        assert!(life.release_spatial_walk(id));
    }

    #[test]
    fn spatial_visit_clock_change_owns_stop_tick_then_replans_outside() {
        let (mut life, id, place, survey, target) = fixture();
        life.enable_routines = true;
        let c = &mut life.citizens[0];
        let mut first = c.schedule[c.active_block];
        first.start_hour = 0.;
        c.schedule = vec![
            first,
            super::super::ScheduleBlock {
                start_hour: 8.,
                ..first
            },
        ];
        c.active_block = 0;
        life.start_spatial_replay(id, place, survey, target, 0)
            .unwrap();
        let c = &mut life.citizens[0];
        if let CitizenLeg::Walking { step_idx, arc, .. } = &mut c.leg {
            *step_idx = 2;
            *arc = 42.;
        }
        let feet = [c.pos[0], c.y, c.pos[1]];
        life.prepare_spatial_visits(7.);
        assert_eq!(life.spatial_visit(id).unwrap().cancelled, None);
        life.prepare_spatial_visits(8.);
        assert!(life.step_spatial_visit(0, 1. / 60., &[]));
        let stop = life.spatial_visit(id).unwrap();
        assert_eq!(stop.cancelled, Some(Cancellation::ChangedIntent));
        assert_eq!(stop.ticks, 0);
        assert_eq!(stop.pose.pos, feet);
        assert_eq!(life.citizens[0].active_block, 0);
        life.prepare_spatial_visits(8.);
        assert!(!life.spatial_visit_controls(id));
        let c = &life.citizens[0];
        assert_eq!([c.pos[0], c.y, c.pos[1]], feet);
        assert!(matches!(c.leg, CitizenLeg::Walking {
            route: None, step_idx: 0, arc: 0., purpose: WalkPurpose::ToPlace(p), ..
        } if p == place));
    }

    #[test]
    fn spatial_visit_boarding_stops_before_the_movement_loop() {
        let (mut life, id, place, survey, target) = fixture();
        life.start_spatial_replay(id, place, survey, target, 0)
            .unwrap();
        let feet = life.citizens[0].pos;
        life.hold_driver(1, Some(id));
        life.prepare_spatial_visits(0.);
        assert_eq!(
            life.spatial_visit(id).unwrap().cancelled,
            Some(Cancellation::ChangedIntent)
        );
        life.prepare_spatial_visits(0.);
        assert!(life.step_spatial_visit(0, 1. / 60., &[]));
        assert_eq!(life.citizens[0].pos, feet);
        assert_eq!(life.citizens[0].speed, 0.);
    }

    #[test]
    fn spatial_visit_interrupt_on_threshold_or_inside_keeps_exclusive_grounding() {
        for indoor in [false, true] {
            let (mut life, id, place, survey, target) = fixture();
            let origin = survey.mesh.point(0);
            life.start_spatial_replay(id, place, survey, target, 0)
                .unwrap();
            for _ in 0..900 {
                life.advance_spatial_walk(id, 1. / 60., |_, _, _| true)
                    .unwrap();
                let state = life.spatial_visit(id).unwrap();
                if state.pose.pos != origin && (state.zone != 0) == indoor {
                    break;
                }
            }
            let state = life.spatial_visit(id).unwrap();
            assert_eq!(state.zone != 0, indoor);
            let feet = state.pose.pos;
            assert_ne!(feet, origin);
            life.citizens[0].active_block += 1;
            assert!(life.step_spatial_visit(0, 1. / 60., &[]));
            assert_eq!(
                life.spatial_visit(id).unwrap().cancelled,
                Some(Cancellation::ChangedIntent)
            );
            life.prepare_spatial_visits(0.);
            assert!(!life.release_spatial_walk(id));
            assert!(life.step_spatial_visit(0, 1. / 60., &[]));
            let c = &life.citizens[0];
            assert_eq!([c.pos[0], c.y, c.pos[1]], feet);
            assert_eq!(c.speed, 0.);
        }
    }

    #[test]
    fn spatial_visit_invalid_motion_does_not_run_the_old_leg() {
        let (mut life, id, place, survey, target) = fixture();
        life.start_spatial_replay(id, place, survey, target, 0)
            .unwrap();
        life.citizens[0].yaw += 0.1;
        let yaw = life.citizens[0].yaw;
        assert!(life.step_spatial_visit(0, 1. / 60., &[]));
        assert_eq!(
            life.spatial_visit(id).unwrap().cancelled,
            Some(Cancellation::InvalidMotion)
        );
        assert_eq!(life.citizens[0].yaw, yaw);
        assert_eq!(life.citizens[0].speed, 0.);
    }

    #[test]
    fn spatial_visit_speaks_only_to_the_visible_resident_who_caused_the_yield() {
        for (wall, ambiguous, enabled) in [
            (false, false, true),
            (true, false, true),
            (false, true, true),
            (false, false, false),
        ] {
            let (mut life, id, place, survey, target) = fixture_with_wall(wall);
            let [x, y, z] = survey.mesh.point(0);
            life.enable_behavior = enabled;
            life.citizens[0].yaw = std::f64::consts::PI;
            life.citizens[0].cruise_speed = 1.;
            life.start_spatial_replay(id, place, survey, target, 0)
                .unwrap();
            let leg = life.citizens[0].leg.clone();
            let other = &mut life.citizens[1];
            other.materialized = true;
            other.leg = leg;
            other.pos = [x, z - 1.28];
            other.y = y;
            other.yaw = 0.;
            other.speed = 0.;
            other.profile.age_group = super::super::AgeGroup::Adult;
            let listener = other.id;
            let mut bodies = vec![PedObstacle {
                id: other.walker_id,
                pos: other.pos,
                vel: [0.; 2],
                radius: 0.36,
                is_player: false,
            }];
            if ambiguous {
                bodies.push(PedObstacle {
                    id: crate::behavior::PLAYER_ACTOR_ID,
                    is_player: true,
                    ..bodies[0]
                });
            }
            let mut yields = 0;
            for tick in 0..65 {
                life.last_time = f64::from(tick) / 60.;
                assert!(life.step_spatial_visit(0, 1. / 60., &bodies));
                if life
                    .spatial_visit(id)
                    .unwrap()
                    .events
                    .contains(&Change::Yield)
                {
                    yields += 1;
                }
            }
            assert_eq!(yields, 1);
            let lines = life.recent_dialogue_events();
            assert_eq!(lines.len(), usize::from(!wall && !ambiguous && enabled));
            if let Some(line) = lines.first() {
                assert_eq!((line.speaker_id, line.listener_id), (id, Some(listener)));
                assert!(!line.exchange && !line.pre_authored_by_llm);
            }
        }
    }

    #[test]
    fn spatial_visit_checks_a_crossing_body_between_its_two_endpoints() {
        let other = PedObstacle {
            id: 1,
            pos: [-1., 0.],
            vel: [2., 0.],
            radius: 0.3,
            is_player: false,
        };
        assert!(!clear([0.; 3], [0.; 3], 0.36, &other, 1.));
        assert!(clear([0.; 3], [0.; 3], 0.36, &other, 0.1));
    }
}
