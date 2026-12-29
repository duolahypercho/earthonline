//! Fast, local navigation. The planner supplies a purpose and an address. A
//! walk is generated from the current support graph, witnessed entrances,
//! permissions and the obstacles this particular walker has encountered.
//! No model, renderer or blocking operation belongs on this path.
pub mod cook;
pub mod courtesy;
pub mod deliberation;
pub mod door;
pub mod finish;
pub mod frontage;
mod glance;
pub mod ground;
mod latch;
pub mod mesh;
pub mod perception;
pub mod recorded;
pub mod solid;
#[cfg(test)]
mod tests;

use crate::geom::normalize_angle;
use crate::pedestrians::cadence_for_speed;
use crate::property::{Action, Actor, Address, Registry, Scope, Witness};
use anyhow::{Result, ensure};
use mesh::{Mesh, Point, Progress, Search};
use perception::{Attention, Cue, Kind, Occluder, Perception};
use solid::Solids;
use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

/// The source must also validate each walkable edge in the player world.
/// Zero is the exterior zone. All other zones index observed spaces as i+1.
#[derive(Clone, Debug)]
pub struct Space {
    pub address: Address,
    pub source: Witness,
}
#[derive(Clone, Debug)]
pub struct Destination {
    /// The exact space or object, never a mesh type or a render slot.
    pub target: Space,
    pub action: Action,
    /// A publicly reachable frontage near the address. It does not license
    /// the actual boundary crossing. Recognition of the entrance does.
    pub frontage: u32,
    /// The observed entrance identifier. Required when starting outside.
    pub entrance: u64,
    /// Verified approach on the correct side of the target, e.g. by a chair.
    pub landing: u32,
    /// The point to face on arrival.
    pub face: Point,
}

pub struct Survey {
    pub scope: Scope,
    pub revision: u64,
    pub mesh: Mesh,
    pub spaces: Vec<Space>,
    cues: Arc<[Cue]>,
    vision_index: Arc<perception::VisionIndex>,
    doors: HashMap<u64, door::Door>,
    /// Vision includes walls. Geometry of individual detectable objects is
    /// also used by the final independent capsule sweep.
    sight: Arc<[Occluder]>,
    pub solids: Solids,
    /// Each sampled arc lists the physical objects capable of obstructing it.
    /// Permanent shell/ground defects have already removed those arcs.
    affected: Arc<HashMap<(u32, u32), Vec<u64>>>,
    entrances: HashMap<u64, (String, Point)>,
    public_faces: HashMap<u64, Vec<frontage::Face>>,
    pub radius: f64,
    pub standing: f64,
}
impl Survey {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scope: Scope,
        revision: u64,
        mesh: Mesh,
        spaces: Vec<Space>,
        cues: Vec<Cue>,
        sight: Vec<Occluder>,
        solids: Solids,
        affected: Vec<(u32, u32, u64)>,
        radius: f64,
        standing: f64,
    ) -> Result<Self> {
        scope.check()?;
        ensure!(
            revision != 0 && (0.15..=0.65).contains(&radius) && (1.0..=2.5).contains(&standing),
            "invalid survey revision or body"
        );
        ensure!(
            spaces.iter().all(|s| s.address.space()
                && s.address.room.is_some()
                && s.address.check().is_ok())
                && (0..mesh.len()).all(|i| mesh.zone(i as u32) as usize <= spaces.len()),
            "invalid observed room"
        );
        ensure!(
            cues.iter().all(|c| c.at.into_iter().all(f64::is_finite)),
            "bad observed cue"
        );
        let mut index: HashMap<_, Vec<_>> = HashMap::new();
        for (a, b, id) in affected {
            ensure!(
                (a as usize) < mesh.len() && (b as usize) < mesh.len(),
                "obstruction outside graph"
            );
            index.entry(pair(a, b)).or_default().push(id);
        }
        Ok(Self {
            scope,
            revision,
            mesh,
            spaces,
            vision_index: Arc::new(perception::VisionIndex::new(&cues, &sight)),
            doors: HashMap::new(),
            cues: cues.into(),
            sight: sight.into(),
            solids,
            affected: Arc::new(index),
            entrances: HashMap::new(),
            public_faces: HashMap::new(),
            radius,
            standing,
        })
    }
    /// Bind one observed threshold to its authoritative kit or building key.
    /// Competing signs and nearby occupancies must not be interchangeable.
    pub fn bind_entrance(&mut self, id: u64, building: &str) -> Result<()> {
        let mut points = self.cues.iter().filter(|c| c.id == id);
        let Some(cue) = points.next() else {
            anyhow::bail!("missing threshold cue")
        };
        ensure!(
            cue.kind == Kind::Entrance
                && points.next().is_none()
                && !self.entrances.contains_key(&id)
                && self.spaces.iter().any(|s| s.address.building == building),
            "unknown or ambiguous entrance"
        );
        self.entrances.insert(id, (building.to_owned(), cue.at));
        Ok(())
    }
    pub fn cues(&self) -> &[Cue] {
        &self.cues
    }
    pub fn sight(&self) -> &[Occluder] {
        &self.sight
    }
    pub fn bind_door(&mut self, door: door::Door) -> Result<()> {
        door.validate()?;
        let entrance = self
            .entrances
            .get(&door.id)
            .ok_or_else(|| anyhow::anyhow!("unbound door"))?;
        ensure!(
            diff(entrance.1, door.centre) < 0.5 && !self.doors.contains_key(&door.id),
            "wrong or duplicate leaf"
        );
        self.doors.insert(door.id, door);
        Ok(())
    }
    pub fn door(&self, id: u64) -> Option<door::Door> {
        self.doors.get(&id).copied()
    }
    fn valid(&self, node: u32) -> bool {
        (node as usize) < self.mesh.len()
    }
    pub fn zone_at(&self, node: u32) -> Option<&Space> {
        self.mesh
            .zone(node)
            .checked_sub(1)
            .and_then(|i| self.spaces.get(i as usize))
    }
    fn matches(&self, registry: &Registry, site: &Space) -> bool {
        registry
            .node(&site.address)
            .is_some_and(|n| n.witness() == site.source)
    }
    fn authorised(&self, registry: &Registry, actor: Actor, dest: &Destination) -> bool {
        if registry.scope() != &self.scope
            || !self.valid(dest.landing)
            || !self.valid(dest.frontage)
            || !self.matches(registry, &dest.target)
            || !registry.allows(actor, &dest.target.address, dest.action)
        {
            return false;
        }
        let Some(room) = self.zone_at(dest.landing) else {
            return false;
        };
        let mut a = dest.target.address.clone();
        a.object = None;
        a.part = None;
        room.address == a && self.matches(registry, room)
    }
}
fn pair(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}
fn diff(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[2] - b[2])
}
fn length(a: Point, b: Point) -> f64 {
    diff(a, b).hypot(a[1] - b[1])
}
fn angle(a: Point, b: Point) -> f64 {
    (b[0] - a[0]).atan2(b[2] - a[2])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Seeking,
    Approaching,
    Entering,
    Inside,
    Arrived,
    Waiting,
    Denied,
    Unreachable,
}
#[derive(Clone, Copy, Debug)]
pub struct Locomotion {
    pub pos: Point,
    pub yaw: f64,
    pub speed: f64,
    pub gait: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Search,
    Inspect(u32),
    Located(u64),
    Noticed(u64),
    Avoid(u64),
    Yield,
    Resume,
    Enter(u32),
    ClearedSwing(u64),
    Exit,
    Arrived,
    Unreachable,
    Denied,
    LostSurface,
}
/// A person owns the observations and progress. Geometry can be shared by
/// hundreds of observers without sharing who has actually seen an obstacle.
pub struct Navigator {
    site: Arc<Survey>,
    actor: Actor,
    target: Destination,
    pose: Locomotion,
    current: u32,
    phase: Phase,
    vision: Perception,
    leaf: Option<door::LeafFrame>,
    sample: Option<crate::interaction::DoorLeaf>,
    attention: Option<Attention>,
    glance: glance::Glance,
    known: BTreeSet<u64>,
    located: bool,
    receiving: bool,
    use_latch: bool,
    staging: bool,
    align_approach: bool,
    attempt: Option<Search>,
    path: Vec<u32>,
    cursor: usize,
    blocked: BTreeSet<(u32, u32)>,
    // A moving body is evidence about one directed link for a short time,
    // never a permanent change to the surveyed structure.
    pedestrian: Option<((u32, u32), f64)>,
    waiting_on: Option<(u32, u32)>,
    retry_after: f64,
    via: Option<u32>,
    allowed: Vec<bool>,
    events: Vec<Change>,
    yaw_scan: f64,
    face_index: usize,
    last_sighting: f64,
    age: f64,
    retry: f64,
    hold: bool,
    focus: u32,
}
impl Navigator {
    pub fn begin(
        site: Arc<Survey>,
        registry: &Registry,
        actor: Actor,
        target: Destination,
        start: u32,
        pose: Locomotion,
    ) -> Result<Self> {
        ensure!(
            site.valid(start)
                && pose.pos.into_iter().all(f64::is_finite)
                && pose.yaw.is_finite()
                && pose.speed.is_finite()
                && pose.speed >= 0.
                && pose.gait.is_finite()
                && target.face.into_iter().all(f64::is_finite),
            "invalid walker or address"
        );
        let s = site.mesh.point(start);
        ensure!(
            length(s, pose.pos) < 1e-5
                && (s[1] - pose.pos[1]).abs() < 0.18
                && site.solids.clear(pose.pos, s, site.radius, site.standing),
            "unsupported origin"
        );
        ensure!(
            site.authorised(registry, actor, &target),
            "unavailable destination or permission"
        );
        let mut allowed = vec![true];
        for room in &site.spaces {
            allowed.push(
                site.matches(registry, room)
                    && registry.allows(actor, &room.address, Action::Enter),
            );
        }
        ensure!(
            allowed[site.mesh.zone(start) as usize]
                && allowed[site.mesh.zone(target.landing) as usize],
            "private room or changed plan"
        );
        let located = site
            .zone_at(start)
            .is_some_and(|room| room.address.building == target.target.address.building);
        ensure!(
            located
                || site.mesh.zone(target.frontage) == 0
                    && site
                        .entrances
                        .get(&target.entrance)
                        .is_some_and(|(name, _)| name == &target.target.address.building),
            "missing observed entrance"
        );
        ensure!(
            site.public_faces(target.entrance)
                .first()
                .is_none_or(|f| f.node == target.frontage),
            "different parcel frontage"
        );
        let focus = if located {
            target.landing
        } else {
            target.frontage
        };
        Ok(Self {
            site,
            actor,
            target,
            pose,
            current: start,
            blocked: BTreeSet::new(),
            pedestrian: None,
            waiting_on: None,
            retry_after: 0.,
            via: None,
            phase: Phase::Seeking,
            vision: Perception::default(),
            leaf: None,
            sample: None,
            attention: None,
            glance: glance::Glance::default(),
            known: BTreeSet::new(),
            located,
            receiving: false,
            use_latch: false,
            staging: false,
            align_approach: true,
            attempt: None,
            path: Vec::new(),
            cursor: 0,
            allowed,
            events: Vec::new(),
            yaw_scan: 0.,
            face_index: 0,
            last_sighting: -1.,
            age: 0.,
            retry: 0.,
            hold: false,
            focus,
        })
    }
    /// One fresh physical sample per step. Absent authority fails closed.
    pub fn set_door_sample(&mut self, sample: Option<crate::interaction::DoorLeaf>) {
        self.sample = sample;
    }
    pub fn door_radians(&self) -> Option<f64> {
        self.leaf.as_ref().map(|s| s.angle)
    }
    fn leaf_clear(&self, a: Point, b: Point) -> bool {
        self.leaf
            .as_ref()
            .is_none_or(|leaf| leaf.clear(a, b, self.site.radius, self.site.standing))
    }
    pub fn state(&self) -> Locomotion {
        self.pose
    }
    pub fn actor(&self) -> Actor {
        self.actor
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }
    pub fn attention(&self) -> Option<Attention> {
        self.present_attention()
    }
    pub fn events(&self) -> &[Change] {
        &self.events
    }
    pub fn visible(&self) -> &[Cue] {
        self.vision.visible()
    }
    /// A witnessed nearby interaction needs a fresh ray, even between
    /// ordinary perception updates. This does not insert a memory or goal.
    pub fn sees_now(&self, cue: Cue) -> bool {
        self.sees_at(cue, self.view_yaw())
    }
    fn sees_at(&self, mut cue: Cue, yaw: f64) -> bool {
        let mut eye = self.pose.pos;
        eye[1] += self.site.standing - 0.12;
        if cue.kind == Kind::Person {
            cue.id = u64::MAX;
        }
        let panel = self
            .leaf
            .as_ref()
            .map_or(&[][..], |s| std::slice::from_ref(&s.sight));
        perception::visible(eye, yaw, cue, panel)
            && !self.site.vision_index.blocked(eye, cue, &self.site.sight)
    }
    pub fn seen(&self) -> &[Cue] {
        self.vision.seen()
    }
    pub fn site(&self) -> &Survey {
        &self.site
    }
    pub fn zone(&self) -> u32 {
        self.site.mesh.zone(self.current)
    }
    pub fn address(&self) -> &Address {
        &self.target.target.address
    }
    pub fn remaining(&self) -> &[u32] {
        &self.path[self.cursor..]
    }
    pub fn located(&self) -> bool {
        self.located
    }
    fn forget_path(&mut self) {
        self.glance.reset_scan();
        // Use only the short, already verified part of the old route while
        // another bounded search runs. Preserve its last node as the shared
        // join. It is never legal to splice a new diagonal into a stride.
        let mesh = &self.site.mesh;
        let mid = length(self.pose.pos, mesh.point(self.current)) > 1e-7;
        let mut prefix = Vec::new();
        let mut from = self.pose.pos;
        let mut prev = self.current;
        let mut distance = 0.;
        let runway = self.pose.speed * 0.25 + self.pose.speed.powi(2) / 6.4;
        if mid || self.pose.speed > 1e-6 {
            for &next in self.remaining().iter().take(6) {
                let to = mesh.point(next);
                let arc = pair(prev, next);
                if !self.allowed[mesh.zone(next) as usize]
                    || self.blocked.contains(&arc)
                    || self
                        .pedestrian
                        .is_some_and(|(edge, until)| edge == (prev, next) && self.age < until)
                    || !self
                        .site
                        .solids
                        .clear(from, to, self.site.radius, self.site.standing)
                    || !self.leaf_clear(from, to)
                {
                    break;
                }
                prefix.push(next);
                distance += length(from, to);
                if distance >= runway {
                    break;
                }
                prev = next;
                from = to;
            }
        }
        if mid
            && prefix.is_empty()
            && let Some(&next) = self.remaining().first()
        {
            if next == self.current || mesh.path_allowed(&[next, self.current], |_, _| true) {
                prefix.push(self.current);
            } else {
                self.stop(Phase::Unreachable, Change::LostSurface);
            }
        }
        self.via = prefix.last().copied();
        self.path = prefix;
        self.cursor = 0;
        self.attempt = None;
        self.retry = 0.;
        self.waiting_on = None;
        self.retry_after = 0.;
    }

    fn wait_for_leaf(&mut self) {
        // A swinging panel doesn't retreat like another walker. Check the
        // actual panel every tick without invalidating the passage, drifting
        // toward the hinge, or addressing an imaginary pedestrian.
        if !self.hold {
            self.events.push(Change::Yield);
        }
        self.hold = true;
        self.phase = Phase::Waiting;
        self.pose.speed = 0.;
        self.waiting_on = None;
        self.retry = 0.;
    }
    fn wait_for_person(&mut self, edge: (u32, u32), dt: f64) {
        if !self.hold {
            self.events.push(Change::Yield);
        }
        self.hold = true;
        self.phase = Phase::Waiting;
        self.pose.speed = 0.;
        if self.waiting_on != Some(edge) {
            self.waiting_on = Some(edge);
            self.retry = 0.;
        }
        self.retry += dt;
        if self.retry + 1e-9 < 1.5 || edge.0 == edge.1 {
            return;
        }
        // An already committed one-way crossing cannot retreat. Continue
        // checking the actual sweep instead of inventing a reverse link.
        if edge.0 == self.current
            && length(self.pose.pos, self.site.mesh.point(self.current)) > 1e-7
            && !self.site.mesh.path_allowed(&[edge.1, edge.0], |_, _| true)
        {
            return;
        }
        self.pedestrian = Some((edge, self.age + 0.25));
        self.forget_path();
    }
    fn stop(&mut self, why: Phase, change: Change) {
        self.pose.speed = 0.;
        if self.phase != why {
            self.events.push(change)
        }
        self.phase = why;
    }
    fn reveal(&mut self, id: u64) {
        if !self.known.insert(id) {
            return;
        }
        self.events.push(Change::Noticed(id));
        let mut prev = self.current;
        let need = self.remaining().iter().any(|&next| {
            let arc = pair(prev, next);
            prev = next;
            self.site
                .affected
                .get(&arc)
                .is_some_and(|ids| ids.contains(&id))
        });
        if need {
            self.events.push(Change::Avoid(id));
            self.forget_path();
        }
    }
    fn observe(&mut self, dt: f64) {
        let mut eye = self.pose.pos;
        eye[1] += self.site.standing - 0.12;
        let yaw = self.view_yaw();
        self.attention = self.vision.observe_indexed(
            eye,
            yaw,
            dt,
            &self.site.vision_index,
            &self.site.cues,
            &self.site.sight,
            self.leaf
                .as_ref()
                .map_or(&[], |s| std::slice::from_ref(&s.sight)),
        );
        self.sample_glance(dt);
        for i in 0..self.vision.visible().len() {
            let c = self.vision.visible()[i];
            if !self.located && c.id == self.target.entrance && c.kind == Kind::Entrance {
                self.located = true;
                self.events.push(Change::Located(c.id));
                self.approach_entrance(true);
            }
            if c.kind == Kind::Obstacle || c.kind == Kind::Furnishing {
                self.reveal(c.id);
            }
        }
        if !self.located && self.glance.completed() {
            self.next_face();
        }
    }

    /// Work takes place in bounded batches. Searches never own the actor's
    /// schedule, elapsed simulation time, animation or interaction claims.
    fn plan(&mut self, budget: usize) -> Result<bool> {
        if self.age < self.retry_after {
            return Ok(false);
        }
        let mesh = &self.site.mesh;
        if self.attempt.is_none() {
            self.attempt = Some(mesh.begin(self.via.unwrap_or(self.current), self.focus)?);
            self.events.push(Change::Search);
        }
        let can = |a: u32, b: u32| {
            let z = mesh.zone(b);
            if self.staging && z != 0 {
                return false;
            }
            // A station has a working side. Prefer entering it nearly
            // facing the object, with enough of a last step to settle.
            // Never turn a preference into a false access restriction.
            if self.align_approach
                && a != b
                && self.located
                && !self.receiving
                && self.target.target.address.object.is_some()
                && b == self.target.landing
            {
                let p = mesh.point(a);
                let mark = mesh.point(b);
                if diff(mark, self.target.face) > 0.05
                    && (diff(p, mark) < 0.24
                        || normalize_angle(angle(p, mark) - angle(mark, self.target.face)).abs()
                            > 0.65)
                {
                    return false;
                }
            }
            if self.located && !self.receiving && mesh.zone(self.current) > 0 && z == 0 {
                return false;
            }
            if self.blocked.contains(&pair(a, b))
                || self.pedestrian.is_some_and(|(edge, _)| edge == (a, b))
            {
                return false;
            }
            if z > 0 {
                if !self.allowed[z as usize] {
                    return false;
                }
                let room = &self.site.spaces[z as usize - 1];
                if mesh.zone(a) == 0 {
                    if !self.located {
                        return false;
                    }
                    let Some((building, point)) = self.site.entrances.get(&self.target.entrance)
                    else {
                        return false;
                    };
                    let foot = mesh.point(b);
                    if building != &room.address.building
                        || diff(foot, *point) > 1.50
                        || !(-0.25..=2.5).contains(&(point[1] - foot[1]))
                    {
                        return false;
                    }
                } else if self
                    .site
                    .zone_at(a)
                    .is_some_and(|s| s.address.building != room.address.building)
                {
                    return false;
                }
            }
            self.site.affected.get(&pair(a, b)).is_none_or(|ids| {
                ids.iter().all(|id| {
                    !self.known.contains(id)
                        && !(*id == self.target.entrance
                            && (self.receiving || mesh.zone(self.current) == 0))
                })
            })
        };
        match self.attempt.as_mut().unwrap().advance(mesh, budget, can) {
            Progress::Pending => Ok(false),
            Progress::NoPath => {
                self.attempt = None;
                if let Some((_, until)) = self.pedestrian {
                    // A narrow corridor can be the only route. Wait for
                    // the obstruction to expire, then prove the path again.
                    self.retry_after = until;
                    self.phase = Phase::Waiting;
                } else if self.receiving {
                    // A furnishing sighted along the way may occupy the
                    // original clearance point. Find a different support or
                    // attempt the ordinary route with live collision checks.
                    let next = self
                        .site
                        .door(self.target.entrance)
                        .and_then(|door| {
                            door.receiving_point(&self.site, &self.allowed, &self.known)
                        })
                        .filter(|&n| n != self.focus);
                    self.receiving = next.is_some();
                    self.focus = next.unwrap_or(self.target.landing);
                } else if self.located
                    && self.align_approach
                    && self.target.target.address.object.is_some()
                {
                    self.align_approach = false;
                } else if self.located || !self.next_face() {
                    self.stop(Phase::Unreachable, Change::Unreachable);
                }
                Ok(false)
            }
            Progress::Found(path) => {
                ensure!(
                    path.first() == Some(&self.via.unwrap_or(self.current))
                        && path.last() == Some(&self.focus),
                    "route endpoints changed"
                );
                if let Some(via) = self.via.take() {
                    ensure!(self.path.last() == Some(&via), "lost in-flight join");
                    self.path.extend(path.into_iter().skip(1));
                } else {
                    self.path = path;
                    self.cursor = 1;
                }
                self.attempt = None;
                Ok(true)
            }
        }
    }
    fn turn(&mut self, aim: f64, dt: f64) -> f64 {
        let max = crate::consts::PEDESTRIAN_TURN_RATE * dt;
        let delta = normalize_angle(aim - self.pose.yaw);
        self.pose.yaw = normalize_angle(self.pose.yaw + delta.clamp(-max, max));
        normalize_angle(aim - self.pose.yaw)
    }
    fn next_face(&mut self) -> bool {
        let faces = self.site.public_faces(self.target.entrance);
        let Some(face) = faces.get(self.face_index + 1) else {
            return false;
        };
        self.focus = face.node;
        self.face_index += 1;
        self.forget_path();
        self.phase = Phase::Seeking;
        self.yaw_scan = 0.;
        self.events.push(Change::Inspect(self.focus));
        true
    }
    fn at_goal(&mut self, dt: f64) {
        self.pose.speed = 0.;
        if self.staging {
            self.face_handle(dt);
        } else if self.receiving {
            self.events.push(Change::ClearedSwing(self.target.entrance));
            self.receiving = false;
            self.focus = self.target.landing;
            self.forget_path();
            self.phase = Phase::Inside;
        } else if self.located {
            let angle = angle(self.pose.pos, self.target.face);
            if diff(self.pose.pos, self.target.face) < 0.01 || self.turn(angle, dt).abs() < 0.025 {
                self.stop(Phase::Arrived, Change::Arrived);
            }
        } else {
            if let Some(face) = self
                .site
                .public_faces(self.target.entrance)
                .get(self.face_index)
                .copied()
            {
                // Inspect this facade for a meaningful interval, then try
                // the next public face of the very same parcel.
                self.phase = Phase::Seeking;
                if self.turn(angle(self.pose.pos, face.wall), dt).abs() < 0.15 {
                    self.yaw_scan += dt;
                }
                if self.yaw_scan >= 0.28 && !self.next_face() {
                    self.stop(Phase::Unreachable, Change::Unreachable);
                }
                return;
            }
            // A catalogue address is only a search area. If an entrance
            // cannot be observed, scan once rather than walk through a wall.
            self.phase = Phase::Seeking;
            let step = dt * 1.55;
            self.pose.yaw = normalize_angle(self.pose.yaw + step);
            self.yaw_scan += step;
            if self.yaw_scan >= std::f64::consts::TAU {
                self.stop(Phase::Unreachable, Change::Unreachable);
            }
        }
    }

    /// Run on the normal fixed step. Callers supply current permission state,
    /// a generation token and a final check against *live* swept geometry.
    /// The sensor can see the whole local scene. An individual resident only
    /// remembers visible cues and nearby material that prevented movement.
    pub fn tick(
        &mut self,
        registry: &Registry,
        revision: u64,
        dt: f64,
        cruise: f64,
        budget: usize,
        mut free: impl FnMut(Point, Point, f64) -> bool,
    ) -> Result<Locomotion> {
        ensure!(
            dt.is_finite() && dt > 0. && dt <= 0.1 && (0.1..=3.4).contains(&cruise) && budget > 0,
            "bad fixed step"
        );
        self.events.clear();
        if let Some(door) = self.site.door(self.target.entrance) {
            door::LeafFrame::update(&mut self.leaf, door, self.sample.take(), self.site.radius)?;
        }
        if revision != self.site.revision
            || !self.site.authorised(registry, self.actor, &self.target)
        {
            self.stop(Phase::Denied, Change::Denied);
            return Ok(self.pose);
        }
        if matches!(
            self.phase,
            Phase::Arrived | Phase::Denied | Phase::Unreachable
        ) {
            return Ok(self.pose);
        }
        let mut permissions_changed = false;
        for (i, room) in self.site.spaces.iter().enumerate() {
            let active = self.site.matches(registry, room)
                && registry.allows(self.actor, &room.address, Action::Enter);
            if self.allowed[i + 1] != active {
                permissions_changed = true;
                self.allowed[i + 1] = active;
            }
        }
        if permissions_changed {
            self.forget_path();
        }
        self.age += dt;
        if self.pedestrian.is_some_and(|(_, until)| self.age >= until) {
            self.pedestrian = None;
            self.retry_after = 0.;
            // An incremental search may already have skipped the recovered
            // link. It cannot reuse those labels as a proof of no route.
            self.attempt = None;
        }
        self.advance_glance(dt);
        // Deliberate, staggerable visual sampling. Collision remains fixed-rate
        // even when a long-range decision is unanswered or vision has no cue.
        if self.age - self.last_sighting >= 1. / 15. - 1e-9 {
            let elapsed = if self.last_sighting < 0. {
                dt
            } else {
                self.age - self.last_sighting
            };
            self.observe(elapsed);
            self.last_sighting = self.age;
        }
        if self.phase == Phase::Unreachable {
            return Ok(self.pose);
        }
        if self.staging && self.leaf.as_ref().is_some_and(|leaf| leaf.passable) {
            self.approach_entrance(false);
        }
        if (self.path.is_empty() || self.via.is_some())
            && !self.plan(budget)?
            && (self.cursor == self.path.len() || self.phase == Phase::Unreachable)
        {
            self.pose.speed = 0.;
            return Ok(self.pose);
        }
        if self.cursor == self.path.len() {
            self.at_goal(dt);
            return Ok(self.pose);
        }
        let next = self.path[self.cursor];
        let zone = self.site.mesh.zone(next);
        if zone > 0 {
            let area = &self.site.spaces[zone as usize - 1];
            if !self.site.matches(registry, area)
                || !registry.allows(self.actor, &area.address, Action::Enter)
            {
                self.stop(Phase::Denied, Change::Denied);
                return Ok(self.pose);
            }
        }
        let from = self.pose.pos;
        let anchor = self.site.mesh.point(next);
        let heading = angle(from, anchor);
        let range = length(from, anchor);
        // Look along the upcoming path to anticipate turns. Feet stay on
        // measured directed links, including changes of floor.
        let mut aim = anchor;
        let mut meters = range;
        let mut previous = anchor;
        let mut previous_heading = heading;
        let mut curve_limit = cruise;
        for &id in self.remaining().iter().skip(1).take(14) {
            let p = self.site.mesh.point(id);
            let span = length(previous, p);
            let next_heading = angle(previous, p);
            let bend = normalize_angle(next_heading - previous_heading).abs();
            let corner = if bend > 1.32 {
                0.
            } else if bend > 0.62 {
                0.49
            } else {
                cruise
            };
            curve_limit = curve_limit.min((corner * corner + 6.4 * meters).sqrt());
            previous_heading = next_heading;
            if meters < 0.65 && normalize_angle(angle(from, p) - heading).abs() < 0.72 {
                aim = p;
            }
            meters += span;
            previous = p;
            if meters >= 1.6 {
                break;
            }
        }
        let at_object = self.located
            && !self.receiving
            && self.target.target.address.object.is_some()
            && self.focus == self.target.landing
            && self.via.is_none()
            && self.remaining().last() == Some(&self.target.landing);
        let yaw = if at_object
            && next == self.target.landing
            && diff(anchor, self.target.face) > 0.05
            && normalize_angle(angle(anchor, self.target.face) - heading).abs() <= 0.65
        {
            // Turn gradually during the final short step. A late, stationary
            // pivot here would sweep hands and shoes into the object.
            let t = ((0.50 - range) / 0.40).clamp(0., 1.);
            heading
                + normalize_angle(angle(anchor, self.target.face) - heading) * t * t * (3. - 2. * t)
        } else if range < 0.012 && diff(from, aim) < 0.012 {
            self.pose.yaw
        } else {
            angle(from, aim)
        };
        let to_turn = self.turn(yaw, dt).abs();
        // This tick consumes v*dt. Leave enough distance for future
        // discrete braking steps instead of truncating the last stride.
        let half_step = 0.5 * 3.2 * dt;
        let mut desired = curve_limit.min((6.4 * meters + half_step.powi(2)).sqrt() - half_step);
        if to_turn > 0.62 || self.pose.speed == 0. && to_turn > 0.06 {
            desired = 0.;
        } else {
            desired *= to_turn.cos().max(0.15);
        }
        if self.zone() != 0 || zone != 0 {
            desired = desired.min(1.02);
        }
        if at_object {
            desired = desired.min(0.46 + (meters - 0.18).max(0.) * 0.84);
        }
        // Reserve braking distance for approaching people. Do not take a
        // millimetre-long 'resume' step just because a stopped walker can
        // ease slightly closer to the same person.
        let stopping = self.pose.speed.powi(2) / 7.8 + 0.22;
        let mut prev = from;
        let mut ahead = stopping;
        let mut previous_node = self.current;
        let mut obstruction = None;
        let mut panel = false;
        for &i in self.remaining().iter().take(10) {
            let anchor = self.site.mesh.point(i);
            let d = length(prev, anchor);
            let t = (ahead / d.max(1e-10)).min(1.);
            let end = std::array::from_fn(|j| prev[j] + (anchor[j] - prev[j]) * t);
            panel = !self.leaf_clear(prev, end);
            if panel || !free(prev, end, self.site.radius) {
                obstruction = Some((previous_node, i));
                break;
            }
            if d >= ahead {
                break;
            }
            prev = end;
            previous_node = i;
            ahead -= d;
        }
        if let Some(edge) = obstruction {
            desired = 0.;
            if self.pose.speed <= 4.5 * dt {
                if panel {
                    self.wait_for_leaf();
                } else {
                    self.wait_for_person(edge, dt);
                }
                return Ok(self.pose);
            }
        }
        let v = desired.clamp(
            (self.pose.speed - 4.5 * dt).max(0.),
            self.pose.speed + 2.35 * dt,
        );
        let mut travel = v * dt;
        let mut pos = from;
        let mut next_cursor = self.cursor;
        let mut used = 0.;
        while next_cursor < self.path.len() && travel > 1e-10 {
            let i = self.path[next_cursor];
            let dst = self.site.mesh.point(i);
            let len = length(pos, dst);
            let old_node = if next_cursor == 0 {
                self.current
            } else {
                self.path[next_cursor - 1]
            };
            if diff(pos, dst) < 1e-9 && len > 1e-5 {
                self.stop(Phase::Unreachable, Change::LostSurface);
                return Ok(self.pose);
            }
            let step = travel.min(len);
            let f = if len <= step + 1e-10 { 1. } else { step / len };
            let q = std::array::from_fn(|j| pos[j] + (dst[j] - pos[j]) * f);
            if let Some(space) = self.site.zone_at(i)
                && (!self.site.matches(registry, space)
                    || !registry.allows(self.actor, &space.address, Action::Enter))
            {
                self.stop(Phase::Denied, Change::Denied);
                return Ok(self.pose);
            }
            if let Some(id) = self
                .site
                .solids
                .hit(pos, q, self.site.radius, self.site.standing)
            {
                // A blind corner may beat the visual probe. A physical feeler
                // can stop movement but cannot identify a hidden destination.
                if old_node == i || !self.blocked.insert(pair(old_node, i)) {
                    self.stop(Phase::Unreachable, Change::LostSurface);
                    return Ok(self.pose);
                }
                self.reveal(id);
                if !self.path.is_empty() {
                    self.events.push(Change::Avoid(id));
                    self.forget_path();
                }
                self.pose.speed = 0.;
                return Ok(self.pose);
            }
            if !self.leaf_clear(pos, q) {
                self.wait_for_leaf();
                return Ok(self.pose);
            }
            if !free(pos, q, self.site.radius) {
                self.wait_for_person((old_node, i), dt);
                return Ok(self.pose);
            }
            pos = q;
            used += step;
            travel -= step;
            if f >= 1. {
                next_cursor += 1;
            } else {
                break;
            }
        }
        if self.hold && used > 0. {
            self.hold = false;
            self.retry = 0.;
            self.waiting_on = None;
            self.events.push(Change::Resume);
        }
        let was = self.zone();
        self.cursor = next_cursor;
        if self.cursor > 0 {
            self.current = self.path[self.cursor - 1];
        }
        let now = self.zone();
        if was != now {
            self.events.push(if now == 0 {
                Change::Exit
            } else {
                Change::Enter(now)
            });
        }
        self.pose.speed = diff(from, pos) / dt;
        self.pose.pos = pos;
        if self.pose.speed > 1e-6 {
            self.pose.gait += std::f64::consts::PI * cadence_for_speed(self.pose.speed) * dt;
        }
        self.phase = if !self.located {
            Phase::Approaching
        } else if now == 0 {
            Phase::Entering
        } else {
            Phase::Inside
        };
        Ok(self.pose)
    }
}
