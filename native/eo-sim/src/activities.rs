//! Map-owned actions and the links a citizen can take to reach them.
//! Coordinates are world metres, including elevation. Only explicit links may
//! change floors. A provider describes the asset once, never draws a person.
use crate::life::{Citizen, CitizenLeg};
use crate::output::SocialState;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, RwLock},
};

pub type Point = [f64; 3];

#[derive(Default, Copy, Clone, Debug, PartialEq, Eq)]
pub enum Pose {
    #[default]
    Walk,
    Idle,
    Wait,
    Talk,
    Listen,
    Call,
    Browse,
    Photo,
    Wave,
    Sit,
    SitPhone,
    SitDown,
    StandUp,
    Lean,
    Tap,
    Ticket,
    Lounge,
    LieBack,
    LieSide,
    LieStomach,
}
impl Pose {
    pub fn anchored(self) -> bool {
        matches!(
            self,
            Self::Sit
                | Self::SitPhone
                | Self::SitDown
                | Self::StandUp
                | Self::Lean
                | Self::Tap
                | Self::Ticket
                | Self::Lounge
                | Self::LieBack
                | Self::LieSide
                | Self::LieStomach
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Performance {
    pub pose: Pose,
    pub phase: f32,
    pub tilt: [f32; 4],
    pub moving: Option<u64>,
    pub entrance: bool,
}
impl Default for Performance {
    fn default() -> Self {
        Self {
            pose: Pose::Walk,
            phase: 0.,
            tilt: [0., 0., 0., 1.],
            moving: None,
            entrance: false,
        }
    }
}

/// A moving asset owns the floor transform, e.g. the seat of a particular trip.
/// The citizen keeps their identity when the door opens and the seat moves.
#[derive(Clone, Copy, Debug)]
pub struct Attachment {
    pub key: u64,
    pub feet: Point,
    pub rotation: [f32; 4],
    pub speed: f32,
    pub pose: Pose,
    pub lighting: f32,
}

#[derive(Clone, Copy, Debug)]
struct Link {
    to: usize,
    speed: f64,
    ride: Option<(f64, Pose)>,
    lane: [f64; 2],
    shoulders: [Option<[f64; 2]>; 2],
}
#[derive(Debug, Clone)]
struct Node {
    feet: Point,
    pose: Pose,
    facing: f64,
    dwell: f64,
    hours: [f32; 2],
    links: Vec<Link>,
    tilt: [f32; 4],
    entrance: bool,
    /// Clear floor beside this point, off its own walks: where people wait for a player to pass.
    beside: Vec<Point>,
    /// On a stretch with no room to pass (a fare gate): nobody stops to talk here.
    lane: bool,
}

#[derive(Debug, Clone)]
pub struct Site {
    key: String,
    nodes: Vec<Node>,
    starts: Vec<usize>,
    pub hours: [f32; 2],
    pub radius: f64,
    /// Companion lane verified alongside this path by the asset provider.
    pub dog_offset: Option<[f64; 2]>,
    /// Use the same destination choices for friends walking abreast.
    pub group: Option<u32>,
}
impl Site {
    pub fn new(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            nodes: vec![],
            starts: vec![],
            hours: [0., 24.],
            radius: 170.,
            dog_offset: None,
            group: None,
        }
    }
    pub fn point(&mut self, feet: Point) -> usize {
        let i = self.nodes.len();
        self.nodes.push(Node {
            feet,
            pose: Pose::Walk,
            facing: 0.,
            dwell: 0.,
            hours: [0., 24.],
            links: vec![],
            tilt: [0., 0., 0., 1.],
            entrance: false,
            beside: vec![],
            lane: false,
        });
        i
    }
    pub fn action(&mut self, node: usize, pose: Pose, facing: f64, seconds: f64, hours: [f32; 2]) {
        let a = &mut self.nodes[node];
        a.pose = pose;
        a.facing = facing;
        a.dwell = seconds;
        a.hours = hours;
    }
    pub fn tilt(&mut self, node: usize, tilt: [f32; 4]) {
        self.nodes[node].tilt = tilt;
    }
    pub fn entrance(&mut self, node: usize) {
        self.nodes[node].entrance = true;
    }
    pub fn start(&mut self, node: usize) {
        if !self.starts.contains(&node) {
            self.starts.push(node);
        }
    }
    pub fn walk(&mut self, a: usize, b: usize, speed: f64) {
        self.nodes[a].links.push(Link {
            to: b,
            speed,
            ride: None,
            lane: [0.; 2],
            shoulders: [None; 2],
        });
    }
    pub fn path(&mut self, a: usize, b: usize, speed: f64) {
        self.walk(a, b, speed);
        self.walk(b, a, speed);
    }
    pub fn conveyor(&mut self, a: usize, b: usize, speed: f64, yaw: f64, pose: Pose) {
        self.nodes[a].links.push(Link {
            to: b,
            speed,
            ride: Some((yaw, pose)),
            lane: [0.; 2],
            shoulders: [None; 2],
        });
    }
    /// Separate opposite directions only where the asset confirms room to
    /// pass. Seats, taps, stairways and conveyors retain their exact anchors.
    pub fn passing_space(&mut self, clear: impl Fn(Point, Point) -> bool) {
        for i in 0..self.nodes.len() {
            let node = &self.nodes[i];
            if node.entrance || node.pose.anchored() {
                continue;
            }
            let a = node.feet;
            for j in 0..self.nodes[i].links.len() {
                let l = self.nodes[i].links[j];
                let target = &self.nodes[l.to];
                if l.ride.is_some() || target.entrance || target.pose.anchored() {
                    continue;
                }
                let b = target.feet;
                let len = (b[0] - a[0]).hypot(b[2] - a[2]);
                if len < 0.75 || (a[1] - b[1]).abs() > 0.2 {
                    continue;
                }
                let side = |width: f64| [width * (b[2] - a[2]) / len, width * (a[0] - b[0]) / len];
                let safe = |offset: [f64; 2]| {
                    let shift = |p: Point| [p[0] + offset[0], p[1], p[2] + offset[1]];
                    clear(shift(a), shift(b))
                };
                let two_way = target.links.iter().any(|back| back.to == i);
                let link = &mut self.nodes[i].links[j];
                if two_way && safe(side(0.36)) {
                    link.lane = side(0.36);
                }
                link.shoulders = [0.68, -0.68].map(|width| {
                    [width, width * 0.75]
                        .into_iter()
                        .map(side)
                        .find(|&q| safe(q))
                });
            }
        }
        for i in 0..self.nodes.len() {
            self.nodes[i].beside = self.floor_beside(i, &clear);
            for j in 0..self.nodes[i].links.len() {
                let l = self.nodes[i].links[j];
                let (a, b) = (self.nodes[i].feet, self.nodes[l.to].feet);
                if l.ride.is_none() && l.shoulders == [None; 2] && (b[0] - a[0]).hypot(b[2] - a[2]) >= 0.75 {
                    self.nodes[i].lane = true;
                    self.nodes[l.to].lane = true;
                }
            }
        }
    }
    /// Clear spots beside node `i`, nearest first, a body and a player's width from every walk
    /// that touches it and a body's width from each other.
    fn floor_beside(&self, i: usize, clear: &impl Fn(Point, Point) -> bool) -> Vec<Point> {
        const ROOM_M: f64 = 0.85;
        let n = &self.nodes[i];
        if n.entrance || n.links.iter().any(|l| l.ride.is_some()) {
            return vec![];
        }
        let a = n.feet;
        let mut spots: Vec<Point> = vec![];
        let ways: Vec<Point> = (n.links.iter().map(|l| l.to))
            .chain((0..self.nodes.len()).filter(|&j| self.nodes[j].links.iter().any(|l| l.to == i)))
            .map(|j| self.nodes[j].feet)
            .collect();
        for r in [0.9, 1.15, 1.4, 1.75] {
            for k in 0..16 {
                let turn = f64::from(k) * std::f64::consts::TAU / 16.;
                let p = [a[0] + r * turn.cos(), a[1], a[2] + r * turn.sin()];
                let off = |b: &Point| {
                    let d = [b[0] - a[0], b[2] - a[2]];
                    let q = [p[0] - a[0], p[2] - a[2]];
                    let t = ((q[0] * d[0] + q[1] * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-8)).clamp(0., 1.);
                    (q[0] - t * d[0]).hypot(q[1] - t * d[1])
                };
                if spots.len() < 4
                    && spots.iter().all(|s| (s[0] - p[0]).hypot(s[2] - p[2]) > 0.75)
                    && ways.iter().all(|b| off(b) > ROOM_M)
                    && clear(a, p)
                {
                    spots.push(p);
                }
            }
        }
        spots
    }
    /// Pick a supported waiting spot outside the swept walking lanes. Only
    /// isolated, stationary starts may move. A connected node defines a route.
    pub fn place_bystander(
        &mut self,
        node: usize,
        candidates: impl IntoIterator<Item = Point>,
    ) -> bool {
        if !self.nodes[node].links.is_empty()
            || self
                .nodes
                .iter()
                .any(|n| n.links.iter().any(|l| l.to == node))
        {
            return false;
        }
        let Some(p) = candidates.into_iter().find(|p| {
            if !p.iter().all(|v| v.is_finite()) {
                return false;
            }
            self.nodes.iter().enumerate().all(|(i, n)| {
                if i == node {
                    return true;
                }
                let a = n.feet;
                let d = [0, 1, 2].map(|j| p[j] - a[j]);
                if d[1].abs() < 1.4 && d[0].hypot(d[2]) < 1.2 {
                    return false;
                }
                n.links.iter().all(|l| {
                    let b = self.nodes[l.to].feet;
                    let dir = [0, 1, 2].map(|j| b[j] - a[j]);
                    let t = ((d[0] * dir[0] + d[2] * dir[2])
                        / (dir[0] * dir[0] + dir[2] * dir[2]).max(1e-8))
                    .clamp(0., 1.);
                    (d[1] - t * dir[1]).abs() > 1.4
                        || (d[0] - t * dir[0]).hypot(d[2] - t * dir[2]) > 1.15
                })
            })
        }) else {
            return false;
        };
        self.nodes[node].feet = p;
        true
    }
    pub fn valid(&self) -> bool {
        let hours = |h: [f32; 2]| h.iter().all(|v| (0.0..=24.0).contains(v));
        !self.key.is_empty()
            && self.radius.is_finite()
            && self.radius > 0.
            && hours(self.hours)
            && !self.starts.is_empty()
            && self.starts.iter().all(|&i| i < self.nodes.len())
            && self.nodes.iter().all(|n| {
                hours(n.hours)
                    && n.tilt.iter().all(|v| v.is_finite())
                    && n.feet.iter().all(|v| v.is_finite())
                    && n.facing.is_finite()
                    && n.dwell.is_finite()
                    && n.dwell >= 0.
                    && n.links.iter().all(|l| {
                        l.to < self.nodes.len()
                            && l.speed.is_finite()
                            && l.speed > 0.
                            && l.ride.is_none_or(|(yaw, _)| yaw.is_finite())
                    })
            })
    }
    fn active(&self, focus: [f64; 2], hour: f64) -> bool {
        eo_data::places::PlaceKind::is_open_hours(self.hours, hour)
            && self.starts.iter().any(|&i| {
                let p = self.nodes[i].feet;
                (p[0] - focus[0]).hypot(p[2] - focus[1]) <= self.radius
            })
    }
    pub fn starting_points(&self) -> impl Iterator<Item = Point> + '_ {
        self.starts.iter().map(|&i| self.nodes[i].feet)
    }
    pub fn population(&self) -> usize {
        self.starts.len()
    }
    pub fn key(&self) -> &str {
        &self.key
    }
    /// Summarize this site's anchor point and pose affordances `(anchor, has_rest, has_curiosity, has_shelter)`
    /// for need-driven smart-object advertisements (`--npc-behavior`).
    pub fn affordance_summary(&self) -> Option<(Point, bool, bool, bool)> {
        let anchor = self.starts.first().and_then(|&i| self.nodes.get(i)).map(|n| n.feet)?;
        let mut has_rest = false;
        let mut has_curiosity = false;
        let mut has_shelter = false;
        for n in &self.nodes {
            if matches!(n.pose, Pose::Sit | Pose::SitPhone | Pose::Lounge | Pose::Lean) {
                has_rest = true;
            }
            if matches!(n.pose, Pose::Browse | Pose::Photo) {
                has_curiosity = true;
            }
            if n.entrance {
                has_shelter = true;
            }
        }
        Some((anchor, has_rest, has_curiosity, has_shelter))
    }
}

/// Replace a provider's registrations as one snapshot when a tile changes.
/// A stable asset key and start slot continue an existing trip, even when
/// neighbouring assets stream in or out in a different order.
#[derive(Default)]
pub struct Catalog {
    sites: RwLock<BTreeMap<String, Vec<Arc<Site>>>>,
    attached: RwLock<Arc<Vec<Attachment>>>,
    revision: std::sync::atomic::AtomicU64,
}
impl Catalog {
    pub fn has(&self, source: &str) -> bool {
        self.sites.read().unwrap().contains_key(source)
    }
    pub fn publish(&self, source: impl Into<String>, sites: Vec<Site>) {
        let mut registered = self.sites.write().unwrap();
        let source = source.into();
        let mut unique = BTreeMap::new();
        for mut site in sites.into_iter().filter(Site::valid) {
            site.key = format!("{}:{source}/{}", source.len(), site.key);
            unique.insert(site.key.clone(), Arc::new(site));
        }
        registered.insert(source, unique.into_values().collect());
        self.revision
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    pub fn attachments(&self, actors: Arc<Vec<Attachment>>) {
        *self.attached.write().unwrap() = actors;
    }
    pub(crate) fn positions(&self) -> Arc<Vec<Attachment>> {
        self.attached.read().unwrap().clone()
    }
    pub(crate) fn revision(&self) -> u64 {
        self.revision.load(std::sync::atomic::Ordering::Acquire)
    }
    pub(crate) fn nearby(&self, focus: [f64; 2], hour: f64) -> Vec<Arc<Site>> {
        self.sites
            .read()
            .unwrap()
            .values()
            .flatten()
            .filter(|s| s.active(focus, hour))
            .cloned()
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct Visit {
    site: Arc<Site>,
    slot: usize,
    at: usize,
    path: VecDeque<Link>,
    left: f64,
    choice: u32,
    waiting: f64,
    // Reset only on net progress toward the current waypoint. A sideways
    // step or a brief shuffle forward in a crowd is not an open path.
    best_distance: f64,
    avoid: Option<usize>,
    /// The last points passed, newest last: the way back out of a lane.
    came: VecDeque<usize>,
    /// On the way back to a point with floor beside it, or waiting there, for the player.
    aside: Option<Aside>,
    pub performance: Performance,
}
/// Out of a player's way, where the path itself has no room to pass.
#[derive(Debug, Clone, Copy)]
struct Aside {
    /// The point the walk goes on from.
    node: usize,
    /// Where they stand beside it, once back at it.
    spot: Option<Point>,
}
impl Visit {
    pub(crate) fn new(site: Arc<Site>, slot: usize) -> Self {
        let at = site.starts[slot];
        let n = &site.nodes[at];
        let left = n.dwell;
        let performance = Performance {
            pose: n.pose,
            tilt: n.tilt,
            entrance: n.entrance,
            ..Default::default()
        };
        Self {
            site,
            slot,
            at,
            path: VecDeque::new(),
            left,
            choice: 0,
            waiting: 0.,
            best_distance: f64::INFINITY,
            avoid: None,
            came: VecDeque::new(),
            aside: None,
            performance,
        }
    }
    pub(crate) fn key(&self) -> (&str, usize) {
        (&self.site.key, self.slot)
    }
    /// Time waiting for space to walk, excluding scheduled activities.
    pub fn blocked_for(&self) -> f64 {
        self.waiting
    }
    pub(crate) fn start(&self) -> (Point, f64) {
        let n = &self.site.nodes[self.at];
        (n.feet, n.facing)
    }
    pub(crate) fn attached(id: u64) -> Self {
        let mut s = Site::new(format!("ride/{id}"));
        let a = s.point([0.; 3]);
        s.start(a);
        let mut v = Self::new(Arc::new(s), 0);
        v.performance.moving = Some(id);
        v
    }
    pub(crate) fn belongs_to(&self, site: &Site, slot: usize) -> bool {
        self.key() == (site.key.as_str(), slot)
    }
    // Choose among reachable activities. A path follows directed stairs,
    // ramps and doors. Closed activities never become destinations.
    fn choose(&mut self, id: u32, hour: f64) {
        let nodes = &self.site.nodes;
        if nodes[self.at].links.is_empty() {
            return;
        }
        let avoid = self.avoid.take();
        let mut queue = VecDeque::from([self.at]);
        let mut prev = vec![None; nodes.len()];
        let mut goals = vec![];
        while let Some(i) = queue.pop_front() {
            for &link in &nodes[i].links {
                let j = link.to;
                if j == self.at
                    || prev[j].is_some()
                    || (i == self.at && avoid == Some(j) && nodes[i].links.len() > 1)
                {
                    continue;
                }
                prev[j] = Some((i, link));
                let target = &nodes[j];
                if target.dwell > 0.
                    && eo_data::places::PlaceKind::is_open_hours(target.hours, hour)
                {
                    goals.push(j);
                }
                queue.push_back(j);
            }
        }
        self.choice = self.choice.wrapping_add(1);
        let draw = crate::rng::Key::new()
            .int(self.site.group.unwrap_or(id) as u64)
            .str("-destination-")
            .int(self.choice as u64)
            .draw();
        if goals.is_empty() {
            if let Some(&l) = nodes[self.at]
                .links
                .first()
                .filter(|l| nodes[l.to].dwell == 0.)
            {
                self.path.push_back(l);
            }
            return;
        }
        let mut j = goals[(draw * goals.len() as f64) as usize % goals.len()];
        while let Some((i, l)) = prev[j] {
            self.path.push_front(l);
            j = i;
        }
    }

    pub(crate) fn update_companion(&self, c: &mut Citizen) {
        if let (Some(offset), Some(dog)) = (self.site.dog_offset, &mut c.dog) {
            dog.pos = [c.pos[0] + offset[0], c.pos[1] + offset[1]];
            dog.yaw = c.yaw;
            dog.speed = c.speed;
            dog.gait = c.gait;
        }
    }
    /// Back along the way they came to a point with clear floor beside it, off the path, and on
    /// again when the player has gone by.
    fn stand_aside(&mut self, c: &mut Citizen, player: Option<Point>, others: &[(u32, Point)], dt: f64) {
        const GONE_M: f64 = 1.7;
        let Some(mut aside) = self.aside else { return };
        let node = &self.site.nodes[aside.node];
        let far = |p: Point, q: Point| (p[1] - q[1]).abs() > 0.9 || (p[0] - q[0]).hypot(p[2] - q[2]) > GONE_M;
        let here = [c.pos[0], c.y, c.pos[1]];
        let gone = player.is_none_or(|p| far(p, here) && far(p, node.feet));
        // (the player went another way, or by: on from here)
        let goal = aside.spot.filter(|_| !gone).unwrap_or(node.feet);
        let d = [goal[0] - here[0], goal[2] - here[2]];
        let length = d[0].hypot(d[1]);
        let step = (1.1 * dt).min(length);
        self.performance = Performance { pose: Pose::Wait, entrance: node.entrance, ..Default::default() };
        let meets = others.iter().any(|&(id, p)| {
            let to = [p[0] - here[0], p[2] - here[2]];
            id != c.walker_id && (p[1] - here[1]).abs() < 0.72 && to[0].hypot(to[1]) < 0.5 && to[0] * d[0] + to[1] * d[1] > 0.
        });
        if length > 1e-6 && !meets {
            c.pos = [here[0] + d[0] * step / length, here[2] + d[1] * step / length];
            c.y += (goal[1] - here[1]) * step / length;
            c.speed = step / dt.max(1e-6);
            c.gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(c.speed) * dt;
            self.performance.pose = Pose::Walk;
        }
        // facing the walk, or the player they wait for
        let look = if step < length { Some(d) } else { player.filter(|_| !gone).map(|p| [p[0] - here[0], p[2] - here[2]]) };
        if let Some(v) = look.filter(|v| v[0].hypot(v[1]) > 0.05) {
            c.yaw += crate::geom::normalize_angle(v[0].atan2(v[1]) - c.yaw).clamp(-4.5 * dt, 4.5 * dt);
        }
        if step >= length {
            if gone {
                self.at = aside.node;
                self.path.clear();
                self.came.clear();
                (self.waiting, self.best_distance, self.aside) = (0., f64::INFINITY, None);
                return;
            }
            // the first spot nobody has taken
            let free = |s: &&Point| others.iter().all(|&(id, p)| id == c.walker_id || (p[0] - s[0]).hypot(p[2] - s[2]) > 0.6);
            aside.spot = aside.spot.or_else(|| node.beside.iter().find(free).or(node.beside.first()).copied());
        }
        self.aside = Some(aside);
    }

    /// Use only shoulders checked against the actual floor by the site.
    /// Give way diagonally if a pure lateral step would clip someone. Prefer
    /// the smallest retreat that lets the oncoming walker pass.
    fn yield_step(
        &self,
        c: &Citizen,
        link: Link,
        player: Option<Point>,
        others: &[(u32, Point)],
        dt: f64,
    ) -> Option<[f64; 2]> {
        let goal = &self.site.nodes[link.to];
        let from = [c.pos[0], c.y, c.pos[1]];
        let mut best = None;
        let mut score = f64::NEG_INFINITY;
        let dist = |p: Point, x: [f64; 2]| (p[0] - x[0]).hypot(p[2] - x[1]);
        for side in link.shoulders.into_iter().flatten() {
            let width = side[0].hypot(side[1]);
            let dir = side.map(|x| x / width);
            let lateral =
                (goal.feet[0] - from[0]) * dir[0] + (goal.feet[2] - from[2]) * dir[1] + width;
            if lateral < 0.002 {
                continue;
            }
            let back = [
                self.site.nodes[self.at].feet[0] - from[0],
                self.site.nodes[self.at].feet[2] - from[2],
            ];
            let span = back[0].hypot(back[1]).max(1e-6);
            for retreat in [0., 0.5, 1., 2.] {
                let v = [0, 1].map(|j| dir[j] + back[j] / span * retreat);
                let k = (0.85 * dt / v[0].hypot(v[1]).max(1e-6))
                    .min(lateral)
                    .min(span / retreat.max(1e-6));
                let q = [0, 1].map(|j| c.pos[j] + v[j] * k);
                let mut clearance: f64 = 0.9;
                for &(id, p) in others {
                    if id == c.walker_id || (p[1] - c.y).abs() >= 0.72 {
                        continue;
                    }
                    let r = dist(p, q);
                    if r < 0.49 && r < dist(p, c.pos) {
                        clearance = 0.;
                        break;
                    }
                    clearance = clearance.min(r);
                }
                if clearance == 0.
                    || player.is_some_and(|p| {
                        (p[1] - c.y).abs() < 0.9 && dist(p, q) < 1.05 && dist(p, q) < dist(p, c.pos)
                    })
                {
                    continue;
                }
                let merit = clearance - 0.025 * retreat - 0.008 * lateral;
                if merit > score {
                    score = merit;
                    best = Some(q);
                }
            }
        }
        best
    }

    pub(crate) fn step(
        &mut self,
        c: &mut Citizen,
        player: Option<Point>,
        others: &[(u32, Point)],
        hour: f64,
        dt: f64,
    ) {
        if self.performance.moving.is_some() {
            if c.speed > 0.05 {
                c.gait +=
                    std::f64::consts::PI * crate::pedestrians::cadence_for_speed(c.speed) * dt;
            }
            return;
        }
        let n = &self.site.nodes[self.at];
        let turn = |yaw: f64, goal: f64| {
            yaw + crate::geom::normalize_angle(goal - yaw).clamp(-4.5 * dt, 4.5 * dt)
        };
        let from = [c.pos[0], c.y, c.pos[1]];
        let dir = c.last_social;
        let ride = self.path.front().is_some_and(|l| l.ride.is_some());
        let action = self.left > 0. || n.links.is_empty();
        c.speed = 0.;
        if self.aside.is_some() {
            self.stand_aside(c, player, others, dt);
            return;
        }
        if !ride && !(action && n.pose.anchored()) && dir.hold_position && !n.lane {
            if dir.desired_yaw.is_finite() {
                c.yaw = turn(c.yaw, dir.desired_yaw);
            }
            self.performance.pose = match dir.state {
                SocialState::Greeting => Pose::Wave,
                SocialState::ChatTalk | SocialState::ArgueTalk | SocialState::Laugh => Pose::Talk,
                _ => Pose::Listen,
            };
            return;
        }
        if action {
            self.left = (self.left - dt).max(0.);
            self.performance = Performance {
                pose: n.pose,
                phase: (1. - self.left / n.dwell.max(0.01)) as f32,
                tilt: n.tilt,
                entrance: n.entrance,
                moving: None,
            };
            c.yaw = turn(c.yaw, n.facing);
            return;
        }
        if self.path.is_empty() {
            self.choose(c.id, hour);
        }
        let Some(&link) = self.path.front() else {
            self.performance.pose = Pose::Wait;
            return;
        };
        let goal = &self.site.nodes[link.to];
        let target = [
            goal.feet[0] + link.lane[0],
            goal.feet[1],
            goal.feet[2] + link.lane[1],
        ];
        let d = [0, 1, 2].map(|j| target[j] - from[j]);
        let length = d[0].hypot(d[2]).hypot(d[1]);
        if self.best_distance - length >= 0.25 {
            self.best_distance = length;
            self.waiting = 0.;
        }
        let step = (link.speed * dt).min(length);
        let approach = |p: Point, r: f64| {
            let dx = p[0] - from[0];
            let dz = p[2] - from[2];
            (p[1] - from[1]).abs() < 0.72 && dx.hypot(dz) < r && dx * d[0] + dz * d[2] > 0.
        };
        let player_ahead = player.is_some_and(|p| approach(p, 1.05));
        let blocked = link.ride.is_none()
            && (player_ahead
                || others.iter().any(|&(id, p)| {
                    if id == c.walker_id || !approach(p, 0.68) {
                        return false;
                    }
                    // Follow the queue regardless of identity. Two distinct lanes can
                    // pass when their lateral separation clears both shoulders.
                    let cross = ((p[0] - from[0]) * d[2] - (p[2] - from[2]) * d[0]).abs();
                    cross < 0.42 * d[0].hypot(d[2])
                }));
        self.performance = Performance {
            entrance: goal.entrance || self.site.nodes[self.at].entrance,
            ..Default::default()
        };
        if blocked {
            self.performance.pose = Pose::Wait;
            self.waiting += dt;
            if self.waiting > 0.35
                && let Some(q) = self.yield_step(c, link, player, others, dt)
            {
                c.speed = (q[0] - c.pos[0]).hypot(q[1] - c.pos[1]) / dt;
                c.pos = q;
                c.gait +=
                    std::f64::consts::PI * crate::pedestrians::cadence_for_speed(c.speed) * dt;
                self.performance.pose = Pose::Walk;
            }
            // A lane with no room to pass: back out of it and let the player through, and so
            // does who stands behind them in it.
            if self.waiting > 0.6 && link.ride.is_none() && player.is_some_and(|p| approach(p, 2.6)) {
                let back = std::iter::once(self.at).chain(self.came.iter().rev().copied());
                if let Some(node) = back.take(3).find(|&i| !self.site.nodes[i].beside.is_empty()) {
                    self.aside = Some(Aside { node, spot: None });
                    return;
                }
            }
            // If a two-way path is too narrow to pass, retrace it to the
            // last junction and choose a different route. Stagger decisions
            // so two people do not repeatedly reverse on the same tick.
            if self.waiting > 1.6 + (c.id % 13) as f64 * 0.085
                && let Some(back) = goal
                    .links
                    .iter()
                    .find(|l| l.to == self.at && l.ride.is_none())
                && link.to != self.at
            {
                self.avoid = Some(link.to);
                self.best_distance = f64::INFINITY;
                self.path.clear();
                self.path.push_back(*back);
            }
            return;
        }
        let next = [0, 1, 2].map(|j| from[j] + d[j] * step / length.max(1e-8));
        c.pos = [next[0], next[2]];
        c.y = next[1];
        if let Some((yaw, pose)) = link.ride {
            self.performance.pose = pose;
            c.yaw = turn(c.yaw, yaw);
        } else if length > 1e-6 {
            c.yaw = turn(c.yaw, d[0].atan2(d[2]));
            c.speed = step / dt.max(1e-6);
            c.gait += std::f64::consts::PI * crate::pedestrians::cadence_for_speed(c.speed) * dt;
        }
        if step >= length {
            self.waiting = 0.;
            self.best_distance = f64::INFINITY;
            if link.ride.is_some() {
                self.came.clear(); // (nobody walks back up a moving stair)
            } else {
                self.came.push_back(self.at);
                if self.came.len() > 3 {
                    self.came.pop_front();
                }
            }
            self.at = link.to;
            self.path.pop_front();
            if eo_data::places::PlaceKind::is_open_hours(goal.hours, hour) {
                self.left = goal.dwell;
            }
        }
    }
}

pub(crate) fn is_visiting(c: &Citizen) -> bool {
    matches!(c.leg, CitizenLeg::Visit(_))
}

#[derive(Default)]
pub(crate) struct Registrations {
    last: Option<(u64, [i32; 2], i32)>,
    rides: std::collections::HashMap<u64, usize>,
    last_positions: Arc<Vec<Attachment>>,
}
impl Registrations {
    pub fn sync(
        &mut self,
        catalog: &Catalog,
        citizens: &mut Vec<Citizen>,
        social: &mut crate::social::SocialEngine,
        seed: u32,
        focus: [f64; 2],
        hour: f64,
    ) {
        let revision = (
            catalog.revision(),
            focus.map(|x| (x / 8.).floor() as i32),
            (hour * 60.).floor() as i32,
        );
        let positions = catalog.positions();
        let refresh = self.last != Some(revision);
        if !refresh && Arc::ptr_eq(&positions, &self.last_positions) {
            return;
        }
        let mut free = vec![];
        let mut pending = vec![];
        if refresh {
            self.last = Some(revision);
            let sites = catalog.nearby(focus, hour);
            for c in citizens.iter_mut() {
                if let CitizenLeg::Visit(v) = &c.leg
                    && v.performance.moving.is_none()
                {
                    c.materialized = sites
                        .iter()
                        .any(|s| s.key == v.site.key && v.slot < s.population());
                }
            }
            for s in sites {
                for slot in 0..s.population() {
                    if !citizens
                        .iter()
                        .any(|c| matches!(&c.leg,CitizenLeg::Visit(v) if v.belongs_to(&s,slot)))
                    {
                        pending.push(Visit::new(s.clone(), slot));
                    }
                }
            }
        }
        for &index in self.rides.values() {
            citizens[index].materialized = false;
        }
        for p in positions.iter() {
            if let Some(&idx) = self.rides.get(&p.key) {
                citizens[idx].materialized = true;
            }
        }
        self.rides.retain(|_, i| citizens[*i].materialized);
        for (idx, c) in citizens.iter().enumerate() {
            if !c.materialized && is_visiting(c) {
                free.push(idx);
            }
        }
        for p in positions.iter() {
            if !self.rides.contains_key(&p.key) {
                pending.push(Visit::attached(p.key));
            }
        }
        for visit in pending {
            if let Some(key) = visit.performance.moving
                && self.rides.contains_key(&key)
            {
                continue;
            }
            let idx = free.pop().unwrap_or(citizens.len());
            if let Some(key) = visit.performance.moving {
                self.rides.insert(key, idx);
            }
            let c = visitor(&visit, seed);
            if idx == citizens.len() {
                citizens.push(c);
            } else {
                social.forget(citizens[idx].id);
                citizens[idx] = c;
            }
        }
        for p in positions.iter() {
            let c = &mut citizens[self.rides[&p.key]];
            if let CitizenLeg::Visit(v) = &mut c.leg {
                c.pos = [p.feet[0], p.feet[2]];
                c.y = p.feet[1];
                c.speed = p.speed as f64;
                v.performance.pose = p.pose;
                v.performance.tilt = p.rotation;
                let [x, y, z, w] = p.rotation;
                c.yaw = f64::from((2. * (x * z + w * y)).atan2(1. - 2. * (x * x + y * y)));
            }
        }
        self.last_positions = positions;
        if refresh {
            // Neighbours arriving together know each other. Leave turn-taking,
            // interest, greetings, arguments and cooldowns to the social engine.
            let active: Vec<_> = citizens
                .iter()
                .filter(|c| c.materialized && is_visiting(c))
                .collect();
            for (i, a) in active.iter().enumerate() {
                if let Some(b) = active[i + 1..].iter().find(|b| {
                    (a.y - b.y).abs() < 0.55
                        && (a.pos[0] - b.pos[0]).hypot(a.pos[1] - b.pos[1]) < 2.8
                }) && social.graph.get(a.id, b.id).is_none()
                {
                    social.graph.set_edge(
                        a.id,
                        b.id,
                        crate::social::RelationshipEdge {
                            affinity: 0.75,
                            familiarity: 0.85,
                            kind: crate::social::RelationKind::Friend,
                            grievance: 0.,
                            last_interaction_s: f64::NEG_INFINITY,
                        },
                    );
                }
            }
        }
    }
}

fn visitor(visit: &Visit, seed: u32) -> Citizen {
    use crate::life::*;
    use crate::output::*;
    use crate::social::{Personality, SocialDirective};
    let (key, slot) = visit.key();
    let hash = key.bytes().fold(2166136261u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(16777619)
    });
    let id = 0x0800_0000 | ((hash ^ (slot as u32).wrapping_mul(0x9e3779b9)) & 0x07ff_ffff);
    let ([x, y, z], yaw) = visit.start();
    Citizen {
        id,
        walker_id: RESIDENT_WALKER_ID_BASE + id,
        home_place: ID_NONE,
        work_place: ID_NONE,
        favorite_supermarket: ID_NONE,
        favorite_cafe: ID_NONE,
        profile: CitizenProfile::default(),
        dog: visit.site.dog_offset.map(|d| CompanionDog {
            walker_id: RESIDENT_DOG_ID_BASE + id,
            pos: [x + d[0], z + d[1]],
            yaw,
            speed: 0.,
            gait: 0.,
            active: true,
            mind: Default::default(),
        }),
        avatar_override: AVATAR_DEFAULT,
        hero_candidate: false,
        personality: Personality::for_citizen(id, seed),
        cruise_speed: 1.3,
        schedule: vec![],
        active_block: 0,
        owned_car: None,
        leg: CitizenLeg::Visit(visit.clone()),
        materialized: true,
        pos: [x, z],
        y,
        yaw,
        speed: 0.,
        gait: 0.,
        held_prop: HeldPropKind::None,
        last_social: SocialDirective::default(),
        audio_events: 0,
        car_audio_events: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Network, SignalTiming, Standards, life::LifeSim, navigation::WalkMap, output::AgentBuffer,
        vehicles::Fleet,
    };

    fn scene() -> (Network, LifeSim) {
        let paths = eo_data::DataPaths::discover().unwrap();
        let mut net =
            Network::new(SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap());
        net.walk_map = Some(Arc::new(WalkMap::default()));
        let life = LifeSim::standalone_for_network(42, &net, true, false, true, false);
        (net, life)
    }
    fn shop() -> Site {
        let mut shop = Site::new("unit");
        let start = shop.point([0., 2., 0.]);
        let steps = shop.point([0., 1., 2.]);
        let till = shop.point([3., 1., 2.]);
        let closed = shop.point([2., 2., 0.]);
        shop.path(start, steps, 1.25);
        shop.path(steps, till, 1.25);
        shop.path(start, closed, 1.25);
        shop.action(till, Pose::Browse, 0., 2., [9., 18.]);
        shop.action(closed, Pose::Photo, 0., 2., [18., 9.]);
        shop.start(start);
        shop
    }
    #[test]
    fn daily_walk_future_asset_honours_hours_height_player_and_streaming() {
        let (net, mut life) = scene();
        let catalog = &net.walk_map.as_ref().unwrap().activities;
        catalog.publish("market", vec![shop(), shop()]);
        let fleet = Fleet::default();
        life.player_pos = Some([0., 2., 0.8]);
        let tick = |life: &mut LifeSim, i: u32| {
            life.step(&net, &fleet, [0.; 2], 12., i as f64 * 0.05, 0.05, &[]);
        };
        tick(&mut life, 0);
        assert_eq!(life.citizens.len(), 1);
        assert_eq!(life.citizens[0].pos, [0., 0.]);
        let id = life.citizens[0].id;
        life.social.greet(id, [0., 2., 0.8], 0.);
        tick(&mut life, 1);
        let mut out = AgentBuffer::default();
        life.write_output(&mut out, [0.; 2]);
        assert_eq!(out.walkers.len(), 1);
        assert_eq!(out.activities[0].1.pose, Pose::Wave);
        assert_eq!(out.walkers[0].id, out.activities[0].0);
        life.player_pos = Some([0., -3., 0.8]);
        let mut arrived = false;
        for i in 2..190 {
            if i == 62 {
                catalog.publish("market", vec![shop()]);
            }
            let prev = life.citizens[0].pos;
            tick(&mut life, i);
            let c = &life.citizens[0];
            assert_eq!(c.id, id);
            assert!((c.pos[0] - prev[0]).hypot(c.pos[1] - prev[1]) < 0.064);
            assert!(c.pos[0] == 0. || c.pos[1] == 2.);
            if let CitizenLeg::Visit(v) = &c.leg {
                assert_ne!(v.performance.pose, Pose::Photo);
                arrived |= v.performance.pose == Pose::Browse && c.pos == [3., 2.] && c.y == 1.;
            }
        }
        assert!(arrived);
        catalog.publish("market", vec![]);
        tick(&mut life, 190);
        assert!(!life.citizens[0].materialized);
    }

    #[test]
    fn daily_walk_opposing_commuters_pass_on_verified_shoulders() {
        let (net, mut life) = scene();
        let mut street = Site::new("promenade");
        for x in 0..=8 {
            let node = street.point([x as f64, 0., 0.]);
            if x > 0 {
                street.path(node - 1, node, 1.25);
            }
            if x == 0 || x == 8 {
                street.action(node, Pose::Wait, 0., 0.5, [0., 24.]);
                street.start(node);
            }
        }
        street.passing_space(|a, b| a[2].abs() < 0.8 && b[2].abs() < 0.8);
        net.walk_map
            .as_ref()
            .unwrap()
            .activities
            .publish("walk", vec![street]);
        let fleet = Fleet::default();
        for i in 0..145 {
            life.step(&net, &fleet, [0.; 2], 12., i as f64 * 0.05, 0.05, &[]);
            let a = life.citizens[0].pos;
            let b = life.citizens[1].pos;
            assert!((a[0] - b[0]).hypot(a[1] - b[1]) > 0.55);
        }
        assert!(life.citizens[0].pos[0] > 7.5 && life.citizens[1].pos[0] < 0.5);
    }

    #[test]
    fn daily_walk_rider_keeps_identity_as_car_moves_and_releases_seat() {
        let (net, mut life) = scene();
        let catalog = &net.walk_map.as_ref().unwrap().activities;
        let fleet = Fleet::default();
        let mut id = None;
        for i in 0..20 {
            let seat = Attachment {
                key: 15,
                feet: [i as f64, -8., 0.],
                rotation: [0., 0., 0., 1.],
                speed: 0.,
                pose: Pose::Sit,
                lighting: 1.,
            };
            catalog.attachments(Arc::new(vec![seat]));
            life.step(&net, &fleet, [0.; 2], 12., i as f64 * 0.05, 0.05, &[]);
            let mut out = AgentBuffer::default();
            life.write_output(&mut out, [0.; 2]);
            assert_eq!(out.walkers.len(), 1);
            assert_eq!(out.walkers[0].id, *id.get_or_insert(out.walkers[0].id));
            assert_eq!(out.walkers[0].pos, [i as f32, -8., 0.]);
            assert_eq!(out.activities[0].1.moving, Some(15));
        }
        catalog.attachments(Default::default());
        life.step(&net, &fleet, [0.; 2], 12., 1., 0.05, &[]);
        let mut out = AgentBuffer::default();
        life.write_output(&mut out, [0.; 2]);
        assert!(out.walkers.is_empty());
    }
}
