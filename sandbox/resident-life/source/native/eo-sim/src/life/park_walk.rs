//! Opt-in vehicle connections on surveyed streets. A parking stall is
//! not a pedestrian destination. Verify the exit, the sidewalk graph and
//! the strip around the parked vehicle before committing to the drive.
use super::{goal_walk::{GoalPlan, GoalWalker, Status}, *};
use crate::{navigation::WalkMap, stalls::{ParkingStall, StallStatus}};
mod initial;
#[cfg(test)]
pub(super) mod commute;
pub use initial::InitialSurvey;

const BODY: f64 = 0.36;
const MAX_CANDIDATES: usize = 12;
const MAX_LINK: f64 = 6.;
const RETRY: f64 = 2.;
pub type Surface = Arc<dyn Fn(P2) -> Option<f64> + Send + Sync>;

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Report {
    pub phase: &'static str,
    pub reason: &'static str,
    pub origin: P2,
    pub goal: P2,
    pub stand: P2,
    pub turn: Option<P2>,
    pub landing: Option<P2>,
    pub stall: StallId,
    pub destination_stall: Option<StallId>,
    pub checked: usize,
    pub samples: usize,
    pub distance_m: f64,
    /// Door frame, positive support at the driver mark and samples just
    /// outside the registered facade. These never authorize a route.
    pub survey: Option<Survey>,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct Survey {
    pub door: P2,
    pub normal: P2,
    pub frontage: [SurfaceProbe; 4],
    pub driver: SurfaceProbe,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct SurfaceProbe {
    pub at: P2,
    pub blocked: bool,
    pub sidewalk: bool,
    pub pavement: bool,
    pub height_m: Option<f64>,
}

#[derive(Default)]
pub(super) struct ParkWalks {
    enabled: bool,
    surface: Option<Surface>,
    pub(super) vehicle_surface: Option<Surface>,
    reports: HashMap<CitizenId, Report>,
    pending: HashMap<CitizenId, Pending>,
    active: HashMap<CitizenId, Connection>,
}

struct Pending {
    start: Connection,
    candidates: Vec<StallId>,
    dest: PlaceId,
}

struct Connection {
    purpose: WalkPurpose,
    /// A successful, still undispatched preflight. Never a claim on the bay.
    offer: Option<travel_choice::Car>,
    route: FootRoute,
    step: usize,
    walker: GoalWalker,
    marks: Vec<P2>,
    next: usize,
    bay: Bay,
    turn: Option<P2>,
    landing: P2,
    goal: P2,
    start: P2,
    samples: usize,
}

impl Connection {
    fn metres(&self) -> f64 {
        let mut previous = self.start;
        self.marks.iter().map(|&point| {
            let length = distance(previous, point);
            previous = point;
            length
        }).sum()
    }
}

#[derive(Clone, Copy)]
struct Bay {
    id: StallId,
    pos: P2,
    heading: f64,
    len: f64,
    wid: f64,
    stand: P2,
}

fn distance(a: P2, b: P2) -> f64 {
    geom::hypot(a[0] - b[0], a[1] - b[1])
}

impl Bay {
    fn new(stall: &ParkingStall, car: &OwnedVehicle) -> Self {
        Self {
            id: stall.id, pos: stall.pos, heading: stall.heading,
            len: car.len, wid: car.wid, stand: stall.driver_door_stand_point(car.wid),
        }
    }

    fn at(self, forward: f64, left: f64) -> P2 {
        let (sin, cos) = self.heading.sin_cos();
        [self.pos[0] + forward * sin + left * cos, self.pos[1] + forward * cos - left * sin]
    }

    fn local(self, p: P2) -> P2 {
        let (sin, cos) = self.heading.sin_cos();
        let [x, z] = [p[0] - self.pos[0], p[1] - self.pos[1]];
        [x * sin + z * cos, x * cos - z * sin]
    }

    // The only exception to sidewalk support is the short strip beside
    // this car and around one end. It may not cross the road or jump to
    // the facing sidewalk. The driver side can sit just outside the bay.
    fn access(self, point: P2) -> bool {
        let [forward, left] = self.local(point);
        forward.abs() <= self.len * 0.5 + 1.1
            && (-self.wid * 0.5 - 2.8..=self.wid * 0.5 + 1.1).contains(&left)
    }
}

fn clear_body(p: P2, body: TrafficObstacle, radius: f64) -> bool {
    let [x, z] = [p[0] - body.pos[0], p[1] - body.pos[1]];
    let (sin, cos) = body.yaw.sin_cos();
    let forward = (x * sin + z * cos).abs() - 0.5 * body.length;
    let lateral = (x * cos - z * sin).abs() - 0.5 * body.width;
    forward.max(0.).hypot(lateral.max(0.)) >= radius
}

struct Ground<'a> {
    net: &'a Network,
    map: &'a WalkMap,
    surface: Option<&'a Surface>,
    bay: Bay,
    cars: Vec<TrafficObstacle>,
}

impl Ground<'_> {
    /// A moving walker can overshoot a sharp bend and remain facing a
    /// blocked strip. Brake at real corners only, then turn in place.
    /// Keep the same gait clock and start the new leg on the actual feet.
    fn section(
        &self, c: &Citizen, start: P2, yaw: f64, gait: f64, marks: &[P2],
    ) -> Option<(GoalWalker, usize)> {
        let mut end = 1;
        while end < marks.len() {
            let before = if end == 1 { start } else { marks[end - 2] };
            let middle = marks[end - 1];
            let after = marks[end];
            let u = [middle[0] - before[0], middle[1] - before[1]];
            let v = [after[0] - middle[0], after[1] - middle[1]];
            if u[0] * v[0] + u[1] * v[1] < 0.85 * distance(before, middle) * distance(middle, after) {
                break;
            }
            end += 1;
        }
        let empty = WalkMap::default();
        let walker = GoalWalker::new(GoalPlan {
            id: c.walker_id, start, yaw, cruise: c.cruise_speed, goals: &marks[..end], face: None,
        }, &empty, |p| self.height(p), |a, b, r| self.sweep([a[0], a[2]], [b[0], b[2]], r))
            .and_then(|w| w.align_departure().join(0., gait))?;
        Some((walker, end))
    }

    fn height(&self, point: P2) -> Option<f64> {
        if !point.into_iter().all(f64::is_finite) || !self.map.clear(point, point)
            || self.map.blocked.as_ref().is_some_and(|b| b(point))
        {
            return None;
        }
        let sidewalk = self.map.sidewalk.as_ref()?(point) && self.map.street_support(point);
        if !sidewalk && !self.bay.access(point) {
            return None;
        }
        // If an authoritative street probe was supplied, require positive
        // geometry on sidewalks too. The generic elevation can fall back
        // to terrain and cannot distinguish a missing sidewalk from a slab.
        let y = match self.surface {
            Some(surface) => surface(point)?,
            None if sidewalk => self.map.elevation.as_ref()?(point),
            None => return None,
        };
        y.is_finite().then_some(y)
    }

    fn sweep(&self, a: P2, b: P2, radius: f64) -> bool {
        let d = distance(a, b);
        if !d.is_finite() || d > MAX_LINK + 1e-8 || !self.map.clear(a, b) || self.net.occluded_2d(a, b) {
            return false;
        }
        // Include both endpoints and both sides. An unclassified layer,
        // missing deck, building, car or discontinuous height rejects the link.
        let count = (d / 0.05).ceil().max(1.) as usize;
        let axis = if d > 1e-8 { [(b[1] - a[1]) / d, (a[0] - b[0]) / d] } else { [1., 0.] };
        let mut previous = [None; 3];
        for i in 0..=count {
            let t = i as f64 / count as f64;
            let p = std::array::from_fn(|j| a[j] + (b[j] - a[j]) * t);
            if self.cars.iter().any(|&car| !clear_body(p, car, radius)) { return false; }
            for (lane, side) in [0., -radius, radius].into_iter().enumerate() {
                let q = std::array::from_fn(|j| p[j] + axis[j] * side);
                let Some(y) = self.height(q) else { return false };
                if previous[lane].is_some_and(|h: f64| (h - y).abs() > 0.16) { return false; }
                previous[lane] = Some(y);
            }
        }
        true
    }

    fn links(&self) -> Option<Vec<P2>> {
        let bay = self.bay;
        let sidewalk = self.map.sidewalk.as_ref()?;
        let car_clear = |p| sidewalk(p) && self.map.street_support(p);
        if car_clear(bay.stand) && self.sweep(bay.stand, bay.stand, BODY) {
            return Some(vec![bay.stand]);
        }
        let driver = bay.wid * 0.5 + 0.65;
        // The tail and nose remain separate alternatives. Never cross the
        // vehicle or choose a point on a different side of the carriageway.
        for offset in [-0.60, 0.60, -0.42, 0.42, -0.73, 0.73] {
            let along = offset + f64::signum(offset) * bay.len * 0.5;
            let turn = bay.at(along, driver);
            let probe = bay.at(along, -bay.wid * 0.5 - 1.2);
            let Some(foot) = crate::routing::offer_footway(self.net, probe, 3.) else { continue };
            let left = bay.local(foot.pos)[1];
            if left >= 0. || !car_clear(foot.pos) { continue; }
            // A centerline can be several decimetres beyond the nearest
            // surveyed apron. Try a shorter landing on the same bank,
            // proving both the approach and its link to the footway.
            for shift in [0., 0.35, 0.70] {
                let crossing = bay.at(along, left + shift);
                if car_clear(crossing) && self.map.entrance_link(crossing, foot.pos)
                    && self.sweep(bay.stand, turn, BODY) && self.sweep(turn, crossing, BODY)
                {
                    return Some(vec![bay.stand, turn, crossing]);
                }
            }
        }
        None
    }
}

impl LifeSim {
    pub fn enable_park_walks(&mut self) {
        self.park_walk.enabled = true;
    }

    /// Install independent walking and vehicle support on a fresh world.
    /// Each departure surveys its own two bays. Existing parking assignments
    /// remain intact, including those of residents already away from home.
    pub fn enable_surveyed_driving(&mut self, pedestrian: Surface, road: Surface) -> Result<(), &'static str> {
        if self.last_time != 0. || self.residents_have_ticked()
            || self.stats.trips_started != 0 || self.stats.drive_legs_started != 0
            || self.park_walk.vehicle_surface.is_some() || !self.park_walk.reports.is_empty()
        {
            return Err("surveyed driving requires a fresh world");
        }
        self.enable_vehicles = true;
        self.enable_park_walks();
        self.enable_resident_drive();
        self.set_park_surface(pedestrian);
        self.resident_drive.set_road(Some(Arc::clone(&road)));
        self.park_walk.vehicle_surface = Some(road);
        Ok(())
    }

    /// Check the actual claim before consuming time or moving the body. A
    /// stalled drive keeps its leg, including a partially completed pull-in.
    pub(super) fn hold_invalid_drive(&mut self, net: &Network, idx: usize) -> bool {
        if !self.park_walk.enabled || !self.resident_drive.enabled() {
            return false;
        }
        let c = &self.citizens[idx];
        let (stall_id, route, parked) = match &c.leg {
            CitizenLeg::PullOutCar { dest_stall, route, .. } => (*dest_stall, Some((route, 0)), false),
            CitizenLeg::Driving { dest_stall, route, step_idx, .. } => (*dest_stall, Some((route, *step_idx)), false),
            CitizenLeg::ParkingCar { stall_id, .. } => (Some(*stall_id), None, false),
            CitizenLeg::UnlockCar { stall_id, .. } | CitizenLeg::EnterCar { stall_id, .. }
            | CitizenLeg::ExitCar { stall_id, .. } | CitizenLeg::LockCar { stall_id, .. } => (Some(*stall_id), None, true),
            _ => return false,
        };
        let valid = c.owned_car.as_ref().zip(stall_id.and_then(|id| self.stalls.get(id)))
            .is_some_and(|(car, stall)| {
                let citizen_id = c.id;
                let vehicle_id = car.vehicle_id;
                if parked {
                    return car.parked && car.current_stall == Some(stall.id)
                        && car.pos == stall.pos && car.heading == stall.heading
                        && stall.status == (StallStatus::Occupied { citizen_id, vehicle_id });
                }
                if car.parked || car.current_stall.is_some()
                    || stall.status != (StallStatus::Reserved { citizen_id, vehicle_id })
                {
                    return false;
                }
                let live = |id: LaneId| net.lanes.get(id as usize)
                    .filter(|l| l.alive && l.pts.len() >= 2);
                let Some(lane) = live(stall.lane) else { return false };
                if !(0. ..=lane.length).contains(&stall.lane_arc) { return false; }
                // A recycled lane handle can be alive in a different tile.
                let (x, z, ..) = geom::at_arc(&lane.pts, &lane.cum, stall.lane_arc);
                if distance([x, z], stall.pos) > 12. { return false; }
                if let Some((path, step)) = route {
                    let Some(current) = live(car.lane) else { return false };
                    if let CitizenLeg::Driving { .. } = c.leg
                        && !self.resident_motion(car).is_some_and(|m| m.corner.is_some())
                    {
                        if !(0. ..=current.length).contains(&car.arc) { return false; }
                        let (x, z, ..) = geom::at_arc(&current.pts, &current.cum, car.arc);
                        if distance([x, z], car.pos) > 0.05 { return false; }
                    }
                    path.steps.get(step).is_some_and(|s| s.lane == car.lane)
                        && path.steps.last().is_some_and(|s| s.lane == stall.lane)
                        && (path.goal_arc - stall.lane_arc).abs() <= 1e-6
                } else {
                    car.lane == stall.lane && (car.arc - stall.lane_arc).abs() <= 1e-6
                }
            });
        if valid {
            if let Some(report) = self.park_walk.reports.get_mut(&c.id)
                && report.reason == "drive_invalidated"
            {
                report.reason = "verified";
            }
            return false;
        }
        let c = &mut self.citizens[idx];
        c.speed = 0.;
        if let Some(car) = c.owned_car.as_mut() {
            car.speed = 0.;
            car.braking = true;
        }
        if let Some(report) = self.park_walk.reports.get_mut(&c.id) {
            report.reason = "drive_invalidated";
        }
        true
    }

    pub(super) fn transport_home(&self, c: &Citizen) -> bool {
        c.materialized && (super::household::at_home(self, c)
            || matches!(c.leg, CitizenLeg::InsidePortal {
                place_id, place_kind: PlaceKind::Home, macro_dest: None, ..
            } if place_id == c.home_place && self.places.get(place_id).is_some_and(|p| {
                p.kind == PlaceKind::Home && distance(c.pos, p.door.pos) <= 0.30
            })))
    }

    pub(crate) fn park_checkpoint(&self, c: &Citizen) -> bool {
        let Some(car) = c.owned_car.as_ref() else { return true };
        if !self.enable_vehicles || !self.park_walk.enabled || !c.materialized {
            return true;
        }
        if self.park_walk.active.contains_key(&c.id) || self.park_walk.pending.contains_key(&c.id)
            || self.pending_exits.contains_key(&c.id)
                && self.park_walk.reports.get(&c.id).is_some_and(|r| r.phase == "waiting")
            || matches!(c.leg, CitizenLeg::Walking { purpose: WalkPurpose::ToCar { .. }, .. }
                | CitizenLeg::UnlockCar { .. } | CitizenLeg::EnterCar { .. }
                | CitizenLeg::PullOutCar { .. } | CitizenLeg::Driving { .. }
                | CitizenLeg::ParkingCar { .. } | CitizenLeg::ExitCar { .. } | CitizenLeg::LockCar { .. })
        {
            return false;
        }
        car.parked && car.speed == 0. && car.current_stall == car.home_stall
            && car.home_stall.and_then(|id| self.stalls.get(id)).is_some_and(|stall| {
                car.pos == stall.pos && car.heading == stall.heading
                    && stall.status == (StallStatus::Occupied { citizen_id: c.id, vehicle_id: car.vehicle_id })
            })
            && (car.travelled == 0. || self.transport_home(c))
    }

    pub fn set_park_surface(&mut self, surface: Surface) {
        self.park_walk.surface = Some(surface);
    }

    pub fn park_walk_report(&self, cid: CitizenId) -> Option<Report> {
        self.park_walk.reports.get(&cid).copied()
    }

    pub(super) fn park_walk_enabled(&self) -> bool { self.park_walk.enabled }

    fn parking_ground<'a>(&'a self, net: &'a Network, bay: Bay) -> Option<Ground<'a>> {
        self.parking_ground_except(net, bay, None)
    }

    fn parking_ground_except<'a>(
        &'a self, net: &'a Network, bay: Bay, replaced: Option<StallId>,
    ) -> Option<Ground<'a>> {
        let map = net.walk_map.as_deref()?;
        if map.pavement.is_none() || map.sidewalk.is_none()
            || map.elevation.is_none() || map.blocked.is_none()
        {
            return None;
        }
        let mut cars = vec![TrafficObstacle {
            pos: bay.pos, yaw: bay.heading, length: bay.len, width: bay.wid, level: 0,
        }];
        for car in self.citizens.iter().filter_map(|c| c.owned_car.as_ref()) {
            if car.current_stall != Some(bay.id) && !replaced.is_some_and(|id| car.current_stall == Some(id))
                && distance(car.pos, bay.pos) <= 20.
            {
                cars.push(TrafficObstacle {
                    pos: car.pos, yaw: car.heading, length: car.len, width: car.wid, level: 0,
                });
            }
        }
        Some(Ground { net, map, surface: self.park_walk.surface.as_ref(), bay, cars })
    }

    fn park_survey(&self, net: &Network, place: PlaceId, stand: P2) -> Option<Survey> {
        let map = net.walk_map.as_deref()?;
        let door = self.places.get(place)?.door;
        let sample = |at| SurfaceProbe {
            at,
            blocked: map.blocked.as_ref().is_some_and(|b| b(at)),
            sidewalk: map.sidewalk.as_ref().is_some_and(|s| s(at)),
            pavement: map.pavement.as_ref().is_some_and(|p| p(at)),
            height_m: self.park_walk.surface.as_ref().and_then(|h| h(at)).filter(|y| y.is_finite()),
        };
        let [x,z] = door.normal;
        let point = |d: f64, side: f64| [door.pos[0] + x * d - z * side, door.pos[1] + z * d + x * side];
        Some(Survey {
            door: door.pos, normal: door.normal,
            frontage: [point(0.001, 0.), point(0.4, 0.), point(0.2, -0.29), point(0.2, 0.29)].map(sample),
            driver: sample(stand),
        })
    }

    fn parking_plan(
        &self, net: &Network, idx: usize, place: PlaceId, stall_id: StallId,
        purpose: WalkPurpose,
    ) -> Result<Connection, &'static str> {
        self.parking_plan_except(net, idx, place, stall_id, purpose, None)
    }

    fn parking_plan_except(
        &self, net: &Network, idx: usize, place: PlaceId, stall_id: StallId,
        purpose: WalkPurpose, replaced: Option<StallId>,
    ) -> Result<Connection, &'static str> {
        let c = &self.citizens[idx];
        let car = c.owned_car.as_ref().ok_or("no_vehicle")?;
        let stall = self.stalls.get(stall_id).ok_or("missing_stall")?;
        let bay = Bay::new(stall, car);
        let ground = self.parking_ground_except(net, bay, replaced).ok_or("missing_map")?;
        let door = self.places.get(place).ok_or("missing_place")?.door;
        let threshold = ground.map.exterior_threshold(door.pos, door.normal)
            .ok_or("unsupported_threshold")?;
        // Initial allocations are audited independently. Recheck a later
        // destination against the live cars and road before reserving it.
        if let Some(road) = &self.park_walk.vehicle_surface
            && let Some(fault) = ground.body_fault(stall, road)
        {
            return Err(fault.reason);
        }
        let outbound = matches!(purpose, WalkPurpose::ToCar { .. });
        let portal = if self.travel_choices.enabled && outbound && c.pos != door.pos {
            self.travel_street_start(net, place, c.pos).ok_or("unsupported_origin")?
        } else if outbound && c.pos != door.pos {
            if distance(c.pos, threshold) > 0.30 || !ground.map.entrance_link(c.pos, threshold) {
                return Err("unsupported_origin");
            }
            c.pos
        } else { threshold };
        let mut links = ground.links().ok_or("unsupported_driver_access")?;
        let turn = links.get(1).copied();
        let landing = *links.last().unwrap();
        let (from, goal) = if outbound { (portal, landing) } else { (landing, portal) };
        let route = net.resident_search(c.id, from, None, goal).ok_or("no_footway_route")?;
        if route.steps.last().is_none_or(|s| s.exit_end != 2) { return Err("partial_route"); }
        if route.steps.len() > 4 { return Err("long_connection"); }
        let mut path = vec![from];
        for step in &route.steps {
            // Ordinary corners are supported; a crossing needs the full
            // signal and kerb controller and cannot use this local access.
            if step.transition == FootTransition::Cross { return Err("crossing_required"); }
            let way = net.footways.get(step.footway as usize).filter(|f| f.alive && f.routable)
                .ok_or("missing_footway")?;
            let at = |arc| {
                let (x, z, ..) = geom::at_arc(&way.pts, &way.cum, arc);
                [x, z]
            };
            let entry = at(step.enter_arc);
            if !ground.map.entrance_link(*path.last().unwrap(), entry) { return Err("unsupported_link"); }
            path.push(entry);
            let lo = step.enter_arc.min(step.exit_arc);
            let hi = step.enter_arc.max(step.exit_arc);
            let mut bends: Vec<_> = way.cum.iter().copied().filter(|&a| a > lo && a < hi).collect();
            if step.dir < 0 { bends.reverse(); }
            path.extend(bends.into_iter().map(at));
            path.push(at(step.exit_arc));
        }
        if !ground.map.entrance_link(*path.last().unwrap(), goal) { return Err("unsupported_link"); }
        path.push(goal);
        if outbound {
            links.reverse();
            path.extend(links.into_iter().skip(1));
        } else {
            links.extend(path.into_iter().skip(1));
            path = links;
        }
        let start = path[0];
        let goal = *path.last().unwrap();
        let mut goals: Vec<P2> = Vec::new();
        for link in path.windows(2) {
            let d = distance(link[0], link[1]);
            if d < 1e-5 { continue; }
            let n = (d / MAX_LINK).ceil() as usize;
            if n > 16 || goals.len() + n > 16 { return Err("long_connection"); }
            for i in 1..=n {
                let t = i as f64 / n as f64;
                let p = std::array::from_fn(|j| link[0][j] + (link[1][j] - link[0][j]) * t);
                let prev = goals.last().copied().unwrap_or(start);
                if distance(prev, p) < 0.22 {
                    if distance(p, goal) <= 1e-8 && !goals.is_empty() {
                        goals.pop();
                    } else {
                        continue;
                    }
                }
                goals.push(p);
            }
        }
        if goals.last().is_none_or(|&p| distance(p, goal) > 0.015) { return Err("short_endpoint"); }
        // Verify the final polyline after merging near-duplicate marks.
        // A discarded bend cannot authorize a shortcut through a wall.
        let mut samples = 0;
        let mut prev = start;
        for &p in &goals {
            if !ground.sweep(prev, p, BODY) { return Err("blocked_connection"); }
            samples += 3 * ((distance(prev, p) / 0.05).ceil() as usize + 1);
            prev = p;
        }
        // The ordinary sidewalk policy excludes the driver's side of a
        // parked vehicle. The same controller uses the stricter sampled
        // support and sweep callbacks for this one connection.
        let (walker, next) = ground.section(c, start, c.yaw, c.gait, &goals).ok_or("invalid_waypoints")?;
        Ok(Connection { purpose, offer: None, route, step: 0, walker, marks: goals, next, bay, turn, landing, goal, start, samples })
    }

    /// A failed preflight keeps the original indoor leg and its scheduled
    /// intent. Share the street search budget with all other residents.
    pub(super) fn prepare_park_departure(
        &mut self, net: &Network, idx: usize, stall: StallId, dest: PlaceId, kind: PlaceKind, goal: P2,
    ) -> bool {
        let c = &self.citizens[idx];
        let cid = c.id;
        let CitizenLeg::InsidePortal { place_id: origin, macro_dest: None, .. } = c.leg else {
            return false;
        };
        let Some(car) = &c.owned_car else { return false };
        let mut report = Report {
            phase: "waiting", reason: "budget", origin: c.pos, goal, stand: car.pos,
            stall, destination_stall: None, turn: None, landing: None, checked: 0, samples: 0, distance_m: 0., survey: None,
        };
        let mut retry_at = self.last_time + RETRY;
        let mut pending = self.park_walk.pending.remove(&cid)
            .filter(|p| p.dest == dest && p.start.bay.id == stall);
        if pending.is_none() && self.walk_searches_left != 0 {
            self.walk_searches_left -= 1;
            let purpose = WalkPurpose::ToCar { stall_id: stall, dest_place: dest };
            if let Some(s) = self.stalls.get(stall) { report.stand = s.driver_door_stand_point(car.wid); }
            match self.parking_plan(net, idx, origin, stall, purpose) {
                Ok(start) => pending = Some(Pending { start, candidates: Vec::new(), dest }),
                Err(reason) => {
                    report.reason = reason;
                    report.survey = self.park_survey(net, origin, report.stand);
                }
            }
        }
        if let Some(mut plan) = pending {
            report.stand = plan.start.bay.stand;
            report.turn = plan.start.turn;
            report.landing = Some(plan.start.landing);
            report.samples = plan.start.samples;
            report.reason = "budget";
            while self.walk_searches_left > 0 && plan.candidates.len() < MAX_CANDIDATES {
                let Some(candidate) = self.stalls.find_nearest_free_where(goal, 180., car.len, |s| {
                    !plan.candidates.contains(&s.id) && s.lane != NONE
                        && net.lanes.get(s.lane as usize).is_some_and(|l| l.alive)
                }) else {
                    report.reason = "no_free_stall";
                    break;
                };
                self.walk_searches_left -= 1;
                plan.candidates.push(candidate);
                match self.parking_plan(net, idx, dest, candidate, WalkPurpose::ToPlace(dest)) {
                    Ok(arrival) => {
                        if self.resident_drive.enabled() {
                            let route = match self.preflight_resident_drive(net, idx, stall, candidate) {
                                Ok(route) => route,
                                Err(reason) => {
                                    report.reason = reason;
                                    continue;
                                }
                            };
                            plan.start.offer = Some(travel_choice::Car {
                                drive_m: route.total_length_m,
                                drive_s: route.estimated_time_s,
                                access_m: plan.start.metres() + arrival.metres(),
                            });
                            self.resident_drive.set_road(self.park_walk.vehicle_surface.clone());
                        }
                        report.phase = "approach";
                        report.reason = "verified";
                        report.destination_stall = Some(candidate);
                        report.checked = plan.candidates.len();
                        report.goal = plan.start.goal;
                        self.park_walk.reports.insert(cid, report);
                        self.park_walk.active.insert(cid, plan.start);
                        return true;
                    }
                    Err(reason) => report.reason = reason,
                }
            }
            report.checked = plan.candidates.len();
            if self.walk_searches_left == 0 && plan.candidates.len() < MAX_CANDIDATES {
                self.park_walk.pending.insert(cid, plan);
                retry_at = self.last_time;
            }
        } else if self.walk_searches_left == 0 && report.reason == "budget" {
            retry_at = self.last_time;
        }
        self.park_walk.reports.insert(cid, report);
        self.pending_exits.insert(cid, PendingExit {
            origin, destination: dest, kind, goal, block: c.active_block, retry_at,
        });
        self.citizens[idx].speed = 0.;
        false
    }

    /// Read the same departure's measurements without spending another search.
    /// A queued search or the legacy two-walk check cannot certify a drive.
    pub(super) fn car_offer(&self, idx: usize, dest: PlaceId) -> travel_choice::Offer<travel_choice::Car> {
        use travel_choice::Offer;
        let Some(c) = self.citizens.get(idx) else { return Offer::Rejected("missing_owner") };
        let Some(car) = &c.owned_car else { return Offer::Rejected("no_vehicle") };
        if !self.enable_vehicles || !self.park_walk.enabled {
            return Offer::Rejected("vehicles_disabled");
        }
        if !car.parked || !matches!(c.leg, CitizenLeg::InsidePortal { macro_dest: None, .. }) {
            return Offer::Rejected("not_parked_at_departure");
        }
        let Some(plan) = self.park_walk.active.get(&c.id) else {
            if self.park_walk.pending.get(&c.id).is_some_and(|p| p.dest == dest) {
                return Offer::Proposal("parking_search_pending");
            }
            if self.pending_exits.get(&c.id).is_some_and(|p| p.destination == dest)
                && let Some(report) = self.park_walk.reports.get(&c.id)
            {
                if report.reason == "budget" { return Offer::Proposal("parking_search_pending"); }
                return Offer::Rejected(report.reason);
            }
            return Offer::Proposal("parking_not_checked");
        };
        if plan.purpose != (WalkPurpose::ToCar { stall_id: plan.bay.id, dest_place: dest }) {
            return Offer::Proposal("different_destination");
        }
        let Some(offer) = plan.offer else { return Offer::Proposal("drive_not_checked") };
        if car.current_stall != Some(plan.bay.id) || car.pos != plan.bay.pos
            || car.heading != plan.bay.heading || car.speed.abs() > 1e-6 || !car.speed.is_finite()
            || !self.stalls.get(plan.bay.id).is_some_and(|s| {
                s.status == (StallStatus::Occupied { citizen_id: c.id, vehicle_id: car.vehicle_id })
            })
        {
            return Offer::Rejected("unclaimed_origin");
        }
        if self.verified_destination(idx).is_none() {
            return Offer::Rejected("occupied_destination");
        }
        Offer::Verified(offer)
    }

    /// Only discard an undispatched approach. Never release the owner's
    /// parked car, a live walk or a destination already claimed while driving.
    pub(super) fn discard_park_offer(&mut self, idx: usize) {
        let Some(c) = self.citizens.get(idx) else { return };
        let cid = c.id;
        if !matches!(c.leg, CitizenLeg::InsidePortal { macro_dest: None, .. }) { return; }
        let prepared = self.park_walk.active.get(&cid).is_some_and(|p| {
            matches!(p.purpose, WalkPurpose::ToCar { .. })
        });
        let pending = self.park_walk.pending.remove(&cid);
        if prepared { self.park_walk.active.remove(&cid); }
        let waiting = self.park_walk.reports.get(&cid).is_some_and(|r| r.phase == "waiting")
            && self.pending_exits.contains_key(&cid);
        if prepared || pending.is_some() || waiting {
            self.park_walk.reports.remove(&cid);
            if waiting || pending.is_some_and(|p| self.pending_exits.get(&cid).is_some_and(|e| e.destination == p.dest)) {
                self.pending_exits.remove(&cid);
            }
        }
    }

    pub(super) fn start_park_connection(&mut self, idx: usize) {
        let c = &mut self.citizens[idx];
        let Some(plan) = self.park_walk.active.get_mut(&c.id) else { return };
        plan.offer = None;
        c.pos = plan.start;
        let (goal, purpose, route) = (plan.goal, plan.purpose, plan.route.clone());
        self.install_walk_leg(idx, goal, purpose, Some(route));
    }

    pub(super) fn verified_destination(&self, idx: usize) -> Option<StallId> {
        let report = self.park_walk.reports.get(&self.citizens[idx].id)?;
        let id = report.destination_stall?;
        self.stalls.get(id)?.is_free().then_some(id)
    }

    pub(super) fn park_arrival(
        &mut self, net: &Network, idx: usize, stall: StallId, dest: PlaceId, time: f64,
    ) {
        let c = &self.citizens[idx];
        let cid = c.id;
        if self.walk_searches_left == 0 || self.walk_retry_at.get(&cid).is_some_and(|&t| t > time) {
            return;
        }
        self.walk_searches_left -= 1;
        let mut report = self.park_walk.reports.get(&cid).copied().unwrap_or(Report {
            phase: "waiting", reason: "unverified", origin: c.pos, goal: c.pos, stand: c.pos,
            stall, destination_stall: Some(stall), turn: None, landing: None, checked: 0, samples: 0, distance_m: 0., survey: None,
        });
        report.phase = "waiting";
        report.origin = c.pos;
        report.stand = c.pos;
        report.stall = stall;
        report.goal = self.places.get(dest).map_or(c.pos, |p| p.door.pos);
        report.distance_m = 0.;
        report.landing = None;
        report.turn = None;
        report.survey = None;
        report.samples = 0;
        let plan = self.parking_plan(net, idx, dest, stall, WalkPurpose::ToPlace(dest));
        match plan {
            Ok(plan) if distance(c.pos, plan.start) <= 0.015 => {
                report.phase = "arrival";
                report.reason = "verified";
                report.landing = Some(plan.landing);
                report.turn = plan.turn;
                report.samples = plan.samples;
                report.goal = plan.goal;
                self.park_walk.active.insert(cid, plan);
                self.park_walk.reports.insert(cid, report);
                self.walk_retry_at.remove(&cid);
                self.start_park_connection(idx);
                return;
            }
            Ok(_) => report.reason = "stand_changed",
            Err(reason) => report.reason = reason,
        }
        self.park_walk.reports.insert(cid, report);
        self.walk_retry_at.insert(cid, time + RETRY);
    }

    /// The real footway route remains on CitizenLeg for the motion feed.
    /// Only this particular car-to-door transfer uses the short connection
    /// controller. An invalidation leaves the feet where they last stood.
    pub(super) fn step_park_connection(
        &mut self, net: &Network, fleet: &Fleet, idx: usize, purpose: WalkPurpose,
        near: &[PedObstacle], player: Option<TrafficObstacle>, dt: f64,
    ) -> bool {
        let c = &self.citizens[idx];
        let cid = c.id;
        let Some(mut plan) = self.park_walk.active.remove(&cid) else { return false };
        if plan.purpose != purpose { return false; }
        let prior = c.pos;
        let state = plan.walker.state();
        let valid = distance(prior, [state.pos[0], state.pos[2]]) < 1e-5
            && c.owned_car.as_ref().zip(self.stalls.get(plan.bay.id)).is_some_and(|(car, stall)| {
                car.parked && car.current_stall == Some(plan.bay.id)
                    && stall.pos == plan.bay.pos && stall.heading == plan.bay.heading
                    && stall.status == (StallStatus::Occupied { citizen_id: cid, vehicle_id: car.vehicle_id })
            })
            && plan.route.steps.iter().skip(plan.step).all(|s| {
                net.footways.get(s.footway as usize).is_some_and(|f| f.alive && f.routable)
            });
        let moved = if valid && let Some(mut ground) = self.parking_ground(net, plan.bay) {
            if let Some(body) = player { ground.cars.push(body); }
            for (i, car) in fleet.cars.iter().enumerate() {
                let pos = [fleet.x[i], fleet.z[i]];
                if fleet.level[i] == 0 && distance(pos, prior) <= 20. {
                    ground.cars.push(TrafficObstacle {
                        pos, yaw: fleet.yaw[i], length: car.len + fleet.spd[i].abs() * 0.5,
                        width: car.wid, level: 0,
                    });
                }
            }
            let mut step = plan.walker.step(dt, &WalkMap::default(), near, |p| ground.height(p),
                |a, b, r| ground.sweep([a[0], a[2]], [b[0], b[2]], r));
            if let Some(s) = &mut step && s.status == Status::Arrived && plan.next < plan.marks.len() {
                let from = [s.pos[0], s.pos[2]];
                if let Some((walker, count)) = ground.section(c, from, s.yaw, s.gait, &plan.marks[plan.next..]) {
                    plan.walker = walker;
                    plan.next += count;
                    s.status = Status::Turning;
                } else {
                    s.status = Status::Blocked;
                }
            }
            step
        } else { None };
        let citizen = &mut self.citizens[idx];
        let report = self.park_walk.reports.get_mut(&cid).expect("active connection has a report");
        let Some(step) = moved else {
            citizen.speed = 0.;
            report.reason = "connection_invalidated";
            self.park_walk.active.insert(cid, plan);
            return true;
        };
        citizen.pos = [step.pos[0], step.pos[2]];
        citizen.yaw = step.yaw;
        citizen.speed = step.speed;
        citizen.gait = step.gait;
        report.distance_m += distance(prior, citizen.pos);
        report.reason = if step.status == Status::Blocked { "obstructed" } else { "verified" };
        if step.status == Status::Arrived && distance(citizen.pos, plan.goal) <= 0.015 {
            report.phase = if matches!(purpose, WalkPurpose::ToCar { .. }) { "driver_door" } else { "threshold" };
            self.finish_walk_leg(net, idx, purpose);
            return true;
        }
        if plan.step + 1 < plan.route.steps.len() {
            let current = plan.route.steps[plan.step];
            let f = &net.footways[current.footway as usize];
            let (x, z, ..) = geom::at_arc(&f.pts, &f.cum, current.exit_arc);
            if distance(citizen.pos, [x,z]) <= 0.20 { plan.step += 1; }
        }
        let item = plan.route.steps[plan.step];
        let f = &net.footways[item.footway as usize];
        let (projected, _) = geom::project_arc(&f.pts, &f.cum, citizen.pos);
        let arc = projected.clamp(item.enter_arc.min(item.exit_arc), item.enter_arc.max(item.exit_arc));
        citizen.leg = CitizenLeg::Walking {
            goal: plan.goal, purpose, route: Some(plan.route.clone()), step_idx: plan.step,
            footway: item.footway, arc, dir: item.dir, kerb_wait: None, crossing_leg: None,
        };
        self.park_walk.active.insert(cid, plan);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{FootEndBuild, FootwayBuild, LaneBuild, NetworkBuild};
    use crate::stalls::{StallInput, StallKind};

    fn street() -> (Network, LifeSim) {
        street_with_loop(false)
    }

    pub(super) fn street_with_loop(round_trip: bool) -> (Network, LifeSim) {
        let (mut net, mut life, _, _) = crate::cafe::tests::town(0.);
        let mut map = WalkMap::default();
        map.pavement = Some(Arc::new(|p| p[1] >= 13.4));
        map.sidewalk = map.pavement.clone();
        map.blocked = Some(Arc::new(|_| false));
        map.elevation = Some(Arc::new(|_| 0.));
        net.walk_map = Some(Arc::new(map));
        let end = FootEndBuild { kerb_trim: 0., crossing_arc: 0., no_crossing: true, zebra_only: true };
        let start = [-65., 8.];
        let finish = [50., 8.];
        let mut build = NetworkBuild {
            footways: vec![FootwayBuild {
                points: vec![[-65., 14.], [50., 14.]], highway: "residential".into(),
                segment: "access".into(), road_side: 1, normal: [0., 1.],
                node_keys: Some(["west".into(), "east".into()]), cross_index: [None; 2],
                original_arc_start: None, ends: [end.clone(), end], tile: None,
            }],
            lanes: vec![LaneBuild {
                key: "parking".into(), segment: "parking".into(), street: "parking".into(),
                highway: "residential".into(), role: geom::LaneRole::Through,
                painted_through_mapped: false, width: 3.5, points: vec![start, finish],
                start_node: start, end_node: finish, max_speed: 10., control: ControlKind::None,
                outgoing: None, legal: None, tile: None, level: 0,
            }],
            lane_surfaces: vec![(0, vec![[0., 0.], [115., 0.]])],
            ..Default::default()
        };
        if round_trip {
            // Separate the two bays onto different directed lanes. The
            // return must go around the block, never backwards down a lane.
            let mid = [-10., 8.];
            build.lanes[0].points = vec![start, mid];
            build.lanes[0].end_node = mid;
            build.lane_surfaces[0].1[1][0] = 55.;
            let corners = [mid, finish, [50., -22.], [-65., -22.], start];
            for (i, pair) in corners.windows(2).enumerate() {
                let mut lane = build.lanes[0].clone();
                lane.key = format!("block-{i}");
                lane.segment = lane.key.clone();
                lane.start_node = pair[0];
                lane.end_node = pair[1];
                lane.points = pair.to_vec();
                build.lanes.push(lane);
                build.lane_surfaces.push(((i + 1) as u32, vec![[0., 0.], [distance(pair[0], pair[1]), 0.]]));
            }
        }
        net.add(build);
        life.citizens.truncate(1);
        life.enable_cafe_life = true;
        life.enable_vehicles = true;
        life.enable_park_walks();
        let stall = |id, x| StallInput {
            stall_id: id, pos: [x, 11.], heading: std::f64::consts::FRAC_PI_2,
            length: 6., width: 2.5, kind: StallKind::CurbParallel, street_key: "parking".into(),
        };
        assert_eq!(life.stalls.ingest_stalls(&net, &[stall(1, -51.), stall(2, 19.), stall(3, 7.)]), 3);
        let c = &mut life.citizens[0];
        let vehicle_id = RESIDENT_VEHICLE_ID_BASE + c.id;
        assert!(life.stalls.occupy(1, c.id, vehicle_id));
        c.pos = [-60., 14.];
        c.materialized = true;
        c.speed = 0.;
        c.cruise_speed = 1.2;
        c.leg = CitizenLeg::InsidePortal {
            place_id: 1, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
        };
        c.owned_car = Some(OwnedVehicle {
            vehicle_id, kind: 0, body_hint: VehicleBodyHint::Sedan, len: 4.6, wid: 1.9,
            home_stall: Some(1), current_stall: Some(1), pos: [-51., 11.],
            heading: std::f64::consts::FRAC_PI_2, speed: 0., travelled: 0.,
            lane: 0, arc: 14., braking: false, turn_side: 0, driver_door_open: 0.,
            passenger_door_open: 0., lock_flash: false, parked: true,
            stop_hold_s: 0., stop_released: false, horn_timer_s: 0.,
        });
        life.walk_searches_left = 2;
        (net, life)
    }

    #[test]
    fn a_car_owner_drives_both_ways_and_restarts_at_the_same_home_bay() {
        let fixture = || {
            let (net, mut life) = street_with_loop(true);
            life.enable_surveyed_driving(Arc::new(|_| Some(0.)), Arc::new(|_| Some(0.))).unwrap();
            let mut places = life.places.all().to_vec();
            places[1].door.pos = [-60., 14.];
            places[41].door.pos = [20., 14.];
            life.places = Arc::new(eo_data::places::PlaceIndex::from_places(places));
            commute::schedule(&mut life);
            assert!(life.preflight_resident_drive(&net, 0, 1, 2).is_ok());
            (net, life)
        };
        commute::round_trip(fixture, travel_choice::Mode::Car);
    }

    #[test]
    fn surveyed_driving_installs_independent_probes_without_reassigning_an_away_owner() {
        let (net, mut life) = street();
        life.enable_vehicles = false;
        life.citizens[0].pos = [20., 14.];
        life.citizens[0].leg = CitizenLeg::InsidePortal {
            place_id: 41, place_kind: PlaceKind::Workplace, macro_dest: None, macro_progress: 0.,
        };
        life.enable_surveyed_driving(Arc::new(|_| Some(0.)), Arc::new(|_| None)).unwrap();
        assert!(life.enable_vehicles && life.park_walk_enabled() && life.resident_drive.enabled());
        assert_eq!(life.citizens[0].pos, [20., 14.]);
        assert_eq!(life.citizens[0].owned_car.as_ref().unwrap().home_stall, Some(1));
        assert_eq!(life.stalls.claimed_stall_ids().len(), 1);
        assert_eq!(life.preflight_resident_drive(&net, 0, 1, 2).unwrap_err(), "missing_stall_surface");
        assert!(life.enable_surveyed_driving(Arc::new(|_| Some(0.)), Arc::new(|_| Some(0.))).is_err());
        assert_eq!(life.preflight_resident_drive(&net, 0, 1, 2).unwrap_err(), "missing_stall_surface");

        let (net, mut life) = street();
        life.enable_surveyed_driving(Arc::new(|_| None), Arc::new(|_| Some(0.))).unwrap();
        assert!(life.preflight_resident_drive(&net, 0, 1, 2).is_ok());
        assert!(!life.prepare_park_departure(&net, 0, 1, 41, PlaceKind::Workplace, [20., 14.]));
        assert_eq!(life.park_walk_report(life.citizens[0].id).unwrap().reason, "unsupported_driver_access");
        assert_eq!(life.stats.drive_legs_started, 0);
    }

    fn surveyed_approach() -> (Network, LifeSim) {
        let (net, mut life) = street();
        life.enable_surveyed_driving(Arc::new(|_| Some(0.)), Arc::new(|_| Some(0.))).unwrap();
        assert!(life.prepare_park_departure(&net, 0, 1, 41, PlaceKind::Workplace, [20., 14.]));
        life.start_driving_from_stall(&net, 0, 1, 41);
        assert!(matches!(life.citizens[0].leg, CitizenLeg::PullOutCar { dest_stall: Some(2), .. }));
        (net, life)
    }

    fn drive_tick(net: &Network, life: &mut LifeSim, tick: usize) {
        life.step_citizen(net, &Fleet::default(), &[], &[], None, 0, tick as f64 / 60., 1. / 60.);
    }

    #[test]
    fn surveyed_driving_holds_a_lost_lane_and_resumes_only_on_the_same_route() {
        let (mut net, mut life) = surveyed_approach();
        for tick in 0..150 { drive_tick(&net, &mut life, tick); }
        let c = &life.citizens[0];
        assert!(matches!(c.leg, CitizenLeg::Driving { .. }));
        let pos = c.pos;
        net.lanes[0].alive = false;
        drive_tick(&net, &mut life, 150);
        let c = &life.citizens[0];
        assert_eq!(c.pos, pos);
        assert_eq!(c.speed, 0.);
        assert_eq!(c.owned_car.as_ref().unwrap().speed, 0.);
        assert!(matches!(c.leg, CitizenLeg::Driving { .. }));
        assert_eq!(life.stats.drive_legs_completed, 0);
        net.lanes[0].alive = true;
        for p in &mut net.lanes[0].pts { p[0] += 1000.; }
        drive_tick(&net, &mut life, 151);
        assert_eq!(life.citizens[0].pos, pos);
        for p in &mut net.lanes[0].pts { p[0] -= 1000.; }
        drive_tick(&net, &mut life, 152);
        assert!(life.citizens[0].pos[0] > pos[0]);
    }

    #[test]
    fn surveyed_driving_cannot_finish_parking_with_a_free_or_replaced_claim() {
        let (net, mut life) = surveyed_approach();
        for tick in 0..2400 {
            drive_tick(&net, &mut life, tick);
            if matches!(life.citizens[0].leg, CitizenLeg::ParkingCar { .. }) { break; }
        }
        let c = &life.citizens[0];
        let id = c.id;
        let vehicle = c.owned_car.as_ref().unwrap().vehicle_id;
        assert!(matches!(c.leg, CitizenLeg::ParkingCar { .. }));
        let pos = c.pos;
        assert!(life.stalls.release(2, id));
        drive_tick(&net, &mut life, 2400);
        assert!(life.stalls.get(2).unwrap().is_free());
        assert!(life.stalls.reserve(2, id, vehicle + 1));
        for tick in 2401..2600 { drive_tick(&net, &mut life, tick); }
        let c = &life.citizens[0];
        assert_eq!(c.pos, pos);
        assert!(matches!(c.leg, CitizenLeg::ParkingCar { .. }));
        assert!(!c.owned_car.as_ref().unwrap().parked);
        assert_eq!(life.stats.drive_legs_completed, 0);
        assert_eq!(life.stalls.get(2).unwrap().status, StallStatus::Reserved {
            citizen_id: id, vehicle_id: vehicle + 1,
        });
        assert!(life.stalls.reserve(2, id, vehicle));
        for tick in 2600..2800 { drive_tick(&net, &mut life, tick); }
        assert_eq!(life.stats.drive_legs_completed, 1);
        assert_eq!(life.stalls.get(2).unwrap().status, StallStatus::Occupied {
            citizen_id: id, vehicle_id: vehicle,
        });
        assert!(life.citizens[0].owned_car.as_ref().unwrap().parked);
    }

    #[test]
    fn only_the_materialized_drivers_own_home_claim_can_be_recreated() {
        let (_, mut life) = street();
        let id = life.citizens[0].id;
        let c = &life.citizens[0];
        assert!(life.park_checkpoint(c));
        assert!(life.stalls.release(1, id));
        assert!(!life.park_checkpoint(&life.citizens[0]));
        life.citizens[0].materialized = false;
        assert!(life.park_checkpoint(&life.citizens[0]));
        life.citizens[0].materialized = true;
        life.enable_vehicles = false;
        assert!(life.park_checkpoint(&life.citizens[0]));
    }

    #[test]
    fn car_offer_measures_both_walks_without_claiming_or_replanning() {
        use travel_choice::Offer;
        let (net, mut life) = street();
        let id = life.citizens[0].id;
        let start = life.citizens[0].pos;
        life.enable_resident_drive();
        life.set_park_surface(Arc::new(|_| Some(0.)));
        life.park_walk.vehicle_surface = Some(Arc::new(|_| Some(0.)));
        assert!(matches!(life.car_offer(0, 41), Offer::Proposal(_)));
        assert!(life.prepare_park_departure(&net, 0, 1, 41, PlaceKind::Workplace, [20., 14.]));
        let budget = life.walk_searches_left;
        let Offer::Verified(offer) = life.car_offer(0, 41) else { panic!("missing prepared car") };
        assert_eq!(offer.drive_m, 70.);
        assert_eq!(offer.drive_s, 7.);
        let first = life.park_walk.active[&id].metres();
        assert!(first > 9. && offer.access_m > first + 1.);
        assert!(matches!(life.car_offer(0, 1), Offer::Proposal(_)));
        assert_eq!(life.walk_searches_left, budget);
        assert_eq!(life.citizens[0].pos, start);
        assert!(life.stalls.get(2).unwrap().is_free());
        life.discard_park_offer(0);
        assert!(life.park_walk_report(id).is_none());
        assert!(life.verified_destination(0).is_none());
        assert!(!life.park_walk.active.contains_key(&id));
        assert_eq!(life.stalls.claimed_stall_ids().len(), 1);
        assert_eq!(life.citizens[0].owned_car.as_ref().unwrap().current_stall, Some(1));

        life.walk_searches_left = 2;
        assert!(life.prepare_park_departure(&net, 0, 1, 41, PlaceKind::Workplace, [20., 14.]));
        life.start_park_connection(0);
        life.discard_park_offer(0);
        assert!(life.park_walk.active.contains_key(&id));
        assert_eq!(life.verified_destination(0), Some(2));
    }

    #[test]
    fn incomplete_parking_search_is_only_a_proposal_and_can_be_discarded() {
        let (net, mut life) = street();
        let id = life.citizens[0].id;
        life.set_park_surface(Arc::new(|_| Some(0.)));
        life.walk_searches_left = 1;
        assert!(!life.prepare_park_departure(&net, 0, 1, 41, PlaceKind::Workplace, [20., 14.]));
        assert!(matches!(life.car_offer(0, 41), travel_choice::Offer::Proposal(_)));
        assert!(life.pending_exit(id).is_some());
        life.discard_park_offer(0);
        assert!(life.pending_exit(id).is_none());
        assert!(!life.park_walk.pending.contains_key(&id));
        assert_eq!(life.stalls.claimed_stall_ids().len(), 1);
    }

    #[test]
    fn park_walk_survey_keeps_ownership_and_only_allocates_verified_open_bays() {
        let (net, mut life) = street();
        life.citizens[0].home_place = 1;
        let start = life.citizens[0].pos;
        let vehicle = life.citizens[0].owned_car.as_ref().unwrap().vehicle_id;
        life.set_park_surface(Arc::new(|_| Some(0.)));
        assert_eq!(life.stalls.ingest_stalls(&net, &[StallInput {
            stall_id: 4, pos: [-43., 11.], heading: std::f64::consts::FRAC_PI_2,
            length: 6., width: 2.5, kind: StallKind::CurbParallel, street_key: "parking".into(),
        }]), 1);
        let road: Surface = Arc::new(|p| (p[0] > -47. && p[1] < 13.4).then_some(0.));
        let survey = life.survey_initial_parking(&net, Arc::clone(&road), false).unwrap();
        assert_eq!(survey[0].verified, Some(4));
        assert_eq!(survey[0].assigned, 1);
        assert!(life.stalls.get(4).unwrap().is_free());
        let allocated = life.survey_initial_parking(&net, road, true).unwrap();
        assert_eq!(allocated[0].assigned, 4);
        assert_eq!(allocated[0].outcome, "allocated");
        assert_eq!(life.citizens[0].pos, start);
        let car = life.citizens[0].owned_car.as_ref().unwrap();
        assert_eq!(car.vehicle_id, vehicle);
        assert_eq!(car.current_stall, Some(4));
        assert_eq!(car.home_stall, Some(4));
        assert_eq!(car.pos, life.stalls.get(4).unwrap().pos);
        assert!(life.stalls.get(1).unwrap().is_free());
        assert_eq!(life.stalls.claimed_stall_ids().len(), 1);
        assert_eq!(life.stats.trips_started, 0);
    }

    #[test]
    fn park_walk_survey_rejects_building_inside_car_and_does_not_move_the_owner() {
        let (mut net, mut life) = street();
        life.citizens[0].home_place = 1;
        life.set_park_surface(Arc::new(|_| Some(0.)));
        Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().blocked =
            Some(Arc::new(|p| distance(p, [-51., 11.]) < 0.25));
        let survey = life.survey_initial_parking(&net, Arc::new(|_| Some(0.)), true).unwrap();
        assert_eq!(survey[0].outcome, "deferred");
        assert_eq!(survey[0].verified, None);
        assert_eq!(survey[0].assigned, 1);
        life.begin_trip_to(&net, 0, 41, PlaceKind::Workplace, [20., 14.]);
        assert_eq!(life.park_walk_report(life.citizens[0].id).unwrap().reason, "vehicle_building");
        assert_eq!(life.stats.trips_started, 0);
    }

    #[test]
    fn park_walk_requires_positive_driver_support_and_retries_the_same_trip() {
        let (net, mut life) = street();
        let id = life.citizens[0].id;
        let start = life.citizens[0].pos;
        life.begin_trip_to(&net, 0, 41, PlaceKind::Workplace, [20., 14.]);
        assert_eq!(life.citizens[0].pos, start);
        assert_eq!(life.pending_exit(id), Some((41, [20., 14.])));
        assert_eq!(life.park_walk_report(id).unwrap().reason, "unsupported_driver_access");
        assert_eq!(life.stats.trips_started, 0);
        life.set_park_surface(Arc::new(|p| (p[1] >= 13.4 || p[0] < 13.).then_some(0.)));
        life.walk_searches_left = 2;
        life.retry_exit(&net, 0, 2.);
        assert_eq!(life.park_walk_report(id).unwrap().checked, 1);
        life.walk_searches_left = 2;
        life.retry_exit(&net, 0, 2.1);
        assert_eq!(life.verified_destination(0), Some(3));
        assert_eq!(life.stats.trips_started, 1);
        assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking {
            route: Some(_), purpose: WalkPurpose::ToCar { stall_id: 1, .. }, ..
        }));
    }

    #[test]
    fn park_walk_rejects_car_shortcuts_and_an_unsupported_strip() {
        let (net, mut life) = street();
        life.set_park_surface(Arc::new(|_| Some(0.)));
        let bay = Bay::new(life.stalls.get(1).unwrap(), life.citizens[0].owned_car.as_ref().unwrap());
        let ground = life.parking_ground(&net, bay).unwrap();
        assert!(!ground.sweep(bay.stand, [-51., 14.], BODY));
        let links = ground.links().unwrap();
        assert!(links.windows(2).all(|w| ground.sweep(w[0], w[1], BODY)));
        life.set_park_surface(Arc::new(|p| (p[1] < 11.5 || p[1] > 11.8).then_some(0.)));
        assert!(life.parking_ground(&net, bay).unwrap().links().is_none());
    }

    #[test]
    fn park_walk_arrives_at_the_real_work_threshold_after_parking() {
        let (net, mut life) = street();
        life.set_park_surface(Arc::new(|_| Some(0.)));
        let c = &mut life.citizens[0];
        let car = c.owned_car.as_mut().unwrap();
        assert!(life.stalls.release(1, c.id));
        assert!(life.stalls.occupy(2, c.id, car.vehicle_id));
        let stall = life.stalls.get(2).unwrap();
        car.current_stall = Some(2);
        car.pos = stall.pos;
        c.pos = stall.driver_door_stand_point(car.wid);
        c.leg = CitizenLeg::LockCar { dest_place: 41, stall_id: 2, timer_s: 0.6 };
        let id = c.id;
        let fleet = Fleet::default();
        let mut seen_walk = false;
        for tick in 0..1_800 {
            let prior = life.citizens[0].pos;
            life.step_citizen(&net, &fleet, &[], &[], None, 0, tick as f64 / 60., 1. / 60.);
            let c = &life.citizens[0];
            assert!(distance(prior, c.pos) <= 1.2 / 60. + 1e-6);
            if matches!(c.leg, CitizenLeg::EnterBuilding { place_id: 41, .. }) {
                assert!(seen_walk && distance(c.pos, [20., 14.]) <= 0.015);
                assert_eq!(life.park_walk_report(id).unwrap().phase, "threshold");
                return;
            }
            seen_walk |= matches!(c.leg, CitizenLeg::Walking { route: Some(_), .. });
        }
        panic!("did not reach threshold: {:?}", life.park_walk_report(id));
    }
}
