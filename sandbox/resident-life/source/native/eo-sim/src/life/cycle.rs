//! A reserved bicycle commute on a positively surveyed, dedicated bikeway.
//! The ordinary schedule initiates the trip. The bicycle is never an owned
//! car, a parking stall claim or a player vehicle.
use super::{Citizen, CitizenId, CitizenLeg, LifeSim, PedObstacle, PlaceId, WalkPurpose, travel_choice};
use super::goal_walk::{GoalPlan, GoalWalker, Status};
use crate::{
    bikes::BICYCLE_PROFILE as BIKE,
    geom::{self, LaneRole, P2},
    grid::Grid,
    network::{LaneId, Network},
    output::{AgentBuffer, AgentInstance, FLAG_PARKED, FLAG_SURFACE_Y, HeldPropKind,
        ID_NONE, STALL_NONE, VehicleBodyHint, VehicleRichState, level_flags},
    rng::Mulberry32,
    vehicles::{Fleet, StepCtx, TrafficObstacle},
};
use std::{collections::VecDeque, sync::Arc};

mod survey;

const STAND: f64 = 0.90;
const MOUNT_SECONDS: f64 = 1.20;
const FINISH: f64 = 0.015;
const WAIT_LIMIT: f64 = 12.;

/// One uninterrupted protected path between two stations. Heights must come
/// from the same physical surface used to build this district.
#[derive(Clone)]
pub struct Path {
    pub lane: LaneId,
    pub start: f64,
    pub goal: f64,
    pub side: f64,
    pub surface: Arc<dyn Fn(P2) -> Option<f64> + Send + Sync>,
}

#[derive(Default)]
pub(super) struct Cycle {
    trip: Option<Trip>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Home, Approach, Mount, Ride, Dismount, Walk, Work,
}

impl Phase {
    fn name(self) -> &'static str {
        match self {
            Self::Home => "parked_home",
            Self::Approach => "approach",
            Self::Mount => "mount",
            Self::Ride => "ride",
            Self::Dismount => "dismount",
            Self::Walk => "walk",
            Self::Work => "parked_work",
        }
    }
}

struct Trip {
    owner: CitizenId,
    /// Surveyed trips must retain both station links after district changes.
    surveyed: bool,
    home: u32,
    target: u32,
    next: VecDeque<Leg>,
    completed: usize,
    path: Path,
    stands: [P2; 2],
    phase: Phase,
    elapsed: f64,
    walker: Option<GoalWalker>,
    fleet: Fleet,
    grid: Grid,
    rng: Mulberry32,
    blocked: Option<&'static str>,
    wait_s: f64,
    timed_out: bool,
    returning_to_stand: bool,
    standing_yaw: f64,
}

struct Leg {
    from: u32,
    to: u32,
    path: Path,
    stands: [P2; 2],
}

/// Progress runs from the ground to the saddle, also when the rider is
/// stepping off in reverse. The held phase is distinct from travelling.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Transfer {
    pub progress: f64,
    pub side: f64,
    pub standing_yaw: f64,
    pub standing_feet: [f64; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Report {
    pub owner: CitizenId,
    pub bike: u32,
    pub phase: &'static str,
    pub progress: f64,
    pub riding: bool,
    pub blocked: Option<&'static str>,
    pub stands: [P2; 2],
    pub position: [f64; 3],
    pub arc: f64,
    pub speed: f64,
    pub yaw: f64,
    pub metres: f64,
    pub completed: usize,
    pub target: u32,
    pub active: bool,
    pub parked: bool,
    pub transfer: Option<Transfer>,
    pub wait_s: f64,
    pub timed_out: bool,
}

fn distance(a: P2, b: P2) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn offset(p: P2, yaw: f64, along: f64, side: f64) -> P2 {
    let (s, c) = yaw.sin_cos();
    [p[0] + along * s + side * c, p[1] + along * c - side * s]
}

fn supported(path: &Path, p: P2, y: f64) -> bool {
    (path.surface)(p).is_some_and(|v| (v - y).abs() <= 0.015)
}

fn vehicle_clear(traffic: &Fleet, player: Option<TrafficObstacle>, a: P2, b: P2, r: f64) -> bool {
    let clear = |body: TrafficObstacle| {
        body.level != 0 || geom::disc_sweep_hit(a, b, r,
            (body.pos[0], body.pos[1], body.yaw, body.length, body.width), false).is_none()
    };
    player.is_none_or(clear) && traffic.cars.iter().enumerate().all(|(i, v)| {
        clear(TrafficObstacle {
            pos:[traffic.x[i],traffic.z[i]], yaw:traffic.yaw[i],
            level:traffic.level[i], width:v.wid, length:v.len,
        })
    })
}

fn fits(net: &Network, path: &Path, p: P2, yaw: f64, y: f64) -> bool {
    let half = BIKE.width_m * 0.5;
    [-BIKE.length_m * 0.5, 0., BIKE.length_m * 0.5].into_iter().all(|along| {
        [-half, 0., half].into_iter().all(|side| {
            let q = offset(p, yaw, along, side);
            supported(path, q, y) && !net.occluded_2d(p, q)
        })
    })
}

fn check_path(net: &Network, path: &Path) -> Option<[P2; 2]> {
    let lane = net.lanes.get(path.lane as usize)?;
    let map = net.walk_map.as_deref()?;
    if !lane.alive || lane.role != LaneRole::BikeOnly
        || !lane.allows_vehicle(BIKE.kind, BIKE.length_m, BIKE.width_m)
        || lane.width < BIKE.width_m || lane.level != 0
        || !matches!(lane.control, crate::network::ControlKind::None)
        || !matches!(path.side, -1.0 | 1.0)
        || !(path.start >= BIKE.length_m && path.goal > path.start + 8.
            && path.goal <= lane.length - 8. && path.goal - path.start <= 500.)
    {
        return None;
    }
    let n = ((path.goal - path.start) / 0.10).ceil() as usize;
    let mut stands = [[0.; 2]; 2];
    for i in 0..=n {
        let arc = path.start + (path.goal - path.start) * i as f64 / n as f64;
        let (x, z, yaw) = lane.vehicle_pose(arc, BIKE.length_m);
        let y = lane.surface_at(arc)?;
        if !fits(net, path, [x, z], yaw, y) { return None; }
        if i == 0 || i == n {
            let stand = offset([x, z], yaw, 0., STAND * path.side);
            if !map.street_support(stand) || !map.clear(stand, stand)
                || !map.sidewalk.as_ref()?(stand)
                || !(0..=12).all(|k| supported(path,
                    offset([x,z], yaw, 0., STAND * path.side * k as f64 / 12.), y))
            {
                return None;
            }
            stands[usize::from(i == n)] = stand;
        }
    }
    Some(stands)
}

impl LifeSim {
    pub(crate) fn cycle_checkpoint(&self, c: &Citizen) -> bool {
        let Some(trip) = self.cycle.trip.as_ref().filter(|t| t.owner == c.id) else {
            return true;
        };
        let bike = &trip.fleet.cars[0];
        if trip.active() || !bike.parked || bike.speed != 0. || trip.home != c.home_place {
            return false;
        }
        if trip.phase == Phase::Home && trip.completed == 0 {
            return (bike.arc - trip.path.start).abs() <= FINISH;
        }
        trip.phase == Phase::Work && matches!(trip.completed, 2 | 3)
            && trip.target == trip.home && (bike.arc - trip.path.goal).abs() <= FINISH
            && self.transport_home(c)
    }

    /// Reserve once, before the first scheduled departure. Reject unsupported
    /// grades, a second owner, and routes with no ordinary home-to-work block.
    pub fn reserve_cycle(&mut self, net: &Network, owner: CitizenId, path: Path) -> bool {
        if self.cycle.trip.is_some() { return false; }
        let Some(c) = self.citizens.iter().find(|c| c.id == owner) else { return false };
        if c.profile.age_group != super::AgeGroup::Adult || c.owned_car.is_some()
            || !c.schedule.windows(2).any(|pair| pair[0].place_id == c.home_place
                && pair[1].place_id == c.work_place && pair[1].place_kind == eo_data::places::PlaceKind::Workplace)
        {
            return false;
        }
        let Some(stands) = check_path(net, &path) else { return false };
        let mut fleet = Fleet::default();
        fleet.next_id = 0x6800_0000 | (owner & 0x00ff_ffff);
        if fleet.spawn_kind(net, path.lane, path.start, 0., BIKE.kind, self.seed).is_none() {
            return false;
        }
        fleet.cars[0].parked = true;
        self.cycle.trip = Some(Trip {
            owner, surveyed: false, home: c.home_place, target: c.work_place, path, stands, phase: Phase::Home, elapsed: 0.,
            completed: 0, next: VecDeque::new(),
            walker: None, fleet, grid: Grid::new(8.), rng: Mulberry32::new(self.seed),
            blocked: None, wait_s: 0., timed_out: false,
            returning_to_stand: false, standing_yaw: 0.,
        });
        true
    }

    /// Add the two later scheduled legs of a one-bike day. The bike must
    /// remain where it parked through lunch, and through the market visit.
    pub fn reserve_cycle_day(&mut self, net: &Network, owner: CitizenId, path: Path,
        market_arc: f64, home_arc: f64) -> bool {
        let Some(c) = self.citizens.iter().find(|c| c.id == owner) else { return false };
        let Some((i,s)) = c.schedule.windows(2).enumerate().find(|(_,w)| w[0].place_id == c.work_place
            && w[0].place_kind == eo_data::places::PlaceKind::Workplace
            && w[1].place_kind == eo_data::places::PlaceKind::Supermarket
            && w.iter().all(|b| !b.is_cashier_shift && !b.is_dog_walk)) else { return false };
        let (work, market, home) = (s[0].place_id, s[1].place_id, c.home_place);
        let direct = c.schedule.get(i+2).is_some_and(|b| b.place_id == home
            && b.place_kind == eo_data::places::PlaceKind::Home && !b.is_cashier_shift && !b.is_dog_walk);
        let to_market = Path { start: path.goal, goal: market_arc, ..path.clone() };
        let Some(market_stands) = check_path(net, &to_market) else { return false };
        let Some(first) = check_path(net, &path) else { return false };
        if distance(first[1], market_stands[0]) > 1e-6 { return false; }
        let back = if direct {
            let to_home = Path { start: market_arc, goal: home_arc, ..path.clone() };
            let Some(stands) = check_path(net, &to_home) else { return false };
            if distance(market_stands[1], stands[0]) > 1e-6 || distance(first[0], stands[1]) > 1e-6 {
                return false;
            }
            Some(Leg { from:market, to:home, path:to_home, stands })
        } else { None };
        if !self.reserve_cycle(net, owner, path) { return false; }
        let trip = self.cycle.trip.as_mut().unwrap();
        trip.next.push_back(Leg { from: work, to: market, path: to_market, stands: market_stands });
        trip.next.extend(back);
        true
    }

    pub fn cycle_report(&self) -> Option<Report> {
        self.cycle.trip.as_ref().map(Trip::report)
    }

    /// Outbound and inbound walking, mounting, riding and dismounting form
    /// a single claim on a materialized body, including a temporary hold.
    pub fn cycle_busy(&self, cid: CitizenId) -> bool {
        self.cycle.trip.as_ref().is_some_and(|t| t.owner == cid && t.active())
    }

    /// A verified bike trip has its own two short walking links. It does not
    /// need an unrelated, end-to-end pedestrian route between the buildings.
    /// The caller has already validated the exit and placed the feet there.
    pub(super) fn try_cycle_departure(
        &mut self, net: &Network, idx: usize, dest: u32, door: eo_data::places::DoorAnchor,
    ) -> bool {
        let c = &self.citizens[idx];
        let cid = c.id;
        if !self.cycle.trip.as_ref().is_some_and(|t| t.surveyed && t.owner == cid && !t.active())
            || self.rain_intensity > 0.15 && (!self.enable_behavior || self.behavior.carries_umbrella(cid))
        {
            return false;
        }
        let yaw = c.yaw;
        self.citizens[idx].yaw = door.normal[0].atan2(door.normal[1]);
        if !self.begin_cycle(net, idx, dest) {
            self.citizens[idx].yaw = yaw;
            return false;
        }
        self.stats.trips_started += 1;
        self.emerging.insert(cid, door);
        true
    }

    /// Inspect the same scheduled leg at the same parked bicycle for both
    /// comparison and dispatch. Never consume the next leg during inspection.
    fn cycle_candidate(&self, net: &Network, idx: usize, dest: PlaceId)
        -> Result<(&Path, [P2; 2]), &'static str>
    {
        let trip = self.cycle.trip.as_ref().ok_or("no_reserved_bicycle")?;
        let c = self.citizens.get(idx).ok_or("missing_owner")?;
        if c.id != trip.owner || !c.materialized || trip.active() || c.active_block == 0
            || !c.schedule.get(c.active_block).is_some_and(|b| b.place_id == dest
                && !b.is_cashier_shift && !b.is_dog_walk)
        {
            return Err("no_scheduled_bicycle_leg");
        }
        let origin = c.schedule[c.active_block - 1].place_id;
        let (path,stands) = if trip.phase == Phase::Work {
            let next = trip.next.front().ok_or("no_scheduled_bicycle_leg")?;
            if next.from != origin || next.to != dest { return Err("no_scheduled_bicycle_leg"); }
            (&next.path,next.stands)
        } else if dest != trip.target || trip.phase != Phase::Home || origin != c.home_place {
            return Err("no_scheduled_bicycle_leg");
        } else {
            (&trip.path,trip.stands)
        };
        if self.carrying_groceries(c) || self.carrying_carton(c)
            || self.household(c.id).is_some_and(|h| h.carrying)
            || self.cart_progress(c).is_some()
            || !matches!(c.held_prop, HeldPropKind::None | HeldPropKind::Briefcase)
        {
            return Err("no_secure_cargo");
        }
        let bike = &trip.fleet.cars[0];
        if (bike.arc - path.start).abs() > FINISH || !bike.parked
            || distance(c.pos,stands[0]) > 15.
            || !net.lanes.get(path.lane as usize).is_some_and(|l| l.alive
                && l.role == LaneRole::BikeOnly && bike.lane == path.lane)
        {
            return Err("wrong_station");
        }
        Ok((path, stands))
    }

    /// A reservation certifies the lane at installation. Recheck the live
    /// stations and the two short access walks without another route search.
    pub(super) fn bicycle_offer(&self, net: &Network, idx: usize, dest: PlaceId)
        -> travel_choice::Offer<travel_choice::Bicycle>
    {
        use travel_choice::Offer;
        let (path, stands) = match self.cycle_candidate(net, idx, dest) {
            Ok(leg) => leg,
            Err(reason) => return Offer::Rejected(reason),
        };
        let c = &self.citizens[idx];
        let trip = self.cycle.trip.as_ref().unwrap();
        if self.rain_intensity > 0.15 && (!self.enable_behavior || self.behavior.umbrella_preference(c.id)) {
            return Offer::Rejected("umbrella_required");
        }
        let origin = c.schedule[c.active_block - 1].place_id;
        if !matches!(c.leg, CitizenLeg::InsidePortal { place_id, macro_dest: None, .. } if place_id == origin) {
            return Offer::Rejected("wrong_origin");
        }
        let Some(map) = net.walk_map.as_deref() else { return Offer::Rejected("missing_map") };
        let threshold = |place: PlaceId| {
            let door = self.places.get(place)?.door;
            map.exterior_threshold(door.pos, door.normal)
        };
        let Some(to) = threshold(dest) else {
            return Offer::Rejected("unsupported_threshold");
        };
        let Some(start) = self.travel_street_start(net, origin, c.pos) else {
            return Offer::Rejected("unsupported_origin");
        };
        let lane = &net.lanes[path.lane as usize];
        for (i, (door, arc)) in [(start, path.start), (to, path.goal)].into_iter().enumerate() {
            let stand = stands[i];
            let (x, z, yaw) = lane.vehicle_pose(arc, BIKE.length_m);
            let bike = [x, z];
            let Some(y) = lane.surface_at(arc) else { return Offer::Rejected("missing_lane_height") };
            if distance(stand, offset(bike, yaw, 0., STAND * path.side)) > FINISH
                || (i == 0 && distance(bike, [trip.fleet.x[0], trip.fleet.z[0]]) > FINISH)
                || !fits(net, path, bike, yaw, y)
                || !survey::clear_station(self, c.id, bike, yaw, stand)
                || !(0..=12).all(|k| supported(path, offset(bike, yaw, 0., STAND * path.side * k as f64 / 12.), y))
            {
                return Offer::Rejected("unsupported_station");
            }
            if !survey::station(net, map, door, stand) {
                return Offer::Rejected("unsupported_station_link");
            }
            let steps = ((distance(door, stand) / 0.05).ceil() as usize).max(1);
            if !(0..=steps).all(|k| {
                let point = std::array::from_fn(|j| door[j] + (stand[j] - door[j]) * k as f64 / steps as f64);
                (path.surface)(point).is_some_and(f64::is_finite)
            }) {
                return Offer::Rejected("unsupported_station_surface");
            }
        }
        if Trip::walker_from(path, net, c, start, stands[0]).is_none() {
            return Offer::Rejected("unsupported_approach");
        }
        Offer::Verified(travel_choice::Bicycle {
            ride_m: path.goal - path.start,
            access_m: distance(start, stands[0]) + distance(to, stands[1]),
        })
    }

    pub(super) fn begin_cycle(&mut self, net: &Network, idx: usize, dest: u32) -> bool {
        let stands = match self.cycle_candidate(net, idx, dest) {
            Ok((_, stands)) => stands,
            Err(reason) => {
                if matches!(reason, "wrong_station" | "no_secure_cargo") {
                    self.cycle.trip.as_mut().unwrap().blocked = Some(reason);
                }
                return false;
            }
        };
        let c = &self.citizens[idx];
        let trip = self.cycle.trip.as_mut().unwrap();
        let origin = c.schedule[c.active_block - 1].place_id;
        let stand = stands[0];
        if trip.surveyed && !net.walk_map.as_deref().is_some_and(|map| {
            matches!(c.leg, CitizenLeg::InsidePortal { place_id, macro_dest: None, .. } if place_id == origin)
                && self.places.get(dest)
                    .and_then(|p| map.exterior_threshold(p.door.pos, p.door.normal))
                    .is_some_and(|end| survey::station(net, map, end, stands[1]))
                && survey::station(net, map, c.pos, stand)
        }) {
            trip.blocked = Some("unsupported_station_link");
            return false;
        }
        let Some(walk) = trip.walker_to(net, c, stand) else {
            trip.blocked = Some("unsupported_approach");
            return false;
        };
        if trip.phase == Phase::Work {
            let next = trip.next.pop_front().unwrap();
            trip.path = next.path;
            trip.target = next.to;
            trip.stands = next.stands;
        }
        trip.walker = Some(walk);
        trip.phase = Phase::Approach;
        trip.blocked = None;
        trip.wait_s = 0.;
        trip.timed_out = false;
        trip.returning_to_stand = false;
        self.citizens[idx].held_prop = HeldPropKind::None;
        self.install_walk_leg(idx, stand, WalkPurpose::ToPlace(dest), None);
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_cycle(
        &mut self, net: &Network, traffic: &Fleet, idx: usize, purpose: WalkPurpose,
        near: &[PedObstacle], player: Option<TrafficObstacle>, time: f64, dt: f64,
    ) -> bool {
        let Some(trip) = self.cycle.trip.as_mut() else { return false };
        let c = &mut self.citizens[idx];
        if trip.owner != c.id || !matches!(purpose, WalkPurpose::ToPlace(id) if id == trip.target)
            || matches!(trip.phase, Phase::Home | Phase::Work)
        {
            return false;
        }
        // step_citizen takes the current leg out before dispatch. Preserve
        // the active trip on every tick, including waits and mount phases.
        let target = self.places.get(trip.target).map_or(trip.stands[1], |p| p.door.pos);
        let goal = if trip.phase == Phase::Walk {
            target
        } else {
            trip.stands[0]
        };
        c.leg = CitizenLeg::Walking {
            goal, purpose, route: None, step_idx: 0, footway: crate::network::NONE,
            arc: 0., dir: 1, kerb_wait: None, crossing_leg: None,
        };
        if trip.blocked.is_some() {
            trip.wait_s += dt;
            if trip.wait_s >= WAIT_LIMIT {
                trip.timed_out = true;
                match trip.phase {
                    Phase::Approach => {
                        trip.abandon_approach();
                        self.start_walk_leg(net, idx, target, purpose);
                        return true;
                    }
                    Phase::Mount => trip.returning_to_stand = true,
                    Phase::Walk => {
                        // Rebuild only from the rider's current verified feet.
                        if let Some(walk) = trip.walker_to(net, c, goal) {
                            trip.walker = Some(walk);
                        }
                        trip.wait_s = 0.;
                    }
                    _ => {}
                }
            }
        } else {
            trip.wait_s = 0.;
        }
        let Some(map) = net.walk_map.as_deref() else {
            trip.blocked = Some("missing_walk_map");
            c.speed = 0.;
            return true;
        };
        trip.blocked = None;
        match trip.phase {
            Phase::Approach | Phase::Walk => {
                let path = &trip.path;
                let Some(step) = trip.walker.as_mut().and_then(|walker| walker.step(
                    dt, map, near, |p| (path.surface)(p), |a,b,r| {
                        let a = [a[0], a[2]];
                        let b = [b[0], b[2]];
                        map.clear(a,b) && !net.occluded_2d(a,b) && vehicle_clear(traffic, player, a,b,r)
                    }
                )) else {
                    trip.blocked = Some("lost_walk_support");
                    c.speed = 0.;
                    return true;
                };
                c.pos = [step.pos[0], step.pos[2]];
                c.y = step.pos[1];
                c.speed = step.speed;
                c.yaw = step.yaw;
                c.gait = step.gait;
                if step.status == Status::Blocked { trip.blocked = Some("blocked_walk"); }
                if step.status == Status::Arrived {
                    trip.walker = None;
                    if trip.phase == Phase::Approach {
                        trip.phase = Phase::Mount;
                        trip.standing_yaw = c.yaw;
                    } else {
                        trip.phase = Phase::Work;
                        trip.completed += 1;
                        self.finish_walk_leg(net, idx, purpose);
                    }
                }
            }
            Phase::Mount | Phase::Dismount => {
                let mounting = trip.phase == Phase::Mount;
                let bike = [trip.fleet.x[0], trip.fleet.z[0]];
                let stand = trip.stands[usize::from(!mounting)];
                let (start,end) = if mounting { (stand,bike) } else { (bike,stand) };
                let t = if trip.returning_to_stand {
                    ((trip.elapsed - dt) / MOUNT_SECONDS).max(0.)
                } else {
                    ((trip.elapsed + dt) / MOUNT_SECONDS).min(1.)
                };
                let blend = t*t*(3. - 2.*t);
                let pos = [start[0] + (end[0]-start[0])*blend, start[1] + (end[1]-start[1])*blend];
                if !supported(&trip.path, pos, trip.fleet.surface_y[0])
                    || !map.clear(c.pos, pos) || net.occluded_2d(c.pos, pos)
                    || !vehicle_clear(traffic, player, c.pos, pos, 0.36)
                    || near.iter().any(|p| p.id != c.walker_id
                        && geom::dist_to_polyline(&[c.pos,pos], p.pos[0], p.pos[1]) < p.radius + 0.36)
                {
                    c.speed = 0.;
                    trip.blocked = Some("blocked_mount");
                    return true;
                }
                c.speed = distance(pos, c.pos) / dt;
                c.pos = pos;
                c.y = trip.fleet.surface_y[0];
                let turn = geom::wrap_pi(trip.fleet.yaw[0] - c.yaw);
                c.yaw += turn.clamp(-2.5*dt, 2.5*dt);
                trip.elapsed = t * MOUNT_SECONDS;
                if trip.returning_to_stand && t <= 0. {
                    trip.abandon_approach();
                    self.start_walk_leg(net, idx, target, purpose);
                    return true;
                }
                if t >= 1. {
                    c.speed = 0.;
                    if mounting {
                        trip.elapsed = 0.;
                        trip.phase = Phase::Ride;
                        trip.fleet.cars[0].parked = false;
                    } else {
                        let Some(door) = self.places.get(trip.target).map(|p| p.door) else {
                            trip.blocked = Some("missing_work_door");
                            return true;
                        };
                        let Some(goal) = map.exterior_threshold(door.pos, door.normal) else {
                            trip.blocked = Some("missing_work_threshold");
                            return true;
                        };
                        let Some(walker) = trip.walker_to(net, c, goal) else {
                            trip.blocked = Some("unsupported_work_walk");
                            return true;
                        };
                        trip.walker = Some(walker);
                        trip.elapsed = 0.;
                        trip.phase = Phase::Walk;
                        self.install_walk_leg(idx, goal, purpose, None);
                    }
                }
            }
            Phase::Ride => {
                trip.ride(net, traffic, c, near, player, time, dt);
            }
            Phase::Home | Phase::Work => unreachable!(),
        }
        true
    }

    pub(super) fn emit_cycle(&self, c: &Citizen, out: &mut AgentBuffer, origin: P2) -> bool {
        let Some(trip) = self.cycle.trip.as_ref().filter(|t| t.owner == c.id) else { return false };
        let report = trip.report();
        if report.riding || report.transfer.is_some() {
            out.cycle = Some((out.step, out.time, report));
        }
        let parked = !report.riding;
        out.vehicles.push(AgentInstance {
            pos: [(report.position[0]-origin[0]) as f32, report.position[1] as f32,
                (report.position[2]-origin[1]) as f32],
            heading: report.yaw as f32, speed: report.speed as f32,
            anim: report.metres as f32, kind: BIKE.kind, id: report.bike,
            flags: FLAG_SURFACE_Y | level_flags(trip.fleet.level[0]) | if parked { FLAG_PARKED } else { 0 },
        });
        out.vehicle_rich.push(VehicleRichState {
            vehicle_id: report.bike, owner_citizen_id: c.id,
            seated_driver_citizen_id: if parked { ID_NONE } else { c.id },
            driver_avatar_override: c.avatar_override, body_hint: VehicleBodyHint::Sedan,
            driver_door_open: 0., passenger_door_open: 0., lock_flash: false,
            parked, stall_id: STALL_NONE, driver_anger: 0., audio_events: 0,
        });
        report.riding
    }
}

impl Trip {
    fn abandon_approach(&mut self) {
        self.phase = if self.completed == 0 { Phase::Home } else { Phase::Work };
        self.elapsed = 0.;
        self.walker = None;
        self.next.clear();
        self.blocked = Some("approach_timeout");
        self.returning_to_stand = false;
    }

    fn active(&self) -> bool {
        !matches!(self.phase, Phase::Home | Phase::Work)
    }

    fn report(&self) -> Report {
        let car = &self.fleet.cars[0];
        Report {
            owner: self.owner, bike: car.id, phase: match (self.phase, self.completed) {
                (Phase::Work, 2 | 3) if self.target == self.home && self.blocked != Some("approach_timeout") => "parked_home",
                (Phase::Work, 2) => "parked_market",
                _ => self.phase.name(),
            }, progress: self.elapsed / MOUNT_SECONDS,
            riding: self.phase == Phase::Ride, blocked: self.blocked, stands: self.stands,
            position: [self.fleet.x[0], self.fleet.surface_y[0], self.fleet.z[0]],
            arc: car.arc, speed: car.speed, yaw: self.fleet.yaw[0], metres: car.travelled,
            completed: self.completed, target: self.target,
            active: self.active(), parked: car.parked, wait_s: self.wait_s,
            timed_out: self.timed_out,
            transfer: match self.phase {
                Phase::Mount | Phase::Dismount => {
                    let mounting = self.phase == Phase::Mount;
                    let [x,z] = self.stands[usize::from(!mounting)];
                    Some(Transfer {
                        progress: if mounting { self.elapsed / MOUNT_SECONDS }
                            else { 1. - self.elapsed / MOUNT_SECONDS },
                        side: self.path.side, standing_yaw: self.standing_yaw,
                        standing_feet: [x, self.fleet.surface_y[0], z],
                    })
                }
                _ => None,
            },
        }
    }

    fn walker_to(&self, net: &Network, c: &Citizen, goal: P2) -> Option<GoalWalker> {
        Self::walker_from(&self.path, net, c, c.pos, goal)
    }

    fn walker_from(path: &Path, net: &Network, c: &Citizen, start: P2, goal: P2) -> Option<GoalWalker> {
        let map = net.walk_map.as_deref()?;
        let plan = GoalPlan {
            id: c.walker_id, start, yaw: c.yaw, cruise: c.cruise_speed,
            goals: &[goal], face: None,
        };
        GoalWalker::new(plan, map, |p| (path.surface)(p), |a,b,_| {
            let a = [a[0], a[2]];
            let b = [b[0], b[2]];
            map.clear(a,b) && !net.occluded_2d(a,b)
        })?.align_departure().join(0., c.gait)
    }

    fn ride(&mut self, net: &Network, traffic: &Fleet, c: &mut Citizen,
        near: &[PedObstacle], player: Option<TrafficObstacle>, time: f64, dt: f64,
    ) {
        let f = &mut self.fleet;
        let car = &mut f.cars[0];
        let Some(lane) = net.lanes.get(self.path.lane as usize)
            .filter(|l| l.alive && l.role == LaneRole::BikeOnly && car.lane == self.path.lane)
        else {
            car.speed = 0.;
            c.speed = 0.;
            self.blocked = Some("missing_bikeway");
            return;
        };
        let probe = (car.arc + (car.speed + BIKE.accel_mps2 * dt) * dt).min(self.path.goal);
        let (x,z,yaw) = lane.vehicle_pose(probe, BIKE.length_m);
        if !lane.surface_at(probe).is_some_and(|y| fits(net, &self.path, [x,z], yaw, y)) {
            car.speed = 0.;
            c.speed = 0.;
            self.blocked = Some("lost_bike_support");
            return;
        }
        let prior = car.clone();
        let remaining = (self.path.goal - car.arc).max(0.);
        // A station is a speed constraint, not a relocation. The Fleet
        // integrates all motion with its bicycle acceleration and braking.
        car.max_speed = BIKE.cruise_mps.min((2. * 2.5 * remaining).sqrt()).min(remaining / dt);
        if remaining <= 0.005 { car.max_speed = 0.; }
        f.sense(net, &[], &[], &self.grid, &[]);
        for p in near.iter().filter(|p| p.id != c.walker_id) {
            f.sense_person(net, TrafficObstacle {
                pos: p.pos, yaw: 0., width: p.radius * 2., length: p.radius * 2., level: 0,
            });
        }
        for (i, other) in traffic.cars.iter().enumerate() {
            f.sense_obstacle(net, TrafficObstacle {
                pos: [traffic.x[i], traffic.z[i]], yaw: traffic.yaw[i],
                length: other.len, width: other.wid, level: traffic.level[i],
            });
        }
        if let Some(body) = player { f.sense_obstacle(net, body); }
        let ctx = StepCtx {
            net, time, seed_int: self.owner, homing_focus: None,
            visible: &|_,_| true, landing_clear: &|_| false,
        };
        f.act(&ctx, dt, &mut self.rng, 0);
        let car = &mut f.cars[0];
        if !fits(net, &self.path, [f.x[0],f.z[0]], f.yaw[0], f.surface_y[0])
            || car.lane != self.path.lane || car.arc > self.path.goal + FINISH
        {
            *car = prior;
            car.speed = 0.;
            f.write_pose(net, 0);
            c.speed = 0.;
            self.blocked = Some("unsupported_bike_pose");
            return;
        }
        c.pos = [f.x[0], f.z[0]];
        c.y = f.surface_y[0];
        c.yaw = f.yaw[0];
        c.speed = car.speed;
        if car.speed == 0. && (self.path.goal - car.arc).abs() <= FINISH {
            car.parked = true;
            self.standing_yaw = c.yaw;
            self.phase = Phase::Dismount;
        } else if car.speed == 0. {
            self.blocked = Some("waiting_for_clearance");
            if self.timed_out && (car.arc - self.path.start).abs() <= FINISH {
                // Only a surveyed stand permits a timed-out dismount.
                // Elsewhere stay on the last supported spot and wait.
                car.parked = true;
                self.phase = Phase::Mount;
                self.elapsed = MOUNT_SECONDS;
                self.returning_to_stand = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::navigation::WalkMap;
    use crate::network::{ControlKind, LaneBuild, NetworkBuild};
    use super::super::{AgeGroup, ScheduleBlock};
    use eo_data::places::PlaceKind;

    fn block() -> (Network, LifeSim, Path) {
        let (town, mut life, _, _) = crate::cafe::tests::town(0.);
        let mut net = Network::new(town.timing);
        let mut map = WalkMap::default();
        map.sidewalk = Some(Arc::new(|[_,z]| (0. ..=4.).contains(&z)));
        map.pavement = map.sidewalk.clone();
        map.blocked = Some(Arc::new(|_| false));
        map.elevation = Some(Arc::new(|_| 0.));
        net.walk_map = Some(Arc::new(map));
        let a = [0., 4.5];
        let b = [60., 4.5];
        net.add(NetworkBuild {
            lanes: vec![LaneBuild {
                key: "cycle".into(), segment: "cycle".into(), street: "cycle".into(),
                highway: "cycleway".into(), role: LaneRole::BikeOnly,
                painted_through_mapped: false, width: 1.5, points: vec![a,b],
                start_node: a, end_node: b, max_speed: BIKE.cruise_mps,
                control: ControlKind::None, outgoing: Some(vec![]), legal: Some(vec![]),
                tile: None, level: 0,
            }],
            lane_surfaces: vec![(0, vec![[0.,0.],[60.,0.]])],
            ..Default::default()
        });
        let c = &mut life.citizens[0];
        c.profile.age_group = AgeGroup::Adult;
        c.home_place = 11;
        c.work_place = 12;
        c.owned_car = None;
        c.schedule = vec![
            ScheduleBlock { start_hour: 0., place_id: 11, place_kind: PlaceKind::Home,
                is_dog_walk: false, is_cashier_shift: false },
            ScheduleBlock { start_hour: 8., place_id: 12, place_kind: PlaceKind::Workplace,
                is_dog_walk: false, is_cashier_shift: false },
        ];
        (net, life, Path { lane: 0, start: 10., goal: 50., side: 1.,
            surface: Arc::new(|[x,z]| ((0. ..=60.).contains(&x) && (0. ..=5.25).contains(&z)).then_some(0.)) })
    }

    #[test]
    fn station_rejects_a_hole_under_the_chassis_and_the_wrong_mount_side() {
        let (net, _, mut path) = block();
        assert!(check_path(&net, &path).is_some());
        path.side = -1.;
        assert!(check_path(&net, &path).is_none());
        path.side = 1.;
        path.surface = Arc::new(|[x,z]| (!(29. ..=31.).contains(&x) || z < 4.6).then_some(0.));
        assert!(check_path(&net, &path).is_none());
    }

    #[test]
    fn later_dinner_leaves_the_market_bike_parked_and_the_schedule_unchanged() {
        let (net, mut life, mut path) = block();
        let c = &mut life.citizens[0];
        let id = c.id;
        c.schedule.extend([
            ScheduleBlock { start_hour: 17., place_id: 13, place_kind: PlaceKind::Supermarket,
                is_cashier_shift: false, is_dog_walk: false },
            ScheduleBlock { start_hour: 19., place_id: 14, place_kind: PlaceKind::Restaurant,
                is_cashier_shift: false, is_dog_walk: false },
            ScheduleBlock { start_hour: 21., place_id: 11, place_kind: PlaceKind::Home,
                is_cashier_shift: false, is_dog_walk: false },
        ]);
        let frozen = c.schedule.clone();
        path.goal = 25.;
        assert!(life.reserve_cycle_day(&net, id, path, 50., 55.));
        assert!(!life.cycle_busy(id));
        let trip = life.cycle.trip.as_ref().unwrap();
        assert_eq!(trip.next.len(), 1);
        assert_eq!(trip.next[0].to, 13);
        assert_eq!(life.citizens[0].schedule, frozen);
    }

    #[test]
    fn a_blocked_approach_times_out_at_the_last_supported_feet() {
        let (net, mut life, path) = block();
        let id = life.citizens[0].id;
        assert!(life.reserve_cycle(&net, id, path));
        let c = &mut life.citizens[0];
        c.pos = [10., 0.];
        c.materialized = true;
        c.active_block = 1;
        assert!(life.begin_cycle(&net, 0, 12));
        assert!(life.cycle_busy(id));
        assert!(!life.cycle_busy(id+1));
        let stop = PedObstacle { id: u32::MAX - 1, pos: [10.,0.], vel: [0.;2],
            radius: 0.36, is_player: true };
        let traffic = Fleet::default();
        for tick in 0..800 {
            life.step_citizen(&net, &traffic, &[], &[stop], None, 0, tick as f64 / 60., 1. / 60.);
            if !life.cycle_busy(id) { break; }
        }
        let report = life.cycle_report().unwrap();
        assert!(report.parked && report.timed_out && !report.active);
        assert_eq!(report.completed, 0);
        assert_eq!(report.position, [10.,0.,4.5]);
        assert_eq!(life.citizens[0].pos, [10.,0.]);
        assert!(!matches!(life.citizens[0].leg, CitizenLeg::InsidePortal { .. }));
    }

    #[test]
    fn an_interrupted_mount_reverses_only_to_the_supported_stand() {
        let (net, mut life, path) = block();
        let id = life.citizens[0].id;
        assert!(life.reserve_cycle(&net, id, path));
        let trip = life.cycle.trip.as_mut().unwrap();
        trip.phase = Phase::Mount;
        trip.elapsed = MOUNT_SECONDS * 0.5;
        trip.blocked = Some("blocked_mount");
        trip.wait_s = WAIT_LIMIT;
        let c = &mut life.citizens[0];
        c.pos = [10.,4.05];
        c.active_block = 1;
        c.materialized = true;
        let traffic = Fleet::default();
        for tick in 0..60 {
            if !life.cycle_busy(id) { break; }
            let old = life.citizens[0].pos;
            assert!(life.step_cycle(&net, &traffic, 0, WalkPurpose::ToPlace(12),
                &[], None, tick as f64 / 60., 1. / 60.));
            assert!(distance(old, life.citizens[0].pos) < 0.03);
        }
        let r = life.cycle_report().unwrap();
        assert!(!r.active && r.timed_out && r.parked);
        assert_eq!(life.citizens[0].pos, r.stands[0]);
        assert_eq!(r.metres, 0.);
    }

    #[test]
    fn stepped_approach_preserves_the_trip_instead_of_reentering_home() {
        let (net, mut life, path) = block();
        let id = life.citizens[0].id;
        assert!(life.reserve_cycle(&net, id, path));
        let c = &mut life.citizens[0];
        c.pos = [10., 0.];
        c.yaw = 0.;
        c.materialized = true;
        c.active_block = 1;
        assert!(life.begin_cycle(&net, 0, 12));
        let traffic = Fleet::default();
        for tick in 0..10 {
            life.step_citizen(&net, &traffic, &[], &[], None, 0, tick as f64 / 60., 1. / 60.);
            assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking {
                purpose: WalkPurpose::ToPlace(12), .. }));
            assert_eq!(life.cycle_report().unwrap().phase, "approach");
        }
        assert!(life.citizens[0].pos[1] > 0.01);
    }

    #[test]
    fn active_claim_rejects_waves_and_an_early_new_schedule_target() {
        let (net, mut life, path) = block();
        let id = life.citizens[0].id;
        life.enable_cafe_life = true;
        life.enable_routines = true;
        life.pin_citizen(id);
        assert!(life.reserve_cycle(&net, id, path));
        let c = &mut life.citizens[0];
        c.pos = [10., 0.];
        c.yaw = 0.;
        c.materialized = true;
        c.active_block = 1;
        c.schedule.push(ScheduleBlock { start_hour: 9., place_id: 11, place_kind: PlaceKind::Home,
            is_cashier_shift:false, is_dog_walk:false });
        assert!(life.begin_cycle(&net, 0, 12));
        assert!(!life.interrupt_resident(id));
        life.begin_trip_to(&net, 0, 11, PlaceKind::Home, [10.,0.]);
        let traffic = Fleet::default();
        life.step(&net, &traffic, [10.,0.], 9., 32400., 1. / 60., &[]);
        assert_eq!(life.citizens[0].active_block,1);
        assert!(life.cycle_busy(id));
        assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(12), .. }));
    }

    #[test]
    fn blocked_rider_rechecks_support_before_resuming() {
        let (net, mut life, mut path) = block();
        let active = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let open = active.clone();
        path.surface = Arc::new(move |_| open.load(std::sync::atomic::Ordering::Relaxed).then_some(0.));
        let id = life.citizens[0].id;
        assert!(life.reserve_cycle(&net, id, path));
        let trip = life.cycle.trip.as_mut().unwrap();
        trip.phase = Phase::Ride;
        trip.fleet.cars[0].parked = false;
        active.store(false, std::sync::atomic::Ordering::Relaxed);
        let traffic = Fleet::default();
        let c = &mut life.citizens[0];
        c.pos = [10.,4.5];
        trip.ride(&net, &traffic, c, &[], None, 0., 1. / 60.);
        assert_eq!(trip.report().blocked, Some("lost_bike_support"));
        assert_eq!(trip.report().metres, 0.);
        assert_eq!(c.pos, [10.,4.5]);
        active.store(true, std::sync::atomic::Ordering::Relaxed);
        trip.blocked = None;
        trip.ride(&net, &traffic, c, &[], None, 1. / 60., 1. / 60.);
        assert!(trip.report().metres > 0.);
    }

    #[test]
    fn direct_work_to_home_return_reports_the_home_station() {
        let (net, mut life, path) = block();
        let id = life.citizens[0].id;
        assert!(life.reserve_cycle(&net, id, path));
        let trip = life.cycle.trip.as_mut().unwrap();
        trip.phase = Phase::Work;
        trip.completed = 2;
        trip.target = trip.home;
        assert_eq!(trip.report().phase, "parked_home");
        trip.target = 13;
        assert_eq!(trip.report().phase, "parked_market");
    }

    #[test]
    fn carrying_a_market_bag_leaves_the_same_bike_locked_at_the_market() {
        let (net, mut life, path) = block();
        let id = life.citizens[0].id;
        assert!(life.reserve_cycle(&net, id, path));
        let trip = life.cycle.trip.as_mut().unwrap();
        trip.phase = Phase::Work;
        trip.completed = 2;
        trip.target = 13;
        trip.next.push_back(Leg {
            from: 13, to: 11, path: trip.path.clone(), stands: trip.stands,
        });
        let c = &mut life.citizens[0];
        c.schedule.extend([
            ScheduleBlock { start_hour: 17., place_id: 13, place_kind: PlaceKind::Supermarket,
                is_cashier_shift: false, is_dog_walk: false },
            ScheduleBlock { start_hour: 19., place_id: 11, place_kind: PlaceKind::Home,
                is_cashier_shift: false, is_dog_walk: false },
        ]);
        c.active_block = 3;
        c.materialized = true;
        c.pos = [10., 0.];
        c.leg = CitizenLeg::InsidePortal {
            place_id: 13, place_kind: PlaceKind::Supermarket, macro_dest: None, macro_progress: 0.,
        };
        c.held_prop = HeldPropKind::GroceryBag;
        let before = life.cycle_report().unwrap();
        assert!(!life.begin_cycle(&net, 0, 11));
        let after = life.cycle_report().unwrap();
        assert_eq!(after.phase, "parked_market");
        assert_eq!(after.bike, before.bike);
        assert_eq!(after.position, before.position);
        assert_eq!(after.blocked, Some("no_secure_cargo"));
        assert_eq!(life.cycle.trip.as_ref().unwrap().next.len(), 1);
        assert_eq!(life.citizens[0].held_prop, HeldPropKind::GroceryBag);
    }

    #[test]
    fn fleet_stops_at_the_station_without_a_second_bike_or_a_synthetic_arrival() {
        let (net, mut life, path) = block();
        let id = life.citizens[0].id;
        assert!(life.reserve_cycle(&net, id, path));
        let trip = life.cycle.trip.as_mut().unwrap();
        let bike = trip.report().bike;
        trip.phase = Phase::Ride;
        trip.fleet.cars[0].parked = false;
        let ambient = Fleet::default();
        let mut prev = trip.report().position;
        for i in 0..1800 {
            trip.ride(&net, &ambient, &mut life.citizens[0], &[], None, i as f64 / 60., 1. / 60.);
            let r = trip.report();
            assert_eq!(r.bike, bike);
            assert!(r.blocked.is_none());
            assert!((r.position[0] - prev[0]).abs() < 0.10);
            assert_eq!(r.position[1], 0.);
            prev = r.position;
            if trip.phase == Phase::Dismount { break; }
        }
        assert_eq!(trip.report().phase, "dismount");
        assert_eq!(trip.report().speed, 0.);
        assert!((trip.report().arc - 50.).abs() <= FINISH);
        assert_eq!(trip.fleet.stats.respawns, 0);
    }
}
