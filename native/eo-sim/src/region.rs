//! A region: one simulation island around one focus (a player, a camera, a
//! server-side interest point) - its fleet, its crowd, the population rules
//! that decide who exists near the focus, and the level of detail of the
//! agents far from it.
//!
//! Regions share nothing mutable: each reads the network and the clock and
//! owns its agents, its random sequences and its scratch buffers. That is
//! what lets a `World` step regions on separate threads, and what lets the
//! same core run server-side with one region per player or per interest cell
//! (see README "Simulation core").
//!
//! POPULATION, as the JS game decides it:
//!
//!   cars     A pool of `VEHICLE_POOL` (42, `STREET_POPULATION.vehiclePool`;
//!            the High vehicle preset's `trafficMax`). The local-life recycler
//!            (`updateLocalLife` / `recycleCarsNearFocus`) re-targets the pool
//!            around the focus every second or every 70 m of focus travel:
//!            `round(32 * (0.55 + 0.45 * footfall(hour)))` cars inside 120 m,
//!            donors taken only from 240 m out and off camera, placed down the
//!            block but never in shot closer than 34 m. Cars beyond 120 m
//!            prefer the turn that brings them back (the homing bias).
//!   people   The People setting's resident disc (`crowdPopulationBubble`;
//!            the default `medium`: 40 bodies within 55 m, kept to 71 m,
//!            never appearing closer than 18 m or inside the 60-degree view
//!            cone closer than 38 m), refilled on the life materializer's
//!            0.5 s scan; a focus that jumps further than the disc is a cut and
//!            the street is rebuilt from scratch. `People::Pool` instead
//!            spawns a fixed ambient pool across the whole network, as
//!            `spawnAmbientCrowd` does, for comparison runs.
//!
//! LEVEL OF DETAIL. A walker farther than 60 m from the focus
//! (`SIM_TIER_CONTRACT.farRadiusM`, back inside 55 m) and a car beyond the
//! drawn traffic window (240 m) are stepped every second fixed step with the
//! time they skipped (alternating by index, so half the far set steps each
//! step) - the JS `farBridge` cadence, which the JS keeps off only because of
//! the life layer's street-wide encounter caps, which this crowd does not have.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::consts::*;
use crate::geom::{self, js_clamp};
use crate::grid::Grid;
use crate::life::{AMBIENT_SIDEWALK_PED_BASE, CitizenId, LifeSim, PedObstacle};
use crate::network::{FootwayId, LaneId, Network, TileKey};
use crate::output::*;
use crate::pedestrians::{Crowd, WalkCtx, Walker};
use crate::rng::Mulberry32;
use crate::social::{Personality, SocialActorInput, SocialDirective};
use crate::stalls::{StallId, StallRegistry};
use crate::vehicles::{Band, Fleet, StepCtx, TrafficObstacle};
use crate::venues::{BAY_MARKET_BUILDING_ID, VenueRegistry};

#[derive(Clone, Copy, Debug)]
pub enum People {
    /// The life materializer's resident disc for a People setting.
    Bubble(CrowdBubble),
    /// A fixed ambient pool across the network (`spawnAmbientCrowd`).
    Pool(usize),
    None,
}

/// (`--camera-stops-cars`, off by default; eo-app sets it) Cars keep their lane
/// and stop for the camera's places (`Region::camera`) as for a person on foot.
pub static CAMERA_STOPS_CARS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// (eo-app `--people-alive`; false as before) walkers behave as people do
/// indoors: nobody jogs on a platform, a market or a gallery, and a market
/// hall holds the people of its hour (`consts::hall_footfall`).
pub static WALKER_MANNERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, Debug)]
pub struct RegionConfig {
    pub seed_int: u32,
    pub vehicle_pool: usize,
    pub people: People,
    /// Run the car recycler around the focus (the JS needs a camera for it).
    pub local_life: bool,
    /// Hour of day at time 0.
    pub hour: f64,
    pub lod: bool,
    /// Spawn the fleet within this distance of the focus (None: the whole resident network).
    pub spawn_radius: Option<f64>,
    /// Horizontal half field of view of the camera the visibility test stands in for.
    pub view_half_angle: f64,
    /// The drawn traffic window (`VEHICLE_QUALITY[level].trafficDistance`).
    pub draw_horizon: f64,
    /// The crowd by place and hour (eo-app `--crowd`, `CrowdDensity`) in
    /// place of `people`'s fixed resident disc; None (the default) as before.
    pub crowd: Option<CrowdDensity>,
    /// (eo-app `--people-groups`; false, the default, as before) social
    /// groups keep together (`Crowd::keep_parties`), and window-shopping
    /// stops only where the walk has shop windows.
    pub groups: bool,
    /// (eo-app `--people-windows`; false, the default, as before) a
    /// window-shopping stop only where a walk-in shop's window fronts the
    /// walker's own stretch of the walk (`FootActivity::shop_fronts`).
    pub windows: bool,
    /// (eo-app `--people-stagger`; false, the default, as before) a walking
    /// group's line turned from square across the walk by its own keyed
    /// angle (`GROUP_STAGGER_RAD`).
    pub stagger: bool,
    /// (eo-app `--people-loose`; false as before) loose groups and walkers:
    /// their own lanes across the walk, uneven places in a group, some already
    /// stopped when they appear, and standing people look about.
    pub loose: bool,
    /// (eo-app `--busy-streets`; false as before) riders in the bike lanes.
    pub bikes: bool,
    /// (eo-app `--people-gait`; false, the default, as before) ~6% of solo
    /// sidewalk pedestrians jog at 2.55..3.25 m/s while obeying signals,
    /// crossings, and traffic clearances.
    pub joggers: bool,
    /// The traffic by street class and hour (eo-app `--car-density`) in place of
    /// the JS pool's even spread and its fixed local target; None (the default) as before.
    pub traffic: Option<TrafficDensity>,
    /// Opt-in living-city traffic incidents & emergency response (`--traffic-incidents`,
    /// `--traffic-emergencies`, `--no-injury-fx`; all OFF by default).
    pub incidents: crate::incidents::IncidentConfig,
    /// (`--npc-life`; false by default) Persistent citywide daily schedules & A* trips.
    pub npc_routines: bool,
    /// (`--npc-life`; false by default) Resident-owned vehicles, curb parking & door access.
    pub npc_vehicles: bool,
    /// (`--npc-life`; false by default) Relationship graph, awareness cones, chats & conflicts.
    pub npc_social: bool,
    /// (false by default; the walkable supermarket feature sets it) Walkable venue interiors
    /// residents shop in (`venues::bay_market_layout`). `--npc-life` alone leaves it off.
    pub supermarket: bool,
    /// Current precipitation intensity `[0, 1]` for umbrella deployment & indoor routine bias.
    pub rain_intensity: f32,
    /// (`--npc-life` dogs; false by default, eo-app's `--no-npc-dogs` clears it) The residents'
    /// leashed dogs act (`LifeSim::enable_dogs`): pee, poop, bark, crouch, flip, slide, and their
    /// owners wait for them. Off, the dogs only heel as before.
    pub npc_dogs: bool,
    /// (`--npc-behavior`; false by default) Opt-in predictive NPC memory, kinematic intent,
    /// Boltzmann tactical reactions, and dynamic need-driven routine replanning.
    pub npc_behavior: bool,
    /// (`--npc-stories`; false by default) Opt-in autonomous street stories, corner hangouts,
    /// humane unhoused routines, escalating shove-to-brawl, occupied carjacking, store robbery,
    /// and witness 911 police dispatch.
    pub npc_stories: bool,
    /// (`--npc-raw-dialogue`; false by default) Opt-in gritty street dialogue register
    /// (`DialogueRegister::RawStreet`) for heated confrontations.
    pub npc_raw_dialogue: bool,
    /// (eo-app `--no-traffic-recycle-spread` turns it off; on in
    /// `game_default`) The car recycler puts each car down on the next lane
    /// round the focus in turn, alternating lanes heading toward and away
    /// from it, each at the nearest point that leaves room to stop before its
    /// junction (`recycle_placements`). Off: the JS rule, the point of the
    /// nearest lane closest to the focus on every refill, which drove every
    /// recycled car down the same lane away from the focus.
    pub recycle_spread: bool,
}

impl RegionConfig {
    /// Whether any rich NPC life/vehicle/social/supermarket subsystem is active.
    #[inline]
    pub const fn rich_life_enabled(&self) -> bool {
        self.npc_routines
            || self.npc_vehicles
            || self.npc_social
            || self.supermarket
            || self.npc_behavior
            || self.npc_stories
    }
}

/// (`--car-density`) The fleet put down and kept round the focus at each
/// lane's density for its street class (`lane_density_per_km`) times the
/// hour's share of the day's busiest (`hour_footfall`), within `radius_m`
/// (falling off past `DENSE_FALLOFF_FROM` of it), the fleet at most
/// `vehicle_pool` cars.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrafficDensity {
    /// The hour the density is taken at (the drawn hour; the crowd keeps its own).
    pub hour: f64,
    pub radius_m: f64,
    /// (eo-app `--busy-streets`; false as before) a crooked scenic block holds
    /// a queue of cars through the day (`is_crooked`).
    pub scenic: bool,
}

impl TrafficDensity {
    pub fn standard(hour: f64) -> Self {
        TrafficDensity { hour, radius_m: DENSE_RADIUS_M, scenic: false }
    }

    /// A point's weight at distance `d` from the focus (1 near, a quarter at the radius, 0 past it).
    pub fn falloff(&self, d: f64) -> f64 {
        if d > self.radius_m {
            return 0.0;
        }
        let t = ((d / self.radius_m - DENSE_FALLOFF_FROM) / (1.0 - DENSE_FALLOFF_FROM)).clamp(0.0, 1.0);
        1.0 - 0.75 * t
    }

    /// The cars a lane carries round `focus` (its segments by their midpoints'
    /// distance, each at its street class's density at the hour).
    pub fn lane_cars(&self, lane: &crate::network::Lane, focus: [f64; 2]) -> f64 {
        let mut k = lane_density_per_km(lane.highway.as_str()) * hour_footfall(self.hour) / 1000.0;
        if self.scenic && is_crooked(&lane.highway, &lane.pts) {
            k = k.max(SCENIC_QUEUE_PER_KM * hour_footfall(self.hour) / 1000.0);
        }
        let mut n = 0.0;
        for w in lane.pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let len = geom::hypot(b[0] - a[0], b[1] - a[1]);
            let d = geom::hypot((a[0] + b[0]) * 0.5 - focus[0], (a[1] + b[1]) * 0.5 - focus[1]);
            n += len * k * self.falloff(d);
        }
        n
    }
}

/// (`--busy-streets`) Cars a kilometre on a crooked scenic block at midday: a
/// slow queue, one car every 14 m. A model value.
pub const SCENIC_QUEUE_PER_KM: f64 = 70.0;

/// (`--busy-streets`) Riders a kilometre of bike lane. A model value.
pub const BIKES_PER_KM: f64 = 12.0;

/// The longest vehicle let onto a crooked block, metres: cars and taxis, no
/// trucks or buses (our own limit; the street data carries none).
pub const CROOKED_MAX_VEHICLE_M: f64 = 6.0;

/// A crooked street: a small residential lane that winds (its way at least
/// 1.15 times the straight line) and turns back and forth by more than 200
/// degrees in all, as the crooked blocks of Lombard and Vermont Streets do.
pub fn is_crooked(highway: &str, pts: &[[f64; 2]]) -> bool {
    if !matches!(highway, "residential" | "unclassified" | "living_street") || pts.len() < 4 {
        return false;
    }
    let (mut length, mut turned, mut last) = (0.0, 0.0, None::<f64>);
    for w in pts.windows(2) {
        let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        let step = dx.hypot(dz);
        if step < 1e-3 {
            continue;
        }
        length += step;
        let heading = dz.atan2(dx);
        if let Some(h) = last {
            turned += geom::normalize_angle(heading - h).abs();
        }
        last = Some(heading);
    }
    let (a, b) = (pts[0], pts[pts.len() - 1]);
    let chord = (b[0] - a[0]).hypot(b[1] - a[1]);
    (40.0..600.0).contains(&length) && length > 1.15 * chord && turned > 3.5
}

/// (`--busy-streets`) Sightseers an hour past a walk beside a crooked block at
/// midday, on top of its own people (the stairs and pavements there are full
/// of visitors by day). A model value.
pub const SCENIC_VISITOR_PPH: f64 = 700.0;
/// How near a crooked block's line a walk runs to be beside it, metres.
const BESIDE_SCENIC_M: f64 = 18.0;

/// A place walkers come to see: round `at` (plan metres), `radius_m`, the walks
/// carry `visitors_ph` more an hour at the midday footfall.
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    pub at: [f64; 2],
    pub radius_m: f64,
    pub visitors_ph: f64,
}

/// The listed sights (data/sf-sights.json) on the ground plan.
pub fn listed_sights() -> &'static [Sight] {
    static SIGHTS: std::sync::OnceLock<Vec<Sight>> = std::sync::OnceLock::new();
    SIGHTS.get_or_init(|| {
        let v: serde_json::Value = serde_json::from_str(include_str!("../data/sf-sights.json")).expect("data/sf-sights.json");
        v["sights"]
            .as_array()
            .expect("sights")
            .iter()
            .map(|s| {
                let n = |k: &str| s[k].as_f64().unwrap_or_else(|| panic!("sf-sights.json: {k}"));
                // the city's projection (centre 37.778 N, 122.4194 W).
                let x = (n("lon") + 122.4194) * 87_986.247_476_540_65;
                let z = (37.778 - n("lat")) * 110_574.0;
                Sight { at: eo_data::groundscale::plan([x, z]), radius_m: n("radius_m"), visitors_ph: n("visitors_ph") }
            })
            .collect()
    })
}

/// The zones of visitors about `focus`: every crooked block's line
/// (`is_crooked`) and every listed sight within reach.
pub fn visitor_zones(net: &Network, focus: [f64; 2], radius_m: f64) -> Vec<Sight> {
    let crooked = net
        .tiles_near(focus[0], focus[1], radius_m)
        .flat_map(|t| t.lanes.iter())
        .map(|&l| &net.lanes[l as usize])
        .filter(|l| l.alive && is_crooked(&l.highway, &l.pts))
        .flat_map(|l| l.pts.iter().map(|&at| Sight { at, radius_m: BESIDE_SCENIC_M, visitors_ph: SCENIC_VISITOR_PPH }));
    let near = listed_sights().iter().copied().filter(|s| (s.at[0] - focus[0]).hypot(s.at[1] - focus[1]) < radius_m + s.radius_m);
    crooked.chain(near).collect()
}

/// The visitors an hour the walk `pts` carries at midday, its length's mean
/// (asked every 4 m; where zones overlap, the busiest).
fn visitors(pts: &[[f64; 2]], zones: &[Sight]) -> f64 {
    let (mut sum, mut all) = (0.0, 0u32);
    for w in pts.windows(2) {
        let (dx, dz) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        let n = (dx.hypot(dz) / 4.0).ceil().max(1.0) as u32;
        for i in 0..n {
            let t = (f64::from(i) + 0.5) / f64::from(n);
            let q = [w[0][0] + dx * t, w[0][1] + dz * t];
            all += 1;
            sum += zones.iter().filter(|z| (z.at[0] - q[0]).hypot(z.at[1] - q[1]) < z.radius_m).fold(0.0, |a: f64, z| a.max(z.visitors_ph));
        }
    }
    sum / f64::from(all.max(1))
}

/// The walkers `inside` metres of the walk `fw` hold at `hour`: as before,
/// and, with `busy`, what the shop street and the visitors add (never fewer).
fn walk_people(fw: &crate::network::Footway, hour: f64, d: CrowdDensity, inside: f64, zones: &[Sight]) -> (f64, f64) {
    let plain = footway_density_with(fw.weight, fw.activity, hour, d.evening);
    let mut a_metre = plain;
    if d.busy {
        a_metre *= busy_gain(fw.activity, hour);
        if !zones.is_empty() {
            a_metre += visitors(&fw.pts, zones) * hour_footfall(hour) / (3600.0 * PED_CRUISE_MODE);
        }
    }
    (a_metre * d.scale * inside, plain * d.scale * inside)
}

/// The game camera of the JS harnesses: 52 degrees vertical at 16:9.
pub fn game_camera_half_angle() -> f64 {
    ((26.0f64).to_radians().tan() * 16.0 / 9.0).atan()
}

impl RegionConfig {
    /// The shipped defaults: High vehicles (42 moving, 240 m window), People `medium` (`DEFAULT_PEOPLE_LEVEL`).
    pub fn game_default(seed_int: u32) -> Self {
        RegionConfig {
            seed_int,
            vehicle_pool: VEHICLE_POOL,
            people: People::Bubble(CrowdBubble::for_level(DEFAULT_PEOPLE_LEVEL)),
            local_life: true,
            hour: 12.0,
            lod: true,
            spawn_radius: Some(LOCAL_RECYCLE_RADIUS),
            view_half_angle: game_camera_half_angle(),
            draw_horizon: traffic_window(Level::High).1,
            crowd: None,
            traffic: None,
            groups: false,
            windows: false,
            stagger: false,
            loose: false,
            bikes: false,
            joggers: false,
            incidents: crate::incidents::IncidentConfig { seed: seed_int, ..Default::default() },
            npc_routines: false,
            npc_vehicles: false,
            npc_social: false,
            supermarket: false,
            rain_intensity: 0.0,
            npc_dogs: false,
            npc_behavior: false,
            npc_stories: false,
            npc_raw_dialogue: false,
            recycle_spread: true,
        }
    }

    /// The configuration of the JS oracle run: TrafficSim with no camera (no
    /// recycler), the whole window, a fixed ambient pool, no level of detail.
    pub fn js_pool(seed_int: u32, walkers: usize) -> Self {
        RegionConfig {
            seed_int,
            vehicle_pool: VEHICLE_POOL,
            people: People::Pool(walkers),
            local_life: false,
            hour: 12.0,
            lod: false,
            spawn_radius: None,
            view_half_angle: game_camera_half_angle(),
            draw_horizon: traffic_window(Level::High).1,
            crowd: None,
            traffic: None,
            groups: false,
            windows: false,
            stagger: false,
            loose: false,
            bikes: false,
            joggers: false,
            incidents: crate::incidents::IncidentConfig { seed: seed_int, ..Default::default() },
            npc_routines: false,
            npc_vehicles: false,
            npc_social: false,
            supermarket: false,
            rain_intensity: 0.0,
            npc_dogs: false,
            npc_behavior: false,
            npc_stories: false,
            npc_raw_dialogue: false,
            recycle_spread: false,
        }
    }
}

/// What the crowd's disc holds (`Region::crowd_census`, `--crowd`).
#[derive(Clone, Copy, Debug, Default)]
pub struct CrowdCensus {
    pub footways: usize,
    pub length_m: f64,
    pub shops: f64,
    pub night: f64,
    pub storeys: f64,
    pub class_weight: f64,
    pub people: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Focus {
    pub x: f64,
    pub z: f64,
    /// View yaw, `atan2(dx, dz)`; NaN when unknown.
    pub yaw: f64,
}

#[derive(Clone, Debug, Default)]
pub struct RegionStats {
    pub car_recycles: u64,
    pub focus_updates: u64,
    pub focus_cuts: u64,
    /// Cars added to the fleet because there was no donor.
    pub cars_grown: u64,
}

/// the rectangle a shared region populates (a server's region cell):
/// recycled cars, new walkers and grown cars are put down only inside it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Claim {
    pub min: [f64; 2],
    pub max: [f64; 2],
}

impl Claim {
    pub fn contains(&self, x: f64, z: f64) -> bool {
        x >= self.min[0] && x < self.max[0] && z >= self.min[1] && z < self.max[1]
    }

    /// Horizontal distance from (x, z) to the rectangle (0 inside).
    pub fn distance(&self, x: f64, z: f64) -> f64 {
        let dx = (self.min[0] - x).max(0.0).max(x - self.max[0]);
        let dz = (self.min[1] - z).max(0.0).max(z - self.max[1]);
        dx.hypot(dz)
    }

    /// The share of a disc inside the rectangle (8 x 8 samples).
    pub fn disc_share(&self, x: f64, z: f64, r: f64) -> f64 {
        if self.distance(x, z) >= r {
            return 0.0;
        }
        let (mut inside, mut all) = (0u32, 0u32);
        for i in 0..8 {
            for j in 0..8 {
                let (u, v) = ((i as f64 + 0.5) / 4.0 - 1.0, (j as f64 + 0.5) / 4.0 - 1.0);
                if u * u + v * v > 1.0 {
                    continue;
                }
                all += 1;
                inside += self.contains(x + u * r, z + v * r) as u32;
            }
        }
        inside as f64 / all.max(1) as f64
    }
}

/// the method form of `Region::visible` for one viewer.
fn visible_from(f: &Focus, horizon: f64, half: f64, x: f64, z: f64) -> bool {
    let (dx, dz) = (x - f.x, z - f.z);
    let d = geom::hypot(dx, dz);
    if d > horizon + 14.0 {
        return false;
    }
    if !f.yaw.is_finite() {
        return d < horizon;
    }
    if d < 1e-3 {
        return true;
    }
    (dx * f.yaw.sin() + dz * f.yaw.cos()) / d >= half.cos()
}

fn traffic_protected(f: &Focus, horizon: f64, half: f64, x: f64, z: f64) -> bool {
    (x - f.x).hypot(z - f.z) < POP_IN_GUARD_METRES || visible_from(f, horizon, half, x, z)
}

/// The speed the recycler checks a landing at (`Landing::unfit`).
const RECYCLE_LANDING_SPEED: f64 = 4.5;

/// The last arc on `lane` where any recycled car can stand and still stop
/// before the junction at the recycler's landing speed (`Landing::unfit` for
/// the longest hold of the four presented kinds; a mapped stop's line as
/// well). Negative when no car fits.
fn recycle_fit_limit(lane: &crate::network::Lane) -> f64 {
    let longest = f64::from(PRESENTED_LENGTH.iter().copied().fold(0.0, f32::max));
    let mut hold = lane.hold.iter().copied().fold(0.0, f64::max);
    if let crate::network::ControlKind::MappedStop { stop_offset_m, .. } = lane.control {
        hold = hold.max(stop_offset_m + longest / 2.0);
    }
    let brake = RECYCLE_LANDING_SPEED * RECYCLE_LANDING_SPEED / (2.0 * APPROACH_COMFORT_DECEL) + 1.0;
    lane.length - hold - TURN_APPROACH_M / 2.0 - brake
}

/// The lanes of the ordinary street classes round `focus` the car recycler
/// may put a car down on (`local_life`, `shared_life`): `(distance, lane,
/// arc)` with the landing point within `max_d` of the focus.
///
/// Without `spread` (the JS rule) a lane offers its point nearest the focus
/// and the list runs nearest first. A lane heading toward the focus is
/// nearest at its end, inside the junction hold where no car may land, so
/// on a two-way street only the lanes heading away took recycled cars.
///
/// A lane belongs to the tile of its end node, so the tiles near the focus
/// miss a lane that passes the focus and ends further away; on a two-way
/// street the two directions end at opposite nodes, and the tiles often held
/// one direction only.
///
/// With `spread` every resident lane passing within `max_d` is a candidate,
/// a lane offers its nearest point at or before `recycle_fit_limit`, and the
/// list alternates lanes heading toward and away from the focus (each
/// nearest first, the nearer head first), each lane once.
fn recycle_placements(net: &Network, focus: [f64; 2], max_d: f64, spread: bool, out: &mut Vec<(f64, LaneId, f64)>) {
    out.clear();
    let candidates: Box<dyn Iterator<Item = LaneId> + '_> = if spread {
        // Every point of a lane lies within its length of its first point.
        Box::new(net.alive_lanes().filter(move |&l| {
            let lane = &net.lanes[l as usize];
            geom::hypot(lane.pts[0][0] - focus[0], lane.pts[0][1] - focus[1]) - lane.length <= max_d
        }))
    } else {
        Box::new(net.tiles_near(focus[0], focus[1], max_d).flat_map(|t| t.lanes.iter().copied()))
    };
    for l in candidates {
        let lane = &net.lanes[l as usize];
        if !lane.alive
            || !matches!(lane.highway.as_str(), "primary" | "secondary" | "tertiary" | "residential" | "unclassified" | "service")
        {
            continue;
        }
        let limit = if spread { recycle_fit_limit(lane) } else { f64::INFINITY };
        if limit < 0.0 {
            continue;
        }
        let (mut best_d, mut best_arc) = (f64::INFINITY, 0.0);
        for k in 0..lane.pts.len() - 1 {
            if lane.cum[k] > limit {
                break;
            }
            let (a, b) = (lane.pts[k], lane.pts[k + 1]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let len2 = (dx * dx + dz * dz).max(1e-9);
            let seg = lane.cum[k + 1] - lane.cum[k];
            let t_max = if seg > 0.0 { ((limit - lane.cum[k]) / seg).min(1.0) } else { 1.0 };
            let t = (((focus[0] - a[0]) * dx + (focus[1] - a[1]) * dz) / len2).clamp(0.0, t_max);
            let d = geom::hypot(a[0] + dx * t - focus[0], a[1] + dz * t - focus[1]);
            if d < best_d {
                best_d = d;
                best_arc = lane.cum[k] + t * seg;
            }
        }
        if best_d <= max_d && !lane.terminus {
            out.push((best_d, l, best_arc));
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0).then(net.lanes[a.1 as usize].key.cmp(&net.lanes[b.1 as usize].key)));
    if !spread {
        return;
    }
    out.dedup_by_key(|p| p.1);
    let (toward, away): (Vec<(f64, LaneId, f64)>, Vec<_>) = out.iter().partition(|&&(_, l, arc)| {
        let lane = &net.lanes[l as usize];
        let (x, z, dx, dz, _) = geom::at_arc(&lane.pts, &lane.cum, arc);
        dx * (focus[0] - x) + dz * (focus[1] - z) > 0.0
    });
    out.clear();
    let (mut a, mut b) = (toward.into_iter().peekable(), away.into_iter().peekable());
    if b.peek().is_some_and(|q: &(f64, LaneId, f64)| a.peek().is_none_or(|p| q.0 < p.0)) {
        std::mem::swap(&mut a, &mut b);
    }
    loop {
        match (a.next(), b.next()) {
            (None, None) => break,
            (p, q) => out.extend(p.into_iter().chain(q)),
        }
    }
}

pub struct Region {
    pub traffic_obstacle: Option<crate::vehicles::TrafficObstacle>,
    pub on_foot_player: Option<crate::vehicles::TrafficObstacle>,
    /// A film or free camera near the ground (a clip: points along its whole
    /// path): walkers go round it (traffic
    /// does not see it). None in play.
    pub camera: Vec<crate::vehicles::TrafficObstacle>,
    pub traffic_observations: Vec<crate::vehicles::TrafficObservation>,
    pub id: u32,
    pub cfg: RegionConfig,
    pub focus: Focus,
    pub fleet: Fleet,
    pub crowd: Crowd,
    pub incident_director: crate::incidents::IncidentDirector,
    pub emergency_director: crate::emergency::EmergencyDirector,
    car_rng: Mulberry32,
    walker_rng: Mulberry32,
    /// Exclusive limit of the server's current walker block. Local pools are unbounded.
    walker_key_end: Option<u32>,
    local_timer: f64,
    local_focus: Option<[f64; 2]>,
    scan_timer: f64,
    last_focus: Option<[f64; 2]>,
    cold_seed: bool,
    walker_grid: Grid,
    following_gaps: Vec<crate::pedestrians::WalkClearance>,
    bands: Vec<Band>,
    placements: Vec<(f64, LaneId, f64)>,
    /// Where the next recycled car's search starts in `placements`
    /// (`RegionConfig::recycle_spread`): one past the last car put down.
    recycle_cursor: usize,
    foot_scratch: Vec<(FootwayId, f64)>,
    donors: Vec<(f64, usize)>,
    pub step_index: u64,
    pub out: AgentBuffer,
    pub stats: RegionStats,
    /// Some = a SHARED region (a server's region cell several players
    /// see): the recycler, the crowd disc, the level of detail and the
    /// visibility tests follow every viewer in the list, the population is put
    /// down only inside `claim`, and `focus` only sets the output origin and
    /// the homing bias. None (the default): the single-focus rules above, unchanged.
    pub viewers: Option<Vec<Focus>>,
    /// where a shared region may put agents down (None: anywhere).
    pub claim: Option<Claim>,
    shared_last: Vec<[f64; 2]>,
    view_scratch: Vec<Focus>,
    /// (`--npc-life`) The citywide resident life, routing, parking, venue and social engine
    /// (`None` while every rich NPC switch is off: no cost).
    pub life: Option<LifeSim>,
    ambient_social: HashMap<u32, SocialDirective>,
    ambient_social_seeded: HashSet<u32>,
}

impl Region {
    pub fn new(net: &Network, id: u32, cfg: RegionConfig, focus: Focus) -> Self {
        Self::with_id_base(net, id, cfg, focus, 0)
    }

    /// `new`, numbering cars and walkers from `base` (a server gives each
    /// region a disjoint base, so ids stay unique when agents are handed off).
    pub fn with_id_base(net: &Network, id: u32, cfg: RegionConfig, focus: Focus, base: u32) -> Self {
        // Region 0 replays the JS fleet seed (`mulberry32(seedInt + 77)`); others are decorrelated by id.
        let car_seed = cfg.seed_int.wrapping_add(77).wrapping_add(id.wrapping_mul(0x9e37_79b9));
        let mut r = Region {
            traffic_obstacle: None,
            on_foot_player: None,
            camera: Vec::new(),
            traffic_observations: vec![],
            id,
            cfg,
            focus,
            fleet: Fleet::default(),
            crowd: Crowd::default(),
            incident_director: crate::incidents::IncidentDirector::new(cfg.incidents),
            emergency_director: crate::emergency::EmergencyDirector::new(cfg.incidents.emergencies),
            car_rng: Mulberry32::new(car_seed),
            walker_rng: Mulberry32::new(car_seed ^ 0x5bd1_e995),
            walker_key_end: None,
            local_timer: 0.0,
            local_focus: None,
            scan_timer: 0.0,
            last_focus: None,
            cold_seed: true,
            walker_grid: Grid::new(PERSON_CELL_M),
            following_gaps: vec![],
            bands: vec![],
            placements: vec![],
            recycle_cursor: 0,
            foot_scratch: vec![],
            donors: vec![],
            step_index: 0,
            out: AgentBuffer::default(),
            stats: RegionStats::default(),
            viewers: None, // net
            claim: None,
            shared_last: vec![],
            view_scratch: vec![],
            life: None,
            ambient_social: HashMap::new(),
            ambient_social_seeded: HashSet::new(),
        };
        r.fleet.next_id = base; // net
        r.crowd.next_key = base;
        r.spawn_fleet(net);
        if let People::Pool(n) = cfg.people {
            r.spawn_pool(net, n);
        }
        r
    }

    /// (`--npc-life`) Attach a citywide `PlaceIndex`, `StallRegistry`, and `VenueRegistry` and
    /// populate deterministic residents around the current focus.
    pub fn enable_life(
        &mut self,
        net: &Network,
        places: Arc<eo_data::places::PlaceIndex>,
        stalls: StallRegistry,
        venues: VenueRegistry,
        resident_count: usize,
    ) {
        let mut life = LifeSim::new(self.cfg.seed_int, places, stalls, venues);
        life.enable_routines = self.cfg.npc_routines;
        life.enable_vehicles = self.cfg.npc_vehicles;
        life.enable_social = self.cfg.npc_social;
        life.enable_supermarket = self.cfg.supermarket;
        life.enable_district_streaming = self.cfg.npc_routines;
        life.enable_dogs = self.cfg.npc_dogs;
        life.enable_behavior = self.cfg.npc_behavior;
        life.enable_stories = self.cfg.npc_stories;
        life.set_raw_dialogue(self.cfg.npc_raw_dialogue);
        life.rain_intensity = self.cfg.rain_intensity;
        if resident_count > 0 {
            life.populate_near(net, [self.focus.x, self.focus.z], 400.0, resident_count, self.cfg.hour);
        }
        self.life = Some(life);
    }

    /// Install a caller-constructed `LifeSim` directly (for custom scenes or tests).
    pub fn install_life(&mut self, life: LifeSim) {
        self.life = Some(life);
    }

    /// Update precipitation intensity (`0..=1`) for umbrellas and weather-aware routines.
    pub fn set_rain_intensity(&mut self, rain: f32) {
        self.cfg.rain_intensity = rain.clamp(0.0, 1.0);
        if let Some(life) = &mut self.life {
            life.rain_intensity = self.cfg.rain_intensity;
        }
    }

    /// Update player world position `[x, y, z]` for venue sliding doors and NPC look-at.
    pub fn set_player_pos(&mut self, pos: Option<[f64; 3]>) {
        if let Some(life) = &mut self.life {
            life.player_pos = pos;
        }
    }

    /// (`--npc-behavior`) Provide explicit player position, velocity (m/s), and look yaw (radians)
    /// to the 1.5 s kinematic intent predictor.
    pub fn set_player_kinematics(&mut self, pos: [f64; 3], vel: [f64; 3], look_yaw: f64) {
        if let Some(life) = &mut self.life {
            life.set_player_kinematics(pos, vel, look_yaw);
        }
    }

    /// (`--npc-raw-dialogue`) Toggle the spoken street dialogue register (`Everyday` vs `RawStreet`).
    pub fn set_npc_raw_dialogue(&mut self, on: bool) {
        self.cfg.npc_raw_dialogue = on;
        if let Some(life) = &mut self.life {
            life.set_raw_dialogue(on);
        }
    }

    /// Currently claimed (reserved/occupied) parking stall IDs so static `eo-props` parked cars skip them.
    pub fn claimed_parking_stalls(&self) -> Option<&HashSet<StallId>> {
        self.life.as_ref().map(|l| l.stalls.claimed_stall_ids())
    }

    /// Current sliding-door open fraction `[0, 1]` of the walkable supermarket venue (0 without one).
    pub fn supermarket_door_open(&self) -> f32 {
        self.life.as_ref().map_or(0.0, |l| l.venue_door_open(BAY_MARKET_BUILDING_ID))
    }

    /// (`--npc-interact`) Apply a player's action: a car taken (a resident's through its
    /// `LifeSim`, else a traffic car leaves the fleet; witnesses within 22 m react when
    /// the residents' social life runs), a walker bumped, a horn sounded.
    pub fn apply_command(&mut self, _net: &Network, cmd: SimCommand, time: f64) {
        match cmd {
            SimCommand::Greet { walker_id, player_pos } => {
                if let Some(life) = &mut self.life {
                    if life.enable_behavior {
                        life.player_wave_at(walker_id, player_pos, time);
                    } else {
                        let id = life.citizens.iter().find(|c| c.walker_id == walker_id).map_or(walker_id, |c| c.id);
                        life.social.greet(id, player_pos, time);
                    }
                }
            }
            SimCommand::TakeOccupied {key, player_pos, player_yaw} => {
                let vehicle_id = if key >> 63 == 0 { key as u32 } else { ID_NONE };
                let owner = self.life.as_ref().and_then(|life| life.citizens.iter().find(|c|
                    c.owned_car.as_ref().is_some_and(|car| car.vehicle_id == vehicle_id)).map(|c| c.id));
                self.apply_command(_net, SimCommand::StealVehicle {vehicle_id, player_pos, player_yaw}, time);
                if let Some(life) = &mut self.life { life.hold_driver(key, owner); }
            }
            SimCommand::DriverLanded {key,feet,player_pos} => {
                if let Some(life) = &mut self.life {life.land_driver(key,feet,player_pos);}
            }
            SimCommand::StealVehicle { vehicle_id, player_pos, player_yaw: _ } => {
                let ambient_witnesses: Vec<u32> = self
                    .crowd
                    .walkers
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| geom::hypot(self.crowd.x[i] - player_pos[0], self.crowd.z[i] - player_pos[2]) <= 22.0)
                    .map(|(_, w)| w.key)
                    .collect();
                let mut stole_resident = false;
                if let Some(life) = &mut self.life {
                    if vehicle_id != ID_NONE && life.steal_vehicle(vehicle_id, player_pos, time).is_some() {
                        stole_resident = true;
                        if !ambient_witnesses.is_empty() {
                            life.social.record_car_theft(None, false, &ambient_witnesses, player_pos, time);
                        }
                    }
                }
                if !stole_resident {
                    if vehicle_id != ID_NONE {
                        let _ = self.fleet.remove_by_id(vehicle_id);
                    }
                    if let Some(life) = &mut self.life {
                        let mut witnesses = ambient_witnesses;
                        for c in &life.citizens {
                            if c.materialized && geom::hypot(c.pos[0] - player_pos[0], c.pos[1] - player_pos[2]) <= 22.0 {
                                witnesses.push(c.id);
                            }
                        }
                        if !witnesses.is_empty() {
                            life.social.record_car_theft(None, false, &witnesses, player_pos, time);
                        }
                    }
                }
            }
            SimCommand::RemoveVehicle { vehicle_id } => {
                let owned = self.life.as_ref().is_some_and(|life| life.citizens.iter().any(|c| c.owned_car.as_ref().is_some_and(|car| car.vehicle_id == vehicle_id)));
                if !owned && vehicle_id != ID_NONE {
                    let _ = self.fleet.remove_by_id(vehicle_id);
                }
            }
            SimCommand::BumpNpc { walker_id, player_pos, impulse_speed } => {
                if let Some(life) = &mut self.life {
                    life.bump_walker(walker_id, player_pos, impulse_speed, time);
                }
            }
            SimCommand::PlayerHonk { pos } => {
                if let Some(life) = &mut self.life {
                    life.player_honk(pos, time);
                }
            }
            SimCommand::ShoveNpc { walker_id, player_pos, player_yaw } => {
                if let Some(life) = &mut self.life {
                    let _ = life.player_shove(walker_id, player_pos, player_yaw, time);
                }
            }
            SimCommand::StrikeNpc { walker_id, player_pos, player_yaw } => {
                if let Some(life) = &mut self.life {
                    let _ = life.player_strike(walker_id, player_pos, player_yaw, time);
                }
            }
            SimCommand::AttemptCarjack { vehicle_id, player_pos, player_yaw, player_armed } => {
                if let Some(life) = &mut self.life {
                    if life.enable_stories {
                        let _ = life.player_attempt_carjack(
                            vehicle_id,
                            player_pos,
                            player_yaw,
                            player_armed,
                            time,
                        );
                    }
                }
            }
            SimCommand::RobStore { venue_id, player_pos, player_armed } => {
                if let Some(life) = &mut self.life {
                    let _ = life.player_rob_store(venue_id, player_pos, player_armed, time);
                }
            }
            SimCommand::BrandishWeapon { player_pos, player_yaw } => {
                if let Some(life) = &mut self.life {
                    let _ = life.player_brandish_weapon(player_pos, player_yaw, time);
                }
            }
        }
    }

    /// Pin a citizen so they remain materialized continuously without recycling.
    pub fn pin_citizen(&mut self, citizen_id: CitizenId) {
        if let Some(life) = &mut self.life {
            life.pin_citizen(citizen_id);
        }
    }

    /// World position `[x, y, z]` of a persistent citizen, if present.
    pub fn citizen_pos(&self, citizen_id: CitizenId) -> Option<[f64; 3]> {
        self.life.as_ref().and_then(|l| l.citizen_pos(citizen_id))
    }

    /// (`--busy-streets`) Put riders in the bike lanes about the focus, at
    /// `BIKES_PER_KM`; the car pool alone leaves them empty.
    fn spawn_bikes(&mut self, net: &Network) {
        if !self.cfg.bikes {
            return;
        }
        let radius = self.cfg.spawn_radius.unwrap_or(f64::INFINITY);
        let near = self.cfg.spawn_radius.map(|r| ([self.focus.x, self.focus.z], r));
        let mut rng = Mulberry32::new(self.cfg.seed_int.wrapping_add(0xb1ce) ^ self.id.wrapping_mul(0x9e37_79b9));
        let mut due = 0.0;
        let lanes: Vec<LaneId> = net.alive_lanes().filter(|&l| net.lanes[l as usize].role == geom::LaneRole::BikeOnly).collect();
        for l in lanes {
            let lane = &net.lanes[l as usize];
            if !lane.pts.iter().any(|p| (p[0] - self.focus.x).hypot(p[1] - self.focus.z) < radius) {
                continue;
            }
            due += lane.length * BIKES_PER_KM / 1000.0;
            let riding = self.fleet.cars.iter().filter(|c| c.lane == l).count();
            for _ in riding..due.floor() as usize {
                let _ = self.fleet.spawn_as(Some(crate::output::KIND_BICYCLE as u8), net, &[l], &mut rng, self.cfg.seed_int, near);
            }
            due = due.fract();
        }
    }

    fn spawn_fleet(&mut self, net: &Network) {
        let near = self.cfg.spawn_radius.map(|radius| ([self.focus.x, self.focus.z], radius));
        let lanes: Vec<LaneId> = match self.cfg.spawn_radius {
            None => {
                let open: Vec<LaneId> = net
                    .alive_lanes()
                    .filter(|&l| {
                        let lane = &net.lanes[l as usize];
                        !lane.terminus
                            && lane.links.iter().any(|k| k.drivable && !net.lanes[k.to as usize].terminus)
                    })
                    .collect();
                if !open.is_empty() {
                    open
                } else {
                    let non_term: Vec<LaneId> = net
                        .alive_lanes()
                        .filter(|&l| !net.lanes[l as usize].terminus)
                        .collect();
                    if !non_term.is_empty() { non_term } else { net.alive_lanes().collect() }
                }
            }
            Some(radius) => {
                let near_open: Vec<LaneId> = net
                    .alive_lanes()
                    .filter(|&l| {
                        let lane = &net.lanes[l as usize];
                        lane.alive
                            && !lane.terminus
                            && geom::dist_to_polyline(&lane.pts, self.focus.x, self.focus.z) <= radius
                            && lane.length > 8.0
                    })
                    .collect();
                let continuing: Vec<LaneId> = near_open
                    .iter()
                    .copied()
                    .filter(|&l| {
                        net.lanes[l as usize]
                            .links
                            .iter()
                            .any(|k| k.drivable && !net.lanes[k.to as usize].terminus)
                    })
                    .collect();
                if !continuing.is_empty() { continuing } else { near_open }
            }
        };
        if let Some(t) = self.cfg.traffic {
            // (`--car-density`) the JS pool first, put down exactly as without
            // the density (the same lanes and the same draws: the same cars where
            // they were), then on each lane the cars its street class carries
            // beyond the pool's cars on it, from a stream of draws of their own:
            // a lane drawn by its shortfall (the list holds it once for every
            // twentieth of a car), the extras the shortfalls' sum (at most the
            // pool). A busy hour fills every street to its density; a quiet one
            // still fills an arterial the pool's even spread left short.
            for _ in 0..VEHICLE_POOL.min(self.cfg.vehicle_pool) {
                let _ = self.fleet.spawn_near(net, &lanes, &mut self.car_rng, self.cfg.seed_int, near);
            }
            let focus = [self.focus.x, self.focus.z];
            let mut on_lane: std::collections::HashMap<LaneId, f64> = std::collections::HashMap::new();
            for c in &self.fleet.cars {
                *on_lane.entry(c.lane).or_insert(0.0) += 1.0;
            }
            let mut extra = Mulberry32::new(self.cfg.seed_int.wrapping_add(77).wrapping_add(self.id.wrapping_mul(0x9e37_79b9)) ^ DENSE_EXTRA_SEED);
            // (`--busy-streets`) a crooked block's queue is put down first, on
            // top of the pool: the shared extras would leave it a car or two.
            let mut queued = 0;
            if t.scenic {
                for &l in &lanes {
                    let lane = &net.lanes[l as usize];
                    if !is_crooked(&lane.highway, &lane.pts) {
                        continue;
                    }
                    let want = (t.lane_cars(lane, focus) - on_lane.get(&l).copied().unwrap_or(0.0)).round().max(0.0) as usize;
                    for _ in 0..want {
                        queued += usize::from(self.fleet.spawn_near(net, &[l], &mut extra, self.cfg.seed_int, near));
                    }
                    on_lane.insert(l, f64::INFINITY);
                }
            }
            let mut weighted = vec![];
            let mut short = 0.0;
            for &l in &lanes {
                let n = t.lane_cars(&net.lanes[l as usize], focus) - on_lane.get(&l).copied().unwrap_or(0.0);
                if n > 0.0 {
                    short += n;
                    for _ in 0..(n * 20.0).round() as usize {
                        weighted.push(l);
                    }
                }
            }
            let count = (self.fleet.len() + short.round() as usize).min(self.cfg.vehicle_pool + queued);
            for _ in self.fleet.len()..count {
                let _ = self.fleet.spawn_near(net, &weighted, &mut extra, self.cfg.seed_int, near);
            }
            self.spawn_bikes(net);
            if near.is_none() {
                self.fleet.separate(net);
            }
            return;
        }
        for _ in 0..self.cfg.vehicle_pool {
            if !self.fleet.spawn_near(net, &lanes, &mut self.car_rng, self.cfg.seed_int, near) {
                continue;
            }
        }
        self.spawn_bikes(net);
        if near.is_none() {
            self.fleet.separate(net);
        }
    }

    /// (`--npc-life`) Evaluate whether a live refill spawn point `(x, z)` is hidden from the camera:
    /// - Occluded behind a building wall (`net.occluded_2d`): admitted down to 24 m so walkers
    ///   emerge naturally from around building corners and side streets.
    /// - Open sightline outside the ±68° forward cone: admitted beyond 36 m.
    /// - Open sightline inside the ±68° forward cone: pushed past 115 m (or 132 m during the
    ///   early `prefer_hidden` pass so around-the-corner and off-camera spawns are preferred).
    fn smart_spawn_admitted(
        &self,
        net: &Network,
        focus: geom::P2,
        x: f64,
        z: f64,
        dist: f64,
        pop_in_guard_m: f64,
        in_shot_guard_m: f64,
        prefer_hidden: bool,
    ) -> bool {
        let occluded = net.occluded_2d(focus, [x, z]);
        if occluded {
            return dist >= pop_in_guard_m.max(24.0);
        }
        let in_cone = if self.focus.yaw.is_finite() && dist > 1e-3 {
            let c = ((x - focus[0]) * self.focus.yaw.sin() + (z - focus[1]) * self.focus.yaw.cos()) / dist;
            c >= 68.0_f64.to_radians().cos()
        } else {
            false
        };
        if !in_cone {
            return dist >= pop_in_guard_m.max(36.0);
        }
        let far_guard = in_shot_guard_m.max(if prefer_hidden { 132.0 } else { 115.0 });
        dist >= far_guard
    }

    /// (`--npc-life`) Preferred walking direction (+1 / -1 along `fw`) biasing outer-ring spawns
    /// (`dist >= 42 m`) to walk *inward* toward the player's active block instead of immediately
    /// walking out into the despawn ring.
    fn inward_dir_bias(fw: &crate::network::Footway, arc: f64, focus: geom::P2, dist: f64) -> Option<i8> {
        if dist < 42.0 {
            return None;
        }
        let (x, z, tx, tz, _) = geom::at_arc(&fw.pts, &fw.cum, arc);
        let dot = tx * (focus[0] - x) + tz * (focus[1] - z);
        if dot.abs() > 0.15 * dist {
            Some(if dot > 0.0 { 1 } else { -1 })
        } else {
            None
        }
    }

    /// Assign disjoint keys for future births. Existing walkers keep their keys on handoff.
    pub fn set_walker_key_range(&mut self, keys: std::ops::Range<u32>) {
        assert!(!keys.is_empty());
        self.crowd.next_key = keys.start;
        self.walker_key_end = Some(keys.end);
    }

    /// One group of ambient walkers (`spawnAmbientCrowd`'s inner body).
    fn spawn_group(&mut self, net: &Network, footway: FootwayId, base_arc: Option<f64>) -> usize {
        self.spawn_group_directed(net, footway, base_arc, None)
    }

    fn spawn_group_directed(&mut self, net: &Network, footway: FootwayId, base_arc: Option<f64>, dir_bias: Option<i8>) -> usize {
        let rng = &mut self.walker_rng;
        let f = &net.footways[footway as usize];
        let total = f.length;
        let [lo, hi] = [f.ends[0].kerb_trim, total - f.ends[1].kerb_trim];
        if lo >= hi {
            return 0;
        }
        let first = self.crowd.walkers.len();
        let role = f.activity.role;
        let on_platform = role == WalkwayRole::TransitPlatform;
        let on_counter = role == WalkwayRole::MarketCounter;
        let on_mezzanine = role == WalkwayRole::MezzanineGallery;
        let as_group = rng.next_f64() < GROUP_SHARE;
        let members = if as_group {
            let max_m = if on_platform || on_counter || on_mezzanine { 2 } else { GROUP_SIZE[1] };
            max_m.min(GROUP_SIZE[0] + (rng.next_f64() * (GROUP_SIZE[1] - GROUP_SIZE[0] + 1) as f64) as u32)
        } else {
            1
        };
        // Even a blocked placement consumes keys. Check the entire party before
        // creating its first walker, and retire any tail too short for it.
        if let Some(end) = self.walker_key_end
            && members > end.saturating_sub(self.crowd.next_key)
        {
            self.crowd.next_key = end;
            return 0;
        }
        let dir_roll = rng.next_f64();
        let dir: i8 = match dir_bias {
            Some(prefer) if prefer != 0 => if dir_roll < 0.82 { prefer } else { -prefer },
            _ => if dir_roll < 0.5 { 1 } else { -1 },
        };
        // Keep the sampled fraction of the usable walk. Clamping every
        // sample from a trimmed approach to its kerb bunches walkers there.
        let fraction = base_arc.map_or_else(|| rng.next_f64(), |arc| (arc / total).clamp(0.0, 1.0));
        let base = lo + (hi - lo) * fraction;
        let _ = base_arc.is_some() || true;
        let speed = pedestrian_cruise_speed(rng.next_f64());
        let side = f.road_side as f64;
        for m in 0..members {
            let raw_lateral = if members > 1 {
                ((m as f64 - (members - 1) as f64 / 2.0) * 0.38 + rng.next_f64() * 0.14) * side
            } else {
                (rng.next_f64() * 0.90 - 0.38) * side
            };
            let lateral = match role {
                WalkwayRole::TransitPlatform => {
                    (raw_lateral * 0.25).clamp(-PLATFORM_LATERAL_LIMIT_M, PLATFORM_LATERAL_LIMIT_M)
                }
                WalkwayRole::MarketCounter => {
                    (raw_lateral * 0.45).clamp(-MARKET_COUNTER_LATERAL_LIMIT_M, MARKET_COUNTER_LATERAL_LIMIT_M)
                }
                WalkwayRole::MezzanineGallery => {
                    (raw_lateral * 0.40).clamp(-MEZZANINE_LATERAL_LIMIT_M, MEZZANINE_LATERAL_LIMIT_M)
                }
                WalkwayRole::ScenicWaterfront => {
                    (raw_lateral * 1.45).clamp(-WATERFRONT_LATERAL_LIMIT_M, WATERFRONT_LATERAL_LIMIT_M)
                }
                WalkwayRole::Standard | WalkwayRole::CivicMarketplace => raw_lateral,
            };
            let solo = if as_group { None } else { Some(rng.next_f64()) };
            let _cadence = rng.next_f64();
            let gait = rng.next_f64() * 6.28;
            let _bob = rng.next_f64();
            let mut walker_speed = match solo {
                Some(u) => solo_cruise_speed(speed, u),
                None => speed,
            };
            if on_mezzanine {
                walker_speed = (walker_speed * 0.88).clamp(PED_CRUISE_MIN, 1.35);
            }
            let s = js_clamp(base + (m as f64 - (members - 1) as f64 / 2.0) * 0.9, lo, hi);
            let key = self.crowd.next_key;
            self.crowd.next_key += 1;
            let may_jog = !WALKER_MANNERS.load(std::sync::atomic::Ordering::Relaxed)
                || matches!(role, WalkwayRole::Standard | WalkwayRole::ScenicWaterfront) && !f.activity.hall;
            if self.cfg.joggers && !as_group && !on_mezzanine && may_jog {
                let jr = crate::rng::keyed_random(&format!("ambient-{key}"), "jogger");
                if jr < 0.06 {
                    walker_speed = 2.55 + (jr / 0.06) * 0.70;
                }
            }
            // (`--people-loose`) a lane of its own across the whole walk, not
            // the 0.9 m about the walking line.
            let lateral = if self.cfg.loose && !as_group {
                let limit = match role {
                    WalkwayRole::Standard | WalkwayRole::CivicMarketplace => WALKER_LATERAL_LIMIT_M - 0.05,
                    WalkwayRole::ScenicWaterfront => WATERFRONT_LATERAL_LIMIT_M - 0.05,
                    _ => 0.0,
                };
                if limit > 0.0 { (2.0 * crate::rng::walker_draw_salt(key, "loose-lat") - 1.0) * limit } else { lateral }
            } else {
                lateral
            };
            self.crowd.push(Walker::new(key, footway, s, dir, walker_speed, lateral, f.road_side, as_group, gait));
        }
        // (`--people-groups`) the group keeps together: its first member leads
        // from the group's middle (its station and mean lateral), the others
        // keep their places about it (`Crowd::keep_parties`).
        if self.cfg.groups && members > 1 {
            let leader = self.crowd.walkers[first].key;
            let mean = self.crowd.walkers[first..].iter().map(|w| w.lateral).sum::<f64>() / members as f64;
            // On wide waterfront piers & public marketplace concourses (leaving `Standard` bit-identical),
            // give each social party a deterministic lateral lane anchor across the walkway width so
            // consecutive couples/families pass naturally instead of lining up dead-center shoulder-to-shoulder.
            let party_lat = match role {
                WalkwayRole::ScenicWaterfront => {
                    let spread = (crate::rng::walker_draw_salt(leader, "wf-lat") * 2.0 - 1.0) * 1.05;
                    (mean * 0.35 + spread).clamp(-WATERFRONT_LATERAL_LIMIT_M + 0.18, WATERFRONT_LATERAL_LIMIT_M - 0.18)
                }
                WalkwayRole::CivicMarketplace => {
                    let spread = (crate::rng::walker_draw_salt(leader, "mkt-lat") * 2.0 - 1.0) * 0.48;
                    (mean + spread).clamp(-WALKER_LATERAL_LIMIT_M + 0.18, WALKER_LATERAL_LIMIT_M - 0.18)
                }
                WalkwayRole::MarketCounter => {
                    mean.clamp(-MARKET_COUNTER_LATERAL_LIMIT_M + 0.10, MARKET_COUNTER_LATERAL_LIMIT_M - 0.10)
                }
                WalkwayRole::MezzanineGallery => {
                    mean.clamp(-MEZZANINE_LATERAL_LIMIT_M + 0.08, MEZZANINE_LATERAL_LIMIT_M - 0.08)
                }
                // (`--people-loose`) a party's own lane, not the walk's middle.
                WalkwayRole::Standard if self.cfg.loose => {
                    (2.0 * crate::rng::walker_draw_salt(leader, "loose-lane") - 1.0) * (WALKER_LATERAL_LIMIT_M - 0.45)
                }
                WalkwayRole::Standard | WalkwayRole::TransitPlatform => mean,
            };
            self.crowd.walkers[first].s = base;
            self.crowd.walkers[first].lateral = party_lat;
            for (k, w) in self.crowd.walkers[first..].iter_mut().enumerate() {
                w.party = Some(crate::pedestrians::Party { leader, slot: k as u8, size: members as u8, at: [f64::NAN; 2], frame: f64::NAN, yaw: f64::NAN });
            }
        }
        // Admit the whole group only when its actual spawn poses are clear.
        // A kerb trim can move the nominal spawn right up to a queued car.
        if f.activity.deck_height_m <= 1.5 && self.crowd.walkers[first..].iter().any(|w| {
            let [x, z] = crate::pedestrians::position_at(net, w, w.s.clamp(lo, hi));
            let blocked = |cx: f64, cz: f64, yaw, length: f64, width: f64| {
                (cx - x).hypot(cz - z) <= (length + width) / 2.0 + PERSON_CAPSULE_R_M
                    && geom::obb_clearance(x, z, (cx, cz, yaw, length, width)) < PERSON_CAPSULE_R_M
            };
            let observed = |car: crate::vehicles::TrafficObstacle| {
                car.level == 0 && blocked(car.pos[0], car.pos[1], car.yaw, car.length, car.width)
            };
            self.fleet.cars.iter().enumerate().any(|(i, car)| {
                self.fleet.level[i] == 0
                    && blocked(self.fleet.x[i], self.fleet.z[i], self.fleet.yaw[i], car.len, car.wid)
                    && !self.traffic_observations.iter().any(|o| o.fleet_id == Some(car.id))
            }) || self.traffic_obstacle.is_some_and(observed)
                || self.traffic_observations.iter().any(|o| observed(o.obstacle))
        }) {
            self.crowd.walkers.truncate(first);
            self.crowd.x.truncate(first);
            self.crowd.z.truncate(first);
            return 0;
        }
        self.crowd.stats.spawned += u64::from(members);
        members as usize
    }

    /// `spawnAmbientCrowd`: `n` walkers on footways weighted by street class.
    fn spawn_pool(&mut self, net: &Network, n: usize) {
        let ids: Vec<FootwayId> = net.alive_footways().filter(|&f| net.footways[f as usize].length >= 4.0).collect();
        if ids.is_empty() {
            return;
        }
        let mut cumulative = Vec::with_capacity(ids.len());
        let mut running = 0.0;
        for &f in &ids {
            running += net.footways[f as usize].weight;
            cumulative.push(running);
        }
        let mut guard = 0;
        while self.crowd.walkers.len() < n && guard < n * 6 {
            guard += 1;
            let t = self.walker_rng.next_f64() * running;
            let k = cumulative.partition_point(|&c| c < t).min(ids.len() - 1);
            self.spawn_group(net, ids[k], None);
        }
        self.crowd.walkers.truncate(n);
        self.crowd.x.truncate(n);
        self.crowd.z.truncate(n);
        self.crowd.refresh_positions(net);
    }

    /// Would a point be on camera? A cone and the draw horizon (the JS adds an occlusion probe).
    pub fn visible(&self, x: f64, z: f64) -> bool {
        if let Some(vs) = &self.viewers {
            // a shared region: seen by any viewer.
            return vs.iter().any(|f| visible_from(f, self.cfg.draw_horizon, self.cfg.view_half_angle, x, z));
        }
        let f = &self.focus;
        let (dx, dz) = (x - f.x, z - f.z);
        let d = geom::hypot(dx, dz);
        if d > self.cfg.draw_horizon + 14.0 {
            return false;
        }
        if !f.yaw.is_finite() {
            return d < self.cfg.draw_horizon;
        }
        if d < 1e-3 {
            return true;
        }
        (dx * f.yaw.sin() + dz * f.yaw.cos()) / d >= self.cfg.view_half_angle.cos()
    }

    /// `updateLocalLife` + `recycleCarsNearFocus`.
    fn local_life(&mut self, net: &Network, dt: f64, hour: f64) {
        if !self.cfg.local_life {
            return;
        }
        self.local_timer -= dt;
        let focus = [self.focus.x, self.focus.z];
        let moved = self.local_focus.is_none_or(|f| geom::hypot(focus[0] - f[0], focus[1] - f[1]) >= LOCAL_FOCUS_SHIFT);
        if !moved && self.local_timer > 0.0 {
            return;
        }
        self.local_timer = 1.0;
        self.local_focus = Some(focus);
        self.stats.focus_updates += 1;
        let footfall = hour_footfall(hour);
        let mut car_target = crate::standards::js_round(LOCAL_CAR_TARGET * (0.55 + 0.45 * footfall)) as usize;
        if let Some(t) = self.cfg.traffic {
            // (`--car-density`) the cars the streets within the local radius carry, at most four fifths of the fleet
            let mut ids: Vec<LaneId> = net.tiles_near(focus[0], focus[1], LOCAL_LIFE_RADIUS).flat_map(|tile| tile.lanes.iter().copied()).collect();
            ids.sort_unstable();
            ids.dedup();
            let near = TrafficDensity { radius_m: LOCAL_LIFE_RADIUS, ..t };
            let n: f64 = ids.iter().map(|&l| &net.lanes[l as usize]).filter(|lane| lane.alive).map(|lane| near.lane_cars(lane, focus)).sum();
            car_target = (n.round() as usize).min(self.fleet.len() * 4 / 5).max(car_target.min(self.fleet.len()));
        }
        let n = self.fleet.len();
        let mut local = 0;
        for i in 0..n {
            let (x, z) = (self.fleet.x[i], self.fleet.z[i]);
            if geom::hypot(x - focus[0], z - focus[1]) <= LOCAL_LIFE_RADIUS {
                local += 1;
            }
        }
        let needed = car_target.saturating_sub(local);
        if needed == 0 {
            return;
        }
        // Placements: lanes of the ordinary classes with a landing point inside 112 m.
        let spread = self.cfg.recycle_spread;
        recycle_placements(net, focus, LOCAL_LIFE_RADIUS - 8.0, spread, &mut self.placements);
        if self.placements.is_empty() {
            return;
        }
        // Prefer lanes that do not dead-end at the very next junction whenever continuing exits exist.
        if self.placements.iter().any(|&(_, l, _)| {
            net.lanes[l as usize]
                .links
                .iter()
                .any(|k| k.drivable && !net.lanes[k.to as usize].terminus)
        }) {
            self.placements.retain(|&(_, l, _)| {
                net.lanes[l as usize]
                    .links
                    .iter()
                    .any(|k| k.drivable && !net.lanes[k.to as usize].terminus)
            });
        }
        self.donors.clear();
        for i in 0..n {
            let (x, z) = (self.fleet.x[i], self.fleet.z[i]);
            let d = geom::hypot(x - focus[0], z - focus[1]);
            if d >= LOCAL_RECYCLE_RADIUS && !self.visible(x, z) {
                self.donors.push((d, i));
            }
        }
        self.donors.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut placed = 0usize;
        for di in 0..needed.min(self.donors.len() + self.cfg.vehicle_pool.saturating_sub(n)) {
            let (car, grown) = if let Some(&(_, i)) = self.donors.get(di) {
                (i, false)
            } else {
                let lane = self.placements[(di * 7) % self.placements.len()].1;
                if !self.fleet.spawn(net, &[lane], &mut self.car_rng, self.cfg.seed_int) {
                    continue;
                }
                (self.fleet.len() - 1, true)
            };
            let landing = self.fleet.prepare_landing(net, car, (!grown).then_some(self.cfg.seed_int));
            let mut selected = None;
            let start = if spread { self.recycle_cursor } else { placed * 7 };
            for attempt in 0..self.placements.len() {
                let at = (start + attempt) % self.placements.len();
                let (_, lane_id, arc0) = self.placements[at];
                let lane = &net.lanes[lane_id as usize];
                let jitter = ((placed % 5) as f64 - 2.0) * 5.5;
                let preferred = if spread { (arc0 + jitter).min(recycle_fit_limit(lane)) } else { arc0 + jitter };
                let Some(arc) = landing.arc(lane, preferred) else { continue };
                let (x, z, _, _, _) = geom::at_arc(&lane.pts, &lane.cum, arc);
                if traffic_protected(&self.focus, self.cfg.draw_horizon, self.cfg.view_half_angle, x, z) {
                    continue;
                }
                if self.fleet.landing_blocked(net, lane_id, arc, landing) || landing.unfit(net, lane_id, arc, RECYCLE_LANDING_SPEED) {
                    continue;
                }
                if !self.crowd.traffic_landing_clear(landing.body(lane, arc), self.on_foot_player) {
                    continue;
                }
                selected = Some((lane_id, arc));
                if spread {
                    self.recycle_cursor = at + 1;
                }
                break;
            }
            let Some((lane, arc)) = selected else {
                if grown {
                    self.fleet.take(car);
                }
                continue;
            };
            let speed = 2.0 + self.car_rng.next_f64() * 2.5;
            if grown {
                self.fleet.place(net, car, lane, arc, speed);
                self.stats.cars_grown += 1;
            } else {
                self.fleet.replace(net, car, lane, arc, speed, self.cfg.seed_int);
                self.stats.car_recycles += 1;
            }
            placed += 1;
        }
    }

    /// The resident disc around the focus (life materializer scan/retire).
    fn bubble(&mut self, net: &Network, dt: f64, bubble: CrowdBubble) {
        let focus = [self.focus.x, self.focus.z];
        if let Some(last) = self.last_focus {
            if geom::hypot(focus[0] - last[0], focus[1] - last[1]) > bubble.radius_m {
                // A focus teleport is a cut: the street is rebuilt where the focus arrived.
                while !self.crowd.walkers.is_empty() {
                    self.crowd.remove(self.crowd.walkers.len() - 1);
                }
                self.cold_seed = true;
                self.scan_timer = f64::INFINITY;
                self.stats.focus_cuts += 1;
            }
        }
        self.last_focus = Some(focus);
        // Retire beyond the keep radius after a walker clears the road.
        let keep2 = bubble.keep_radius_m * bubble.keep_radius_m;
        let mut i = self.crowd.walkers.len();
        while i > 0 {
            i -= 1;
            let (dx, dz) = (self.crowd.x[i] - focus[0], self.crowd.z[i] - focus[1]);
            if dx * dx + dz * dz > keep2 && !self.crowd.walkers[i].crossing() {
                self.crowd.remove(i);
            }
        }
        self.scan_timer += dt;
        if self.scan_timer < SCAN_INTERVAL_S {
            return;
        }
        self.scan_timer = 0.0;
        let deficit = bubble.max_bodies.saturating_sub(self.crowd.walkers.len());
        if deficit == 0 {
            self.cold_seed = false;
            return;
        }
        // Candidate footways inside the disc.
        self.foot_scratch.clear();
        let mut running = 0.0;
        for t in net.tiles_near(focus[0], focus[1], bubble.radius_m) {
            for &f in &t.footways {
                let fw = &net.footways[f as usize];
                if !fw.alive || fw.length < 4.0 {
                    continue;
                }
                if geom::dist_to_polyline(&fw.pts, focus[0], focus[1]) > bubble.radius_m {
                    continue;
                }
                running += fw.weight;
                self.foot_scratch.push((f, running));
            }
        }
        if self.foot_scratch.is_empty() {
            return;
        }
        let cos_cone = IN_SHOT_HALF_ANGLE_RAD.cos();
        let smart_spawn = self.cfg.rich_life_enabled() || self.life.is_some();
        let max_attempts = if smart_spawn && !self.cold_seed { deficit * 12 } else { deficit * 4 };
        let prefer_hidden_until = (max_attempts * 3) / 4;
        let mut spawned = 0;
        let mut attempts = 0;
        while spawned < deficit && attempts < max_attempts {
            attempts += 1;
            let t = self.walker_rng.next_f64() * running;
            let k = self.foot_scratch.partition_point(|e| e.1 < t).min(self.foot_scratch.len() - 1);
            let f = self.foot_scratch[k].0;
            let fw = &net.footways[f as usize];
            let arc = self.walker_rng.next_f64() * fw.length;
            let (x, z, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, arc);
            let (dx, dz) = (x - focus[0], z - focus[1]);
            let d = geom::hypot(dx, dz);
            if d > bubble.radius_m {
                continue;
            }
            let dir_bias = if !self.cold_seed {
                if smart_spawn {
                    if !self.smart_spawn_admitted(
                        net,
                        focus,
                        x,
                        z,
                        d,
                        bubble.pop_in_guard_m,
                        bubble.in_shot_guard_m,
                        attempts <= prefer_hidden_until,
                    ) {
                        continue;
                    }
                    Self::inward_dir_bias(fw, arc, focus, d)
                } else {
                    if d < bubble.pop_in_guard_m {
                        continue;
                    }
                    if self.focus.yaw.is_finite() && d < bubble.in_shot_guard_m && d > 1e-3 {
                        let c = (dx * self.focus.yaw.sin() + dz * self.focus.yaw.cos()) / d;
                        if c >= cos_cone {
                            continue;
                        }
                    }
                    None
                }
            } else {
                None
            };
            let before = self.crowd.walkers.len();
            let members = self.spawn_group_directed(net, f, Some(arc), dir_bias);
            spawned += members;
            for w in before..self.crowd.walkers.len() {
                let (x, z) = {
                    let wk = &self.crowd.walkers[w];
                    let fw = &net.footways[wk.footway as usize];
                    let (x, z, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, wk.s);
                    (x, z)
                };
                self.crowd.x[w] = x;
                self.crowd.z[w] = z;
            }
        }
        while self.crowd.walkers.len() > bubble.max_bodies {
            let last = self.crowd.walkers.len() - 1;
            self.crowd.remove(last);
            self.crowd.stats.spawned -= 1;
            self.crowd.stats.retired -= 1;
        }
        self.cold_seed = false;
    }

    /// What the disc holds (`--crowd`): footways and their length inside
    /// it, their length-weighted mean activity and class weight, and the
    /// people they hold at `hour` (every footway's density over its length
    /// inside the disc, before the body budget).
    pub fn crowd_census(&self, net: &Network, d: CrowdDensity, hour: f64) -> CrowdCensus {
        let focus = [self.focus.x, self.focus.z];
        let mut c = CrowdCensus::default();
        let scenic = if d.busy { visitor_zones(net, focus, d.radius_m) } else { Vec::new() };
        let mut seen = std::collections::HashSet::new();
        for t in net.tiles_near(focus[0], focus[1], d.radius_m) {
            for &f in &t.footways {
                let fw = &net.footways[f as usize];
                if !fw.alive || fw.length < 4.0 || !seen.insert(f) {
                    continue;
                }
                let inside = geom::length_in_disc(&fw.pts, focus, d.radius_m);
                if inside <= 0.0 {
                    continue;
                }
                c.footways += 1;
                c.length_m += inside;
                c.shops += fw.activity.shops as f64 * inside;
                c.night += fw.activity.night as f64 * inside;
                c.storeys += fw.activity.storeys as f64 * inside;
                c.class_weight += fw.weight * inside;
                c.people += walk_people(fw, hour, d, inside, &scenic).0;
            }
        }
        if c.length_m > 0.0 {
            for v in [&mut c.shops, &mut c.night, &mut c.storeys, &mut c.class_weight] {
                *v /= c.length_m;
            }
        }
        c
    }

    /// The resident disc by place and hour (`--crowd`; `bubble`'s rules with
    /// the body count each footway's density gives in place of a fixed one):
    /// a focus that jumps further than the disc is a cut and the street is
    /// rebuilt from scratch (every footway in the disc filled, in shot too);
    /// after that the disc is refilled on the materializer's scan, off shot
    /// beyond the pop-in guard or in shot beyond the in-shot guard, each
    /// footway in proportion to the people it holds inside the disc.
    fn density_bubble(&mut self, net: &Network, dt: f64, d: CrowdDensity, hour: f64) {
        let focus = [self.focus.x, self.focus.z];
        if let Some(last) = self.last_focus {
            if geom::hypot(focus[0] - last[0], focus[1] - last[1]) > d.radius_m {
                while !self.crowd.walkers.is_empty() {
                    self.crowd.remove(self.crowd.walkers.len() - 1);
                }
                self.cold_seed = true;
                self.scan_timer = f64::INFINITY;
                self.stats.focus_cuts += 1;
            }
        }
        self.last_focus = Some(focus);
        let keep2 = d.keep_radius_m * d.keep_radius_m;
        let mut i = self.crowd.walkers.len();
        while i > 0 {
            i -= 1;
            let (dx, dz) = (self.crowd.x[i] - focus[0], self.crowd.z[i] - focus[1]);
            if dx * dx + dz * dz > keep2 && !self.crowd.walkers[i].crossing() {
                self.crowd.remove(i);
            }
        }
        self.scan_timer += dt;
        if self.scan_timer < SCAN_INTERVAL_S {
            return;
        }
        self.scan_timer = 0.0;
        // Candidate footways inside the disc, each weighted by the people it holds there.
        let scenic = if d.busy { visitor_zones(net, focus, d.radius_m) } else { Vec::new() };
        self.foot_scratch.clear();
        let mut running = 0.0;
        // what the walks would hold without `busy`.
        let mut unbusy = 0.0;
        for t in net.tiles_near(focus[0], focus[1], d.radius_m) {
            for &f in &t.footways {
                let fw = &net.footways[f as usize];
                if !fw.alive || fw.length < 4.0 {
                    continue;
                }
                let inside = geom::length_in_disc(&fw.pts, focus, d.radius_m);
                if inside <= 0.0 {
                    continue;
                }
                let (people, plain) = walk_people(fw, hour, d, inside, &scenic);
                unbusy += plain;
                if people <= 0.0 {
                    continue;
                }
                running += people;
                self.foot_scratch.push((f, running));
            }
        }
        // (`busy`) the budget grows as the demand did, so that no walk gets
        // fewer than before because another got more.
        let grown = if unbusy > 0.0 { (running / unbusy).clamp(1.0, 2.5) } else { 1.0 };
        let target = (crate::standards::js_round(running) as usize).min((d.max_bodies as f64 * grown) as usize);
        let deficit = target.saturating_sub(self.crowd.walkers.len());
        if deficit == 0 || self.foot_scratch.is_empty() {
            self.cold_seed = false;
            return;
        }
        let cos_cone = IN_SHOT_HALF_ANGLE_RAD.cos();
        let smart_spawn = self.cfg.rich_life_enabled() || self.life.is_some();
        let max_attempts = if smart_spawn && !self.cold_seed { deficit * 14 } else { deficit * 8 };
        let prefer_hidden_until = (max_attempts * 3) / 4;
        // When cold-seeding a scene that contains semantic walkways (boarding islands, waterfront
        // piers, artisan stall counters, elevated 2F mezzanine galleries), use an R1 golden-ratio
        // low-discrepancy sequence across `[0, running)` so every prefix hits every activity zone
        // within ±1 group of its exact expectation (zero Poisson voids, zero tail cutoff), while
        // pure `Standard` scenes preserve bit-identical IID draws.
        const PHI_CONJ: f64 = 0.618_033_988_749_894_9;
        let has_semantic_roles = self.cold_seed
            && self.foot_scratch.iter().any(|&(f, _)| net.footways[f as usize].activity.role != WalkwayRole::Standard);
        let r1_offset = if has_semantic_roles { self.walker_rng.next_f64() } else { 0.0 };
        let mut r1_idx = 0usize;
        let mut spawned = 0;
        let mut attempts = 0;
        while spawned < deficit && attempts < max_attempts {
            attempts += 1;
            let t = if has_semantic_roles {
                let u = (r1_offset + (r1_idx as f64) * PHI_CONJ).fract();
                r1_idx += 1;
                u * running
            } else {
                self.walker_rng.next_f64() * running
            };
            let k = self.foot_scratch.partition_point(|e| e.1 < t).min(self.foot_scratch.len() - 1);
            let f = self.foot_scratch[k].0;
            let fw = &net.footways[f as usize];
            let arc = self.walker_rng.next_f64() * fw.length;
            let (x, z, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, arc);
            let (dx, dz) = (x - focus[0], z - focus[1]);
            let dist = geom::hypot(dx, dz);
            if dist > d.radius_m {
                continue;
            }
            let dir_bias = if !self.cold_seed {
                if smart_spawn {
                    if !self.smart_spawn_admitted(
                        net,
                        focus,
                        x,
                        z,
                        dist,
                        d.pop_in_guard_m,
                        d.in_shot_guard_m,
                        attempts <= prefer_hidden_until,
                    ) {
                        continue;
                    }
                    Self::inward_dir_bias(fw, arc, focus, dist)
                } else {
                    if dist < d.pop_in_guard_m {
                        continue;
                    }
                    if self.focus.yaw.is_finite() && dist < d.in_shot_guard_m && dist > 1e-3 {
                        let c = (dx * self.focus.yaw.sin() + dz * self.focus.yaw.cos()) / dist;
                        if c >= cos_cone {
                            continue;
                        }
                    }
                    None
                }
            } else {
                None
            };
            let before = self.crowd.walkers.len();
            spawned += self.spawn_group_directed(net, f, Some(arc), dir_bias);
            for w in before..self.crowd.walkers.len() {
                let (x, z) = {
                    let wk = &self.crowd.walkers[w];
                    let fw = &net.footways[wk.footway as usize];
                    let (x, z, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, wk.s);
                    (x, z)
                };
                self.crowd.x[w] = x;
                self.crowd.z[w] = z;
            }
        }
        while self.crowd.walkers.len() > target {
            let last = self.crowd.walkers.len() - 1;
            self.crowd.remove(last);
            self.crowd.stats.spawned -= 1;
            self.crowd.stats.retired -= 1;
        }
        self.cold_seed = false;
    }

    /// seed the next refill with every pop-in guard on (a shared region
    /// opened beside a live one, whose viewers already see the street).
    pub fn warm(&mut self) {
        self.cold_seed = false;
        self.stats.focus_updates = self.stats.focus_updates.max(1);
    }

    /// the recycler of a shared region (`updateLocalLife` per viewer).
    /// Each viewer wants the JS car target within 120 m, scaled by the share
    /// of that disc inside the claim (so two regions meeting at a border
    /// together hold the single-player density); donors are cars 240 m from
    /// every viewer and seen by none; with no donor left the fleet grows (up
    /// to `vehicle_pool` per viewer) and the new car is placed by the same rules.
    fn shared_life(&mut self, net: &Network, dt: f64, hour: f64) {
        if !self.cfg.local_life {
            return;
        }
        let mut vs = std::mem::take(&mut self.view_scratch);
        vs.clear();
        vs.extend_from_slice(self.viewers.as_deref().unwrap_or(&[]));
        self.local_timer -= dt;
        let moved = vs.len() != self.shared_last.len() || vs.iter().zip(&self.shared_last).any(|(f, l)| geom::hypot(f.x - l[0], f.z - l[1]) >= LOCAL_FOCUS_SHIFT);
        if vs.is_empty() || (!moved && self.local_timer > 0.0) {
            self.view_scratch = vs;
            return;
        }
        self.local_timer = 1.0;
        self.shared_last.clear();
        self.shared_last.extend(vs.iter().map(|f| [f.x, f.z]));
        self.stats.focus_updates += 1;
        let first = self.stats.focus_updates == 1;
        let (horizon, half) = (self.cfg.draw_horizon, self.cfg.view_half_angle);
        let seen = |vs: &[Focus], x: f64, z: f64| vs.iter().any(|f| visible_from(f, horizon, half, x, z));
        let footfall = hour_footfall(hour);
        let car_target = crate::standards::js_round(LOCAL_CAR_TARGET * (0.55 + 0.45 * footfall)) as f64;
        let cap = self.cfg.vehicle_pool.max(VEHICLE_POOL) * vs.len();
        self.donors.clear();
        for i in 0..self.fleet.len() {
            let (x, z) = (self.fleet.x[i], self.fleet.z[i]);
            let d = vs.iter().map(|f| geom::hypot(x - f.x, z - f.z)).fold(f64::INFINITY, f64::min);
            if d >= LOCAL_RECYCLE_RADIUS && !seen(&vs, x, z) {
                self.donors.push((d, i));
            }
        }
        self.donors.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut next_donor = 0;
        for f in vs.iter() {
            let focus = [f.x, f.z];
            let share = self.claim.map_or(1.0, |c| c.disc_share(f.x, f.z, LOCAL_LIFE_RADIUS));
            let target = (car_target * share).round() as usize;
            let mut local = 0;
            for i in 0..self.fleet.len() {
                let (x, z) = (self.fleet.x[i], self.fleet.z[i]);
                if geom::hypot(x - focus[0], z - focus[1]) <= LOCAL_LIFE_RADIUS {
                    local += 1;
                }
            }
            let needed = target.saturating_sub(local);
            if needed == 0 {
                continue;
            }
            let spread = self.cfg.recycle_spread;
            recycle_placements(net, focus, LOCAL_LIFE_RADIUS - 8.0, spread, &mut self.placements);
            if self.placements.is_empty() {
                continue;
            }
            if self.placements.iter().any(|&(_, l, _)| {
                net.lanes[l as usize]
                    .links
                    .iter()
                    .any(|k| k.drivable && !net.lanes[k.to as usize].terminus)
            }) {
                self.placements.retain(|&(_, l, _)| {
                    net.lanes[l as usize]
                        .links
                        .iter()
                        .any(|k| k.drivable && !net.lanes[k.to as usize].terminus)
                });
            }
            self.placements.dedup_by_key(|p| p.1);
            let mut placed = 0usize;
            let mut tries = 0usize;
            while placed < needed && tries < needed * 2 {
                tries += 1;
                // A donor, else a new car while the fleet is under its cap.
                let (car, grown) = if next_donor < self.donors.len() {
                    next_donor += 1;
                    (self.donors[next_donor - 1].1, false)
                } else if self.fleet.len() < cap {
                    let lane = self.placements[(placed * 7) % self.placements.len()].1;
                    if !self.fleet.spawn(net, &[lane], &mut self.car_rng, self.cfg.seed_int) {
                        continue;
                    }
                    (self.fleet.len() - 1, true)
                } else {
                    break;
                };
                let landing = self.fleet.prepare_landing(net, car, (!grown).then_some(self.cfg.seed_int));
                let mut selected = None;
                let start = if spread { self.recycle_cursor } else { placed * 7 };
                for attempt in 0..self.placements.len() {
                    let at = (start + attempt) % self.placements.len();
                    let (_, lane_id, arc0) = self.placements[at];
                    let lane = &net.lanes[lane_id as usize];
                    let jitter = ((placed % 5) as f64 - 2.0) * 5.5;
                    let preferred = if spread { (arc0 + jitter).min(recycle_fit_limit(lane)) } else { arc0 + jitter };
                    let Some(arc) = landing.arc(lane, preferred) else { continue };
                    let (x, z, _, _, _) = geom::at_arc(&lane.pts, &lane.cum, arc);
                    if self.claim.is_some_and(|c| !c.contains(x, z)) {
                        continue;
                    }
                    if !(first && grown) && vs.iter().any(|u| traffic_protected(u, horizon, half, x, z)) {
                        continue;
                    }
                    if self.fleet.landing_blocked(net, lane_id, arc, landing) || landing.unfit(net, lane_id, arc, RECYCLE_LANDING_SPEED) {
                        continue;
                    }
                    if !self.crowd.traffic_landing_clear(landing.body(lane, arc), self.on_foot_player) {
                        continue;
                    }
                    selected = Some((lane_id, arc));
                    if spread {
                        self.recycle_cursor = at + 1;
                    }
                    break;
                }
                match selected {
                    Some((lane, arc)) => {
                        let speed = 2.0 + self.car_rng.next_f64() * 2.5;
                        if grown {
                            self.fleet.place(net, car, lane, arc, speed);
                            self.stats.cars_grown += 1;
                        } else {
                            self.fleet.replace(net, car, lane, arc, speed, self.cfg.seed_int);
                            self.stats.car_recycles += 1;
                        }
                        placed += 1;
                    }
                    None if grown => {
                        // Nowhere fit for it: it never existed.
                        let _ = self.fleet.take(car);
                        self.fleet.next_id -= 1;
                        break;
                    }
                    None => {}
                }
            }
        }
        self.view_scratch = vs;
    }

    /// the crowd disc of a shared region: a walker is kept while it is
    /// within the keep radius of any viewer; each viewer's disc is refilled to
    /// the People setting's bodies, scaled by the share of the disc inside the
    /// claim, with every viewer's pop-in guards (unless the region is cold).
    fn shared_bubble(&mut self, net: &Network, dt: f64, bubble: CrowdBubble) {
        let mut vs = std::mem::take(&mut self.view_scratch);
        vs.clear();
        vs.extend_from_slice(self.viewers.as_deref().unwrap_or(&[]));
        let keep2 = bubble.keep_radius_m * bubble.keep_radius_m;
        let mut i = self.crowd.walkers.len();
        while i > 0 {
            i -= 1;
            let (x, z) = (self.crowd.x[i], self.crowd.z[i]);
            if vs.iter().all(|f| (x - f.x) * (x - f.x) + (z - f.z) * (z - f.z) > keep2)
                && (vs.is_empty() || !self.crowd.walkers[i].crossing())
            {
                self.crowd.remove(i);
            }
        }
        self.scan_timer += dt;
        if self.scan_timer < SCAN_INTERVAL_S || vs.is_empty() {
            self.view_scratch = vs;
            return;
        }
        self.scan_timer = 0.0;
        let cos_cone = IN_SHOT_HALF_ANGLE_RAD.cos();
        let r2 = bubble.radius_m * bubble.radius_m;
        'viewers: for f in vs.iter() {
            let focus = [f.x, f.z];
            let share = self.claim.map_or(1.0, |c| c.disc_share(f.x, f.z, bubble.radius_m));
            let want = (bubble.max_bodies as f64 * share).round() as usize;
            let count = (0..self.crowd.walkers.len()).filter(|&k| (self.crowd.x[k] - f.x).powi(2) + (self.crowd.z[k] - f.z).powi(2) <= r2).count();
            let deficit = want.saturating_sub(count);
            if deficit == 0 {
                continue;
            }
            self.foot_scratch.clear();
            let mut running = 0.0;
            for t in net.tiles_near(focus[0], focus[1], bubble.radius_m) {
                for &fw_id in &t.footways {
                    let fw = &net.footways[fw_id as usize];
                    if !fw.alive || fw.length < 4.0 || geom::dist_to_polyline(&fw.pts, focus[0], focus[1]) > bubble.radius_m {
                        continue;
                    }
                    running += fw.weight;
                    self.foot_scratch.push((fw_id, running));
                }
            }
            if self.foot_scratch.is_empty() {
                continue;
            }
            let mut spawned = 0;
            let mut attempts = 0;
            while spawned < deficit && attempts < deficit * 4 {
                attempts += 1;
                let t = self.walker_rng.next_f64() * running;
                let k = self.foot_scratch.partition_point(|e| e.1 < t).min(self.foot_scratch.len() - 1);
                let fw_id = self.foot_scratch[k].0;
                let fw = &net.footways[fw_id as usize];
                let arc = self.walker_rng.next_f64() * fw.length;
                let (x, z, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, arc);
                if geom::hypot(x - focus[0], z - focus[1]) > bubble.radius_m || self.claim.is_some_and(|c| !c.contains(x, z)) {
                    continue;
                }
                if !self.cold_seed {
                    let guarded = vs.iter().any(|u| {
                        let (dx, dz) = (x - u.x, z - u.z);
                        let d = geom::hypot(dx, dz);
                        d < bubble.pop_in_guard_m || (u.yaw.is_finite() && d < bubble.in_shot_guard_m && d > 1e-3 && (dx * u.yaw.sin() + dz * u.yaw.cos()) / d >= cos_cone)
                    });
                    if guarded {
                        continue;
                    }
                }
                let before = self.crowd.walkers.len();
                spawned += self.spawn_group(net, fw_id, Some(arc));
                for w in before..self.crowd.walkers.len() {
                    let (x, z) = {
                        let wk = &self.crowd.walkers[w];
                        let fw = &net.footways[wk.footway as usize];
                        let (x, z, _, _, _) = geom::at_arc(&fw.pts, &fw.cum, wk.s);
                        (x, z)
                    };
                    self.crowd.x[w] = x;
                    self.crowd.z[w] = z;
                }
                if self.walker_key_end == Some(self.crowd.next_key) {
                    // The server assigns a fresh block before the next step.
                    self.scan_timer = SCAN_INTERVAL_S;
                    break 'viewers;
                }
            }
        }
        self.cold_seed = false;
        self.view_scratch = vs;
    }

    /// Tiles streamed in or out: re-decide claims and exits, and retire walkers
    /// whose pavement (or the pavement their leg leads to) has left.
    pub fn network_changed(&mut self, net: &Network) {
        // Retire trips whose route left the loaded world before a lane slot can be reused.
        for i in (0..self.fleet.len()).rev() {
            let c = &self.fleet.cars[i];
            let gone = !net.lanes[c.lane as usize].alive || (c.cornering() && !net.lanes[c.corner_from as usize].alive);
            if gone {
                self.fleet.take(i);
            }
        }
        self.fleet.network_changed(net);
        let mut i = self.crowd.walkers.len();
        while i > 0 {
            i -= 1;
            let w = &self.crowd.walkers[i];
            let dead = !net.footways[w.footway as usize].alive
                || w.leg.is_some_and(|l| !net.footways[l.next as usize].alive)
                || w.kerb.is_some_and(|k| !net.footways[k.next as usize].alive);
            if dead {
                self.crowd.remove(i);
            }
        }
    }

    fn update_lod(&mut self) {
        if !self.cfg.lod {
            return;
        }
        if let Some(vs) = &self.viewers {
            // a shared region: the nearest viewer decides.
            let near = |x: f64, z: f64| vs.iter().map(|f| geom::hypot(x - f.x, z - f.z)).fold(f64::INFINITY, f64::min);
            for (i, w) in self.crowd.walkers.iter_mut().enumerate() {
                let d = near(self.crowd.x[i], self.crowd.z[i]);
                w.far = if w.far { d > SIM_TIER_FAR_REENTER_M } else { d > SIM_TIER_FAR_RADIUS_M };
            }
            let horizon = self.cfg.draw_horizon;
            for (i, c) in self.fleet.cars.iter_mut().enumerate() {
                let d = near(self.fleet.x[i], self.fleet.z[i]);
                c.far = if c.far { d > horizon - 10.0 } else { d > horizon };
            }
            return;
        }
        let f = [self.focus.x, self.focus.z];
        for (i, w) in self.crowd.walkers.iter_mut().enumerate() {
            let d = geom::hypot(self.crowd.x[i] - f[0], self.crowd.z[i] - f[1]);
            w.far = if w.far { d > SIM_TIER_FAR_REENTER_M } else { d > SIM_TIER_FAR_RADIUS_M };
        }
        let horizon = self.cfg.draw_horizon;
        for (i, c) in self.fleet.cars.iter_mut().enumerate() {
            let d = geom::hypot(self.fleet.x[i] - f[0], self.fleet.z[i] - f[1]);
            c.far = if c.far { d > horizon - 10.0 } else { d > horizon };
        }
    }

    /// One fixed step at absolute simulation time `time` (the shared clock, after advancing).
    pub fn step(&mut self, net: &Network, time: f64, dt: f64) {
        self.step_index += 1;
        let hour = self.cfg.hour + time / 3600.0;
        if self.viewers.is_some() {
            // a shared region.
            self.shared_life(net, dt, hour);
            if let People::Bubble(b) = self.cfg.people {
                self.shared_bubble(net, dt, b);
            }
        } else {
            self.local_life(net, dt, hour);
            if let Some(d) = self.cfg.crowd {
                self.density_bubble(net, dt, d, hour); // `--crowd`
            } else if let People::Bubble(b) = self.cfg.people {
                self.bubble(net, dt, b);
            }
        }
        self.update_lod();
        let parity = self.step_index;
        // SENSE: people index and occupied crossings, then every car's gaps.
        // (`--npc-life`) the residents on foot are kept clear of like the player; none without it.
        let squeeze_deadlocks = self.cfg.rich_life_enabled() || self.life.is_some();
        let resident_people = self.life.as_ref().map_or_else(Vec::new, LifeSim::on_foot_obstacles);
        self.walker_grid.build(&self.crowd.x, &self.crowd.z, PERSON_CELL_M, |_| true);
        self.following_gaps.clear();
        let mut walkers_clear = resident_people.clone();
        walkers_clear.extend_from_slice(&self.camera);
        if self.cfg.crowd.is_some() || !walkers_clear.is_empty() || squeeze_deadlocks {
            if squeeze_deadlocks {
                self.following_gaps.extend((0..self.crowd.walkers.len()).map(|i| {
                    let social_avoid = self
                        .ambient_social
                        .get(&self.crowd.walkers[i].key)
                        .map_or(0.0, |d| d.avoidance_shift_m);
                    self.crowd.following_gap_squeeze(
                        i,
                        net,
                        &self.walker_grid,
                        self.on_foot_player,
                        self.traffic_obstacle,
                        &walkers_clear,
                        social_avoid,
                    )
                }));
            } else {
                self.following_gaps.extend(
                    (0..self.crowd.walkers.len()).map(|i| {
                        self.crowd.following_gap(i, net, &self.walker_grid, self.on_foot_player, &walkers_clear)
                    }),
                );
            }
        }
        self.crowd.bands(&mut self.bands);
        self.fleet.set_pass_bounds(self.claim.map(|claim| [claim.min, claim.max]));
        self.fleet.sense(net, &self.crowd.x, &self.crowd.z, &self.walker_grid, &self.bands);
        if let Some(obstacle) = self.traffic_obstacle {
            self.fleet.sense_obstacle(net, obstacle);
        }
        for &observation in &self.traffic_observations {
            self.fleet.sense_traffic_observation(net, observation);
        }
        if let Some(person) = self.on_foot_player { self.fleet.sense_person(net, person); }
        // (`--camera-stops-cars`) a film or free camera's places stop a car as a person does
        if CAMERA_STOPS_CARS.load(std::sync::atomic::Ordering::Relaxed) {
            for &eye in &self.camera {
                self.fleet.sense_person(net, eye);
            }
        }
        // (`--npc-life`) ambient cars brake for residents crossing on foot, and treat
        // residents' moving cars as obstacles.
        for &person in &resident_people {
            self.fleet.sense_person(net, person);
        }
        if let Some(life) = &self.life {
            for c in &life.citizens {
                if !c.materialized {
                    continue;
                }
                if let Some(car) = &c.owned_car {
                    if !car.parked {
                        self.fleet.sense_obstacle(
                            net,
                            TrafficObstacle {
                                pos: car.pos,
                                yaw: car.heading,
                                length: car.len,
                                width: car.wid,
                                level: 0,
                            },
                        );
                    }
                }
            }
        }
        // ACT: cars in id order, then (`--npc-life`) the residents, then walkers.
        let landing_clear = |body| self.crowd.traffic_landing_clear(body, self.on_foot_player);
        if let Some(vs) = &self.viewers {
            // a shared region: seen by any viewer, homing on the first.
            let (horizon, half) = (self.cfg.draw_horizon, self.cfg.view_half_angle);
            // Keep nearby network entities stable across region handoffs and
            // camera turns. An unviewed cell has no population to refill for.
            let visible = |x: f64, z: f64| vs.is_empty() || vs.iter().any(|f| {
                (x - f.x).hypot(z - f.z) < LOCAL_LIFE_RADIUS / 2.0 || traffic_protected(f, horizon, half, x, z)
            });
            let homing_focus = if self.cfg.local_life { vs.first().map(|f| [f.x, f.z]) } else { None };
            let ctx = StepCtx { net, time, seed_int: self.cfg.seed_int, homing_focus, visible: &visible, landing_clear: &landing_clear };
            self.fleet.act(&ctx, dt, &mut self.car_rng, parity);
        } else {
            let focus = self.local_focus.or(if self.cfg.local_life { Some([self.focus.x, self.focus.z]) } else { None });
            let fcopy = self.focus;
            let horizon = self.cfg.draw_horizon;
            let half = self.cfg.view_half_angle;
            let visible = |x, z| traffic_protected(&fcopy, horizon, half, x, z);
            let ctx = StepCtx { net, time, seed_int: self.cfg.seed_int, homing_focus: focus, visible: &visible, landing_clear: &landing_clear };
            self.fleet.act(&ctx, dt, &mut self.car_rng, parity);
        }
        self.fleet.settle_claims(net);
        if self.incident_director.cfg.incidents || self.emergency_director.enabled {
            self.incident_director.step(net, &mut self.fleet, time, dt);
            if self.emergency_director.enabled {
                self.emergency_director.step(net, &mut self.fleet, &mut self.incident_director, dt, self.cfg.seed_int);
            }
        }
        // (`--npc-stories`) Advance crime-dispatched police/EMS responders even when
        // `--traffic-emergencies` is OFF, with zero cost and zero ambient crashes when no 911 has fired.
        if !self.emergency_director.enabled
            && (self.emergency_director.units.iter().any(|u| u.phase != crate::emergency::ResponderPhase::Completed)
                || self.fleet.cars.iter().any(|c| c.yielding_to_siren))
        {
            let mut dummy_incidents = crate::incidents::IncidentDirector::default();
            self.emergency_director.enabled = true;
            self.emergency_director.step(net, &mut self.fleet, &mut dummy_incidents, dt, self.cfg.seed_int);
            self.emergency_director.enabled = false;
        }
        // (`--npc-life`) resident life, parking, venues & social perception; skipped while off.
        if !self.ambient_social.is_empty() {
            self.ambient_social.clear();
        }
        if self.cfg.rich_life_enabled() && self.life.is_none() {
            let mut life = LifeSim::standalone_for_network(
                self.cfg.seed_int,
                net,
                self.cfg.npc_routines,
                self.cfg.npc_vehicles,
                self.cfg.npc_social,
                self.cfg.supermarket,
            );
            life.enable_dogs = self.cfg.npc_dogs;
            life.enable_behavior = self.cfg.npc_behavior;
            life.enable_stories = self.cfg.npc_stories;
            life.set_raw_dialogue(self.cfg.npc_raw_dialogue);
            life.rain_intensity = self.cfg.rain_intensity;
            self.life = Some(life);
        }
        if let Some(life) = &mut self.life {
            life.enable_routines = self.cfg.npc_routines || !life.citizens.is_empty();
            life.enable_vehicles = self.cfg.npc_vehicles || life.enable_vehicles;
            life.enable_social = self.cfg.npc_social || life.enable_social;
            life.enable_supermarket = self.cfg.supermarket || !life.venues.is_empty();
            life.enable_behavior = self.cfg.npc_behavior || life.enable_behavior;
            life.enable_stories = self.cfg.npc_stories || life.enable_stories;
            if self.cfg.npc_raw_dialogue && !life.raw_dialogue {
                life.set_raw_dialogue(true);
            }
            life.rain_intensity = self.cfg.rain_intensity;

            let mut ambient_inputs = Vec::new();
            let mut extra_peds = Vec::with_capacity(self.crowd.walkers.len());
            if !self.crowd.walkers.is_empty() {
                let mut active_keys = Vec::with_capacity(self.crowd.walkers.len());
                let mut new_keys = Vec::new();
                for (wi, w) in self.crowd.walkers.iter().enumerate() {
                    let deck_h = net.footways[w.footway as usize].activity.deck_height_m;
                    let yaw = if w.yaw.is_finite() { w.yaw } else { 0.0 };
                    let (s, c) = yaw.sin_cos();
                    let ped_id = if w.leg.is_none() {
                        AMBIENT_SIDEWALK_PED_BASE | (w.key & 0x3FFF_FFFF)
                    } else {
                        w.key
                    };
                    if deck_h <= 1.5 {
                        extra_peds.push(PedObstacle {
                            id: ped_id,
                            pos: [self.crowd.x[wi], self.crowd.z[wi]],
                            vel: [s * w.ground_speed, c * w.ground_speed],
                            radius: 0.36,
                            is_player: false,
                        });
                    }
                    if life.enable_social {
                        let is_party_follower = w.party.is_some_and(|p| p.slot > 0);
                        if !is_party_follower && deck_h <= 1.5 {
                            active_keys.push(w.key);
                            if self.ambient_social_seeded.insert(w.key) {
                                new_keys.push(w.key);
                            }
                        }
                        ambient_inputs.push(SocialActorInput {
                            citizen_id: w.key,
                            pos: [self.crowd.x[wi], self.crowd.z[wi]],
                            y: f64::from(deck_h) + net.walk_map.as_ref().and_then(|m|m.elevation.as_ref()).map_or(0.,|f|f([self.crowd.x[wi],self.crowd.z[wi]])),
                            yaw,
                            busy_in_vehicle: w.leg.is_some() || is_party_follower || deck_h > 1.5,
                            personality: Personality::for_citizen(w.key, self.cfg.seed_int),
                        });
                    }
                }
                if life.enable_social && !new_keys.is_empty() && active_keys.len() >= 2 {
                    life.social.graph.seed_ambient_sparse_against(
                        &new_keys,
                        &active_keys,
                        self.cfg.seed_int ^ 0x51a7_c0de,
                    );
                }
            }
            life.focus_yaw = self.focus.yaw;
            let directives = life.step_with_world(
                net,
                &self.fleet,
                [self.focus.x, self.focus.z],
                hour,
                time,
                dt,
                &ambient_inputs,
                &extra_peds,
                self.traffic_obstacle,
            );
            if life.enable_social {
                for w in &self.crowd.walkers {
                    if let Some(&d) = directives.get(&w.key) {
                        self.ambient_social.insert(w.key, d);
                    }
                }
            }
            // (`--npc-stories`) Forward 911 calls & silent alarms into `EmergencyDirector`.
            if life.enable_stories {
                let dispatches = life.drain_crime_dispatches();
                if !dispatches.is_empty() {
                    let prev_emg = self.emergency_director.enabled;
                    self.emergency_director.enabled = true;
                    for mut order in dispatches {
                        // Disjoint high-bit ID space so crime dispatches never collide with
                        // `IncidentDirector`'s traffic-incident IDs (`1, 2, ...`).
                        order.incident_id |= 0x8000_0000;
                        let already_dispatched = self.emergency_director.units.iter().any(|u| {
                            u.incident_id == order.incident_id
                                && u.phase != crate::emergency::ResponderPhase::Completed
                        });
                        if !already_dispatched {
                            let spawned = order.dispatch_into(
                                &mut self.emergency_director,
                                net,
                                &mut self.fleet,
                                160.0,
                                self.cfg.seed_int.wrapping_add(order.incident_id),
                            );
                            if spawned.is_empty() {
                                let _ = order.dispatch_into(
                                    &mut self.emergency_director,
                                    net,
                                    &mut self.fleet,
                                    320.0,
                                    self.cfg.seed_int.wrapping_add(order.incident_id),
                                );
                            }
                        }
                    }
                    self.emergency_director.enabled = prev_emg;
                }
            }
        }
        {
            let obstacle_reach = (!self.crowd.walkers.is_empty() && !self.fleet.cars.is_empty())
                .then(|| self.fleet.index_walker_obstacles());
            let wctx = WalkCtx {
                net,
                time,
                hour,
                fleet: &self.fleet,
                obstacle_grid: self.fleet.walker_obstacle_grid().zip(obstacle_reach),
                vehicle: self.traffic_obstacle,
                on_foot_player: self.on_foot_player,
                traffic_observations: &self.traffic_observations,
                groups: self.cfg.groups,
                windows: self.cfg.windows,
                stagger: self.cfg.stagger,
                loose: self.cfg.loose,
                following_gaps: &self.following_gaps,
                social: (!self.ambient_social.is_empty()).then_some(&self.ambient_social),
                squeeze_deadlocks,
            };
            self.crowd.step(&wctx, dt, parity);
        }
        self.write_output(net, time);
    }

    /// Fill `out` with this step's instance records (also after a player's
    /// command on a frame with no step, `AsyncSim`).
    pub(crate) fn write_output(&mut self, net: &Network, time: f64) {
        let origin = TileKey::of(self.focus.x, self.focus.z).origin();
        let out = &mut self.out;
        out.origin = origin;
        out.time = time;
        out.step = self.step_index;
        out.vehicles.clear();
        out.vehicle_incident_fx.clear();
        out.npc_rich.clear();
        out.vehicle_rich.clear();
        let emit_incident_fx = self.incident_director.cfg.injury_fx && !self.incident_director.active.is_empty();
        let hour = (self.cfg.hour + time / 3600.0).rem_euclid(24.0);
        let ambient_headlamps = !(6.5..18.5).contains(&hour);
        for (i, c) in self.fleet.cars.iter().enumerate() {
            let mut flags = 0;
            if c.braking {
                flags |= FLAG_BRAKING;
            }
            if c.speed <= 0.02 {
                flags |= FLAG_STOPPED;
            }
            if c.hazards {
                flags |= crate::output::FLAG_HAZARDS;
            } else if c.turn_side > 0 {
                flags |= FLAG_TURN_LEFT;
            } else if c.turn_side < 0 {
                flags |= FLAG_TURN_RIGHT;
            }
            if c.reversing {
                flags |= crate::output::FLAG_REVERSE;
            }
            if c.parked {
                flags |= crate::output::FLAG_PARKED;
            } else if ambient_headlamps || self.fleet.level[i] < 0 || c.emergency_strobe {
                flags |= crate::output::FLAG_HEADLAMPS;
            }
            if c.emergency_strobe {
                flags |= crate::output::FLAG_EMERGENCY_STROBE;
            }
            if c.cornering() {
                flags |= FLAG_CORNERING;
            }
            if self.fleet.horn_active(i, time) {
                flags |= crate::output::FLAG_HORN;
            }
            if c.far {
                flags |= FLAG_FAR;
            }
            // (its structure level, 0 at grade: no bits without a level table.)
            flags |= crate::output::level_flags(self.fleet.level[i]);
            let height = self.fleet.surface_y[i];
            let y = if height.is_finite() {
                flags |= crate::output::FLAG_SURFACE_Y;
                height as f32
            } else {
                0.0
            };
            out.vehicles.push(AgentInstance {
                pos: [(self.fleet.x[i] - origin[0]) as f32, y, (self.fleet.z[i] - origin[1]) as f32],
                heading: self.fleet.yaw[i] as f32,
                speed: c.speed as f32,
                anim: (c.travelled % 10_000.0) as f32,
                kind: c.kind as u16,
                flags,
                id: c.id,
            });
            if emit_incident_fx {
                out.vehicle_incident_fx.push(self.incident_director.vehicle_fx_bits(c.id));
            }
        }
        out.activities.clear();
        out.former_drivers.clear();
        out.walkers.clear();
        for (i, w) in self.crowd.walkers.iter().enumerate() {
            let mut flags = 0;
            if w.kerb.is_some() {
                flags |= FLAG_KERB_WAIT;
            }
            if w.crossing() {
                flags |= FLAG_CROSSING;
            }
            if w.ground_speed <= 0.0 {
                flags |= FLAG_STOPPED;
            }
            if w.far {
                flags |= FLAG_FAR;
            }
            // (`--people-groups`) a member of a social group, and its place in it.
            let mut activity = w.activity;
            if let Some(p) = w.party.filter(|p| p.size > 1) {
                flags |= FLAG_PARTY | (((p.slot as u16) << FLAG_PARTY_SLOT_SHIFT) & FLAG_PARTY_SLOT_MASK);
                // With --npc-life the party shares its leader's schedule, but a call
                // belongs to the leader alone. Use the same choice for the pose and prop.
                if self.cfg.npc_social && p.slot != 0 && activity == Activity::Phone {
                    activity = if w.ground_speed > 0.0 { Activity::Walk } else { Activity::Stand };
                }
            }
            let deck_h = net.footways.get(w.footway as usize).map_or(0.0, |fw| fw.activity.deck_height_m);
            let walker_y = if deck_h > 0.05 {
                flags |= crate::output::level_flags(1);
                deck_h
            } else {
                0.0
            };
            out.walkers.push(AgentInstance {
                pos: [(self.crowd.x[i] - origin[0]) as f32, walker_y, (self.crowd.z[i] - origin[1]) as f32],
                heading: w.yaw as f32,
                speed: w.ground_speed as f32,
                anim: (w.gait % std::f64::consts::TAU) as f32,
                kind: KIND_WALKER_BASE + activity as u16,
                flags,
                id: w.key,
            });
            // (`--npc-life`) an ambient walker's social state: its gaze, prop and activity.
            if let Some(&dir) = (!self.ambient_social.is_empty()).then(|| self.ambient_social.get(&w.key)).flatten() {
                let look_at = if dir.look_at_world[0].is_finite() {
                    [
                        (dir.look_at_world[0] - origin[0]) as f32,
                        dir.look_at_world[1] as f32,
                        (dir.look_at_world[2] - origin[1]) as f32,
                    ]
                } else {
                    [f32::NAN; 3]
                };
                let rain = self.cfg.rain_intensity > 0.15;
                let held_prop = if rain {
                    HeldPropKind::Umbrella
                } else if activity == Activity::Phone {
                    HeldPropKind::Phone
                } else {
                    HeldPropKind::None
                };
                let activity_hint = if dir.state == SocialState::PanicFlee {
                    NpcActivityHint::RunPanic
                } else if matches!(dir.state, SocialState::StormOff | SocialState::ConfrontThief) {
                    NpcActivityHint::WalkAngry
                } else if rain {
                    NpcActivityHint::UmbrellaWalk
                } else if w.ground_speed > 0.05 {
                    NpcActivityHint::Walk
                } else {
                    NpcActivityHint::Idle
                };
                out.npc_rich.push(NpcRichState {
                    walker_id: w.key,
                    citizen_id: w.key,
                    avatar_override: AVATAR_DEFAULT,
                    body_kind: NpcBodyKind::Adult,
                    hero_candidate: false,
                    valence: dir.emotion.valence,
                    arousal: dir.emotion.arousal,
                    anger: dir.emotion.anger,
                    stress: dir.emotion.stress,
                    expression: dir.expression,
                    look_at,
                    look_at_weight: dir.look_at_weight,
                    held_prop,
                    activity_hint,
                    hint_progress: f32::NAN,
                    set_down: [f32::NAN; 3],
                    social_state: dir.state,
                    social_partner: dir.partner_id,
                    car_access: CarAccessPhase::None,
                    car_access_progress: 0.0,
                    vehicle_id: ID_NONE,
                    audio_events: dir.audio_events,
                    interior_y: f32::NAN,
                    dog: None,
                    visibility: 1.0,
                    behavior: NpcBehaviorCue::default(),
                });
            }
        }
        if let Some(life) = &self.life {
            life.write_output(out, origin);
        }
        let _ = net;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_data::sim_source::{Oneway, SimRoad, SimSource};

    fn road(id: &str, points: Vec<[f64; 2]>) -> SimRoad {
        SimRoad {
            id: id.into(), name: id.into(), highway: "residential".into(), oneway: Oneway::Both, lanes: None,
            maxspeed: String::new(), sidewalk: "both".into(), bridge: false, tunnel: false, layer: 0, points,
        }
    }

    /// A two-way street passing the focus whose lanes end two tiles away
    /// either side, with a cross street at each end.
    fn passing_street() -> Network {
        let base = crate::native::load(&eo_data::DataPaths::discover().unwrap()).unwrap();
        let roads = vec![
            road("long", vec![[-400.0, 50.0], [400.0, 50.0]]),
            road("west", vec![[-400.0, -50.0], [-400.0, 50.0], [-400.0, 150.0]]),
            road("east", vec![[400.0, -50.0], [400.0, 50.0], [400.0, 150.0]]),
        ];
        let source = crate::native::NativeSource::new(SimSource { roads, signals: vec![] }, base.dims, base.timing);
        let mut net = source.new_network();
        net.add(source.build(&crate::native::tiles_around(0.0, 0.0, 600.0)));
        net
    }

    #[test]
    fn daily_walk_driver_returns_once_and_reacts_to_the_player() {
        let net = passing_street();
        let mut cfg = RegionConfig::js_pool(0,0);
        cfg.vehicle_pool = 0;
        cfg.npc_social = true;
        let mut r = Region::new(&net,0,cfg,Focus {x:0.,z:0.,yaw:0.});
        r.step(&net,0.,1./60.);
        let key = 71;
        let player_pos = [1.,0.,50.];
        r.apply_command(&net,SimCommand::TakeOccupied {key,player_pos,player_yaw:0.},0.);
        r.write_output(&net,0.);
        assert!(r.out.former_drivers.is_empty());
        let release = SimCommand::DriverLanded {key,feet:[2.,0.,50.],player_pos};
        r.apply_command(&net,release,1.);
        r.apply_command(&net,release,1.);
        r.step(&net,1.,1./60.);
        assert_eq!(r.out.former_drivers.len(),1);
        let (walker, source) = r.out.former_drivers[0];
        assert_eq!(source,key);
        assert_eq!(r.out.walkers.iter().filter(|w| w.id == walker).count(),1);
        let c = r.life.as_ref().unwrap().citizens.iter().find(|c| c.walker_id == walker).unwrap();
        assert!(matches!(c.leg,crate::life::CitizenLeg::ReactingToCrime { .. }));
        assert!((c.pos[0]-2.).hypot(c.pos[1]-50.) < 0.1);
        r.apply_command(&net,SimCommand::BumpNpc {walker_id:walker,player_pos,impulse_speed:2.},1.);
        assert_eq!(r.life.as_ref().unwrap().stats.player_bumps,1);
    }

    #[test]
    fn npc_social_party_shares_the_walk_but_only_one_phone_call() {
        use crate::pedestrians::Party;

        let net = passing_street();
        let mut cfg = RegionConfig::js_pool(0, 0);
        cfg.vehicle_pool = 0;
        cfg.groups = true;
        let mut region = Region::new(&net, 0, cfg, Focus { x: 0.0, z: 0.0, yaw: 0.0 });
        // The first three share a party schedule. The fourth is an independent caller.
        for key in 0..4 {
            let mut w = Walker::new(key, 0, 0.0, 1, 1.0, 0.0, 1, key < 3, 0.0);
            w.activity = Activity::Phone;
            w.ground_speed = w.speed;
            w.party = (key < 3).then_some(Party {
                leader: 0, slot: key as u8, size: 3, at: [0.0; 2], frame: 0.0, yaw: 0.0,
            });
            region.crowd.push(w);
            region.ambient_social.insert(key, SocialDirective::default());
        }
        let kind = |a: Activity| KIND_WALKER_BASE + a as u16;
        region.write_output(&net, 0.0);
        assert!(region.out.walkers.iter().all(|w| w.kind == kind(Activity::Phone)));

        region.cfg.npc_social = true;
        for (speed, companion) in [(1.0, Activity::Walk), (0.0, Activity::Stand)] {
            for w in &mut region.crowd.walkers {
                w.ground_speed = speed;
            }
            region.write_output(&net, 0.0);
            assert_eq!(region.out.npc_rich.len(), 4);
            for (i, w) in region.out.walkers.iter().enumerate() {
                let caller = i == 0 || i == 3;
                assert_eq!(w.kind, kind(if caller { Activity::Phone } else { companion }));
                assert_eq!(region.out.npc_rich[i].held_prop, if caller { HeldPropKind::Phone } else { HeldPropKind::None });
                assert_eq!(w.speed, speed as f32);
            }
            assert!(region.crowd.walkers.iter().all(|w| w.activity == Activity::Phone));
        }
        for activity in [Activity::Walk, Activity::Wait, Activity::Talk, Activity::Browse, Activity::Stand, Activity::Carry] {
            for w in &mut region.crowd.walkers {
                w.activity = activity;
            }
            region.write_output(&net, 0.0);
            assert!(region.out.walkers.iter().all(|w| w.kind == kind(activity)));
            assert!(region.out.npc_rich.iter().all(|w| w.held_prop == HeldPropKind::None));
        }
    }

    #[test]
    fn the_recycler_finds_both_directions_of_a_street_ending_far_away() {
        let net = passing_street();
        let mut js = vec![];
        recycle_placements(&net, [0.0, 0.0], LOCAL_LIFE_RADIUS - 8.0, false, &mut js);
        assert!(js.is_empty(), "the tiles round the focus hold neither lane: {js:?}");
        let mut spread = vec![];
        recycle_placements(&net, [0.0, 0.0], LOCAL_LIFE_RADIUS - 8.0, true, &mut spread);
        let keys: Vec<_> = spread.iter().map(|p| net.lanes[p.1 as usize].key.as_str()).collect();
        assert_eq!(keys.len(), 2, "{keys:?}");
        assert!(keys.contains(&"nlong:0-forward-1") && keys.contains(&"nlong:0-reverse-1"), "{keys:?}");
        for &(d, l, arc) in &spread {
            let lane = &net.lanes[l as usize];
            assert!((d - 50.0).abs() < lane.width, "landing beside the focus, {d} m off");
            assert!(arc <= recycle_fit_limit(lane), "room to stop before the junction");
        }
    }

    #[test]
    fn a_lane_toward_the_focus_lands_short_of_its_junction() {
        // The focus 30 m past the east junction: the long street's forward
        // lane ends there (nearest at its end), the reverse lane starts there.
        let net = passing_street();
        let focus = [430.0, 50.0];
        let mut js = vec![];
        recycle_placements(&net, focus, LOCAL_LIFE_RADIUS - 8.0, false, &mut js);
        let mut spread = vec![];
        recycle_placements(&net, focus, LOCAL_LIFE_RADIUS - 8.0, true, &mut spread);
        let find = |list: &[(f64, LaneId, f64)], key: &str| {
            list.iter().find(|p| net.lanes[p.1 as usize].key == key).copied().unwrap()
        };
        let forward = net.lane_by_key("nlong:0-forward-1").unwrap();
        let lane = &net.lanes[forward as usize];
        // The JS rule offers the lane's very end, where no car may land.
        let (_, _, js_arc) = find(&js, "nlong:0-forward-1");
        assert!(js_arc > recycle_fit_limit(lane), "{js_arc} within {}", recycle_fit_limit(lane));
        let (_, _, arc) = find(&spread, "nlong:0-forward-1");
        assert!((arc - recycle_fit_limit(lane)).abs() < 1e-6, "the nearest fit point: {arc}");
        // Heads alternate: the nearer head first.
        let heads: Vec<bool> = spread.iter().map(|&(_, l, arc)| {
            let lane = &net.lanes[l as usize];
            let (x, z, dx, dz, _) = geom::at_arc(&lane.pts, &lane.cum, arc);
            dx * (focus[0] - x) + dz * (focus[1] - z) > 0.0
        }).collect();
        let toward = heads.iter().filter(|&&h| h).count();
        let away = heads.len() - toward;
        let paired = 2 * toward.min(away);
        assert!(heads[..paired].windows(2).all(|w| w[0] != w[1]), "{heads:?}");
    }
}
