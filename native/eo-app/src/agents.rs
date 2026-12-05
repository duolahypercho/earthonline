//! the live simulation (eo-sim's `AsyncSim`, on its own thread),
//! the agent feed (eo-agents, its own thread: grounding, bodies, paint,
//! clips) and the agent library (loaded on a thread at start), driven from
//! the render thread once a frame: post the frame's time and the focus (the
//! camera or the player), pick up the newest instances, upload them.
//!
//! `--no-agents` turns all of it off; `--agent-density N` multiplies the
//! default population (42 moving cars, People `medium`) N times in one region.
//!
//! The corridor layer (`corridor`, eo-sim `corridor`) adds the long roads'
//! through traffic and the bridge's walkers on the same clock;
//! `--no-corridor-traffic` leaves it out.
//!
//! `--crowd` (off by default; `--no-crowd` as before, the frame unchanged):
//! the street's population follows the place and the hour, and a camera cut
//! arrives at a street already lived in.
//!
//! * The people by place and hour (eo-sim `CrowdDensity`, consts.rs's crowd
//!   density model) in place of the People setting's fixed 40 bodies in 55 m:
//!   each footway holds people by its street class, the storeys fronting it,
//!   its share of walk-in shops and of bars and restaurants (the frontage
//!   survey: every building edge of the city file with its storeys and its
//!   street-level use, `frontage_edges`), at the day's footfall or the
//!   evening economy's, within 150 m of the focus (the renderer's crowd
//!   tiers draw to 240 m), at most 400 bodies.
//! * The simulation's hour is the drawn hour (`--time-of-day`, and each
//!   cut's): without the switch it starts at noon whatever is drawn.
//! * A cut (the focus jumping more than `CUT_JUMP_M` between two frames, or
//!   the drawn hour jumping more than `CUT_HOUR_H`: a teleport, a capture
//!   card, a menu's time change) rebuilds the simulation round the new focus
//!   at the new hour from the network source already loaded, off the render
//!   thread, and runs `CUT_WARMUP_STEPS` fixed steps (walkers mid-walk, cars
//!   in flow and queued at the lights) before it replaces the running one:
//!   the street fills in one step, already settled, instead of ramping in
//!   from the disc's edge (or, in a capture that does not step the clock,
//!   never: the cards drew the simulation of the bench's first path, metres
//!   to kilometres away). The same focus, hour and network give the same
//!   street. `settle` waits for a pending cut (the captures call it).
//! * Where the people walk: the footways stand on the drawn walks and stop
//!   and cross at the drawn kerbs (`drawn_sections`, from eo-street's plan),
//!   an unsignalled street is crossed only at a mapped crosswalk
//!   (`crossing_points`), and the paved plazas the landmarks lay are crossed
//!   by walks of their own (`plaza_paths`).
//! * The bodies: kept apart and out of the vehicles, and no twins in sight
//!   (the feed's `separate`, eo-agents `feed::separate`).

mod corridor;

use crate::{Args, World};
use anyhow::Result;
use eo_agents::GpuAgent;
use eo_agents::catalog::AgentsJs;
use eo_agents::feed::{FeedThread, Feeder, Ground, car_half_base};
use eo_agents::library::Library;
use eo_player::traffic::{TrafficBodies, TrafficChassis, TrafficPose};
use eo_sim::consts::{PRESENTED_LENGTH, PRESENTED_WIDTH};
use eo_render::{GpuContext, Renderer};
use eo_sim::region::{Focus, People, Region, RegionConfig};
use eo_sim::vehicles::TrafficObstacle;
use eo_sim::{AsyncSim, World as SimWorld};
use glam::Vec3;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::time::Instant;

/// The simulation's resident network: tiles within this of the focus (as `sim_bench`).
pub const SIM_RADIUS_M: f64 = 600.0;
/// Re-stream the network when the focus has moved this far.
const RESTREAM_M: f64 = 32.0;
/// (`--npc-life`) Radius round the focus the props' legal kerb stalls are handed to the residents in.
const PROPS_STALL_RADIUS_M: f64 = 240.0;
/// (`--npc-life`) Distance the focus moves before the props' stalls are handed over again.
const PROPS_STALL_RESTREAM_M: f64 = 120.0;
/// Fixed steps run before the first frame so the population has filled in.
const WARMUP_STEPS: usize = 600;
pub const SEED_INT: u32 = eo_sim::vehicle_catalogue::RENDERED_SEED;
/// `--crowd`: a focus jump (m, between two pumps) or a drawn-hour jump (h)
/// this large is a cut, and the steps a cut's new simulation runs before it
/// is shown (10 s: a walker 13 m on, a car through a signal cycle's start).
const CUT_JUMP_M: f64 = eo_sim::consts::CROWD_RADIUS_M;
const CUT_HOUR_H: f64 = 0.25;
const CUT_WARMUP_STEPS: usize = 600;

/// `--crowd` (main.rs sets it before the runtime starts; see the module's head).
pub static CROWD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn crowd_on() -> bool {
    CROWD.load(std::sync::atomic::Ordering::Relaxed)
}

/// `--people-groups` (with `--crowd`; main.rs sets it): social groups keep
/// together (eo-sim `RegionConfig::groups`, `Crowd::keep_parties`).
pub static PEOPLE_GROUPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--people-crosswalks` (with `--crowd`; main.rs sets it): the walkers cross
/// on the zebras the street draws (eo-sim `NativeSource::with_zebras`).
pub static PEOPLE_CROSSWALKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--people-near` (captures; main.rs sets it): a warmed card hides the
/// simulated people only within `PEOPLE_NEAR_CLEAR_M` of its eye, not
/// `WARM_CLEAR_M`: a crew holds traffic out of a shot, not the people on the
/// walk round the camera.
pub static PEOPLE_NEAR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// (`--people-near`) the people hidden round a warmed card's eye: a person
/// nearer than this (and their bounding radius) would fill a street lens's
/// frame (a body 1.8 m tall is the whole height of a 30 degree frame at 3.4 m).
pub const PEOPLE_NEAR_CLEAR_M: f32 = 4.0;

/// `--people-windows` (with `--crowd`; main.rs sets it): a window-shopping
/// stop only in front of a shop's window (eo-sim `RegionConfig::windows`).
pub static PEOPLE_WINDOWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--people-stagger` (with `--crowd` and `--people-groups`; main.rs sets it):
/// a walking group's line turned from square by its own angle (eo-sim
/// `RegionConfig::stagger`).
pub static PEOPLE_STAGGER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `--people-evening` (with `--crowd`; main.rs sets it): the walk-in shops'
/// walkers by a neighbourhood commercial street's day, which holds into the
/// evening (eo-sim `shop_footfall`, `CrowdDensity::evening`).
pub static PEOPLE_EVENING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn people_groups() -> bool {
    PEOPLE_GROUPS.load(std::sync::atomic::Ordering::Relaxed)
}

fn people_crosswalks() -> bool {
    PEOPLE_CROSSWALKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The walk-in rule of the decal survey (streets.rs `cc0_survey`): a shop or
/// food `amenity`, or a retail / commercial `building`; not worship,
/// schools, services behind a lobby or parking. The evening economy's uses
/// count as `night` instead.
const NOT_SHOPS: &[&str] = &["place_of_worship", "school", "university", "kindergarten", "college", "parking", "fire_station", "police", "company", "social_facility", "clinic", "hospital", "doctors", "dentist", "toilets", "grave_yard", "prison", "townhall", "courthouse"];
const SHOP_BUILDINGS: &[&str] = &["retail", "commercial", "supermarket", "kiosk"];
const NIGHT_USES: &[&str] = &["bar", "pub", "restaurant", "nightclub", "biergarten", "theatre", "cinema", "arts_centre", "events_venue", "music_venue"];

/// `--crowd`: the walks of their own (eo-sim `NativeSource::with_paths`):
/// the city file's `pedestrian`, `footway` and `path` ways at grade (no
/// bridge, tunnel or layer) that are not a street's sidewalk or crossing (the
/// file lists those apart, `sidewalkWays` and `crossingWays`: the streets'
/// own footways stand for them): a plaza's, a promenade's, a park's paths.
pub fn walk_paths(paths: &eo_data::DataPaths, city: &eo_data::City) -> Vec<eo_sim::native::PathWay> {
    #[derive(serde::Deserialize)]
    struct Id {
        id: eo_data::RecordId,
    }
    #[derive(serde::Deserialize)]
    struct Lists {
        #[serde(rename = "sidewalkWays", default)]
        sidewalks: Vec<Id>,
        #[serde(rename = "crossingWays", default)]
        crossings: Vec<Id>,
    }
    let street_walks: std::collections::HashSet<String> = eo_data::read_maybe_gzip(&paths.sf("sf-city.json.gz"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Lists>(&b).ok())
        .map(|l| l.sidewalks.iter().chain(&l.crossings).map(|i| i.id.key()).collect())
        .unwrap_or_default();
    city.roads
        .iter()
        .filter(|r| matches!(r.highway.as_str(), "pedestrian" | "footway" | "path") && !r.bridge && !r.tunnel && r.layer == 0 && r.points64.len() >= 2 && !street_walks.contains(&r.id))
        .map(|r| eo_sim::native::PathWay { id: r.id.clone(), highway: r.highway.clone(), points: r.points64.clone() })
        .collect()
}

/// `--crowd`: the mapped crosswalks' middles (eo-sim
/// `NativeSource::with_crossings`): the city file's `crossingWays` (OSM
/// `footway=crossing`, marked, unmarked or signalled), on the scaled plan.
pub fn crossing_points(paths: &eo_data::DataPaths) -> Vec<[f64; 2]> {
    #[derive(serde::Deserialize)]
    struct Way {
        #[serde(default)]
        points: Vec<f64>,
    }
    #[derive(serde::Deserialize)]
    struct Lists {
        #[serde(rename = "crossingWays", default)]
        crossings: Vec<Way>,
    }
    let gs = eo_data::groundscale::scale();
    eo_data::read_maybe_gzip(&paths.sf("sf-city.json.gz"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Lists>(&b).ok())
        .map(|l| {
            l.crossings
                .iter()
                .filter(|w| w.points.len() >= 4)
                .map(|w| {
                    let n = w.points.len() / 2;
                    let (sx, sz) = w.points.chunks_exact(2).fold((0.0, 0.0), |a, c| (a.0 + c[0], a.1 + c[1]));
                    [sx / n as f64 * gs, sz / n as f64 * gs]
                })
                .collect()
        })
        .unwrap_or_default()
}

/// `--people-crosswalks`: the zebras the street draws (eo-sim
/// `NativeSource::with_zebras`): at each junction that earns paint, each
/// approach whose crossing is painted and fits its run (eo-street mesh.rs
/// `emit_approach_paint`'s rule), the middle of its band on the approach's
/// centreline (the band from the approach's trim plus the crosswalk
/// clearance, the junction's band depth deep). A structure's leg carries none.
pub fn drawn_zebras(sw: &eo_street::StreetWorld) -> Vec<[f64; 2]> {
    let o = &sw.o;
    let mut out = vec![];
    for node in sw.plan.nodes.iter().filter(|n| n.earns_paint) {
        for app in &node.approaches {
            let e = &sw.plan.entries[app.entry];
            if e.structure_leg.is_some() || !app.crossing_painted {
                continue;
            }
            let available = app.run_length - if app.at_start { e.trim_end } else { e.trim_start };
            let band0 = app.trim + o.crosswalk_clearance;
            let band1 = band0 + node.band_depth;
            if band1 + 0.4 > available {
                continue;
            }
            let d = 0.5 * (band0 + band1);
            let f = e.frame(if app.at_start { d } else { e.length - d }, false);
            out.push([f.x, f.z]);
        }
    }
    out
}

/// `--crowd`: the drawn street's cross-sections (eo-sim
/// `NativeSource::with_sections`): every straight piece of every drawn
/// carriageway's centreline with its half width and its walks (eo-street's
/// plan; a structure's leg into a junction is not drawn and is left out).
pub fn drawn_sections(sw: &eo_street::StreetWorld) -> Vec<eo_sim::native::DrawnSection> {
    sw.plan
        .entries
        .iter()
        .filter(|e| e.structure_leg.is_none() && e.half > 0.0)
        .flat_map(|e| e.points.windows(2).map(move |w| eo_sim::native::DrawnSection { a: w[0], b: w[1], half: e.half, walks: e.walks }))
        .collect()
}

/// Process-wide default for `--traffic-street-plan` set by `--play` / `--play-look`
/// (0 = unset, 1 = off, 2 = on). Explicit CLI flags always win.
static TRAFFIC_STREET_PLAN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Set the process-wide default for `--traffic-street-plan` (applied from `PlayGlobals`).
pub fn set_traffic_street_plan(on: bool) {
    TRAFFIC_STREET_PLAN.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

fn traffic_street_plan_from<I, S>(args: I, default: Option<bool>) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let explicit = args
        .into_iter()
        .filter(|arg| matches!(arg.as_ref(), "--traffic-street-plan" | "--no-traffic-street-plan"))
        .last()
        .map(|arg| arg.as_ref() == "--traffic-street-plan");
    explicit.or(default).unwrap_or(false)
}

/// Compare traffic using the paved cross-sections or the mapped road profile.
pub fn traffic_street_plan_on() -> bool {
    let default = match TRAFFIC_STREET_PLAN.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    };
    traffic_street_plan_from(std::env::args(), default)
}

fn live_model_footprints_wanted() -> bool {
    traffic_street_plan_on()
        && !std::env::args_os().any(|a| a == "--no-traffic-model-footprints")
        && std::env::var_os("EO_TRAFFIC_MODEL_FOOTPRINTS").is_none_or(|p| p.is_empty())
}

pub fn traffic_passing_on() -> bool {
    !std::env::args().any(|arg| arg == "--no-traffic-passing")
}

/// `--no-traffic-recycle-spread`: the car recycler's JS placement rule
/// (eo-sim `RegionConfig::recycle_spread`), which sent every recycled car
/// down the lane nearest the player, away from them.
pub fn traffic_recycle_spread_on() -> bool {
    !std::env::args().any(|arg| arg == "--no-traffic-recycle-spread")
}

/// `--crowd`: the paved plazas the landmarks lay (eo-landmarks `plaza::plan`
/// over sf-lots-parks, a footprint test from the drawn buildings): each
/// one's id and outer ring. None when the plazas do not load.
pub fn plaza_rings(root: &std::path::Path, sw: &eo_street::StreetWorld) -> Vec<(String, Vec<[f64; 2]>)> {
    let Ok((greens, water)) = eo_landmarks::plaza::load_areas(root) else { return vec![] };
    let k = &eo_landmarks::LandmarksJs::get().open_space.plaza;
    let plan = eo_landmarks::plaza::plan(k, &greens, &water, Some(&|x: f64, z: f64| sw.buildings.contains(x, z)));
    plan.plazas.iter().filter_map(|p| p.rings.first().map(|r| (p.id.clone(), r.clone()))).collect()
}

/// `--crowd`: the landmarks' walkable paving (`Structure::footway`: the
/// quay's apron along the seawall, the pier decks, the plazas' paving) as
/// triangles for the feed's `Decks`.
pub fn footway_decks(structures: &[eo_landmarks::set::Structure]) -> Vec<[[f32; 3]; 3]> {
    let mut out = vec![];
    for s in structures.iter().filter(|s| s.footway) {
        let p = &s.mesh.positions;
        let v = |i: u32| -> Option<[f32; 3]> { let k = 3 * i as usize; p.get(k..k + 3).map(|x| [x[0], x[1], x[2]]) };
        for t in s.mesh.indices.chunks_exact(3) {
            if let (Some(a), Some(b), Some(c)) = (v(t[0]), v(t[1]), v(t[2])) {
                out.push([a, b, c]);
            }
        }
    }
    out
}

pub(super) fn bridge_walk(access: Option<&eo_landmarks::access::AccessSet>, elevation: &eo_data::ElevationGrid) -> Arc<eo_agents::feed::Decks> {
    let drawn = match access.and_then(|set| set.deck("golden-gate-east-sidewalk")) {
        Some(deck) => eo_agents::feed::Decks::from_world_triangles(deck.walk.iter().copied()),
        None => {
            // The base bridge still draws the sidewalk with landmark access off.
            let deck = eo_net::game::base_bridge_walk(elevation);
            eo_agents::feed::Decks::from_world_triangles(deck.walk)
        }
    };
    Arc::new(drawn)
}

/// Coastal walk surfaces are part of the base world. Expanded crowds also
/// visit the optional plaza and pier routes.
pub(crate) fn walker_decks(world: &World, crowd: bool) -> Option<Arc<eo_agents::feed::Decks>> {
    let mut floors = if crowd { world.footway_decks.as_ref().clone() } else { Vec::new() };
    for promenade in &world.promenades {
        floors.extend_from_slice(&promenade.walk);
    }
    (!floors.is_empty()).then(|| Arc::new(eo_agents::feed::Decks::new(floors)))
}

/// Inset a plaza outline inward by `inset_m` along each edge's inward normal
/// so walkers on its outline and chord ends stand inside the paving and clear
/// of bordering building walls. Falls back to a smaller inset (or the original
/// ring) if a narrow peninsula would invert or self-intersect.
pub fn inset_plaza_ring(ring: &[[f64; 2]], inset_m: f64) -> Vec<[f64; 2]> {
    let mut r: Vec<[f64; 2]> = Vec::with_capacity(ring.len());
    for &p in ring {
        if r.last().is_none_or(|l| (l[0] - p[0]).hypot(l[1] - p[1]) > 1e-4) {
            r.push(p);
        }
    }
    if r.len() >= 2 && (r[0][0] - r[r.len() - 1][0]).hypot(r[0][1] - r[r.len() - 1][1]) <= 1e-4 {
        r.pop();
    }
    if r.len() < 3 || !(inset_m > 0.0) {
        return ring.to_vec();
    }
    let shoelace = |poly: &[[f64; 2]]| -> f64 {
        let mut a = 0.0;
        for i in 0..poly.len() {
            let (p, q) = (poly[i], poly[(i + 1) % poly.len()]);
            a += p[0] * q[1] - q[0] * p[1];
        }
        a * 0.5
    };
    let area0 = shoelace(&r);
    if area0.abs() < 1e-3 {
        return ring.to_vec();
    }
    let sign = if area0 > 0.0 { 1.0 } else { -1.0 };
    let inward = |a: [f64; 2], b: [f64; 2]| -> [f64; 2] {
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dz).max(1e-9);
        if sign > 0.0 { [-dz / l, dx / l] } else { [dz / l, -dx / l] }
    };
    let segs_cross = |a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]| -> bool {
        let orient = |p: [f64; 2], q: [f64; 2], s: [f64; 2]| (q[0] - p[0]) * (s[1] - p[1]) - (q[1] - p[1]) * (s[0] - p[0]);
        let (o1, o2, o3, o4) = (orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b));
        (o1 * o2 < -1e-9) && (o3 * o4 < -1e-9)
    };
    let n = r.len();
    for scale in [1.0, 0.65, 0.35] {
        let d = inset_m * scale;
        let mut cand = Vec::with_capacity(n);
        for i in 0..n {
            let prev = r[(i + n - 1) % n];
            let curr = r[i];
            let next = r[(i + 1) % n];
            let n0 = inward(prev, curr);
            let n1 = inward(curr, next);
            let denom = 1.0 + n0[0] * n1[0] + n0[1] * n1[1];
            let mut m = if denom > 0.25 {
                [(n0[0] + n1[0]) / denom, (n0[1] + n1[1]) / denom]
            } else {
                let s = [n0[0] + n1[0], n0[1] + n1[1]];
                let sl = s[0].hypot(s[1]);
                if sl > 1e-6 { [s[0] / sl, s[1] / sl] } else { n1 }
            };
            let ml = m[0].hypot(m[1]);
            if ml > 2.5 {
                m = [m[0] * 2.5 / ml, m[1] * 2.5 / ml];
            }
            cand.push([curr[0] + m[0] * d, curr[1] + m[1] * d]);
        }
        let area = shoelace(&cand);
        if area * sign <= 0.0 || area.abs() < area0.abs() * 0.1 {
            continue;
        }
        let inside_ok = (0..n).all(|i| {
            let p = cand[i];
            let q = cand[(i + 1) % n];
            let mid = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
            eo_street::point_in_ring(p[0], p[1], &r) && eo_street::point_in_ring(mid[0], mid[1], &r)
        });
        if !inside_ok {
            continue;
        }
        let mut self_hit = false;
        'outer: for i in 0..n {
            for j in i + 2..n {
                if i == 0 && j == n - 1 {
                    continue;
                }
                if segs_cross(cand[i], cand[(i + 1) % n], cand[j], cand[(j + 1) % n]) {
                    self_hit = true;
                    break 'outer;
                }
            }
        }
        if !self_hit {
            return cand;
        }
    }
    ring.to_vec()
}

/// `--crowd`: the plazas' walks (eo-sim `plaza_walks`): each crossed by
/// straight walks between points of its inset outline and walked round, set in
/// by the street standards' frontage zone plus half a throughway so walkers
/// stay inside the paving and clear of bordering building walls.
pub fn plaza_paths(rings: &[(String, Vec<[f64; 2]>)], inset_m: f64) -> Vec<eo_sim::native::PathWay> {
    rings.iter().flat_map(|(id, r)| eo_sim::native::plaza_walks(id, &inset_plaza_ring(r, inset_m))).collect()
}

/// `--crowd`: every building edge of the city file as a front the footways
/// are measured against (eo-sim `NativeSource::with_frontage`): its storeys
/// (the `levels` tag, else the resolved height over the kit's storey) and
/// its street-level use.
pub fn frontage_edges(city: &eo_data::City) -> Vec<eo_sim::native::FrontEdge> {
    let mut out = Vec::with_capacity(city.buildings.len() * 6);
    for b in &city.buildings {
        let n = b.ring.len();
        if n < 3 {
            continue;
        }
        let storeys = b.tags.levels.filter(|l| *l >= 1.0).unwrap_or(b.height as f64 / eo_kit::classify::STOREY_METRES).max(1.0) as f32;
        let am = b.tags.amenity.as_str();
        let night = NIGHT_USES.contains(&am);
        let shops = !night && ((!am.is_empty() && !NOT_SHOPS.contains(&am)) || SHOP_BUILDINGS.contains(&b.tags.building.as_str()));
        for i in 0..n {
            let (p, q) = (b.ring[i], b.ring[(i + 1) % n]);
            out.push(eo_sim::native::FrontEdge { a: [p[0] as f64, p[1] as f64], b: [q[0] as f64, q[1] as f64], storeys, shops, night });
        }
    }
    out
}

/// (`--car-traffic`; off by default, the cards as before) The capture cards'
/// streets as a player arriving there finds them (bench `--light-shots`):
/// before each card is drawn the simulation is built again round its eye
/// (`AgentRuntime::warm_traffic`, the game's own start: the network round
/// the focus, its cars and walkers placed and run `WARMUP_STEPS` fixed
/// steps), instead of the one built round the first view at start, which
/// never moves while the cards are drawn and leaves their streets empty.
static WARM_TRAFFIC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// While a warmed card is drawn, simulated agents whose body comes within
/// this of its eye are not drawn (no bus or walker filling the foreground:
/// the card's subject stays in view, as a crew holds traffic out of a shot).
pub const WARM_CLEAR_M: f32 = 8.0;
/// How long a card waits for its simulation and the feed's first build.
const WARM_WAIT_S: f64 = 120.0;

/// `--car-traffic` / `--no-car-traffic`.
pub fn set_warm_traffic(on: bool) {
    WARM_TRAFFIC.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn warm_traffic_on() -> bool {
    WARM_TRAFFIC.load(std::sync::atomic::Ordering::Relaxed)
}

/// (`--car-density`; off by default, the JS pool as before) The traffic by
/// street class and hour (eo-sim `TrafficDensity`): each lane round the focus
/// carries its class's density at the drawn hour's share of the busiest
/// (`lane_density_per_km`, `hour_footfall`), the fleet up to
/// `DENSE_VEHICLE_POOL` cars, the local recycler keeping the near streets'
/// share; the capture cards take it at their own hour.
static CAR_DENSITY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `--car-density` / `--no-car-density`.
pub fn set_car_density(on: bool) {
    CAR_DENSITY.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn car_density_on() -> bool {
    CAR_DENSITY.load(std::sync::atomic::Ordering::Relaxed)
}

/// Opt-in living-city traffic incidents (`--traffic-incidents`, OFF by default).
static TRAFFIC_INCIDENTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Opt-in emergency response dispatch (`--traffic-emergencies`, OFF by default).
static TRAFFIC_EMERGENCIES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Incident smoke/debris/injury visual FX (`--no-injury-fx` disables).
static INJURY_FX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn set_traffic_incidents(on: bool) {
    TRAFFIC_INCIDENTS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn set_traffic_emergencies(on: bool) {
    TRAFFIC_EMERGENCIES.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub fn set_injury_fx(on: bool) {
    INJURY_FX.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
pub fn injury_fx() -> bool {
    INJURY_FX.load(std::sync::atomic::Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug)]
pub struct AgentOpts {
    pub on: bool,
    pub occupants: bool,
    pub density: u32,
    /// `--car-detail` (0 as before): the library's far bodies and the renderer's vehicle tiers.
    pub car_detail: u8,
    /// `--crowd` (false as before): the population by place and hour, cuts settled.
    pub crowd: bool,
    /// `--npc-life` (all off as before): resident routines, cars, social encounters, props;
    /// `--npc-hero`, `--player-dna`: the near-field hero (all off as before).
    pub npc: crate::quality::NpcLifeOptions,
    /// `--pigeons` (off as before): rock-pigeon flocks where rock pigeons live (eo-sim `fauna`).
    pub pigeons: bool,
    /// (`--npc-hero` on `--quality hyper`) 64 people posed live, not 24, and 2048 px head maps.
    pub hero_hyper: bool,
}

impl Default for AgentOpts {
    fn default() -> Self {
        Self { on: true, occupants: false, density: 1, car_detail: 0, crowd: false, npc: crate::quality::NpcLifeOptions::OFF, pigeons: false, hero_hyper: false }
    }
}

/// (`--player-dna [preset|seed]`) The player's identity as `(preset, seed)` in the pack's
/// catalog: a preset's name or index, a seed (decimal or 0x hex), a spec the catalog
/// resolves; no spec (or no pack) the default preset.
pub fn resolve_player_dna_input(lib: &Library, spec: Option<&str>, default_preset: usize) -> (Option<usize>, u64) {
    let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("default")) else {
        return (Some(default_preset), 0);
    };
    let Some(cat) = lib.human_dna.as_ref() else {
        return (Some(default_preset), 0);
    };
    if let Some(idx) = cat.identities.iter().position(|id| id.id.eq_ignore_ascii_case(raw)) {
        return (Some(idx), 0);
    }
    if let Some(seed) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")).and_then(|h| u64::from_str_radix(h, 16).ok()) {
        return (None, seed);
    }
    if let Ok(n) = raw.parse::<u64>() {
        return if (n as usize) < cat.identities.len() { (Some(n as usize), 0) } else { (None, n) };
    }
    match cat.resolve_spec(raw) {
        Some(dna) => (None, dna.seed),
        None => (Some(default_preset), 0),
    }
}

/// (`--npc-hero`) The camera and the air the live poses and the faces read: the drawn camera,
/// unless it is another place's (a capture places its people before it draws its own camera),
/// then the focus at eye height.
fn hero_feed_context(renderer: &Renderer, focus: [f64; 3], last_hour: f64, player: Option<eo_agents::feed::PlayerHeroInput>) -> eo_agents::feed::FeedContext {
    let w = renderer.look.sky.weather();
    let eye = renderer.look.current_camera().map(|(_, eye, _, _)| eye).filter(|e| (f64::from(e.x) - focus[0]).hypot(f64::from(e.z) - focus[1]) < 40.0);
    // the focus's ground height is found by the feed's thread (`cam_on_ground`).
    let cam_pos = eye.map_or([focus[0] as f32, 0.0, focus[1] as f32], |e| e.to_array());
    let sun = if (6.5..19.0).contains(&last_hour) { (w.profile.brightness as f32).clamp(0.2, 1.0) } else { 0.05 };
    eo_agents::feed::FeedContext {
        cam_pos,
        ev100: 4.0 + 9.5 * sun,
        cold_fog: (w.profile.marine / eo_sky::weather::MARINE_FOG_SIGMA).clamp(0.0, 1.0) as f32,
        rain_wetness: w.wetness.clamp(0.0, 1.0) as f32,
        wind_world: [w.wind[0] as f32, 0.0, w.wind[1] as f32],
        player,
        cam_on_ground: eye.is_none(),
    }
}

/// (`--npc-hero`) The hero instances moved onto their walkers' physical bodies (`--pedestrian-physics`).
fn patch_hero_with_physical_walkers(hero: &eo_agents::HeroFrameOutput, list: &[GpuAgent]) -> eo_agents::HeroFrameOutput {
    let mut patched = hero.clone();
    for inst in &mut patched.instances {
        if let Some(a) = list.get(inst.mesh_slice[3] as usize) {
            inst.pos_scale[0] = a.pos[0];
            inst.pos_scale[1] = a.pos[1];
            inst.pos_scale[2] = a.pos[2];
            inst.rot = a.rot;
        }
    }
    patched
}

#[derive(Clone, Debug, Default)]
pub struct AgentFrameStats {
    /// Render thread: post + pick up + compose + upload, ms.
    pub cpu_ms: f64,
    pub uploaded: usize,
    pub upload_bytes: usize,
    /// The feed thread's last build, ms.
    pub feed_ms: f64,
}

struct TrafficModels {
    catalog: AgentsJs,
    chassis: Vec<Option<TrafficChassis>>,
}

impl TrafficModels {
    fn load(lib: &Library) -> Result<Self> {
        let scale = eo_data::groundscale::vehicles() as f32;
        let mut chassis = vec![None; lib.models.len()];
        for &id in lib.meta.vehicle_models.values() {
            let Some(geometry) = lib.vehicle_chassis_geometry(id, scale) else { continue };
            chassis[id as usize] = Some(TrafficChassis::Mesh {
                min: glam::Vec3::from_array(geometry.min_xyz_m),
                max: glam::Vec3::from_array(geometry.max_xyz_m),
                wheels: geometry.wheels_xz_m,
                wheel_radius: geometry.wheel_radius_m,
            });
        }
        Ok(Self { catalog: AgentsJs::load()?, chassis })
    }

    fn parked_target(&self, lib: &Library, a: &GpuAgent, props: Option<&crate::props::PropsRuntime>) -> Option<eo_player::traffic_contact::TrafficTarget> {
        let name = lib.meta.model_names.get(a.model as usize)?;
        // Parked instances and the cached meshes use the same vehicle scale.
        let chassis = match self.chassis.get(a.model as usize).copied().flatten() {
            Some(mesh) => mesh,
            None => {
                let spec = props?.parked_spec(name)?;
                TrafficChassis::Class { width: spec.width as f32 * a.scale, length: spec.length as f32 * a.scale }
            }
        };
        let fwd = glam::Quat::from_array(a.rot) * glam::Vec3::Z;
        Some(eo_player::traffic_contact::TrafficTarget {
            model: eo_player::traffic_contact::TrafficModel::from_body(name),
            parked: true, speed: 0.0,
            pose: TrafficPose { id: parked_id(a), datum: a.pos, yaw: fwd.x.atan2(fwd.z), pitch: fwd.y.asin(), chassis },
        })
    }

    fn select(&self, lib: &Library, entity: u32, kind: u16) -> Option<(TrafficChassis, f64, eo_player::traffic_contact::TrafficModel)> {
        self.select_with_hint(lib, entity, kind, eo_sim::output::VehicleBodyHint::Auto)
    }

    /// `select`, with (`--npc-life`) a resident's car's body class in place of the traffic pick.
    fn select_with_hint(&self, lib: &Library, entity: u32, kind: u16, hint: eo_sim::output::VehicleBodyHint) -> Option<(TrafficChassis, f64, eo_player::traffic_contact::TrafficModel)> {
        // This contact fleet only simulates motor vehicles. An exposed bicycle
        // must never be promoted to a full-size car at close distance.
        if kind == eo_sim::output::KIND_BICYCLE && lib.meta.bicycle.is_some() { return None; }
        let (body, model) = hint
            .body_name()
            .and_then(|name| lib.model(name).map(|m| (name, m)))
            .or_else(|| lib.traffic_model(&self.catalog, SEED_INT, entity, kind))?;
        let chassis = match self.chassis.get(model as usize).copied().flatten() {
            Some(chassis) => chassis,
            None => {
                let scale = eo_data::groundscale::vehicles() as f32;
                TrafficChassis::Class {
                    length: *PRESENTED_LENGTH.get(kind as usize)? * scale,
                    width: *PRESENTED_WIDTH.get(kind as usize)? * scale,
                }
            }
        };
        let actual = lib.meta.model_names.get(model as usize).map_or(body, String::as_str);
        Some((chassis, car_half_base(&lib.models[model as usize]), eo_player::traffic_contact::TrafficModel::from_body(actual)))
    }
}

/// Shared one-shot slot carrying cooked vehicle footprints from `eo-agents-load`
/// to any concurrent or subsequent `eo-agents-sim-build` thread without races.
#[derive(Default)]
struct FootprintSlot {
    state: std::sync::Mutex<Option<Option<Arc<eo_sim::vehicle_catalogue::ScaleReport>>>>,
    ready: std::sync::Condvar,
}

impl FootprintSlot {
    fn set(&self, report: Option<Arc<eo_sim::vehicle_catalogue::ScaleReport>>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(report);
            self.ready.notify_all();
        }
    }

    fn wait(&self) -> Option<Arc<eo_sim::vehicle_catalogue::ScaleReport>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.is_none() {
            guard = self.ready.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.as_ref().and_then(|r| r.clone())
    }
}

struct FootprintGuard(Arc<FootprintSlot>);

impl Drop for FootprintGuard {
    fn drop(&mut self) {
        self.0.set(None);
    }
}

fn scale_report_from_library(lib: &Library, catalog: &AgentsJs) -> Result<eo_sim::vehicle_catalogue::ScaleReport> {
    let scale = eo_data::groundscale::vehicles() as f32;
    let avatar_height_m = lib
        .meta
        .family_heights
        .first()
        .copied()
        .filter(|h| h.is_finite() && *h > 0.0)
        .map_or(1.75, f64::from);
    let vehicles: Vec<_> = lib
        .meta
        .vehicle_models
        .iter()
        .map(|(name, &model)| {
            let physical_chassis = lib.vehicle_chassis_geometry(model, scale).filter(|g| g.valid());
            let chassis_contact = if physical_chassis.is_some() {
                None
            } else {
                lib.vehicle_chassis_bounds(model).and_then(|(min, max)| {
                    let min_xz = [f64::from(min.x * scale), f64::from(min.z * scale)];
                    let max_xz = [f64::from(max.x * scale), f64::from(max.z * scale)];
                    let valid = (0..2).all(|i| {
                        let d = max_xz[i] - min_xz[i];
                        d.is_finite() && d > 0.0
                    });
                    valid.then(|| serde_json::json!({ "min_xz_m": min_xz, "max_xz_m": max_xz }))
                })
            };
            serde_json::json!({
                "model": name,
                "scale": scale,
                "physical_chassis": physical_chassis,
                "chassis_contact": chassis_contact,
            })
        })
        .collect();
    let simulation_footprints: Vec<_> = [
        ("sedan", eo_sim::output::KIND_SEDAN),
        ("taxi", eo_sim::output::KIND_TAXI),
        ("truck", eo_sim::output::KIND_TRUCK),
        ("bus", eo_sim::output::KIND_BUS),
    ]
    .into_iter()
    .map(|(kind, code)| {
        serde_json::json!({
            "kind": kind,
            "catalogue_models": catalog.pool(code),
        })
    })
    .collect();
    let payload = serde_json::json!({
        "avatar_height_m": avatar_height_m,
        "vehicles": vehicles,
        "simulation_footprints": simulation_footprints,
    });
    let bytes = serde_json::to_vec(&payload)?;
    let report = eo_sim::vehicle_catalogue::ScaleReport::read(bytes.as_slice())?;
    report.require_vehicle_scale(scale)?;
    Ok(report)
}

/// (`--npc-life`) What the render thread hands the simulation thread for the
/// residents each frame: the rain (`f32` bits, 0..1) and the player's feet.
struct LifeShared {
    rain_bits: std::sync::atomic::AtomicU32,
    player_pos: std::sync::Mutex<Option<[f64; 3]>>,
}

impl Default for LifeShared {
    fn default() -> Self {
        Self { rain_bits: std::sync::atomic::AtomicU32::new(0.0f32.to_bits()), player_pos: std::sync::Mutex::new(None) }
    }
}

/// (`--npc-life`) What a simulation build needs for the residents.
#[derive(Clone, Default)]
struct LifeContext {
    npc: crate::quality::NpcLifeOptions,
    places: Option<Arc<eo_data::places::PlaceIndex>>,
    paths: Option<eo_data::DataPaths>,
    /// 21 Beaver Street's front door (position, outward normal, floor height) when the house is loaded.
    beaver_door: Option<([f64; 2], [f64; 2], f64)>,
    /// (`--supermarket`) the walkable market's floor height when it is loaded: the residents shop in it.
    supermarket_floor: Option<f64>,
    /// The drawn hour the residents' day starts at (their routines follow the clock).
    hour: f64,
    /// (`--npc-life` dogs) where a dog may pee (hydrants, post boxes, bike posts, bus-stop
    /// poles; world metres) and the ground it reads for SlideDown.
    dog_spots: Option<Arc<Vec<[f64; 2]>>>,
    dog_ground: Option<eo_sim::life::DogGroundFn>,
}

pub struct AgentRuntime {
    pub opts: AgentOpts,
    pub driver_eye: Option<Vec3>,
    traffic_obstacle: Option<TrafficObstacle>,
    on_foot_player: Option<TrafficObstacle>,
    pub lib: Option<Arc<Library>>,
    traffic_models: Option<TrafficModels>,
    lib_rx: Option<Receiver<Result<(Library, TrafficModels, Option<String>), String>>>,
    sim_rx: Option<Receiver<Result<(SimWorld, Arc<eo_sim::native::NativeSource>), String>>>,
    /// The corridor layer's hour (written from the look's time of day each pump).
    corridor_hour: Option<Arc<AtomicU64>>,
    /// The look's time of day at the last pump (the hour a rebuilt corridor layer starts at).
    last_hour: f64,
    /// The Golden Gate deck's ground grid (the drawn terrain under it), for the corridor layer.
    gg_ground: Option<Arc<eo_landmarks::GroundGrid>>,
    pub sim: Option<AsyncSim>,
    feed: Option<FeedThread>,
    feed_failed: bool,
    ground: Ground,
    /// the grade-separated roads beside the ground (`--structures`), handed to the feed.
    structures: Option<Arc<eo_structures::StructureWorld>>,
    pub(crate) physical_traffic: eo_agents::feed::TrafficPoses,
    vehicle_slots: Vec<eo_agents::feed::VehicleSlot>,
    traffic_observations: Option<Vec<eo_sim::vehicles::TrafficObservation>>,
    model_footprints: Arc<FootprintSlot>,
    walker_slots: Vec<eo_agents::feed::WalkerSlot>,
    /// (`--npc-life` dogs) the dogs the feed drew last, with their clips (audio.rs plays their sounds).
    pub dog_sounds: Vec<eo_agents::feed::DogSound>,
    physical_walkers: std::collections::HashMap<u64, eo_player::people_contact::WalkerPose>,
    posed_agents: Vec<GpuAgent>,
    reset_walkers: bool,
    last: Option<Arc<Vec<GpuAgent>>>,
    /// (`--npc-hero`) the feed's latest near-field hero output (None without it).
    last_hero: Option<Arc<eo_agents::HeroFrameOutput>>,
    /// (`--npc-hero`) the hero renderer holds `last_hero`'s frame: a pump with no new one
    /// writes only the list (the heroes' bones and weights are as they were).
    hero_on_gpu: bool,
    /// (`--player-dna`) the player posed with the people this frame, and its identity spec.
    player_hero_input: Option<eo_agents::feed::PlayerHeroInput>,
    player_dna: Option<String>,
    last_steps: u64,
    last_corridor_steps: u64,
    scratch: Vec<GpuAgent>,
    /// Instances the caller adds this frame (the player and the player's car).
    pub extras: Vec<GpuAgent>,
    pub(super) test_rows: Vec<[f32; 4]>,
    /// the parked cars near the camera (static instances, set each frame).
    pub parked: Vec<GpuAgent>,
    pub started: Instant,
    pub sim_ready_ms: Option<f64>,
    pub lib_ready_ms: Option<f64>,
    pub errors: Vec<String>,
    pub sim_time: f64,
    /// the frame to draw this frame, posted by the online client (`--connect`) instead of a local simulation.
    pub remote: Option<eo_sim::world::Frame>,
    pub remote_traffic: eo_agents::feed::TrafficPoses,
    /// leave the simulated people out of the upload (the people pass A/B; extras stay).
    pub hide_people: bool,
    remote_mode: bool, // net
    /// `--smooth-time`: the drawn hour as anchored to the simulation's clock
    /// (the look's hour then, the simulation time then, the hour last set).
    clock: Option<(f64, f64, f64)>,
    /// groundscale (captures only, empty otherwise): simulated agents whose bounding
    /// radius comes within these (point, horizontal margin) of the point are not drawn
    /// (a traffic car driven through the player's car or the lens; the simulation does
    /// not see the player's car).
    pub hide_near: Vec<([f32; 3], f32)>,
    /// (`--scale-card` only, empty otherwise) the parked cars standing at these
    /// points (within 5 cm) are left out when the settle places them
    /// (props.rs `sync_parked`): a car between a measurement's camera and what it measures.
    pub hide_parked: Vec<[f32; 3]>,
    /// online (`net.rs`): street people drawn in one of these bodies are
    /// drawn in the other (from, to) instead, so no passer-by wears a
    /// player's body (empty: as simulated).
    pub remap_people: Vec<(u32, u32)>,
    /// `--crowd`: the city file (the frontage survey's buildings), the
    /// network source once loaded (a cut builds from it), the hour the
    /// simulation starts at, the last pump's focus and drawn hour, the cut
    /// being built (its focus and hour), and the feed post the cut's first
    /// frame went out as (cleared once its instances are back).
    city: Option<Arc<eo_data::City>>,
    source: Option<Arc<eo_sim::native::NativeSource>>,
    start_hour: f64,
    /// (`--car-density`) the hour the traffic's density is taken at (the start's; a warmed card's own)
    traffic_hour: f64,
    last_focus: Option<([f64; 3], f64)>,
    cut_rx: Option<(Receiver<Result<SimWorld, String>>, [f64; 3], f64)>,
    cut_post: Option<u64>,
    /// `--crowd`: cuts made (the capture JSON reports them).
    pub cuts: u64,
    /// `--crowd`: the paved plazas (set by the simulation's builder, handed to the feed).
    plazas: Arc<std::sync::Mutex<Option<Arc<eo_agents::feed::Plazas>>>>,
    /// `--crowd`: the landmarks' walkable paving (handed to the feed).
    decks: Option<Arc<eo_agents::feed::Decks>>,
    bridge_walk: Option<Arc<eo_agents::feed::Decks>>,
    /// (`--npc-life`) the place index, the data paths and the house's door the residents read.
    places: Option<Arc<eo_data::places::PlaceIndex>>,
    paths: Option<eo_data::DataPaths>,
    beaver_door: Option<([f64; 2], [f64; 2], f64)>,
    /// (`--supermarket` with `--npc-life`) the walkable market's floor height (None without it).
    supermarket_floor: Option<f64>,
    life_shared: Arc<LifeShared>,
    /// (`--npc-life`) the legal kerb stalls residents' cars hold now (props' parked cars leave them).
    occupied_stalls: std::collections::HashSet<u64>,
    /// (`--npc-life`) the drawn hour the next simulation build starts the residents' day at.
    life_hour: f64,
    /// (`--npc-life` dogs) the pee spots and the ground the dogs read (`LifeContext`).
    dog_spots: Option<Arc<Vec<[f64; 2]>>>,
    dog_ground: Option<eo_sim::life::DogGroundFn>,
    /// (`--pigeons`) the habitat's sources (taken at start), the habitat once built (kept
    /// across simulation rebuilds), and the flocks' input handle.
    habitat_src: Option<Arc<crate::fauna::HabitatSources>>,
    habitat: Option<Arc<eo_sim::fauna::Habitat>>,
    fauna: Option<eo_sim::fauna::FaunaHandle>,
    /// (`--npc-interact`; false by default, set by play.rs) the on-foot player bumps the
    /// walkers near it (dynamic bodies within 14 m) and can take a stopped simulated car (F).
    pub npc_interact: bool,
    /// (`--npc-interact`) simulated cars the player took, left out of the colliders until
    /// the simulation's frame no longer has them.
    stolen_sim_vehicles: std::collections::HashSet<u32>,
}

/// One region around `focus` at `density` times the default population;
/// with `crowd` (`--crowd`) the people by place and `hour` instead of the
/// People setting's disc, the clock starting at `hour` (else noon, as before).
/// (`--npc-life` dogs) Where a dog may pee: the surveyed hydrants, post boxes,
/// bike posts and bus-stop poles (eo-props' furniture survey, world metres on
/// the scaled plan).
fn dog_spots() -> Vec<[f64; 2]> {
    let Ok(f) = eo_props::furniture::data::FurnitureJs::load() else { return vec![] };
    ["hydrant", "postBox", "bicycleParking", "busStop"]
        .iter()
        .filter_map(|k| f.street_points.features.get(*k))
        .flat_map(|p| p.xz.chunks_exact(2).map(|c| [c[0], c[1]]))
        .collect()
}

/// The ground the dogs stand on (the street's drawn surface where there is one).
fn ground_for_dogs(world: &World) -> Ground {
    match &world.street {
        Some(s) => Ground::Street(s.world.clone()),
        None => Ground::Elevation(Arc::new(world.elevation.clone())),
    }
}

/// (`--npc-life` dogs) The ground a dog reads for SlideDown: its height, and
/// park grass where the land cover is grassland (ESA WorldCover class 30).
fn dog_ground(paths: &eo_data::DataPaths, ground: Ground) -> eo_sim::life::DogGroundFn {
    let cover = eo_data::LandCover::load(paths).ok().map(Arc::new);
    Arc::new(move |p: [f64; 2]| {
        let height = ground.y(p[0], p[1]);
        height.is_finite().then(|| eo_sim::life::DogGround { height, park_grass: cover.as_ref().is_some_and(|c| c.class_at(p[0], p[1]) == 30) })
    })
}

fn region_config(density: u32, crowd: Option<f64>, traffic: Option<f64>, npc: crate::quality::NpcLifeOptions) -> RegionConfig {
    let mut cfg = RegionConfig::game_default(SEED_INT);
    cfg.recycle_spread = traffic_recycle_spread_on();
    let n = density.max(1) as usize;
    if let Some(hour) = traffic {
        // (`--car-density`) the traffic by street class at the hour
        cfg.vehicle_pool = eo_sim::consts::DENSE_VEHICLE_POOL;
        cfg.traffic = Some(eo_sim::region::TrafficDensity::standard(hour.rem_euclid(24.0)));
    }
    cfg.vehicle_pool *= n;
    if let People::Bubble(b) = &mut cfg.people {
        b.max_bodies *= n;
    }
    if let Some(hour) = crowd {
        cfg.hour = hour.rem_euclid(24.0);
        cfg.crowd = Some(eo_sim::consts::CrowdDensity { evening: PEOPLE_EVENING.load(std::sync::atomic::Ordering::Relaxed), ..eo_sim::consts::CrowdDensity::standard(n as f64) }); // (`--people-evening`)
        cfg.groups = people_groups(); // (`--people-groups`) the groups keep together
        cfg.windows = PEOPLE_WINDOWS.load(std::sync::atomic::Ordering::Relaxed); // (`--people-windows`) browsing at shop windows only
        cfg.stagger = PEOPLE_STAGGER.load(std::sync::atomic::Ordering::Relaxed); // (`--people-stagger`) the groups' lines turned
    }
    cfg.incidents.incidents = TRAFFIC_INCIDENTS.load(std::sync::atomic::Ordering::Relaxed);
    cfg.incidents.emergencies = TRAFFIC_EMERGENCIES.load(std::sync::atomic::Ordering::Relaxed);
    cfg.incidents.injury_fx = INJURY_FX.load(std::sync::atomic::Ordering::Relaxed);
    // (`--npc-life`) the residents' parts; all off without it.
    cfg.npc_routines = npc.routines;
    cfg.npc_dogs = npc.dogs(); // (`--npc-life`, `--no-npc-dogs`) the dogs' actions
    cfg.npc_vehicles = npc.vehicles;
    cfg.npc_social = npc.social;
    cfg.joggers = eo_agents::motion::realistic_gait();
    cfg
}

// A parked slot's authored coordinates survive ring sorting and tile recooks.
// The upper bits separate parking slots, regional traffic and corridor traffic.
fn parked_id(instance: &GpuAgent) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    instance.pos.map(f32::to_bits).hash(&mut hash);
    (1 << 62) | (hash.finish() & ((1 << 62) - 1))
}

fn apply_walker_poses(agents: &mut [GpuAgent], slots: &[eo_agents::feed::WalkerSlot],
    poses: &std::collections::HashMap<u64, eo_player::people_contact::WalkerPose>, library: Option<&Library>) {
    for slot in slots {
        if let Some(p) = poses.get(&slot.id) {
            let a = &mut agents[slot.index];
            if a.model != p.model || glam::Vec3::from_array(slot.feet).distance_squared(glam::Vec3::from_array(p.route_feet)) >= 36.0 { continue; }
            a.pos = p.feet;
            a.rot = p.rotation;
            a.speed = p.walking_speed;
            a.anim = library.map_or(p.phase, |lib| lib.meta.motion.walk_anim(slot.style, p.phase.into()));
            if a.steer >= 1.0 {
                // Keep explicit blend weights aligned when physics slows or halts a walker.
                let t = ((p.walking_speed - 0.08) / 0.50).clamp(0.0, 1.0);
                let phys_w = t * t * (3.0 - 2.0 * t);
                if a.clip == eo_agents::CLIP_WALK && p.walking_speed < 1.8 {
                    a.clip = eo_agents::CLIP_IDLE;
                    a.steer = eo_agents::locomotion::encode_blend(phys_w);
                } else if a.clip != eo_agents::CLIP_WALK {
                    let cur_w = (a.steer - 1.0).clamp(0.0, 1.0);
                    a.steer = eo_agents::locomotion::encode_blend(cur_w.min(phys_w));
                }
            }
        }
    }
}

fn apply_vehicle_poses(
    agents: &mut [GpuAgent],
    slots: &[eo_agents::feed::VehicleSlot],
    poses: &eo_agents::feed::TrafficPoses,
) {
    for slot in slots {
        if let Some(&(pos, rot, speed)) = poses.get(&slot.id)
            && let Some(a) = agents.get_mut(slot.index)
        {
            a.pos = pos;
            a.rot = rot;
            a.speed = speed;
        }
    }
}

fn surface_level(
    ground: &Ground,
    structures: Option<&eo_structures::StructureWorld>,
    x: f64,
    y: f64,
    z: f64,
) -> i8 {
    let mut level = 0;
    let mut distance = (y - ground.y(x, z)).abs();
    if let Some(structures) = structures {
        for (l, deck) in structures.decks_at(x, z) {
            let d = (y - deck.y).abs();
            if d < distance {
                level = l;
                distance = d;
            }
        }
    }
    level
}

fn map_traffic_observations(
    active: impl IntoIterator<Item = (u64, [f64; 3], f64, f64, f64)>,
    ground: &Ground,
    structures: Option<&eo_structures::StructureWorld>,
) -> Vec<eo_sim::vehicles::TrafficObservation> {
    active
        .into_iter()
        .map(|(id, datum, yaw, length, width)| {
            let fleet_id = ((id >> 32) == 0 && (id >> 62) == 0).then_some(id as u32);
            let level = surface_level(ground, structures, datum[0], datum[1], datum[2]);
            eo_sim::vehicles::TrafficObservation {
                fleet_id,
                obstacle: TrafficObstacle {
                    pos: [datum[0], datum[2]],
                    yaw,
                    length,
                    width,
                    level,
                },
                surface_y: datum[1],
            }
        })
        .collect()
}

impl AgentRuntime {
    /// Start loading (library, simulation network) around `focus` = (x, z, yaw).
    pub fn start(world: &World, args: &Args, focus: [f64; 3]) -> Self {
        Self::start_mode(world, args, focus, false)
    }

    /// the library and the feed only; the frames come from the server (`remote`).
    pub fn start_remote(world: &World, args: &Args) -> Self {
        Self::start_mode(world, args, [0.0; 3], true)
    }

    fn start_mode(world: &World, args: &Args, focus: [f64; 3], remote_mode: bool) -> Self {
        let opts = AgentOpts { on: args.agents, occupants: args.vehicle_occupants, density: args.agent_density, car_detail: args.car_detail, crowd: crowd_on(), npc: args.npc, pigeons: args.pigeons, hero_hyper: args.quality == crate::quality::Quality::Hyper };
        let ground = match &world.street {
            Some(s) => Ground::Street(s.world.clone()),
            None => Ground::Elevation(Arc::new(world.elevation.clone())),
        };
        // (`--npc-life`) 21 Beaver Street's front door, a venue residents may enter, when the house is loaded.
        let supermarket_floor = world.supermarket.as_ref().filter(|_| opts.npc.any_sim()).map(|sm| sm.floor_y());
        let beaver_door = world.house.as_ref().filter(|_| opts.npc.any_sim()).map(|h| {
            let p = h.entry_position();
            let yaw = h.entry_yaw();
            ([p.x, p.z], [-yaw.sin(), -yaw.cos()], p.y)
        });
        let mut rt = AgentRuntime {
            opts,
            driver_eye: None,
            traffic_obstacle: None,
            on_foot_player: None,
            lib: None,
            traffic_models: None,
            lib_rx: None,
            sim_rx: None,
            corridor_hour: None,
            last_hour: f64::NAN,
            gg_ground: None,
            sim: None,
            feed: None,
            feed_failed: false,
            ground,
            structures: world.structures.clone(),
            physical_traffic: Default::default(),
            vehicle_slots: Vec::new(),
            traffic_observations: None,
            model_footprints: Arc::new(FootprintSlot::default()),
            remote_traffic: Default::default(),
            walker_slots: Vec::new(),
            dog_sounds: Vec::new(),
            physical_walkers: Default::default(),
            posed_agents: Vec::new(),
            reset_walkers: false,
            last: None,
            last_hero: None,
            hero_on_gpu: false,
            player_hero_input: None,
            player_dna: None,
            last_steps: 0,
            last_corridor_steps: 0,
            scratch: vec![],
            extras: vec![],
            test_rows: vec![],
            parked: vec![], // props
            hide_near: vec![],
            hide_parked: vec![],
            remap_people: vec![],
            started: Instant::now(),
            sim_ready_ms: None,
            lib_ready_ms: None,
            errors: vec![],
            sim_time: 0.0,
            remote: None,  // net
            remote_mode,
            hide_people: false, // people
            clock: None, // smooth time
            // `--crowd`
            city: opts.crowd.then(|| world.city.clone()),
            source: None,
            start_hour: args.time_of_day,
            traffic_hour: args.time_of_day,
            last_focus: None,
            cut_rx: None,
            cut_post: None,
            cuts: 0,
            plazas: Default::default(),
            decks: if opts.on { walker_decks(world, opts.crowd) } else { None },
            bridge_walk: world.bridge_walk.clone(),
            places: world.places.clone(),
            paths: opts.npc.any_sim().then(|| world.paths.clone()),
            beaver_door,
            supermarket_floor,
            life_shared: Arc::new(LifeShared::default()),
            occupied_stalls: std::collections::HashSet::new(),
            life_hour: args.time_of_day,
            dog_spots: opts.npc.dogs().then(|| Arc::new(dog_spots())),
            dog_ground: opts.npc.dogs().then(|| dog_ground(&world.paths, ground_for_dogs(world))),
            habitat_src: opts.pigeons.then(|| Arc::new(crate::fauna::HabitatSources::from_world(world))),
            habitat: None,
            fauna: None,
            npc_interact: false,
            stolen_sim_vehicles: std::collections::HashSet::new(),
        };
        rt.player_dna = args.player_dna.clone(); // (`--player-dna`)
        if !opts.on {
            rt.model_footprints.set(None);
            return rt;
        }
        let repo = world.paths.repo_root.clone();
        let cache = crate::cache_dir(args);
        let test_character = args.test_character.clone();
        // the Rocketbox people unless `--no-rocketbox` (or no copy in the people folder: external/people or EO_PEOPLE_ROOT): then none.
        let people = if args.rocketbox { eo_agents::library::PeopleSource::from_env() } else { eo_agents::library::PeopleSource::Off };
        // (`--car-detail`) each body's far slot its own simplified body instead of three boxes.
        // (`--car-materials`) each vehicle material's role and the plates' own coordinates;
        // (`--car-contact`) the bodies' occluder boxes, cooked with them (nothing of the
        // roles draws without `--car-materials`'s shader code); (`--people-motion`) the
        // people's heads held steady in the bake; (`--people-idles`) the wider standing repertoire.
        // (`--car-panels`) the panels' filter and the badges, cooked with the cars' materials.
        // (`--fleet-v4`) the bodies fleet-v4 holds, cooked from its files instead of fleet-v3's.
        let car_materials = args.look.car_materials > 0 || args.look.car_contact > 0;
        // (`--npc-life`) the residents' clips and walk, the child avatars, the handheld props and the dog.
        let cook = eo_agents::library::CookOptions {
            far_body: opts.car_detail > 0,
            car_materials,
            car_panels: car_materials && eo_render::agents::car_panels(),
            steady_heads: eo_agents::motion::steady_heads(),
            more_idles: eo_agents::motion::more_idles(),
            rich_motions: opts.npc.any_sim(),
            cabin_windows: opts.occupants,
            vehicle_poses: opts.occupants || args.vehicle_entry || args.bicycle,
            bicycle: args.bicycle,
            handheld_props: opts.npc.props,
            // (`--npc-hero`) the HD heads, the morphs and the close-up cast; (`--player-dna`) the digital-human pack.
            hd_head: opts.npc.hd_head,
            hd_head_2k: opts.npc.hd_head && opts.hero_hyper,
            morphs: opts.npc.morphs,
            hero_cast: opts.npc.hero_cast,
            human_dna: opts.npc.human_dna,
            fleet_v4: args.fleet_v4,
            realistic_gait: eo_agents::motion::realistic_gait(),
            lounge_motions: args.lounge_motions,
            // (`--npc-life` dogs; `--no-npc-dogs` off) the animals' models, appended after loading.
            creatures: opts.npc.dogs() || opts.pigeons,
        };
        let footprints_slot = rt.model_footprints.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("eo-agents-load".into())
            .spawn(move || {
                let _fp_guard = FootprintGuard(footprints_slot.clone());
                // (`--people-contact`) the people's contact anchors, made at load (never cached);
                // (`--people-capsules`) their body capsules in their place.
                let loaded = Library::load_opts(&repo, cache.as_deref(), &people, cook).and_then(|mut lib| {
                    let traffic_models = TrafficModels::load(&lib)?;
                    let report = match scale_report_from_library(&lib, &traffic_models.catalog) {
                        Ok(r) => Some(Arc::new(r)),
                        Err(e) => {
                            eprintln!("agents: live vehicle footprints unavailable: {e:#}");
                            None
                        }
                    };
                    footprints_slot.set(report);
                    if eo_render::agents::people_capsules() {
                        eo_agents::people::add_capsule_anchors(&mut lib);
                    } else if eo_render::agents::people_contact() {
                        eo_agents::people::add_contact_anchors(&mut lib);
                    }
                    let issue = test_character.as_ref().and_then(|selection| {
                        lib.install_test_player(selection).err().map(|e| format!("test character {}: {e:#}", selection.id))
                    });
                    Ok((lib, traffic_models, issue))
                });
                let _ = tx.send(loaded.map_err(|e| format!("{e:#}")));
            })
            .expect("spawn agent library loader");
        rt.lib_rx = Some(rx);
        if !remote_mode {
            rt.restart_sim(world, focus, opts.density);
        }
        rt
    }

    fn life_context(&self) -> LifeContext {
        LifeContext { npc: self.opts.npc, places: self.places.clone(), paths: self.paths.clone(), beaver_door: self.beaver_door, supermarket_floor: self.supermarket_floor, hour: self.life_hour, dog_spots: self.dog_spots.clone(), dog_ground: self.dog_ground.clone() }
    }

    /// (`--npc-life`) The drawn hour the next simulation build starts the residents' day at
    /// (a capture sets its shot's hour before it rebuilds the simulation).
    pub fn set_life_hour(&mut self, hour: f64) {
        self.life_hour = hour;
    }

    /// (`--npc-life`) The legal kerb stalls residents' cars hold now (empty without it).
    /// (`--supermarket`) The walkers within `radius_m` (on the ground plan) of `center` this frame:
    /// the market's sliding doors open for them as for the player.
    pub fn nearby_npc_positions(&self, center: glam::DVec3, radius_m: f64) -> Vec<glam::DVec3> {
        let (Some(lib), Some(list)) = (self.lib.as_deref(), self.last.as_deref()) else { return Vec::new() };
        let r2 = radius_m * radius_m;
        list.iter()
            .filter(|a| lib.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON))
            .map(|a| glam::DVec3::new(f64::from(a.pos[0]), f64::from(a.pos[1]), f64::from(a.pos[2])))
            .filter(|p| (p.x - center.x).powi(2) + (p.z - center.z).powi(2) <= r2)
            .collect()
    }

    pub fn occupied_stalls(&self) -> &std::collections::HashSet<u64> {
        &self.occupied_stalls
    }

    /// (Re)build the simulation around `focus` at a population density.
    pub fn restart_sim(&mut self, world: &World, focus: [f64; 3], density: u32) {
        self.sim = None;
        self.feed = None;
        self.feed_failed = false;
        self.last = None;
        self.last_hero = None;
        self.hero_on_gpu = false;
        self.walker_slots.clear();
        self.vehicle_slots.clear();
        self.physical_walkers.clear();
        self.physical_traffic.clear();
        self.traffic_observations = None;
        self.reset_walkers = true;
        self.last_steps = 0;
        self.last_corridor_steps = 0;
        self.sim_ready_ms = None;
        self.opts.density = density;
        self.corridor_hour = None;
        // `--crowd`: the start hour, and the frontage survey (none without the switch).
        self.cut_rx = None;
        self.cut_post = None;
        self.last_focus = None;
        let crowd = self.opts.crowd.then_some(self.start_hour);
        let traffic_density = car_density_on().then_some(self.traffic_hour); // (`--car-density`; None without it)
        let life_ctx = self.life_context();
        let city = self.city.clone();
        let paths = world.paths.clone();
        let street = world.street.as_ref().map(|s| s.world.clone());
        let plazas_out = self.plazas.clone();
        // The structure level of each way (`--structures`; empty otherwise, which leaves the sim as it was).
        let structures = self.structures.clone();
        let levels = structures.as_ref().map(|s| s.way_levels().clone()).unwrap_or_default();
        let (corridor_traffic, walkers) = corridor::switches();
        if corridor_traffic && self.gg_ground.is_none() {
            let js = eo_landmarks::LandmarksJs::get();
            self.gg_ground = Some(Arc::new(eo_landmarks::set::ground_of(js, "golden-gate-bridge", &|x: f64, z: f64| world.elevation.sample(x, z))));
        }
        let gg_ground = self.gg_ground.clone().filter(|_| corridor_traffic);
        let ground = self.ground.clone();
        // the deck the traffic rides is the drawn bridge's (none with `--no-landmarks`).
        let deck_drawn = world.landmarks.is_some();
        let hour0 = if self.last_hour.is_finite() { self.last_hour } else { 12.0 };
        let footprints_slot = self.model_footprints.clone();
        // (`--pigeons`) the habitat, built once on this thread's first build and kept.
        let habitat_in = self.habitat.clone();
        let habitat_src = self.habitat_src.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("eo-agents-sim-build".into())
            .spawn(move || {
                let r = (|| -> Result<(SimWorld, Arc<eo_sim::native::NativeSource>)> {
                    let mut source = eo_server::configure_traffic_previews(eo_sim::native::load(&paths)?.with_levels(levels))?;
                    let streetscape_on = street.as_ref().is_some_and(|sw| sw.o.streetscape);
                    if let Some(sw) = street.as_ref().filter(|_| traffic_street_plan_on() || streetscape_on) {
                        source = source.with_traffic_plan(sw.traffic_plan()).with_passing(traffic_passing_on());
                        if sw.o.streetscape {
                            let sw_c = sw.clone();
                            source = source.with_contract_provider(Arc::new(move |(tx, tz)| {
                                // Each 256 m eo-sim tile covers 2x2 of eo-street's 128 m tiles.
                                let mut merged: Option<eo_sim::contract::StreetContract> = None;
                                let mut seen_lanes = std::collections::HashSet::new();
                                let mut seen_arcs = std::collections::HashSet::new();
                                let mut seen_bays = std::collections::HashSet::new();
                                let mut seen_plans = std::collections::HashSet::new();
                                for dz in 0..=1 {
                                    for dx in 0..=1 {
                                        let Some(json) = sw_c.streetscape_contract_json((tx * 2 + dx, tz * 2 + dz)) else { continue };
                                        let Ok(c) = serde_json::from_str::<eo_sim::contract::StreetContract>(&json) else { continue };
                                        let dst = merged.get_or_insert_with(|| eo_sim::contract::StreetContract {
                                            driving_side: c.driving_side,
                                            rulebook_id: c.rulebook_id.clone(),
                                            traffic_graph: Default::default(),
                                            parking_map: Default::default(),
                                            pedestrian_graph: Default::default(),
                                            signal_plans: Vec::new(),
                                        });
                                        for l in c.traffic_graph.lanes {
                                            if seen_lanes.insert(l.id) { dst.traffic_graph.lanes.push(l); }
                                        }
                                        for a in c.traffic_graph.turn_arcs {
                                            if seen_arcs.insert(a.id) { dst.traffic_graph.turn_arcs.push(a); }
                                        }
                                        dst.traffic_graph.tapers.extend(c.traffic_graph.tapers);
                                        dst.traffic_graph.merges.extend(c.traffic_graph.merges);
                                        dst.traffic_graph.conflicts.extend(c.traffic_graph.conflicts);
                                        dst.traffic_graph.emergency_shoulders.extend(c.traffic_graph.emergency_shoulders);
                                        for b in c.parking_map.bays {
                                            if seen_bays.insert(b.id) { dst.parking_map.bays.push(b); }
                                        }
                                        dst.parking_map.no_park_masks.extend(c.parking_map.no_park_masks);
                                        dst.pedestrian_graph.crosswalks.extend(c.pedestrian_graph.crosswalks);
                                        dst.pedestrian_graph.curb_ramps.extend(c.pedestrian_graph.curb_ramps);
                                        for sp in c.signal_plans {
                                            if seen_plans.insert(sp.junction_id) { dst.signal_plans.push(sp); }
                                        }
                                    }
                                }
                                merged
                            }));
                        }
                        if let Some(decks) = &structures {
                            source = source.with_deck_surfaces(decks.traffic_surfaces());
                        }
                    }
                    // the corridor layer's ways, read before the local network leaves the roads it drives alone.
                    let connected_decks = !source.levels().is_empty();
                    let corridors = match &gg_ground {
                        Some(gg) => Some(build_corridors(&paths, &source, gg, &ground, walkers && deck_drawn, deck_drawn, hour0, connected_decks)?),
                        None => None,
                    };
                    if corridors.is_some() && !connected_decks {
                        source.without_roads(|r| corridor::EXCLUSIVE.contains(&r.name.as_str()));
                    }
                    if let Some(c) = &city {
                        // `--crowd`: the fronts, the walks of their own and the plazas', the
                        // drawn walks and kerbs, the mapped crosswalks.
                        let mut walks = walk_paths(&paths, c);
                        let mut sections = vec![];
                        let mut zebras = vec![];
                        if let Some(sw) = &street {
                            let rings = plaza_rings(&paths.repo_root, sw);
                            let inset = source.dims.frontage_zone_m + 0.5 * source.dims.throughway_m;
                            walks.extend(plaza_paths(&rings, inset));
                            *plazas_out.lock().unwrap() = Some(Arc::new(eo_agents::feed::Plazas::new(rings.into_iter().map(|(_, r)| r).collect())));
                            sections = drawn_sections(sw);
                            if people_crosswalks() {
                                zebras = drawn_zebras(sw); // (`--people-crosswalks`) crossed on the paint
                            }
                        }
                        source = source.with_frontage(frontage_edges(c)).with_paths(walks).with_sections(sections).with_crossings(crossing_points(&paths)).with_zebras(zebras);
                    }
                    if live_model_footprints_wanted()
                        && let Some(report) = footprints_slot.wait()
                    {
                        source = source.with_model_footprints(report);
                    }
                    let source = Arc::new(source);
                    let mut w = build_sim(&source, focus, density, crowd, traffic_density, corridors, WARMUP_STEPS, &life_ctx);
                    if let Some(src) = habitat_src {
                        let habitat = habitat_in.unwrap_or_else(|| {
                            let g = crate::fauna::build(&src);
                            eprintln!("{}", g.line());
                            g.habitat
                        });
                        w.fauna = Some(eo_sim::fauna::Pigeons::new(habitat, SEED_INT));
                    }
                    Ok((w, source))
                })();
                let _ = tx.send(r.map_err(|e| format!("{e:#}")));
            })
            .expect("spawn simulation builder");
        self.sim_rx = Some(rx);
    }

    /// Everything loaded and the first instances built.
    pub fn ready(&self) -> bool {
        !self.opts.on || (self.lib.is_some() && (self.sim.is_some() || self.remote_mode) && self.last.is_some()) // or remote
    }

    /// Whether startup failed terminally (`lib`, `sim`, or `feed`) so `ready()`
    /// cannot become true without a restart.
    pub fn startup_failed(&self) -> bool {
        if !self.opts.on {
            return false;
        }
        let lib_dead = self.lib.is_none() && self.lib_rx.is_none();
        let sim_dead = !self.remote_mode && self.sim.is_none() && self.sim_rx.is_none();
        lib_dead || sim_dead || self.feed_failed
    }

    /// Wait (pumping) until ready, startup fails terminally, or `timeout_s`.
    pub fn wait_ready(&mut self, ctx: &GpuContext, renderer: &Renderer, focus: [f64; 3], timeout_s: f64) -> bool {
        let t = Instant::now();
        while !self.ready() && !self.startup_failed() && t.elapsed().as_secs_f64() < timeout_s {
            self.pump(ctx, renderer, focus, 1.0 / 60.0);
            if self.startup_failed() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        self.ready()
    }

    /// Drive the local physics bodies from the same fleet snapshots sent to the feed.
    fn sync_traffic_bodies(&mut self, bodies: &mut TrafficBodies, cw: &mut eo_player::CollisionWorld, near: glam::DVec3, speed: f64, weather: eo_player::WeatherPhysics, physical: bool, props: Option<&crate::props::PropsRuntime>) {
        use eo_player::traffic_contact::{ContactTraffic, TrafficTarget};
        let (Some(sim), Some(lib), Some(models)) = (self.sim.as_mut().filter(|_| self.opts.on && self.last.is_some()), self.lib.as_deref(), self.traffic_models.as_ref()) else {
            ContactTraffic::sync(cw, bodies, near, speed, weather, []);
            return;
        };
        let frame = sim.latest();
        let physical_poses = &self.physical_traffic;
        let nearby = |id: u64, x: f64, z: f64| {
            let in_range = |x: f64, z: f64| (x - near.x).hypot(z - near.z) < eo_player::world::STEP_RADIUS_M;
            in_range(x, z) || physical_poses.get(&id).is_some_and(|(p, _, _)| in_range(p[0].into(), p[2].into()))
        };
        let ground = &self.ground;
        let structures = self.structures.as_deref();
        let stolen = &self.stolen_sim_vehicles;
        let regional = frame.regions.iter().enumerate().flat_map(|(ri, r)| {
            r.vehicles.iter().filter_map(move |a| {
                if !stolen.is_empty() && stolen.contains(&a.id) {
                    return None; // (`--npc-interact`) the player's now
                }
                let (x, z) = (r.origin[0] + a.pos[0] as f64, r.origin[1] + a.pos[2] as f64);
                let id = ((ri as u64) << 32) | u64::from(a.id);
                if !nearby(id, x, z) {
                    return None;
                }
                let (s, c) = (a.heading as f64).sin_cos();
                // (`--npc-life`) a resident's car keeps its body class; no side channel without it.
                let hint = r.vehicle_rich.iter().find(|vr| vr.vehicle_id == a.id).map_or(eo_sim::output::VehicleBodyHint::Auto, |vr| vr.body_hint);
                let (chassis, half_base, model) = models.select_with_hint(lib, a.id, a.kind, hint)?;
                let level = eo_sim::output::level_of_flags(a.flags);
                let (y, pitch) = eo_agents::feed::car_ground_on_route(
                    ground, structures, level, x, z, [s, c], half_base, a.vehicle_surface_y(),
                );
                Some(TrafficTarget { speed: a.speed, model, parked: false, pose: TrafficPose {
                    id,
                    datum: [x as f32, y as f32, z as f32],
                    yaw: a.heading,
                    pitch,
                    chassis,
                }})
            })
        });
        let corridors = frame.corridor.iter().filter_map(|a| {
            let kind = a.kind as usize;
            let id = (1 << 63) | u64::from(a.id);
            if kind >= PRESENTED_LENGTH.len() || !nearby(id, a.pos[0] as f64, a.pos[2] as f64) {
                return None;
            }
            let (chassis, _, model) = models.select(lib, a.id, a.kind)?;
            Some(TrafficTarget { speed: a.speed, model, parked: false, pose: TrafficPose {
                id,
                datum: a.pos,
                yaw: a.heading,
                pitch: a.pitch,
                chassis,
            }})
        });
        if physical {
            let parked = self.parked.iter().filter_map(|a| {
                let id = parked_id(a);
                if !nearby(id, a.pos[0].into(), a.pos[2].into()) { return None; }
                models.parked_target(lib, a, props)
            });
            ContactTraffic::sync(cw, bodies, near, speed, weather, regional.chain(corridors).chain(parked));
        } else {
            bodies.sync(cw, regional.chain(corridors).map(|t| t.pose));
        }
    }

    pub(super) fn make_feeder(&self, lib: Arc<Library>) -> anyhow::Result<Feeder> {
        let mut feeder = Feeder::new(lib, self.ground.clone(), self.structures.clone(), SEED_INT)?;
        feeder.separate = self.opts.crowd;
        feeder.driver_eye = self.driver_eye.filter(|_| self.opts.occupants);
        feeder.plazas = self.plazas.lock().unwrap().clone();
        feeder.decks = self.decks.clone();
        feeder.bridge_walk = self.bridge_walk.clone();
        feeder.life.handheld_props = self.opts.npc.props; // (`--npc-life`)
        feeder.life.skinned_dogs = self.opts.npc.dogs(); // (`--npc-life`, `--no-npc-dogs`)
        feeder.life.npc_fade = eo_render::agents::npc_fade(); // (`--npc-fade`)
        if self.opts.npc.any_hero() {
            // (`--npc-hero`, `--player-dna`) the live poses near the camera, 24 at once (64 on hyper).
            let n = &self.opts.npc;
            feeder.hero = eo_agents::feed::FeedHeroConfig {
                live_pose: true,
                max_live_slots: if self.opts.hero_hyper { 64 } else { 24 },
                live_radius_m: eo_agents::pose_pool::LIVE_POSE_RADIUS_M,
                hero_cast: n.hero_cast,
                seated_drivers: n.vehicles,
                human_dna: n.human_dna,
                strand_hair: n.strand_hair,
            };
        }
        Ok(feeder)
    }

    /// Hold one authored simulation frame for a repeatable contact bench.
    /// Use the normal feed, colliders and upload for every actor in the frame.
    pub fn hold_bench_frame(&mut self, frame: &eo_sim::world::Frame) -> anyhow::Result<()> {
        let lib = self.lib.clone().ok_or_else(|| anyhow::anyhow!("contact bench needs the agent library"))?;
        let mut feeder = self.make_feeder(lib)?;
        self.feed_bench_frame(&mut feeder, frame);
        Ok(())
    }

    /// A sequence retains the feeder's wheel motion and persistent resident identity between samples.
    pub(super) fn feed_bench_frame(&mut self, feeder: &mut Feeder, frame: &eo_sim::world::Frame) {
        self.sim = None;
        self.feed = None;
        let mut instances = vec![];
        feeder.build(frame, &mut instances);
        self.walker_slots.clone_from(&feeder.walker_slots);
        self.vehicle_slots.clone_from(&feeder.vehicle_slots);
        // (`--npc-hero`) the held frame's heroes too.
        self.last_hero = (feeder.hero.live_pose && !feeder.hero_output.instances.is_empty()).then(|| Arc::new(std::mem::take(&mut feeder.hero_output)));
        self.hero_on_gpu = false;
        self.last = Some(Arc::new(instances));
    }

    fn sync_people_bodies(&mut self, people: &mut eo_player::people_contact::PeopleBodies,
        world: &mut eo_player::CollisionWorld, near: glam::Vec3, player_feet: Option<glam::DVec3>, contacts: bool, impacts: bool) {
        use eo_player::people_contact::{WalkerTarget, WalkingBodies};
        if self.reset_walkers {
            WalkingBodies::sync(world, []);
            self.reset_walkers = false;
        }
        let base = self.last.as_deref().map(Vec::as_slice).unwrap_or(&[]);
        let visible = contacts && self.opts.on && !self.hide_people;
        let targets = self.walker_slots.iter().filter_map(|slot| {
            let a = base.get(slot.index)?;
            let nearby = glam::Vec3::from_array(a.pos).distance_squared(near) <= 24.0 * 24.0;
            let retained = self.physical_walkers.get(&slot.id).is_some_and(|p|
                glam::Vec3::from_array(p.feet).distance_squared(near) <= 36.0 * 36.0);
            if !visible || !impacts || !(nearby || retained) { return None; }
            let forward = glam::Quat::from_array(a.rot) * glam::Vec3::Z;
            Some(WalkerTarget { id: slot.id, feet: slot.feet, drawn: a.pos, model: a.model,
                scale: a.scale, heading: forward.x.atan2(forward.z), speed: a.speed, phase: slot.phase, stride_m: slot.stride_m })
        });
        // (`--npc-interact`) the walkers near the on-foot player get bodies too; as before without it.
        WalkingBodies::sync_with_focus(world, targets, player_feet.filter(|_| impacts && self.npc_interact));
        let proxies = self.walker_slots.iter().filter_map(|slot| {
            let a = base.get(slot.index)?;
            (visible && !world.walking_bodies.contains(slot.id)
                && glam::Vec3::from_array(a.pos).distance_squared(near) <= 24.0 * 24.0)
                .then_some((slot.index, a.pos, a.scale))
        }).collect::<Vec<_>>();
        people.sync(world, proxies);
    }

    pub fn sync_local_bodies(&mut self, vehicles: &mut TrafficBodies, people: &mut eo_player::people_contact::PeopleBodies,
        player: &eo_player::Player, cw: &mut eo_player::CollisionWorld, physical: bool, impacts: bool, props: Option<&crate::props::PropsRuntime>) {
        let feet = player.position(cw);
        let speed = match player.mode {
            eo_player::Mode::Driving(i) => player.vehicles[i].forward_speed(cw),
            eo_player::Mode::OnFoot => player.ground_speed,
            eo_player::Mode::Cycling(i) => player.bicycles[i].speed,
            eo_player::Mode::Boating(_) => player.piloted_boat(cw).map_or(0.0, |boat| boat.forward_speed()),
        };
        self.sync_traffic_bodies(vehicles,cw,feet,speed,player.weather,physical,props);
        let on_foot = (player.mode == eo_player::Mode::OnFoot).then(|| player.character.feet());
        self.sync_people_bodies(people, cw, feet.as_vec3(), on_foot, physical, impacts);
    }

    /// (`--npc-interact`) Hand the walkers the on-foot player bumped (Rapier contacts) to
    /// the simulation, whose residents react. Nothing without the switch.
    pub fn drain_player_bumps(&mut self, cw: &mut eo_player::CollisionWorld, player_pos: glam::DVec3) {
        if !self.npc_interact {
            return;
        }
        let bumps = cw.walking_bodies.take_player_bumps();
        if let (false, Some(sim)) = (bumps.is_empty(), &self.sim) {
            let p = [player_pos.x, player_pos.y, player_pos.z];
            for (slot_id, impulse_speed) in bumps {
                let walker_id = (slot_id & 0xffff_ffff) as u32;
                sim.push_command(eo_sim::output::SimCommand::BumpNpc { walker_id, player_pos: p, impulse_speed });
            }
        }
    }

    /// (`--npc-interact`) Take the nearest simulated car within 4.2 m of the on-foot
    /// player that is stopped or nearly (a resident's parked car with `--npc-life`, or a
    /// traffic car at a light): the simulation drops it (its driver gets out, witnesses
    /// react) and the player drives a car of its body and paint from where it stood.
    /// The props' kerb-parked cars are scenery with no simulated car behind them and are
    /// not taken. Returns whether a car was taken.
    pub fn try_steal_nearby_vehicle(&mut self, player: &mut eo_player::Player, cw: &mut eo_player::CollisionWorld, visual: &mut PlayerVisual, traffic: &TrafficBodies, mut access: Option<&mut crate::car_access::CarAccess>) -> bool {
        use eo_player::vehicle::{VehicleConfig, VehicleModel};
        const MAX_RANGE_M: f64 = 4.2;
        const MAX_SPEED_MS: f32 = 4.5;
        if !self.npc_interact || !self.opts.on || player.mode != eo_player::Mode::OnFoot {
            return false;
        }
        let (Some(lib), Some(models), Some(sim)) = (self.lib.as_deref(), self.traffic_models.as_ref(), self.sim.as_mut()) else {
            return false;
        };
        let feet = player.character.feet();
        // (distance, id, model_id, datum, yaw, drawn body, paint)
        let mut best: Option<(f64, u64, u32, glam::DVec3, f64, String, String)> = None;
        let fr = sim.latest();
        for (ri, r) in fr.regions.iter().enumerate() {
            let [ox, oz] = r.origin;
            for a in &r.vehicles {
                if a.speed.abs() > (if access.is_some() { 0.5 } else { MAX_SPEED_MS }) || self.stolen_sim_vehicles.contains(&a.id) || a.kind == eo_sim::output::KIND_BICYCLE {
                    continue;
                }
                let (x, z) = (ox + f64::from(a.pos[0]), oz + f64::from(a.pos[2]));
                let d = (x - feet.x).hypot(z - feet.z);
                if d > MAX_RANGE_M || best.as_ref().is_some_and(|b| b.0 <= d) {
                    continue;
                }
                let hint = r.vehicle_rich.iter().find(|vr| vr.vehicle_id == a.id).map_or(eo_sim::output::VehicleBodyHint::Auto, |vr| vr.body_hint);
                let Some((body, model)) = hint.body_name().and_then(|name| lib.model(name).map(|m| (name, m))).or_else(|| lib.traffic_model(&models.catalog, SEED_INT, a.id, a.kind)) else {
                    continue;
                };
                let half_base = car_half_base(&lib.models[model as usize]);
                let (s, c) = f64::from(a.heading).sin_cos();
                let level = eo_sim::output::level_of_flags(a.flags);
                let (y, _) = eo_agents::feed::car_ground_on_route(&self.ground, self.structures.as_deref(), level, x, z, [s, c], half_base, a.vehicle_surface_y());
                if (y - feet.y).abs() > 2.5 {
                    continue;
                }
                let paint = models.catalog.pick_paint(SEED_INT, a.id, body).hex.clone();
                let drawn = lib.meta.model_names.get(model as usize).cloned().unwrap_or_else(|| body.to_string());
                best = Some((d, ((ri as u64) << 32) | u64::from(a.id), model, glam::DVec3::new(x, y, z), f64::from(a.heading), drawn, paint));
            }
        }
        let Some((_, traffic_id, model_id, datum, yaw, body, paint)) = best else { return false };
        let model = match body.as_str() {
            "compactHatch" => VehicleModel::Hatchback,
            "deliveryVan" | "boxTruck" | "pickup" | "cityBus" => VehicleModel::DeliveryVan,
            _ => VehicleModel::Sedan,
        };
        if !traffic.handoff(cw, traffic_id, |cw| {
            let config = VehicleConfig { model, ..Default::default() };
            let scale = eo_data::groundscale::vehicles() as f32;
            let (idx, fitted) = if let Some(geom) = lib.vehicle_chassis_geometry(model_id, scale) {
                let car = eo_player::vehicle::Vehicle::spawn_with_bounds(
                    cw,
                    config.spec(),
                    datum,
                    yaw,
                    glam::Vec3::from_array(geom.min_xyz_m),
                    glam::Vec3::from_array(geom.max_xyz_m),
                );
                player.vehicles.push(car);
                (player.vehicles.len() - 1, true)
            } else {
                (player.spawn_vehicle_with_config(cw, config, datum, yaw), false)
            };
            if let Some(access) = access.as_mut() {
                let Some(transfer) = crate::boarding::Transfer::start(player, cw, lib, Some(&body)) else {
                    let car = player.vehicles.pop().unwrap();
                    cw.physics.remove_body(car.body);
                    return false;
                };
                access.boarding = Some(transfer);
            } else {
                player.enter_vehicle(idx);
            }
            visual.set_vehicle_override(idx, body.clone(), paint);
            if fitted {
                visual.mark_fitted_chassis(idx, body);
            }
            true
        }) { return false; }
        let vehicle_id = traffic_id as u32;
        self.stolen_sim_vehicles.insert(vehicle_id);
        sim.push_command(eo_sim::output::SimCommand::StealVehicle { vehicle_id, player_pos: [feet.x, feet.y, feet.z], player_yaw: player.yaw });
        true
    }

    /// Fit any player vehicle collider whose rendered body has measured mirror-trimmed
    /// chassis bounds in `Library`. Idempotent once fitted per vehicle slot.
    pub fn fit_player_vehicles(
        &self,
        visual: &mut PlayerVisual,
        player: &mut eo_player::Player,
        cw: &mut eo_player::CollisionWorld,
    ) {
        if let Some(lib) = self.lib.as_deref() {
            fit_player_vehicles_with_lib(lib, visual, player, cw);
        }
    }

    /// Spawn a player vehicle beside the character using measured mesh chassis bounds
    /// when `Library` is already loaded (else falls back to `Player::spawn_vehicle`).
    pub fn spawn_player_vehicle(
        &self,
        player: &mut eo_player::Player,
        cw: &mut eo_player::CollisionWorld,
        visual: &mut PlayerVisual,
        x: f64,
        z: f64,
        yaw: f64,
    ) -> usize {
        let config = player.spawn_config;
        let body = config.model.body();
        let y = cw.surface_beside(player.character.feet(), x, z);
        let datum = glam::DVec3::new(x, y, z);
        if let Some(lib) = self.lib.as_deref()
            && let Some(model_id) = lib.model(body)
            && let Some(geom) = lib.vehicle_chassis_geometry(model_id, eo_data::groundscale::vehicles() as f32)
        {
            let car = eo_player::vehicle::Vehicle::spawn_with_bounds(
                cw,
                config.spec(),
                datum,
                yaw,
                glam::Vec3::from_array(geom.min_xyz_m),
                glam::Vec3::from_array(geom.max_xyz_m),
            );
            player.vehicles.push(car);
            let idx = player.vehicles.len() - 1;
            visual.mark_fitted_chassis(idx, body.to_string());
            idx
        } else {
            player.spawn_vehicle(cw, x, z, yaw)
        }
    }

    pub fn publish_physical_poses(&mut self, cw: &eo_player::CollisionWorld) {
        self.physical_traffic.clear();
        self.physical_traffic.extend(cw.contact_traffic.poses(cw).map(|(id, p, r, v)| (id, (p, r, v))));
        let observations = map_traffic_observations(
            cw.contact_traffic.active_observations(cw),
            &self.ground,
            self.structures.as_deref(),
        );
        if let Some(sim) = &self.sim {
            sim.set_traffic_observations(observations);
            self.traffic_observations = None;
        } else {
            self.traffic_observations = Some(observations);
        }
        self.physical_walkers.clear();
        self.physical_walkers.extend(cw.walking_bodies.poses(&cw.physics));
    }

    pub fn set_traffic_obstacle(&mut self, player: &eo_player::Player, cw: &eo_player::CollisionWorld) {
        let i = match player.mode {
            eo_player::Mode::Driving(i) => i,
            eo_player::Mode::OnFoot | eo_player::Mode::Boating(_) | eo_player::Mode::Cycling(_) => 0,
        };
        if self.opts.npc.any_sim() {
            // (`--npc-life`) the player's feet, for the residents' gaze and the venues' doors.
            let feet = player.position(cw);
            if let Ok(mut slot) = self.life_shared.player_pos.lock() {
                *slot = Some([feet.x, feet.y, feet.z]);
            }
        }
        if let Some(f) = &self.fauna {
            // (`--pigeons`) the player on foot flushes a flock; in a car it does not.
            let feet = (player.mode == eo_player::Mode::OnFoot).then(|| player.position(cw)).map(|p| [p.x, p.y, p.z]);
            f.set_player(feet);
        }
        self.on_foot_player = None;
        if player.mode == eo_player::Mode::OnFoot && player.character.grounded {
            let p = player.character.feet();
            if (p.y - self.ground.y(p.x,p.z)).abs() < 0.85 {
                let diameter = 2.0 * eo_player::tuning::capsule::RADIUS_M;
                self.on_foot_player = Some(TrafficObstacle {pos:[p.x,p.z],yaw:player.yaw,level:0,length:diameter,width:diameter});
            }
        }
        self.traffic_obstacle = player.vehicles.get(i).map(|car| {
            let p = car.datum(cw);
            let level = surface_level(&self.ground, self.structures.as_deref(), p.x, p.y, p.z);
            TrafficObstacle { pos: [p.x, p.z], yaw: car.yaw(cw), length: car.spec.length, width: car.spec.width, level }
        });
    }

    /// Once a frame on the render thread, before `Renderer::update`.
    pub fn pump(&mut self, ctx: &GpuContext, renderer: &Renderer, focus: [f64; 3], dt: f64) -> AgentFrameStats {
        let t0 = Instant::now();
        let mut st = AgentFrameStats::default();
        if let Some(rx) = &self.lib_rx {
            match rx.try_recv() {
                Ok(r) => {
                    self.lib_rx = None;
                    match r {
                        Ok((lib, traffic_models, issue)) => {
                            if let Some(issue) = issue {
                                eprintln!("agents: {issue}");
                                self.errors.push(issue);
                            }
                            if let Some(body) = &lib.test_player {
                                eprintln!("agents: loaded test character {} with {} clips", lib.meta.model_names[body.model as usize], body.rig.clip_count());
                            }
                            if let Err(e) = renderer.attach_agents_with(ctx, &lib, self.opts.car_detail) {
                                self.errors.push(format!("agent renderer: {e:#}"));
                                eprintln!("agents: renderer failed: {e:#}");
                            }
                            // (`--tunnels`) the cars in a tunnel's bore lit by the bore: their pipelines
                            if let (Some(a), true) = (renderer.agents.get(), self.structures.as_ref().is_some_and(|s| !s.bores().is_empty())) {
                                a.enable_bores();
                            }
                            self.lib_ready_ms = Some(self.started.elapsed().as_secs_f64() * 1e3);
                            self.traffic_models = Some(traffic_models);
                            self.lib = Some(Arc::new(lib));
                        }
                        Err(e) => {
                            eprintln!("agents: library failed: {e}");
                            self.errors.push(e);
                        }
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.lib_rx = None;
                    let msg = "agent library loader exited unexpectedly".to_string();
                    eprintln!("agents: {msg}");
                    self.errors.push(msg);
                }
            }
        }
        if let Some(rx) = &self.sim_rx {
            match rx.try_recv() {
                Ok(r) => {
                    self.sim_rx = None;
                    match r {
                        Ok((w, src)) => {
                            self.corridor_hour = w.corridors.as_ref().map(|c| c.hour_handle());
                            // (`--pigeons`) the flocks' inputs, and the habitat kept for a rebuild.
                            self.fauna = w.fauna.as_ref().map(|p| p.handle());
                            if let Some(p) = &w.fauna {
                                self.habitat = Some(p.habitat().clone());
                            }
                            if self.opts.crowd {
                                self.source = Some(src.clone()); // `--crowd`: a cut builds from it
                            }
                            self.sim = Some(start_async(w, src, self.life_shared.clone(), self.opts.npc.vehicles));
                            self.sim_ready_ms = Some(self.started.elapsed().as_secs_f64() * 1e3);
                        }
                        Err(e) => {
                            eprintln!("agents: simulation failed: {e}");
                            self.errors.push(e);
                        }
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.sim_rx = None;
                    let msg = "agent simulation builder exited unexpectedly".to_string();
                    eprintln!("agents: {msg}");
                    self.errors.push(msg);
                }
            }
        }
        if self.feed.is_none() && !self.feed_failed && (self.sim.is_some() || self.remote_mode) {
            // a remote runtime starts its feed without a local simulation
            if let Some(lib) = &self.lib {
                match self.make_feeder(lib.clone()) {
                    Ok(f) => self.feed = Some(FeedThread::start(f)),
                    Err(e) => {
                        let msg = format!("agent feed failed: {e:#}");
                        eprintln!("agents: {msg}");
                        self.errors.push(msg);
                        self.feed_failed = true;
                    }
                }
            }
        }
        if self.opts.crowd && !self.remote_mode {
            self.cut_check(focus, renderer.look.time_of_day()); // `--crowd`
        }
        let gpu = renderer.agents.get();
        if let Some(g) = gpu {
            g.set_enabled(self.opts.on);
        }
        let mut clock_read = false; // smooth time
        self.last_hour = renderer.look.time_of_day();
        if let Some(h) = &self.corridor_hour {
            h.store(self.last_hour.to_bits(), Ordering::Relaxed);
        }
        if let Some(f) = &self.fauna {
            // (`--pigeons`) the drawn hour and rain the flocks keep to.
            f.set_hour(self.last_hour);
            f.set_rain(renderer.look.sky.weather().rain_mm_h);
        }
        if self.opts.npc.any_sim() {
            // (`--npc-life`) the rain the residents open umbrellas in and stay in for.
            let rain = (renderer.look.sky.weather().rain_mm_h / 10.0).clamp(0.0, 1.0) as f32;
            self.life_shared.rain_bits.store(rain.to_bits(), Ordering::Relaxed);
        }
        // (`--npc-hero`) the camera and the air the live poses and the faces read; None without it.
        // Read only for a frame the feed takes: a pump with no new frame does no more than without
        // the hero (a capture's people step on the pumps' timing).
        let hero_ctx = self.opts.npc.any_hero();
        let (last_hour, player) = (self.last_hour, self.player_hero_input);
        let feed_ctx = || hero_ctx.then(|| hero_feed_context(renderer, focus, last_hour, player));
        if let Some(sim) = &mut self.sim {
            if let Some(obs) = self.traffic_observations.take() {
                sim.set_traffic_observations(obs);
            }
            sim.post_local(dt, &[(0, Focus { x: focus[0], z: focus[1], yaw: focus[2] })], self.traffic_obstacle, self.on_foot_player);
            let fr = sim.latest();
            self.sim_time = fr.time;
            clock_read = true;
            // a new frame: the regions or the corridor layer stepped (it keeps its own count).
            if fr.steps != self.last_steps || fr.corridor_steps != self.last_corridor_steps {
                self.last_steps = fr.steps;
                self.last_corridor_steps = fr.corridor_steps;
                if self.opts.npc.vehicles {
                    // (`--npc-life`) the stalls the residents' cars hold: the props' parked cars leave them.
                    self.occupied_stalls.clear();
                    for r in &fr.regions {
                        self.occupied_stalls.extend(r.vehicle_rich.iter().map(|v| v.stall_id).filter(|&id| id != eo_sim::output::STALL_NONE));
                    }
                }
                if !self.stolen_sim_vehicles.is_empty() {
                    // (`--npc-interact`) a taken car stays masked until the simulation has dropped it.
                    self.stolen_sim_vehicles.retain(|vid| fr.regions.iter().any(|r| r.vehicles.iter().any(|v| v.id == *vid)));
                }
                if let Some(feed) = &self.feed {
                    let seq = feed.post_visible_with_context(fr.clone(), self.physical_traffic.clone(), self.driver_eye.filter(|_| self.opts.occupants), feed_ctx());
                    if self.cut_post == Some(0) {
                        self.cut_post = Some(seq); // `--crowd`: the cut's first frame
                    }
                }
            }
        } else if let Some(fr) = self.remote.take() {
            // the server's world, interpolated by the online client.
            self.sim_time = fr.time;
            clock_read = true;
            if let Some(feed) = &self.feed {
                feed.post_visible_with_context(fr, std::mem::take(&mut self.remote_traffic), self.driver_eye.filter(|_| self.opts.occupants), feed_ctx());
            }
        }
        if clock_read {
            self.follow_clock(renderer);
        }
        if let Some(feed) = &self.feed {
            let (out, ms) = feed.take_with_walkers();
            if let Some((o, seq)) = out {
                self.walker_slots = o.walkers;
                self.vehicle_slots = o.vehicles;
                self.dog_sounds = o.dog_sounds;
                self.last = Some(o.agents);
                self.last_hero = o.hero; // (`--npc-hero`)
                self.hero_on_gpu = false;
                if self.cut_post.is_some_and(|p| p > 0 && seq >= p) {
                    self.physical_walkers.clear();
                    self.reset_walkers = true;
                    self.cut_post = None; // `--crowd`: the cut's street is what is drawn
                }
            }
            st.feed_ms = ms;
        }
        if let Some(g) = gpu {
            if self.opts.on {
                let base: &[GpuAgent] = self.last.as_deref().map(|v| v.as_slice()).unwrap_or(&[]);
                let base = if self.physical_walkers.is_empty() && self.physical_traffic.is_empty() {
                    base
                } else {
                    self.posed_agents.clear();
                    self.posed_agents.extend_from_slice(base);
                    if !self.physical_walkers.is_empty() {
                        apply_walker_poses(&mut self.posed_agents, &self.walker_slots, &self.physical_walkers, self.lib.as_deref());
                    }
                    if !self.physical_traffic.is_empty() {
                        apply_vehicle_poses(&mut self.posed_agents, &self.vehicle_slots, &self.physical_traffic);
                    }
                    self.posed_agents.as_slice()
                };
                // without the simulated people (the people pass A/B).
                let filtered: Vec<GpuAgent>;
                let base: &[GpuAgent] = if self.hide_people {
                    let lib = self.lib.clone();
                    filtered = base.iter().copied().filter(|a| lib.as_ref().is_none_or(|l| l.models.get(a.model as usize).is_none_or(|m| m.class != eo_agents::CLASS_PERSON))).collect();
                    &filtered
                } else {
                    base
                };
                let dolores_on = !self.hide_people && crate::dolores_visitors::active_near(focus);
                let list: &[GpuAgent] = if self.extras.is_empty() && self.parked.is_empty() && self.hide_near.is_empty() && self.remap_people.is_empty() && !dolores_on { // + parked; + hide_near; + remap_people; + dolores_visitors
                    base
                } else {
                    self.scratch.clear();
                    if self.hide_near.is_empty() {
                        self.scratch.extend_from_slice(base);
                    } else {
                        // captures only. An agent is hidden when its body's
                        // bounding radius comes within `r` of a point (a bus as well as a car).
                        let hide = &self.hide_near;
                        let lib = self.lib.as_deref();
                        let body = |a: &GpuAgent| lib.and_then(|l| l.models.get(a.model as usize)).map(|m| m.radius * a.scale.max(1.0)).unwrap_or(3.0);
                        // (`--people-near`) the people cleared only from round the lens.
                        let near = PEOPLE_NEAR.load(std::sync::atomic::Ordering::Relaxed);
                        let person = |a: &GpuAgent| lib.and_then(|l| l.models.get(a.model as usize)).is_some_and(|m| m.class == eo_agents::CLASS_PERSON);
                        let clear = |a: &GpuAgent, r: f32| if near && person(a) { r.min(PEOPLE_NEAR_CLEAR_M) } else { r };
                        self.scratch.extend(base.iter().filter(|a| !hide.iter().any(|(p, r)| (a.pos[0] - p[0]).hypot(a.pos[2] - p[2]) < clear(a, *r) + body(a))));
                    }
                    if !self.remap_people.is_empty() {
                        let lib = self.lib.as_deref();
                        for a in self.scratch.iter_mut() {
                            if let Some(&(from, to)) = self.remap_people.iter().find(|(from, _)| *from == a.model) {
                                a.model = to;
                                // the stature of the body it now wears (its crowd spread kept)
                                if let Some(l) = lib {
                                    a.scale *= (l.meta.model_scale(to) / l.meta.model_scale(from)) as f32;
                                }
                            }
                        }
                    }
                    self.scratch.extend_from_slice(&self.extras);
                    if dolores_on {
                        if let Some(lib) = self.lib.as_deref() {
                            crate::dolores_visitors::append_visitors(lib, &self.ground, self.decks.as_deref(), focus, self.sim_time, &mut self.scratch);
                        }
                    }
                    if self.physical_traffic.is_empty() {
                        self.scratch.extend_from_slice(&self.parked);
                    } else {
                        self.scratch.extend(self.parked.iter().map(|original| {
                            let mut car = *original;
                            if let Some(&(pos, rot, speed)) = self.physical_traffic.get(&parked_id(original)) {
                                car.pos = pos;
                                car.rot = rot;
                                car.speed = speed;
                            }
                            car
                        }));
                    }
                    &self.scratch
                };
                // (`--npc-hero`) with the heroes when the list keeps the feed's order (no person hidden).
                let hero = self.last_hero.as_deref().filter(|h| !h.instances.is_empty() && !self.hide_people && self.hide_near.is_empty());
                st.uploaded = match hero {
                    // no new hero frame: the list alone, as without the hero (a capture's people
                    // step on the pumps' timing).
                    Some(h) if self.physical_walkers.is_empty() && self.hero_on_gpu && !g.hero_selection_changed(h) => g.upload_keeping_heroes(&ctx.queue, list),
                    Some(h) if self.physical_walkers.is_empty() => {
                        self.hero_on_gpu = true;
                        g.upload_hero_output(&ctx.queue, list, h).0
                    }
                    Some(h) => {
                        self.hero_on_gpu = false; // moved onto this pump's walkers: written each pump
                        g.upload_hero_output(&ctx.queue, list, &patch_hero_with_physical_walkers(h, list)).0
                    }
                    None => {
                        self.hero_on_gpu = false;
                        if g.hero().is_some() {
                            g.upload_heroes(&ctx.queue, Default::default());
                        }
                        g.upload(&ctx.queue, list)
                    }
                };
                st.upload_bytes = st.uploaded * std::mem::size_of::<GpuAgent>()
                    + g.upload_test_player(&ctx.queue, &self.test_rows);
            }
        }
        st.cpu_ms = t0.elapsed().as_secs_f64() * 1e3;
        st
    }

    /// (captures, `--crowd`) The camera moved on purpose inside the street already
    /// built (a shot turned on an animal the simulation placed): that focus is
    /// taken as the last one, so the next pump does not cut a new street round it
    /// and lose what was framed. Nothing while a cut is being built.
    pub fn keep_focus(&mut self, focus: [f64; 3], hour: f64) {
        if self.opts.crowd && self.sim.is_some() && self.cut_rx.is_none() {
            self.last_focus = Some((focus, hour));
        }
    }

    /// `--crowd`: start a cut when the focus or the drawn hour jumps; swap a
    /// finished cut in (or build it again when the focus moved on meanwhile).
    fn cut_check(&mut self, focus: [f64; 3], hour: f64) {
        let jumped = |a: &[f64; 3], ha: f64, b: &[f64; 3], hb: f64| {
            let dh = (ha - hb).rem_euclid(24.0);
            (a[0] - b[0]).hypot(a[1] - b[1]) > CUT_JUMP_M || dh.min(24.0 - dh) > CUT_HOUR_H
        };
        if let Some((rx, at, h)) = &self.cut_rx {
            match rx.try_recv() {
                Ok(Ok(w)) => {
                    let stale = jumped(at, *h, &focus, hour);
                    self.cut_rx = None;
                    if !stale {
                        if let Some(src) = self.source.clone() {
                            self.sim = Some(start_async(w, src, self.life_shared.clone(), self.opts.npc.vehicles));
                            self.last_steps = 0;
                            self.cut_post = Some(0); // the next post is the cut's first frame
                            self.cuts += 1;
                        }
                    } else {
                        self.start_cut(focus, hour);
                    }
                }
                Ok(Err(e)) => {
                    eprintln!("agents: cut failed: {e}");
                    self.errors.push(e);
                    self.cut_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(std::sync::mpsc::TryRecvError::Disconnected) => self.cut_rx = None,
            }
        } else if self.sim.is_some() {
            if let Some((f, h)) = self.last_focus {
                if jumped(&f, h, &focus, hour) {
                    self.start_cut(focus, hour);
                }
            }
        }
        self.last_focus = Some((focus, hour));
    }

    /// Build the simulation round `focus` at `hour` on a thread (`--crowd`).
    fn start_cut(&mut self, focus: [f64; 3], hour: f64) {
        let Some(src) = self.source.clone() else { return };
        let density = self.opts.density;
        let life_ctx = self.life_context();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("eo-agents-sim-cut".into())
            .spawn(move || {
                let _ = tx.send(Ok(build_sim(&src, focus, density, Some(hour), car_density_on().then_some(hour), None, CUT_WARMUP_STEPS, &life_ctx)));
            })
            .expect("spawn simulation cut");
        self.cut_rx = Some((rx, focus, hour));
    }

    /// Whether a cut is being built or its street is not drawn yet (`--crowd`; always false without it).
    pub fn cut_pending(&self) -> bool {
        self.cut_rx.is_some() || self.cut_post.is_some()
    }

    /// Pump (time held) until a pending cut's street is drawn, at most
    /// `timeout_s` (`--crowd`; returns at once without it or without a cut).
    pub fn settle(&mut self, ctx: &GpuContext, renderer: &Renderer, focus: [f64; 3], timeout_s: f64) {
        if !self.opts.crowd {
            return;
        }
        let t = Instant::now();
        self.pump(ctx, renderer, focus, 0.0);
        while self.cut_pending() && t.elapsed().as_secs_f64() < timeout_s {
            std::thread::sleep(std::time::Duration::from_millis(2));
            self.pump(ctx, renderer, focus, 0.0);
        }
        if self.cut_pending() {
            eprintln!("agents: cut still pending after {timeout_s:.0} s");
        }
    }

    /// `--crowd` (captures): the simulated people and vehicles drawn now,
    /// all and within 50 / 150 m of `eye`, and the cuts made so far.
    pub fn census_json(&self, eye: Vec3) -> serde_json::Value {
        let lib = self.lib.as_deref();
        // a model's class (people, vehicles, and the animals and their leashes apart).
        let class = |a: &GpuAgent| lib.and_then(|l| l.models.get(a.model as usize)).map_or(eo_agents::CLASS_VEHICLE, |m| m.class);
        let list = self.last.as_deref().map(|v| v.as_slice()).unwrap_or(&[]);
        let near = |a: &GpuAgent, r: f32| Vec3::from(a.pos).distance(eye) < r;
        let count = |c: u32, r: f32| list.iter().filter(|a| class(a) == c && near(a, r)).count();
        let (person, vehicle, creature) = (eo_agents::CLASS_PERSON, eo_agents::CLASS_VEHICLE, eo_agents::CLASS_CREATURE);
        serde_json::json!({
            "people": count(person, f32::INFINITY), "people_50m": count(person, 50.0), "people_150m": count(person, 150.0),
            "vehicles": count(vehicle, f32::INFINITY), "vehicles_50m": count(vehicle, 50.0), "vehicles_150m": count(vehicle, 150.0),
            "creatures": count(creature, f32::INFINITY), "creatures_50m": count(creature, 50.0),
            "parked": self.parked.len(), "cuts": self.cuts,
        })
    }

    /// The bulldogs and pigeons drawn now: [dogs, dogs within `near_m` of `eye`,
    /// pigeons, pigeons within `near_m`] (the bench's what-was-there line).
    pub fn animals_drawn(&self, eye: Vec3, near_m: f32) -> [u32; 4] {
        let (Some(lib), Some(list)) = (self.lib.as_deref(), self.last.as_deref()) else { return [0; 4] };
        let model = |n: &str| lib.creature(n).map(|c| c.model);
        let dog = model(eo_agents::creatures::BULLDOG.name);
        let birds = [model(eo_agents::creatures::PIGEON_CLOSED.name), model(eo_agents::creatures::PIGEON_OPEN.name)];
        let mut n = [0u32; 4];
        for a in list {
            let k = if Some(a.model) == dog { 0 } else if birds.contains(&Some(a.model)) { 2 } else { continue };
            n[k] += 1;
            if Vec3::from(a.pos).distance(eye) < near_m {
                n[k + 1] += 1;
            }
        }
        n
    }

    /// `--smooth-time`: the drawn hour follows the simulation's clock (eo-sim's
    /// fixed-step `World::time`, the server's in an online client; nothing here
    /// keeps time): the hour the look held when the clock was first read, plus
    /// the simulation time since, through the look's soft path. An hour set
    /// from elsewhere (a capture card, `--time-of-day` at start) or a
    /// simulation started again (its time going back) anchors it anew. Without
    /// a simulation (`--no-agents`) this is never called and the hour stays.
    fn follow_clock(&mut self, renderer: &Renderer) {
        if !renderer.look.options.lighting.smooth_time {
            return;
        }
        let now = renderer.look.time_of_day();
        let t = self.sim_time;
        let (h0, t0) = match self.clock {
            Some((h0, t0, last)) if last == now && t >= t0 => (h0, t0),
            _ => (now, t),
        };
        renderer.look.set_time_of_day_smooth(h0 + (t - t0) / 3600.0);
        self.clock = Some((h0, t0, renderer.look.time_of_day()));
    }

    /// Walkers the feed moved off a drawn carriageway onto its footway (last build).
    pub fn moved_to_footway(&self) -> usize {
        self.feed.as_ref().map(|f| f.moved_to_footway()).unwrap_or(0)
    }

    /// The newest simulated instances (captures pick their subjects from them).
    pub fn snapshot(&self) -> Vec<GpuAgent> {
        let mut agents = self.last.as_deref().cloned().unwrap_or_default();
        apply_walker_poses(&mut agents, &self.walker_slots, &self.physical_walkers, self.lib.as_deref());
        apply_vehicle_poses(&mut agents, &self.vehicle_slots, &self.physical_traffic);
        agents
    }

    /// The player's body and cars as this frame's extra instances (`--play`).
    pub fn set_player(&mut self, visual: &mut PlayerVisual, player: &eo_player::Player, cw: &eo_player::world::CollisionWorld, body_visible: bool, dt: f64) {
        self.set_player_with_car_access(visual, player, cw, body_visible, dt, None);
    }

    pub fn set_player_with_car_access(&mut self, visual: &mut PlayerVisual, player: &eo_player::Player, cw: &eo_player::world::CollisionWorld, body_visible: bool, dt: f64, transfer: Option<&crate::car_access::Frame>) {
        self.set_player_entry(visual, player, cw, body_visible, dt, transfer, None);
    }

    pub fn set_player_entry(&mut self, visual: &mut PlayerVisual, player: &eo_player::Player, cw: &eo_player::CollisionWorld, body_visible: bool, dt: f64, transfer: Option<&crate::car_access::Frame>, boarding: Option<&crate::boarding::Frame>) {
        self.extras.clear();
        self.test_rows.clear();
        self.player_hero_input = None;
        if let Some(lib) = &self.lib {
            let helm = (self.opts.occupants && body_visible).then(|| crate::boarding::pilot(player, cw)).flatten();
            let placement = boarding.or(helm.as_ref());
            let mut test_drawn = None;
            if let Some(body) = &lib.test_player {
                let seat = if self.opts.occupants && let eo_player::Mode::Driving(i) = player.mode {
                    let car = &player.vehicles[i];
                    lib.model(visual.override_body(i).unwrap_or(car.spec.config.model.body()))
                        .and_then(|model| lib.meta.driver_cabins.get(&model))
                        .map(|c| car.datum(cw) + car.pose(cw).1 * (glam::DVec3::from(c.seat.map(f64::from)) * eo_data::groundscale::vehicles()))
                } else { None };
                let posed = match (transfer, placement) {
                    (Some(frame), _) => Some(visual.test.car_frame(body, frame)),
                    (_, Some(frame)) => Some(visual.test.boarding_frame(body, frame)),
                    _ => visual.test.frame(body, player, cw, body_visible, dt as f32, seat),
                };
                if let Some((rows, instance)) = posed {
                    self.test_rows.extend_from_slice(rows);
                    self.extras.push(instance);
                    if player.mode == eo_player::Mode::OnFoot {
                        test_drawn = Some((instance.pos.map(f64::from), f64::from(body.height)));
                    }
                }
            }
            let door = transfer.map(|frame| (frame.vehicle, frame.door)).or_else(|| boarding.and_then(|f| f.door));
            // (`--player-dna`) the player one of the digital humans: its identity, and on foot its
            // body posed by the people's own live pool (the feed draws it then, not the extras).
            let (dna_preset, dna_seed) = resolve_player_dna_input(lib, self.player_dna.as_deref(), 0);
            visual.dna = lib.human_dna.as_ref().and_then(|cat| match dna_preset {
                Some(i) => cat.resolve_preset(i),
                None => cat.resolve_seed(dna_seed),
            });
            let unified = self.opts.npc.human_dna && lib.human_dna.is_some() && lib.test_player.is_none() && self.feed.is_some() && player.mode == eo_player::Mode::OnFoot && body_visible && placement.is_none();
            let feed_has_player = self.last.as_deref().is_some_and(|l| l.iter().any(|a| a.flags & eo_agents::AGENT_PLAYER != 0));
            let draw_body = body_visible && lib.test_player.is_none() && placement.is_none() && !(unified && feed_has_player);
            visual.instances_with_door(lib, player, cw, draw_body, dt, &mut self.extras, door);
            if lib.test_player.is_none() {
                if let Some(frame) = placement {
                    let phase = frame.walk_metres / f64::from(lib.meta.motion.walk_of(0, 0)[0].max(0.3));
                    if let Some(mut person) = eo_agents::feed::player_body_with_dna(lib, visual.dna.as_ref(), frame.position.to_array(), 0.0, frame.walk_speed, phase, visual.time) {
                        person.rot = frame.orientation.as_quat().to_array();
                        if let Some(posture) = frame.posture { posture.apply(lib, &mut person); }
                        self.extras.push(person);
                    }
                } else if self.opts.occupants && body_visible && let eo_player::Mode::Driving(index) = player.mode {
                    // The actual drawn body may be an acquired vehicle with a different cabin.
                    let car = &player.vehicles[index];
                    let body = visual.override_body(index).unwrap_or(car.spec.config.model.body());
                    let datum = car.datum(cw).as_vec3().to_array();
                    if let Some(id) = lib.model(body)
                        && let Some(c) = self.extras.iter().find(|a| a.model == id && a.pos == datum)
                        && let Some(mut person) = eo_agents::occupants::seated(lib, c, lib.meta.player_model, eo_data::groundscale::people() as f32) {
                        person.flags = eo_agents::AGENT_PLAYER;
                        self.extras.push(person);
                    }
                }
            }
            if unified {
                let f = player.character.feet();
                let height = lib.meta.family_heights.first().copied().unwrap_or(1.75) as f64 * f64::from(visual.dna.map_or(1.0, |d| d.height_scale));
                self.player_hero_input = Some(eo_agents::feed::PlayerHeroInput {
                    feet: [f.x, f.y, f.z],
                    yaw: player.facing_yaw,
                    speed: player.ground_speed,
                    walk_phase: visual.phase,
                    time: visual.time,
                    dna_seed,
                    dna_preset,
                    look_target_world: None,
                    speaking: 0.0,
                    visible: true,
                });
                if !draw_body {
                    eo_render::deck_rooms::set_player(Some(([f.x, f.y, f.z], height)));
                }
            }
            if test_drawn.is_some() {
                // the demo avatar stands in for the pool body on a landmark deck too (eo-render deck_rooms.rs).
                eo_render::deck_rooms::set_player(test_drawn);
            }
        }
        self.mark_bores();
    }

    /// (captures) A sedan standing at `datum` facing `yaw` as this frame's only extra
    /// instance (marked in a tunnel's bore as the player's car is).
    pub fn show_car(&mut self, datum: [f64; 3], yaw: f32) {
        self.extras.clear();
        if let Some(lib) = &self.lib {
            let q = glam::Quat::from_rotation_y(yaw);
            if let Some(c) = eo_agents::feed::player_car(lib, PLAYER_CAR_BODY, datum, [q.x as f64, q.y as f64, q.z as f64, q.w as f64], 0.0, 0.0, 0.0, false, PLAYER_CAR_PAINT) {
                self.extras.push(c);
            }
        }
        self.mark_bores();
    }

    /// The player's body and cars in a tunnel's bore lit as the bore is (`--tunnels`; nothing without bores).
    pub fn mark_bores(&mut self) {
        for a in &mut self.extras {
            eo_agents::feed::mark_in_bore(a, self.structures.as_deref());
        }
    }

    pub fn capture_player(&mut self, feet: [f64; 3], yaw: f64, time: f32) -> Result<GpuAgent> {
        self.test_rows.clear();
        let lib = self.lib.as_ref().ok_or_else(|| anyhow::anyhow!("player scale reference requires the agent library"))?;
        if let Some(body) = &lib.test_player {
            let mut pose = eo_agents::test_characters::Pose::default();
            let clip = body.preview.unwrap_or_else(|| body.rig.idle());
            pose.sample(&body.rig, clip, time.clamp(0.0, body.rig.seconds(clip)), body.preview.is_some(), 1.0);
            self.test_rows = pose.rows;
            Ok(body.instance(feet.map(|v| v as f32), glam::Quat::from_rotation_y(yaw as f32)))
        } else {
            // (`--player-dna`) its identity's body; the first pool person without it.
            let (preset, seed) = resolve_player_dna_input(lib, self.player_dna.as_deref(), 0);
            let dna = lib.human_dna.as_ref().and_then(|cat| match preset {
                Some(i) => cat.resolve_preset(i),
                None => cat.resolve_seed(seed),
            });
            eo_agents::feed::player_body_with_dna(lib, dna.as_ref(), feet, yaw, 0.0, 0.0, f64::from(time))
                .ok_or_else(|| anyhow::anyhow!("no verified player avatar available for scale reference"))
        }
    }

    pub fn clear_test_pose(&mut self) {
        self.test_rows.clear();
    }

    /// (`--car-traffic`, captures) The simulation built again round `eye`
    /// looking along `forward` (`restart_sim`: deterministic, the same
    /// population every run) and waited on until the feed has drawn it; the
    /// simulated agents within `WARM_CLEAR_M` of the eye hidden until
    /// `hide_near` is cleared. Returns the vehicles and people it drew, or
    /// None (nothing warmed: no simulation here, or not in time).
    pub fn warm_traffic(&mut self, ctx: &GpuContext, renderer: &Renderer, world: &World, eye: Vec3, forward: Vec3, hour: f64) -> Option<(usize, usize)> {
        if self.remote_mode || !self.opts.on {
            return None;
        }
        self.traffic_hour = hour; // (`--car-density`) the card's own hour
        let focus = Self::focus_of(eye, forward);
        if self.opts.crowd {
            // `--crowd`: the card's street at the card's hour (the restart starts the
            // clock at `start_hour`; it was the run's start hour for every card).
            self.start_hour = renderer.look.time_of_day();
        }
        self.restart_sim(world, focus, self.opts.density);
        self.hide_near = vec![(eye.to_array(), WARM_CLEAR_M)];
        let t = Instant::now();
        while !self.startup_failed() && t.elapsed().as_secs_f64() < WARM_WAIT_S {
            self.pump(ctx, renderer, focus, 0.0);
            if let (Some(_), Some(last), Some(lib)) = (&self.sim, &self.last, &self.lib) {
                let people = last.iter().filter(|a| lib.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON)).count();
                return Some((last.len() - people, people));
            }
            if self.startup_failed() {
                eprintln!("agents: warmed traffic aborted after startup error ({:?})", self.errors);
                return None;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        eprintln!("agents: the warmed traffic did not come in {WARM_WAIT_S:.0} s");
        None
    }

    /// The camera as the simulation's focus: (x, z, view yaw atan2(dx, dz)).
    pub fn focus_of(eye: Vec3, forward: Vec3) -> [f64; 3] {
        [eye.x as f64, eye.z as f64, (forward.x as f64).atan2(forward.z as f64)]
    }
}

/// The corridor layer on the drawn deck and streets (`corridor`), starting at `hour`.
fn build_corridors(paths: &eo_data::DataPaths, source: &eo_sim::native::NativeSource, gg: &eo_landmarks::GroundGrid, ground: &Ground, walkers: bool, deck_drawn: bool, hour: f64, connected_decks: bool) -> Result<eo_sim::corridor::Corridors> {
    let js = eo_landmarks::LandmarksJs::get();
    let ca = eo_data::CaStandards::load(paths)?;
    let k_width = eo_landmarks::suspension::DeckStandards::load(&ca)?.k_width;
    let time_gap = eo_sim::Standards::load(paths)?.metric("following-time-gap")?;
    let site = eo_landmarks::golden_gate::Site::new(&eo_landmarks::golden_gate::data(js));
    let deck = corridor::Deck::new(js, &site, &|x: f64, z: f64| gg.at(x, z), k_width);
    let paved = |x: f64, z: f64| match ground {
        Ground::Street(w) => w.paved_heights(x, z),
        _ => vec![],
    };
    let carpet = |x: f64, z: f64| ground.y(x, z);
    let surfaces = corridor::Surfaces { deck: deck_drawn.then_some(&deck), street: matches!(ground, Ground::Street(_)), paved: &paved, ground: &carpet };
    let ways = if connected_decks {
        if walkers { corridor::walk_ways(&deck) } else { Vec::new() }
    } else {
        corridor::ways(source, &surfaces, walkers)
    };
    let c = eo_sim::corridor::Corridors::new(ways, eo_sim::corridor::Params::with_time_gap(time_gap), SEED_INT);
    c.hour_handle().store(hour.to_bits(), Ordering::Relaxed);
    Ok(c)
}

/// (`--npc-life`) The legal kerb stalls eo-props plans within `radius_m` of `focus`, as eo-sim stalls.
fn props_stall_inputs(pw: &eo_props::PropsWorld, focus: [f64; 2], radius_m: f64, curb_width_m: f64) -> Vec<eo_sim::stalls::StallInput> {
    pw.legal_stalls_near(focus, radius_m)
        .into_iter()
        .map(|s| eo_sim::stalls::StallInput {
            stall_id: s.stall_id,
            pos: [s.pos[0], s.pos[2]],
            heading: s.heading,
            length: s.length,
            width: curb_width_m,
            kind: eo_sim::stalls::StallKind::CurbParallel,
            street_key: s.street_key,
        })
        .collect()
}

/// (`--npc-life`) The venues residents may walk into: 21 Beaver Street when the house is
/// loaded, and (`--supermarket`) the walkable Bay Market at its floor's height.
fn life_venues(ctx: &LifeContext) -> eo_sim::venues::VenueRegistry {
    let mut venues = eo_sim::venues::VenueRegistry::new();
    if let Some(floor_y) = ctx.supermarket_floor {
        venues.register(eo_sim::venues::bay_market_layout(eo_data::groundscale::scale(), floor_y));
    }
    if let Some((door_pos, door_normal, floor_y)) = ctx.beaver_door {
        venues.register(eo_sim::venues::beaver_house_layout(door_pos, door_normal, floor_y));
    }
    venues
}

/// A simulation round `focus`: the network within `SIM_RADIUS_M` from the
/// source, one region (`region_config`), `steps` fixed steps run; with
/// `--npc-life` the residents round the focus (`Region::enable_life`).
#[allow(clippy::too_many_arguments)]
fn build_sim(source: &eo_sim::native::NativeSource, focus: [f64; 3], density: u32, crowd: Option<f64>, traffic: Option<f64>, corridors: Option<eo_sim::corridor::Corridors>, steps: usize, life: &LifeContext) -> SimWorld {
    build_sim_with(source, focus, density, crowd, region_config(density, crowd, traffic, life.npc), corridors, steps, life)
}

/// `build_sim` with the region's configuration given (a test sets the play look's
/// crowd switches on it without the process-wide statics `region_config` reads).
#[allow(clippy::too_many_arguments)]
fn build_sim_with(source: &eo_sim::native::NativeSource, focus: [f64; 3], density: u32, crowd: Option<f64>, mut cfg: RegionConfig, corridors: Option<eo_sim::corridor::Corridors>, steps: usize, life: &LifeContext) -> SimWorld {
    let tiles = source.resident_tiles(focus[0], focus[1], SIM_RADIUS_M);
    let mut net = source.new_network();
    net.add(source.build(&tiles));
    let mut w = SimWorld::new(net);
    w.corridors = corridors;
    let f = Focus { x: focus[0], z: focus[1], yaw: focus[2] };
    if life.npc.any_sim() && crowd.is_none() {
        // (`--npc-life`) the residents' day at the drawn hour (`--crowd` sets its own).
        cfg.hour = life.hour.rem_euclid(24.0);
    }
    // (`--supermarket` with `--npc-life`) the residents shop in the walkable market (eo-sim `venues`).
    cfg.supermarket = life.npc.any_sim() && life.supermarket_floor.is_some();
    let mut r = Region::new(&w.net, 0, cfg, f);
    if life.npc.any_sim() {
        let places = life.places.clone().unwrap_or_else(|| Arc::new(eo_data::places::PlaceIndex::default()));
        // every stall dimension and setback from the California standards table.
        let dims = life
            .paths
            .as_ref()
            .and_then(|p| eo_data::CaStandards::load(p).ok())
            .and_then(|ca| eo_sim::stalls::ParkingDims::from_ca_standards(&ca).ok())
            .unwrap_or_else(|| eo_sim::stalls::ParkingDims::bundled().expect("the bundled California standards table"));
        let mut stalls = eo_sim::stalls::StallRegistry::new(dims);
        if life.npc.vehicles {
            if let Some(pw) = crate::props::global_props_world() {
                let inputs = props_stall_inputs(&pw, [focus[0], focus[1]], PROPS_STALL_RADIUS_M, dims.curb_width_m);
                stalls.ingest_stalls(&w.net, &inputs);
            }
            if stalls.is_empty() {
                stalls.synthesize_from_network(&w.net, &[]);
            }
        }
        let resident_count = (48 * density.max(1) as usize).min(128);
        r.enable_life(&w.net, places, stalls, life_venues(life), resident_count);
        if let Some(l) = r.life.as_mut().filter(|_| life.npc.dogs()) {
            // (`--npc-life` dogs) the pee spots and the ground for SlideDown.
            if let Some(spots) = &life.dog_spots {
                l.set_dog_spots(spots.as_ref().clone());
            }
            l.set_dog_ground(life.dog_ground.clone());
        }
    }
    w.regions.push(r);
    for _ in 0..steps {
        w.step();
    }
    if let (Some(hour), Some(r)) = (crowd, w.regions.first()) {
        if let Some(d) = r.cfg.crowd {
            let c = r.crowd_census(&w.net, d, hour);
            eprintln!(
                "crowd: ({:.0}, {:.0}) at {hour:.2} h: {} footways, {:.0} m within {:.0} m; shops {:.2}, nightlife {:.2}, storeys {:.1}, class {:.2} (length-weighted); {:.0} people expected, {} walkers and {} cars after {steps} steps",
                focus[0], focus[1], c.footways, c.length_m, d.radius_m, c.shops, c.night, c.storeys, c.class_weight, c.people, r.crowd.walkers.len(), r.fleet.len()
            );
        }
    }
    w
}

/// The simulation on its own thread, streaming the network round its focus;
/// (`--npc-life`) handing the residents the rain, the player's feet and, with
/// their cars (`ingest_props_stalls`), the props' kerb stalls as the focus moves.
fn start_async(w: SimWorld, src: Arc<eo_sim::native::NativeSource>, life_shared: Arc<LifeShared>, ingest_props_stalls: bool) -> AsyncSim {
    let mut last = [f64::NAN; 2];
    let life_on = w.regions.first().is_some_and(|r| r.life.is_some());
    let mut last_stalls = w
        .regions
        .first()
        .filter(|r| r.life.as_ref().is_some_and(|l| l.stalls.has_ingested_stalls()))
        .map_or([f64::NAN; 2], |r| [r.focus.x, r.focus.z]);
    AsyncSim::start_with(w, move |w| {
        let f = w.regions.first().map(|r| [r.focus.x, r.focus.z]).unwrap_or([0.0; 2]);
        if !((f[0] - last[0]).hypot(f[1] - last[1]) < RESTREAM_M) {
            last = f;
            eo_sim::native::stream(w, &src, SIM_RADIUS_M);
        }
        if !life_on {
            return;
        }
        let rain = f32::from_bits(life_shared.rain_bits.load(Ordering::Relaxed));
        let player_pos = life_shared.player_pos.lock().ok().and_then(|g| *g);
        let SimWorld { net, regions, .. } = w;
        if let Some(r) = regions.first_mut() {
            r.set_rain_intensity(rain);
            r.set_player_pos(player_pos);
            if ingest_props_stalls && !((f[0] - last_stalls[0]).hypot(f[1] - last_stalls[1]) < PROPS_STALL_RESTREAM_M) {
                if let (Some(life), Some(pw)) = (r.life.as_mut(), crate::props::global_props_world()) {
                    let inputs = props_stall_inputs(&pw, f, PROPS_STALL_RADIUS_M, life.stalls.dims.curb_width_m);
                    life.stalls.ingest_stalls(net, &inputs);
                    last_stalls = f;
                }
            }
        }
    })
}

/// The player's drawn state between frames: the walk phase (`advanceGaitPhase`;
/// eo-player does not phase the body), active emote/lounging pose, and each car's wheel spin.
#[derive(Default)]
pub struct PlayerVisual {
    pub phase: f64,
    pub spins: Vec<f64>,
    pub time: f64,
    /// (`--people-gait`) unified biomechanical locomotion state for the player.
    pub loco: eo_agents::locomotion::LocomotionState,
    /// Local player emote / lounging pose (shown in both offline `--play` and online `--connect`).
    pub emote: eo_net::presence::Emote,
    emote_started: f64,
    /// Most recent lounging pose, retained during the smooth ease back up to standing height.
    last_lounge: eo_net::presence::Emote,
    /// Smooth 0..1 blend while lounging, used to lower the third-person camera eye gently.
    pub lounge_blend: f64,
    /// (`--npc-interact`) the body and paint of a player's car taken from the
    /// simulation, by vehicle slot (none: the player's own sedan).
    vehicle_overrides: Vec<Option<(String, String)>>,
    /// Body name whose mirror-trimmed mesh chassis bounds were applied to each vehicle slot.
    fitted_chassis: Vec<Option<String>>,
    /// (`--player-dna`) the player's identity (None: the first pool person, as before).
    pub dna: Option<eo_agents::human_dna::CitizenDna>,
    test: crate::test_characters::Playback,
}

/// The player's car body (src/vehicles/hero-sedan-glb.js `HERO_SEDAN_ASSET`: the sedan LOD0).
pub const PLAYER_CAR_BODY: &str = "sedan";
/// The player's car paint (the civilian set's `red`; the JS hero sedan takes its paint from the presentation draw).
pub const PLAYER_CAR_PAINT: &str = "#a8332b";

/// Terrain-aligned quaternion for a lounging player resting on sloped open ground
/// (clamped to <= 25 deg so steep edges never flip the avatar).
fn player_lounge_rot(cw: &eo_player::world::CollisionWorld, x: f64, z: f64, yaw: f32, slope_blend: f32) -> [f32; 4] {
    let y_rot = glam::Quat::from_rotation_y(yaw);
    if slope_blend <= 1e-4 {
        return y_rot.to_array();
    }
    let eps = 0.65;
    let dx = (cw.ground.ground_y(x + eps, z) - cw.ground.ground_y(x - eps, z)) / (2.0 * eps);
    let dz = (cw.ground.ground_y(x, z + eps) - cw.ground.ground_y(x, z - eps)) / (2.0 * eps);
    let raw_n = glam::Vec3::new(-dx as f32, 1.0, -dz as f32).normalize_or(glam::Vec3::Y);
    let max_sin = 25.0_f32.to_radians().sin();
    let horiz = raw_n.x.hypot(raw_n.z);
    let n = if horiz > max_sin {
        let s = max_sin / horiz;
        glam::Vec3::new(raw_n.x * s, (1.0 - max_sin * max_sin).sqrt(), raw_n.z * s)
    } else {
        raw_n
    };
    let up = glam::Vec3::Y.lerp(n, slope_blend.clamp(0.0, 1.0)).normalize_or(glam::Vec3::Y);
    (glam::Quat::from_rotation_arc(glam::Vec3::Y, up) * y_rot).normalize().to_array()
}

impl PlayerVisual {
    pub fn override_body(&self, i: usize) -> Option<&str> { self.vehicle_overrides.get(i)?.as_ref().map(|(body, _)| body.as_str()) }

    /// (`--npc-interact`) Draw vehicle slot `idx` with `body` and `paint` (a car taken from the simulation).
    pub fn set_vehicle_override(&mut self, idx: usize, body: String, paint: String) {
        if self.vehicle_overrides.len() <= idx {
            self.vehicle_overrides.resize(idx + 1, None);
        }
        self.vehicle_overrides[idx] = Some((body, paint));
        if idx < self.fitted_chassis.len() {
            self.fitted_chassis[idx] = None;
        }
    }

    pub fn vehicle_body<'a>(&'a self, idx: usize, car: &'a eo_player::vehicle::Vehicle) -> &'a str {
        self.vehicle_overrides
            .get(idx)
            .and_then(|o| o.as_ref())
            .map_or(car.spec.config.model.body(), |(b, _)| b.as_str())
    }

    pub fn mark_fitted_chassis(&mut self, idx: usize, body: String) {
        if self.fitted_chassis.len() <= idx {
            self.fitted_chassis.resize(idx + 1, None);
        }
        self.fitted_chassis[idx] = Some(body);
    }

    /// Start (or clear) a player emote/lounging pose at the current clock time.
    pub fn set_emote(&mut self, e: eo_net::presence::Emote) {
        self.emote = e;
        self.emote_started = self.time;
        if e.is_lounge() {
            self.last_lounge = e;
        }
    }

    /// Cycle `None -> LieBack -> LieSide -> LieStomach -> SitLounge -> None`.
    pub fn cycle_lounge(&mut self) -> eo_net::presence::Emote {
        let next = self.emote.next_lounge();
        self.set_emote(next);
        next
    }

    /// End any held emote and stand back up.
    pub fn clear_emote(&mut self) {
        self.emote = eo_net::presence::Emote::None;
    }

    /// Advance the smooth 0..1 lounging camera-height blend (tau = 0.28 s).
    pub fn step_lounge_blend(&mut self, dt: f64) {
        let target = if self.emote.is_lounge() { 1.0 } else { 0.0 };
        let k = if dt <= 0.0 { 1.0 } else { 1.0 - (-dt.min(0.1) / 0.28).exp() };
        self.lounge_blend += (target - self.lounge_blend) * k;
        if (self.lounge_blend - target).abs() < 1e-4 {
            self.lounge_blend = target;
        }
    }

    /// Smooth third-person camera eye drop in metres while lounging (0 when standing).
    pub fn camera_drop_m(&self) -> f64 {
        let full = match self.last_lounge {
            eo_net::presence::Emote::SitLounge => 0.44,
            eo_net::presence::Emote::LieBack | eo_net::presence::Emote::LieSide | eo_net::presence::Emote::LieStomach => 0.72,
            _ => 0.0,
        };
        self.lounge_blend * full
    }
}

pub fn fit_player_vehicles_with_lib(
    lib: &Library,
    visual: &mut PlayerVisual,
    player: &mut eo_player::Player,
    cw: &mut eo_player::CollisionWorld,
) -> usize {
    let scale = eo_data::groundscale::vehicles() as f32;
    visual.fitted_chassis.resize(player.vehicles.len(), None);
    let mut fitted = 0;
    for (k, car) in player.vehicles.iter_mut().enumerate() {
        let body = visual.vehicle_body(k, car).to_string();
        if visual.fitted_chassis[k].as_deref() == Some(body.as_str()) {
            continue;
        }
        if let Some(model) = lib.model(&body)
            && let Some(geom) = lib.vehicle_chassis_geometry(model, scale)
        {
            let min = glam::Vec3::from_array(geom.min_xyz_m);
            let max = glam::Vec3::from_array(geom.max_xyz_m);
            if car.fit_chassis_bounds(cw, min, max) {
                visual.fitted_chassis[k] = Some(body);
                fitted += 1;
            }
        }
    }
    fitted
}

impl PlayerVisual {
    pub fn instances(&mut self, lib: &Library, player: &eo_player::Player, cw: &eo_player::world::CollisionWorld, body_visible: bool, dt: f64, out: &mut Vec<GpuAgent>) {
        self.instances_with_door(lib, player, cw, body_visible, dt, out, None);
    }

    fn instances_with_door(&mut self, lib: &Library, player: &eo_player::Player, cw: &eo_player::world::CollisionWorld, body_visible: bool, dt: f64, out: &mut Vec<GpuAgent>, door: Option<(usize, f32)>) {
        use eo_net::presence::Emote;
        use eo_player::Mode;
        self.time += dt;
        if self.emote != Emote::None {
            let dur = self.emote.seconds();
            if (dur > 0.0 && self.time - self.emote_started >= dur)
                || player.mode != Mode::OnFoot
                || player.ground_speed > 0.35
                || player.is_swimming(cw)
                || (self.emote.is_lounge()
                    && eo_agents::remote::emote_family(self.emote as u8)
                        .is_none_or(|f| lib.meta.motion.pick_loop(f, "player-self").is_none()))
            {
                self.emote = Emote::None;
            }
        }
        self.step_lounge_blend(dt);
        let height = lib.meta.drawn_height(0);
        self.phase = eo_agents::gait::advance_phase(self.phase, player.ground_speed, dt, height);
        let mut drawn = None;
        if player.mode == Mode::OnFoot && body_visible {
            let f = player.character.feet();
            let body = if lib.meta.motion.realistic_gait && lib.meta.motion.styled() {
                let b = eo_agents::feed::player_body_loco(
                    lib,
                    &mut self.loco,
                    [f.x, f.y, f.z],
                    player.facing_yaw,
                    if self.emote != Emote::None { 0.0 } else { player.ground_speed },
                    player.character.crouched,
                    !player.character.grounded,
                    self.time,
                    dt,
                );
                self.phase = self.loco.phase;
                // (`--player-dna`) the identity's model and height on the gait path too.
                b.map(|mut b| {
                    if let Some(d) = self.dna.as_ref() {
                        b.model = d.model;
                        b.scale = eo_data::groundscale::people() as f32 * d.height_scale;
                    }
                    b
                })
            } else {
                eo_agents::feed::player_body_with_dna(lib, self.dna.as_ref(), [f.x, f.y, f.z], player.facing_yaw, player.ground_speed, self.phase, self.time)
            };
            if let Some(mut b) = body {
                if self.emote != Emote::None
                    && let Some(family) = eo_agents::remote::emote_family(self.emote as u8)
                    && let Some((slot, lp)) = lib.meta.motion.pick_loop(family, "player-self")
                {
                    let secs = lib.meta.motion.loop_seconds(slot, lp).max(0.1);
                    b.clip = slot as u32;
                    b.clip_phase = lib.meta.motion.clip_phase(slot, lp, (self.time - self.emote_started) / secs);
                    b.speed = 0.0;
                    b.steer = 0.0;
                    b.rot = glam::Quat::from_rotation_y(player.facing_yaw as f32).to_array();
                    if self.emote.is_lounge() {
                        // Align to open terrain slope when resting on grass/hills; stay level on flat decks/floors.
                        let gy = cw.ground.ground_y(f.x, f.z);
                        if (f.y - gy).abs() <= 0.35 {
                            let blend = if self.emote == Emote::SitLounge { 0.88 } else { 1.0 };
                            b.rot = player_lounge_rot(cw, f.x, f.z, player.facing_yaw as f32, blend);
                            b.pos[1] += 0.016;
                        }
                    } else if self.emote == Emote::Selfie
                        && let Some(ph) = eo_agents::rig::phone(lib, &b)
                    {
                        out.push(ph);
                    }
                }
                out.push(b);
                drawn = Some(([f.x, f.y, f.z], height));
            }
        }
        // the body on a landmark deck: its contact occlusion and the room's light (eo-render deck_rooms.rs).
        eo_render::deck_rooms::set_player(drawn);
        crate::bicycle::instances(lib, player, body_visible, out);
        self.spins.resize(player.vehicles.len(), 0.0);
        for (k, v) in player.vehicles.iter().enumerate() {
            let speed = v.forward_speed(cw);
            self.spins[k] += speed * dt / v.spec.wheel_radius.max(0.2);
            let (_, rot) = v.pose(cw);
            let datum = v.datum(cw);
            let steer = v.controller.wheels().first().map(|w| w.steering as f64).unwrap_or(0.0);
            let braking = v.controls.brake > 0.0 || v.controls.handbrake;
            let (body, paint) = self.vehicle_overrides.get(k).and_then(|o| o.as_ref()).map_or((v.spec.config.model.body(), PLAYER_CAR_PAINT), |(b, p)| (b.as_str(), p.as_str()));
            if let Some(mut c) = eo_agents::feed::player_car(lib, body, [datum.x, datum.y, datum.z], [rot.x, rot.y, rot.z, rot.w], self.spins[k], steer, speed, braking, paint) {
                if let Some((i, fraction)) = door && i == k {
                    c.clip_phase = fraction;
                }
                out.push(c);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hatchback_contact_uses_the_body_drawn_by_the_fleet() {
        use eo_player::traffic_contact::{ContactTraffic, TrafficTarget};
        use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player, StepInput};
        use eo_sim::output::{AgentBuffer, AgentInstance, KIND_SEDAN};
        use glam::DVec3;

        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
        }

        let paths = eo_data::DataPaths::discover().unwrap();
        let lib = Arc::new(Library::load_with(&paths.repo_root, None, &eo_agents::library::PeopleSource::Off).unwrap());
        let models = TrafficModels::load(&lib).unwrap();
        let hatch = lib.model("compactHatch").expect("shipped hatchback");
        let id = (1..256).find(|&id| {
            lib.traffic_model(&models.catalog, SEED_INT, id, KIND_SEDAN).is_some_and(|(_, model)| model == hatch)
        }).expect("an ambient hatchback");
        let route = AgentInstance { id, pos: [0.0, 0.0, 8.0], ..Default::default() };
        let frame = eo_sim::world::Frame {
            regions: vec![AgentBuffer { vehicles: vec![route], ..Default::default() }],
            ..Default::default()
        };
        let mut feeder = Feeder::new(lib.clone(), Ground::Flat, None, SEED_INT).unwrap();
        let mut drawn = vec![];
        feeder.build(&frame, &mut drawn);
        assert_eq!(drawn.len(), 1);
        assert_eq!(drawn[0].model, hatch);

        let (chassis, _, model) = models.select(&lib, route.id, route.kind).unwrap();
        let (min, max) = lib.vehicle_chassis_bounds(drawn[0].model).unwrap();
        assert_eq!(chassis.length(), max.z * drawn[0].scale - min.z * drawn[0].scale);
        let expected = f64::from(drawn[0].pos[2] + min.z * drawn[0].scale)
            - eo_player::tuning::capsule::RADIUS_M - eo_player::tuning::capsule::CONTROLLER_OFFSET_M;

        for dynamic in [false, true] {
            let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
            world.load_blocking(DVec3::ZERO, eo_player::world::STEP_RADIUS_M);
            let mut player = Player::new(DVec3::ZERO, 0.0);
            let mut traffic = TrafficBodies::default();
            let walk = StepInput { move_y: 1.0, ..Default::default() };
            for _ in 0..480 {
                let pose = TrafficPose { id: u64::from(id), datum: drawn[0].pos, yaw: route.heading, pitch: 0.0, chassis };
                if dynamic {
                    ContactTraffic::sync(&mut world, &mut traffic, player.character.feet(), player.ground_speed,
                        Default::default(), [TrafficTarget { pose, speed: 0.0, model, parked: false }]);
                } else {
                    traffic.sync(&mut world, [pose]);
                }
                player.fixed_step(&mut world, &walk);
            }
            let stop = player.character.feet().z;
            if dynamic {
                let mass = world.physics.bodies.iter().find(|(_, body)| body.is_dynamic()).unwrap().1.mass();
                let hatchback = eo_player::vehicle::VehicleConfig { model: eo_player::vehicle::VehicleModel::Hatchback, ..Default::default() }.spec();
                assert!((f64::from(mass) - hatchback.curb_mass_kg).abs() < 0.1,
                    "drawn hatchback has a {mass:.1} kg rigid body; expected {:.1} kg", hatchback.curb_mass_kg);
            }
            assert!((stop - expected).abs() < 0.04, "dynamic={dynamic}: stops at {stop:.3} m, expected {expected:.3} m");
            eprintln!("hatchback dynamic={dynamic}: stops at {stop:.3} m, expected {expected:.3} m");
        }
    }

    #[test]
    fn walker_render_pose_follows_identity_across_slot_reuse() {
        use eo_agents::feed::WalkerSlot;
        use eo_player::people_contact::WalkerPose;
        let slot = |id, index| WalkerSlot { id, index, feet: [7., 0., 8.], style: 0, phase: 0., stride_m: 1.4 };
        let pose = WalkerPose { model: 5, route_feet: [7., 0., 8.], feet: [8., 0.1, 9.],
            rotation: glam::Quat::from_rotation_z(0.7).to_array(), walking_speed: 0.2, phase: 0.24 };
        let poses = [(41, pose)].into_iter().collect();
        let original = GpuAgent { model: 5, ..Default::default() };
        let mut bodies = [original; 2];
        apply_walker_poses(&mut bodies, &[slot(41, 0), slot(42, 1)], &poses, None);
        let struck = bodies[0];
        assert_eq!((struck.pos, struck.rot, struck.speed, struck.anim), (pose.feet, pose.rotation, pose.walking_speed, pose.phase));
        bodies = [original; 2];
        apply_walker_poses(&mut bodies, &[slot(42, 0), slot(41, 1)], &poses, None);
        assert_eq!(bodies, [original, struck]);
        bodies = [original; 2];
        let distant = WalkerSlot { feet: [80., 0., 8.], ..slot(41, 0) };
        apply_walker_poses(&mut bodies, &[distant], &poses, None);
        assert_eq!(bodies, [original; 2]);
    }

    #[test]
    fn the_drawn_vehicle_selects_its_mass_within_a_mixed_traffic_class() {
        use eo_player::traffic_contact::{ContactTraffic, TrafficTarget};
        use eo_player::vehicle::{VehicleConfig, VehicleModel};
        use eo_player::{BuildingSet, CollisionWorld, GroundProvider};
        use eo_sim::output::{KIND_BUS, KIND_SEDAN, KIND_TAXI, KIND_TRUCK};
        use glam::DVec3;

        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0. }
        }
        let paths = eo_data::DataPaths::discover().unwrap();
        let mut lib = Library::load_with(&paths.repo_root, None, &eo_agents::library::PeopleSource::Off).unwrap();
        let models = TrafficModels::load(&lib).unwrap();
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, eo_player::world::STEP_RADIUS_M);
        let mut scripted = TrafficBodies::default();
        let curb = |model| VehicleConfig { model, ..Default::default() }.spec().curb_mass_kg;
        for (kind, body, expected) in [
            (KIND_SEDAN, "compactHatch", curb(VehicleModel::Hatchback)),
            (KIND_SEDAN, "sedan", curb(VehicleModel::Sedan)),
            (KIND_TRUCK, "deliveryVan", curb(VehicleModel::DeliveryVan)),
            (KIND_SEDAN, "compactHatchSport", curb(VehicleModel::Hatchback)),
            (KIND_SEDAN, "compactHatchCross", curb(VehicleModel::Hatchback)),
            (KIND_SEDAN, "sedanSport", curb(VehicleModel::Sedan)),
            (KIND_SEDAN, "sedanLuxe", curb(VehicleModel::Sedan)),
            (KIND_SEDAN, "coupe", 1276.86),
            (KIND_SEDAN, "wagon", 1710.04),
            (KIND_SEDAN, "compactSuv", 1606.62),
            (KIND_SEDAN, "minivan", 1568.07),
            (KIND_TAXI, "taxi", 1663.78),
            (KIND_TAXI, "taxiCheckered", 1663.78),
            (KIND_TAXI, "taxiAdBoard", 1663.78),
            (KIND_TRUCK, "pickup", 2025.29),
            (KIND_TRUCK, "fullSizeSuv", 2510.18),
            (KIND_TRUCK, "boxTruck", 3991.61),
            (KIND_BUS, "cityBus", 12578.12),
        ] {
            let id = (0..512).find(|&id| lib.traffic_model(&models.catalog, SEED_INT, id, kind)
                .is_some_and(|(_, m)| lib.meta.model_names[m as usize] == body)).expect("body in the shipped fleet");
            let (chassis, _, model) = models.select(&lib, id, kind).unwrap();
            for parked in [false, true] {
                let pose = TrafficPose { id: 1, datum: [0.; 3], yaw: 0., pitch: 0., chassis };
                let target = TrafficTarget { pose, model, speed: 0., parked };
                ContactTraffic::sync(&mut world, &mut scripted, DVec3::ZERO, 0., Default::default(), [target]);
                let mut dynamic = world.physics.bodies.iter().filter(|(_, b)| b.is_dynamic());
                let mass = dynamic.next().expect("active traffic body").1.mass();
                assert!(dynamic.next().is_none(), "the reused slot retained the previous body");
                assert!((f64::from(mass) - expected).abs() < 0.1, "{body}, parked={parked}, rigid-body mass {mass} kg, reference {expected} kg");
                eprintln!("traffic {body}, parked={parked}: {mass:.1} kg");
            }
        }
        // Include the special bodies outside the four ordinary moving traffic classes.
        for (body, expected_kg) in [("patrolSedan", 1982.65), ("patrolSuv", 2119.18), ("exoticCoupe", 1451.04)] {
            let index = lib.model(body).expect("shipped special body");
            let instance = GpuAgent { model: index, scale: eo_data::groundscale::vehicles() as f32, rot: glam::Quat::IDENTITY.to_array(), ..Default::default() };
            let target = models.parked_target(&lib, &instance, None).expect("parked mesh contact");
            assert!(matches!(target.pose.chassis, TrafficChassis::Mesh { .. }));
            ContactTraffic::sync(&mut world, &mut scripted, DVec3::ZERO, 0., Default::default(), [target]);
            let mut bodies = world.physics.bodies.iter().filter(|(_, b)| b.is_dynamic());
            let mass = bodies.next().unwrap().1.mass();
            assert!(bodies.next().is_none());
            assert!((mass - expected_kg).abs() < 0.1, "{body}: {mass} kg vs {expected_kg} kg");
        }
        lib.meta.vehicle_models.retain(|name, _| name == "sedan");
        let (_, _, fallback) = models.select(&lib, 1, KIND_BUS).unwrap();
        assert_eq!(fallback, eo_player::traffic_contact::TrafficModel::from_body("sedan"), "partial library draws its fallback sedan");
    }

    /// `--crowd`'s population at the capture cards' places and hours (a
    /// diagnostic: `cargo test --release -p eo-app crowd_at_the_cards -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn crowd_at_the_cards() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let walks = walk_paths(&paths, &city);
        eprintln!("walks of their own: {} ({} pedestrian)", walks.len(), walks.iter().filter(|w| w.highway == "pedestrian").count());
        let source = eo_sim::native::load(&paths).unwrap().with_frontage(frontage_edges(&city)).with_paths(walks);
        for (name, x, z, hour) in [
            ("alley", 1712.0, -1439.0, 12.0),
            ("plaza", 2606.0, -2366.0, 12.0),
            ("castro-night", -1710.0, 2353.0, 21.0),
            ("mission-wet", 100.0, 3520.0, 22.0),
            ("downtown-golden", 1883.0, -1799.0, 18.5),
            ("viaduct-golden", 135.0, 1136.0, 18.5),
            ("embarcadero-blue", 3087.0, -2068.0, 19.25),
        ] {
            let t = std::time::Instant::now();
            let _ = build_sim(&source, [x, z, 0.0], 1, Some(hour), None, None, 60, &LifeContext::default());
            eprintln!("  {name}: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// The frontage survey reads every building edge, its storeys and its use.
    #[test]
    fn frontage_edges_carry_use_and_storeys() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let edges = frontage_edges(&city);
        assert!(edges.len() > city.buildings.len() * 3, "every ring's edges");
        assert!(edges.iter().any(|e| e.night) && edges.iter().any(|e| e.shops), "both uses found");
        assert!(edges.iter().all(|e| e.storeys >= 1.0 && !(e.shops && e.night)));
    }

    #[test]
    fn startup_failed_detects_terminal_loader_and_feed_failures() {
        let make_rt = |on: bool, remote_mode: bool| AgentRuntime {
            opts: AgentOpts { on, ..Default::default() },
            driver_eye: None,
            traffic_obstacle: None,
            on_foot_player: None,
            lib: None,
            traffic_models: None,
            lib_rx: None,
            sim_rx: None,
            corridor_hour: None,
            last_hour: f64::NAN,
            gg_ground: None,
            sim: None,
            feed: None,
            feed_failed: false,
            ground: Ground::Flat,
            structures: None,
            physical_traffic: Default::default(),
            vehicle_slots: Vec::new(),
            traffic_observations: None,
            model_footprints: Arc::new(FootprintSlot::default()),
            remote_traffic: Default::default(),
            walker_slots: Vec::new(),
            dog_sounds: Vec::new(),
            physical_walkers: Default::default(),
            posed_agents: Vec::new(),
            reset_walkers: false,
            last: None,
            last_hero: None,
            hero_on_gpu: false,
            player_hero_input: None,
            player_dna: None,
            last_steps: 0,
            last_corridor_steps: 0,
            scratch: vec![],
            extras: vec![],
            test_rows: vec![],
            parked: vec![],
            hide_near: vec![],
            hide_parked: vec![],
            remap_people: vec![],
            started: Instant::now(),
            sim_ready_ms: None,
            lib_ready_ms: None,
            errors: vec![],
            sim_time: 0.0,
            remote: None,
            remote_mode,
            hide_people: false,
            clock: None,
            city: None,
            source: None,
            start_hour: 12.0,
            traffic_hour: 12.0,
            last_focus: None,
            cut_rx: None,
            cut_post: None,
            cuts: 0,
            plazas: Default::default(),
            decks: None,
            bridge_walk: None,
            places: None,
            paths: None,
            beaver_door: None,
            supermarket_floor: None,
            life_shared: Arc::new(LifeShared::default()),
            occupied_stalls: std::collections::HashSet::new(),
            life_hour: 12.0,
            dog_spots: None,
            dog_ground: None,
            habitat_src: None,
            habitat: None,
            fauna: None,
            npc_interact: false,
            stolen_sim_vehicles: std::collections::HashSet::new(),
        };

        // Disabled runtime is immediately ready and never failed.
        let off = make_rt(false, false);
        assert!(off.ready() && !off.startup_failed());

        // Active loaders in flight: not failed.
        let mut loading = make_rt(true, false);
        let (_lib_tx, lib_rx) = std::sync::mpsc::channel();
        let (_sim_tx, sim_rx) = std::sync::mpsc::channel();
        loading.lib_rx = Some(lib_rx);
        loading.sim_rx = Some(sim_rx);
        assert!(!loading.ready() && !loading.startup_failed());

        // Sim loader failed (channel cleared with sim=None): startup_failed immediately aborts wait_ready!
        loading.sim_rx = None;
        assert!(loading.startup_failed());

        // Remote mode has no local sim; only lib loader or feed failure is terminal.
        let mut remote = make_rt(true, true);
        let (_r_tx, r_rx) = std::sync::mpsc::channel();
        remote.lib_rx = Some(r_rx);
        assert!(!remote.startup_failed());
        remote.feed_failed = true;
        assert!(remote.startup_failed());
    }

    #[test]
    fn traffic_street_plan_cli_overrides_play_default() {
        assert!(!traffic_street_plan_from(&[] as &[&str], None));
        assert!(traffic_street_plan_from(&[] as &[&str], Some(true)));
        assert!(!traffic_street_plan_from(&[] as &[&str], Some(false)));
        assert!(!traffic_street_plan_from(&["--no-traffic-street-plan"], Some(true)));
        assert!(traffic_street_plan_from(&["--traffic-street-plan"], Some(false)));
        assert!(traffic_street_plan_from(&["--no-traffic-street-plan", "--traffic-street-plan"], Some(false)));
        assert!(!traffic_street_plan_from(&["--traffic-street-plan", "--no-traffic-street-plan"], Some(true)));
    }

    #[test]
    fn apply_vehicle_poses_updates_moving_agents_from_physical_traffic_slots() {
        use eo_agents::feed::VehicleSlot;
        let orig = GpuAgent {
            pos: [1.0, 2.0, 3.0],
            rot: glam::Quat::IDENTITY.to_array(),
            speed: 4.0,
            model: 2,
            ..Default::default()
        };
        let mut agents = [orig; 3];
        let regional_id = 17u64;
        let corridor_id = (1u64 << 63) | 99u64;
        let slots = [
            VehicleSlot { id: regional_id, index: 0 },
            VehicleSlot { id: 18u64, index: 1 },
            VehicleSlot { id: corridor_id, index: 2 },
        ];
        let rot_a = glam::Quat::from_rotation_y(0.5).to_array();
        let rot_c = glam::Quat::from_rotation_y(-0.3).to_array();
        let mut poses = eo_agents::feed::TrafficPoses::new();
        poses.insert(regional_id, ([10.0, 2.5, 30.0], rot_a, 8.5));
        poses.insert(corridor_id, ([50.0, 12.0, 60.0], rot_c, 16.0));
        apply_vehicle_poses(&mut agents, &slots, &poses);
        assert_eq!((agents[0].pos, agents[0].rot, agents[0].speed), ([10.0, 2.5, 30.0], rot_a, 8.5));
        assert_eq!(agents[1], orig, "unmatched vehicle slot stays untouched");
        assert_eq!((agents[2].pos, agents[2].rot, agents[2].speed), ([50.0, 12.0, 60.0], rot_c, 16.0));
    }

    #[test]
    fn map_traffic_observations_distinguishes_regional_parked_and_corridor_ids() {
        let regional_id = 42u64;
        let other_region_id = (1u64 << 32) | 42u64;
        let parked_car_id = parked_id(&GpuAgent { pos: [12.0, 0.0, 34.0], ..Default::default() });
        let corridor_id = (1u64 << 63) | 77u64;
        let active = vec![
            (regional_id, [10.0, 1.5, 20.0], 0.4, 4.1, 1.9),
            (other_region_id, [15.0, 1.5, 25.0], 0.5, 4.5, 2.0),
            (parked_car_id, [12.0, 0.2, 34.0], 1.2, 4.4, 1.85),
            (corridor_id, [50.0, 11.0, 60.0], -0.2, 5.2, 2.1),
        ];
        let obs = map_traffic_observations(active, &Ground::Flat, None);
        assert_eq!(obs.len(), 4);
        assert_eq!(obs[0].fleet_id, Some(42));
        assert_eq!(obs[0].obstacle.pos, [10.0, 20.0]);
        assert_eq!((obs[0].obstacle.length, obs[0].obstacle.width, obs[0].obstacle.level), (4.1, 1.9, 0));
        assert_eq!(obs[0].surface_y, 1.5);
        assert_eq!(obs[1].fleet_id, None, "non-local region id must not alias region-0 fleet_id");
        assert_eq!(obs[2].fleet_id, None, "displaced parked car must map to fleet_id=None");
        assert_eq!(obs[2].obstacle.pos, [12.0, 34.0]);
        assert_eq!(obs[3].fleet_id, None, "corridor vehicle must map to fleet_id=None");
        assert_eq!(obs[3].surface_y, 11.0);
    }

    #[test]
    fn scale_report_from_library_and_player_collider_fit_use_measured_mesh_bounds() {
        use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player};
        use eo_player::vehicle::{VehicleConfig, VehicleModel};
        use glam::DVec3;

        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
        }

        let paths = eo_data::DataPaths::discover().unwrap();
        let lib = Library::load_with(&paths.repo_root, None, &eo_agents::library::PeopleSource::Off).unwrap();
        let catalog = AgentsJs::load().unwrap();
        let report = scale_report_from_library(&lib, &catalog).expect("live scale report");
        let hatch_id = lib.model("compactHatch").expect("compactHatch");
        let hatch_geom = lib.vehicle_chassis_geometry(hatch_id, eo_data::groundscale::vehicles() as f32).expect("hatch geometry");
        let sim_entity = (1..256)
            .find(|&id| lib.traffic_model(&catalog, SEED_INT, id, eo_sim::output::KIND_SEDAN).is_some_and(|(_, m)| m == hatch_id))
            .expect("hatchback entity");
        let (sim_len, _sim_wid) = report
            .driving_dimensions(SEED_INT, sim_entity, eo_sim::output::KIND_SEDAN as u8)
            .expect("hatchback driving dimensions");
        assert!(sim_len < 5.0, "live ScaleReport must simulate compactHatch at measured ~4 m length, not 5.89 m (got {sim_len:.2})");

        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, eo_player::world::STEP_RADIUS_M);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        player.spawn_config = VehicleConfig { model: VehicleModel::Hatchback, ..Default::default() };
        player.spawn_vehicle(&mut world, 0.0, 6.0, 0.0);
        let mut visual = PlayerVisual::default();
        assert_eq!(fit_player_vehicles_with_lib(&lib, &mut visual, &mut player, &mut world), 1);
        assert_eq!(fit_player_vehicles_with_lib(&lib, &mut visual, &mut player, &mut world), 0, "idempotent once fitted");
        let car = &player.vehicles[0];
        let want_w = f64::from(hatch_geom.max_xyz_m[0] - hatch_geom.min_xyz_m[0]);
        let want_l = f64::from(hatch_geom.max_xyz_m[2] - hatch_geom.min_xyz_m[2]);
        assert!((car.spec.width - want_w).abs() < 1e-4, "width {} vs {want_w}", car.spec.width);
        assert!((car.spec.length - want_l).abs() < 1e-4, "length {} vs {want_l}", car.spec.length);
    }

    /// Full-city plaza regression check around the Bay Area Metro Center plaza
    /// (`[3060, -1420]`, 16:15): no simulated or separated walker stands inside a
    /// building footprint or within shoulder clearance of a bordering wall.
    #[test]
    #[ignore]
    fn plaza_walkers_clear_of_bordering_buildings() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let o = eo_street::StreetOptions::load().unwrap();
        let sc = eo_street::StreetCity::load().unwrap();
        let plan = eo_street::plan::build_plan(&sc, &o);
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let sw = Arc::new(eo_street::StreetWorld::from_plan(o, sc, plan, eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift }, eo_street::BuildingIndex::new(rings)));
        let prings = plaza_rings(&paths.repo_root, &sw);
        PEOPLE_GROUPS.store(true, std::sync::atomic::Ordering::Relaxed);
        PEOPLE_CROSSWALKS.store(true, std::sync::atomic::Ordering::Relaxed);
        PEOPLE_WINDOWS.store(true, std::sync::atomic::Ordering::Relaxed);
        PEOPLE_STAGGER.store(true, std::sync::atomic::Ordering::Relaxed);
        PEOPLE_EVENING.store(true, std::sync::atomic::Ordering::Relaxed);
        eo_agents::feed::set_personal_space(true);
        let mut walks = walk_paths(&paths, &city);
        let base_src = eo_sim::native::load(&paths).unwrap();
        let inset = base_src.dims.frontage_zone_m + 0.5 * base_src.dims.throughway_m;
        walks.extend(plaza_paths(&prings, inset));
        let sections = drawn_sections(&sw);
        let zebras = drawn_zebras(&sw);
        let src = base_src.with_frontage(frontage_edges(&city)).with_paths(walks).with_sections(sections).with_crossings(crossing_points(&paths)).with_zebras(zebras);
        let focus = [3060.0, -1420.0, 1.9198621909637936];
        let w = build_sim(&src, focus, 1, Some(16.25), Some(16.25), None, WARMUP_STEPS, &LifeContext::default());
        let r = &w.regions[0];
        let dist_to_bldg = |x: f64, z: f64| -> (bool, f64) {
            let inside = sw.buildings.contains(x, z);
            let mut best = f64::INFINITY;
            for ring in &sw.buildings.rings {
                if ring.is_empty() || (ring[0][0] - x).hypot(ring[0][1] - z) > 150.0 {
                    continue;
                }
                for k in 0..ring.len() {
                    let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
                    let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                    let l2 = (dx * dx + dz * dz).max(1e-12);
                    let t = (((x - a[0]) * dx + (z - a[1]) * dz) / l2).clamp(0.0, 1.0);
                    best = best.min((x - (a[0] + dx * t)).hypot(z - (a[1] + dz * t)));
                }
            }
            (inside, best)
        };
        let mut feed_pos: Vec<[f64; 2]> = Vec::with_capacity(r.crowd.walkers.len());
        let mut sim_in = 0usize;
        for i in 0..r.crowd.walkers.len() {
            let (x, z) = (r.crowd.x[i], r.crowd.z[i]);
            feed_pos.push([x, z]);
            if (x - 3060.0).hypot(z + 1420.0) <= 80.0 && sw.buildings.contains(x, z) {
                sim_in += 1;
            }
        }
        assert_eq!(sim_in, 0, "no simulated walker inside a building near the plaza");
        eo_agents::feed::keep_out_of_buildings(&mut feed_pos, &sw.buildings, eo_agents::feed::WALL_CLEARANCE_M);
        eo_agents::feed::keep_personal_space(&mut feed_pos);
        eo_agents::feed::separate(&mut feed_pos, &[]);
        eo_agents::feed::keep_out_of_buildings(&mut feed_pos, &sw.buildings, eo_agents::feed::WALL_CLEARANCE_M);
        eo_agents::feed::separate(&mut feed_pos, &[]);
        eo_agents::feed::keep_out_of_buildings(&mut feed_pos, &sw.buildings, eo_agents::feed::WALL_CLEARANCE_M);
        for &[x, z] in &feed_pos {
            let (inside, d) = dist_to_bldg(x, z);
            assert!(!inside, "fed walker at ({x:.2}, {z:.2}) stands inside a building");
            assert!(d >= eo_agents::feed::WALL_CLEARANCE_M - 0.01, "fed walker at ({x:.2}, {z:.2}) only {d:.3} m from a building wall");
        }
    }

    /// `inset_plaza_ring` pulls every edge inward by the setback, keeping all
    /// corners inside the original plaza, and degrades cleanly on narrow slivers.
    #[test]
    fn plaza_ring_inset_stays_inside_and_clear_of_edges() {
        // Real Bay Area Metro Center plaza rectangle (~17 x 104 m).
        let ring = vec![[3026.125, -1405.375], [3038.0, -1392.875], [3112.25, -1466.25], [3101.25, -1477.75]];
        let inset = 1.9;
        let inner = inset_plaza_ring(&ring, inset);
        assert_eq!(inner.len(), 4);
        for &p in &inner {
            assert!(eo_street::point_in_ring(p[0], p[1], &ring), "corner {p:?} left plaza");
            // Distance to every outer edge is at least inset (within rounding).
            for k in 0..ring.len() {
                let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
                let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / (dx * dx + dz * dz)).clamp(0.0, 1.0);
                let d = (p[0] - (a[0] + dx * t)).hypot(p[1] - (a[1] + dz * t));
                assert!(d >= inset - 0.05, "corner {p:?} only {d:.3} m from edge {k}");
            }
        }
        // Narrow 2 m strip falls back cleanly without inverting.
        let sliver = vec![[0.0, 0.0], [20.0, 0.0], [20.0, 2.0], [0.0, 2.0]];
        let inner_s = inset_plaza_ring(&sliver, 2.0);
        assert_eq!(inner_s.len(), 4);
        for &p in &inner_s {
            assert!(eo_street::point_in_ring(p[0], p[1], &sliver), "sliver corner {p:?} left plaza");
        }
    }

    /// (`--npc-life` in the play look) The simulation with the residents, through the
    /// feed the way the scene cards run it: the drawn street as the ground, the crowd
    /// kept apart (`separate`, personal space), the handheld props, the library with
    /// the residents' clips, children and props, the first card's focus at noon. Fed on
    /// a thread with the feed thread's stack (2 MiB, the default). It once overflowed
    /// that stack (`eo-agents-feed`): a group's members at NaN (its leader held in a
    /// chat with an unset heading) sent the footing search into unbounded recursion.
    #[test]
    fn the_feed_runs_the_play_looks_residents() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let people = eo_agents::library::PeopleSource::from_env();
        if matches!(people, eo_agents::library::PeopleSource::Off) {
            eprintln!("no Rocketbox people in this checkout; skipped");
            return;
        }
        let city = eo_data::City::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let o = eo_street::StreetOptions::load().unwrap();
        let sc = eo_street::StreetCity::load().unwrap();
        let plan = eo_street::plan::build_plan(&sc, &o);
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let sw = Arc::new(eo_street::StreetWorld::from_plan(o, sc, plan, eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift }, eo_street::BuildingIndex::new(rings)));
        let prings = plaza_rings(&paths.repo_root, &sw);
        let mut walks = walk_paths(&paths, &city);
        let base_src = eo_sim::native::load(&paths).unwrap();
        let inset = base_src.dims.frontage_zone_m + 0.5 * base_src.dims.throughway_m;
        walks.extend(plaza_paths(&prings, inset));
        let src = base_src.with_frontage(frontage_edges(&city)).with_paths(walks).with_sections(drawn_sections(&sw)).with_crossings(crossing_points(&paths)).with_zebras(drawn_zebras(&sw));
        let places = Arc::new(eo_data::places::PlaceIndex::load(&paths, &city).unwrap());
        let npc = crate::quality::NpcLifeOptions::life(true);
        let life = LifeContext { npc, places: Some(places), paths: Some(paths.clone()), beaver_door: None, supermarket_floor: None, hour: 12.0, dog_spots: None, dog_ground: None };
        // the play look's crowd (`--crowd`: groups, window stops, staggered lines, the evening's
        // footfall) and traffic by street class, set here without the process-wide statics.
        let mut cfg = region_config(1, Some(12.0), Some(12.0), npc);
        let crowd = cfg.crowd.expect("the crowd by place and hour");
        cfg.crowd = Some(eo_sim::consts::CrowdDensity { evening: true, ..crowd });
        (cfg.groups, cfg.windows, cfg.stagger) = (true, true, true);
        // the Embarcadero at Market, surveyed, on the process's plan
        let [fx, fz] = eo_data::groundscale::plan([2061.6, -1711.2]);
        let mut w = build_sim_with(&src, [fx, fz, 0.0], 1, Some(12.0), cfg, None, WARMUP_STEPS, &life);
        assert!(w.regions[0].life.as_ref().is_some_and(|l| l.citizens.iter().any(|c| c.materialized)), "residents round the focus");
        assert!(w.regions[0].crowd.walkers.iter().any(|w| w.party.is_some()), "the crowd's groups");
        // the play look's cook: the far bodies, the cars' materials and panels, the steady heads, the wider idles.
        let cook = eo_agents::library::CookOptions {
            far_body: true,
            car_materials: true,
            car_panels: true,
            steady_heads: true,
            more_idles: true,
            rich_motions: true,
            handheld_props: true,
            // fleet-v3's bodies, as when this test's fingerprints were taken (the play look now cooks fleet-v4).
            fleet_v4: false,
            realistic_gait: false,
            lounge_motions: false,
            creatures: false,
            ..Default::default() // (`--npc-hero`, `--player-dna` off)
        };
        let mut lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &people, cook).unwrap();
        eo_agents::people::add_capsule_anchors(&mut lib); // (`--people-capsules`, with `--crowd`)
        let lib = Arc::new(lib);
        assert_eq!(lib.meta.handheld_prop_models.len(), eo_agents::props::HANDHELD_PROP_COUNT);
        let mut feeder = Feeder::new(lib.clone(), Ground::Street(sw.clone()), None, SEED_INT).unwrap();
        feeder.separate = true;
        feeder.plazas = Some(Arc::new(eo_agents::feed::Plazas::new(prings.into_iter().map(|(_, r)| r).collect())));
        feeder.life.handheld_props = true;
        let fed = std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(move || {
                let (mut props, mut people) = (0, 0);
                for _ in 0..1500 {
                    w.step();
                    let mut frame = eo_sim::world::Frame::default();
                    frame.time = w.time;
                    frame.regions = w.regions.iter().map(|r| r.out.clone()).collect();
                    let mut out = vec![];
                    feeder.build(&frame, &mut out);
                    assert!(out.iter().all(|a| a.pos.iter().all(|v| v.is_finite())), "every instance placed");
                    props = props.max(out.iter().filter(|a| lib.meta.handheld_prop_models.contains(&a.model)).count());
                    people = people.max(out.iter().filter(|a| lib.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON)).count());
                }
                (props, people)
            })
            .unwrap()
            .join()
            .expect("the feed ran 1500 frames on the feed thread's stack");
        eprintln!("feed: at most {} people and {} handheld props a frame", fed.1, fed.0);
        assert!(fed.1 > 0);
    }

    /// With `--npc-life` and `--npc-interact` off, the play look's population runs
    /// and is drawn exactly as on origin/main 17d39008: the scene cards' first focus
    /// at noon, the source eo-app builds with `--crowd` (fronts, walks, plazas,
    /// drawn sections, crossings, zebras), the crowd with its groups, window stops,
    /// staggered lines and evening footfall, the traffic by street class, 600
    /// warm-up steps, then 900 steps fed through the feed (the drawn street as the
    /// ground, the bodies kept apart) with the play look's cooked library. Every 150
    /// steps the simulation's records and the feed's instances are hashed; the
    /// expected fingerprints come from clean main `cf1c3826`, which includes
    /// the intersection, lane and trapped-walker corrections in `d59a616d`.
    /// The traffic corrections are off here too, as with `--no-osm-way-tags`,
    /// `--no-traffic-lane-openings` and `--no-traffic-recycle-spread`: they are
    /// passed to the loaders and the region rather than set process-wide, so the
    /// other tests in this binary keep the defaults.
    #[test]
    fn the_play_looks_population_runs_and_draws_as_on_main_with_the_switches_off() {
        use std::hash::{Hash, Hasher};
        let paths = eo_data::DataPaths::discover().unwrap();
        let people = eo_agents::library::PeopleSource::from_env();
        if matches!(people, eo_agents::library::PeopleSource::Off) {
            eprintln!("no Rocketbox people in this checkout; skipped");
            return;
        }
        let city = eo_data::City::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let o = eo_street::StreetOptions::load().unwrap();
        let sc = eo_street::StreetCity::load_with(None).unwrap();
        let plan = eo_street::plan::build_plan(&sc, &o);
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let sw = Arc::new(eo_street::StreetWorld::from_plan(o, sc, plan, eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift }, eo_street::BuildingIndex::new(rings)));
        let prings = plaza_rings(&paths.repo_root, &sw);
        let mut walks = walk_paths(&paths, &city);
        let base_src = eo_sim::native::load_with(&paths, None).unwrap().with_lane_openings(false);
        let inset = base_src.dims.frontage_zone_m + 0.5 * base_src.dims.throughway_m;
        walks.extend(plaza_paths(&prings, inset));
        let src = base_src.with_frontage(frontage_edges(&city)).with_paths(walks).with_sections(drawn_sections(&sw)).with_crossings(crossing_points(&paths)).with_zebras(drawn_zebras(&sw));
        // the region as `build_sim` makes it for the play look (`region_config` with `--crowd` and `--car-density`).
        // the Embarcadero at Market, surveyed, on the process's plan
        let [fx, fz] = eo_data::groundscale::plan([2061.6, -1711.2]);
        let focus = [fx, fz, 0.0];
        let mut net = src.new_network();
        net.add(src.build(&src.resident_tiles(focus[0], focus[1], SIM_RADIUS_M)));
        let mut w = SimWorld::new(net);
        let mut cfg = RegionConfig::game_default(SEED_INT);
        cfg.vehicle_pool = eo_sim::consts::DENSE_VEHICLE_POOL;
        cfg.traffic = Some(eo_sim::region::TrafficDensity::standard(12.0));
        cfg.hour = 12.0;
        cfg.recycle_spread = false;
        cfg.crowd = Some(eo_sim::consts::CrowdDensity { evening: true, ..eo_sim::consts::CrowdDensity::standard(1.0) });
        (cfg.groups, cfg.windows, cfg.stagger) = (true, true, true);
        w.regions.push(Region::new(&w.net, 0, cfg, Focus { x: focus[0], z: focus[1], yaw: focus[2] }));
        for _ in 0..WARMUP_STEPS {
            w.step();
        }
        // the play look's cook: the far bodies, the cars' materials and panels, the steady heads, the wider idles.
        let cook = eo_agents::library::CookOptions { far_body: true, car_materials: true, car_panels: true, steady_heads: true, more_idles: true, ..Default::default() };
        let lib = Arc::new(Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &people, cook).unwrap());
        let mut feeder = Feeder::new(lib, Ground::Street(sw.clone()), None, SEED_INT).unwrap();
        feeder.separate = true;
        feeder.plazas = Some(Arc::new(eo_agents::feed::Plazas::new(prings.into_iter().map(|(_, r)| r).collect())));
        let mut got = vec![];
        for s in 1..=900 {
            w.step();
            let mut frame = eo_sim::world::Frame::default();
            frame.time = w.time;
            frame.regions = w.regions.iter().map(|r| r.out.clone()).collect();
            let mut out = vec![];
            feeder.build(&frame, &mut out);
            if s % 150 == 0 {
                let mut hs = std::collections::hash_map::DefaultHasher::new();
                for r in &frame.regions {
                    for a in r.vehicles.iter().chain(&r.walkers) {
                        a.pos.map(f32::to_bits).hash(&mut hs);
                        (a.heading.to_bits(), a.speed.to_bits(), a.anim.to_bits(), a.kind, a.flags, a.id).hash(&mut hs);
                    }
                }
                let mut hf = std::collections::hash_map::DefaultHasher::new();
                for a in &out {
                    a.pos.map(f32::to_bits).hash(&mut hf);
                    a.rot.map(f32::to_bits).hash(&mut hf);
                    (a.model, a.color, a.flags, a.anim.to_bits(), a.steer.to_bits(), a.speed.to_bits(), a.scale.to_bits(), a.clip_phase.to_bits(), a.clip).hash(&mut hf);
                }
                eprintln!("FP play-look step {s}: sim {:#018x} ({} vehicles, {} walkers), feed {:#018x} ({} instances)", hs.finish(), frame.regions[0].vehicles.len(), frame.regions[0].walkers.len(), hf.finish(), out.len());
                got.push((s, hs.finish(), hf.finish()));
            }
        }
        let want: [(usize, u64, u64); 6] = [
            (150, 0x295f0cf9c4538901, 0xefbb85602ca17a13),
            (300, 0x863701cb140d6422, 0x681e7c85a2cf0bfe),
            (450, 0x813ad9c0adbb12a5, 0x54a7b490c08a4de0),
            (600, 0x3e99aeee56f5a82f, 0x6d5a5d34cced8838),
            (750, 0xfd7db3d1bb766d68, 0x704f4f295e9b8ee4),
            (900, 0x607656628eea44cf, 0x0ff6c5c7cd44cf19),
        ];
        assert_eq!(got, want, "with the switches off the play look's population runs and draws as on main");
    }

    #[test]
    fn player_visual_lounge_cycle_and_camera_drop_ease() {
        use eo_net::presence::Emote;
        let mut vis = PlayerVisual::default();
        assert_eq!(vis.emote, Emote::None);
        assert_eq!(vis.camera_drop_m(), 0.0);

        assert_eq!(vis.cycle_lounge(), Emote::LieBack);
        for _ in 0..60 {
            vis.step_lounge_blend(1.0 / 30.0);
        }
        assert!((vis.camera_drop_m() - 0.72).abs() < 0.01, "expected ~0.72 m drop on LieBack, got {}", vis.camera_drop_m());

        assert_eq!(vis.cycle_lounge(), Emote::LieSide);
        assert_eq!(vis.cycle_lounge(), Emote::LieStomach);
        assert_eq!(vis.cycle_lounge(), Emote::SitLounge);
        assert!((vis.camera_drop_m() - 0.44).abs() < 0.01, "expected ~0.44 m drop on SitLounge, got {}", vis.camera_drop_m());

        assert_eq!(vis.cycle_lounge(), Emote::None);
        for _ in 0..120 {
            vis.step_lounge_blend(1.0 / 30.0);
        }
        assert!(vis.camera_drop_m() < 1e-3, "expected camera drop to ease back to 0, got {}", vis.camera_drop_m());
    }
}
