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
mod takeover;
mod paint;
pub(crate) mod car_parts;
pub(crate) mod launch;
mod garage;
pub(crate) mod live_paint;
pub(crate) mod bus_livery;
mod dents;
mod card_feed;
pub(crate) mod parked;
mod struck;
mod placed;
pub(crate) mod one_car;
mod vehicle_ground_evidence;
pub(crate) mod headlamps;

use crate::{Args, World};
use anyhow::Result;
use eo_agents::{GpuAgent, PortraitHair};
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
pub(crate) const WARMUP_STEPS: usize = 600;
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

/// `--people-loose` (with `--crowd`): loose groups and walkers (eo-sim
/// `RegionConfig::loose`).
pub static PEOPLE_LOOSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// (`--busy-streets`) More people on shop streets in their hours and at the
/// sights, and a queue on a crooked block. (`--street-life` is the litter and
/// posters switch, quality.rs.)
pub static BUSY_STREETS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The street-life look switches that every mode's parser takes the same way:
/// `--people-loose` and `--car-street-mix` (eo-agents car_mix.rs), both off by
/// (`--wheel-travel`, off by default) the driven cars' wheels move on their springs.
static WHEEL_TRAVEL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How far each of `v`'s wheels stands over its resting place: the spring's
/// resting length under the body is the design gap, so a shorter one is a wheel
/// pressed up into its arch and a longer one a wheel hanging.
fn wheel_travel(v: &eo_player::vehicle::Vehicle) -> u32 {
    let mut travel = [0f32; 4];
    for w in v.controller.wheels() {
        let at = w.chassis_connection_point_cs;
        let corner = if at.z > 0.0 { 0 } else { 2 } + if at.x > 0.0 { 0 } else { 1 };
        travel[corner] = v.spec.design_gap() as f32 - w.raycast_info().suspension_length;
    }
    eo_agents::feed::pack_wheel_travel(travel)
}

/// The car effects' quads for this frame, seen from `cam` and lit by the
/// drawn sun and sky (eo-player car_fx.rs, eo-render car_fx.rs). A replay calls
/// `CarFx::frame` for its car and then this.
pub fn draw_car_fx(fx: &eo_player::car_fx::CarFx, ctx: &GpuContext, renderer: &Renderer, cam: &eo_render::camera::Camera) {
    let frame = renderer.look.frame();
    let v = |c: [f64; 3]| glam::Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32);
    let light = eo_player::car_fx::Light { key_dir: v(frame.key_dir), key: v(frame.key), sky: v(frame.hemi_sky) };
    let mut vertices = Vec::new();
    fx.vertices(cam.eye.as_dvec3(), light, cam.eye.as_dvec3(), &mut vertices);
    renderer.look.sky.car_fx.set(&ctx.device, cam.view_proj_rel(), &vertices);
}

/// Metres between the points of a clip's path that walkers go round.
const CAMERA_POINT_SPACING_M: f32 = 0.8;

/// (`--bridge-flow`; off as before) the Golden Gate Bridge carries its counted
/// traffic where structures connect its deck into the local streets (there the
/// road layer keeps only its walkers, and the local pool's few cars drive it).
static BRIDGE_FLOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The choices made by the mode parser, before a street or a car is loaded.
pub(crate) fn street_options() -> [(&'static str, bool); 6] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        ("bridge-flow", BRIDGE_FLOW.load(Relaxed)),
        ("busy-streets", BUSY_STREETS.load(Relaxed)),
        ("people-loose", PEOPLE_LOOSE.load(Relaxed)),
        ("wheel-travel", WHEEL_TRAVEL.load(Relaxed)),
        ("camera-stops-cars", eo_sim::region::CAMERA_STOPS_CARS.load(Relaxed)),
        ("car-street-mix", eo_agents::car_mix::street_mix()),
    ]
}

/// default in every tier and the play look. Sets what it reads.
pub fn life_switch(arg: &str) -> bool {
    match arg {
        "--people-loose" | "--no-people-loose" => PEOPLE_LOOSE.store(arg == "--people-loose", std::sync::atomic::Ordering::Relaxed),
        "--busy-streets" | "--no-busy-streets" => BUSY_STREETS.store(arg == "--busy-streets", std::sync::atomic::Ordering::Relaxed),
        "--car-street-mix" | "--no-car-street-mix" => eo_agents::car_mix::set_street_mix(arg == "--car-street-mix"),
        "--wheel-travel" | "--no-wheel-travel" => WHEEL_TRAVEL.store(arg == "--wheel-travel", std::sync::atomic::Ordering::Relaxed),
        "--bridge-flow" | "--no-bridge-flow" => BRIDGE_FLOW.store(arg == "--bridge-flow", std::sync::atomic::Ordering::Relaxed),
        "--people-city-light" | "--no-people-city-light" => {} // read by eo-render agents.rs
        "--hair-break" | "--no-hair-break" => {} // read by eo-render agents.rs
        "--platform-riders" | "--no-platform-riders" => {} // read by trains.rs `platform_riders`
        "--camera-stops-cars" | "--no-camera-stops-cars" => eo_sim::region::CAMERA_STOPS_CARS.store(arg == "--camera-stops-cars", std::sync::atomic::Ordering::Relaxed),
        _ => return eo_player::car_fx::switch(arg),
    }
    true
}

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
        .map(|r| eo_sim::native::PathWay::standard(r.id.clone(), r.highway.clone(), r.points64.clone()))
        .collect()
}

/// (`--busy-streets`) The two stairways beside Lombard Street's crooked block
/// as walks, on the lines eo-landmarks `russian_hill_detail` draws them (8.45 m
/// either side of the block's chord, 11.5 m in from the top, 15.5 m short of
/// the bottom); the street map has no footway there.
fn lombard_stair_walks() -> Vec<eo_sim::native::PathWay> {
    let k = eo_data::groundscale::scale();
    let (a, c) = ([-20.3 * k, -2653.2 * k], [124.3 * k, -2677.9 * k]);
    let len = (c[0] - a[0]).hypot(c[1] - a[1]);
    let t = [(c[0] - a[0]) / len, (c[1] - a[1]) / len];
    let n = [-t[1], t[0]];
    [(-1.0, "lombard-stair-a"), (1.0, "lombard-stair-b")]
        .into_iter()
        .map(|(side, id)| {
            let points = (0..=12)
                .map(|i| {
                    let s = 11.5 + (len - 27.0) * f64::from(i) / 12.0;
                    [a[0] + t[0] * s + n[0] * side * 8.45 * k, a[1] + t[1] * s + n[1] * side * 8.45 * k]
                })
                .collect();
            eo_sim::native::PathWay::standard(id.into(), "footway".into(), points)
        })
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
    S: AsRef<std::ffi::OsStr>,
{
    eo_server::TrafficOptions::from_args(args).street_plan.or(default).unwrap_or(false)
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
        && eo_server::TrafficOptions::process().model_footprints
        && std::env::var_os("EO_TRAFFIC_MODEL_FOOTPRINTS").is_none_or(|p| p.is_empty())
}

/// The road network the traffic drives, read as the simulation reads it: the drawn street's
/// lanes, laws and signals, the structures' levels.
pub(crate) fn street_traffic_source(paths: &eo_data::DataPaths, street: Option<&Arc<eo_street::StreetWorld>>, structures: Option<&Arc<eo_structures::StructureWorld>>, levels: std::collections::HashMap<String, i8>) -> Result<eo_sim::native::NativeSource> {
    let mut source = eo_server::configure_traffic_previews(eo_sim::native::load(paths)?.with_levels(levels))?;
    let streetscape_on = street.is_some_and(|sw| sw.o.streetscape);
    if let Some(sw) = street {
        if sw.switchbacks_active() {
            source.remap_road_points(|r| sw.smooth_switchback_road_points(&r.points, &r.highway));
        }
    }
    if let Some(sw) = street.filter(|_| traffic_street_plan_on() || streetscape_on) {
        source = source.with_traffic_plan(sw.traffic_plan()).with_passing(traffic_passing_on());
        if sw.o.streetscape && sw.o.streetscape_traffic_laws {
            let sw_c = sw.clone();
            source = source.with_contract_provider(Arc::new(move |(tx, tz)| {
                // Each 256 m eo-sim tile covers 2x2 of eo-street's 128 m tiles, merged without loss.
                let mut merged: Option<eo_sim::contract::StreetContract> = None;
                for dz in 0..=1 {
                    for dx in 0..=1 {
                        let Some(json) = sw_c.streetscape_contract_json((tx * 2 + dx, tz * 2 + dz)) else { continue };
                        let Ok(c) = serde_json::from_str::<eo_sim::contract::StreetContract>(&json) else { continue };
                        match &mut merged {
                            Some(dst) => dst.merge_from(c),
                            None => merged = Some(c),
                        }
                    }
                }
                merged
            }));
        }
        if let Some(decks) = structures {
            source = source.with_deck_surfaces(decks.traffic_surfaces());
        }
    }
    Ok(source)
}

pub fn traffic_passing_on() -> bool {
    eo_server::TrafficOptions::process().passing
}

/// `--no-traffic-recycle-spread`: the car recycler's JS placement rule
/// (eo-sim `RegionConfig::recycle_spread`), which sent every recycled car
/// down the lane nearest the player, away from them.
pub fn traffic_recycle_spread_on() -> bool {
    eo_server::TrafficOptions::process().recycle_spread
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

/// Minimum distance (m) from a capture camera eye (`--shots`, no player body
/// present) within which random simulated pedestrians (never placed `extras`
/// subjects or vehicles) are kept clear of the lens so a foreground back never
/// fills the frame or hijacks autofocus DoF.
pub const SHOT_LENS_PERSON_CLEAR_M: f32 = 5.8;

/// (`--train-boarding`) Whoever stands within a step of the player aboard moves
/// aside to the edge of that step.
fn riders_give_way(lib: &Library, at: glam::Vec3, agents: &mut [GpuAgent]) {
    const ROOM_M: f32 = 0.55;
    for a in agents {
        if a.flags & eo_agents::AGENT_PLAYER != 0 || lib.models.get(a.model as usize).is_none_or(|m| m.class != eo_agents::CLASS_PERSON) {
            continue;
        }
        let (dx, dz) = (a.pos[0] - at.x, a.pos[2] - at.z);
        let d = dx.hypot(dz);
        if d < ROOM_M && (a.pos[1] - at.y).abs() < 1.0 {
            let (ux, uz) = if d > 1e-3 { (dx / d, dz / d) } else { (1.0, 0.0) };
            (a.pos[0], a.pos[2]) = (at.x + ux * ROOM_M, at.z + uz * ROOM_M);
        }
    }
}

fn should_clear_lens_agent(
    a: &GpuAgent,
    focus: [f64; 3],
    lib: Option<&Library>,
    clear_m: f32,
) -> bool {
    let Some(l) = lib else { return false };
    let is_person = l.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_PERSON);
    let is_prop = !is_person && l.meta.handheld_prop_models.contains(&a.model);
    if !is_person && !is_prop {
        return false;
    }
    let r = if is_person { clear_m } else { clear_m + 0.65 };
    (a.pos[0] - focus[0] as f32).hypot(a.pos[2] - focus[1] as f32) < r
}

/// Behind a driver, what the mirrors' rays reach (rt_mirror.rs: 45 m). A car there is seen: with
/// its lamps taken it stood black in the mirror, with no light on the road and no red tail lamps.
fn seen_in_mirrors(fwd_d: f64, lat: f64) -> bool {
    (-45.0..-3.0).contains(&fwd_d) && lat <= 16.0
}

/// (`--corridor-plaza-arch`, dusk/night) Suppress automotive headlamp emission (`FLAG_PARKED`) on
/// bicycles and on strictly off-frustum behind-camera / far-side-street vehicles whose 45 m
/// headlamp spheres do not enter the visible forward view cone. This prevents dozens of unseen
/// side-street cars from saturating the 32-light per-cluster cap and evicting Tier-1 civic plaza
/// night pools (`harry_bridges_plaza_night_pools`) into blocky cluster-cell dark cutoffs, while
/// keeping every visible vehicle and nearby forward-shining behind-camera vehicle 100% lit.
/// (`--interior-light`) How near a bus is a room with its lamps, and how many at once.
const BUS_LIT_M: f64 = 45.0;
const BUSES_LIT: usize = 4;

/// The nearest buses' rooms and lamps, each where the bus is drawn (the rail cars' way,
/// trains.rs `publish_cars`).
fn publish_buses(lib: &Library, agents: &[GpuAgent], [x, z]: [f64; 2], hour: f64) {
    let buses: Vec<u32> = lib.meta.vehicle_models.iter().filter(|(name, _)| name.starts_with("cityBus")).map(|(_, &m)| m).collect();
    let far = |a: &GpuAgent| (f64::from(a.pos[0]) - x).hypot(f64::from(a.pos[2]) - z);
    let mut near: Vec<&GpuAgent> = agents.iter().filter(|a| buses.contains(&a.model) && far(a) < BUS_LIT_M).collect();
    near.sort_by(|a, b| far(a).total_cmp(&far(b)));
    let (mut rooms, mut lamps) = (vec![], vec![]);
    for bus in near.into_iter().take(BUSES_LIT) {
        let Some((min, max)) = lib.vehicle_chassis_bounds(bus.model) else { continue };
        let [min, max] = [min, max].map(|v| (v * bus.scale).as_dvec3().to_array());
        let (at, rot) = (glam::DVec3::from(bus.pos.map(f64::from)), glam::Quat::from_array(bus.rot));
        let world = |p: [f64; 3]| (at + (rot * glam::DVec3::from(p).as_vec3()).as_dvec3()).to_array();
        rooms.extend(eo_render::room_base::bus_rooms(min, max, world));
        // a parked bus is dark; `lights_out` puts out every saloon
        if bus.flags & eo_render::agents::FLAG_PARKED == 0 && !eo_render::true_sources::lights_out() {
            lamps.extend(eo_render::room_base::bus_lamps(min, max, hour, world));
        }
    }
    eo_render::room_base::set_moving("buses", rooms);
    eo_render::room_base::set_moving_lamps("buses", lamps);
}

fn suppress_offscreen_vehicle_headlights(agents: &mut [GpuAgent], focus: [f64; 3], lib: Option<&Library>, mirrors: bool) {
    let Some(l) = lib else { return };
    let (cam_fx, cam_fz) = focus[2].sin_cos();
    let bike_model = l.meta.bicycle.as_ref().map(|b| b.index);
    for a in agents.iter_mut() {
        if (a.flags & eo_render::agents::FLAG_PARKED) != 0 {
            continue;
        }
        if !l.models.get(a.model as usize).is_some_and(|m| m.class == eo_agents::CLASS_VEHICLE) {
            continue;
        }
        if bike_model == Some(a.model) {
            a.flags |= eo_render::agents::FLAG_PARKED;
            continue;
        }
        let dx = a.pos[0] as f64 - focus[0];
        let dz = a.pos[2] as f64 - focus[1];
        let fwd_d = dx * cam_fx + dz * cam_fz;
        let lat = (dx * cam_fz - dz * cam_fx).abs();
        let in_front_cone = fwd_d >= -3.0 && lat <= fwd_d.max(0.0) * 0.85 + 10.0;
        if in_front_cone || (mirrors && seen_in_mirrors(fwd_d, lat)) {
            continue;
        }
        let car_fwd3 = glam::Quat::from_array(a.rot) * glam::Vec3::Z;
        let h_len = (car_fwd3.x as f64).hypot(car_fwd3.z as f64);
        let (car_fx, car_fz) = if h_len > 1e-4 {
            (car_fwd3.x as f64 / h_len, car_fwd3.z as f64 / h_len)
        } else {
            (0.0, 1.0)
        };
        if fwd_d < -3.0 {
            // Keep headlights only for vehicles immediately behind the camera shining forward
            // past the viewer into the visible corridor.
            let align = car_fx * cam_fx + car_fz * cam_fz;
            if fwd_d >= -12.0 && lat <= 12.0 && align >= 0.45 {
                continue;
            }
            a.flags |= eo_render::agents::FLAG_PARKED;
            continue;
        }
        // Vehicle is ahead (`fwd_d >= -3.0`) but outside the side view frustum: keep headlights
        // only if its forward beam midpoint (22.5 m ahead) sweeps into the visible cone.
        let bx = dx + car_fx * 22.5;
        let bz = dz + car_fz * 22.5;
        let beam_fwd = bx * cam_fx + bz * cam_fz;
        let beam_lat = (bx * cam_fz - bz * cam_fx).abs();
        if beam_fwd > 2.0 && beam_lat <= beam_fwd * 0.85 + 10.0 {
            continue;
        }
        a.flags |= eo_render::agents::FLAG_PARKED;
    }
}

/// `--crowd`: the landmarks' walkable paving (`Structure::footway`: the
/// quay's apron along the seawall, the pier decks, the plazas' paving, plus
/// flush recessed glass-block sidewalk strips like the Ribbon of Light and
/// the Ferry Building 1F Great Nave polished concrete floor) as triangles
/// for the feed's `Decks`.
pub fn footway_decks(structures: &[eo_landmarks::set::Structure]) -> Vec<[[f32; 3]; 3]> {
    let mut out = vec![];
    for s in structures.iter().filter(|s| {
        s.footway
            || s.name.contains("ribbon-glass")
            || s.name == "ferry-interior:floor-concrete"
            || s.name == "ferry-interior:floor-marble"
    }) {
        let p = &s.mesh.positions;
        // `ferry-interior:floor-marble` shares its bucket with 1F Carrara marble stall
        // countertops (`+0.98 m`) and the 2F marble mosaic deck (`+5.20 m`); keep only the
        // elevated 2F floor plane (`>= max_y - 0.50 m`) so 1F countertops never enter `Decks`.
        let min_y = if s.name == "ferry-interior:floor-marble" {
            let max_y = p.chunks_exact(3).map(|v| v[1]).fold(f32::NEG_INFINITY, f32::max);
            Some(max_y - 0.50)
        } else {
            None
        };
        let v = |i: u32| -> Option<[f32; 3]> { let k = 3 * i as usize; p.get(k..k + 3).map(|x| [x[0], x[1], x[2]]) };
        for t in s.mesh.indices.chunks_exact(3) {
            if let (Some(a), Some(b), Some(c)) = (v(t[0]), v(t[1]), v(t[2])) {
                if let Some(lo) = min_y
                    && (a[1] < lo || b[1] < lo || c[1] < lo)
                {
                    continue;
                }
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
/// visit the optional plaza and pier routes. When `--gas-station` is active,
/// the clipped lot's concrete forecourt slab is included so walkers near the
/// aprons never sink onto the cut terrain underneath.
pub(crate) fn walker_decks(world: &World, crowd: bool) -> Option<Arc<eo_agents::feed::Decks>> {
    let mut floors = if crowd { world.footway_decks.as_ref().clone() } else { Vec::new() };
    for promenade in &world.promenades {
        floors.extend_from_slice(&promenade.walk);
    }
    if let Some(gs) = &world.gas_station {
        floors.extend(
            gs.collision
                .walk
                .iter()
                .map(|tri| tri.map(|p| p.map(|v| v as f32))),
        );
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
        let terminal_shop = eo_landmarks::features::corridor_plaza_arch()
            && matches!(b.tags.building.as_str(), "terminal" | "train_station" | "transportation");
        let shops = !night && ((!am.is_empty() && !NOT_SHOPS.contains(&am)) || SHOP_BUILDINGS.contains(&b.tags.building.as_str()) || terminal_shop);
        for i in 0..n {
            let (p, q) = (b.ring[i], b.ring[(i + 1) % n]);
            out.push(eo_sim::native::FrontEdge { a: [p[0] as f64, p[1] as f64], b: [q[0] as f64, q[1] as f64], storeys, shops, night });
        }
    }
    out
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
    /// `--npc-hero` enables near-field poses and surface detail.
    pub npc: crate::quality::NpcLifeOptions,
    /// `--pigeons` (off as before): rock-pigeon flocks where rock pigeons live (eo-sim `fauna`).
    pub pigeons: bool,
    /// `--crows` (off as before): American crow family groups strictly in SF park/meadow/woodland-edge
    /// habitat beside tall trees, with tree-crown homes/roosts and patrol flights (eo-sim `fauna`).
    pub crows: bool,
    /// (`--npc-hero` on `--quality hyper`) 64 people posed live, not 24, and 2048 px head maps.
    pub hero_hyper: bool,
}

impl Default for AgentOpts {
    fn default() -> Self {
        Self { on: true, occupants: false, density: 1, car_detail: 0, crowd: false, npc: crate::quality::NpcLifeOptions::OFF, pigeons: false, crows: false, hero_hyper: false }
    }
}


#[derive(Clone, Copy)]
pub(crate) enum AgentView<'a> {
    City(Option<&'a eo_render::camera::Camera>),
    /// SF keeps simulating while the displayed camera belongs to another tangent frame.
    Parked,
}

enum RiderFrame {
    Warmup,
    Draw(f64),
}

/// A capture seeds the crowd before its first draw. A parked city must
/// never bind a new portrait, even if the last eye was near the player.
fn portrait_camera(view: AgentView<'_>, drawn: Option<(glam::Mat4, Vec3, Vec3, f32)>, focus: [f64; 3]) -> Option<(glam::Mat4, Vec3)> {
    match view {
        AgentView::Parked => return None,
        AgentView::City(Some(cam)) => return Some((cam.view_proj(), cam.eye)),
        AgentView::City(None) => {}
    }
    drawn.filter(|(_, e, _, _)| (f64::from(e.x) - focus[0]).hypot(f64::from(e.z) - focus[1]) < 40.0)
        .map(|(vp, eye, ..)| (vp, eye))
}

fn hero_feed_context(renderer: &Renderer, focus: [f64; 3], last_hour: f64, player: Option<eo_agents::feed::PlayerHeroInput>, collection: bool, live_pose_limit: Option<usize>, view: AgentView<'_>) -> eo_agents::feed::FeedContext {
    let w = renderer.look.sky.weather();
    let camera = portrait_camera(view, renderer.look.current_camera(), focus);
    let eye = camera.map(|(_, eye)| eye);
    // the focus's ground height is found by the feed's thread (`cam_on_ground`).
    let cam_pos = eye.map_or([focus[0] as f32, 0.0, focus[1] as f32], |e| e.to_array());
    let sun = if (6.5..19.0).contains(&last_hour) { (w.profile.brightness as f32).clamp(0.2, 1.0) } else { 0.05 };
    eo_agents::feed::FeedContext {
        cam_pos,
        cam_planes: camera.filter(|_| collection || live_pose_limit.is_some()).map(|(vp, ..)| eo_render::camera::frustum_planes(vp)),
        live_pose_limit,
        local_cast: None,
        placed: None,
        ev100: 4.0 + 9.5 * sun,
        cold_fog: (w.profile.marine / eo_sky::weather::MARINE_FOG_SIGMA).clamp(0.0, 1.0) as f32,
        rain_wetness: w.wetness.clamp(0.0, 1.0) as f32,
        wind_world: [w.wind[0] as f32, 0.0, w.wind[1] as f32],
        player,
        cam_on_ground: eye.is_none(),
        struck: Vec::new(),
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

/// Minimum horizontal clearance outside every open subway stairwell footprint (`opening_rings`)
/// enforced for exterior street pedestrians so zero street NPCs float over stairwell pits or clip
/// through perimeter granite copings & bronze railings (`--subway`).
const SUBWAY_WELL_CLEARANCE_M: f64 = 0.65;
/// Wider pre-feed deflection buffer so `Feeder::separate()` and `footway_beside()` leave walkers
/// cleanly outside `SUBWAY_WELL_CLEARANCE_M` with matching grounded feet, handheld props, and heroes.
const SUBWAY_WELL_PRE_MARGIN_M: f64 = eo_sim::navigation::WELL_APPROACH_CLEARANCE;

/// Precomputed convex stairwell exclusion footprint from `eo_landmarks::subway_deck::all_opening_rings()`.
#[derive(Clone, Debug)]
struct SubwayOpeningZone {
    ring: Vec<[f64; 2]>,
    min: [f64; 2],
    max: [f64; 2],
    /// `(a, b, outward_unit_normal)` for each polygon edge.
    edges: Vec<([f64; 2], [f64; 2], [f64; 2])>,
}

impl SubwayOpeningZone {
    fn from_ring(ring: Vec<[f64; 2]>) -> Option<Self> {
        let n = ring.len();
        if n < 3 {
            return None;
        }
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        let mut cx = 0.0;
        let mut cz = 0.0;
        for &p in &ring {
            min[0] = min[0].min(p[0]);
            min[1] = min[1].min(p[1]);
            max[0] = max[0].max(p[0]);
            max[1] = max[1].max(p[1]);
            cx += p[0];
            cz += p[1];
        }
        cx /= n as f64;
        cz /= n as f64;
        let mut edges = Vec::with_capacity(n);
        for i in 0..n {
            let a = ring[i];
            let b = ring[(i + 1) % n];
            let (ex, ez) = (b[0] - a[0], b[1] - a[1]);
            let len = ex.hypot(ez);
            if len < 1e-6 {
                continue;
            }
            let mx = 0.5 * (a[0] + b[0]);
            let mz = 0.5 * (a[1] + b[1]);
            let mut nx = ez / len;
            let mut nz = -ex / len;
            if nx * (mx - cx) + nz * (mz - cz) < 0.0 {
                nx = -nx;
                nz = -nz;
            }
            edges.push((a, b, [nx, nz]));
        }
        (!edges.is_empty()).then_some(Self { ring, min, max, edges })
    }

    #[inline]
    fn near_aabb(&self, x: f64, z: f64, margin: f64) -> bool {
        x >= self.min[0] - margin && x <= self.max[0] + margin && z >= self.min[1] - margin && z <= self.max[1] + margin
    }

    fn contains_with_margin(&self, x: f64, z: f64, margin: f64) -> bool {
        if !self.near_aabb(x, z, margin) {
            return false;
        }
        if eo_street::point_in_ring(x, z, &self.ring) {
            return true;
        }
        let m2 = margin * margin;
        self.edges.iter().any(|&(a, b, _)| {
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l2 = (dx * dx + dz * dz).max(1e-12);
            let t = (((x - a[0]) * dx + (z - a[1]) * dz) / l2).clamp(0.0, 1.0);
            let (px, pz) = (a[0] + dx * t, a[1] + dz * t);
            (x - px) * (x - px) + (z - pz) * (z - pz) < m2
        })
    }

    /// Smoothly deflect `(x, z)` out to the nearest clear sidewalk point `margin` m outside
    /// this stairwell opening & perimeter railing. Returns `None` if already clear.
    fn deflect_point(&self, x: f64, z: f64, margin: f64, blocked: &dyn Fn(f64, f64) -> bool) -> Option<[f64; 2]> {
        if !self.near_aabb(x, z, margin) {
            return None;
        }
        let inside = eo_street::point_in_ring(x, z, &self.ring);
        let mut edge_hits: Vec<(f64, [f64; 2], [f64; 2])> = Vec::with_capacity(self.edges.len());
        for &(a, b, n_out) in &self.edges {
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let l2 = (dx * dx + dz * dz).max(1e-12);
            let t = (((x - a[0]) * dx + (z - a[1]) * dz) / l2).clamp(0.0, 1.0);
            let q = [a[0] + dx * t, a[1] + dz * t];
            let d = (x - q[0]).hypot(z - q[1]);
            edge_hits.push((d, q, n_out));
        }
        edge_hits.sort_by(|u, v| u.0.total_cmp(&v.0));
        let nearest = edge_hits.first().copied()?;
        if !inside && nearest.0 >= margin {
            return None;
        }
        let target = margin + 0.03;
        // Outside the polygon but inside the margin band: push radially away from the nearest
        // boundary point so walkers glide smoothly around the semicircular far end and corners.
        if !inside && nearest.0 > 1e-6 {
            let (q, d) = (nearest.1, nearest.0);
            let dir = [(x - q[0]) / d, (z - q[1]) / d];
            let cand = [q[0] + dir[0] * target, q[1] + dir[1] * target];
            if !blocked(cand[0], cand[1]) && !self.contains_with_margin(cand[0], cand[1], margin) {
                return Some(cand);
            }
        }
        // Inside the stairwell pit (or radial push hit a building wall): project across the nearest
        // unblocked edge along its outward normal.
        let mut fallback: Option<[f64; 2]> = None;
        for &(_, q, n_out) in &edge_hits {
            let cand = [q[0] + n_out[0] * target, q[1] + n_out[1] * target];
            if self.contains_with_margin(cand[0], cand[1], margin - 1e-3) {
                continue;
            }
            if !blocked(cand[0], cand[1]) {
                return Some(cand);
            }
            if fallback.is_none() {
                fallback = Some(cand);
            }
        }
        fallback.or_else(|| {
            let (_, q, n_out) = nearest;
            Some([q[0] + n_out[0] * target, q[1] + n_out[1] * target])
        })
    }
}

/// Minimum horizontal clearance outside civic plaza & arcade architectural obstacles
/// (beacon plinths, bollards, guide rails, pylons, benches, arcade piers, café patios).
const CORRIDOR_OBSTACLE_CLEARANCE_M: f64 = 0.38;
/// Wider pre-feed deflection buffer so `Feeder::separate()` keeps walkers cleanly outside
/// `CORRIDOR_OBSTACLE_CLEARANCE_M`.
const CORRIDOR_OBSTACLE_PRE_MARGIN_M: f64 = 0.50;
/// Path pruning clearance for auto-generated `plaza_paths` chords around plaza furniture.
const PLAZA_PATH_OBSTACLE_CLEARANCE_M: f64 = 0.90;

struct FerryFrameGeom {
    nw: [f64; 2],
    u: [f64; 2],
    n: [f64; 2],
    s: f64,
    ferry_arch: bool,
    length_s: f64,
    depth_s: f64,
    pu0_s: f64,
    pu1_s: f64,
    pd_s: f64,
    pav_pitch_s: f64,
    wall_t_s: f64,
    gallery_s: f64,
    arch_w_s: f64,
    north_bays_s: Vec<f64>,
    south_bays_s: Vec<f64>,
    bay_bays_s: Vec<f64>,
}

impl FerryFrameGeom {
    fn compute() -> Self {
        let sp = eo_landmarks::ferry_building::spec();
        let s = eo_data::groundscale::scale();
        let r = &sp.record;
        let inf = &sp.inferred;
        let nw = [r.north_west[0] * s, r.north_west[1] * s];
        let nb = [r.north_bay[0] * s, r.north_bay[1] * s];
        let sw = [r.south_west[0] * s, r.south_west[1] * s];
        let sb = [r.south_bay[0] * s, r.south_bay[1] * s];
        let len = (sw[0] - nw[0]).hypot(sw[1] - nw[1]);
        let u = [(sw[0] - nw[0]) / len, (sw[1] - nw[1]) / len];
        let mut n = [-u[1], u[0]];
        if (nw[0] - nb[0]) * n[0] + (nw[1] - nb[1]) * n[1] < 0.0 {
            n = [-n[0], -n[1]];
        }
        let to_uv_s = |p: [f64; 2]| -> [f64; 2] {
            let d = [p[0] * s - nw[0], p[1] * s - nw[1]];
            [(d[0] * u[0] + d[1] * u[1]) / s, (d[0] * n[0] + d[1] * n[1]) / s]
        };
        let pav: Vec<[f64; 2]> = r.pavilion.iter().map(|&p| to_uv_s(p)).collect();
        let pu0_s = pav[0][0].min(pav[1][0]);
        let pu1_s = pav[2][0].max(pav[3][0]);
        let pd_s = pav[1][1].max(pav[2][1]);
        let length_s = len / s;
        let nb_uv = [((nb[0] - nw[0]) * n[0] + (nb[1] - nw[1]) * n[1]) / s];
        let sb_uv = [((sb[0] - nw[0]) * n[0] + (sb[1] - nw[1]) * n[1]) / s];
        let depth_s = -nb_uv[0].min(sb_uv[0]);
        let pitch_s = length_s / sp.body.arches_per_frontage;
        let wall_t_s = inf.wall_m;
        let gallery_s = inf.gallery_depth_m;
        let arch_w_s = inf.arcade_arch_width_m;
        let bays = |a: f64, b: f64, pitch: f64, pier: f64| -> Vec<f64> {
            let span = b - a - 2.0 * pier;
            if span < pitch * 0.5 {
                return vec![];
            }
            let cnt = (span / pitch).round().max(1.0) as usize;
            let p = span / cnt as f64;
            (0..cnt).map(|k| a + pier + p * (k as f64 + 0.5)).collect()
        };
        let north_bays_s = bays(0.0, pu0_s, pitch_s, 2.2);
        let south_bays_s = bays(0.0, length_s - pu1_s, pitch_s, 2.2)
            .into_iter()
            .map(|c| pu1_s + c)
            .collect();
        let bay_bays_s = bays(0.0, length_s, pitch_s, 2.2);
        let ferry_arch = eo_landmarks::features::ferry_architecture();
        // Sheet A-01 1:1 measured west central pavilion pitch (`9.23 m` -> Left 90.39, Center 99.62,
        // Right 108.85) when `--ferry-architecture` is ON; legacy `8.40 m` pitch when OFF.
        let pav_pitch_s = if ferry_arch { 9.23 } else { inf.pavilion_arch_pitch_m };
        Self {
            nw,
            u,
            n,
            s,
            ferry_arch,
            length_s,
            depth_s,
            pu0_s,
            pu1_s,
            pd_s,
            pav_pitch_s,
            wall_t_s,
            gallery_s,
            arch_w_s,
            north_bays_s,
            south_bays_s,
            bay_bays_s,
        }
    }

    /// Surveyed `u` centers (m) of the 3 monumental west central entrance portals (`MARKETPLACE AND FERRIES`).
    fn west_central_portals(&self) -> [f64; 3] {
        let mid = 0.5 * (self.pu0_s + self.pu1_s);
        [mid - self.pav_pitch_s, mid, mid + self.pav_pitch_s]
    }

    /// Clear half-width (m) of the 3 west central entrance portals (`6.60 m` wide under Sheet A-01
    /// `--ferry-architecture`, vs legacy `4.30 m` wide when OFF).
    fn west_portal_half_w(&self) -> f64 {
        if self.ferry_arch { 3.30 } else { 2.15 }
    }

    /// Surveyed `u` centers (m) of the 3 central east bayfront wall portals opened for the Great Nave.
    fn east_central_portals(&self) -> [f64; 3] {
        let mut central: Vec<f64> = self
            .bay_bays_s
            .iter()
            .copied()
            .filter(|&c| (84.0..=108.0).contains(&c))
            .collect();
        central.sort_by(|a, b| a.total_cmp(b));
        if central.len() >= 3 {
            [central[0], central[1], central[2]]
        } else {
            [86.986, 95.911, 104.836]
        }
    }

    fn at_uv(&self, lu_s: f64, lv_s: f64) -> [f64; 2] {
        let (lu, lv) = (lu_s * self.s, lv_s * self.s);
        [
            self.nw[0] + self.u[0] * lu + self.n[0] * lv,
            self.nw[1] + self.u[1] * lu + self.n[1] * lv,
        ]
    }

    fn uv_box(&self, u0: f64, u1: f64, v0: f64, v1: f64) -> Vec<[f64; 2]> {
        vec![
            self.at_uv(u0, v0),
            self.at_uv(u1, v0),
            self.at_uv(u1, v1),
            self.at_uv(u0, v1),
        ]
    }

    fn uv_circle(&self, cu: f64, cv: f64, r_s: f64, sides: usize) -> Vec<[f64; 2]> {
        let c = self.at_uv(cu, cv);
        let r = r_s * self.s;
        (0..sides)
            .map(|i| {
                let a = std::f64::consts::TAU * (i as f64) / (sides as f64);
                [c[0] + r * a.cos(), c[1] + r * a.sin()]
            })
            .collect()
    }

    fn uv_strip(&self, u0: f64, v0: f64, u1: f64, v1: f64, half_w_s: f64) -> Vec<[f64; 2]> {
        let (du, dv) = (u1 - u0, v1 - v0);
        let len = du.hypot(dv).max(1e-6);
        let (pu, pv) = (-dv / len * half_w_s, du / len * half_w_s);
        vec![
            self.at_uv(u0 - pu, v0 - pv),
            self.at_uv(u1 - pu, v1 - pv),
            self.at_uv(u1 + pu, v1 + pv),
            self.at_uv(u0 + pu, v0 + pv),
        ]
    }
}

fn ferry_sb_center_v(qu: f64) -> f64 {
    const CTRL: [(f64, f64); 5] = [
        (25.8, 64.6),
        (60.0, 72.3),
        (98.3, 75.5),
        (138.4, 72.2),
        (180.8, 61.4),
    ];
    if qu <= CTRL[0].0 {
        return CTRL[0].1;
    }
    for w in CTRL.windows(2) {
        if qu <= w[1].0 {
            let t = (qu - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + (w[1].1 - w[0].1) * t;
        }
    }
    CTRL[CTRL.len() - 1].1
}

/// Whether Great Nave interior shopper & cross-passage life is enabled.
/// Whether the walkable 200 m Ferry Building Great Nave interior shopper network is active.
#[inline]
pub fn ferry_interior_life_enabled() -> bool {
    eo_landmarks::features::corridor_plaza_arch() && eo_landmarks::features::ferry_interior()
}

/// Covered open sandstone arcade gallery and walkable Great Nave interior footprints of the
/// Ferry Building (`--corridor-plaza-arch` / `--ferry-interior`), registered with
/// `Feeder::open_arcades` so gallery & interior shoppers stay inside the building footprint
/// instead of being ejected outside by `keep_out_of_buildings`.
pub fn ferry_open_arcade_rings() -> Vec<Vec<[f64; 2]>> {
    if !eo_landmarks::features::corridor_plaza_arch() {
        return Vec::new();
    }
    let fg = FerryFrameGeom::compute();
    let half_a = fg.arch_w_s * 0.5;
    let mut rings = Vec::new();
    for bays in [&fg.north_bays_s, &fg.south_bays_s] {
        if let (Some(&first), Some(&last)) = (bays.first(), bays.last()) {
            let g0 = first - half_a - 0.65;
            let g1 = last + half_a + 0.65;
            let v_back = -(fg.wall_t_s + fg.gallery_s) + 0.15;
            // Extend 0.65 m outside v=0 so walkers stepping cleanly through open archways
            // are not bounced back by `WALL_CLEARANCE_M` while solid piers remain blocked.
            rings.push(fg.uv_box(g0, g1, v_back, 0.65));
        }
    }
    if ferry_interior_life_enabled() {
        // 1F Great Nave central concourse (`u = 5.5..195.3, v = -26.2..-16.8`) plus the open
        // west-to-east central cross-passage (`u = 84.5..115.5`) extending 0.65 m past both outer
        // portal lines so commuters stepping through open doors are never bounced by `WALL_CLEARANCE_M`.
        rings.push(fg.uv_box(5.5, 195.3, -26.2, -16.8));
        rings.push(fg.uv_box(84.5, 115.5, -fg.depth_s - 0.65, fg.pd_s + 0.65));
    }
    rings
}

fn build_corridor_arch_obstacle_zones(interior_open: bool) -> Vec<SubwayOpeningZone> {
    let fg = FerryFrameGeom::compute();
    let mut zones = Vec::new();
    let mut push_ring = |ring: Vec<[f64; 2]>| {
        if let Some(z) = SubwayOpeningZone::from_ring(ring) {
            zones.push(z);
        }
    };
    // 1. Twin Harry Bridges Plaza beacon tower octagonal plinths (`r = 3.45 m`)
    //    and twin Round 3 civic plaza lamp standards (`u = 86.0 / 119.5, v = 58.5`).
    for bu in [68.0_f64, 131.2_f64] {
        push_ring(fg.uv_circle(bu, 58.5, 3.45, 8));
    }
    for lu in [86.0_f64, 119.5_f64] {
        push_ring(fg.uv_circle(lu, 58.5, 0.38, 6));
    }
    // 2. Curved spherical pale granite bollards (`r = 0.36 m`).
    for bu in [48.0, 54.0, 60.0, 66.0, 72.0, 78.0, 84.0, 90.0, 117.0, 123.0, 129.0, 135.0, 141.0, 147.0, 153.0] {
        push_ring(fg.uv_circle(bu, ferry_sb_center_v(bu) - 7.2, 0.36, 6));
    }
    // 3. Tubular steel pedestrian crosswalk guide rails, flanking `PORT OF SAN FRANCISCO` vertical
    //    banner poles (`u = 75.5 / 123.7, v = 13.8 m`), and 4 crosswalk curb stanchions.
    for (u0, v0, u1, v1) in [
        (85.0, 50.2, 93.0, 50.2),
        (108.0, 50.2, 115.5, 50.2),
        (87.0, 16.4, 93.2, 16.4),
        (107.2, 16.4, 113.4, 16.4),
    ] {
        push_ring(fg.uv_box(u0, u1, v0 - 0.14, v1 + 0.14));
    }
    for bu in [75.5_f64, 123.7_f64] {
        push_ring(fg.uv_circle(bu, 13.8, 0.28, 6));
    }
    for (su, sv) in [
        (93.5_f64, 16.65_f64),
        (106.9_f64, 16.65_f64),
        (93.3_f64, 49.95_f64),
        (107.7_f64, 49.95_f64),
    ] {
        push_ring(fg.uv_circle(su, sv, 0.18, 6));
    }
    // 3b. (`--ferry-architecture`, Sheet A-01) Six full-height Corinthian column-pair sidewalk
    //     pedestals (`P1..P6` at `mid_pav + [-20.66, -13.85, -4.62, 4.62, 13.85, 20.66]`,
    //     `±1.10 u`, `v = pd .. pd + 1.02 m`) so ZERO pedestrians ever clip any pedestal or bronze plaque.
    if fg.ferry_arch {
        let mid_pav = 0.5 * (fg.pu0_s + fg.pu1_s);
        for off in [-20.66_f64, -13.85, -4.62, 4.62, 13.85, 20.66] {
            let pu = mid_pav + off;
            push_ring(fg.uv_box(pu - 1.10, pu + 1.10, fg.pd_s, fg.pd_s + 1.02));
        }
    }
    // 4. Port of SF brushed-steel wayfinding pylons.
    for (pu, pv) in [(74.8, 10.2), (124.4, 10.2), (83.5, 53.5), (116.5, 53.5)] {
        push_ring(fg.uv_box(pu - 0.38, pu + 0.38, pv - 0.22, pv + 0.22));
    }
    // 5. Classic Embarcadero, bayfront & Ferry Boarding Gate canopy slatted benches (`2.10 x 0.65 m`),
    //    padded `±1.35 m` along length and `±0.80 m` in depth so pedestrians never clip seated slats.
    for (bu, bv) in [
        (44.0, 56.2), (50.5, 56.2), (57.0, 56.2),
        (142.0, 55.2), (148.5, 55.2), (155.0, 55.2),
        (18.0, 3.2), (32.0, 3.2), (46.0, 3.2), (60.0, 3.2),
        // Bayfront Ferry Plaza north & south waterfront benches (`plaza_architecture.rs:994-1001`).
        (18.0, -56.15), (34.0, -56.15), (62.0, -56.15), (78.0, -56.15), (94.0, -56.15), (110.0, -56.15),
        (132.0, -57.8), (152.0, -57.8), (178.0, -57.8),
        // Ferry Boarding Gate canopy waiting benches (`emit_ferry_gate_cantilever_shelter`, `db = +0.10`
        // along `bay_axis = -n`, i.e., `v = center_v - 0.10`: GATE C `(-5.4, -60.6)` & GATE E `(166.0, -63.0)`).
        (-5.4, -60.70),
        (163.4, -63.10),
        (168.6, -63.10),
    ] {
        push_ring(fg.uv_box(bu - 1.35, bu + 1.35, bv - 0.80, bv + 0.80));
    }
    // 5a. Ferry Boarding Gate arch pavilion granite piers & canopy column spines (`GATE B`, `GATE C`,
    //     `GATE E`, `GATE F`, `GATE G` in `plaza_architecture.rs:1040-1048`) so no pedestrian clips
    //     monolithic stone gatehouse piers or shelter steel posts.
    for (gu, gv, canopy_len) in [(47.5_f64, -59.2_f64, 8.2_f64), (166.0, -81.0, 7.8)] {
        // Flanking Beaux-Arts granite gatehouse piers (`u = gu ± 2.45`, padded `±0.95 u, ±1.20 v`).
        for sgn in [-1.0_f64, 1.0_f64] {
            let pu = gu + sgn * 2.45;
            push_ring(fg.uv_box(pu - 0.95, pu + 0.95, gv - 1.20, gv + 1.20));
            // Bayward curved canopy side steel columns (`u = gu ± 2.35`, `db = 0.85 .. 0.85 + canopy_len`).
            let cu = gu + sgn * 2.35;
            push_ring(fg.uv_box(cu - 0.40, cu + 0.40, gv - 0.85 - canopy_len - 0.25, gv - 0.85 + 0.25));
        }
    }
    // Cantilever shelter steel column spines (`db = -half_d * 0.35`, i.e., `v = center_v + half_d * 0.35`).
    for (su, sv, len_m, depth_m) in [
        (-5.4_f64, -60.6_f64, 6.2_f64, 4.2_f64),   // GATE C
        (166.0, -63.0, 10.4, 4.4),                  // GATE E
        (186.0, -66.5, 8.2, 4.4),                   // GATE F
    ] {
        let col_v = sv + depth_m * 0.175;
        push_ring(fg.uv_box(su - len_m * 0.5 - 0.35, su + len_m * 0.5 + 0.35, col_v - 0.45, col_v + 0.45));
    }
    // 5b. Bay-side overhang outdoor café clusters (`v = -49.15 m`, `plaza_architecture.rs`),
    //     bayfront oyster-bar patio pergolas/tables/umbrellas (`u = 42, 62, 128, 148, 168, v = -48.2 m`),
    //     and weathered sage-teal X-braced quay guardrails (north quay + pier north edge).
    for cu in [32.0_f64, 48.0, 64.0, 80.0, 108.0, 124.0, 140.0, 156.0, 172.0, 184.0] {
        push_ring(fg.uv_box(cu - 2.20, cu + 2.20, -50.45, -47.20));
    }
    for pu in [42.0_f64, 62.0, 128.0, 148.0, 168.0] {
        push_ring(fg.uv_box(pu - 3.40, pu + 3.40, -50.85, -47.18));
    }
    // Bayfront transparent glass patio windbreaks (`v = -50.85 m`, `plaza_architecture.rs:1021`)
    // so promenade shoppers pause cleanly at the timber ledge without clipping glass panes.
    for (wu0, wu1) in [
        (16.5_f64, 27.5_f64), (37.5, 46.5), (57.5, 66.5), (71.5, 80.5),
        (109.5, 118.5), (123.5, 132.5), (143.5, 152.5), (163.5, 172.5), (179.5, 188.5),
    ] {
        push_ring(fg.uv_box(wu0 - 0.18, wu1 + 0.18, -51.25, -50.45));
    }
    for (u0, u1) in [(4.0_f64, 42.2), (52.8, 117.4)] {
        push_ring(fg.uv_box(u0, u1, -56.94, -56.66));
    }
    push_ring(fg.uv_strip(117.75, -57.25, 119.25, -69.90, 0.18));
    push_ring(fg.uv_strip(119.25, -69.90, 122.20, -94.00, 0.18));
    // 6. Ferry Building west sandstone arcade piers (exact solid spans between open arches)
    //    and gallery end walls.
    let half_a = fg.arch_w_s * 0.5;
    let back_v = -(fg.wall_t_s + fg.gallery_s);
    for (wing_u0, wing_u1, bays) in [
        (0.0, fg.pu0_s, &fg.north_bays_s),
        (fg.pu1_s, fg.length_s, &fg.south_bays_s),
    ] {
        let mut cur = wing_u0;
        for &c in bays {
            let lo = (c - half_a).max(cur);
            if lo > cur + 0.15 {
                push_ring(fg.uv_box(cur, lo, -fg.wall_t_s, 0.0));
            }
            cur = (c + half_a).min(wing_u1);
        }
        if wing_u1 > cur + 0.15 {
            push_ring(fg.uv_box(cur, wing_u1, -fg.wall_t_s, 0.0));
        }
        if let (Some(&first), Some(&last)) = (bays.first(), bays.last()) {
            let g0 = first - half_a - 0.8;
            let g1 = last + half_a + 0.8;
            if g0 > wing_u0 + 0.1 {
                push_ring(fg.uv_box(wing_u0, g0, back_v, 0.0));
            }
            if wing_u1 > g1 + 0.1 {
                push_ring(fg.uv_box(g1, wing_u1, back_v, 0.0));
            }
        }
    }
    if !interior_open {
        // Exterior-only mode: back marketplace wall core behind galleries & solid entrance pavilion.
        push_ring(fg.uv_box(0.0, fg.length_s, -fg.depth_s, back_v));
        push_ring(fg.uv_box(fg.pu0_s, fg.pu1_s, back_v, fg.pd_s));
    } else {
        // Walkable Great Nave interior (`@ferry-interior` coordinate contract):
        // * Central concourse `u = 6.0..194.8, v = -17.4..-25.6` is 100% obstacle-free.
        // * West cross-hall `u = 88.0..111.6, v = -17.4..+5.23` & East cross-hall
        //   `u = 85.0..111.0, v = -42.29..-25.6` are 100% obstacle-free.
        // * Solid nave end walls, west/east merchant stall bays, Grand Stone Staircases
        //   (`81.6..87.8` & `111.8..118.0`), and inter-portal piers remain blocked.
        push_ring(fg.uv_box(0.0, 5.8, -fg.depth_s, back_v));
        push_ring(fg.uv_box(195.0, fg.length_s, -fg.depth_s, back_v));
        // West merchant stall bays (`v = -17.17..back_v`, flush with 4K `ferryMarketStall-v1.glb`
        // counter fronts at `-16.45 ± 0.72 m`) + Grand Stone Staircase flanks.
        push_ring(fg.uv_box(0.0, 87.8, -17.17, back_v));
        push_ring(fg.uv_box(111.8, fg.length_s, -17.17, back_v));
        // East merchant stall bays (`v = -depth_s..-25.83`, flush with 4K `ferryMarketStall-v1.glb`
        // counter fronts at `-26.55 ± 0.72 m`) flanking the East Cross-Hall.
        push_ring(fg.uv_box(0.0, 84.8, -fg.depth_s, -25.83));
        push_ring(fg.uv_box(111.2, fg.length_s, -fg.depth_s, -25.83));
        // Central west entrance pavilion solid flanks (covering both Grand Stone Staircases)
        // and solid inter-portal piers between the opened west portals.
        let wp = fg.west_central_portals();
        let portal_half = fg.west_portal_half_w();
        if fg.ferry_arch {
            // Sheet A-01 (`--ferry-architecture`): 9.23 m portal pitch (`90.39, 99.62, 108.85`),
            // `6.60 m` wide openings (`±3.30 m`). Left (`90.39`) & Center (`99.62`, `MARKETPLACE AND
            // FERRIES`) stay 100% open walkable 1F pass-throughs; Right (`108.85`) hosts the visible
            // 1898 Grand Stone Staircase rising behind `v < pd - 1.8 m`.
            push_ring(fg.uv_box(fg.pu0_s, 87.8, -17.17, 5.23));
            push_ring(fg.uv_box(111.8, fg.pu1_s, -17.17, 5.23));
            let mut cur_w = fg.pu0_s;
            for c in wp {
                let lo = (c - portal_half).max(cur_w);
                if lo > cur_w + 0.15 {
                    push_ring(fg.uv_box(cur_w, lo, 5.23, fg.pd_s));
                }
                cur_w = (c + portal_half).min(fg.pu1_s);
            }
            if fg.pu1_s > cur_w + 0.15 {
                push_ring(fg.uv_box(cur_w, fg.pu1_s, 5.23, fg.pd_s));
            }
            // Right-bay 1898 Grand Stone Staircase obstacle box over the rising stair steps
            // (`u = 105.5..112.2, v = -17.17..pd - 1.8 m`) so ZERO walkers clip through the stairs.
            push_ring(fg.uv_box(105.5, 112.2, -17.17, fg.pd_s - 1.8));
        } else {
            push_ring(fg.uv_box(fg.pu0_s, 87.8, -17.17, fg.pd_s));
            push_ring(fg.uv_box(111.8, fg.pu1_s, -17.17, fg.pd_s));
            let mut cur_w = 87.8;
            for c in wp {
                let lo = (c - portal_half).max(cur_w);
                if lo > cur_w + 0.15 {
                    push_ring(fg.uv_box(cur_w, lo, 5.23, fg.pd_s));
                }
                cur_w = (c + portal_half).min(111.8);
            }
            if 111.8 > cur_w + 0.15 {
                push_ring(fg.uv_box(cur_w, 111.8, 5.23, fg.pd_s));
            }
        }
        // Solid east bayfront wall piers between the 3 opened `4.30 m` bay portals (`86.99, 95.91, 104.84`).
        let ep = fg.east_central_portals();
        let east_portal_half = 2.15;
        let mut cur_e = 84.8;
        for c in ep {
            let lo = (c - east_portal_half).max(cur_e);
            if lo > cur_e + 0.15 {
                push_ring(fg.uv_box(cur_e, lo, -fg.depth_s, -42.29));
            }
            cur_e = (c + east_portal_half).min(111.2);
        }
        if 111.2 > cur_e + 0.15 {
            push_ring(fg.uv_box(cur_e, 111.2, -fg.depth_s, -42.29));
        }
        // Central Crossing NE Info / Espresso Kiosk (`ferry_interior.rs`: `u = 89.60..92.80, v = -35.00..-29.60`,
        // padded 0.15 m for counter lip) so commuters route cleanly through open East portals (`95.91, 104.84`).
        push_ring(fg.uv_box(89.45, 92.95, -35.15, -29.45));
    }
    zones
}

/// Architectural plaza, promenade, arcade-pier, bayfront, and Great Nave interior exclusion
/// zones around the Ferry Building & Harry Bridges Plaza (`--corridor-plaza-arch`). Empty when OFF.
fn corridor_arch_obstacle_zones() -> &'static [SubwayOpeningZone] {
    static ZONES: [std::sync::OnceLock<Vec<SubwayOpeningZone>>; 4] = [
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
    ];
    if !eo_landmarks::features::corridor_plaza_arch() {
        return &[];
    }
    let interior_open = ferry_interior_life_enabled();
    let ferry_arch = eo_landmarks::features::ferry_architecture();
    let slot = ((interior_open as usize) << 1) | (ferry_arch as usize);
    ZONES[slot]
        .get_or_init(|| build_corridor_arch_obstacle_zones(interior_open))
        .as_slice()
}

/// 2F Great Nave Mezzanine elevated-deck exclusion zones (`y = base_y + 5.20 m`):
/// - California Great Seal mosaic medallion (`u = 100.40, v = -21.50, r = 2.80 m`) so visitors
///   admire around its perimeter and never stand dead-center on top of the medallion.
/// - All 4 triple-height light-well voids (`v = -26.20..-16.80`) bounded by glass balustrades.
/// - Outer 2F nave perimeter walls (`v = -14.60` West, `v = -28.40` East, `u = 4.60 / 196.20` ends).
/// Strictly separated from 1F obstacle zones so 2F visitors stay on 2F and 1F shoppers stay on 1F.
/// Empty when `--no-ferry-interior` or `--no-corridor-plaza-arch` is active.
fn ferry_mezzanine_obstacle_zones() -> &'static [SubwayOpeningZone] {
    static ZONES: std::sync::OnceLock<Vec<SubwayOpeningZone>> = std::sync::OnceLock::new();
    if !ferry_interior_life_enabled() {
        return &[];
    }
    ZONES
        .get_or_init(|| {
            let fg = FerryFrameGeom::compute();
            let mut zones = Vec::new();
            let mut push_ring = |ring: Vec<[f64; 2]>| {
                if let Some(z) = SubwayOpeningZone::from_ring(ring) {
                    zones.push(z);
                }
            };
            // State of California Great Seal medallion (`r = 2.80 m` clear of its `2.75 m` inlay).
            push_ring(fg.uv_circle(100.40, -21.50, 2.80, 16));
            // 4 triple-height open light-well voids (`ferry_interior.rs`: bays 2..5, 6..11, 15..20, 21..24).
            for (u0, u1) in [
                (19.34_f64, 41.45_f64),
                (48.82, 85.66),
                (115.14, 151.98),
                (159.35, 181.46),
            ] {
                push_ring(fg.uv_box(u0, u1, -26.20, -16.80));
            }
            // Outer 2F brick perimeter walls (`v = -14.60` West, `v = -28.40` East) and nave ends.
            push_ring(fg.uv_box(4.60, 196.20, -14.60, -13.00));
            push_ring(fg.uv_box(4.60, 196.20, -30.00, -28.40));
            push_ring(fg.uv_box(3.00, 4.60, -28.40, -14.60));
            push_ring(fg.uv_box(196.20, 197.80, -28.40, -14.60));
            // Twin 2F communal honey-oak tables + tucked chairs (`ferry_interior.rs`: North bridge
            // `u = 42.95, v = -21.5, len_v = 2.70` and South overlook `u = 110.10, v = -21.5, len_v = 3.00`).
            push_ring(fg.uv_box(42.05, 43.85, -22.95, -20.05));
            push_ring(fg.uv_box(109.20, 111.00, -23.10, -19.90));
            zones
        })
        .as_slice()
}

/// South-wing outdoor café patio exclusion box (`u = 149.3..191.3, v = 1.25..3.78 m`),
/// grounded promenade everyday furniture footprints (`WasteBin`, `BikeRack`, `SandwichBoard`,
/// `NewsBox`), and (when `--ferry-interior` is ON) all 8 interior 1F Parisian bistro sets
/// (`ferryBistroSet-v1.glb`), active when `corridor_plaza_arch()` and `embarcadero_props::enabled()` are on.
fn corridor_cafe_obstacle_zones() -> &'static [SubwayOpeningZone] {
    static ZONES: [std::sync::OnceLock<Vec<SubwayOpeningZone>>; 2] = [
        std::sync::OnceLock::new(),
        std::sync::OnceLock::new(),
    ];
    if !eo_landmarks::features::corridor_plaza_arch() || !eo_props::embarcadero_props::enabled() {
        return &[];
    }
    let interior_on = ferry_interior_life_enabled();
    ZONES[usize::from(interior_on)]
        .get_or_init(|| {
            let fg = FerryFrameGeom::compute();
            let u0 = eo_props::embarcadero_props::CAFE_BAY_U_SURVEYED[0]
                - eo_props::embarcadero_props::CAFE_BAY_PITCH_M * 0.5;
            let u1 = *eo_props::embarcadero_props::CAFE_BAY_U_SURVEYED.last().unwrap()
                + eo_props::embarcadero_props::CAFE_BAY_PITCH_M * 0.5;
            let mut out: Vec<SubwayOpeningZone> = SubwayOpeningZone::from_ring(fg.uv_box(u0, u1, 1.25, 3.78))
                .into_iter()
                .collect();
            for st in &eo_props::embarcadero_props::PROMENADE_FURNITURE_STATIONS {
                if let Some(z) = SubwayOpeningZone::from_ring(fg.uv_box(
                    st.u_surveyed - st.half_u_m,
                    st.u_surveyed + st.half_u_m,
                    st.v_surveyed - st.half_v_m,
                    st.v_surveyed + st.half_v_m,
                )) {
                    out.push(z);
                }
            }
            if interior_on {
                // 8 interior 1F Parisian bistro seating sets (`ferryBistroSet-v1.glb`, 1.58 x 1.32 m)
                // beside open shop alcove flanks so walking shoppers clear every table, chair & A-frame.
                for &bay in &eo_props::embarcadero_props::WEST_BISTRO_BAYS {
                    let bu = eo_props::embarcadero_props::market_stall_bay_u(bay);
                    if let Some(z) = SubwayOpeningZone::from_ring(fg.uv_box(bu - 0.86, bu + 0.86, -18.65, -17.17)) {
                        out.push(z);
                    }
                }
                for &bay in &eo_props::embarcadero_props::EAST_BISTRO_BAYS {
                    let bu = eo_props::embarcadero_props::market_stall_bay_u(bay);
                    if let Some(z) = SubwayOpeningZone::from_ring(fg.uv_box(bu - 0.86, bu + 0.86, -25.83, -24.35)) {
                        out.push(z);
                    }
                }
            }
            out
        })
        .as_slice()
}

/// Citywide reusable walkway pruning: split any polyline (such as auto-generated `plaza_paths`)
/// wherever it passes within `clearance` of any architectural obstacle zone, keeping only clear
/// walkable runs of at least 4.0 m.
fn prune_paths_around_zones(
    paths: Vec<eo_sim::native::PathWay>,
    zones: &[SubwayOpeningZone],
    clearance: f64,
) -> Vec<eo_sim::native::PathWay> {
    if zones.is_empty() {
        return paths;
    }
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        if p.points.len() < 2 {
            continue;
        }
        let mut runs: Vec<Vec<[f64; 2]>> = Vec::new();
        let mut cur: Vec<[f64; 2]> = Vec::new();
        for seg in p.points.windows(2) {
            let (a, b) = (seg[0], seg[1]);
            let l = (b[0] - a[0]).hypot(b[1] - a[1]);
            let steps = (l / 1.0).ceil().max(1.0) as usize;
            for k in 0..=steps {
                if k == 0 && !cur.is_empty() {
                    continue;
                }
                let t = k as f64 / steps as f64;
                let q = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
                let hit = zones.iter().any(|z| z.contains_with_margin(q[0], q[1], clearance));
                if hit {
                    if cur.len() >= 2 {
                        runs.push(std::mem::take(&mut cur));
                    } else {
                        cur.clear();
                    }
                } else {
                    cur.push(q);
                }
            }
        }
        if cur.len() >= 2 {
            runs.push(cur);
        }
        for (ri, run) in runs.into_iter().enumerate() {
            let len: f64 = run.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum();
            if len >= 4.0 {
                let id = if ri == 0 { p.id.clone() } else { format!("{}-c{ri}", p.id) };
                out.push(eo_sim::native::PathWay { id, points: run, ..p.clone() });
            }
        }
    }
    out
}

/// Reusable citywide rail boarding island walkways (`--transit-stops`): computes each platform's
/// `WalkwayRole::TransitPlatform` and exact `view_side` facing the nearest adjacent rail track so
/// waiting commuters face incoming streetcars/trains anywhere in the city.
pub fn transit_platform_walk_paths(
    islands: &[eo_landmarks::transit_stops::Platform],
    tracks: &[Vec<[f64; 2]>],
) -> Vec<eo_sim::native::PathWay> {
    let min_track_dist = |pt: [f64; 2]| -> f64 {
        let mut best = f64::INFINITY;
        for way in tracks {
            for seg in way.windows(2) {
                let (a, b) = (seg[0], seg[1]);
                let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
                let l2 = dx * dx + dz * dz;
                let t = if l2 > 1e-9 { (((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dz) / l2).clamp(0.0, 1.0) } else { 0.0 };
                best = best.min((pt[0] - (a[0] + dx * t)).hypot(pt[1] - (a[1] + dz * t)));
            }
        }
        best
    };
    let mut out = Vec::new();
    for (id, pts) in eo_landmarks::transit_stops::platform_walk_paths(islands, tracks) {
        let view_side = if pts.len() >= 2 && !tracks.is_empty() {
            let (a, b) = (pts[0], pts[pts.len() - 1]);
            let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
            let dl = dx.hypot(dz).max(1e-9);
            let normal = [dz / dl, -dx / dl];
            let mid = pts[pts.len() / 2];
            let d_pos = min_track_dist([mid[0] + normal[0] * 2.5, mid[1] + normal[1] * 2.5]);
            let d_neg = min_track_dist([mid[0] - normal[0] * 2.5, mid[1] - normal[1] * 2.5]);
            if d_pos <= d_neg { 1 } else { -1 }
        } else {
            1
        };
        out.push(eo_sim::native::PathWay {
            id,
            highway: "pedestrian".into(),
            points: pts,
            role: eo_sim::consts::WalkwayRole::TransitPlatform,
            view_side,
            shop_share: 0.0,
            place_weight: 0.0,
            deck_height_m: 0.0,
        });
    }
    out
}

/// Connected, arch-aligned, role-tagged pedestrian walkway network across the Ferry Building
/// western promenade, open north & south sandstone arcade galleries, south-wing café frontage,
/// bayfront Ferry Plaza pier, and Harry Bridges Plaza (`--corridor-plaza-arch`).
///
/// Every T-junction shares exact world endpoints so walkers turn seamlessly between the
/// promenade, open archways, marketplace galleries, and plaza; every cross-link passes dead-center
/// through an open 5.60 m sandstone arch clear of benches and south-wing café patios.
pub fn ferry_corridor_walk_paths() -> Vec<eo_sim::native::PathWay> {
    if !eo_landmarks::features::corridor_plaza_arch() {
        return Vec::new();
    }
    let fg = FerryFrameGeom::compute();
    let line = |u0: f64, v0: f64, u1: f64, v1: f64, step: f64| -> Vec<[f64; 2]> {
        let dist = (u1 - u0).hypot(v1 - v0);
        let n_seg = (dist / step).round().max(1.0) as usize;
        (0..=n_seg)
            .map(|i| {
                let t = i as f64 / n_seg as f64;
                fg.at_uv(u0 + (u1 - u0) * t, v0 + (v1 - v0) * t)
            })
            .collect()
    };
    let push_chain_full = |out: &mut Vec<eo_sim::native::PathWay>,
                           prefix: &str,
                           highway: &str,
                           pts_uv: &[(f64, f64)],
                           step: f64,
                           role: eo_sim::consts::WalkwayRole,
                           view_side: i8,
                           shop_share: f32,
                           place_weight: f32,
                           deck_height_m: f32| {
        for (k, w) in pts_uv.windows(2).enumerate() {
            let pts = line(w[0].0, w[0].1, w[1].0, w[1].1, step);
            out.push(eo_sim::native::PathWay {
                id: format!("{prefix}-{k}"),
                highway: highway.into(),
                points: pts,
                role,
                view_side,
                shop_share,
                place_weight,
                deck_height_m,
            });
        }
    };
    let push_chain_with_hw = |out: &mut Vec<eo_sim::native::PathWay>,
                              prefix: &str,
                              highway: &str,
                              pts_uv: &[(f64, f64)],
                              step: f64,
                              role: eo_sim::consts::WalkwayRole,
                              view_side: i8,
                              shop_share: f32| {
        push_chain_full(out, prefix, highway, pts_uv, step, role, view_side, shop_share, 0.0, 0.0);
    };
    let push_chain = |out: &mut Vec<eo_sim::native::PathWay>,
                      prefix: &str,
                      pts_uv: &[(f64, f64)],
                      step: f64,
                      role: eo_sim::consts::WalkwayRole,
                      view_side: i8,
                      shop_share: f32| {
        push_chain_with_hw(out, prefix, "pedestrian", pts_uv, step, role, view_side, shop_share);
    };

    // Exact open sandstone arch centers clear of north-wing benches (`18, 32, 46, 60`) and
    // south-wing outdoor café patios (`149.3..191.3`): N1, N3, N6, N8 and S1, S2, S8.
    let n1 = *fg.north_bays_s.first().unwrap_or(&6.80);
    let n3 = *fg.north_bays_s.get(2).unwrap_or(&25.21);
    let n6 = *fg.north_bays_s.get(5).unwrap_or(&52.81);
    let n8 = *fg.north_bays_s.last().unwrap_or(&71.22);
    let s1 = *fg.south_bays_s.first().unwrap_or(&128.12);
    let s2 = *fg.south_bays_s.get(1).unwrap_or(&137.51);
    let s8 = *fg.south_bays_s.last().unwrap_or(&193.85);
    let mid_cross_u = 101.20;
    let wp = fg.west_central_portals();
    let ep = fg.east_central_portals();
    let interior_open = ferry_interior_life_enabled();

    let mut out = Vec::new();
    use eo_sim::consts::WalkwayRole::{CivicMarketplace, MarketCounter, MezzanineGallery, ScenicWaterfront, TransitPlatform};

    // 1. Main western Ferry Building forecourt promenade (Ribbon of Light, `v = 11.4`),
    //    split at every archway connector & the active central pavilion portals so walkers turn smoothly.
    if interior_open {
        let outer_pts: Vec<(f64, f64)> = if fg.ferry_arch {
            vec![
                (n1, 11.4), (n3, 11.4), (n6, 11.4), (n8, 11.4),
                (wp[0], 11.4), (wp[1], 11.4),
                (s1, 11.4), (s2, 11.4), (s8, 11.4),
            ]
        } else {
            vec![
                (n1, 11.4), (n3, 11.4), (n6, 11.4), (n8, 11.4),
                (wp[0], 11.4), (wp[1], 11.4), (wp[2], 11.4),
                (s1, 11.4), (s2, 11.4), (s8, 11.4),
            ]
        };
        push_chain(
            &mut out,
            "ferry-promenade-west-outer",
            &outer_pts,
            8.0,
            CivicMarketplace,
            1, // +normal faces east toward the Ferry Building
            0.85,
        );
    } else {
        push_chain(
            &mut out,
            "ferry-promenade-west-outer",
            &[
                (n1, 11.4), (n3, 11.4), (n6, 11.4), (n8, 11.4),
                (mid_cross_u, 11.4), (s1, 11.4), (s2, 11.4), (s8, 11.4),
            ],
            8.0,
            CivicMarketplace,
            1,
            0.85,
        );
    }
    // 2. Inner forecourt & south-wing café frontage promenade (`v = 6.2`, 2.42 m west of café railings).
    push_chain(
        &mut out,
        "ferry-promenade-west-north",
        &[(n1, 6.2), (n3, 6.2), (n6, 6.2), (n8, 6.2)],
        7.5,
        CivicMarketplace,
        1,
        0.90,
    );
    push_chain(
        &mut out,
        "ferry-promenade-west-south",
        &[(s1, 6.2), (s2, 6.2), (s8, 6.2)],
        7.5,
        CivicMarketplace,
        1, // faces east toward the south-wing outdoor café bays & sandstone arcade
        0.95,
    );
    // 3. Open north & south sandstone arcade galleries (`v = -2.8`, centered between piers & shopfronts).
    push_chain(
        &mut out,
        "ferry-arcade-north",
        &[(n1, -2.8), (n3, -2.8), (n6, -2.8), (n8, -2.8)],
        7.0,
        CivicMarketplace,
        1, // faces east directly into the Marketplace shopfront windows (`v = -4.9`)
        1.0,
    );
    push_chain(
        &mut out,
        "ferry-arcade-south",
        &[(s1, -2.8), (s2, -2.8), (s8, -2.8)],
        7.0,
        CivicMarketplace,
        1,
        1.0,
    );
    // 4. Open archway cross-connectors linking galleries -> inner forecourt -> outer promenade.
    for (label, lu) in [
        ("n1", n1), ("n3", n3), ("n6", n6), ("n8", n8),
        ("s1", s1), ("s2", s2), ("s8", s8),
    ] {
        push_chain(
            &mut out,
            &format!("ferry-arcade-link-{label}"),
            &[(lu, -2.8), (lu, 6.2), (lu, 11.4)],
            4.5,
            CivicMarketplace,
            0,
            0.85,
        );
    }
    // Central entrance pavilion forecourt connector to the Embarcadero crosswalk mouth.
    let cross_u = if interior_open { wp[1] } else { mid_cross_u };
    push_chain(
        &mut out,
        "ferry-pavilion-cross-approach",
        &[(cross_u, 11.4), (cross_u, 16.4)],
        4.5,
        CivicMarketplace,
        0,
        0.80,
    );
    // 5. Bayfront Ferry Plaza pier promenade (`corridor5`):
    //    - `ferry-bayfront-overhang` (`v = -52.45`, CivicMarketplace facing West into bayfront
    //      oyster-bar patio pergolas at `u = 42, 62, 128, 148, 168, v = -48.2` — 1.60 m clear of
    //      pergola/umbrella footprints ending at `-50.85`).
    //    - `ferry-bayfront-pier-north` (`v = -54.50`, ScenicWaterfront along the pine-teal quay
    //      railing `u = 8..116`, sightseers & couples pausing facing East toward the Bay Bridge).
    //    - Ferry Boarding Gates B (`u = 47.5`), C (`u = 126.5..144.0` outside Golden Gate Ferry
    //      Terminal at `v = -64.8`), and south gates E (`233.8`), F (`284.0`), G (`334.0`) with
    //      commuters walking briskly toward & queuing neatly on `TransitPlatform` boarding fingers.
    //    - `ferry-bayfront-pier-south` (`v = -61.80`) & `ferry-bayfront-pier-outer` (`v = -69.50`,
    //      starting cleanly at `u = 160.0` south of Golden Gate Ferry Terminal `u = 124.3..155.4`).
    push_chain(
        &mut out,
        "ferry-bayfront-overhang",
        &[
            (18.0, -52.45), (23.0, -52.45), (52.5, -52.45), (70.0, -52.45),
            (ep[1], -52.45), (103.6, -52.45),
            (121.5, -52.45), (143.0, -52.45), (160.0, -52.45), (184.0, -52.45),
        ],
        8.0,
        CivicMarketplace,
        -1, // -normal faces west into the oyster-bar patio pergolas & bayfront cafés
        0.90,
    );
    push_chain(
        &mut out,
        "ferry-bayfront-pier-north",
        &[(8.0, -54.50), (28.0, -54.50), (47.5, -54.50), (74.5, -54.50), (100.5, -54.50), (116.0, -54.50)],
        8.5,
        ScenicWaterfront,
        1, // +normal faces east directly out over San Francisco Bay & the Bay Bridge
        0.0,
    );
    // Ferry Boarding Gate B finger (`u = 47.5`, through open rail gap `42.2..52.8` onto pier finger).
    push_chain_full(
        &mut out,
        "ferry-bayfront-gate-b",
        "footway",
        &[(47.5, -54.50), (47.5, -66.50)],
        6.0,
        TransitPlatform,
        0,
        0.0,
        0.12,
        0.0,
    );
    push_chain(
        &mut out,
        "ferry-bayfront-pier-south",
        &[(121.5, -61.80), (143.0, -61.80), (150.0, -61.80), (160.0, -61.80), (184.0, -61.80), (196.0, -61.80)],
        8.5,
        ScenicWaterfront,
        1,
        0.0,
    );
    // Ferry Boarding Gate C waiting apron (`u = 126.5..144.0, v = -63.10`, facing Golden Gate Ferry Terminal).
    push_chain_full(
        &mut out,
        "ferry-bayfront-gate-c",
        "footway",
        &[(126.5, -63.10), (144.0, -63.10)],
        6.0,
        TransitPlatform,
        1, // faces east toward the Golden Gate Ferry Terminal doors (`v = -64.8`)
        0.0,
        0.12,
        0.0,
    );
    push_chain_full(
        &mut out,
        "ferry-bayfront-pier-outer",
        "footway",
        &[(160.0, -69.50), (184.0, -69.50), (196.0, -69.50)],
        8.5,
        ScenicWaterfront,
        1,
        0.0,
        0.18,
        0.0,
    );
    // South Ferry Plaza bayfront promenade & Boarding Gates E, F, G (strictly inside `ferryPier.outline`
    // and clear of Gate E ramp structure `ds8789` at `v <= -62.0`).
    push_chain_full(
        &mut out,
        "ferry-bayfront-south-gates",
        "footway",
        &[(184.0, -52.45), (196.0, -53.80), (233.8, -53.80), (284.0, -53.80), (334.0, -53.80)],
        9.0,
        ScenicWaterfront,
        1,
        0.0,
        0.18,
        0.0,
    );
    for (label, gu, v_tip) in [("e", 233.8_f64, -60.50_f64), ("f", 284.0, -66.50), ("g", 334.0, -66.50)] {
        push_chain_full(
            &mut out,
            &format!("ferry-bayfront-gate-{label}"),
            "footway",
            &[(gu, -53.80), (gu, v_tip)],
            6.0,
            TransitPlatform,
            0,
            0.0,
            0.12,
            0.0,
        );
    }
    // Connected bayfront cross-links (every segment >= 4.9 m so `native.rs` keeps 100% of them,
    // routing cleanly around the north-edge quay rail and all 5 oyster-bar patio pergolas).
    for (label, a, b) in [
        ("bn1", (23.0, -52.45), (28.0, -54.50)),
        ("bgb", (52.5, -52.45), (47.5, -54.50)),
        ("bn2", (70.0, -52.45), (74.5, -54.50)),
        ("bn3", (ep[1], -52.45), (100.5, -54.50)),
        ("btr", (116.0, -54.50), (121.5, -52.45)),
        ("bgc0", (121.5, -61.80), (126.5, -63.10)),
        ("bgc1", (144.0, -63.10), (150.0, -61.80)),
    ] {
        push_chain_full(&mut out, &format!("ferry-bayfront-link-{label}"), "footway", &[a, b], 4.5, ScenicWaterfront, 0, 0.0, 0.08, 0.0);
    }
    for (label, lu) in [("bs0", 121.5_f64), ("bs1", 143.0)] {
        push_chain_full(
            &mut out,
            &format!("ferry-bayfront-link-{label}"),
            "footway",
            &[(lu, -61.80), (lu, -52.45)],
            6.0,
            ScenicWaterfront,
            0,
            0.0,
            0.08,
            0.0,
        );
    }
    for (label, lu) in [("bs2", 160.0_f64), ("bs3", 184.0)] {
        push_chain_full(
            &mut out,
            &format!("ferry-bayfront-link-{label}"),
            "footway",
            &[(lu, -69.50), (lu, -61.80), (lu, -52.45)],
            6.0,
            ScenicWaterfront,
            0,
            0.0,
            0.08,
            0.0,
        );
    }
    push_chain_full(
        &mut out,
        "ferry-bayfront-link-bs4",
        "footway",
        &[(196.0, -69.50), (196.0, -61.80), (196.0, -53.80)],
        6.0,
        ScenicWaterfront,
        0,
        0.0,
        0.08,
        0.0,
    );
    // 5b. Walkable 200 m Ferry Building Great Nave Interior Marketplace (`--ferry-interior`):
    //     - Twin central 1F concourse strolling lanes (`v = -20.30` & `-22.70`, `u = 10..191`, `CivicMarketplace`).
    //     - West & east 4K artisan stall counter browsing/queue lanes (`v = -17.90`, `±0.26 m` ->
    //       `-18.11..-17.69` facing west stalls `-16.45 ± 0.72`; `v = -25.10`, `±0.26 m` ->
    //       `-25.31..-24.89` facing east stalls `-26.55 ± 0.72`; `MarketCounter`, zero counter clipping).
    //     - Open west (`u = 91.22, 99.62, 108.02`) & east (`u = 95.91, 104.84`) central portal
    //       cross-passages linking Embarcadero promenade -> Great Nave -> Bayfront Ferry Plaza pier.
    if interior_open {
        let nave_west_pts: Vec<(f64, f64)> = if fg.ferry_arch {
            vec![
                (10.0, -20.30), (46.0, -20.30), (83.0, -20.30),
                (wp[0], -20.30), (wp[1], -20.30),
                (117.0, -20.30), (154.0, -20.30), (191.0, -20.30),
            ]
        } else {
            vec![
                (10.0, -20.30), (46.0, -20.30), (83.0, -20.30),
                (wp[0], -20.30), (wp[1], -20.30), (wp[2], -20.30),
                (117.0, -20.30), (154.0, -20.30), (191.0, -20.30),
            ]
        };
        push_chain(
            &mut out,
            "ferry-nave-concourse-west",
            &nave_west_pts,
            7.5,
            CivicMarketplace,
            -1, // -normal faces west (+v) toward west artisan merchant stalls
            0.95,
        );
        push_chain(
            &mut out,
            "ferry-nave-concourse-east",
            &[
                (10.0, -22.70), (46.0, -22.70), (83.0, -22.70),
                (ep[1], -22.70), (ep[2], -22.70),
                (117.0, -22.70), (154.0, -22.70), (191.0, -22.70),
            ],
            7.5,
            CivicMarketplace,
            1, // +normal faces east (-v) toward east artisan merchant stalls
            0.95,
        );
        // Artisan stall counter browsing & queuing lanes (facing directly into west/east 4K counters,
        // clearing all 8 Parisian bistro sets at `v = -18.65..-17.17` & `-25.83..-24.35` with >= 0.60 m margin!).
        push_chain(
            &mut out,
            "ferry-nave-stalls-west-north",
            &[(12.0, -19.25), (48.0, -19.25), (82.0, -19.25)],
            7.0,
            MarketCounter,
            -1, // faces west (+v) into west 4K merchant stalls & gourmet counters (`v >= -17.17`)
            1.0,
        );
        push_chain(
            &mut out,
            "ferry-nave-stalls-west-south",
            &[(118.0, -19.25), (152.0, -19.25), (189.0, -19.25)],
            7.0,
            MarketCounter,
            -1,
            1.0,
        );
        push_chain(
            &mut out,
            "ferry-nave-stalls-east-north",
            &[(12.0, -23.75), (48.0, -23.75), (82.0, -23.75)],
            7.0,
            MarketCounter,
            1, // faces east (-v) into east 4K merchant stalls & gourmet counters (`v <= -25.83`)
            1.0,
        );
        push_chain(
            &mut out,
            "ferry-nave-stalls-east-south",
            &[(118.0, -23.75), (152.0, -23.75), (189.0, -23.75)],
            7.0,
            MarketCounter,
            1,
            1.0,
        );
        // Cross-nave aisles (`>= 4.5 m` each, lighter `footway` connector weight so shoppers
        // concentrate on the main strolling lanes & stall counters without starving exterior zones).
        for (label, cu, su) in [
            ("n0", 10.0, 13.5), ("n1", 46.0, 49.5), ("n2", 83.0, 79.5),
            ("s0", 117.0, 120.5), ("s1", 154.0, 150.5), ("s2", 191.0, 187.5),
        ] {
            push_chain_with_hw(
                &mut out,
                &format!("ferry-nave-cross-{label}"),
                "footway",
                &[(su, -23.75), (su, -19.25)],
                4.5,
                CivicMarketplace,
                0,
                0.25,
            );
            push_chain_with_hw(
                &mut out,
                &format!("ferry-nave-diag-e-{label}"),
                "footway",
                &[(cu, -20.30), (su, -23.75)],
                5.0,
                CivicMarketplace,
                0,
                0.25,
            );
            push_chain_with_hw(
                &mut out,
                &format!("ferry-nave-diag-w-{label}"),
                "footway",
                &[(cu, -22.70), (su, -19.25)],
                5.0,
                CivicMarketplace,
                0,
                0.25,
            );
        }
        // West central entrance cross-passages: under `--ferry-architecture` (Sheet A-01), Left
        // (`90.39`) and Center (`99.62`, `MARKETPLACE AND FERRIES`) stay open 1F pass-throughs while
        // Right (`108.85`) holds the visible 1898 Grand Stone Staircase; when OFF, all 3 legacy portals pass.
        let active_wp: &[f64] = if fg.ferry_arch { &wp[..2] } else { &wp[..] };
        for (k, &pu) in active_wp.iter().enumerate() {
            push_chain(
                &mut out,
                &format!("ferry-portal-west-{k}"),
                &[(pu, -20.30), (pu, 11.4)],
                6.0,
                CivicMarketplace,
                0,
                0.85,
            );
        }
        // Central crossing fan linking active west portals (`v = -20.30`) to east bay portals (`v = -22.70`).
        let mut fan = vec![
            ("c0", (wp[0], -20.30), (ep[1], -22.70)),
            ("c1", (wp[1], -20.30), (ep[1], -22.70)),
            ("c2", (wp[1], -20.30), (ep[2], -22.70)),
        ];
        if !fg.ferry_arch {
            fan.push(("c3", (wp[2], -20.30), (ep[2], -22.70)));
        }
        for (label, a, b) in fan {
            push_chain(&mut out, &format!("ferry-crossing-fan-{label}"), &[a, b], 5.0, CivicMarketplace, 0, 0.90);
        }
        // East bayfront cross-passages through the 2 café-clear central bay portals (`95.91, 104.84`).
        push_chain(
            &mut out,
            "ferry-portal-east-0",
            &[(ep[1], -52.45), (ep[1], -22.70)],
            6.0,
            CivicMarketplace,
            0,
            0.85,
        );
        push_chain(
            &mut out,
            "ferry-portal-east-1",
            &[(103.6, -52.45), (ep[2], -47.2), (ep[2], -22.70)],
            6.0,
            CivicMarketplace,
            0,
            0.85,
        );

        // 5c. 2F Historic Grand Nave Mezzanine & California Great Seal Visitors (`y = base_y + 5.20 m`,
        //     `interior4` & `interior5`):
        //     - Topologically isolated elevated `MezzanineGallery` network (`deck_height_m = 5.20`).
        //     - Central Mosaic Plaza perimeter paths (`v = -17.40` West & `-25.60` East) ring the
        //       `r = 2.80 m` California Great Seal medallion at `(100.40, -21.50)` so visitors pause
        //       to admire/photograph it without ever standing on top of the medallion.
        //     - North & South glass-balustrade viewing galleries (`u = 87.05` & `113.75`) where
        //       visitors overlook the sunlit 1F Great Nave below.
        //     - Outer office-door promenades (`v = -15.66` & `-27.34`) past the honey-oak Port of SF
        //       doors (`u = 89.34, 104.08`), connected to the side balconies and twin 2F bridges.
        const MEZZ_Y: f32 = 5.20;
        push_chain_full(
            &mut out,
            "ferry-2f-plaza-west-seal",
            "pedestrian",
            &[(87.05, -15.66), (93.80, -17.40), (100.40, -17.40), (107.00, -17.40), (113.75, -15.66)],
            6.5,
            MezzanineGallery,
            1, // +normal faces east (-v) directly toward the California Great Seal medallion
            0.0,
            0.95,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-plaza-east-seal",
            "pedestrian",
            &[(87.05, -27.34), (93.80, -25.60), (100.40, -25.60), (107.00, -25.60), (113.75, -27.34)],
            6.5,
            MezzanineGallery,
            -1, // -normal faces west (+v) directly toward the California Great Seal medallion
            0.0,
            0.95,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-balustrade-south",
            "pedestrian",
            &[(113.75, -27.34), (113.75, -21.50), (113.75, -15.66)],
            5.8,
            MezzanineGallery,
            1, // path along +v -> +normal faces south (+u) over the glass balustrade onto 1F
            0.0,
            1.0,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-balustrade-north",
            "pedestrian",
            &[(87.05, -27.34), (87.05, -21.50), (87.05, -15.66)],
            5.8,
            MezzanineGallery,
            -1, // path along +v -> -normal faces north (-u) over the glass balustrade onto 1F
            0.0,
            0.75,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-plaza-doors-west",
            "pedestrian",
            &[(87.05, -15.66), (100.40, -15.66), (113.75, -15.66)],
            6.5,
            MezzanineGallery,
            -1, // faces west (+v) toward Port of SF oak office doors
            0.0,
            0.55,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-plaza-doors-east",
            "pedestrian",
            &[(87.05, -27.34), (100.40, -27.34), (113.75, -27.34)],
            6.5,
            MezzanineGallery,
            1, // faces east (-v) toward Port of SF oak office doors
            0.0,
            0.55,
            MEZZ_Y,
        );
        // Side balconies (`v = -15.66` West & `-27.34` East) and twin 2F bridges (`u = 45.14`, `155.67`).
        push_chain_full(
            &mut out,
            "ferry-2f-balcony-west-n",
            "footway",
            &[(45.14, -15.66), (87.05, -15.66)],
            8.0,
            MezzanineGallery,
            1, // faces east over side balcony balustrade into north triple-height light well
            0.0,
            0.16,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-balcony-west-s",
            "footway",
            &[(113.75, -15.66), (155.67, -15.66)],
            8.0,
            MezzanineGallery,
            1,
            0.0,
            0.16,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-balcony-east-n",
            "footway",
            &[(45.14, -27.34), (87.05, -27.34)],
            8.0,
            MezzanineGallery,
            -1, // faces west over side balcony balustrade into north triple-height light well
            0.0,
            0.16,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-balcony-east-s",
            "footway",
            &[(113.75, -27.34), (155.67, -27.34)],
            8.0,
            MezzanineGallery,
            -1,
            0.0,
            0.16,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-bridge-north",
            "footway",
            &[(45.14, -27.34), (45.14, -15.66)],
            5.8,
            MezzanineGallery,
            1, // faces south down the sunlit north light well
            0.0,
            0.25,
            MEZZ_Y,
        );
        push_chain_full(
            &mut out,
            "ferry-2f-bridge-south",
            "footway",
            &[(155.67, -27.34), (155.67, -15.66)],
            5.8,
            MezzanineGallery,
            -1, // faces north toward the Central Mosaic Plaza & sunlit south light well
            0.0,
            0.30,
            MEZZ_Y,
        );
    }
    // 6. Harry Bridges Plaza pedestrian promenade spine (`v = 52.0`, centered cleanly between
    //    crosswalk guide rails at `50.2` and wayfinding pylons / beacons / benches at `>= 53.5`),
    //    west-plaza loop behind the twin beacons (`v = 63.8`, clearing plinths `<= 61.95` and
    //    curved bollards `>= 65.8`), and central crosswalk spine (`u = 101.20`).
    push_chain(
        &mut out,
        "harry-bridges-plaza-spine",
        &[(46.0, 52.0), (mid_cross_u, 52.0), (154.0, 52.0)],
        8.5,
        CivicMarketplace,
        1, // faces east toward the Ferry Building clock tower & pavilion
        0.55,
    );
    push_chain(
        &mut out,
        "harry-bridges-plaza-west",
        &[(73.0, 63.8), (mid_cross_u, 63.8), (127.0, 63.8)],
        8.0,
        CivicMarketplace,
        1,
        0.45,
    );
    push_chain(
        &mut out,
        "harry-bridges-plaza-cross",
        &[(mid_cross_u, 47.0), (mid_cross_u, 52.0), (mid_cross_u, 63.8), (mid_cross_u, 68.0)],
        5.0,
        CivicMarketplace,
        0,
        0.50,
    );
    out
}

fn daily_walk_map(ground: &Ground, places: Option<Arc<eo_data::places::PlaceIndex>>) -> eo_sim::navigation::WalkMap {
    use eo_sim::navigation::{Action, Stop, WalkMap};
    let mut map = WalkMap::default();
    map.places = places;
    if let Ground::Street(street) = ground {
        let street = street.clone();
        let surface = street.clone();
        map.pavement = Some(Arc::new(move |p| !matches!(surface.paved_layer_at(p[0],p[1]),
            Some(eo_street::Layer::Carriageway | eo_street::Layer::CurbFace | eo_street::Layer::Marking))));
        map.blocked = Some(Arc::new(move |p| street.buildings.contains(p[0], p[1])));
    }
    for ring in eo_street::ground_openings() {
        map.add_opening(&ring);
    }
    if let Ok(survey) = eo_props::furniture::data::FurnitureJs::load()
        && let Some(stops) = survey.street_points.features.get("busStop")
    {
        for p in stops.xz.chunks_exact(2) {
            map.add_stop(Stop { at: [p[0], p[1]], action: Action::Transit, hours: [0.,24.] });
        }
    }
    map
}

fn subway_opening_zones() -> &'static [SubwayOpeningZone] {
    static ZONES: std::sync::OnceLock<Vec<SubwayOpeningZone>> = std::sync::OnceLock::new();
    if !eo_landmarks::features::subway() {
        return &[];
    }
    ZONES
        .get_or_init(|| {
            eo_landmarks::subway_deck::all_opening_rings()
                .unwrap_or_default()
                .into_iter()
                .filter_map(SubwayOpeningZone::from_ring)
                .collect()
        })
        .as_slice()
}

fn deflect_xz_around_zones(
    zones: &[SubwayOpeningZone],
    x: f64,
    z: f64,
    margin: f64,
    blocked: &dyn Fn(f64, f64) -> bool,
    eligible: impl FnOnce() -> bool,
) -> Option<[f64; 2]> {
    // No displacement is possible before the first overlapping box. Delay
    // street height and interior lookups until a box actually reaches us.
    let first = zones.iter().position(|zone| zone.near_aabb(x, z, margin))?;
    if !eligible() {
        return None;
    }
    let mut cur = [x, z];
    let mut moved = false;
    // A push may enter an earlier zone, so the second pass starts at zero.
    for candidates in [&zones[first..], zones] {
        let mut pass_moved = false;
        for zone in candidates {
            if let Some(next) = zone.deflect_point(cur[0], cur[1], margin, blocked) {
                cur = next;
                moved = true;
                pass_moved = true;
            }
        }
        if !pass_moved {
            break;
        }
    }
    moved.then_some(cur)
}

fn building_blocker<'a>(ground: &'a Ground, open_arcades: Option<&'a eo_agents::feed::Plazas>) -> impl Fn(f64, f64) -> bool + 'a {
    move |x: f64, z: f64| match ground {
        Ground::Street(sw) => sw.buildings.contains(x, z) && !open_arcades.is_some_and(|a| a.contains(x, z)),
        _ => false,
    }
}

fn deflect_frame_layer(
    frame: &mut eo_sim::world::Frame,
    zones: &[SubwayOpeningZone],
    margin: f64,
    ground: &Ground,
    open_arcades: Option<&eo_agents::feed::Plazas>,
    elevated_only: bool,
) {
    if zones.is_empty() {
        return;
    }
    let ground_blocked = building_blocker(ground, open_arcades);
    let no_blocked = |_: f64, _: f64| false;
    let blocked: &dyn Fn(f64, f64) -> bool = if elevated_only { &no_blocked } else { &ground_blocked };
    for r in &mut frame.regions {
        let [ox, oz] = r.origin;
        for w in &mut r.walkers {
            if !w.pos[0].is_finite() || !w.pos[2].is_finite() {
                continue;
            }
            let is_elevated = eo_sim::output::level_of_flags(w.flags) > 0;
            if is_elevated != elevated_only {
                continue;
            }
            let (wx, wz) = (ox + f64::from(w.pos[0]), oz + f64::from(w.pos[2]));
            let exterior = || !r.npc_rich.iter().any(|nr| nr.walker_id == w.id && nr.interior_y.is_finite());
            if let Some([nx, nz]) = deflect_xz_around_zones(zones, wx, wz, margin, blocked, exterior) {
                w.pos[0] = (nx - ox) as f32;
                w.pos[2] = (nz - oz) as f32;
            }
        }
    }
    if elevated_only {
        return;
    }
    for c in &mut frame.corridor {
        if c.kind < eo_sim::output::KIND_WALKER_BASE || !c.pos[0].is_finite() || !c.pos[2].is_finite() {
            continue;
        }
        if let Some([nx, nz]) = deflect_xz_around_zones(zones, f64::from(c.pos[0]), f64::from(c.pos[2]), margin, blocked, || true) {
            c.pos[0] = nx as f32;
            c.pos[2] = nz as f32;
            c.pos[1] = ground.y(nx, nz) as f32;
        }
    }
}

fn deflect_frame_with_zones(frame: &mut eo_sim::world::Frame, zones: &[SubwayOpeningZone], margin: f64, ground: &Ground) {
    deflect_frame_layer(frame, zones, margin, ground, None, false);
}

fn deflect_frame_around_subway_openings(
    frame: &mut eo_sim::world::Frame,
    ground: &Ground,
    open_arcades: Option<&eo_agents::feed::Plazas>,
) {
    deflect_frame_layer(frame, subway_opening_zones(), SUBWAY_WELL_PRE_MARGIN_M, ground, open_arcades, false);
    deflect_frame_layer(frame, corridor_arch_obstacle_zones(), CORRIDOR_OBSTACLE_PRE_MARGIN_M, ground, open_arcades, false);
    deflect_frame_layer(frame, corridor_cafe_obstacle_zones(), CORRIDOR_OBSTACLE_PRE_MARGIN_M, ground, open_arcades, false);
    deflect_frame_layer(frame, ferry_mezzanine_obstacle_zones(), CORRIDOR_OBSTACLE_PRE_MARGIN_M, ground, open_arcades, true);
}

#[allow(clippy::too_many_arguments)]
fn clamp_fed_output_with_surfaces_layer(
    agents: &mut Arc<Vec<GpuAgent>>,
    walkers: &mut [eo_agents::feed::WalkerSlot],
    hero: &mut Option<Arc<eo_agents::HeroFrameOutput>>,
    lib: Option<&Library>,
    ground: &Ground,
    plazas: Option<&eo_agents::feed::Plazas>,
    open_arcades: Option<&eo_agents::feed::Plazas>,
    decks: Option<&eo_agents::feed::Decks>,
    bridge_walk: Option<&eo_agents::feed::Decks>,
    zones: &[SubwayOpeningZone],
    margin: f64,
    elevated_only: bool,
) {
    if zones.is_empty() || agents.is_empty() {
        return;
    }
    let ground_blocked = building_blocker(ground, open_arcades);
    let no_blocked = |_: f64, _: f64| false;
    let blocked: &dyn Fn(f64, f64) -> bool = if elevated_only { &no_blocked } else { &ground_blocked };
    let is_exterior_walker_or_dog = |a: &GpuAgent| -> bool {
        if a.flags & eo_agents::AGENT_PLAYER != 0 {
            return false;
        }
        match lib.and_then(|l| l.models.get(a.model as usize)) {
            Some(m) => m.class == eo_agents::CLASS_PERSON || m.class == eo_agents::CLASS_CREATURE,
            None => false,
        }
    };
    let resolve_y = |nx: f64, nz: f64, ox: f64, oz: f64, cur_y: f64| -> f32 {
        if elevated_only {
            decks
                .and_then(|d| d.support(nx, nz, cur_y + 0.40))
                .filter(|&top| (top - cur_y).abs() <= 0.40)
                .unwrap_or(cur_y) as f32
        } else {
            eo_agents::feed::walker_y_parts(ground, plazas, decks, bridge_walk, nx, nz, Some(([ox, oz], cur_y))) as f32
        }
    };
    let mut shifts: Vec<(usize, [f32; 3], [f32; 3])> = Vec::new();
    for (idx, a) in agents.iter().enumerate() {
        if !is_exterior_walker_or_dog(a) || !a.pos[0].is_finite() || !a.pos[2].is_finite() {
            continue;
        }
        let (wx, wz) = (f64::from(a.pos[0]), f64::from(a.pos[2]));
        let on_layer = || (f64::from(a.pos[1]) > ground.y(wx, wz) + 2.5) == elevated_only;
        if let Some([nx, nz]) = deflect_xz_around_zones(zones, wx, wz, margin, blocked, on_layer) {
            if walkers.iter().any(|s| s.index==idx && s.action.is_some()) {continue;}
            let ny = resolve_y(nx, nz, wx, wz, f64::from(a.pos[1]));
            shifts.push((idx, a.pos, [nx as f32, ny, nz as f32]));
        }
    }
    if shifts.is_empty() {
        return;
    }
    let list = Arc::make_mut(agents);
    for &(idx, _, new_pos) in &shifts {
        list[idx].pos = new_pos;
    }
    // Keep deflected pedestrians from stacking onto a neighbor's personal space along
    // an obstacle boundary (re-checked against zones & re-grounded on decks).
    let min_gap = if eo_agents::feed::personal_space() {
        eo_agents::feed::PARTY_MIN_SPACE_M.max(0.75)
    } else {
        2.0 * eo_agents::feed::BODY_RADIUS_M
    };
    for &(idx, _, _) in &shifts {
        let mut p = [f64::from(list[idx].pos[0]), f64::from(list[idx].pos[2])];
        let py = f64::from(list[idx].pos[1]);
        let mut pushed = false;
        for (j, other) in list.iter().enumerate() {
            if j == idx || !is_exterior_walker_or_dog(other) || (f64::from(other.pos[1]) - py).abs() > 1.5 {
                continue;
            }
            let (dx, dz) = (p[0] - f64::from(other.pos[0]), p[1] - f64::from(other.pos[2]));
            let d = dx.hypot(dz);
            if d < min_gap {
                let (ux, uz) = if d > 1e-4 { (dx / d, dz / d) } else { let a = (idx as f64) * 2.39996; (a.cos(), a.sin()) };
                let cand = [p[0] + ux * (min_gap - d), p[1] + uz * (min_gap - d)];
                if !blocked(cand[0], cand[1]) && !zones.iter().any(|z| z.contains_with_margin(cand[0], cand[1], margin)) {
                    p = cand;
                    pushed = true;
                }
            }
        }
        if pushed {
            let old = list[idx].pos;
            let ny = resolve_y(p[0], p[1], f64::from(old[0]), f64::from(old[2]), py);
            list[idx].pos = [p[0] as f32, ny, p[1] as f32];
        }
    }
    for slot in walkers.iter_mut() {
        if let Some(&(_, old, _)) = shifts.iter().find(|&&(idx, _, _)| idx == slot.index) {
            slot.feet = list[slot.index].pos;
            translate_held(list, slot, old);
        }
    }
    if let Some(h) = hero.as_mut() {
        let mut any_hero = false;
        for inst in &h.instances {
            let idx = inst.mesh_slice[3] as usize;
            if shifts.iter().any(|&(s_idx, _, _)| s_idx == idx) {
                any_hero = true;
                break;
            }
        }
        if any_hero {
            let hm = Arc::make_mut(h);
            for inst in &mut hm.instances {
                let idx = inst.mesh_slice[3] as usize;
                if shifts.iter().any(|&(s_idx, _, _)| s_idx == idx) {
                    // Neighbour separation may have moved the walker a second
                    // time. Raster, RT and shadows need the same final root.
                    inst.pos_scale[..3].copy_from_slice(&list[idx].pos);
                }
            }
        }
    }
}

fn clamp_fed_output_with_zones(
    agents: &mut Arc<Vec<GpuAgent>>,
    walkers: &mut [eo_agents::feed::WalkerSlot],
    hero: &mut Option<Arc<eo_agents::HeroFrameOutput>>,
    lib: Option<&Library>,
    ground: &Ground,
    zones: &[SubwayOpeningZone],
    margin: f64,
) {
    clamp_fed_output_with_surfaces_layer(agents, walkers, hero, lib, ground, None, None, None, None, zones, margin, false);
}

#[allow(clippy::too_many_arguments)]
fn clamp_posed_walkers_around_subway_openings(
    agents: &mut [GpuAgent],
    walkers: &[eo_agents::feed::WalkerSlot],
    ground: &Ground,
    plazas: Option<&eo_agents::feed::Plazas>,
    open_arcades: Option<&eo_agents::feed::Plazas>,
    decks: Option<&eo_agents::feed::Decks>,
    bridge_walk: Option<&eo_agents::feed::Decks>,
) {
    let ground_blocked = building_blocker(ground, open_arcades);
    let no_blocked = |_: f64, _: f64| false;
    for (zones, margin, elevated_only) in [
        (subway_opening_zones(), SUBWAY_WELL_CLEARANCE_M, false),
        (corridor_arch_obstacle_zones(), CORRIDOR_OBSTACLE_CLEARANCE_M, false),
        (corridor_cafe_obstacle_zones(), CORRIDOR_OBSTACLE_CLEARANCE_M, false),
        (ferry_mezzanine_obstacle_zones(), CORRIDOR_OBSTACLE_CLEARANCE_M, true),
    ] {
        if zones.is_empty() {
            continue;
        }
        let blocked: &dyn Fn(f64, f64) -> bool = if elevated_only { &no_blocked } else { &ground_blocked };
        for slot in walkers {
            if slot.action.is_some(){continue;}
            let Some(a) = agents.get_mut(slot.index) else { continue };
            if a.flags & eo_agents::AGENT_PLAYER != 0 {
                continue;
            }
            let (wx, wz) = (f64::from(a.pos[0]), f64::from(a.pos[2]));
            let on_layer = || (f64::from(a.pos[1]) > ground.y(wx, wz) + 2.5) == elevated_only;
            if let Some([nx, nz]) = deflect_xz_around_zones(zones, wx, wz, margin, blocked, on_layer) {
                let cur_y = f64::from(a.pos[1]);
                let ny = if elevated_only {
                    decks
                        .and_then(|d| d.support(nx, nz, cur_y + 0.40))
                        .filter(|&top| (top - cur_y).abs() <= 0.40)
                        .unwrap_or(cur_y) as f32
                } else {
                    eo_agents::feed::walker_y_parts(ground, plazas, decks, bridge_walk, nx, nz, Some(([wx, wz], cur_y))) as f32
                };
                let old = a.pos;
                a.pos = [nx as f32, ny, nz as f32];
                translate_held(agents, slot, old);
            }
        }
    }
}

// The vehicle filter ran first. A held object must now pass or fail
// the lens and visibility filters with its owner at the remapped index.
fn filter_carriers(
    cars: &mut dents::DentCars,
    cards: Option<&mut card_feed::Publication>,
    base: &[GpuAgent],
    out: &mut Vec<GpuAgent>,
    slots: &[eo_agents::feed::WalkerSlot],
    removed: &[usize],
    keep: impl Fn(&GpuAgent) -> bool,
) {
    let mut pairs = slots.iter().filter_map(|s| Some((s.index, s.held?.index))).peekable();
    if pairs.peek().is_none() && cards.is_none() {
        cars.filter(base, out, keep);
        return;
    }
    let remap = |i| {
        let n = removed.partition_point(|&gone| gone < i);
        (removed.get(n) != Some(&i)).then_some(i - n)
    };
    let mut visible: Vec<_> = base.iter().map(keep).collect();
    for (owner, prop) in pairs {
        if let Some(i) = remap(prop) {
            visible[i] = remap(owner).is_some_and(|o| visible[o]);
        }
    }
    if let Some(cards) = cards {
        cards.retain(&visible);
    }
    let mut mask = visible.into_iter();
    cars.filter(base, out, |_| mask.next().unwrap());
}

fn translate_held(agents: &mut [GpuAgent], owner: &eo_agents::feed::WalkerSlot, old: [f32; 3]) {
    if let Some(held) = owner.held {
        let shift = Vec3::from(agents[owner.index].pos) - Vec3::from(old);
        let prop = &mut agents[held.index];
        prop.pos = (Vec3::from(prop.pos) + shift).to_array();
    }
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

/// (`--car-body-shape`) `model`'s cabin for the physics; None with the switch off.
fn vehicle_cabin(lib: &Library, model: u32, scale: f32) -> Option<eo_player::vehicle::Cabin> {
    let c = eo_player::vehicle::body_shapes().then(|| lib.vehicle_cabin(model, scale))??;
    Some(eo_player::vehicle::Cabin { foot_y: c.foot_y, roof_y: c.roof_y, foot: c.foot, roof: c.roof, nose_y: c.nose_y })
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
                cabin: vehicle_cabin(lib, id, scale),
            });
        }
        if eo_player::vehicle::body_shapes() {
            let shaped = chassis.iter().flatten().filter(|c| matches!(c, TrafficChassis::Mesh { cabin: Some(_), .. })).count();
            eprintln!("agents: {shaped} of {} car bodies collide with a cabin of their own", chassis.iter().flatten().count());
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
        let (body, model) = AgentsJs::hinted(hint.body_name())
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

impl AgentRuntime {
    /// (`--solid-traffic`) The trains and cyclists near the player as bodies a car can hit,
    /// once a frame before the physics (`dt`: the frame, s).
    pub fn sync_moving_solids(&mut self, solids: &mut eo_player::moving_solids::MovingSolids, cw: &mut eo_player::CollisionWorld, near: glam::DVec3, dt: f64) {
        if !eo_player::moving_solids::solid_traffic() { return; }
        solids.tune(eo_assets::material_live::scoped_revision(), || {
            let mut s = crate::scoped_settings::store()?;
            s.set_drawn(eo_player::moving_solids::RECORD);
            eo_player::moving_solids::Riders::of(&s)
        });
        // the time the trains are drawn at
        let clock = if self.interp_on() { self.interp.clock() } else { None };
        let time = self.rail_view_time.or(clock).unwrap_or(self.sim_time);
        solids.sync_trains(cw, self.trains.iter().flat_map(|t| t.solid_boxes(near, time)));
        let bike = self.lib.as_deref().and_then(|l| l.meta.bicycle.as_ref()).filter(|_| self.opts.on && !self.reset_traffic && self.last.is_some());
        let (Some(bike), Some(sim)) = (bike, self.sim.as_mut()) else {
            return solids.sync_cyclists(cw, dt as f32, []);
        };
        let half_base = f64::from(bike.anchors.front_axle[2] - bike.anchors.rear_axle[2]) * 0.5;
        let frame = sim.latest();
        let (ground, structures) = (&self.ground, self.structures.as_deref());
        let rides = |kind: u16, flags: u16| kind == eo_sim::output::KIND_BICYCLE && flags & eo_sim::output::FLAG_PARKED == 0;
        let reach = |x: f64, z: f64| (x - near.x).hypot(z - near.z) < eo_player::world::STEP_RADIUS_M;
        // ids, places and heights as `sync_traffic_bodies` gives the motor vehicles theirs
        let regional = frame.regions.iter().enumerate().flat_map(|(ri, r)| r.vehicles.iter().filter_map(move |a| {
            let (x, z) = (r.origin[0] + a.pos[0] as f64, r.origin[1] + a.pos[2] as f64);
            if !rides(a.kind, a.flags) || !reach(x, z) { return None; }
            let (s, c) = (a.heading as f64).sin_cos();
            let (y, pitch) = eo_agents::feed::car_ground_on_route(ground, structures, eo_sim::output::level_of_flags(a.flags), x, z, [s, c], half_base, a.vehicle_surface_y());
            Some(eo_player::moving_solids::CyclistTarget {
                id: ((ri as u64) << 32) | u64::from(a.id), datum: Vec3::new(x as f32, y as f32, z as f32), yaw: a.heading, pitch, speed: a.speed,
            })
        }));
        let corridors = frame.corridor.iter().filter(|a| rides(a.kind, a.flags) && reach(a.pos[0].into(), a.pos[2].into())).map(|a| eo_player::moving_solids::CyclistTarget {
            id: (1 << 63) | u64::from(a.id), datum: Vec3::from(a.pos), yaw: a.heading, pitch: a.pitch, speed: a.speed,
        });
        solids.sync_cyclists(cw, dt as f32, regional.chain(corridors));
    }

    /// (`--train-boarding`) The time the trains are about to be drawn at, and
    /// their cars about `near`. The caller pins `rail_view_time` to that time, so
    /// the body aboard and the car it stands in are of one moment.
    pub fn train_cars(&self, near: glam::DVec3) -> (f64, Vec<eo_player::train_cab::CarPose>) {
        let clock = if self.interp_on() { self.interp.clock() } else { None };
        let time = clock.unwrap_or(self.sim_time);
        (time, self.trains.as_ref().map_or_else(Vec::new, |t| t.cars_about(near, time)))
    }

    /// (`--solid-traffic`) Draw the cyclists that left their route where their bodies are.
    /// After `publish_physical_poses`, which starts the list anew.
    pub fn publish_cyclists(&mut self, solids: &eo_player::moving_solids::MovingSolids, cw: &eo_player::CollisionWorld) {
        if self.reset_traffic { return; }
        self.physical_traffic.extend(solids.cyclist_poses(&cw.physics).map(|(id, p, r, v)| (id, (p, r, v))));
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
/// residents each frame: the rain (`f32` bits, 0..1), the player's feet, and
/// (`--npc-behavior`) full player kinematics `(pos, vel, look_yaw)`.
struct LifeShared {
    parked_start: Option<std::sync::Weak<eo_sim::stalls::ParkedStart>>,
    rain_bits: std::sync::atomic::AtomicU32,
    player_pos: std::sync::Mutex<Option<[f64; 3]>>,
    player_kinematics: std::sync::Mutex<Option<([f64; 3], [f64; 3], f64)>>,
    /// (`--walk-in-shops`) every shop planned so far; a simulation built anew reads them again.
    shops: std::sync::Mutex<Vec<eo_sim::venues::VenueLayout>>,
}

impl Default for LifeShared {
    fn default() -> Self {
        Self {
            parked_start: None,
            rain_bits: std::sync::atomic::AtomicU32::new(0.0f32.to_bits()),
            player_pos: std::sync::Mutex::new(None),
            player_kinematics: std::sync::Mutex::new(None),
            shops: Default::default(),
        }
    }
}

/// (`--npc-realism`) Cached physiological & wetness fields per walker key `((region << 32) | walker_id)`.
#[derive(Clone, Copy, Debug, Default)]
struct NpcRealismSnap {
    flush: f32,
    fear_terror: f32,
    sweat_exertion: f32,
    sheltered: bool,
    rain_wetness: Option<f32>,
    mouth_open_ao: f32,
}

/// (`--npc-live-motion`) Resolve fallback `(anger, valence, surprise)` overrides for
/// `SpeechVisemeTimeline::from_text` from `DialogueEvent::emotion_tag`.
fn fallback_speech_emotion(emotion_tag: &str, anger: f32, valence: f32) -> (f32, f32, f32) {
    match emotion_tag {
        "terrified_robbery" | "carjack_panic" => (anger, valence.min(-0.65), 0.85),
        "startled" | "panicked" => (anger, valence, 0.70),
        "shove_furious" | "brawl_aggressive" => (anger.max(0.85), valence.min(-0.60), 0.45),
        "whispered_911" => (anger, valence.min(-0.45), 0.35),
        "relaxed_corner_laugh" => (anger, valence.max(0.75), 0.15),
        _ => (anger, valence, 0.0),
    }
}

/// (`--npc-realism`) Pack extended bi-directional vascular response (`flush - fear_terror`)
/// and dynamic mouth-cavity AO into crowd `GpuAgent` and hero `HeroFrameOutput`.
fn apply_npc_realism_ext(
    snap: NpcRealismSnap,
    agent: Option<&mut GpuAgent>,
    hero: Option<(&mut eo_agents::HeroInstanceData, &mut [f32])>,
) {
    let vascular = (snap.flush - snap.fear_terror).clamp(-1.0, 1.0);
    if let Some(ag) = agent {
        eo_render::agents::pack_crowd_person_realism_ext(
            ag,
            vascular,
            snap.sweat_exertion,
            snap.sheltered,
            snap.rain_wetness,
            snap.mouth_open_ao,
        );
    }
    if let Some((inst, morph_weights)) = hero {
        eo_render::people_hero::pack_hero_realism_ext(
            inst,
            vascular,
            snap.sweat_exertion,
            snap.sheltered,
            snap.rain_wetness,
        );
        if snap.mouth_open_ao > 0.0 {
            let hero_slot = inst.rig_info[0] as usize;
            eo_render::people_hero::pack_hero_mouth_open(morph_weights, hero_slot, snap.mouth_open_ao);
        }
    }
}

/// Pure helper for `AgentRuntime::nearest_npc_within` (ignores corridor walkers and other-floor walkers).
fn nearest_npc_in_slots(
    walker_slots: &[eo_agents::feed::WalkerSlot],
    physical_walkers: &std::collections::HashMap<u64, eo_player::people_contact::WalkerPose>,
    drawn: &[GpuAgent],
    pos: Vec3,
    max_m: f32,
) -> Option<(u32, Vec3, f32)> {
    npcs_in_slots(walker_slots, physical_walkers, drawn, pos, max_m)
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(d, _, id, wpos)| (id, wpos, d))
}

fn npcs_in_slots(
    walker_slots: &[eo_agents::feed::WalkerSlot],
    physical_walkers: &std::collections::HashMap<u64, eo_player::people_contact::WalkerPose>,
    drawn: &[GpuAgent],
    pos: Vec3,
    max_m: f32,
) -> impl Iterator<Item = (f32, u64, u32, Vec3)> {
    walker_slots
        .iter()
        .filter_map(move |slot| {
            if slot.id >> 63 != 0 {
                return None;
            }
            let wpos = physical_walkers
                .get(&slot.id)
                .map(|p| Vec3::from_array(p.feet))
                .or_else(|| drawn.get(slot.index).map(|a| Vec3::from_array(a.pos)))
                .unwrap_or_else(|| Vec3::from_array(slot.feet));
            if (wpos.y - pos.y).abs() > 2.5 {
                return None;
            }
            let d = (wpos.x - pos.x).hypot(wpos.z - pos.z);
            (d <= max_m).then_some((d, slot.id, (slot.id & 0xffff_ffff) as u32, wpos))
        })
}

/// Pure helper for `AgentRuntime::nearest_occupied_traffic_car_within` (moving or stopped regional
/// traffic car with an NPC driver; excludes parked cars, stolen cars, corridor cars, and bicycles).
#[allow(clippy::too_many_arguments)]
fn nearest_occupied_car_in_slots(
    vehicle_slots: &[eo_agents::feed::VehicleSlot],
    physical_traffic: &eo_agents::feed::TrafficPoses,
    stolen_sim_vehicles: &std::collections::HashSet<u64>,
    drivers: &std::collections::HashMap<u64, usize>,
    drawn: &[GpuAgent],
    bike_model: Option<u32>,
    pos: Vec3,
    max_m: f32,
) -> Option<(u32, Vec3, f32)> {
    vehicle_slots
        .iter()
        .filter_map(|slot| {
            if slot.id >> 63 != 0 || stolen_sim_vehicles.contains(&slot.id) {
                return None;
            }
            let a = drawn.get(slot.index)?;
            if bike_model == Some(a.model) {
                return None;
            }
            let occupied = (a.flags & eo_render::agents::FLAG_PARKED) == 0 || drivers.contains_key(&slot.id);
            if !occupied {
                return None;
            }
            let cpos = physical_traffic
                .get(&slot.id)
                .map(|&(p, _, _)| Vec3::from_array(p))
                .unwrap_or_else(|| Vec3::from_array(a.pos));
            if (cpos.y - pos.y).abs() > 2.5 {
                return None;
            }
            let d = (cpos.x - pos.x).hypot(cpos.z - pos.z);
            (d <= max_m).then_some((d, slot.id, (slot.id & 0xffff_ffff) as u32, cpos))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(d, _, id, cpos)| (id, cpos, d))
}

/// Pure helper for commercial storefront/shopfront proximity in `PlaceIndex`.
fn nearest_commercial_place_within(
    places: &eo_data::places::PlaceIndex,
    pos: Vec3,
    max_m: f32,
    bay_market_registered: bool,
) -> Option<(u32, Vec3, f32)> {
    use eo_data::places::PlaceKind;
    let ids = places.places_in_radius(f64::from(pos.x), f64::from(pos.z), f64::from(max_m));
    ids.into_iter()
        .filter_map(|id| {
            let p = places.get(id)?;
            if !matches!(
                p.kind,
                PlaceKind::Supermarket
                    | PlaceKind::Convenience
                    | PlaceKind::Cafe
                    | PlaceKind::Restaurant
                    | PlaceKind::Bar
            ) {
                return None;
            }
            let d = (p.door.pos[0] - f64::from(pos.x)).hypot(p.door.pos[1] - f64::from(pos.z)) as f32;
            if d > max_m {
                return None;
            }
            let clean_bid = p.building_id.trim_start_matches("sf-building-");
            let resolved_id = if bay_market_registered && clean_bid == eo_sim::venues::BAY_MARKET_BUILDING_ID {
                0
            } else if bay_market_registered && p.id == 0 {
                u32::MAX
            } else {
                p.id
            };
            Some((d, resolved_id, Vec3::new(p.door.pos[0] as f32, pos.y, p.door.pos[1] as f32)))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(d, id, wpos)| (id, wpos, d))
}

/// (`--shots` `"frame": {"npc": ...}`) Lightweight per-walker metadata for framing live hero/conversing NPCs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CaptureNpcMeta {
    pub citizen_id: u32,
    pub social_state: eo_sim::output::SocialState,
    pub social_partner: u32,
    pub is_speaking: bool,
    pub partner_pos: [f64; 3],
    pub interior: bool,
}

/// (`--npc-life`) What a simulation build needs for the residents.
#[derive(Clone, Default)]
struct LifeContext {
    parked_start: Option<std::sync::Weak<eo_sim::stalls::ParkedStart>>,
    walk_map: Option<Arc<eo_sim::navigation::WalkMap>>,
    npc: crate::quality::NpcLifeOptions,
    places: Option<Arc<eo_data::places::PlaceIndex>>,
    paths: Option<eo_data::DataPaths>,
    /// 21 Beaver Street's front door (position, outward normal, floor height) when the house is loaded.
    beaver_door: Option<([f64; 2], [f64; 2], f64)>,
    /// (`--supermarket`) the walkable market's floor height when it is loaded: the residents shop in it.
    supermarket_floor: Option<f64>,
    /// The drawn hour the residents' day starts at (their routines follow the clock).
    hour: f64,
    /// Initial precipitation intensity `[0, 1]` used to warm up rain umbrellas, wetness & shelter detours.
    rain_intensity: f32,
    /// (`--npc-life` dogs) where a dog may pee (hydrants, post boxes, bike posts, bus-stop
    /// poles; world metres) and the ground it reads for SlideDown.
    dog_spots: Option<Arc<Vec<[f64; 2]>>>,
    dog_ground: Option<eo_sim::life::DogGroundFn>,
}

/// Online, the server owns all street walkers and traffic. Only the venue
/// slots registered by the loaded assets are client-side. Step them on the
/// displayed snapshot ticks and emit into the same buffer as the street.
struct RemoteVisits {
    net: eo_sim::Network,
    life: eo_sim::life::LifeSim,
    last_tick: Option<i64>,
}

impl RemoteVisits {
    fn new(paths: &eo_data::DataPaths, map: Arc<eo_sim::navigation::WalkMap>) -> anyhow::Result<Self> {
        use eo_sim::standards::{SignalTiming, Standards};
        let mut net = eo_sim::Network::new(SignalTiming::from_standards(&Standards::load(paths)?)?);
        net.walk_map = Some(map);
        let life = eo_sim::life::LifeSim::standalone_for_network(19, &net, false, false, true, false);
        Ok(Self { net, life, last_tick: None })
    }

    fn append(&mut self, frame: &mut eo_sim::world::Frame, focus: [f64; 2], hour: f64) {
        use eo_sim::{consts::FIXED_STEP_S, world::MAX_STEPS_PER_ADVANCE};
        let Some(buf) = frame.regions.first_mut() else { return };
        let tick = (frame.time / FIXED_STEP_S).floor() as i64;
        let last = self.last_tick.unwrap_or(tick - 1);
        if tick > last {
            if let Err(e) = crate::subway_life::destinations::register(&self.net, focus) {
                eprintln!("station circulation unavailable: {e}");
            }
            let fleet = eo_sim::vehicles::Fleet::default();
            for t in last.max(tick - i64::from(MAX_STEPS_PER_ADVANCE)) + 1..=tick {
                self.life.step(&self.net, &fleet, focus, hour, t as f64 * FIXED_STEP_S, FIXED_STEP_S, &[]);
            }
            self.last_tick = Some(tick);
        }
        self.life.write_output(buf, buf.origin);
    }
}

pub struct AgentRuntime {
    /// (a clip) who the whole camera path leaves out; None for stills and play.
    pub(crate) shot_crowd: Option<eo_agents::attached::ShotCrowd>,
    /// (`--train-boarding`) where the player stands aboard a train: riders give way.
    pub(crate) give_way_at: Option<glam::Vec3>,
    /// (`--platform-riders`) who was about the eye where it started
    eye_start: eo_agents::attached::EyeStart,
    remote_visits: Option<RemoteVisits>,
    walk_map: Option<Arc<eo_sim::navigation::WalkMap>>,
    pub(crate) trains: Option<crate::trains::Network>,
    pub(crate) rail_view_time: Option<f64>,
    pub opts: AgentOpts,
    pub driver_eye: Option<Vec3>,
    drivers: std::collections::HashMap<u64, usize>,
    exiting_driver: Option<(u64, [f64;3])>,
    // Keep the last pose until the asynchronous feed has the standing person.
    driver_pose: Option<(u64, GpuAgent, f64)>,
    /// People on local animation tracks share the player contact pass.
    rail_anchors: Arc<Vec<eo_sim::activities::Attachment>>,
    traffic_obstacle: Option<TrafficObstacle>,
    on_foot_player: Option<TrafficObstacle>,
    /// The player sits at a wheel (`set_player_entry`): the mirrors show what is behind.
    player_at_wheel: bool,
    /// The player's other cars (left or placed): traffic sees one player obstacle, so these go
    /// with the observed chassis.
    left_cars: Vec<eo_sim::vehicles::TrafficObservation>,
    /// Someone plays: the crowd meets a player, wherever they stand (a station, an upper floor),
    /// and no one is left out of the picture but who is in the lens. False for a still or a film
    /// camera, before which no one stands.
    played: bool,
    pub lib: Option<Arc<Library>>,
    /// What `lib` was loaded from (None until the load starts; remote and test runtimes too).
    pub(crate) recipe: Option<LibraryRecipe>,
    traffic_models: Option<TrafficModels>,
    lib_rx: Option<Receiver<Result<(Library, TrafficModels, Option<String>, Option<crate::trains::Network>), String>>>,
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
    footing: Option<crate::corridor_life::FootingPrefetch>,
    ground: Ground,
    /// the grade-separated roads beside the ground (`--structures`), handed to the feed.
    structures: Option<Arc<eo_structures::StructureWorld>>,
    pub(crate) physical_traffic: eo_agents::feed::TrafficPoses,
    /// (`--walk-in-vehicles`) the vehicle with open doors, and each doorway's opening.
    pub(crate) walk_doors: Option<(u64, [f32; 4])>,
    /// (`--crash-drive`) The cars a crash stopped in the road: their hazards flash.
    wrecks: Vec<u64>,
    /// (`--car-wreck-cleanup`) where each wreck not yet cleared was last.
    wreck_places: std::collections::BTreeMap<u64, Vec3>,
    vehicle_slots: Vec<eo_agents::feed::VehicleSlot>,
    /// (`--car-damage`) the drawn cars' crash marks, by draw instance (`publish_damage`).
    pub damage_marks: Vec<eo_agents::feed::DamageMark>,
    /// (`--car-damage`) the dented cars drawn and their blocks of cage offsets (agents/dents.rs).
    dent_cars: dents::DentCars,
    /// (`at.object/car/<id>`) The cars with a dirt and an age of their own.
    one_car: one_car::OneCar,
    /// (`--car-damage`) the cars in `extras` a damage record may name: (its key, its place, its model).
    pub dent_extras: Vec<(u64, usize, u32)>,
    traffic_observations: Option<Vec<eo_sim::vehicles::TrafficObservation>>,
    model_footprints: Arc<FootprintSlot>,
    pub(crate) walker_selection: Option<WalkerSelection>,
    /// Explicit portrait shots use the camera-driven gallery.
    portrait_gallery: bool,
    local_cast: Option<Arc<[u64]>>,
    walker_slots: Vec<eo_agents::feed::WalkerSlot>,
    dog_slots: Vec<eo_agents::feed::DogSlot>,
    /// (`--npc-life` dogs) the dogs the feed drew last, with their clips (audio.rs plays their sounds).
    pub dog_sounds: Vec<eo_agents::feed::DogSound>,
    physical_walkers: std::collections::HashMap<u64, eo_player::people_contact::WalkerPose>,
    /// (`--struck-joints`) those of them whom a car knocked down (agents/struck.rs).
    struck: struck::StruckPeople,
    physical_dogs: std::collections::HashMap<u64, eo_player::dog_contact::DogPose>,
    posed_agents: Vec<GpuAgent>,
    vehicle_ground: Option<vehicle_ground_evidence::Evidence>,
    vehicle_ground_armed: bool,
    player_car_proof: Option<(u64, usize)>,
    reset_traffic: bool,
    reset_gpu_history: bool,
    reset_walkers: bool,
    reset_dogs: bool,
    last: Option<Arc<Vec<GpuAgent>>>,
    /// (`--no-agent-interp`: `last`, the newest whole step) the feed's builds drawn at the
    /// display time (eo-agents interp.rs), and the list drawn this frame.
    interp: eo_agents::interp::MotionInterp,
    interp_drawn: Vec<GpuAgent>,
    /// (`--npc-hero`) the feed's latest near-field hero output (None without it).
    last_hero: Option<Arc<eo_agents::HeroFrameOutput>>,
    portrait_budget: PortraitBudget,
    last_portrait_log: Option<(f64, PortraitLogState)>,
    /// (`--npc-hero`) the hero renderer holds `last_hero`'s frame: a pump with no new one
    /// writes only the list (the heroes' bones and weights are as they were).
    hero_on_gpu: bool,
    /// Pose the player with other visible characters.
    player_hero_input: Option<eo_agents::feed::PlayerHeroInput>,
    placed: placed::Placements,
    last_steps: u64,
    last_corridor_steps: u64,
    scratch: Vec<GpuAgent>,
    /// (live editor) the paint edits, `paint.<body>`
    live_paint: live_paint::LivePaint,
    /// The cars' parts in the finishes chosen by hand.
    car_parts: car_parts::CarParts,
    bus_livery: bus_livery::BusLivery,
    /// Instances the caller adds this frame (the player and the player's car).
    pub extras: Vec<GpuAgent>,
    /// Extra scripted people pushed per frame (e.g. Embarcadero commuters from `SubwayLife`).
    extra_people: Vec<GpuAgent>,
    /// (`--car-openings`) the open doors' poses of the drawn cars (car_access.rs).
    pub(super) opening_rows: Vec<[f32; 4]>,
    /// (`--car-hud`) the driven car's centre screen this frame (ui.rs `car_screen_rows`).
    pub(super) screen_rows: Vec<[f32; 4]>,
    /// (a clip) its own people and animals, drawn whatever the simulation does.
    clip_extras: Vec<GpuAgent>,
    pub(super) hero_rows: Vec<[f32; 4]>,
    workshop_pose: Option<eo_agents::library::local_coupe::instruments::Pose>,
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
    /// The post number of the newest frame handed to the feed, and of the frame the build
    /// taken last was made from (`feed_caught_up`).
    feed_posted: u64,
    feed_taken: u64,
    capture_feed_timeout: Option<std::time::Duration>,
    /// `--crowd`: cuts made (the capture JSON reports them).
    pub cuts: u64,
    /// `--crowd`: the paved plazas (set by the simulation's builder, handed to the feed).
    plazas: Arc<std::sync::Mutex<Option<Arc<eo_agents::feed::Plazas>>>>,
    /// `--crowd`: covered open arcade/gallery footprints inside building rings (handed to the feed).
    open_arcades: Option<Arc<eo_agents::feed::Plazas>>,
    /// `--crowd`: the landmarks' walkable paving (handed to the feed).
    decks: Option<Arc<eo_agents::feed::Decks>>,
    crowd_walls: Option<Arc<[eo_agents::feed::PavilionWall]>>,
    pub(crate) water_life: Option<crate::water_life::WaterLife>,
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
    /// (`--pigeons`, `--crows`) the habitat sources (taken at start), the built habitats
    /// (kept across simulation rebuilds), and the flocks' input handle.
    habitat_src: Option<Arc<crate::fauna::HabitatSources>>,
    habitat: Option<Arc<eo_sim::fauna::Habitat>>,
    crow_habitat: Option<Arc<eo_sim::fauna::Habitat>>,
    fauna: Option<eo_sim::fauna::FaunaHandle>,
    /// Pedestrian contact in interactive play.
    pub npc_interact: bool,
    /// Full feed IDs until the simulation and asynchronous draw feed both retire the car.
    stolen_sim_vehicles: std::collections::HashSet<u64>,
    /// (`--npc-behavior`) Previous player position & timestamp for computing player velocity.
    last_player_kinematics: Option<([f64; 3], Instant)>,
    /// (`--npc-voice`) Latest 60 Hz audio-synced visemes pushed by `AudioRuntime::frame`, keyed by `citizen_id`.
    audio_visemes: std::collections::HashMap<u32, eo_agents::morphs::SpeechVisemeInput>,
    /// (`--npc-live-motion`) Cached text-to-viseme fallback timelines keyed by `utterance_id` (headless `--shots` & non-voice runs).
    dialogue_timelines: std::collections::HashMap<u64, (f64, eo_agents::morphs::SpeechVisemeTimeline)>,
    /// (`--npc-realism`) Latest per-walker physiological & wetness snapshot keyed by `((region << 32) | walker_id)`.
    npc_realism_cache: std::collections::HashMap<u64, NpcRealismSnap>,
    /// (`--shots`) Latest per-walker resident social/speech metadata for `frame_npc`.
    capture_npc_meta: std::collections::HashMap<u64, CaptureNpcMeta>,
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
        cfg.traffic = Some(eo_sim::region::TrafficDensity { scenic: BUSY_STREETS.load(std::sync::atomic::Ordering::Relaxed), ..eo_sim::region::TrafficDensity::standard(hour.rem_euclid(24.0)) });
    }
    cfg.vehicle_pool *= n;
    if let People::Bubble(b) = &mut cfg.people {
        b.max_bodies *= n;
    }
    if let Some(hour) = crowd {
        cfg.hour = hour.rem_euclid(24.0);
        cfg.crowd = Some(eo_sim::consts::CrowdDensity { evening: PEOPLE_EVENING.load(std::sync::atomic::Ordering::Relaxed), ..eo_sim::consts::CrowdDensity::standard(n as f64) }); // (`--people-evening`)
        if let Some(c) = cfg.crowd.as_mut() {
            c.busy = BUSY_STREETS.load(std::sync::atomic::Ordering::Relaxed); // (`--busy-streets`)
        }
        cfg.groups = people_groups(); // (`--people-groups`) the groups keep together
        cfg.windows = PEOPLE_WINDOWS.load(std::sync::atomic::Ordering::Relaxed); // (`--people-windows`) browsing at shop windows only
        cfg.stagger = PEOPLE_STAGGER.load(std::sync::atomic::Ordering::Relaxed); // (`--people-stagger`) the groups' lines turned
        cfg.loose = PEOPLE_LOOSE.load(std::sync::atomic::Ordering::Relaxed); // (`--people-loose`)
        cfg.bikes = BUSY_STREETS.load(std::sync::atomic::Ordering::Relaxed); // (`--busy-streets`)
    }
    cfg.incidents.incidents = TRAFFIC_INCIDENTS.load(std::sync::atomic::Ordering::Relaxed);
    cfg.incidents.emergencies = TRAFFIC_EMERGENCIES.load(std::sync::atomic::Ordering::Relaxed);
    cfg.incidents.injury_fx = INJURY_FX.load(std::sync::atomic::Ordering::Relaxed);
    // (`--npc-life` / `--npc-behavior` / `--npc-stories`) the residents' parts; all off without them.
    cfg.npc_routines = npc.routines;
    cfg.npc_dogs = npc.dogs(); // (`--npc-life`, `--no-npc-dogs`) the dogs' actions
    cfg.npc_vehicles = npc.vehicles;
    cfg.npc_social = npc.social;
    cfg.npc_behavior = npc.behavior;
    cfg.npc_stories = npc.stories;
    cfg.npc_raw_dialogue = npc.raw_dialogue;
    eo_sim::region::WALKER_MANNERS.store(eo_agents::alive::on(), std::sync::atomic::Ordering::Relaxed);
    cfg.joggers = eo_agents::motion::realistic_gait() || eo_agents::npc_gait::enabled();
    cfg
}

fn set_shot_walker_pool(cfg: &mut RegionConfig, limit: usize) {
    if let People::Bubble(b) = &mut cfg.people {
        b.max_bodies = limit;
    }
    if let Some(crowd) = &mut cfg.crowd {
        crowd.max_bodies = limit;
    }
}

// A parked slot's authored coordinates survive ring sorting and tile recooks.
// The upper bits separate parking slots, regional traffic and corridor traffic.
pub(crate) fn parked_id(instance: &GpuAgent) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    instance.pos.map(f32::to_bits).hash(&mut hash);
    (1 << 62) | (hash.finish() & ((1 << 62) - 1))
}

// Regional and corridor fleets allocate IDs anew each simulation; the parked coordinate
// hashes and the player's own (including adopted) car keys survive the replacement.
fn ambient_vehicle_key(key: u64) -> bool {
    key < eo_player::damage::PLAYER_KEY || key >> 32 == 1 << 31
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PortraitHeldState {
    kind: eo_sim::output::HeldPropKind,
    hand: &'static str,
    grip_eligible: bool,
    // None, zero, partial, or full contribution. Continuous float changes
    // retain the normal one-second throttle.
    origin_state: Option<u8>,
    transition_settled: Option<bool>,
    transition_candidate: Option<bool>,
}

impl PortraitHeldState {
    fn new(emitted: eo_agents::feed::PortraitHeld) -> Self {
        let e = emitted.emission;
        Self {
            kind: emitted.item.kind,
            hand: e.hand,
            grip_eligible: e.grip_eligible,
            origin_state: e.origin_weight.map(|w| if w == 0. { 0 } else if w == 1. { 2 } else { 1 }),
            transition_settled: e.transition_settled,
            transition_candidate: e.transition_candidate,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PortraitLogState {
    walker_id: Option<u64>,
    city: bool,
    uploaded: bool,
    pose_status: &'static str,
    held_status: &'static str,
    held: Option<PortraitHeldState>,
}

fn portrait_log_due(previous: Option<(f64, PortraitLogState)>, time: f64, state: PortraitLogState) -> bool {
    previous.is_none_or(|(last, previous)| !(0.0..1.0).contains(&(time - last)) || previous != state)
}

type PortraitHandRows = [[[f32; 4]; 3]; 2];

fn valid_portrait_skin_matrix(rows: [[f32; 4]; 3]) -> bool {
    use glam::Vec4;
    let matrix = rows.map(Vec4::from_array);
    let axes = matrix.map(|r| r.truncate());
    matrix.iter().all(|r| r.is_finite())
        && axes.iter().all(|a| (a.length_squared() - 1.).abs() <= 0.001)
        && (axes[0].cross(axes[1]).dot(axes[2]) - 1.).abs() <= 0.001
}

/// Accept only the complete, matching upload witness and a known on-camera
/// body and head. Frustum eligibility is conservative, without depth results.
fn portrait_hand_rows(
    row: Option<&serde_json::Value>, slot: u32, inst: &eo_agents::HeroInstanceData, model: u32,
) -> Result<PortraitHandRows, &'static str> {
    use serde_json::json;
    let row = row.ok_or("missing_draw_row")?;
    let live_tier = row["lod"] == 0 || (row["lod"] == 1 && row["reduced_live_mesh"] == true);
    if row["slot"] != slot || row["model"] != model || !live_tier
        || row["agent_index"] != inst.mesh_slice[3] || row["pose_slot"] != inst.rig_info[0]
        || row["joints"] != inst.rig_info[1] || row["mesh_slice"] != json!(inst.mesh_slice)
        || row["position_scale"] != json!(inst.pos_scale)
        || inst.rig_info[1] as usize != eo_agents::pose_pool::LIVE_POSE_JOINTS
        || inst.rig_info[0] as usize >= eo_agents::HERO_MAX_SLOTS
        || !inst.pos_scale.iter().all(|v| v.is_finite()) || inst.pos_scale[3] <= 0.
        || !glam::Quat::from_array(inst.rot).is_normalized()
    {
        return Err("draw_row_mismatch");
    }
    if row["complete_pose"] != true {
        return Err("incomplete_pose");
    }
    match row["pose_status"].as_str() {
        Some("complete") => {}
        Some("velocity_mirror_unavailable") => return Err("velocity_mirror_unavailable"),
        Some("pose_mismatch") => return Err("pose_mismatch"),
        _ => return Err("unknown_pose_status"),
    }
    let pose = row["pose_upload"].as_object().ok_or("missing_pose_upload")?;
    let rows: PortraitHandRows = serde_json::from_value(
        pose.get("hand_skin_rows").ok_or("missing_hand_rows")?.clone()
    ).map_err(|_| "invalid_hand_rows")?;
    if !rows.into_iter().all(valid_portrait_skin_matrix) {
        return Err("invalid_hand_rows");
    }
    match (row["body_in_frustum"].as_bool(), row["head_in_frustum"].as_bool()) {
        (Some(true), Some(true)) => Ok(rows),
        (Some(false), _) | (_, Some(false)) => Err("outside_frustum"),
        _ => Err("unknown_frustum"),
    }
}

/// Reconstruct the fitted joint from the actual skin rows using the same
/// rest-point, instance-scale and world-transform convention as the pose pool.
fn portrait_uploaded_wrist(
    hand: &str, rows: &PortraitHandRows, bind: &[[f32; 3]], hero: &eo_agents::HeroInstanceData,
) -> Option<(usize, Vec3)> {
    use eo_agents::pose_pool::{J_L_HAND, J_R_HAND, LIVE_POSE_JOINTS};
    use glam::{Quat, Vec4};
    let (index, joint) = match hand {
        "left" => (0, J_L_HAND),
        "right" => (1, J_R_HAND),
        _ => return None,
    };
    if hero.rig_info[1] as usize != LIVE_POSE_JOINTS || bind.len() != LIVE_POSE_JOINTS {
        return None;
    }
    let scale = hero.pos_scale[3];
    let q = Quat::from_array(hero.rot);
    if !scale.is_finite() || scale <= 0. || !q.is_normalized() {
        return None;
    }
    let point = Vec3::from(bind[joint]).extend(1.);
    // The live palette uses rigid skin matrices. Reject degenerate or
    // malformed rows even when their particular rest-point happens to match.
    if !point.is_finite() || !valid_portrait_skin_matrix(rows[index]) {
        return None;
    }
    let matrix = rows[index].map(Vec4::from_array);
    let local = Vec3::new(matrix[0].dot(point), matrix[1].dot(point), matrix[2].dot(point));
    let wrist = Vec3::from_slice(&hero.pos_scale) + q * (local * scale);
    wrist.is_finite().then_some((joint, wrist))
}

/// Validate the same publication's actual hand-socket item against the
/// prefix written to the GPU. Pose/attachment checks describe submitted
/// records and do not establish prop visibility or finger clearance.
fn portrait_held(
    p: &eo_agents::feed::PortraitFeed, slots: &[eo_agents::feed::WalkerSlot],
    lib: &Library, source: &[GpuAgent], uploaded: &[GpuAgent],
    model: u32, hero: &eo_agents::HeroInstanceData, bind: &[[f32; 3]], hand_rows: &PortraitHandRows,
) -> Option<serde_json::Value> {
    use eo_sim::output::HeldPropKind;
    use glam::Quat;
    let emitted = p.held?;
    let owner = slots.get(emitted.owner_slot)?;
    let i = p.agent_index?;
    let held = owner.held?;
    let item = emitted.item;
    let emission = emitted.emission;
    if owner.id != p.walker_id? || owner.index != i || hero.mesh_slice[3] as usize != i
        || held.index == i || !held.live || !item.live
        || held.kind != item.kind || held.index != item.index
        || held.kind == HeldPropKind::ShoppingCart
    {
        return None;
    }
    let slot = eo_agents::props::prop_slot(held.kind)?;
    let expected = *lib.meta.handheld_prop_models.get(slot)?;
    let role = lib.meta.model_names.get(expected as usize)?;
    let measured = lib.meta.carry_grip_requested && lib.meta.carry_grip[slot]
        && matches!(held.kind, HeldPropKind::GroceryBag | HeldPropKind::CoffeeCup);
    let weight = emission.origin_weight;
    if role != eo_agents::props::prop_model_name(held.kind)
        || emission.grip_eligible != measured
        || !matches!(emission.hand, "right" | "left")
        || (matches!(held.kind, HeldPropKind::GroceryBag | HeldPropKind::CoffeeCup) && emission.hand != "right")
        || weight.is_some() != emission.transition_settled.is_some()
        || (emission.transition_candidate.is_some()
            && (emission.transition_settled != Some(false) || !weight.is_some_and(|w| w > 0.)))
        || weight.is_some_and(|w| !measured || !(0.0..=1.0).contains(&w))
    {
        return None;
    }
    let first = source.get(i)?;
    let prop = source.get(held.index)?;
    let body = uploaded.get(i)?;
    let final_prop = uploaded.get(held.index)?;
    if first.model != model || body.model != model || expected == eo_agents::NO_MESH
        || prop.model != expected || final_prop.model != expected
        || first.scale != body.scale || prop.scale != 1. || final_prop.scale != 1.
        || hero.pos_scale != [body.pos[0], body.pos[1], body.pos[2], body.scale]
        || body.color >> 24 == 0 || final_prop.color >> 24 != body.color >> 24
    {
        return None;
    }

    // The feed's item and wrist use the original owner's frame. The app
    // can translate the body and item around obstacles before storing
    // source, then rotate and translate them again for physics. Validate
    // both corrections against the emission, allowing city-space rounding.
    let rotations = [first.rot, prop.rot, hero.rot, body.rot, final_prop.rot, emission.item_owner_rot]
        .map(Quat::from_array);
    if !rotations.iter().all(|q| q.is_normalized()) {
        return None;
    }
    let [start, prop_before, end, current, actual, item_local_rot] = rotations;
    let item_local = Vec3::from(emission.item_owner_m);
    let before_error_m = (Vec3::from(first.pos) + start * item_local).distance(Vec3::from(prop.pos));
    let error_m = (Vec3::from(body.pos) + end * item_local).distance(Vec3::from(final_prop.pos));
    let emitted_wrist = Vec3::from(body.pos) + end * Vec3::from(emission.wrist_owner_m);
    let (joint, wrist) = portrait_uploaded_wrist(emission.hand, hand_rows, bind, hero)?;
    let wrist_error_m = wrist.distance(emitted_wrist);
    if !wrist_error_m.is_finite() || wrist_error_m > 0.002
        || !before_error_m.is_finite() || before_error_m > 0.002
        || !error_m.is_finite() || error_m > 0.002 || end.dot(current).abs() < 0.999999
        || (start * item_local_rot).dot(prop_before).abs() < 0.999999
        || (end * item_local_rot).dot(actual).abs() < 0.999999
    {
        return None;
    }

    Some(serde_json::json!({
        "walker_id":owner.id, "agent_index":i, "prop_index":held.index,
        "kind":format!("{:?}", held.kind), "model":expected, "role":role, "live":held.live,
        "active_hand":emission.hand, "socket_wrist_m":wrist.to_array(),
        "wrist_joint":joint, "emitted_wrist_m":emitted_wrist.to_array(), "wrist_pose_error_m":wrist_error_m,
        "socket_to_item_m":wrist.distance(Vec3::from(final_prop.pos)),
        "grip_eligible":measured, "carry_grip":measured, "origin_weight":weight,
        "transition_settled":emission.transition_settled,
        "transition_candidate":emission.transition_candidate,
        "grip_applied":measured && weight.is_some_and(|w| w > 0.),
        "owner_rot_xyzw":hero.rot, "position_m":final_prop.pos, "rot_xyzw":final_prop.rot,
        "scale":final_prop.scale, "attachment_error_m":error_m,
        "source_attachment_error_m":before_error_m,
    }))
}

/// What a walker of the feed is to its body.
fn walker_target(slot: &eo_agents::feed::WalkerSlot, a: &GpuAgent) -> eo_player::people_contact::WalkerTarget {
    let forward = glam::Quat::from_array(a.rot) * glam::Vec3::Z;
    eo_player::people_contact::WalkerTarget { id: slot.id, feet: slot.feet, drawn: a.pos, model: a.model,
        scale: a.scale, heading: forward.x.atan2(forward.z), speed: a.speed, phase: slot.phase, stride_m: slot.stride_m }
}

/// Whether a walker of the feed is still the one whose body `p` is.
fn on_its_body(slot: &eo_agents::feed::WalkerSlot, model: u32, p: &eo_player::people_contact::WalkerPose) -> bool {
    model == p.model && glam::Vec3::from_array(slot.feet).distance_squared(glam::Vec3::from_array(p.route_feet)) < 36.0
}

fn apply_walker_poses(agents: &mut [GpuAgent], slots: &[eo_agents::feed::WalkerSlot],
    poses: &std::collections::HashMap<u64, eo_player::people_contact::WalkerPose>, library: Option<&Library>) {
    for slot in slots {
        if let Some(p) = poses.get(&slot.id) {
            let a = &mut agents[slot.index];
            if !on_its_body(slot, a.model, p) { continue; }
            let old = (a.pos, a.rot);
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
            if let Some(held) = slot.held {
                // A baked walker now uses a different stride phase. A live
                // hero keeps its post-IK bones, with only the root replaced.
                if (!held.live || held.kind == eo_sim::output::HeldPropKind::ShoppingCart)
                    && let Some(lib) = library
                    && let Some(prop) = slot.baked_prop(lib, a)
                {
                    agents[held.index] = prop;
                } else if old.1 == p.rotation {
                    translate_held(agents, slot, old.0);
                } else {
                    let turn = glam::Quat::from_array(p.rotation) * glam::Quat::from_array(old.1).inverse();
                    let prop = &mut agents[held.index];
                    let arm = Vec3::from(prop.pos) - Vec3::from(old.0);
                    prop.pos = (Vec3::from(p.feet) + turn * arm).to_array();
                    prop.rot = (turn * glam::Quat::from_array(prop.rot)).normalize().to_array();
                }
            }
        }
    }
}

fn apply_dog_poses(
    agents: &mut [GpuAgent],
    slots: &[eo_agents::feed::DogSlot],
    poses: &std::collections::HashMap<u64, eo_player::dog_contact::DogPose>,
    library: Option<&Library>,
) {
    let people = eo_data::groundscale::people() as f32;
    let dog_meta = library.and_then(|l| l.creature(eo_agents::creatures::BULLDOG.name));
    let leash_model = library.and_then(|l| l.meta.leash_model);
    let mut leash_buf: Vec<GpuAgent> = Vec::with_capacity(eo_agents::feed::LEASH_SEGMENTS);
    for slot in slots {
        let Some(p) = poses.get(&slot.id) else { continue };
        let Some(a) = agents.get_mut(slot.index) else { continue };
        if a.model != p.model || glam::Vec3::from_array(slot.feet).distance_squared(glam::Vec3::from_array(p.route_feet)) >= 36.0 {
            continue;
        }
        a.pos = p.feet;
        a.rot = p.rotation;
        a.speed = p.walking_speed;
        if let Some(dog) = dog_meta
            && (!slot.action_in_place || p.unbalanced)
        {
            let walk_l = dog.find("Walk").unwrap_or(0);
            let run_l = dog.find("Run").unwrap_or(walk_l);
            let (run_above, _) = eo_agents::feed::dog_gait_speeds(&dog.loops[walk_l], &dog.loops[run_l], a.scale);
            let l = if p.walking_speed > run_above { run_l } else { walk_l };
            a.anim = dog.phase(l, p.phase as f64, true);
            let t = ((p.walking_speed - 0.15) / (0.60 - 0.15)).clamp(0.0, 1.0);
            a.steer = if p.unbalanced { 0.0 } else { t * t * (3.0 - 2.0 * t) };
            if p.unbalanced
                && let Some(idle_l) = dog.find("Idle")
            {
                a.clip = dog.loops[idle_l].slot;
            }
        }
        // Re-attach the visual leash from the owner's current hand (including any physical
        // owner displacement) to the physical dog's collar.
        if slot.leash_count > 0
            && let (Some(lib), Some(leash_m)) = (library, leash_model)
            && let Some(owner) = agents.get(slot.owner_index).copied()
            && let Some((wrist, fingers, _, _)) = eo_agents::rig::right_hand(lib, &owner)
        {
            let hand = wrist + fingers * (0.07 * people);
            let collar = glam::Vec3::from(p.feet)
                + glam::Quat::from_array(p.rotation) * glam::Vec3::from(slot.collar_offset);
            let points = eo_agents::feed::leash_points(hand, collar, slot.leash_length, p.feet[1] + 0.01);
            leash_buf.clear();
            eo_agents::feed::leash_instances(
                leash_m,
                &points,
                eo_agents::feed::LEASH_RADIUS_M * people,
                owner.flags & eo_agents::AGENT_IN_BORE,
                &mut leash_buf,
            );
            let end = (slot.leash_start + slot.leash_count as usize).min(agents.len());
            for (dst, src) in agents[slot.leash_start..end].iter_mut().zip(&leash_buf) {
                *dst = *src;
            }
        }
    }
}

/// (`--car-damage`) the crash marks of the drawn cars: each slot's record in `book`, which
/// is keyed by the slot's car id (a local world's traffic id; online, the network id, which
/// for a fleet car is its id), as the side list beside the instances.
fn damage_marks(slots: &[eo_agents::feed::VehicleSlot], book: &eo_player::damage::DamageBook, out: &mut Vec<eo_agents::feed::DamageMark>) {
    out.clear();
    if book.is_empty() {
        return;
    }
    for slot in slots {
        let Some(r) = book.get(slot.id) else { continue };
        dents::record_marks(r, slot.index as u32, |_| 0, out); // (no paint: the blocks carry it, `DentCars`)
    }
}

/// A wreck's lamps at `time`, s: both turn signals at the traffic's own rate. Cars do this by
/// themselves after a hard crash (2014 Fusion owner's manual, SOS Post-Crash Alert System).
fn hazard_flags(time: f64) -> u32 {
    let lit = (time * eo_agents::feed::BLINK_HZ).rem_euclid(1.0) < 0.5;
    u32::from(eo_sim::output::FLAG_HAZARDS) | if lit { eo_agents::AGENT_BLINK_ON } else { 0 }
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

/// (`--walk-in-vehicles`) The open doors on their vehicle's instance (eo-agents `walk_doors`).
fn apply_walk_doors(agents: &mut [GpuAgent], slots: &[eo_agents::feed::VehicleSlot], doors: Option<(u64, [f32; 4])>) {
    let Some((id, open)) = doors else { return };
    for slot in slots.iter().filter(|s| s.id == id) {
        if let Some(a) = agents.get_mut(slot.index) {
            a.clip_phase = open[0];
            for (byte, &o) in open[1..].iter().enumerate().filter(|(_, o)| **o > 0.0) {
                a.clip = (a.clip & !(0xff << (8 * byte))) | ((o * 255.0).round() as u32) << (8 * byte);
            }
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

/// (The player's cars carry the same flag and stay whole: only a `person` model fades.)
fn fade_player(extras: &mut [GpuAgent], share: f32, person: impl Fn(u32) -> bool) {
    if share >= 1.0 {
        return;
    }
    for a in extras.iter_mut().filter(|a| a.flags & eo_agents::AGENT_PLAYER != 0 && person(a.model)) {
        let alpha = ((a.color >> 24) as f32 * share.clamp(0.0, 1.0)).round() as u32;
        a.color = (a.color & 0x00ff_ffff) | (alpha << 24);
    }
}

/// A wreck nearer than this stays.
const WRECK_GONE_M: f64 = 120.0;

/// Whether something at `at` is far off and out of the player's sight: not within 70 degrees of
/// the lens's way, and, behind mirrors, not within 30 degrees of straight back either.
fn gone_from_sight(eye: glam::DVec3, forward: glam::DVec3, at: glam::DVec3, mirrors: bool) -> bool {
    let to = (at - eye).with_y(0.0);
    if to.length() <= WRECK_GONE_M {
        return false;
    }
    let angle = to.angle_between(forward.with_y(0.0)).to_degrees();
    angle > 70.0 && !(mirrors && angle > 150.0)
}

/// The cars among `placed` (the live editor's `object.*`), as chassis traffic is to see: a body
/// with a driver's cabin, at its drawn size. They are pictures with no physics of their own.
fn placed_car_observations(
    cabins: &std::collections::BTreeMap<u32, eo_agents::library::DriverCabin>,
    placed: &[GpuAgent],
    ground: &Ground,
    structures: Option<&eo_structures::StructureWorld>,
) -> Vec<eo_sim::vehicles::TrafficObservation> {
    placed.iter().filter_map(|a| {
        let cabin = cabins.get(&a.model)?;
        let at = glam::Vec3::from_array(a.pos).as_dvec3();
        let nose = glam::Quat::from_array(a.rot) * glam::Vec3::Z;
        let level = surface_level(ground, structures, at.x, at.y, at.z);
        Some(eo_sim::vehicles::TrafficObservation {
            fleet_id: None,
            obstacle: TrafficObstacle {
                pos: [at.x, at.z],
                yaw: f64::from(nose.x.atan2(nose.z)),
                length: f64::from((cabin.max[2] - cabin.min[2]) * a.scale),
                width: f64::from((cabin.max[0] - cabin.min[0]) * a.scale),
                level,
            },
            surface_y: at.y,
        })
    }).collect()
}

fn greeting_target(slots: &[eo_agents::feed::WalkerSlot], feet: glam::DVec3, yaw: f64,
    map: &eo_sim::navigation::WalkMap) -> Option<u32> {
    let at = [feet.x, feet.z];
    let on_street = map.elevation.as_ref().is_none_or(|h| (h(at)-feet.y).abs()<1.4);
    slots.iter().filter_map(|s| {
        if s.action.is_some_and(|a| a.moving.is_some() || a.pose.anchored()) {return None;}
        let [x,y,z] = s.feet.map(f64::from);
        let d = (x-feet.x).hypot(z-feet.z);
        if d>6. || (y-feet.y).abs()>1.4 || (x-feet.x)*yaw.sin()+(z-feet.z)*yaw.cos()<0.5*d {return None;}
        if on_street && (!map.clear(at,[x,z]) || map.blocked.as_ref().is_some_and(|blocked|
            (1..16).any(|i| {let t=f64::from(i)/16.; blocked([feet.x+(x-feet.x)*t,feet.z+(z-feet.z)*t])}))) {return None;}
        Some((s.id as u32,d))
    }).min_by(|a,b|a.1.total_cmp(&b.1)).map(|(id,_)|id)
}

/// The capture's selection through a simulation tick and its feed catch-up.
/// It never changes which walkers the simulation or observers receive.
pub(crate) struct WalkerSelection {
    pub eye: glam::Vec3,
    pub cap: usize,
    pub available: Option<usize>,
}

/// Limit the held feed copy before the normal pose, prop and hero selection.
/// Rank in world metres on the ground plane. Preserve feed order for vehicle
/// and walker slots. Corridor walkers have their own high-bit ID namespace.
pub(crate) fn cap_walkers(frame: &mut eo_sim::world::Frame, eye: glam::Vec3, cap: usize) -> usize {
    use eo_sim::output::KIND_WALKER_BASE;
    let mut ranked = Vec::new();
    let mut rank = |id, pos: [f32; 3], origin: [f64; 2]| {
        let dx = origin[0] + f64::from(pos[0]) - f64::from(eye.x);
        let dz = origin[1] + f64::from(pos[2]) - f64::from(eye.z);
        ranked.push((dx.hypot(dz), id));
    };
    for (i, region) in frame.regions.iter().enumerate() {
        // Companions travel in walker records but the feed assigns them
        // creature geometry. They cannot fill a pedestrian slot.
        let companions: std::collections::HashSet<_> = region.npc_rich.iter()
            .filter(|p| p.body_kind == eo_sim::output::NpcBodyKind::CompanionDog)
            .map(|p| p.walker_id)
            .collect();
        for w in &region.walkers {
            if !companions.contains(&w.id) {
                rank((i as u64) << 32 | u64::from(w.id), w.pos, region.origin);
            }
        }
    }
    for w in &frame.corridor {
        if w.kind >= KIND_WALKER_BASE {
            rank(1 << 63 | u64::from(w.id), w.pos, [0.; 2]);
        }
    }
    let available = ranked.len();
    ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let keep: std::collections::HashSet<_> =
        ranked.into_iter().take(cap).map(|(_, id)| id).collect();
    for (i, region) in frame.regions.iter_mut().enumerate() {
        let selected = |id| keep.contains(&((i as u64) << 32 | u64::from(id)));
        region.walkers.retain(|w| selected(w.id));
        region.walker_looks.retain(|look| selected(look.id));
    }
    frame
        .corridor
        .retain(|w| w.kind < KIND_WALKER_BASE || keep.contains(&(1 << 63 | u64::from(w.id))));
    available
}

type Loaded = (Library, TrafficModels, Option<String>, Option<crate::trains::Network>);

/// Read scoped limits once per edit. The feed applies the active tier's
/// ceiling and only changes who gets a live pose, never who is simulated.
#[derive(Default)]
struct PortraitBudget {
    revision: Option<u64>,
    poses: usize,
    lip_tint: f32,
}

impl PortraitBudget {
    fn limit(&mut self, enabled: bool) -> Option<usize> {
        if !enabled { return None; }
        let revision = crate::house_settings::revision();
        if self.revision != Some(revision) {
            (self.poses, self.lip_tint) = crate::house_settings::read(|s| {
                let here = crate::scoped_settings::in_city(s);
                let slots = s.resolve_number("npc/portrait.live_poses", &here, 2.).unwrap_or(2.);
                let tint = s.resolve_number("npc/portrait.actor_lip_tint", &here, 1.).unwrap_or(1.);
                (slots as usize, tint as f32)
            }).unwrap_or((2, 1.));
            self.revision = Some(revision);
        }
        Some(self.poses.clamp(1, eo_agents::HERO_MAX_SLOTS))
    }

    fn resolve(&mut self, npc: crate::quality::NpcLifeOptions) -> (Option<usize>, f32) {
        let budget = npc.people_portrait;
        let pigment = npc.people_portrait && npc.portrait_tint;
        let limit = self.limit(budget || pigment);
        (limit.filter(|_| budget), if pigment { self.lip_tint } else { 0. })
    }
}

/// A launch can retain the source groom while the live pose and pigment
/// settings are still in use. Hair and contour themselves apply at restart.
pub(crate) fn portrait_options(
    s: &mut eo_assets::material_live::LiveRecords,
    npc: crate::quality::NpcLifeOptions,
    actor_installed: bool,
) -> Result<(PortraitHair, eo_agents::library::metahuman::PortraitStyle, Option<eo_agents::humans::Build>)> {
    if npc.people_portrait {
        s.set_drawn("npc/portrait");
    }
    let (hair, actor) = portrait_hair(s, npc.portrait_hair, npc.portrait_hair_all)?;
    let sculpt = npc.people_portrait && npc.portrait_sculpt && actor_installed;
    let profile = (npc.people_portrait && npc.human_proportions && actor_installed)
        .then(|| portrait_build(s)).transpose()?;
    Ok((hair, portrait_style(s, actor, sculpt)?, profile))
}

/// Resolve actor overrides before cooking. A previous settings table still
/// gives a complete starting profile during a rolling engine update.
fn portrait_build(s: &mut eo_assets::material_live::LiveRecords) -> Result<eo_agents::humans::Build> {
    use eo_agents::humans::Build;
    let base = Build::starting(true);
    let here = crate::scoped_settings::in_city(s);
    let read = |key, value: f32| -> Result<f32> {
        if s.setting(key).is_none() {
            return Ok(value);
        }
        Ok(s.resolve_number(key, &here, f64::from(value))? as f32)
    };
    Build {
        height_m: read("npc/portrait.actor_height_m", base.height_m)?,
        frame: read("npc/portrait.actor_frame", base.frame)?,
        chest: read("npc/portrait.actor_chest", base.chest)?,
        waist: read("npc/portrait.actor_waist", base.waist)?,
        hips: read("npc/portrait.actor_hips", base.hips)?,
        seat: read("npc/portrait.actor_seat", base.seat)?,
        shoe: read("npc/portrait.actor_shoe", base.shoe)?,
        fat: read("npc/portrait.actor_fat", base.fat)?,
        muscle: read("npc/portrait.actor_muscle", base.muscle)?,
        definition: read("npc/portrait.actor_definition", base.definition)?,
    }.checked()
}

/// Read once before the cook so library reloads keep the same cast and walker.
fn portrait_hair(
    s: &mut eo_assets::material_live::LiveRecords,
    request: Option<bool>,
    all: Option<bool>,
) -> Result<(PortraitHair, PortraitHair)> {
    use eo_assets::material_record::Value;
    use PortraitHair::*;

    if request == Some(false) {
        return Ok((Source, Source));
    }
    // The launch preset is useful even with an older settings table.
    // A city's or world's explicit style always takes precedence over it.
    let preset = match (request, all) {
        (_, Some(true)) => All,
        (Some(true), _) => Varied,
        _ => Source,
    };
    if s.setting("npc/portrait.hair").is_none() {
        return Ok((preset, preset));
    }
    let here = crate::scoped_settings::in_city(s);
    let mut hair = s.resolve("npc/portrait.hair", &here, &Value::Text(preset.as_str().into()))?;
    if hair.from.is_none() && (request.is_some() || all == Some(true)) {
        hair.value = Value::Text(preset.as_str().into());
    }
    let actor = s.resolve("npc/portrait.actor_hair", &here, &hair.value)?.value;
    let style = |value: Value| {
        let Value::Text(name) = value else { anyhow::bail!("expected a portrait hair style") };
        let cut = name.parse::<PortraitHair>()?;
        Ok(if cut == All && all == Some(false) { Varied } else { cut })
    };
    Ok((style(hair.value)?, style(actor)?))
}

fn portrait_style(
    s: &mut eo_assets::material_live::LiveRecords,
    hair: PortraitHair,
    sculpt: bool,
) -> Result<eo_agents::library::metahuman::PortraitStyle> {
    let mut style = eo_agents::library::metahuman::PortraitStyle::from(hair);
    if sculpt {
        let here = crate::scoped_settings::in_city(s);
        let read = |key, preset| {
            if s.setting(key).is_none() {
                return Ok(preset);
            }
            s.resolve_number(key, &here, preset)
        };
        style.contour = read("npc/portrait.actor_contour", 1.)? as f32;
        style.brow_width = read("npc/portrait.actor_brow_width", 0.60)? as f32;
    }
    Ok(style)
}

/// What the agent library was loaded from at start: the same cook again (the live A/B's second
/// set, bench/lab/library.rs) gives the same models in the same order.
#[derive(Clone)]
pub(crate) struct LibraryRecipe {
    repo: std::path::PathBuf,
    cache: Option<std::path::PathBuf>,
    people: eo_agents::library::PeopleSource,
    cook: eo_agents::library::CookOptions,
    opts: AgentOpts,
    portrait_hair: PortraitHair,
    metahuman_actor: Option<crate::quality::ActorSource>,
    metahuman_fit: Option<crate::quality::ActorSource>,
    metahuman_crowd: Option<crate::quality::ActorSource>,
    actor_style: eo_agents::library::metahuman::PortraitStyle,
    actor_build: Option<eo_agents::humans::Build>,
    coupe: Option<eo_agents::library::local_coupe::LocalCoupe>,
    rail_ground: Ground,
    /// The imported cars appended after the load, in the order they joined (a second set of
    /// the live A/B must have the same models at the same places).
    imports: Arc<std::sync::Mutex<Vec<String>>>,
}

impl LibraryRecipe {
    pub(crate) fn cook_options(&self) -> eo_agents::library::CookOptions {
        self.cook
    }

    pub(crate) fn imported(&self) -> Vec<String> {
        self.imports.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// (`external/vehicle-import`) The cars brought in by hand, at the library's end. One that
    /// does not cook is left out with the reason.
    fn append_imports(&self, lib: &mut Library) {
        use eo_agents::library::imports;
        let root = self.repo.join(imports::ROOT);
        for name in self.imported() {
            match imports::read(&root, &name).and_then(|i| imports::append(lib, &i, self.cook, imports::DETECT)) {
                Ok(r) => car_parts::name_parts(&r.asset, r.part_slots()),
                Err(e) => eprintln!("agents: the imported car {name} is not drawn: {e:#}"),
            }
        }
    }

    /// The library with `replaced`'s vehicle files in place (none: the start's own load), and
    /// the vehicles' footprints handed to `footprints`.
    /// The library alone, with `replaced`'s vehicle files in place.
    pub(crate) fn library(&self, replaced: &std::collections::BTreeMap<String, std::path::PathBuf>) -> Result<Library> {
        self.load(replaced, None).map(|l| l.0)
    }

    fn load(&self, replaced: &std::collections::BTreeMap<String, std::path::PathBuf>, footprints: Option<&Arc<FootprintSlot>>) -> Result<Loaded> {
        // (`--people-contact`) the people's contact anchors, made at load (never cached);
        // (`--people-capsules`) their body capsules in their place.
        anyhow::ensure!(self.metahuman_fit.is_none() || self.metahuman_actor.is_some(), "--metahuman-fit requires --metahuman-actor");
        let crowd = self.metahuman_crowd.as_ref()
            .map(|source| source.crowd_root(&self.repo))
            .transpose()?;
        Library::load_replacing(&self.repo, self.cache.as_deref(), &self.people, self.cook, replaced).and_then(|mut lib| {
            let seed = self.opts.npc.resident_seed;
            if self.metahuman_actor.is_some() || crowd.is_some() {
                lib.generator = Some(eo_agents::wardrobe::Generator::new(seed));
            }
            if let Some(source) = &self.metahuman_actor {
                let root = source.checked_root(&self.repo)?;
                lib = if let Some(profile) = &self.metahuman_fit {
                    let dir = profile.fit_root(&self.repo)?;
                    lib.with_portrait_build(&root, Some(&dir), self.opts.npc.people_portrait, self.actor_style, self.actor_build)
                        .map_err(|err| anyhow::anyhow!("--metahuman-fit {} for {}: {err:#}", dir.display(), root.display()))?
                } else {
                    lib.with_portrait_build(&root, None, self.opts.npc.people_portrait, self.actor_style, self.actor_build)
                        .map_err(|err| anyhow::anyhow!("--metahuman-actor {}: {err:#}", root.display()))?
                };
            }
            if let Some(root) = crowd {
                let hair = self.portrait_hair;
                lib = if self.opts.npc.resident_variants {
                    lib.with_resident_profiles(&root, hair, seed)
                } else {
                    lib.with_local_crowd(&root, hair, self.opts.npc.people_portrait,
                        self.opts.npc.human_proportions.then_some(seed))
                }
                .map_err(|err| anyhow::anyhow!("--metahuman-crowd {}: {err:#}", root.display()))?;
            }
            if lib.meta.people_models.is_empty() {
                eprintln!("agents: no installed or enabled MetaHuman packs. Human roles are hidden.");
            } else {
                eprintln!("agents: {} verified MetaHuman models, {} ambient choices, player model {}, seed {seed}",
                    lib.meta.people_models.len(), lib.meta.resident_count(), lib.meta.player_model);
            }
            let traffic_models = TrafficModels::load(&lib)?;
            let report = match scale_report_from_library(&lib, &traffic_models.catalog) {
                Ok(r) => Some(Arc::new(r)),
                Err(e) => {
                    eprintln!("agents: live vehicle footprints unavailable: {e:#}");
                    None
                }
            };
            if let Some(slot) = footprints { slot.set(report); }
            // Keep the private model out of traffic selection, scale reports and disk caches.
            if let Some(coupe) = self.coupe.clone() {
                coupe.install(&mut lib, self.cook)?;
            }
            // Attach ground shadow anchors unconditionally at library load so EVERY
            // NPC (Embarcadero SubwayLife extra_people, Golden Gate Bridge corridor
            // walkers, Bay Market shoppers, and city pedestrians) carries grounded
            // soft contact anchors (or full 13-capsule anchors under `--people-capsules`).
            if eo_render::agents::people_capsules() {
                eo_agents::people::add_capsule_anchors(&mut lib);
            } else {
                eo_agents::people::add_contact_anchors(&mut lib);
            }
            // (`--bus-livery`) the paint schemes' rows, on the bodies they were measured on
            if eo_agents::bus_livery::chosen().is_some() && eo_agents::bus_livery::install(&mut lib) == 0 {
                eprintln!("agents: --bus-livery paints the new city bus (--sf-city-bus) only; the buses keep their paint");
            }
            let mut issue = None;
            if eo_agents::hero_locomotion::enabled() {
                match lib.install_hero_locomotion(self.cache.as_deref()) {
                    Ok(true) => {}
                    Ok(false) => {
                        eprintln!(
                            "agents: --hero-locomotion unavailable: {}",
                            eo_data::external::HERO_MOTIONS.looked_in()
                        );
                    }
                    Err(e) => {
                        let msg = format!("hero locomotion: {e:#}");
                        eprintln!("agents: {msg}");
                    issue = Some(msg);
                    }
                }
            }
            // Always attach the lightweight 55-joint live player rig when `hero_locomotion`
            // isn't active so stair climbing/descending IK, door/button reach IK, and smooth
            // sofa/chair sitting work with zero external motion-pack dependency.
            if lib.hero_locomotion.is_none() {
                let _ = lib.install_player_live_rig();
            }
            let trains = if crate::trains::enabled() {
                Some(crate::trains::Network::load(&mut lib, &self.repo, self.cache.as_deref(), self.rail_ground.clone())?)
            } else { None };
            // Imported cars last: every other model keeps its id, and no traffic draws them.
            self.append_imports(&mut lib);
            Ok((lib, traffic_models, issue, trains))
        })
    }
}

/// The imported cars kept in this checkout (`EO_NO_VEHICLE_IMPORT`: none are read).
fn kept_imports(repo: &std::path::Path) -> Vec<String> {
    if std::env::var_os("EO_NO_VEHICLE_IMPORT").is_some() {
        return vec![];
    }
    eo_agents::library::imports::kept(&repo.join(eo_agents::library::imports::ROOT))
}

#[cfg(test)]
pub(crate) fn load_network_test_people(args: &Args) -> Result<Library> {
    let (hair, actor_style, actor_build) = crate::scoped_settings::store()
        .and_then(|mut s| portrait_options(&mut s, args.npc, args.metahuman_actor.is_some()))?;
    let recipe = LibraryRecipe {
        repo: eo_data::DataPaths::discover()?.repo_root,
        cache: Some(eo_assets::default_cache_dir()),
        people: eo_agents::library::PeopleSource::MetaHuman,
        cook: eo_agents::library::CookOptions {
            profile_arms: args.npc.human_proportions || args.npc.resident_variants,
            ..Default::default()
        },
        opts: AgentOpts { npc: args.npc, ..Default::default() },
        portrait_hair: hair,
        metahuman_actor: args.metahuman_actor.clone(),
        metahuman_fit: args.metahuman_fit.clone(),
        metahuman_crowd: args.metahuman_crowd.clone(),
        actor_style,
        actor_build,
        coupe: None,
        rail_ground: Ground::Flat,
        imports: Default::default(),
    };
    recipe.library(&Default::default())
}

/// The shader features a library's pipelines are made with. Workshop maps are embedded in the
/// agent atlas: specialize only this library, leaving the city's quality preset alone.
pub(crate) fn library_features(lib: &Library) -> eo_render::look::ShaderFeatures {
    let mut features = eo_render::look::shader_features();
    // (`--muni-lrv4`) so do the textured rail car's, whatever the preset asks of the city.
    if lib.meta.workshop_id.is_some() || eo_agents::rail::lrv4::id(lib).is_some() {
        use eo_render::brdf::PbrFeatures;
        if !lib.gltf_maps.is_empty() && !features.pbr.materials()
            && !features.pbr.has(PbrFeatures::SKIP_MAPS)
        {
            features.pbr.0 |= PbrFeatures::GLTF;
        }
    }
    features
}

impl AgentRuntime {
    #[cfg(eo_resident_host)]
    pub(crate) fn exchange_prediction(&mut self, state: crate::play::resident::world_abi::WorldSnapshot)
        -> crate::play::resident::world_abi::WorldSnapshot
    {
        self.footing.as_mut().map_or_else(Default::default, |f| f.exchange_prediction(state))
    }

    /// Draw `lib` from the next frame: its renderer is built here, between two frames, as the
    /// live A/B builds a second set (bench/lab/library.rs), and takes the old one's place. The
    /// ray-traced scene keeps the old models until a restart.
    pub(crate) fn install_library(&mut self, ctx: &GpuContext, renderer: &mut Renderer, lib: Library) -> Result<()> {
        anyhow::ensure!(renderer.agents.get().is_some(), "the game draws no agents");
        let mut gpu = eo_render::look::with_shader_features(library_features(&lib), || eo_render::pipeline_threads::defer(|| renderer.agents_set(ctx, &lib, self.opts.car_detail)))?;
        self.dress_gpu(&gpu);
        anyhow::ensure!(renderer.swap_agents(&mut gpu), "the game draws no agents");
        if !lib.strand_grooms.is_empty() {
            renderer.upload_strand_grooms(&lib.strand_grooms);
        }
        self.lib = Some(Arc::new(lib));
        self.car_parts.renew();
        self.bus_livery = Default::default();
        Ok(())
    }

    /// Keep an imported car's files, and append it to every later load of this run.
    pub(crate) fn keep_import(&mut self, import: &eo_agents::library::imports::Import) -> Result<()> {
        let recipe = self.recipe.as_ref().ok_or_else(|| anyhow::anyhow!("this run loads no agent library of its own"))?;
        eo_agents::library::imports::save(&recipe.repo.join(eo_agents::library::imports::ROOT), import)?;
        let mut kept = recipe.imports.lock().unwrap_or_else(|e| e.into_inner());
        kept.retain(|n| *n != import.name);
        kept.push(import.name.clone());
        Ok(())
    }

    /// What the runtime sets on a new agent renderer: the heroes' budget, the bores' pipelines.
    pub(crate) fn dress_gpu(&self, a: &eo_render::agents::AgentsGpu) {
        if self.opts.npc.any_hero() {
            let (radius_m, max_slots) = if self.opts.hero_hyper {
                (eo_render::people_hero::HERO_DRAW_RADIUS_M, eo_render::people_hero::HERO_MAX_INSTANCES)
            } else {
                (eo_render::people_hero::HERO_PLAY_DRAW_RADIUS_M, eo_render::people_hero::HERO_PLAY_MAX_SLOTS)
            };
            a.set_hero_draw_budget(radius_m, max_slots);
        }
        // (`--tunnels`) the cars in a tunnel's bore lit by the bore: their pipelines
        if self.structures.as_ref().is_some_and(|s| !s.bores().is_empty()) {
            a.enable_bores();
        }
    }

    /// Start loading (library, simulation network) around `focus` = (x, z, yaw).
    /// With `--vehicle-workshop` the active Blender export is in the library too, so a still
    /// (`--shots`, body "localCoupe") can stand it on the street.
    pub fn start(world: &World, args: &Args, focus: [f64; 3]) -> Self {
        let workshop = args.game.vehicle_workshop
            .then(|| eo_agents::library::local_coupe::LocalCoupe::for_play(true)
                .inspect_err(|e| eprintln!("agents: no workshop vehicle: {e:#}")).ok())
            .flatten()
            .map(|c| c.with_textures(!args.look.pbr.has(eo_render::brdf::PbrFeatures::SKIP_MAPS))
                .with_instruments(args.game.workshop_instruments));
        Self::start_mode(world, args, focus, false, workshop, None)
    }

    pub fn start_play(world: &World, args: &Args, focus: [f64; 3], model: eo_player::vehicle::VehicleModel, coupe_textures: bool, coupe_optics: bool) -> Result<Self> {
        Self::start_play_with_parking(world, args, focus, model, coupe_textures, coupe_optics, None, None)
    }

    pub(crate) fn start_play_with_parking(
        world: &World, args: &Args, focus: [f64; 3], model: eo_player::vehicle::VehicleModel,
        coupe_textures: bool, coupe_optics: bool,
        parked_start: Option<(std::sync::Weak<eo_sim::stalls::ParkedStart>, usize, (u32, u32))>,
        original_starter: Option<(usize, (u32, u32))>,
    ) -> Result<Self> {
        let coupe = (model == eo_player::vehicle::VehicleModel::LocalCoupe)
            .then(||eo_agents::library::local_coupe::LocalCoupe::for_play(args.game.vehicle_workshop)).transpose()?
            .map(|c| c.with_textures(coupe_textures && !(args.game.vehicle_workshop
                    && args.look.pbr.has(eo_render::brdf::PbrFeatures::SKIP_MAPS))).with_optics(coupe_optics)
                .with_instruments(args.game.workshop_instruments));
        let (lease, owner) = parked_start.map(|(weak, slot, body)| (weak, (slot, body))).unzip();
        let mut runtime = Self::start_mode(world, args, focus, false, coupe, lease.clone());
        if let Some(evidence) = runtime.vehicle_ground.as_mut() {
            evidence.starter_owner = owner.or(original_starter);
            evidence.set_spawn_lease(lease);
        }
        Ok(runtime)
    }

    /// the library and the feed only; the frames come from the server (`remote`).
    pub fn set_remote_viewer(&mut self, player: Option<[f64; 3]>) {
        if let Some(visits) = &mut self.remote_visits {
            visits.life.player_pos = player;
        }
    }

    pub fn start_remote(world: &World, args: &Args) -> Self {
        Self::start_mode(world, args, [0.0; 3], true, None, None)
    }

    // Set up CPU state only. No model loader, simulation or GPU allocation here.
    fn unloaded(
        world: &World, args: &Args, opts: AgentOpts, remote_mode: bool,
        parked_start: Option<std::sync::Weak<eo_sim::stalls::ParkedStart>>,
        template: Option<&Self>,
    ) -> Self {
        let ground = match (template, &world.street) {
            (Some(live), _) => live.ground.clone(),
            (None, Some(s)) => Ground::Street(s.world.clone()),
            (None, None) => Ground::Elevation(Arc::new(world.elevation.clone())),
        };
        // (`--npc-life`) 21 Beaver Street's front door, a venue residents may enter, when the house is loaded.
        let supermarket_floor = world.supermarket.as_ref().filter(|_| opts.npc.any_sim()).map(|sm| sm.floor_y());
        let beaver_door = world.house.as_ref().filter(|_| opts.npc.any_sim()).map(|h| {
            let p = h.entry_position();
            let yaw = h.entry_yaw();
            ([p.x, p.z], [-yaw.sin(), -yaw.cos()], p.y)
        });
        // (`--subway`) initialize capture-mode Embarcadero commuter layout on the exact elevation grid.
        if template.is_none() {
            crate::subway_life::init_capture_layout(&world.elevation);
        }
        let mut rt = AgentRuntime {
            remote_visits: None,
            walk_map: (opts.on && opts.npc.daily && opts.npc.any_sim()).then(|| {
                let mut map = daily_walk_map(&ground, world.places.clone());
                let surface = ground.clone();
                let terrain = world.elevation.clone();
                map.terrain = Some(Arc::new(move |p| terrain.sample(p[0],p[1]).unwrap_or(0.)));
                map.elevation = Some(Arc::new(move |p| surface.y(p[0],p[1])));
                Arc::new(map)
            }),
            opts,
            rail_anchors: Default::default(),
            exiting_driver: None,
            driver_pose: None,
            drivers: Default::default(),
            driver_eye: None,
            traffic_obstacle: None,
            left_cars: vec![],
            on_foot_player: None,
            player_at_wheel: false,
            played: false,
            shot_crowd: None,
            give_way_at: None,
            eye_start: Default::default(),
            lib: None,
            traffic_models: None,
            trains: None,
            rail_view_time: None,
            lib_rx: None,
            sim_rx: None,
            corridor_hour: None,
            last_hour: f64::NAN,
            gg_ground: None,
            sim: None,
            feed: None,
            feed_failed: false,
            footing: if template.is_none() && opts.on && !remote_mode { crate::corridor_life::FootingPrefetch::start(&ground) } else { None },
            ground,
            structures: world.structures.clone(),
            physical_traffic: Default::default(),
            walk_doors: None,
            wrecks: vec![],
            wreck_places: Default::default(),
            vehicle_slots: Vec::new(),
            damage_marks: Vec::new(),
            dent_cars: Default::default(),
            one_car: Default::default(),
            dent_extras: Vec::new(),
            traffic_observations: None,
            model_footprints: Arc::new(FootprintSlot::default()),
            remote_traffic: Default::default(),
            walker_selection: None,
            portrait_gallery: false,
            local_cast: None,
            walker_slots: Vec::new(),
            dog_slots: Vec::new(),
            dog_sounds: Vec::new(),
            physical_walkers: Default::default(),
            struck: Default::default(),
            physical_dogs: Default::default(),
            posed_agents: Vec::new(),
            vehicle_ground: vehicle_ground_evidence::requested().then(Default::default),
            vehicle_ground_armed: false,
            player_car_proof: None,
            reset_traffic: false,
            reset_gpu_history: false,
            reset_walkers: false,
            reset_dogs: false,
            last: None,
            interp: Default::default(),
            interp_drawn: Vec::new(),
            last_hero: None,
            portrait_budget: PortraitBudget::default(),
            last_portrait_log: None,
            hero_on_gpu: false,
            player_hero_input: None,
            placed: Default::default(),
            last_steps: 0,
            last_corridor_steps: 0,
            scratch: vec![],
            live_paint: live_paint::LivePaint::new(),
            car_parts: Default::default(),
            bus_livery: Default::default(),
            extras: vec![],
            extra_people: vec![],
            opening_rows: vec![],
            screen_rows: vec![],
            clip_extras: vec![],
            hero_rows: vec![],
            workshop_pose: None,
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
            feed_posted: 0,
            feed_taken: 0,
            capture_feed_timeout: None,
            cuts: 0,
            plazas: Default::default(),
            open_arcades: if let Some(live) = template { live.open_arcades.clone() } else {
                let rings = if opts.crowd { ferry_open_arcade_rings() } else { Vec::new() };
                (!rings.is_empty()).then(|| Arc::new(eo_agents::feed::Plazas::new(rings)))
            },
            decks: if let Some(live) = template { live.decks.clone() } else if opts.on { walker_decks(world, opts.crowd) } else { None },
            crowd_walls: if let Some(live) = template { live.crowd_walls.clone() } else if opts.on && opts.crowd && args.crowd_walls {
                let walls: Vec<_> = world.authored.closed_pavilions.iter()
                    .filter_map(|ring| eo_assets::placement::pavilion_wall(ring))
                    .filter_map(|wall| eo_agents::feed::PavilionWall::new(&wall))
                    .collect();
                (!walls.is_empty()).then(|| Arc::from(walls))
            } else {
                None
            },
            water_life: (opts.on && (args.water_life || args.beach_life) && args.look.water).then(|| crate::water_life::WaterLife::new(world, args.water_life, args.beach_life, !opts.npc.no_dogs)),
            bridge_walk: world.bridge_walk.clone(),
            places: world.places.clone(),
            paths: opts.npc.any_sim().then(|| world.paths.clone()),
            beaver_door,
            supermarket_floor,
            life_shared: Arc::new(LifeShared { parked_start, ..Default::default() }),
            occupied_stalls: std::collections::HashSet::new(),
            life_hour: args.time_of_day,
            dog_spots: if let Some(live) = template { live.dog_spots.clone() } else { opts.npc.dogs().then(|| Arc::new(dog_spots())) },
            dog_ground: if let Some(live) = template { live.dog_ground.clone() } else { opts.npc.dogs().then(|| dog_ground(&world.paths, ground_for_dogs(world))) },
            habitat_src: if let Some(live) = template { live.habitat_src.clone() } else {
                (opts.pigeons || opts.crows).then(|| Arc::new(crate::fauna::HabitatSources::from_world(world)))
            },
            habitat: template.and_then(|live| live.habitat.clone()),
            crow_habitat: template.and_then(|live| live.crow_habitat.clone()),
            fauna: None,
            npc_interact: false,
            stolen_sim_vehicles: std::collections::HashSet::new(),
            last_player_kinematics: None,
            audio_visemes: std::collections::HashMap::new(),
            dialogue_timelines: std::collections::HashMap::new(),
            npc_realism_cache: std::collections::HashMap::new(),
            capture_npc_meta: std::collections::HashMap::new(),
            recipe: None,
        };
        if let Some(map) = &rt.walk_map {
            crate::dolores_visitors::register(&map.activities, &rt.ground, rt.decks.as_deref());
            if remote_mode {
                match RemoteVisits::new(&world.paths, map.clone()) {
                    Ok(visits) => rt.remote_visits = Some(visits),
                    Err(e) => eprintln!("online venue visits unavailable: {e:#}"),
                }
            }
        }
        rt
    }

    fn start_mode(world: &World, args: &Args, focus: [f64; 3], remote_mode: bool, coupe: Option<eo_agents::library::local_coupe::LocalCoupe>, parked_start: Option<std::sync::Weak<eo_sim::stalls::ParkedStart>>) -> Self {
        let opts = AgentOpts { on: args.agents, occupants: args.vehicle_occupants, density: args.agent_density, car_detail: args.car_detail, crowd: crowd_on(), npc: args.npc, pigeons: args.pigeons, crows: args.crows, hero_hyper: args.quality == crate::quality::Quality::Hyper };
        eo_agents::npc_live_motion::set_enabled(opts.on && opts.npc.live_motion);
        eo_render::agents::set_npc_realism(opts.on && opts.npc.realism);
        let mut rt = Self::unloaded(world, args, opts, remote_mode, parked_start, None);
        if !opts.on {
            rt.model_footprints.set(None);
            return rt;
        }
        let repo = world.paths.repo_root.clone();
        let cache = crate::cache_dir(args);
        let has_people = args.metahuman_actor.is_some() || args.metahuman_crowd.is_some();
        let people = if has_people {
            eo_agents::library::PeopleSource::MetaHuman
        } else {
            eo_agents::library::PeopleSource::Off
        };
        // (`--car-detail`) each body's far slot its own simplified body instead of three boxes.
        // (`--car-materials`) each vehicle material's role and the plates' own coordinates;
        // (`--car-contact`) the bodies' occluder boxes, cooked with them (nothing of the
        // roles draws without `--car-materials`'s shader code); (`--people-motion`) the
        // people's heads held steady in the bake; (`--people-idles`) the wider standing repertoire.
        // (`--car-panels`) the panels' filter and the badges, cooked with the cars' materials.
        // (`--fleet-v4`) the bodies fleet-v4 holds, cooked from its files instead of fleet-v3's.
        let car_materials = args.look.car_materials > 0 || args.look.car_contact > 0;
        let (portrait_hair, actor_style, actor_build) = if has_people {
            crate::scoped_settings::store()
                .and_then(|mut s| portrait_options(&mut s, opts.npc, args.metahuman_actor.is_some()))
                .unwrap_or_else(|err| {
                    eprintln!("agents: using source face and hair: {err:#}");
                    (PortraitHair::Source, PortraitHair::Source.into(), None)
                })
        } else {
            (PortraitHair::Source, PortraitHair::Source.into(), None)
        };
        let cook = eo_agents::library::CookOptions {
            gltf_materials: args.look.pbr.materials(),
            gltf_factors_only: !args.look.pbr.maps(),
            gltf_transmission: args.look.pbr.has(eo_render::brdf::PbrFeatures::TRANSMISSION),
            far_body: opts.car_detail > 0,
            car_materials,
            vehicle_materials: args.game.vehicle_materials.then_some(args.game.finishes),
            car_panels: car_materials && eo_render::agents::car_panels(),
            steady_heads: eo_agents::motion::steady_heads(),
            more_idles: eo_agents::motion::more_idles(),
            // (`--enterable-houses`) the door clips the player plays opening a house's front door
            rich_motions: opts.npc.any_sim() || eo_render::kit::enterable_houses(),
            cabin_windows: opts.occupants,
            vehicle_poses: opts.occupants || args.vehicle_entry || args.bicycle,
            bicycle: args.bicycle,
            handheld_props: opts.npc.props || eo_landmarks::features::subway(),
            carry_grip: opts.npc.carry_grip,
            vehicle_cabins: opts.npc.any_hero(),
            profile_arms: opts.npc.human_proportions || opts.npc.resident_variants,
            sf_patrol_sedan: args.sf_patrol_sedan,
            fleet_v4: args.fleet_v4,
            studio_cars: args.studio_cars,
            fleet_v5: args.fleet_v5,
            sf_city_bus: args.sf_city_bus,
            walk_doors: args.walk_in_vehicles && args.sf_city_bus,
            realistic_gait: eo_agents::motion::realistic_gait(),
            npc_hero_gait: eo_agents::npc_gait::enabled(),
            lounge_motions: args.lounge_motions,
            // (`--npc-life` dogs, `--pigeons`, `--crows`) the animals' models, appended after loading.
            creatures: opts.npc.dogs() || opts.pigeons || opts.crows || (args.beach_life && args.look.water && !opts.npc.no_dogs),
            // (`--no-corridor-life`) SF outdoor human atlas calibration, slope/stair/carry gaits, and corridor props/dogs.
            corridor_life: eo_agents::corridor_life::enabled(),
            // (`--car-damage`) the cars' dent weights (their cages), drawn by agents_dents.wgsl
            car_damage: eo_player::damage::car_damage(),
            high_stop: eo_render::car_lamp_master::car_lamp_master(),
        };
        let imports = Arc::new(std::sync::Mutex::new(kept_imports(&repo)));
        let recipe = LibraryRecipe {
            repo, cache, people, cook, opts, portrait_hair,
            metahuman_actor: args.metahuman_actor.clone(),
            metahuman_fit: args.metahuman_fit.clone(),
            metahuman_crowd: args.metahuman_crowd.clone(),
            actor_style, actor_build, coupe, rail_ground: rt.ground.clone(), imports,
        };
        rt.recipe = Some(recipe.clone());
        let footprints_slot = rt.model_footprints.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("eo-agents-load".into())
            .spawn(move || {
                let _fp_guard = FootprintGuard(footprints_slot.clone());
                let loaded = recipe.load(&Default::default(), Some(&footprints_slot));
                let _ = tx.send(loaded.map_err(|e| format!("{e:#}")));
            })
            .expect("spawn agent library loader");
        rt.lib_rx = Some(rx);
        if !remote_mode {
            rt.restart_sim(world, focus, opts.density);
        }
        rt
    }

    /// Lend the installed model set to a single seeded shots side. Its
    /// first place_agents_after starts the usual simulation, exactly once.
    /// The live simulation waits for posted dt, and gets no post here.
    pub(crate) fn with_shot_agents(
        &mut self, world: &World, args: &Args, run: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        self.check_shot_publication()?;
        // In particular the activity catalog takes rail and shore attachments
        // at each focus. Do not let the shot write the live walk map or life inputs.
        let mut job = Box::new(Self::unloaded(
            world, args, self.opts, false, self.life_shared.parked_start.clone(), Some(self),
        ));
        job.lib = self.lib.clone();
        // Share the timetable and cooked models, never the live platform
        // reservations, attachments or currently visible rail sections.
        job.trains = self.trains.as_ref().map(crate::trains::Network::for_shot);
        // Share the bounded worker only. Each side predicts from its own focus.
        job.footing = self.footing.as_ref().map(|p| p.for_shot());
        job.lib_ready_ms = self.lib_ready_ms;
        job.model_footprints = self.model_footprints.clone();
        job.gg_ground = self.gg_ground.clone();
        self.lend_shot_state(job, run)
    }

    pub(crate) fn check_shot_admission(&self) -> Result<()> {
        anyhow::ensure!(self.opts.on && !self.remote_mode && self.ready() && !self.startup_failed()
            && self.feed.is_some() && self.sim_rx.is_none() && self.lib_rx.is_none()
            && self.traffic_models.is_some() && !self.reset_gpu_history,
            "shot_agents requires attached local agents after a live pump");
        self.check_shot_publication()
    }

    fn publication_current(&self) -> bool {
        !self.cut_pending() && self.last.is_some() && self.feed_posted != 0
            && self.feed_posted == self.feed_taken
    }

    fn check_shot_publication(&self) -> Result<()> {
        anyhow::ensure!(self.publication_current() && !self.reset_traffic,
            "shot_agents requires published local traffic without a pending cut or feed");
        Ok(())
    }

    fn lend_shot_state(&mut self, mut job: Box<Self>, run: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        // Lend the model catalog to one side at a time, including during unwinding.
        struct Loan<'a> {
            live: &'a mut AgentRuntime,
            job: Box<AgentRuntime>,
        }
        impl Drop for Loan<'_> {
            fn drop(&mut self) {
                self.live.traffic_models = self.job.traffic_models.take();
                // One GPU was reused. The paused game's next pump must
                // rewrite lists, poses and damage, without replacing physics.
                self.live.hero_on_gpu = false;
                self.live.reset_gpu_history = true;
            }
        }
        job.traffic_models = self.traffic_models.take();
        let mut loan = Loan { live: self, job };
        run(&mut loan.job)
    }

    fn life_context(&self) -> LifeContext {
        let rain_intensity = f32::from_bits(self.life_shared.rain_bits.load(Ordering::Relaxed));
        LifeContext { parked_start: self.life_shared.parked_start.clone(), walk_map: self.walk_map.clone(), npc: self.opts.npc, places: self.places.clone(), paths: self.paths.clone(), beaver_door: self.beaver_door, supermarket_floor: self.supermarket_floor, hour: self.life_hour, rain_intensity, dog_spots: self.dog_spots.clone(), dog_ground: self.dog_ground.clone() }
    }

    /// (`--npc-life`) The drawn hour the next simulation build starts the residents' day at
    /// (a capture sets its shot's hour before it rebuilds the simulation).
    pub fn set_life_hour(&mut self, hour: f64) {
        self.life_hour = hour;
    }

    /// (`--npc-life` / `--npc-behavior`) Seed rain intensity `[0, 1]` before a capture rebuilds
    /// the simulation so umbrellas, wetness, and shelter detours warm up during `WARMUP_STEPS`.
    pub fn set_life_rain(&mut self, rain: f32) {
        self.life_shared.rain_bits.store(rain.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    /// (`--npc-voice`) Receive latest 60 Hz audio-synced speech visemes from `AudioRuntime::frame`.
    pub fn set_audio_visemes(&mut self, visemes: std::collections::HashMap<u32, eo_agents::morphs::SpeechVisemeInput>) {
        self.audio_visemes = visemes;
    }

    /// (`--shots`) Latest per-walker resident metadata for `frame_npc`.
    pub(crate) fn capture_npc_meta(&self) -> &std::collections::HashMap<u64, CaptureNpcMeta> {
        &self.capture_npc_meta
    }

    /// (`--shots`) Latest walker slots mapping walker keys to drawn `GpuAgent` indices.
    pub(crate) fn capture_walker_slots(&self) -> &[eo_agents::feed::WalkerSlot] {
        &self.walker_slots
    }

    pub(crate) fn measure_capture_live_pose(&self, enabled: bool) {
        if let Some(feed) = &self.feed {
            feed.measure_live_pose(enabled);
        }
    }

    /// Only attribute timing to the feed publication the renderer accepted.
    pub(crate) fn capture_feed_timing(&self) -> Option<(u64, f64, f64)> {
        self.feed.as_ref()?.measured_feed_timing().filter(|&(seq, _, _)| seq == self.feed_taken)
    }

    /// (`--shots`) Force a single fresh feed evaluation at `cam` (after `frame_npc` moves the eye)
    /// so newly framed near-field pedestrians are promoted to full HD Hero slots in frustum.
    pub(crate) fn repost_feed_for_camera(
        &mut self, ctx: &GpuContext, renderer: &Renderer, focus: [f64; 3], cam: &eo_render::camera::Camera,
        select: impl FnOnce(&mut eo_sim::world::Frame),
    ) {
        let Some(sim) = &mut self.sim else { return };
        let mut fr = sim.latest().clone();
        select(&mut fr);
        self.refresh_npc_caches(&fr);
        let live_speech = self.opts.npc.live_motion.then(|| self.build_live_speech_cues(&fr));
        let collection = self.lib.as_ref().and_then(|l| l.meta.metahuman_actor.as_ref()).is_some_and(|c| c.uses_collection());
        let needs_context = self.opts.npc.any_hero() || collection;
        let (live_pose_limit, tint) = self.portrait_budget.resolve(self.opts.npc);
        let view = AgentView::City(Some(cam));
        if let Some(hero) = renderer.agents.get().and_then(|g| g.hero()) {
            hero.set_portrait_view(cam, Some(tint));
        }
        let feed_ctx = needs_context.then(|| eo_agents::feed::FeedContext {
            local_cast: self.local_cast.clone(),
            ..hero_feed_context(renderer, focus, self.last_hour, self.player_hero_input.clone(), collection, live_pose_limit, view)
        });
        if let Some(feed) = &self.feed {
            let mut post_fr = fr;
            deflect_frame_around_subway_openings(&mut post_fr, &self.ground, self.open_arcades.as_deref());
            self.feed_posted = match live_speech {
                Some(cues) => feed.post_visible_with_live_speech(post_fr, self.physical_traffic.clone(), self.driver_eye.filter(|_| self.opts.occupants), feed_ctx, cues),
                None => feed.post_visible_with_context(post_fr, self.physical_traffic.clone(), self.driver_eye.filter(|_| self.opts.occupants), feed_ctx),
            };
        }
        let t = Instant::now();
        while !self.feed_caught_up() && t.elapsed().as_secs_f64() < 5.0 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            self.pump_for_view(ctx, renderer, focus, 0.0, Some(cam));
        }
        self.pump_for_view(ctx, renderer, focus, 0.0, Some(cam));
    }

    fn refresh_npc_caches(&mut self, fr: &eo_sim::world::Frame) {
        use eo_sim::output::{HeldPropKind, ID_NONE};
        let want_realism = self.opts.on && eo_render::agents::npc_realism();
        let want_meta = self.opts.npc.any_sim();
        if !want_realism && !self.npc_realism_cache.is_empty() {
            self.npc_realism_cache.clear();
        }
        if !want_realism && !want_meta {
            return;
        }
        if want_realism {
            self.npc_realism_cache.clear();
        }
        if want_meta {
            self.capture_npc_meta.clear();
        }
        for (ri, b) in fr.regions.iter().enumerate() {
            for nr in &b.npc_rich {
                if nr.walker_id == ID_NONE {
                    continue;
                }
                let key = ((ri as u64) << 32) | u64::from(nr.walker_id);
                if want_realism {
                    let sheltered = nr.held_prop == HeldPropKind::Umbrella || nr.interior_y.is_finite();
                    let flush = nr.expression.flush.max(nr.anger * 0.45 + nr.behavior.exertion * 0.35).clamp(0.0, 1.0);
                    let fear_terror = nr.behavior.fear_terror.clamp(0.0, 1.0);
                    let sweat_exertion = nr.behavior.sweat_exertion.max(nr.behavior.exertion * 0.55).clamp(0.0, 1.0);
                    let audio_jaw = (nr.citizen_id != ID_NONE)
                        .then(|| self.audio_visemes.get(&nr.citizen_id).map(|v| v.jaw_open))
                        .flatten()
                        .unwrap_or(0.0);
                    let speak_open = if nr.behavior.is_speaking {
                        nr.expression.speaking.max(0.35)
                    } else {
                        nr.expression.speaking
                    };
                    let mouth_open_ao = nr
                        .behavior
                        .mouth_open_ao
                        .max(audio_jaw)
                        .max(speak_open * 0.65)
                        .clamp(0.0, 1.0);
                    let rain_wetness = if (self.opts.npc.behavior || self.opts.npc.stories)
                        && (nr.behavior.rain_wetness > 0.0 || sheltered)
                    {
                        Some(if sheltered { nr.behavior.rain_wetness.min(0.15) } else { nr.behavior.rain_wetness })
                    } else {
                        None
                    };
                    self.npc_realism_cache.insert(
                        key,
                        NpcRealismSnap { flush, fear_terror, sweat_exertion, sheltered, rain_wetness, mouth_open_ao },
                    );
                }
                if want_meta {
                    self.capture_npc_meta.insert(
                        key,
                        CaptureNpcMeta {
                            citizen_id: nr.citizen_id,
                            social_state: nr.social_state,
                            social_partner: nr.social_partner,
                            is_speaking: nr.behavior.is_speaking || nr.expression.speaking > 0.05,
                            partner_pos: nr.behavior.conversation_partner_pos,
                            interior: nr.interior_y.is_finite(),
                        },
                    );
                }
            }
        }
    }

    /// (`--npc-live-motion`) Build per-citizen live viseme, conversational gesture, listener, and
    /// physiological cues for `FeedThread::post_visible_with_live_speech`.
    /// Uses live 60 Hz audio visemes from `AudioRuntime` when `--npc-voice` is active, and falls
    /// back seamlessly to `SpeechVisemeTimeline` from `AgentBuffer::npc_dialogue` (or speaking state)
    /// so headless `--shots` and non-audio runs also animate authentic co-articulated lip-sync.
    fn build_live_speech_cues(&mut self, fr: &eo_sim::world::Frame) -> std::collections::HashMap<u64, eo_agents::feed::LiveCitizenSpeechCue> {
        use eo_agents::feed::LiveCitizenSpeechCue;
        use eo_agents::morphs::SpeechVisemeTimeline;
        use eo_sim::output::{HeldPropKind, ID_NONE, SocialState};

        // Prune expired dialogue timelines (or reset if simulation clock went backward).
        let now = fr.time;
        self.dialogue_timelines.retain(|_, (started, tl)| now >= *started - 0.1 && now - *started <= tl.duration_s() as f64 + 1.5);

        // Index latest non-prebuffer dialogue utterance per speaker.
        let mut active_dialogue: std::collections::HashMap<u32, (u64, f64)> = std::collections::HashMap::new();
        for b in &fr.regions {
            for ev in &b.npc_dialogue {
                if ev.lookahead_prebuffer || ev.text.is_empty() {
                    continue;
                }
                self.dialogue_timelines.entry(ev.utterance_id).or_insert_with(|| {
                    let (anger, valence, surprise) = fallback_speech_emotion(ev.emotion_tag, ev.anger, ev.valence);
                    let tl = SpeechVisemeTimeline::from_text(&ev.text, ev.voice_profile.speaking_rate, anger, valence, surprise);
                    (ev.started_at_s, tl)
                });
                let replace = active_dialogue.get(&ev.speaker_id).is_none_or(|&(uid, _)| ev.utterance_id > uid);
                if replace {
                    active_dialogue.insert(ev.speaker_id, (ev.utterance_id, ev.started_at_s));
                }
            }
        }

        let mut out = std::collections::HashMap::new();
        for (ri, b) in fr.regions.iter().enumerate() {
            for nr in &b.npc_rich {
                let mut speech_viseme = (nr.citizen_id != ID_NONE)
                    .then(|| self.audio_visemes.get(&nr.citizen_id).copied())
                    .flatten();
                if speech_viseme.is_none() && nr.citizen_id != ID_NONE {
                    if let Some(&(uid, started)) = active_dialogue.get(&nr.citizen_id) {
                        if let Some((_, tl)) = self.dialogue_timelines.get(&uid) {
                            let elapsed = (now - started).max(0.0) as f32;
                            if !tl.is_finished(elapsed) {
                                speech_viseme = Some(tl.sample(elapsed));
                            }
                        }
                    }
                }
                if speech_viseme.is_none() && (nr.behavior.is_speaking || nr.expression.speaking > 0.05) {
                    const FALLBACK_PHRASES: [&str; 6] = [
                        "Hey, watch out on the crosswalk there!",
                        "Did you see the fog rolling in off the bay?",
                        "Grab a coffee before the rain picks up.",
                        "Meet you down by the ferry plaza in five.",
                        "Whoa, easy there, sidewalk is packed today!",
                        "Yeah, that spot around the corner is great.",
                    ];
                    let idx = (nr.citizen_id as usize) % FALLBACK_PHRASES.len();
                    let tl = SpeechVisemeTimeline::from_text(FALLBACK_PHRASES[idx], 1.0, nr.anger, nr.valence, nr.expression.surprise);
                    let dur = tl.duration_s().max(0.5);
                    let phase = ((now as f32 + (nr.citizen_id % 17) as f32 * 0.19) % dur).max(0.0);
                    let mut v = tl.sample(phase);
                    v.stress_beat = v.stress_beat.max(nr.behavior.speaking_emphasis);
                    speech_viseme = Some(v);
                }

                let listening_engagement = match nr.social_state {
                    SocialState::ChatListen => 0.85,
                    SocialState::ArgueListen => 0.90,
                    SocialState::Greeting | SocialState::Laugh => 0.55,
                    _ if nr.behavior.listening_nod > 0.05 => 0.65,
                    _ => 0.0,
                };
                let partner_pos = nr.behavior.conversation_partner_pos;
                let conversation_partner_world = partner_pos
                    .iter()
                    .all(|v| v.is_finite())
                    .then_some([partner_pos[0] as f32, partner_pos[1] as f32, partner_pos[2] as f32]);
                let sheltered = nr.held_prop == HeldPropKind::Umbrella || nr.interior_y.is_finite();
                let rain_wetness_override = if (self.opts.npc.behavior || self.opts.npc.stories)
                    && (nr.behavior.rain_wetness > 0.0 || sheltered)
                {
                    Some(if sheltered { nr.behavior.rain_wetness.min(0.15) } else { nr.behavior.rain_wetness })
                } else {
                    None
                };

                let has_any = speech_viseme.is_some()
                    || listening_engagement > 0.0
                    || nr.behavior.listening_nod > 0.01
                    || conversation_partner_world.is_some()
                    || rain_wetness_override.is_some()
                    || nr.behavior.sweat_exertion > 0.01;
                if !has_any {
                    continue;
                }
                let cue = LiveCitizenSpeechCue {
                    speech_viseme,
                    listening_engagement,
                    listening_nod: nr.behavior.listening_nod,
                    conversation_partner_world,
                    rain_wetness_override,
                    sweat_exertion: nr.behavior.sweat_exertion,
                };
                if nr.citizen_id != ID_NONE {
                    out.insert(u64::from(nr.citizen_id), cue);
                }
                if nr.walker_id != ID_NONE {
                    out.insert(((ri as u64) << 32) | u64::from(nr.walker_id), cue);
                }
            }
        }
        out
    }

    /// The drawn hour the next build starts at: the corridor and fauna layers, and with `--crowd`
    /// the simulation's own clock, which kept the launch's hour (a cafe drawn at 20:30 ran as at 10:32).
    pub fn set_start_hour(&mut self, hour: f64) {
        crate::trains::set_hour(hour); // (`--platform-riders`)
        self.last_hour = hour;
        self.start_hour = hour;
    }

    /// (`--walk-in-shops`) A shop the kit has just fitted, for the residents to run.
    pub fn open_shop(&self, e: &eo_render::enterable::KitEntry) {
        if let (Some(v), Ok(mut shops)) = (crate::shops::venue(e), self.life_shared.shops.lock())
            && !shops.iter().any(|s| s.building_id == v.building_id)
        {
            println!("walk-in shop: {} in {} at {:.1?}", v.name, v.building_id, v.entrance_outside);
            shops.push(v);
        }
    }

    /// (`--walk-in-shops`) The shops the residents have been told of.
    pub fn shops_open(&self) -> usize {
        self.life_shared.shops.lock().map_or(0, |s| s.len())
    }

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

    /// (`--npc-life`) The legal kerb stalls residents' cars hold now (empty without it).
    pub fn occupied_stalls(&self) -> &std::collections::HashSet<u64> {
        &self.occupied_stalls
    }

    /// A new simulation can immediately reuse every ambient ID. Retire
    /// the whole publication before posting or drawing any of its frames.
    fn retire_publication(&mut self) {
        self.last_portrait_log = None;
        if let Some(feed) = &self.feed {
            feed.replace_world();
        }
        self.last = None;
        self.placed = Default::default();
        self.interp_drawn.clear();
        self.posed_agents.clear();
        self.scratch.clear();
        self.dog_sounds.clear();
        self.drivers.clear();
        self.driver_pose = None;
        self.exiting_driver = None;
        self.stolen_sim_vehicles.clear();
        self.occupied_stalls.clear();
        self.damage_marks.clear();
        self.dent_cars.retire(ambient_vehicle_key);
        self.reset_traffic = true;
        self.reset_gpu_history = true;
        self.interp.clear();
        self.last_hero = None;
        self.hero_on_gpu = false;
        self.walker_slots.clear();
        self.dog_slots.clear();
        self.vehicle_slots.clear();
        self.physical_walkers.clear();
        self.struck.poses.clear();
        self.physical_dogs.clear();
        self.physical_traffic.clear();
        self.traffic_observations = None;
        self.reset_walkers = true;
        self.reset_dogs = true;
        self.last_steps = 0;
        self.last_corridor_steps = 0;
    }

    /// (Re)build the simulation around `focus` at a population density.
    pub fn restart_sim(&mut self, world: &World, focus: [f64; 3], density: u32) {
        self.restart_with_walker_pool(world, focus, density, None, false);
    }

    /// A fixed-step capture may need more pedestrians than the gameplay
    /// preset, without multiplying traffic or changing the next camera.
    pub(crate) fn restart_with_walker_pool(
        &mut self, world: &World, focus: [f64; 3], density: u32, walker_pool: Option<usize>,
        portrait_gallery: bool,
    ) {
        self.portrait_gallery = portrait_gallery;
        self.local_cast = None;
        retire_sim(self.sim.take());
        self.feed = None;
        self.feed_failed = false;
        self.retire_publication();
        self.sim_ready_ms = None;
        self.opts.density = density;
        self.corridor_hour = None;
        // `--crowd`: the start hour, and the frontage survey (none without the switch).
        self.cut_rx = None;
        self.cut_post = None;
        self.last_focus = None;
        // The new world's warm steps read the shared activity catalog before
        // its first frame reaches us. Publish that frame's riders first.
        let _ = self.rail_frame(focus, RiderFrame::Warmup);
        let crowd = self.opts.crowd.then_some(self.start_hour);
        let traffic_density = car_density_on().then_some(self.traffic_hour); // (`--car-density`; None without it)
        let life_ctx = self.life_context();
        let city = self.city.clone();
        let paths = world.paths.clone();
        let street = world.street.as_ref().map(|s| s.world.clone());
        let gas_station_lot = world.gas_station.as_ref().map(|gs| gs.lot_ring_xz());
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
        // (`--pigeons`, `--crows`) the habitats, built once on this thread's first build and kept.
        let want_pigeons = self.opts.pigeons;
        let want_crows = self.opts.crows;
        let habitat_in = self.habitat.clone();
        let crow_habitat_in = self.crow_habitat.clone();
        let habitat_src = self.habitat_src.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("eo-agents-sim-build".into())
            .spawn(move || {
                let r = (|| -> Result<(SimWorld, Arc<eo_sim::native::NativeSource>)> {
                    let mut source = street_traffic_source(&paths, street.as_ref(), structures.as_ref(), levels)?;
                    // (`--busy-streets`) the city's surveyed bikeways as lanes, for the
                    // riders in them.
                    if BUSY_STREETS.load(Ordering::Relaxed) {
                        match eo_data::bikeways::Bikeways::load(&paths) {
                            Ok(b) => source = source.with_bikeways(Arc::new(b)),
                            Err(e) => eprintln!("agents: no bikeways, no riders in the lanes: {e:#}"),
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
                    } else if corridors.is_some() && deck_drawn && BRIDGE_FLOW.load(Ordering::Relaxed) {
                        source.without_roads(|r| r.name == "Golden Gate Bridge");
                    }
                    if let Some(lot) = gas_station_lot {
                        // (`--gas-station`) Drop lot-internal OSM service driveways & wash-bay ways
                        // inside the clipped station parcel so ambient traffic & walkers stay on the
                        // public 19th Ave / Lincoln Way streets and sidewalks instead of clipping
                        // through pump islands or the drive-through car wash tunnel.
                        let hits_lot = |pts: &[[f64; 2]]| {
                            pts.iter().any(|p| eo_street::point_in_ring(p[0], p[1], &lot))
                                || pts.windows(2).any(|w| {
                                    eo_street::point_in_ring(
                                        (w[0][0] + w[1][0]) * 0.5,
                                        (w[0][1] + w[1][1]) * 0.5,
                                        &lot,
                                    )
                                })
                        };
                        source.without_roads(|r| r.highway == "service" && hits_lot(&r.points));
                    }
                    if let Some(c) = &city {
                        // `--crowd`: the fronts, the walks of their own and the plazas', the
                        // drawn walks and kerbs, the mapped crosswalks.
                        let mut walks = walk_paths(&paths, c);
                        if BUSY_STREETS.load(Ordering::Relaxed) {
                            walks.extend(lombard_stair_walks());
                        }
                        if let Some(lot) = gas_station_lot {
                            walks.retain(|w| {
                                !w.points.iter().any(|p| eo_street::point_in_ring(p[0], p[1], &lot))
                                    && !w.points.windows(2).any(|s| {
                                        eo_street::point_in_ring(
                                            (s[0][0] + s[1][0]) * 0.5,
                                            (s[0][1] + s[1][1]) * 0.5,
                                            &lot,
                                        )
                                    })
                            });
                        }
                        let mut sections = vec![];
                        let mut zebras = vec![];
                        if let Some(sw) = &street {
                            let rings = plaza_rings(&paths.repo_root, sw);
                            let inset = source.dims.frontage_zone_m + 0.5 * source.dims.throughway_m;
                            let mut ppaths = plaza_paths(&rings, inset);
                            if eo_landmarks::features::corridor_plaza_arch() {
                                ppaths = prune_paths_around_zones(ppaths, corridor_arch_obstacle_zones(), PLAZA_PATH_OBSTACLE_CLEARANCE_M);
                                ppaths = prune_paths_around_zones(ppaths, corridor_cafe_obstacle_zones(), PLAZA_PATH_OBSTACLE_CLEARANCE_M);
                            }
                            walks.extend(ppaths);
                            // Reusable citywide rail boarding island walkways (`--transit-stops`) &
                            // connected waterfront promenade / open arcade / pier walkways (`--corridor-plaza-arch`).
                            if eo_landmarks::features::transit_stops() {
                                if let Ok((_, all_p)) = eo_landmarks::transit_stops::platforms() {
                                    let centre = eo_landmarks::ferry_building::spec().tower.centre_surveyed;
                                    let (islands, _) = eo_landmarks::transit_stops::corridor_platforms(&all_p, centre, eo_landmarks::tram::CORRIDOR_M);
                                    let tracks = eo_landmarks::tram::load_corridor_ways(&paths.repo_root, centre).unwrap_or_default();
                                    walks.extend(transit_platform_walk_paths(&islands, &tracks));
                                }
                            }
                            if eo_landmarks::features::corridor_plaza_arch() {
                                walks.extend(ferry_corridor_walk_paths());
                            }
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
                    let mut cfg = region_config(density, crowd, traffic_density, life_ctx.npc);
                    if let Some(limit) = walker_pool {
                        set_shot_walker_pool(&mut cfg, limit);
                    }
                    let mut w = build_sim_with(&source, focus, density, crowd, cfg, corridors, WARMUP_STEPS, &life_ctx);
                    if let Some(src) = habitat_src {
                        let pigeon_hab = if want_pigeons {
                            Some(habitat_in.unwrap_or_else(|| {
                                let g = crate::fauna::build(&src);
                                eprintln!("{}", g.line());
                                g.habitat
                            }))
                        } else {
                            None
                        };
                        let crow_hab = if want_crows {
                            Some(crow_habitat_in.unwrap_or_else(|| {
                                let g = crate::fauna::build_crow(&src);
                                eprintln!("{}", g.crow_line());
                                g.habitat
                            }))
                        } else {
                            None
                        };
                        let mut p = eo_sim::fauna::Pigeons::new_with_species(pigeon_hab, crow_hab, SEED_INT);
                        p.handle().set_hour(hour0);
                        p.begin(
                            Some([focus[0], focus[1]]),
                            w.regions.iter().flat_map(|r| r.out.walkers.iter().map(move |a| [r.out.origin[0] + a.pos[0] as f64, r.out.origin[1] + a.pos[2] as f64])),
                        );
                        p.step(eo_sim::consts::FIXED_STEP_S);
                        p.write_output();
                        w.fauna = Some(p);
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
        let knock = parked::parked_knock();
        cw.contact_traffic.set_parked_knock(knock);
        // The first replacement feed can arrive before physics next runs.
        // Release old bodies before matching even identical IDs and models.
        if std::mem::take(&mut self.reset_traffic) {
            cw.damage.book.retire_vehicles(ambient_vehicle_key);
            cw.damage.taken.retain(|&id, _| !ambient_vehicle_key(id));
            ContactTraffic::sync(cw, bodies, near, speed, weather, []);
        }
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
                let id = ((ri as u64) << 32) | u64::from(a.id);
                if stolen.contains(&id) { return None; }
                let (x, z) = (r.origin[0] + a.pos[0] as f64, r.origin[1] + a.pos[2] as f64);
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
                let parked = knock && a.flags & eo_sim::output::FLAG_PARKED != 0;
                Some(TrafficTarget { speed: a.speed, model, parked, pose: TrafficPose {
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
            if stolen.contains(&id) { return None; }
            if kind >= PRESENTED_LENGTH.len() || !nearby(id, a.pos[0] as f64, a.pos[2] as f64) {
                return None;
            }
            let (chassis, _, model) = models.select(lib, a.id, a.kind)?;
            let parked = knock && a.flags & eo_sim::output::FLAG_PARKED != 0;
            Some(TrafficTarget { speed: a.speed, model, parked, pose: TrafficPose {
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

    fn start_local_sim(&mut self, world: SimWorld, src: Arc<eo_sim::native::NativeSource>) -> AsyncSim {
        self.local_cast = if !self.portrait_gallery
            && self.recipe.as_ref().is_some_and(|recipe| recipe.metahuman_actor.is_some())
            && let Some(region) = world.regions.first()
        {
            // The population has already warmed up. Blocked births leave gaps,
            // and the first delivered frame can omit some of these walkers.
            let mut ids: Vec<_> = region.crowd.walkers.iter().map(|w| u64::from(w.key)).collect();
            ids.sort_unstable();
            ids.truncate(eo_agents::library::metahuman::MAX_NAMED_ACTORS);
            Some(ids.into())
        } else {
            None
        };
        let mut sim = start_async(world, src, self.life_shared.clone(), self.opts.npc.vehicles);
        // A crowd cut replaces the simulator after the clip set up its clock.
        if self.capture_feed_timeout.is_some() {
            sim.set_sync_capture(true);
        }
        sim
    }

    pub(super) fn make_feeder(&self, lib: Arc<Library>) -> anyhow::Result<Feeder> {
        let mut feeder = Feeder::new(lib, self.ground.clone(), self.structures.clone(), SEED_INT)?;
        feeder.walk_map = self.walk_map.clone();
        feeder.separate = self.opts.crowd;
        feeder.driver_eye = self.driver_eye.filter(|_| self.opts.occupants);
        feeder.driver_far = parked::driver_reach(self.opts.car_detail);
        feeder.parked_occupants = parked::parked_occupants() && self.opts.occupants;
        feeder.plazas = self.plazas.lock().unwrap().clone();
        feeder.open_arcades = self.open_arcades.clone();
        feeder.decks = self.decks.clone();
        feeder.crowd_walls = self.crowd_walls.clone();
        feeder.bridge_walk = self.bridge_walk.clone();
        feeder.life.handheld_props = self.opts.npc.props; // (`--npc-life`)
        feeder.life.skinned_dogs = self.opts.npc.dogs(); // (`--npc-life`, `--no-npc-dogs`)
        feeder.life.no_npc_dogs = self.opts.npc.no_dogs;
        feeder.life.npc_fade = eo_render::agents::npc_fade(); // (`--npc-fade`)
        feeder.corridor_life = eo_agents::corridor_life::enabled(); // (`--no-corridor-life`)
        if self.opts.npc.any_hero() {
            // Near-field poses share a bounded palette across the cast.
            let n = &self.opts.npc;
            feeder.hero = eo_agents::feed::FeedHeroConfig {
                live_pose: true,
                max_live_slots: if self.opts.hero_hyper { 64 } else { eo_render::people_hero::HERO_PLAY_MAX_SLOTS },
                live_radius_m: if self.opts.hero_hyper {
                    eo_agents::pose_pool::LIVE_POSE_RADIUS_M
                } else {
                    eo_render::people_hero::HERO_PLAY_DRAW_RADIUS_M
                },
                seated_drivers: n.vehicles && !(n.daily && self.opts.occupants),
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
        if eo_landmarks::features::subway() || eo_landmarks::features::corridor_plaza_arch() {
            let mut filtered = frame.clone();
            deflect_frame_around_subway_openings(&mut filtered, &self.ground, self.open_arcades.as_deref());
            feeder.build(&filtered, &mut instances);
        } else {
            feeder.build(frame, &mut instances);
        }
        self.walker_slots.clone_from(&feeder.walker_slots);
        self.vehicle_slots.clone_from(&feeder.vehicle_slots);
        self.drivers.clone_from(&feeder.drivers);
        // (`--npc-hero`) the held frame's heroes too.
        let mut last_hero = (feeder.hero.live_pose && !feeder.hero_output.instances.is_empty()).then(|| Arc::new(std::mem::take(&mut feeder.hero_output)));
        let mut last = Arc::new(instances);
        let plazas = self.plazas.lock().unwrap().clone();
        for (zones, margin, elevated_only) in [
            (subway_opening_zones(), SUBWAY_WELL_CLEARANCE_M, false),
            (corridor_arch_obstacle_zones(), CORRIDOR_OBSTACLE_CLEARANCE_M, false),
            (corridor_cafe_obstacle_zones(), CORRIDOR_OBSTACLE_CLEARANCE_M, false),
            (ferry_mezzanine_obstacle_zones(), CORRIDOR_OBSTACLE_CLEARANCE_M, true),
        ] {
            clamp_fed_output_with_surfaces_layer(&mut last, &mut self.walker_slots, &mut last_hero, self.lib.as_deref(), &self.ground, plazas.as_deref(), self.open_arcades.as_deref(), self.decks.as_deref(), self.bridge_walk.as_deref(), zones, margin, elevated_only);
        }
        self.last_hero = last_hero;
        self.hero_on_gpu = false;
        self.last = Some(last);
        self.placed = Default::default();
    }

    fn sync_people_bodies(&mut self, people: &mut eo_player::people_contact::PeopleBodies,
        world: &mut eo_player::CollisionWorld, near: glam::Vec3, player_feet: Option<glam::DVec3>, contacts: bool, impacts: bool) {
        use eo_player::people_contact::WalkingBodies;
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
            if slot.action.is_some_and(|p|p.pose.anchored() || p.moving.is_some() || p.entrance) { return None; }
            if !visible || !impacts || !(nearby || retained) { return None; }
            Some(walker_target(slot, a))
        });
        if world.walking_bodies.jointed_falls() {
            // From this pose they fall when a car knocks them down.
            world.walking_bodies.drawn = self.last.as_ref().zip(self.lib.as_ref()).map(|(last, lib)| struck::drawn(last.clone(), self.last_hero.clone(), lib.clone()));
        }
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

    fn sync_dog_bodies(
        &mut self,
        world: &mut eo_player::CollisionWorld,
        player_feet: glam::DVec3,
        active: bool,
    ) {
        use eo_player::dog_contact::{DogBodies, DogTarget};
        if self.reset_dogs {
            DogBodies::sync(world, []);
            self.reset_dogs = false;
        }
        let visible = active && self.opts.on && !self.hide_people;
        if !visible || self.dog_slots.is_empty() {
            if !world.dog_bodies.is_empty() {
                DogBodies::sync(world, []);
            }
            return;
        }
        let base = self.last.as_deref().map(Vec::as_slice).unwrap_or(&[]);
        let people = eo_data::groundscale::people() as f32;
        let lib = self.lib.as_deref();
        let targets = self.dog_slots.iter().filter_map(|slot| {
            let a = base.get(slot.index)?;
            let mut leash_anchor = slot.owner_hand;
            let mut owner_vel = slot.owner_vel;
            if slot.owner_id != 0
                && let Some(op) = self.physical_walkers.get(&slot.owner_id)
                && let Some(mut owner) = base.get(slot.owner_index).copied()
            {
                owner.pos = op.feet;
                owner.rot = op.rotation;
                owner.speed = op.walking_speed;
                let fwd = glam::Quat::from_array(op.rotation) * glam::Vec3::Z;
                owner_vel = [fwd.x * op.walking_speed, 0.0, fwd.z * op.walking_speed];
                if let Some(lib) = lib
                    && let Some((wrist, fingers, _, _)) = eo_agents::rig::right_hand(lib, &owner)
                {
                    leash_anchor = Some((wrist + fingers * (0.07 * people)).to_array());
                }
            }
            Some(DogTarget {
                id: slot.id,
                owner_id: slot.owner_id,
                model: a.model,
                feet: slot.feet,
                drawn: a.pos,
                scale: a.scale,
                heading: slot.heading,
                phase: slot.phase,
                stride_m: slot.stride_m,
                speed: slot.speed,
                action_in_place: slot.action_in_place,
                leash_anchor,
                owner_vel,
                collar_from_feet: slot.collar_offset,
                leash_length: slot.leash_length,
            })
        });
        DogBodies::sync_with_focus(world, targets, Some(player_feet));
    }

    pub fn sync_local_bodies(&mut self, vehicles: &mut TrafficBodies, people: &mut eo_player::people_contact::PeopleBodies,
        player: &eo_player::Player, cw: &mut eo_player::CollisionWorld, physical: bool, impacts: bool, dog_physics: bool, props: Option<&crate::props::PropsRuntime>) {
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
        self.sync_dog_bodies(cw, feet, physical && dog_physics);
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

    /// Use the actual published body and paint, including resident variants.
    pub fn try_steal_nearby_vehicle(&mut self, selected: u64, player: &mut eo_player::Player, cw: &mut eo_player::CollisionWorld,
        visual: &mut PlayerVisual, traffic: &mut TrafficBodies, props: &mut crate::props::PropsRuntime,
        mut access: Option<&mut crate::car_access::CarAccess>) -> bool {
        if self.remote_mode || !self.opts.on || player.mode != eo_player::Mode::OnFoot { return false; }
        let Some(lib) = self.lib.as_deref() else { return false };
        let feet = player.character.feet();
        let drawn = self.last.as_deref().map_or(&[][..], |a| a.as_slice());
        for mut choice in self.reachable_cars(player, access.is_some()).into_iter().filter(|c| c.id == selected && c.reachable_handle(lib, feet).is_some()) {
            let id = choice.id;
            if self.opts.npc.daily && self.opts.npc.any_sim() && access.is_some() {
                choice.driver = self.drivers.get(&id).and_then(|&i| drawn.get(i)).copied();
            }
            if !choice.claim(lib, player, cw, visual, traffic, access.as_deref_mut()) { continue; }
            if id >> 62 == 1 {
                props.take_parked(id);
                self.parked.retain(|car| parked_id(car) != id);
            } else if let Some(sim) = &self.sim {
                self.stolen_sim_vehicles.insert(id);
                if let Some(landing) = access.as_ref().and_then(|a|a.boarding.as_ref()?.driver_landing()) {
                    self.exiting_driver = Some((id, landing.to_array()));
                    self.driver_pose = None;
                    sim.take_occupied(id, feet.to_array(), player.yaw);
                } else {
                    sim.take_traffic_vehicle(id, feet.to_array(), player.yaw);
                }
            }
            self.physical_traffic.remove(&id);
            return true;
        }
        false
    }

    /// Fit any player vehicle collider whose rendered body has measured mirror-trimmed
    /// chassis bounds in `Library`. Idempotent once fitted per vehicle slot.
    pub fn fit_player_vehicles(
        &mut self,
        visual: &mut PlayerVisual,
        player: &mut eo_player::Player,
        cw: &mut eo_player::CollisionWorld,
    ) {
        if let Some(lib) = self.lib.as_deref() {
            if let Some(evidence) = &mut self.vehicle_ground {
                fit_player_vehicles_observed(lib, visual, player, cw, Some(evidence));
            } else {
                fit_player_vehicles_with_lib(lib, visual, player, cw);
            }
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
            let mut car = eo_player::vehicle::Vehicle::spawn_with_bounds(
                cw,
                config.spec(),
                datum,
                yaw,
                glam::Vec3::from_array(geom.min_xyz_m),
                glam::Vec3::from_array(geom.max_xyz_m),
            );
            if let Some(cabin) = vehicle_cabin(lib, model_id, eo_data::groundscale::vehicles() as f32) {
                car.fit_cabin(cw, cabin);
            }
            if body == "localCoupe" && lib.meta.workshop_id.is_some() {
                let m = &lib.models[model_id as usize];
                car.fit_workshop_wheels(m.wheel, m.wheel_radius);
            }
            player.vehicles.push(car);
            let idx = player.vehicles.len() - 1;
            visual.mark_fitted_chassis(idx, body.to_string());
            idx
        } else {
            player.spawn_vehicle(cw, x, z, yaw)
        }
    }

    /// The contact-physics traffic and walkers to draw this frame; `alpha` (`Player::step_alpha`,
    /// None with `--no-player-interp`) draws the driven cars between their last two physics steps.
    pub fn publish_physical_poses(&mut self, cw: &eo_player::CollisionWorld, alpha: Option<f64>) {
        // A paused scene can publish without syncing bodies first.
        if self.reset_traffic { return; }
        self.physical_traffic.clear();
        self.physical_traffic.extend(cw.contact_traffic.poses_at(cw, alpha).map(|(id, p, r, v)| (id, (p, r, v))));
        self.wrecks.clear();
        self.wrecks.extend(cw.contact_traffic.wrecks());
        let mut observations = map_traffic_observations(
            cw.contact_traffic.active_observations(cw),
            &self.ground,
            self.structures.as_deref(),
        );
        observations.extend_from_slice(&self.left_cars);
        if let Some(sim) = &self.sim {
            sim.set_traffic_observations(observations);
            self.traffic_observations = None;
        } else {
            self.traffic_observations = Some(observations);
        }
        self.physical_walkers.clear();
        self.physical_walkers.extend(cw.walking_bodies.poses(&cw.physics));
        self.struck.poses.clear();
        self.struck.poses.extend(cw.walking_bodies.jointed(&cw.physics));
        self.physical_dogs.clear();
        self.physical_dogs.extend(cw.dog_bodies.poses(&cw.physics));
        if !self.physical_dogs.is_empty() {
            for s in &mut self.dog_sounds {
                if let Some(p) = self.physical_dogs.get(&s.key) {
                    s.pos = p.feet;
                    s.vel = p.velocity;
                }
            }
        }
    }

    /// (`--car-damage`) the drawn cars' crash marks from `book` (`damage_marks`), each frame
    /// the record is kept (the play world's own, or the server's copy online).
    pub fn publish_damage(&mut self, book: &eo_player::damage::DamageBook) {
        // Physics may be paused after the cut and still own the retired world's records.
        if self.reset_traffic && !self.remote_mode { return; }
        damage_marks(&self.vehicle_slots, book, &mut self.damage_marks);
        if self.lib.as_ref().is_some_and(|l| l.dents.is_some()) {
            self.dent_cars.publish(book); // (the dents drawn: the library holds the cars' cages)
        }
    }

    /// Set (or clear) the on-foot position the fauna layer reacts to (used by `--clip` flushes).
    /// (a clip's `flock`) One pigeon flock where the clip says (needs `--pigeons`).
    pub fn set_fauna_staged(&self, staged: Option<([f64; 2], u8)>) {
        if let Some(f) = &self.fauna {
            f.set_staged(staged.map(|([x, z], n)| ([x, self.ground.y(x, z), z], n)));
        }
    }

    /// (a clip's `dog_walk`) The walker and their dog for this frame: `walk` is
    /// (from, to, m/s), `t` the clip's time. None clears them.
    pub(crate) fn set_clip_dog(&mut self, walk: Option<([f64; 2], [f64; 2], f64)>, t: f64, focus: [f64; 3]) {
        self.clip_extras.clear();
        let (Some(walk), Some(lib)) = (walk, self.lib.as_deref()) else { return };
        crate::corridor_life::dog_walk(lib, &self.ground, self.decks.as_deref(), focus, walk, t, &mut self.clip_extras);
    }

    pub fn set_fauna_player(&self, pos: Option<[f64; 3]>) {
        if let Some(f) = &self.fauna {
            f.set_player(pos);
        }
    }

    /// The player's own body at `share` (0 to 1) of its picture: the shader dithers it away
    /// (`SF_NPC_FADE`, the colour's high byte). After [`set_player_entry`](Self::set_player_entry).
    pub fn fade_player(&mut self, share: f32) {
        let lib = self.lib.as_deref();
        let person = |model: u32| lib.and_then(|lib| lib.models.get(model as usize)).is_some_and(|m| m.class == eo_agents::CLASS_PERSON);
        fade_player(&mut self.extras, share, person);
    }

    /// (`--car-wreck-cleanup`) Take away each wreck that is far off and out of the player's
    /// sight: off the road, out of the simulation and out of the picture. `eye` and `forward`
    /// are the lens's; `mirrors`: the player sits behind them.
    pub fn clear_far_wrecks(&mut self, eye: glam::DVec3, forward: glam::DVec3, mirrors: bool) {
        if !eo_data::drive_next::on("car-wreck-cleanup") {
            self.wreck_places.clear();
            return;
        }
        for &id in &self.wrecks {
            self.wreck_places.entry(id).or_default();
        }
        // where each is now: its body while it has one, else its picture
        let drawn = self.last.as_deref().map_or(&[][..], |a| a.as_slice());
        for (id, at) in self.wreck_places.iter_mut() {
            if let Some((p, _, _)) = self.physical_traffic.get(id) {
                *at = Vec3::from(*p);
            } else if let Some(car) = self.vehicle_slots.iter().find(|s| s.id == *id).and_then(|s| drawn.get(s.index)) {
                *at = Vec3::from(car.pos);
            }
        }
        let gone: Vec<u64> = self.wreck_places.iter()
            .filter(|&(_, at)| *at != Vec3::ZERO && gone_from_sight(eye, forward, at.as_dvec3(), mirrors))
            .map(|(&id, _)| id).collect();
        let Some(sim) = &self.sim else { return };
        for id in gone {
            self.wreck_places.remove(&id);
            self.stolen_sim_vehicles.insert(id);
            self.physical_traffic.remove(&id);
            sim.remove_traffic_vehicle(id);
        }
    }

    /// Traffic is to see the live editor's cars too: those of `extras` from `from` on. After
    /// [`set_traffic_obstacle`](Self::set_traffic_obstacle), which starts the list afresh.
    pub fn see_placed_cars(&mut self, from: usize) {
        if let Some(lib) = self.lib.as_deref() {
            let placed = self.extras.get(from..).unwrap_or_default();
            self.left_cars.extend(placed_car_observations(&lib.meta.driver_cabins, placed, &self.ground, self.structures.as_deref()));
        }
    }

    /// No player any more (a still or a camera's own flight after a played clip).
    pub fn leave_player(&mut self) {
        (self.played, self.on_foot_player, self.traffic_obstacle) = (false, None, None);
    }

    pub fn set_traffic_obstacle(&mut self, player: &eo_player::Player, cw: &eo_player::CollisionWorld) {
        self.played = true;
        let i = match player.mode {
            eo_player::Mode::Driving(i) => i,
            eo_player::Mode::OnFoot | eo_player::Mode::Boating(_) | eo_player::Mode::Cycling(_) => 0,
        };
        if self.opts.npc.any_sim() {
            // (`--npc-life` / `--npc-behavior`) the player's feet and kinematics, for gaze, venues & intent prediction.
            let feet = player.position(cw);
            let pos = [feet.x, feet.y, feet.z];
            if let Ok(mut slot) = self.life_shared.player_pos.lock() {
                *slot = Some(pos);
            }
            if self.opts.npc.behavior || self.opts.npc.stories {
                let now = Instant::now();
                let vel = match self.last_player_kinematics {
                    Some((prev, prev_t)) => {
                        let dt = now.duration_since(prev_t).as_secs_f64();
                        if dt > 1e-4 && dt < 0.5 {
                            [(pos[0] - prev[0]) / dt, (pos[1] - prev[1]) / dt, (pos[2] - prev[2]) / dt]
                        } else {
                            [player.yaw.sin() * player.ground_speed, 0.0, player.yaw.cos() * player.ground_speed]
                        }
                    }
                    None => [player.yaw.sin() * player.ground_speed, 0.0, player.yaw.cos() * player.ground_speed],
                };
                self.last_player_kinematics = Some((pos, now));
                if let Ok(mut kslot) = self.life_shared.player_kinematics.lock() {
                    *kslot = Some((pos, vel, player.yaw));
                }
            }
        }
        if let Some(f) = &self.fauna {
            // (`--pigeons`) the player on foot flushes a flock; in a car it does not.
            let feet = (player.mode == eo_player::Mode::OnFoot).then(|| player.position(cw)).map(|p| [p.x, p.y, p.z]);
            f.set_player(feet);
        }
        self.on_foot_player = None;
        // (`--walk-in-vehicles`) a rider is not in the road: the vehicle must not brake for them
        if player.mode == eo_player::Mode::OnFoot && player.character.grounded && !player.riding() {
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
        self.left_cars = player.vehicles.iter().enumerate().filter(|&(k, _)| k != i).map(|(_, car)| {
            let p = car.datum(cw);
            let level = surface_level(&self.ground, self.structures.as_deref(), p.x, p.y, p.z);
            eo_sim::vehicles::TrafficObservation {
                fleet_id: None,
                obstacle: TrafficObstacle { pos: [p.x, p.z], yaw: car.yaw(cw), length: car.spec.length, width: car.spec.width, level },
                surface_y: p.y,
            }
        }).collect();
    }

    /// (`AGENT_INTERP`) Whether the feed's builds are drawn at the display time this frame.
    fn interp_on(&self) -> bool {
        AGENT_INTERP.load(Ordering::Relaxed)
            && !self.remote_mode
            && self.last_hero.as_deref().is_none_or(|h| h.instances.is_empty())
    }

    /// (`--capture-lock`) The feed has built the newest frame posted to it and that build is
    /// taken (true with no feed). The feed builds only the newest frame posted, so a capture
    /// that posts faster than it builds skips frames, and the frames it built decide each
    /// walker's stride.
    pub fn feed_caught_up(&self) -> bool {
        self.feed.is_none() || self.feed_taken >= self.feed_posted
    }

    /// Locked clips take the posted feed in the same pump, even if the worker
    /// would otherwise finish between two draws. Ordinary play never waits.
    pub(crate) fn lock_capture_feed(&mut self, timeout: Option<std::time::Duration>) {
        self.capture_feed_timeout = timeout;
    }

    pub(crate) fn capture_feed_current(&self) -> bool {
        self.opts.on && self.ready() && self.feed.is_some() && self.publication_current()
    }

    fn can_take_feed(&self, feed: &FeedThread) -> bool {
        self.capture_feed_timeout.is_none_or(|timeout| {
            self.feed_taken >= self.feed_posted || feed.wait_until_built(self.feed_posted, timeout)
        })
    }

    fn rider_time(&self, frame: RiderFrame) -> Option<f64> {
        let locked = self.capture_feed_timeout.is_some();
        let time = match frame {
            RiderFrame::Warmup if !locked => return None,
            RiderFrame::Warmup => WARMUP_STEPS as f64 * eo_sim::consts::FIXED_STEP_S,
            // Loading pumps still have the previous world's clock.
            RiderFrame::Draw(_) if locked && self.sim_rx.is_some() => return None,
            RiderFrame::Draw(time) => time,
        };
        Some(self.rail_view_time.unwrap_or(time))
    }

    // The train supplies transforms and the resident feed owns the riders.
    fn rail_frame(&mut self, focus: [f64; 3], frame: RiderFrame) -> Vec<GpuAgent> {
        let mut rail = Vec::new();
        let Some(map) = &self.walk_map else { return rail };
        let Some(time) = self.rider_time(frame) else { return rail };
        let anchors = std::cell::RefCell::new(Vec::new());
        if let Some(network) = &mut self.trains {
            network.append_with_riders(focus, time, &mut rail,
                self.lib.as_deref().filter(|_| !self.hide_people), Some(&anchors));
        } else if self.capture_feed_timeout.is_none() {
            return rail;
        }
        let mut anchors = anchors.into_inner();
        if !anchors.is_empty() || !self.rail_anchors.is_empty() {
            anchors.sort_unstable_by_key(|a| a.key);
            self.rail_anchors = Arc::new(anchors);
            map.activities.attachments(self.rail_anchors.clone());
        }
        rail
    }

    /// Once a frame on the render thread, before `Renderer::update`.
    pub fn pump(&mut self, ctx: &GpuContext, renderer: &Renderer, focus: [f64; 3], dt: f64) -> AgentFrameStats {
        self.pump_for_view(ctx, renderer, focus, dt, None)
    }

    pub(crate) fn pump_for_view(&mut self, ctx: &GpuContext, renderer: &Renderer, focus: [f64; 3], dt: f64, incoming: Option<&eo_render::camera::Camera>) -> AgentFrameStats {
        self.pump_for_scene(ctx, renderer, focus, dt, AgentView::City(incoming))
    }

    pub(crate) fn pump_for_scene(&mut self, ctx: &GpuContext, renderer: &Renderer, focus: [f64; 3], dt: f64, view: AgentView<'_>) -> AgentFrameStats {
        let t0 = Instant::now();
        let mut st = AgentFrameStats::default();
        let player_car_proof = self.player_car_proof.take();
        // the city's camera (none while another frame's camera is on screen).
        let incoming = match view {
            AgentView::City(camera) => camera,
            AgentView::Parked => None,
        };
        let evidence_camera = if let Some(evidence) = &mut self.vehicle_ground {
            evidence.clear();
            match (std::mem::take(&mut self.vehicle_ground_armed), view) {
                (true, AgentView::City(Some(camera))) => Some(camera),
                _ => None,
            }
        } else { None };
        if let Some(rx) = &self.lib_rx {
            match rx.try_recv() {
                Ok(r) => {
                    self.lib_rx = None;
                    match r {
                        Ok((lib, traffic_models, issue, trains)) => {
                            self.trains = trains;
                            if let Some(issue) = issue {
                                eprintln!("agents: {issue}");
                                self.errors.push(issue);
                            }
                            if let Some(id) = &lib.meta.workshop_id {
                                eprintln!("agents: registered workshop vehicle {id}, texture maps enabled: {}", library_features(&lib).pbr.maps());
                            }
                            let attached = eo_render::look::with_shader_features(library_features(&lib), || {
                                renderer.attach_agents_with(ctx, &lib, self.opts.car_detail)
                            });
                            if let Err(e) = attached {
                                self.errors.push(format!("agent renderer: {e:#}"));
                                eprintln!("agents: renderer failed: {e:#}");
                                // The loader is consumed. Keep startup_failed() true and
                                // never report a library ready without its renderer.
                                return st;
                            }
                            if let Some(a) = renderer.agents.get() {
                                self.dress_gpu(a);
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
                            // (`--pigeons`, `--crows`) the flocks' inputs, and the habitats kept for a rebuild.
                            self.fauna = w.fauna.as_ref().map(|p| p.handle());
                            if let Some(p) = &w.fauna {
                                if self.opts.pigeons {
                                    self.habitat = Some(p.habitat().clone());
                                }
                                if let Some(ch) = p.crow_habitat() {
                                    self.crow_habitat = Some(ch.clone());
                                }
                            }
                            if self.opts.crowd {
                                self.source = Some(src.clone()); // `--crowd`: a cut builds from it
                            }
                            self.sim = Some(self.start_local_sim(w, src));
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
                    Ok(f) => {
                        self.feed = Some(FeedThread::start(f));
                        self.last_portrait_log = None;
                        // a new feed counts its posts from 0
                        self.feed_posted = 0;
                        self.feed_taken = 0;
                    }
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
            if std::mem::take(&mut self.reset_gpu_history) {
                g.retire_simulation(&ctx.queue);
                g.set_dents(&ctx.queue, &[]);
            }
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
        // The portrait selects an existing adult in the camera even with live poses disabled.
        let collection = self.lib.as_ref().and_then(|l| l.meta.metahuman_actor.as_ref()).is_some_and(|c| c.uses_collection());
        // Use the same view for the pose request and the upload's draw
        // selection. Frozen shots can reuse a pose without a new feed frame.
        let view = match view {
            AgentView::City(_) if !collection && !self.opts.npc.people_portrait => AgentView::City(None),
            view => view,
        };
        let (live_pose_limit, tint) = self.portrait_budget.resolve(self.opts.npc);
        if let AgentView::City(Some(cam)) = view && let Some(hero) = gpu.and_then(|g| g.hero()) {
            hero.set_portrait_view(cam, Some(tint));
        }
        let needs_context = self.opts.npc.any_hero() || collection;
        let (last_hour, player) = (self.last_hour, self.player_hero_input.clone());
        let mut struck: Vec<u64> = self.struck.poses.keys().copied().collect();
        struck.sort_unstable();
        let local_cast = self.local_cast.clone();
        let placed = self.placed.requested.clone().filter(|_| self.opts.npc.live_pose);
        let feed_ctx = || needs_context.then(|| eo_agents::feed::FeedContext {
            struck: struck.clone(), local_cast: local_cast.clone(), placed: placed.clone(),
            ..hero_feed_context(renderer, focus, last_hour, player.clone(), collection, live_pose_limit, view)
        });
        if let Some(sim) = &mut self.sim {
            if let Some(obs) = self.traffic_observations.take() {
                sim.set_traffic_observations(obs);
            }
            // walkers go round a film or free camera near the ground.
            let film = !self.played;
            // a clip: round its whole path from the first frame, not only where
            // the camera is now.
            let eyes = match &self.shot_crowd {
                Some(shot) => shot.path_eyes(CAMERA_POINT_SPACING_M),
                None => incoming.map(|c| c.eye).into_iter().collect(),
            };
            // `following_gap` keeps centres a walker's width and this width apart, halved.
            let wide = 2.0 * eo_agents::attached::CAMERA_ROOM_M - eo_sim::consts::WALKER_WIDTH_M;
            sim.set_camera(eyes.into_iter().filter(|e| film && (f64::from(e.y) - self.ground.y(f64::from(e.x), f64::from(e.z))).abs() < 2.5).map(|e| {
                eo_sim::vehicles::TrafficObstacle { pos: [f64::from(e.x), f64::from(e.z)], yaw: 0.0, level: 0, length: wide, width: wide }
            }).collect());
            sim.post_local(dt, &[(0, Focus { x: focus[0], z: focus[1], yaw: focus[2] })], self.traffic_obstacle, self.on_foot_player);
            let fr = sim.latest();
            self.sim_time = fr.time;
            clock_read = true;
            // a new frame: the regions or the corridor layer stepped (it keeps its own count).
            if self.cut_post == Some(0) || fr.steps != self.last_steps || fr.corridor_steps != self.last_corridor_steps {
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
                    self.stolen_sim_vehicles.retain(|&id| {
                        if self.vehicle_slots.iter().any(|s| s.id == id) { return true; }
                        if id >> 63 != 0 {
                            fr.corridor.iter().any(|v| v.id == id as u32)
                        } else {
                            fr.regions.get((id >> 32) as usize).is_some_and(|r| r.vehicles.iter().any(|v| v.id == id as u32))
                        }
                    });
                }
                let mut post_fr_snap = fr.clone();
                if let Some(selected) = &mut self.walker_selection {
                    selected.available = Some(cap_walkers(&mut post_fr_snap, selected.eye, selected.cap));
                }
                self.refresh_npc_caches(&post_fr_snap);
                let live_speech = self.opts.npc.live_motion.then(|| self.build_live_speech_cues(&post_fr_snap));
                if let Some(feed) = &self.feed {
                    let mut post_fr = post_fr_snap;
                    deflect_frame_around_subway_openings(&mut post_fr, &self.ground, self.open_arcades.as_deref());
                    let seq = match live_speech {
                        Some(cues) => feed.post_visible_with_live_speech(post_fr, self.physical_traffic.clone(), self.driver_eye.filter(|_| self.opts.occupants), feed_ctx(), cues),
                        None => feed.post_visible_with_context(post_fr, self.physical_traffic.clone(), self.driver_eye.filter(|_| self.opts.occupants), feed_ctx()),
                    };
                    self.feed_posted = seq;
                    if self.cut_post == Some(0) {
                        self.cut_post = Some(seq); // `--crowd`: the cut's first frame
                    }
                }
            }
        } else if let Some(mut fr) = self.remote.take() {
            // the server's world, interpolated by the online client.
            self.sim_time = fr.time;
            clock_read = true;
            if let Some(feed) = &self.feed {
                if let Some(visits) = &mut self.remote_visits {
                    visits.append(&mut fr, [focus[0], focus[1]], last_hour);
                }
                deflect_frame_around_subway_openings(&mut fr, &self.ground, self.open_arcades.as_deref());
                self.feed_posted = feed.post_visible_with_context(fr, std::mem::take(&mut self.remote_traffic), self.driver_eye.filter(|_| self.opts.occupants), feed_ctx());
            }
        }
        if clock_read {
            self.follow_clock(renderer);
        }
        let mut portrait_feed = None;
        if let Some(feed) = &self.feed {
            if !self.can_take_feed(feed) {
                // Leave any older result in the mailbox. The clip rejects a late feed.
                return st;
            }
            let (out, ms) = feed.take_with_walkers();
            if let Some((mut o, seq)) = out {
                self.placed.accept(&mut o);
                portrait_feed = o.portrait.map(|p| (o.time, p));
                self.feed_taken = seq;
                let plazas = self.plazas.lock().unwrap().clone();
                for (zones, margin, elevated_only) in [
                    (subway_opening_zones(), SUBWAY_WELL_CLEARANCE_M, false),
                    (corridor_arch_obstacle_zones(), CORRIDOR_OBSTACLE_CLEARANCE_M, false),
                    (corridor_cafe_obstacle_zones(), CORRIDOR_OBSTACLE_CLEARANCE_M, false),
                    (ferry_mezzanine_obstacle_zones(), CORRIDOR_OBSTACLE_CLEARANCE_M, true),
                ] {
                    clamp_fed_output_with_surfaces_layer(&mut o.agents, &mut o.walkers, &mut o.hero, self.lib.as_deref(), &self.ground, plazas.as_deref(), self.open_arcades.as_deref(), self.decks.as_deref(), self.bridge_walk.as_deref(), zones, margin, elevated_only);
                }
                if self.opts.on && eo_render::agents::npc_realism() && !self.npc_realism_cache.is_empty() {
                    let agents_mut = Arc::make_mut(&mut o.agents);
                    let mut idx_to_key: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
                    for slot in &o.walkers {
                        if let Some(&snap) = self.npc_realism_cache.get(&slot.id) {
                            apply_npc_realism_ext(snap, agents_mut.get_mut(slot.index), None);
                            idx_to_key.insert(slot.index, slot.id);
                        }
                    }
                    if let Some(hero_arc) = o.hero.as_mut() {
                        let hero_mut = Arc::make_mut(hero_arc);
                        for inst in &mut hero_mut.instances {
                            let agent_idx = inst.mesh_slice[3] as usize;
                            if let Some(&key) = idx_to_key.get(&agent_idx) {
                                if let Some(&snap) = self.npc_realism_cache.get(&key) {
                                    // Cavity occlusion estimates viseme area. The articulated jaw
                                    // already supplies its own aperture and temporal limit.
                                    let mut snap = snap;
                                    if let Some(a) = agents_mut.get(agent_idx)
                                        && self.lib.as_deref().is_some_and(|lib| eo_agents::pose_pool::portrait_speech_rig(lib, a.model))
                                    {
                                        snap.mouth_open_ao = 0.;
                                    }
                                    apply_npc_realism_ext(snap, None, Some((inst, &mut hero_mut.morph_weights)));
                                }
                            }
                        }
                    }
                }
                self.walker_slots = o.walkers;
                self.dog_slots = o.dogs;
                self.vehicle_slots = o.vehicles;
                self.drivers = o.drivers;
                if self.driver_pose.is_some_and(|(key,_,_)| o.landed_drivers.contains(&key)) {
                    self.driver_pose = None;
                }
                self.dog_sounds = o.dog_sounds;
                if self.interp_on() {
                    self.interp.push(o.agents.clone(), o.time);
                }
                self.last = Some(o.agents);
                self.last_hero = o.hero; // (`--npc-hero`)
                self.hero_on_gpu = false;
                if self.cut_post.is_some_and(|p| p > 0 && seq >= p) {
                    self.cut_post = None; // `--crowd`: the cut's street is what is drawn
                }
            }
            st.feed_ms = ms;
        }
        // (`--no-agent-interp`: the newest build) the traffic and people at the display time
        let interp_on = self.interp_on();
        let mut drawn_interp = false;
        if interp_on {
            self.interp.advance(dt);
            if self.last.as_ref().is_some_and(|l| self.interp.holds(l)) {
                let lib = self.lib.as_deref();
                drawn_interp = self.interp.draw(|m| lib.and_then(|l| l.models.get(m as usize)).is_some_and(|m| m.class == eo_agents::CLASS_VEHICLE), &mut self.interp_drawn);
                // An authored move or scrub is a cut. The nearby simulation row
                // the interpolator paired by distance may be a different actor.
                if drawn_interp && let Some(rows) = &self.last {
                    self.placed.restore_rows(rows, &mut self.interp_drawn);
                }
            }
        } else {
            self.interp.clear();
        }
        // the clock the scripted extras (Dolores visitors, subway commuters) are posed at
        let pose_time = if drawn_interp { self.interp.clock().unwrap_or(self.sim_time) } else { self.sim_time };
        if let Some(g) = gpu {
            if self.opts.on {
                let mut rail = self.rail_frame(focus, RiderFrame::Draw(pose_time));
                let lens_clear_on = self.hide_near.is_empty()
                    && self.on_foot_player.is_none()
                    && self.driver_eye.is_none()
                    && self.opts.crowd
                    && !self.opts.npc.any_hero()
                    && eo_landmarks::features::corridor_plaza_arch();
                // Moving riders attach phones after the feed and append them
                // with the train. Test the settled rider against the same
                // capture exclusions that filter the original feed below.
                let hide = &self.hide_near;
                let lib = self.lib.as_deref();
                let visible = |a: &GpuAgent| {
                    if lens_clear_on {
                        return !should_clear_lens_agent(a, focus, lib, SHOT_LENS_PERSON_CLEAR_M);
                    }
                    if hide.is_empty() { return true; }
                    let model = lib.and_then(|l| l.models.get(a.model as usize));
                    let body = model.map_or(3., |m| m.radius * a.scale.max(1.));
                    !hide.iter().any(|(p, r)| {
                        (a.pos[0] - p[0]).hypot(a.pos[2] - p[2]) < *r + body
                    })
                };
                let ordered = !self.hide_people && self.hide_near.is_empty() && !lens_clear_on
                    && self.stolen_sim_vehicles.is_empty();
                let city = matches!(view, AgentView::City(_));
                // A filtered list draws baked people. Resolve the same hand
                // before the prop and owner indices are compacted.
                let baked_props = city && !ordered && !self.hide_people && self.last_hero.is_some()
                    && self.walker_slots.iter().any(|s| s.held.is_some_and(|h| h.live));
                let riders = self.walk_map.is_some() && self.walker_slots.iter().any(|s|
                    s.action.is_some_and(|a|a.moving.is_some()));
                let base: &[GpuAgent] = if drawn_interp { &self.interp_drawn } else { self.last.as_deref().map(|v| v.as_slice()).unwrap_or(&[]) };
                let mut struck_hero = None;
                let base = if !baked_props && !riders && self.physical_walkers.is_empty() && self.physical_traffic.is_empty() && self.physical_dogs.is_empty() {
                    base
                } else {
                    self.posed_agents.clear();
                    self.posed_agents.extend_from_slice(base);
                    if !self.physical_walkers.is_empty() {
                        apply_walker_poses(&mut self.posed_agents, &self.walker_slots, &self.physical_walkers, self.lib.as_deref());
                        let plazas = self.plazas.lock().unwrap().clone();
                        clamp_posed_walkers_around_subway_openings(&mut self.posed_agents, &self.walker_slots, &self.ground, plazas.as_deref(), self.open_arcades.as_deref(), self.decks.as_deref(), self.bridge_walk.as_deref());
                        if !self.struck.poses.is_empty() && let (Some(lib), Some(fed)) = (&self.lib, &self.last) {
                            let hero = self.last_hero.clone().unwrap_or_default();
                            struck_hero = Some(self.struck.pose(&hero, &mut self.posed_agents, fed, &self.walker_slots, &self.physical_walkers, lib));
                        }
                    }
                    if !self.physical_dogs.is_empty() {
                        apply_dog_poses(&mut self.posed_agents, &self.dog_slots, &self.physical_dogs, self.lib.as_deref());
                    }
                    if !self.physical_traffic.is_empty() {
                        apply_vehicle_poses(&mut self.posed_agents, &self.vehicle_slots, &self.physical_traffic);
                        apply_walk_doors(&mut self.posed_agents, &self.vehicle_slots, self.walk_doors);
                        let hazards = hazard_flags(self.sim_time);
                        for slot in self.vehicle_slots.iter().filter(|s| self.wrecks.contains(&s.id)) {
                            if let Some(a) = self.posed_agents.get_mut(slot.index) { a.flags |= hazards }
                        }
                        if self.opts.npc.daily && let Some(lib) = &self.lib {
                            for slot in &self.vehicle_slots {
                                if let Some(&i) = self.drivers.get(&slot.id) {
                                    let car = self.posed_agents[slot.index];
                                    let driver = &mut self.posed_agents[i];
                                    if let Some(cabin) = lib.meta.driver_cabins.get(&car.model) {
                                        driver.rot = car.rot;
                                        driver.pos = (Vec3::from(car.pos) + glam::Quat::from_array(car.rot) * (Vec3::from(cabin.seat)*car.scale)).to_array();
                                    }
                                }
                            }
                        }
                    }
                    if riders {
                        for slot in &self.walker_slots {
                            let Some(action) = slot.action else {continue};
                            let Some(key) = action.moving else {continue};
                            let Some(body) = self.posed_agents.get_mut(slot.index) else {continue};
                            let Ok(i) = self.rail_anchors.binary_search_by_key(&key, |a|a.key) else {
                                body.scale = 0.;
                                continue;
                            };
                            let anchor = &self.rail_anchors[i];
                            body.pos = anchor.feet.map(|x|x as f32);
                            body.rot = anchor.rotation;
                            body.steer = anchor.lighting;
                            if !self.hide_people && visible(body)
                                && let Some(lib) = lib
                                && let Some(family) = eo_agents::feed::visit_motion(action.pose)
                                && let Some(phone) = eo_agents::feed::person_held_phone_instance(lib,body,family) {
                                rail.push(phone);
                            }
                        }
                    }
                    if baked_props && let Some(lib) = self.lib.as_deref() {
                        for slot in &self.walker_slots {
                            let Some(held) = slot.held.filter(|h| h.live) else { continue };
                            let body = &self.posed_agents[slot.index];
                            if let Some(prop) = slot.baked_prop(lib, body) {
                                self.posed_agents[held.index] = prop;
                            }
                        }
                    }
                    self.posed_agents.as_slice()
                };
                let vehicle_source_base = base;
                // (`--car-damage`) the dented cars as posed, before the list's filters move them
                self.one_car.watch(&mut self.dent_cars.watched);
                self.dent_cars.find(base, &self.vehicle_slots, &self.extras, &self.dent_extras);
                // Only stale feed frames can still contain the original traffic car.
                let remaining;
                let (base, removed): (&[GpuAgent], &[usize]) = if self.stolen_sim_vehicles.is_empty() {
                    (base, &[])
                } else {
                    remaining = takeover::without_taken(base, &self.vehicle_slots, &self.stolen_sim_vehicles, &self.drivers);
                    self.dent_cars.removed(&remaining.1);
                    (&remaining.0, &remaining.1)
                };
                // Interpolation preserves the latest draw order. Takeovers and
                // both carrier filters compact that same prefix.
                let mut cards = (city && eo_render::rt_scene::lumen_evidence::enabled()).then(|| {
                    card_feed::Publication::new(vehicle_source_base.len(), &self.vehicle_slots, &self.walker_slots, removed)
                });
                // without the simulated people (the people pass A/B).
                let mut filtered = Vec::new();
                let base: &[GpuAgent] = if self.hide_people {
                    let lib = self.lib.as_deref();
                    filter_carriers(&mut self.dent_cars, cards.as_mut(), base, &mut filtered, &self.walker_slots, removed,
                        |a| lib.is_none_or(|l| l.models.get(a.model as usize).is_none_or(|m| m.class != eo_agents::CLASS_PERSON)));
                    &filtered
                } else {
                    base
                };
                // Hiding people above also retired all their handheld slots.
                let carriers = if self.hide_people { &[][..] } else { self.walker_slots.as_slice() };
                let dolores_on = self.walk_map.is_none() && !self.hide_people && crate::dolores_visitors::active_near(focus);
                if !self.hide_people && self.lib.as_ref().is_some_and(|l| !l.meta.people_models.is_empty()) {
                    if let Some(footing) = &mut self.footing {
                        footing.update(focus, dt);
                    }
                }
                let corridor_on = self.walk_map.is_none() && !self.hide_people && !self.remote_mode && crate::corridor_life::active_near(focus);
                let water_visitors = self.water_life.as_mut().is_some_and(|life| {
                    let ready = life.prepare(self.lib.as_deref().filter(|_| !self.hide_people), &self.ground, self.decks.as_deref(), focus, renderer.look.time_of_day());
                    if let Some(map) = &self.walk_map {
                        life.register(&map.activities, ready);
                        return false;
                    }
                    ready
                });
                let subway_extra_on = self.walk_map.is_none() && !self.hide_people && !self.extra_people.is_empty();
                let subway_capture_on = self.walk_map.is_none() && !self.hide_people && !subway_extra_on && crate::subway_life::active_near(focus);
                let tod_now = renderer.look.time_of_day();
                let night_headlight_cull_on = eo_landmarks::features::corridor_plaza_arch()
                    && (tod_now < 6.5 || tod_now > 17.5);
                let mut driver_extras_start = None;
                let waiting = self.placed.waiting();
                let list: &[GpuAgent] = if waiting.is_empty() && self.extras.is_empty() && self.driver_pose.is_none() && self.parked.is_empty() && self.hide_near.is_empty() && !lens_clear_on && !night_headlight_cull_on && self.remap_people.is_empty() && !dolores_on && !corridor_on && !water_visitors && !subway_extra_on && !subway_capture_on && self.trains.is_none() && incoming.is_none() && self.clip_extras.is_empty() { // + parked; + hide_near; + lens_clear; + night_headlight_cull; + remap_people; + dolores_visitors; + corridor_life; + water_life; + subway_life; + trains
                    base
                } else {
                    self.scratch.clear();
                    if self.hide_near.is_empty() && !lens_clear_on {
                        self.scratch.extend_from_slice(base);
                    } else {
                        filter_carriers(&mut self.dent_cars, cards.as_mut(), base, &mut self.scratch, carriers, removed, visible);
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
                    // The base may have shrunk during carrier filtering. Keep
                    // the actual prefix before appending owned vehicle rows.
                    driver_extras_start = Some(self.scratch.len());
                    if let Some(cards) = &mut cards {
                        cards.owned(self.scratch.len(), &self.extras, &self.dent_extras);
                    }
                    self.scratch.extend_from_slice(&self.extras);
                    if !self.hide_people {
                        self.scratch.extend(waiting.iter().map(|p| p.body).filter(visible));
                    }
                    if let Some((_, body, _)) = self.driver_pose {
                        self.scratch.push(body);
                    }
                    if self.walk_map.is_some() {
                        self.scratch.extend_from_slice(&rail);
                    } else if let Some(network) = self.trains.as_mut() {
                        let people = self.lib.as_deref().filter(|_| !self.hide_people);
                        network.append(focus, self.rail_view_time.unwrap_or(pose_time), &mut self.scratch, people);
                    }
                    if dolores_on {
                        if let Some(lib) = self.lib.as_deref() {
                            crate::dolores_visitors::append_visitors(lib, &self.ground, self.decks.as_deref(), focus, pose_time, &mut self.scratch);
                        }
                    }
                    if corridor_on {
                        if let Some(lib) = self.lib.as_deref() {
                            let before = self.scratch.len();
                            crate::corridor_life::append_people(lib, &self.ground, self.decks.as_deref(), focus, pose_time, &mut self.scratch);
                            let corridor_lens_clear = self.on_foot_player.is_none()
                                && self.driver_eye.is_none()
                                && self.opts.crowd
                                && !self.opts.npc.any_hero()
                                && eo_landmarks::features::corridor_plaza_arch();
                            if corridor_lens_clear || !self.hide_near.is_empty() || !self.extras.is_empty() {
                                let hide = &self.hide_near;
                                let extras = &self.extras;
                                let mut i = before;
                                while i < self.scratch.len() {
                                    let a = &self.scratch[i];
                                    let too_close_lens = corridor_lens_clear
                                        && should_clear_lens_agent(a, focus, Some(lib), 2.15_f32);
                                    let in_hide_near = hide.iter().any(|(p, r)| {
                                        let body_r = lib.models.get(a.model as usize).map(|m| m.radius * a.scale.max(1.0)).unwrap_or(0.45);
                                        (a.pos[0] - p[0]).hypot(a.pos[2] - p[2]) < *r + body_r
                                    });
                                    let hits_extra = extras.iter().any(|e| {
                                        (a.pos[0] - e.pos[0]).hypot(a.pos[2] - e.pos[2]) < 1.35
                                    });
                                    if too_close_lens || in_hide_near || hits_extra {
                                        self.scratch.swap_remove(i);
                                    } else {
                                        i += 1;
                                    }
                                }
                            }
                        }
                    }
                    if water_visitors && let (Some(life), Some(lib)) = (&mut self.water_life, self.lib.as_deref()) {
                        life.append(lib, focus, self.rail_view_time.unwrap_or(pose_time), renderer.look.time_of_day(), &mut self.scratch);
                    }
                    if subway_extra_on {
                        self.scratch.extend_from_slice(&self.extra_people);
                    } else if subway_capture_on {
                        if let Some(lib) = self.lib.as_deref() {
                            crate::subway_life::append_capture_commuters(lib, &self.ground, focus, self.rail_view_time.unwrap_or(pose_time), &mut self.scratch);
                        }
                    }
                    if let Some(cards) = &mut cards {
                        cards.parked(self.scratch.len(), &self.parked);
                    }
                    if self.dent_cars.finding() {
                        let first = self.scratch.len();
                        self.dent_cars.see(self.parked.iter().enumerate().map(|(i, a)| (parked_id(a), first + i, a)));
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
                    if parked::parked_occupants() && self.opts.occupants && !self.hide_people
                        && let (Some(lib), Some(eye)) = (self.lib.as_deref(), self.driver_eye)
                    {
                        let cars = self.parked.iter().map(|original| {
                            let mut car = *original;
                            if let Some(&(pos, rot, _)) = self.physical_traffic.get(&parked_id(original)) {
                                (car.pos, car.rot) = (pos, rot);
                            }
                            (parked_id(original), car)
                        });
                        parked::seat(&mut self.scratch, lib, cars, eye, parked::driver_reach(self.opts.car_detail));
                    }
                    if night_headlight_cull_on {
                        let mirrors = self.player_at_wheel && eo_render::rt_reflect::mirror::active();
                        suppress_offscreen_vehicle_headlights(&mut self.scratch, focus, self.lib.as_deref(), mirrors);
                    }
                    // (a clip's `dog_walk`) its walker, dog and lead.
                    self.scratch.extend_from_slice(&self.clip_extras);
                    // the pieces appended above too (corridor walkers' dogs and leads),
                    // and what the filters left without its person (eo-agents attached.rs).
                    if let (Some(lib), Some(cam)) = (self.lib.as_deref(), incoming) {
                        // no person in the lens, then nothing left without its person.
                        let film = !self.played;
                        let piece = |m| eo_agents::attached::piece_of(lib, m);
                        match self.shot_crowd.as_mut() {
                            Some(shot) => shot.clear(piece, &mut self.scratch),
                            None => eo_agents::attached::clear_camera(piece, cam.eye, cam.forward(), film, &mut self.scratch),
                        };
                        if film && eo_agents::platform_riders::on() {
                            self.eye_start.clear(piece, cam.eye, &mut self.scratch);
                        }
                    }
                    if let Some(lib) = self.lib.as_deref()
                        && eo_agents::alive::on()
                    {
                        // standing people watch a train that is near.
                        let class = |a: &GpuAgent| lib.models.get(a.model as usize).map(|m| (m.class, m.skeleton));
                        let cars: Vec<[f32; 2]> = self.scratch.iter().filter(|a| a.clip & 255 == 1 && class(a).is_some_and(|c| c.1 == eo_agents::rail::RAIL)).map(|a| [a.pos[0], a.pos[2]]).collect();
                        let held: Vec<[f32; 2]> = self.scratch.iter().filter(|a| eo_agents::attached::piece_of(lib, a.model) == eo_agents::attached::Piece::Held).map(|a| [a.pos[0], a.pos[2]]).collect();
                        eo_agents::alive::turn_to(|a| a.clip == eo_agents::CLIP_IDLE && a.speed < 0.1 && a.flags & eo_agents::AGENT_PLAYER == 0 && class(a).is_some_and(|c| c.0 == eo_agents::CLASS_PERSON), &cars, &held, &mut self.scratch);
                    }
                    if let (Some(lib), Some(at)) = (self.lib.as_deref(), self.give_way_at) {
                        riders_give_way(lib, at, &mut self.scratch);
                    }
                    if let Some(lib) = self.lib.as_deref() {
                        eo_agents::attached::hide_strays(|m| eo_agents::attached::piece_of(lib, m), &mut self.scratch);
                    }
                    &self.scratch
                };
                // (`--interior-light`) the buses' saloons are rooms, so the street's lamps stop at them
                if eo_render::room_base::asked() || eo_render::true_sources::on() {
                    if let Some(lib) = self.lib.as_deref() {
                        publish_buses(lib, list, [focus[0], focus[1]], renderer.look.time_of_day());
                    }
                }
                let list = self.lib.as_deref().and_then(|lib| self.bus_livery.dress(list, lib, |row, rows| g.bus_livery_table(&ctx.queue, row, rows))).unwrap_or(list);
                let list = self.lib.as_deref().and_then(|lib| self.live_paint.repaint(list, lib)).unwrap_or(list);
                let list = self.lib.as_deref().and_then(|lib| self.car_parts.dress(list, lib, |i, rows| g.vehicle_profile(&ctx.queue, i, rows))).unwrap_or(list);
                let marked = self.lib.as_deref().and_then(|lib| self.one_car.mark(list, self.dent_cars.found(), lib));
                g.set_own_wear(marked.map_or(&[], |m| m.1));
                let list = marked.map_or(list, |m| m.0);
                // (`--npc-hero`) with the heroes when the list keeps the feed's order (no person hidden).
                let hero = self.last_hero.as_deref().filter(|h| city && ordered && !h.instances.is_empty());
                let actors = cards.map(|c| c.finish(list)).unwrap_or_default();
                st.uploaded = match hero {
                    // no new hero frame: the list alone, as without the hero (a capture's people
                    // step on the pumps' timing).
                    Some(h) if self.physical_walkers.is_empty() && self.hero_on_gpu && !g.hero_selection_changed(h) => {
                        g.upload_keeping_heroes_identified(&ctx.queue, list, &actors)
                    }
                    Some(h) if self.physical_walkers.is_empty() => {
                        self.hero_on_gpu = true;
                        g.upload_hero_output_identified(&ctx.queue, list, h, &actors).0
                    }
                    Some(h) => {
                        self.hero_on_gpu = false; // moved onto this pump's walkers: written each pump
                        let patched = patch_hero_with_physical_walkers(struck_hero.as_ref().unwrap_or(h), list);
                        g.upload_hero_output_identified(&ctx.queue, list, &patched, &actors).0
                    }
                    None => {
                        self.hero_on_gpu = false;
                        if g.hero().is_some() {
                            g.upload_heroes(&ctx.queue, Default::default());
                        }
                        g.upload_identified(&ctx.queue, list, &actors)
                    }
                };
                if let (Some(evidence), Some(camera), Some(lib)) =
                    (&mut self.vehicle_ground, evidence_camera, self.lib.as_ref())
                    && city && g.enabled()
                {
                    let sources = vehicle_ground_evidence::Sources {
                        base: vehicle_source_base, moving: &self.vehicle_slots, parked: &self.parked,
                        extras: &self.extras, owned: &self.dent_extras, physical: &self.physical_traffic,
                    };
                    let uploaded = &list[..st.uploaded];
                    evidence.capture(uploaded, lib, camera, sources);
                    if let Some((frame, driver)) = player_car_proof {
                        evidence.capture_player_proof(
                            uploaded, lib, camera, sources, frame, driver, driver_extras_start,
                        );
                    } else {
                        evidence.capture_starter(
                            uploaded, list.len(), lib, camera, sources, driver_extras_start,
                            self.traffic_models.as_ref().map_or(&[][..], |m| m.chassis.as_slice()),
                        );
                    }
                }
                // A feed selection and an accepted upload are different events.
                // The renderer reports encoded passes later, after submission.
                if let Some((time, p)) = portrait_feed
                    && eo_render::devlog::channel_on(eo_render::devlog::Channel::Sim)
                    && let Some(actor) = g.portrait()
                {
                    use serde_json::json;
                    let city = city && g.enabled();
                    let posed = self.last_hero.as_ref().is_some_and(|h| h.instances.iter().any(|i|
                        i.mesh_slice[0] == actor.base_vertex && Some(i.mesh_slice[3] as usize) == p.agent_index));
                    let upload = g.hero().filter(|_| city && posed).and_then(|h| h.uploaded_portrait(actor.model, actor.base_vertex))
                        .filter(|(_, i)| Some(i.mesh_slice[3] as usize) == p.agent_index);
                    let draws = upload.and_then(|_| g.hero().map(|h| h.portrait_draws()));
                    let row = upload.and_then(|(slot, _)| draws.as_ref()?.as_array()?.iter().find(|r| r["slot"] == slot));
                    let pose = upload.ok_or("not_uploaded")
                        .and_then(|(slot, inst)| portrait_hand_rows(row, slot, &inst, actor.model));
                    let pose_status = match &pose { Ok(_) => "complete_in_frustum", Err(reason) => *reason };
                    let lib = self.lib.as_deref();
                    let bind = lib.and_then(|l| l.meta.metahuman_actor.as_ref()?.actor_bind(actor.model));
                    let held = upload.and_then(|(_, inst)| {
                        if !ordered || actor.fit_sha256.is_none() {
                            return None;
                        }
                        portrait_held(&p, &self.walker_slots, lib?,
                            self.last.as_deref()?, &list[..st.uploaded], actor.model, &inst, bind?, pose.as_ref().ok()?)
                    });
                    let held_status = if p.held.is_none() { "no_emitted_handheld" }
                        else if !ordered { "filtered_list" }
                        else if actor.fit_sha256.is_none() || bind.is_none() { "fitted_bind_unavailable" }
                        else if pose.is_err() { pose_status }
                        else if held.is_none() { "attachment_or_wrist_mismatch" }
                        else { "verified" };
                    let state = PortraitLogState {
                        walker_id: p.walker_id, city, uploaded: upload.is_some(), pose_status, held_status,
                        // A pickup, release, change of hand, or completed grip transition
                        // is logged immediately, but only if the actual item was uploaded.
                        held: held.as_ref().and(p.held).map(PortraitHeldState::new),
                    };
                    if portrait_log_due(self.last_portrait_log, time, state) {
                        self.last_portrait_log = Some((time, state));
                        let walker = p.agent_index.and_then(|i| self.last.as_ref()?.get(i));
                        let final_feet = p.agent_index.filter(|_| ordered).and_then(|i| list.get(i)).map(|a| a.pos);
                        let rejection = if !city { Some("inactive_camera") }
                            else if !ordered { Some("filtered_list") }
                            else if p.walker_id.is_none() { Some("no_binding") }
                            else if p.agent_index.is_none() { Some("absent") }
                            else if !posed { Some("not_posed") }
                            else if upload.is_none() { Some("not_uploaded") }
                            else { None };
                        let accepted = upload.map(|(slot, inst)| {
                            let face = row.filter(|_| pose.is_ok());
                            json!({
                                "slot":slot, "lod":row.map(|r| &r["lod"]), "position_scale":inst.pos_scale,
                                "agent_index":inst.mesh_slice[3], "pose_slot":inst.rig_info[0],
                                "body_in_frustum":row.map(|r| &r["body_in_frustum"]),
                                "head_in_frustum":row.map(|r| &r["head_in_frustum"]),
                                "pose_status":pose_status, "pose_upload":face.map(|r| &r["pose_upload"]),
                                "blink":face.map(|_| inst.eye_target[3]), "physiology":face.map(|_| inst.physiology),
                                "held_status":held_status, "held":held,
                            })
                        });
                        eo_render::devlog::info(eo_render::devlog::Channel::Sim, &format!("portrait {}", json!({
                            "feed_seq":self.feed_taken, "time_s":time, "model":actor.model, "city":city,
                            "search":p, "walkers":self.walker_slots.len(), "feet_m":walker.map(|a| a.pos),
                            "alpha":walker.map(|a| a.color >> 24), "posed":posed, "upload":accepted,
                            "post_contact_feet_m":final_feet, "reason":rejection,
                            "pose_status":pose_status, "held_status":held_status,
                        })));
                    }
                }
                // (`--car-damage`) the dented ones of the cars just uploaded (each frame: the upload forgets them)
                if let Some(dents) = self.lib.as_ref().and_then(|l| l.dents.as_ref()).filter(|_| g.dents_on()) {
                    g.set_dents(&ctx.queue, &self.dent_cars.draws(dents, &list[..st.uploaded], focus));
                }
                g.upload_car_screen(&ctx.queue, &self.screen_rows);
                st.upload_bytes = st.uploaded * std::mem::size_of::<GpuAgent>()
                    + g.upload_openings(&ctx.queue, &self.opening_rows)
                    + g.upload_hero_player(&ctx.queue, &self.hero_rows)
                    + self.workshop_pose.as_ref().map_or(0, |pose| g.upload_instruments(&ctx.queue, pose));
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
                            self.fauna = w.fauna.as_ref().map(|p| p.handle());
                            let sim = self.start_local_sim(w, src);
                            retire_sim(self.sim.replace(sim));
                            self.retire_publication();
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
        let pigeon_hab = self.opts.pigeons.then(|| self.habitat.clone()).flatten();
        let crow_hab = self.opts.crows.then(|| self.crow_habitat.clone()).flatten();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("eo-agents-sim-cut".into())
            .spawn(move || {
                let mut w = build_sim(&src, focus, density, Some(hour), car_density_on().then_some(hour), None, CUT_WARMUP_STEPS, &life_ctx);
                if pigeon_hab.is_some() || crow_hab.is_some() {
                    let mut p = eo_sim::fauna::Pigeons::new_with_species(pigeon_hab, crow_hab, SEED_INT);
                    p.handle().set_hour(hour);
                    p.begin(
                        Some([focus[0], focus[1]]),
                        w.regions.iter().flat_map(|r| r.out.walkers.iter().map(move |a| [r.out.origin[0] + a.pos[0] as f64, r.out.origin[1] + a.pos[2] as f64])),
                    );
                    p.step(eo_sim::consts::FIXED_STEP_S);
                    p.write_output();
                    w.fauna = Some(p);
                }
                let _ = tx.send(Ok(w));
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
    pub fn settle(&mut self, ctx: &GpuContext, renderer: &Renderer, focus: [f64; 3], cam: &eo_render::camera::Camera, timeout_s: f64) {
        if !self.opts.crowd {
            return;
        }
        let t = Instant::now();
        self.pump_for_view(ctx, renderer, focus, 0.0, Some(cam));
        while self.cut_pending() && t.elapsed().as_secs_f64() < timeout_s {
            std::thread::sleep(std::time::Duration::from_millis(2));
            self.pump_for_view(ctx, renderer, focus, 0.0, Some(cam));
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
        let birds = [
            model(eo_agents::creatures::PIGEON_CLOSED.name),
            model(eo_agents::creatures::PIGEON_OPEN.name),
            model(eo_agents::creatures::CROW_CLOSED.name),
            model(eo_agents::creatures::CROW_OPEN.name),
        ];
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

    /// A held still can identify the walker only while the live hero and
    /// its ordered feed are current. A reused array index alone is ambiguous.
    pub(crate) fn capture_walker_id(&self, model: u32, index: usize, position_scale: [f32; 4]) -> Option<u64> {
        let publication = self.feed.as_ref().map(|_| (self.feed_posted, self.feed_taken));
        self.published_walker_id(model, index, position_scale, publication)
    }

    fn published_walker_id(
        &self, model: u32, index: usize, position_scale: [f32; 4], publication: Option<(u64, u64)>,
    ) -> Option<u64> {
        let (posted, taken) = publication?;
        if !self.hero_on_gpu || taken == 0 || posted != taken {
            return None;
        }
        let a = self.last.as_ref()?.get(index)?;
        if a.model != model || [a.pos[0], a.pos[1], a.pos[2], a.scale] != position_scale {
            return None;
        }
        let mut owners = self.walker_slots.iter().filter(|w| w.index == index);
        let id = owners.next()?.id;
        owners.next().is_none().then_some(id)
    }

    #[cfg(unix)]
    pub(crate) fn arm_vehicle_ground(&mut self, requested: impl FnOnce() -> bool) -> bool {
        self.vehicle_ground_armed = self.vehicle_ground.is_some() && requested();
        self.vehicle_ground_armed
    }

    /// Call before the actual agent pump, after arm_vehicle_ground.
    /// The expected presentation and active driving index belong to this
    /// request, never to the next unrelated upload.
    pub(crate) fn arm_player_car_proof(&mut self, frame: u64, driver_index: usize, requested: bool) {
        self.player_car_proof = (self.vehicle_ground.is_some() && requested && frame > 0)
            .then_some((frame, driver_index));
        self.vehicle_ground_armed |= self.player_car_proof.is_some();
    }

    /// Call after the winning submission has completed. The optional atlas
    /// must be from this frame's existing AtlasCandidate. Its raw winning
    /// agent words are discarded after the join, including on failure.
    pub(crate) fn player_car_proof(
        &self, frame: u64, cam: &eo_render::camera::Camera, viewport: [u32; 2],
        cw: &eo_player::CollisionWorld, player: &eo_player::Player, mut atlas: Option<&mut serde_json::Value>,
    ) -> Option<serde_json::Value> {
        let result = self.vehicle_ground.as_ref().zip(self.lib.as_ref())
            .map(|(evidence, lib)| evidence.player_proof(lib, frame, cam, viewport, cw, player, atlas.as_deref()));
        if let Some(atlas) = atlas.as_deref_mut() {
            headlamps::finish_report(atlas);
        }
        result
    }

    /// Optional evidence from the accepted CPU upload for the current city camera.
    pub(crate) fn vehicle_ground_evidence(&self, cam: &eo_render::camera::Camera, viewport: [u32; 2],
        cw: &eo_player::CollisionWorld, player: &eo_player::Player,
        solve: Option<(u64, u64)>, upload_tick: u64,
        reservation: impl FnOnce() -> Option<(std::sync::Weak<eo_sim::stalls::ParkedStart>, usize, (u32, u32))>,
    ) -> Option<serde_json::Value> {
        self.vehicle_ground.as_ref().zip(self.lib.as_deref())
            .map(|(evidence, lib)| evidence.report_at(lib, cam, viewport, cw, player,
                vehicle_ground_evidence::StarterFrame { solve, upload_tick, reservation: reservation() }))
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
        self.set_player_entry(visual, player, cw, body_visible, dt, None);
    }

    pub fn set_player_entry(&mut self, visual: &mut PlayerVisual, player: &eo_player::Player, cw: &eo_player::CollisionWorld, body_visible: bool, dt: f64, boarding: Option<&crate::boarding::Frame>) {
        self.extras.clear();
        self.dent_extras.clear();
        self.opening_rows.clear();
        self.hero_rows.clear();
        self.workshop_pose = None;
        // A call to set_player_entry means play owns the lead. In first
        // person the body is hidden, and while boarding or driving it comes
        // from the vehicle extras. Neither case frees it for ambient casting.
        self.player_hero_input = Some(eo_agents::feed::PlayerHeroInput::default());
        self.player_at_wheel = matches!(player.mode, eo_player::Mode::Driving(_));
        if let Some(lib) = &self.lib {
            let helm = (self.opts.occupants && body_visible).then(|| crate::boarding::pilot(player, cw)).flatten();
            let placement = boarding.or(helm.as_ref());
            if let Some(driver) = boarding.and_then(|b|b.driver) {
                let mut body = driver.body;
                driver.posture.apply(lib, &mut body);
                self.driver_pose = self.exiting_driver.map(|(key,_)| (key,body,0.0));
                if self.driver_pose.is_none() { self.extras.push(body); }
            } else if let Some((key,feet)) = self.exiting_driver.take() && let Some(sim) = &self.sim {
                sim.push_command(eo_sim::output::SimCommand::DriverLanded {
                    key, feet, player_pos: player.position(cw).to_array(),
                });
            }
            if let Some((_, _, age)) = &mut self.driver_pose {
                *age += dt;
                if *age > 1.0 { self.driver_pose = None; }
            }
            let door = boarding.and_then(|f| f.door);
            let unified = self.opts.npc.any_hero() && self.feed.is_some()
                && !lib.meta.people_models.is_empty() && player.mode == eo_player::Mode::OnFoot
                && body_visible && placement.is_none();
            let feed_has_player = self.last.as_deref().is_some_and(|l| l.iter().any(|a| a.flags & eo_agents::AGENT_PLAYER != 0));
            let draw_body = body_visible && placement.is_none() && !(unified && feed_has_player);
            visual.instances_with_door(lib, player, cw, draw_body, dt, &mut self.extras, door);
            // (`--car-openings`) the drawn cars' doors, trunks and bonnets
            self.opening_rows = crate::car_access::draw_openings(&mut self.extras, &visual.drawn_cars, door);
            // (`--car-damage`) the player's own cars' records: `PLAYER_KEY` and the index
            self.one_car.publish(player.own_car(cw), &cw.damage);
            self.dent_extras.extend(visual.drawn_cars.iter().map(|&(k, i)| (eo_player::damage::PLAYER_KEY | k as u64, i, self.extras[i].model)));
            if let Some(rig) = &lib.meta.instruments {
                // The private player slot stays visible after the driver gets out.
                let car = player.vehicles.iter().enumerate()
                    .filter(|(k, car)| visual.vehicle_body(*k, car) == "localCoupe")
                    .max_by_key(|(k, _)| player.mode == eo_player::Mode::Driving(*k));
                if let Some((_, v)) = car {
                    self.workshop_pose = Some(workshop_pose(rig, v, cw));
                }
            }
            if !visual.hero_rows.is_empty() {
                self.hero_rows.extend_from_slice(&visual.hero_rows);
            }
            if !lib.meta.people_models.is_empty() {
                if let Some(frame) = placement {
                    let phase = frame.walk_metres / f64::from(lib.meta.motion.walk_of(0, 0)[0].max(0.3));
                    if let Some(mut person) = visual.on_the_way(lib, frame, dt)
                        .or_else(|| eo_agents::feed::player_body(lib, frame.position.to_array(), 0.0, frame.walk_speed, phase, visual.time)) {
                        person.rot = frame.orientation.as_quat().to_array();
                        if let Some(posture) = frame.posture { posture.apply(lib, &mut person); }
                        // (`--car-openings`) the hand on the part, and the passenger's side mirrored
                        crate::boarding::pose_body(lib, frame, &mut person, &mut self.hero_rows);
                        // (`--car-pull-out`) the pulling hands hold; nothing unless a take placed this frame
                        eo_agents::npc_live_motion::pull_out::hands(lib, &mut person, boarding.and_then(|b| b.driver).map(|d| (d.body, d.posture)), &mut self.hero_rows);
                        self.extras.push(person);
                    }
                } else if self.opts.occupants && body_visible && let eo_player::Mode::Driving(index) = player.mode {
                    // The actual drawn body may be an acquired vehicle with a different cabin.
                    let car = &player.vehicles[index];
                    let body = visual.override_body(index).unwrap_or(car.spec.config.model.body());
                    let datum = player.drawn_vehicle_datum(index, cw).as_vec3().to_array();
                    if let Some(id) = lib.model(body)
                        && let Some(c) = self.extras.iter().find(|a| a.model == id && a.pos == datum)
                        && let Some(mut person) = eo_agents::occupants::seated(lib, c, lib.meta.player_model,
                            lib.meta.model_scale(lib.meta.player_model) as f32) {
                        if let Some(g) = lib.generator { person.color = g.player(); }
                        person.flags = eo_agents::AGENT_PLAYER | eo_agents::AGENT_CABIN_WIDE;
                        crate::play::drive_hands::hold(lib, c, &mut person, &mut self.hero_rows);
                        self.extras.push(person);
                    }
                }
            }
            if unified {
                let can_hero_loco = !visual.is_holding_pose() && !player.is_swimming(cw) && lib.hero_locomotion.is_some();
                let swimming = player.swim_options.motion && player.is_swimming(cw);
                if swimming && visual.last_hero_pose.is_none() {
                    visual.swimmer(lib, player);
                }
                if visual.last_hero_pose.is_none() && can_hero_loco {
                    let _ = visual.eval_hero_locomotion(lib, player, cw, dt);
                }
                let f = player.drawn_feet();
                let height = lib.meta.drawn_height(0);
                self.player_hero_input = Some(eo_agents::feed::PlayerHeroInput {
                    feet: [f.x, f.y, f.z],
                    yaw: player.facing_yaw,
                    speed: player.ground_speed,
                    walk_phase: visual.phase,
                    time: visual.time,
                    look_target_world: None,
                    speaking: 0.0,
                    visible: true,
                    pose_override: if can_hero_loco || swimming { visual.last_hero_pose.clone() } else { None },
                });
                if !draw_body {
                    eo_render::deck_rooms::set_player(Some(([f.x, f.y, f.z], height)));
                }
            }
            if visual.last_hero_pose.is_none() && visual.hero_loco_active {
                visual.hero_loco.reset();
                visual.hero_loco_active = false;
            }
        }
        self.mark_bores();
    }

    /// Replace extra scripted people rendered alongside the simulation (e.g. `SubwayLife` commuters).
    pub fn daily_walkers(&self) -> Option<&[eo_agents::feed::WalkerSlot]> {
        self.walk_map.as_ref().map(|_| self.walker_slots.as_slice())
    }

    pub fn people_in_reach(&self, pos: Vec3, max_m: f32) -> impl Iterator<Item = (u32, Vec3, f32)> {
        let drawn = self.last.as_deref().map_or(&[][..], |a| a.as_slice());
        let slots = if self.opts.on && !self.hide_people { self.walker_slots.as_slice() } else { &[] };
        npcs_in_slots(slots, &self.physical_walkers, drawn, pos, max_m).map(|(d, _, id, at)| (id, at, d))
    }

    /// Nearest visible/active regional NPC within `max_m` (horizontal metres) of `pos`.
    /// Returns `(walker_id, world_pos, distance_m)`.
    pub fn nearest_npc_within(&self, pos: Vec3, max_m: f32) -> Option<(u32, Vec3, f32)> {
        if !self.opts.on || self.hide_people || !(max_m > 0.0 && max_m.is_finite()) {
            return None;
        }
        let drawn = self.last.as_deref().map_or(&[][..], |a| a.as_slice());
        nearest_npc_in_slots(&self.walker_slots, &self.physical_walkers, drawn, pos, max_m)
    }

    /// Nearest moving or stopped regional traffic car with an active NPC driver within `max_m` of `pos`.
    /// Returns `(vehicle_id, world_pos, distance_m)`.
    pub fn nearest_occupied_traffic_car_within(&self, pos: Vec3, max_m: f32) -> Option<(u32, Vec3, f32)> {
        if !self.opts.on || !(max_m > 0.0 && max_m.is_finite()) {
            return None;
        }
        let drawn = self.last.as_deref().map_or(&[][..], |a| a.as_slice());
        let bike_model = self.lib.as_ref().and_then(|l| l.meta.bicycle.as_ref()).map(|b| b.index);
        nearest_occupied_car_in_slots(
            &self.vehicle_slots,
            &self.physical_traffic,
            &self.stolen_sim_vehicles,
            &self.drivers,
            drawn,
            bike_model,
            pos,
            max_m,
        )
    }

    /// Nearest commercial storefront / shopfront within `max_m` of `pos` (checking walkable
    /// Bay Market first when active, then commercial retail/food/bar entries in `PlaceIndex`).
    /// Returns `(venue_or_place_id, world_pos, distance_m)`.
    pub fn nearest_storefront_within(
        &self,
        pos: Vec3,
        max_m: f32,
        supermarket: Option<&crate::supermarket::Supermarket>,
    ) -> Option<(u32, Vec3, f32)> {
        if !(max_m > 0.0 && max_m.is_finite()) {
            return None;
        }
        let mut best: Option<(u32, Vec3, f32)> = None;
        if let Some(sm) = supermarket {
            if sm.contains_feet(pos.as_dvec3()) {
                return Some((0, sm.layout.entrance.as_vec3(), 0.0));
            }
            let ent = sm.layout.entrance.as_vec3();
            if (ent.y - pos.y).abs() <= 3.0 {
                let d = (ent.x - pos.x).hypot(ent.z - pos.z);
                if d <= max_m {
                    best = Some((0, ent, d));
                }
            }
        }
        if let Some(places) = self.places.as_deref()
            && let Some(cand) = nearest_commercial_place_within(places, pos, max_m, self.supermarket_floor.is_some())
            && best.is_none_or(|b| cand.2 < b.2)
        {
            best = Some(cand);
        }
        best
    }

    /// (`--npc-behavior` / `--npc-stories`) Greet or talk to an active NPC by `npc_id`,
    /// triggering `SimCommand::Greet` (`LifeSim::player_wave_at` -> warmth + spoken reply).
    /// Strict no-op when both `--npc-behavior` and `--npc-stories` are OFF.
    pub fn greet_npc(&mut self, npc_id: u32, player_pos: Vec3) -> bool {
        if !(self.opts.npc.behavior || self.opts.npc.stories) || self.hide_people {
            return false;
        }
        let Some(sim) = self.sim.as_mut() else {
            return false;
        };
        sim.push_command(eo_sim::output::SimCommand::Greet {
            walker_id: npc_id,
            player_pos: [f64::from(player_pos.x), f64::from(player_pos.y), f64::from(player_pos.z)],
        });
        true
    }

    /// (`--npc-stories`) Deliberately shove a specific NPC by `npc_id` (used by `KeyG` and
    /// automatic on-foot sprint-bump collisions). Strict no-op unless `--npc-stories` is active.
    pub fn shove_npc_by_id(&mut self, npc_id: u32, player_pos: Vec3, yaw: f64) -> bool {
        if !self.opts.npc.stories || self.hide_people {
            return false;
        }
        let Some(sim) = self.sim.as_mut() else {
            return false;
        };
        sim.push_command(eo_sim::output::SimCommand::ShoveNpc {
            walker_id: npc_id,
            player_pos: [f64::from(player_pos.x), f64::from(player_pos.y), f64::from(player_pos.z)],
            player_yaw: yaw,
        });
        true
    }

    /// (`--npc-stories`) Deliberately strike a specific NPC by `npc_id` (`Shift+G`).
    /// Strict no-op unless `--npc-stories` is active.
    pub fn strike_npc_by_id(&mut self, npc_id: u32, player_pos: Vec3, yaw: f64) -> bool {
        if !self.opts.npc.stories || self.hide_people {
            return false;
        }
        let Some(sim) = self.sim.as_mut() else {
            return false;
        };
        sim.push_command(eo_sim::output::SimCommand::StrikeNpc {
            walker_id: npc_id,
            player_pos: [f64::from(player_pos.x), f64::from(player_pos.y), f64::from(player_pos.z)],
            player_yaw: yaw,
        });
        true
    }

    /// (`--npc-stories`) Attempt to carjack a specific occupied traffic car by `car_id` (`KeyF`).
    /// Strict no-op unless `--npc-stories` is active.
    pub fn attempt_carjack_by_id(&mut self, car_id: u32, player_pos: Vec3, yaw: f64, player_armed: bool) -> bool {
        if !self.opts.npc.stories {
            return false;
        }
        let Some(sim) = self.sim.as_mut() else {
            return false;
        };
        sim.push_command(eo_sim::output::SimCommand::AttemptCarjack {
            vehicle_id: car_id,
            player_pos: [f64::from(player_pos.x), f64::from(player_pos.y), f64::from(player_pos.z)],
            player_yaw: yaw,
            player_armed,
        });
        true
    }

    /// A wave emote is always possible. Only address the focused, eligible walker.
    pub fn can_wave_at(&self, id: u32, feet: glam::DVec3, yaw: f64) -> bool {
        if self.hide_people || self.sim.is_none() { return false; }
        if let Some(map) = &self.walk_map {
            return self.walker_slots.iter().find(|s| s.id as u32 == id)
                .is_some_and(|s| greeting_target(std::slice::from_ref(s), feet, yaw, map) == Some(id));
        }
        self.opts.npc.behavior || self.opts.npc.stories
    }

    pub fn wave_at(&mut self, id: u32, feet: glam::DVec3, yaw: f64) {
        if self.can_wave_at(id, feet, yaw)
            && self.people_in_reach(feet.as_vec3(), crate::play::NPC_TALK_RANGE_M).any(|p| p.0 == id)
            && let Some(sim) = &mut self.sim
        {
            sim.push_command(eo_sim::output::SimCommand::Greet { walker_id: id, player_pos: feet.to_array() });
        }
    }

    /// (`--npc-stories`) Initiate a store robbery inside `venue_id`.
    /// Strict no-op unless `--npc-stories` is active.
    pub fn rob_store(&mut self, venue_id: u32, feet: glam::DVec3, player_armed: bool) -> bool {
        if !self.opts.npc.stories {
            return false;
        }
        let Some(sim) = self.sim.as_mut() else {
            return false;
        };
        sim.push_command(eo_sim::output::SimCommand::RobStore {
            venue_id,
            player_pos: feet.to_array(),
            player_armed,
        });
        true
    }

    /// (`--npc-stories`) Brandish a weapon / intimidate nearby citizens (aborts in-progress 911 calls).
    /// Strict no-op unless `--npc-stories` is active.
    pub fn brandish_weapon(&mut self, feet: glam::DVec3, yaw: f64) -> bool {
        if !self.opts.npc.stories {
            return false;
        }
        let Some(sim) = self.sim.as_mut() else {
            return false;
        };
        sim.push_command(eo_sim::output::SimCommand::BrandishWeapon {
            player_pos: feet.to_array(),
            player_yaw: yaw,
        });
        true
    }

    pub fn set_extra_people(&mut self, extra: Vec<GpuAgent>) {
        self.extra_people = extra;
    }

    /// (captures) A sedan standing at `datum` facing `yaw` as this frame's only extra
    /// instance (marked in a tunnel's bore as the player's car is).
    pub fn show_car(&mut self, datum: [f64; 3], yaw: f32) {
        self.extras.clear();
        self.dent_extras.clear();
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
            if a.flags & eo_agents::AGENT_PLAYER != 0
                && self.lib.as_deref().and_then(|lib| lib.models.get(a.model as usize))
                    .is_some_and(|m| m.class == eo_agents::CLASS_VEHICLE)
            {
                eo_agents::feed::mark_vehicle_in_bore(a, self.structures.as_deref());
            } else {
                eo_agents::feed::mark_in_bore(a, self.structures.as_deref());
            }
        }
    }

    pub fn capture_player(&mut self, feet: [f64; 3], yaw: f64, time: f32) -> Result<GpuAgent> {
        let lib = self.lib.as_ref().ok_or_else(|| anyhow::anyhow!("player scale reference requires the agent library"))?;
        eo_agents::feed::player_body(lib, feet, yaw, 0.0, 0.0, f64::from(time))
            .ok_or_else(|| anyhow::anyhow!("a verified MetaHuman is required for player scale reference"))
    }

    /// The camera as the simulation's focus: (x, z, view yaw atan2(dx, dz)).
    pub fn focus_of(eye: Vec3, forward: Vec3) -> [f64; 3] {
        [eye.x as f64, eye.z as f64, (forward.x as f64).atan2(forward.z as f64)]
    }

    /// Append live liquid wakes for nearby moving AI vehicles (on wet streets) and moving AI
    /// pedestrians (on wet streets or beaches) within the Cascade 0/1 sliding window.
    /// Zero per-frame heap allocations; prioritizes Cascade 1 near-field (`<= 18 m`) first.
    pub fn append_liquid_impulses(
        &self,
        eye: Vec3,
        wetness: f32,
        shore: Option<&eo_water::field::ShoreField>,
        out: &mut Vec<eo_render::liquid::LiquidImpulse>,
        max_out: usize,
    ) {
        if !self.opts.on || out.len() >= max_out {
            return;
        }
        let wet_streets = wetness > 0.10;
        if !wet_streets && shore.is_none() {
            return;
        }
        let Some(lib) = self.lib.as_deref() else {
            return;
        };
        let list: &[GpuAgent] = if !self.posed_agents.is_empty() {
            &self.posed_agents
        } else if !self.interp_drawn.is_empty() {
            &self.interp_drawn
        } else if let Some(last) = self.last.as_deref() {
            last.as_slice()
        } else {
            return;
        };
        const NEAR_R2: f32 = 18.0 * 18.0;
        const FAR_R2: f32 = 84.0 * 84.0;
        for pass in 0..2 {
            let (min_r2, max_r2) = if pass == 0 { (0.0, NEAR_R2) } else { (NEAR_R2, FAR_R2) };
            for a in list {
                if out.len() >= max_out {
                    return;
                }
                let dx = a.pos[0] - eye.x;
                let dz = a.pos[2] - eye.z;
                let d2 = dx * dx + dz * dz;
                if d2 < min_r2 || d2 > max_r2 {
                    continue;
                }
                let Some(model) = lib.models.get(a.model as usize) else {
                    continue;
                };
                if model.class == eo_agents::CLASS_VEHICLE {
                    if !wet_streets || (a.flags & eo_render::agents::FLAG_PARKED) != 0 || a.speed < 0.35 {
                        continue;
                    }
                    let fwd3 = glam::Quat::from_array(a.rot) * Vec3::Z;
                    let fwd = glam::Vec2::new(fwd3.x, fwd3.z).normalize_or_zero();
                    let right = glam::Vec2::new(-fwd.y, fwd.x);
                    let vx = fwd.x * a.speed;
                    let vz = fwd.y * a.speed;
                    let vy = -0.18 * wetness;
                    let str_v = ((0.42 + 0.065 * a.speed).min(1.25)) * wetness;
                    if pass == 0 {
                        // Near Cascade 1 core: individual front & rear tire tracks
                        for (fx, rx) in [(1.35_f32, -0.82_f32), (1.35, 0.82), (-1.35, -0.82), (-1.35, 0.82)] {
                            if out.len() >= max_out {
                                return;
                            }
                            let off = fwd * fx + right * rx;
                            out.push(eo_render::liquid::LiquidImpulse::new(
                                [a.pos[0] + off.x, a.pos[1], a.pos[2] + off.y],
                                0.44,
                                [vx, vy, vz],
                                str_v,
                            ));
                        }
                    } else {
                        // Outer Cascade 0 ring: front & rear axle wakes to conserve impulse slots
                        for fx in [1.35_f32, -1.35] {
                            if out.len() >= max_out {
                                return;
                            }
                            let off = fwd * fx;
                            out.push(eo_render::liquid::LiquidImpulse::new(
                                [a.pos[0] + off.x, a.pos[1], a.pos[2] + off.y],
                                0.72,
                                [vx, vy, vz],
                                str_v * 0.9,
                            ));
                        }
                    }
                } else if model.class == eo_agents::CLASS_PERSON {
                    if a.speed < 0.20 {
                        continue;
                    }
                    let near_beach = shore.is_some_and(|sf| sf.signed_exact(a.pos[0] as f64, a.pos[2] as f64) > -18.0);
                    if !wet_streets && !near_beach {
                        continue;
                    }
                    let fwd3 = glam::Quat::from_array(a.rot) * Vec3::Z;
                    let fwd = glam::Vec2::new(fwd3.x, fwd3.z).normalize_or_zero();
                    let right = glam::Vec2::new(-fwd.y, fwd.x);
                    let phase = a.anim * std::f32::consts::TAU;
                    let step_side = if phase.sin() >= 0.0 { 1.0_f32 } else { -1.0 };
                    let stomp = 0.24 + 0.52 * phase.cos().abs();
                    let off = right * (0.14 * step_side) + fwd * (0.12 * phase.sin());
                    let scale = if near_beach { 1.0 } else { wetness };
                    out.push(eo_render::liquid::LiquidImpulse::new(
                        [a.pos[0] + off.x, a.pos[1], a.pos[2] + off.y],
                        0.34,
                        [fwd.x * a.speed, -stomp, fwd.y * a.speed],
                        (0.55 + 0.22 * a.speed.min(2.5)) * scale,
                    ));
                }
            }
        }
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
        let mut ways = if walkers { corridor::walk_ways(&deck) } else { Vec::new() };
        if BRIDGE_FLOW.load(Ordering::Relaxed) && deck_drawn {
            ways.extend(corridor::bridge_ways(source, &surfaces));
        }
        ways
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
    net.walk_map = life.walk_map.clone();
    net.add(source.build(&tiles));
    if let Err(e) = crate::subway_life::destinations::register(&net, [focus[0],focus[1]]) {
        eprintln!("station circulation unavailable: {e}");
    }
    let mut w = SimWorld::new(net);
    w.corridors = corridors;
    let f = Focus { x: focus[0], z: focus[1], yaw: focus[2] };
    if life.npc.any_sim() && crowd.is_none() {
        // (`--npc-life`) the residents' day at the drawn hour (`--crowd` sets its own).
        cfg.hour = life.hour.rem_euclid(24.0);
    }
    // (`--supermarket` with `--npc-life`) the residents shop in the walkable market (eo-sim `venues`).
    cfg.supermarket = life.npc.any_sim() && life.supermarket_floor.is_some();
    cfg.rain_intensity = life.rain_intensity;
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
        let mut stalls = eo_sim::stalls::StallRegistry::new(dims)
            .with_parked_start(life.parked_start.clone());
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
        if life.npc.llm_mind && let Some(sim) = r.life.as_mut() {
            planning::start(sim);
        }
        if life.rain_intensity > 0.0 {
            r.set_rain_intensity(life.rain_intensity);
        }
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
/// A replaced simulation stops and is freed off the render thread: its drop waits
/// for the step in flight and then frees the whole world (a crowd cut's swap held
/// a frame 373 ms). Nothing reads it again, so the frames are the same.
fn retire_sim(old: Option<AsyncSim>) {
    if let Some(old) = old {
        if let Err(e) = std::thread::Builder::new().name("eo-agents-retire".into()).spawn(move || drop(old)) {
            eprintln!("agents: retiring the old simulation on this thread ({e})");
        }
    }
}

fn start_async(w: SimWorld, src: Arc<eo_sim::native::NativeSource>, life_shared: Arc<LifeShared>, ingest_props_stalls: bool) -> AsyncSim {
    let mut last = [f64::NAN; 2];
    let life_on = w.regions.first().is_some_and(|r| r.life.is_some());
    let mut last_stalls = w
        .regions
        .first()
        .filter(|r| r.life.as_ref().is_some_and(|l| l.stalls.has_ingested_stalls()))
        .map_or([f64::NAN; 2], |r| [r.focus.x, r.focus.z]);
    let mut planner_revision = None;
    let mut shop_edits = 0; // the revision of the live settings the shops last read (0: none)
    AsyncSim::start_with(w, move |w| {
        let f = w.regions.first().map(|r| [r.focus.x, r.focus.z]).unwrap_or([0.0; 2]);
        if !((f[0] - last[0]).hypot(f[1] - last[1]) < RESTREAM_M) {
            last = f;
            eo_sim::native::stream(w, &src, SIM_RADIUS_M);
            if let Err(e) = crate::subway_life::destinations::register(&w.net, f) {
                eprintln!("station circulation unavailable: {e}");
            }
        }
        if !life_on {
            return;
        }
        let rain = f32::from_bits(life_shared.rain_bits.load(Ordering::Relaxed));
        let player_pos = life_shared.player_pos.lock().ok().and_then(|g| *g);
        let player_kinematics = life_shared.player_kinematics.lock().ok().and_then(|g| *g);
        let SimWorld { net, regions, .. } = w;
        if let Some(r) = regions.first_mut() {
            r.set_rain_intensity(rain);
            r.set_player_pos(player_pos);
            if r.cfg.npc_behavior || r.cfg.npc_stories {
                if let Some((pos, vel, yaw)) = player_kinematics {
                    r.set_player_kinematics(pos, vel, yaw);
                }
            }
            if let Some(life) = r.life.as_mut() && life.planner_stats().is_some() {
                planning::follow(life, &mut planner_revision);
            }
            if let (Some(life), Ok(shops)) = (r.life.as_mut(), life_shared.shops.lock()) {
                for s in shops.iter().filter(|s| !life.venues.all().iter().any(|v| v.building_id == s.building_id)).cloned().collect::<Vec<_>>() {
                    life.venues.register(s);
                    shop_edits = 0;
                }
                crate::shops::follow_settings(&mut life.venues, &shops, &mut shop_edits);
                crate::shops::report(&life.venues);
                life.enable_cafe_life = crate::shops::life();
            }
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
    /// (`--car-damage`) the cars `instances` drew last: (the player's car index, its place in `out`).
    pub drawn_cars: Vec<(usize, usize)>,
    coupe_panels: Vec<CoupePanels>,
    pub(crate) paint: paint::PaintEditor,
    /// (`--no-steer-slew`) each car's drawn front-wheel angle, following the physics steering
    /// at a road wheel's rate (`steer_follow`); None until the car is first drawn.
    pub steers: Vec<Option<f64>>,
    pub time: f64,
    /// (`--people-gait`) unified biomechanical locomotion state for the player.
    pub loco: eo_agents::locomotion::LocomotionState,
    /// (`--hero-locomotion`) 6-layer continuous motion-matching locomotion controller.
    pub hero_loco: eo_agents::hero_locomotion::HeroLocomotionController,
    /// Whether `hero_loco` drove the previous frame (resets cleanly when entering cars, emotes, benches, or water).
    pub(crate) hero_loco_active: bool,
    /// (`--hero-locomotion`) This frame's live 55-joint skinning rows (2.6 KB) for `upload_hero_player`.
    pub hero_rows: Vec<[f32; 4]>,
    /// Latest evaluated 55-joint pose for the shared live pool.
    pub last_hero_pose: Option<Arc<eo_agents::pose_pool::BipPose>>,
    /// Live 55-joint procedural & IK controller for stairs, door/button reach, and house seating.
    pub rig_state: eo_agents::player_rig::PlayerRigState,
    /// Active house interaction animation overlay (door handle, garage wall button, light switch, sofa seat).
    pub house_action: eo_agents::player_rig::PlayerActionPose,
    /// Exact physical visual stair tread frame around the player (populated by `KitDoors`).
    pub stair_treads: Option<eo_agents::player_rig::StairTreadFrame>,
    /// Local player emote / lounging pose (shown in both offline `--play` and online `--connect`).
    pub emote: eo_net::presence::Emote,
    emote_started: f64,
    /// Most recent lounging pose, retained during the smooth ease back up to standing height.
    last_lounge: eo_net::presence::Emote,
    /// Smooth 0..1 blend while lounging, used to lower the third-person camera eye gently.
    pub lounge_blend: f64,
    /// Smooth Embarcadero platform bench sitting pose (`SitDown` / `SitBench` / `StandUp`).
    pub bench_pose: crate::subway_life::PlayerBenchPose,
    /// Smooth camera eye drop (m) while sitting on a platform bench (both 1st- and 3rd-person).
    pub bench_camera_drop_m: f64,
    /// (`--car-theft`) the body and paint of a player's car taken from the
    /// simulation, by vehicle slot (none: the player's own sedan).
    vehicle_overrides: Vec<Option<(String, String)>>,
    /// Body name whose mirror-trimmed mesh chassis bounds were applied to each vehicle slot.
    fitted_chassis: Vec<Option<String>>,
    /// A checkpoint belongs to the library that supplied the skinning palette.
    appearance: eo_agents::library::LiveMeshSpans,
}

/// A local-only, one-use avatar animation checkpoint. The caller retains it
/// alongside the on-foot controller checkpoint, never across a game restart.
#[must_use]
pub(crate) struct OnFootAnimationAnchor {
    appearance: eo_agents::library::LiveMeshSpans,
    phase: f64,
    time: f64,
    loco: eo_agents::locomotion::LocomotionState,
    hero_loco: eo_agents::hero_locomotion::HeroLocomotionController,
    hero_loco_active: bool,
    rig_state: eo_agents::player_rig::PlayerRigState,
    emote_started: f64,
    hero_rows: Vec<[f32; 4]>,
    last_hero_pose: Option<Arc<eo_agents::pose_pool::BipPose>>,
}

#[derive(Default)]
struct CoupePanels {
    target: [bool; 3],
    phase: [f32; 3],
}

impl CoupePanels {
    fn step(&mut self, moving: bool, dt: f64) -> u32 {
        if moving {
            self.target.fill(false);
        }
        // The Blender clips already contain the easing. Keep the phase intact
        // on reversal and pack one byte per panel in the car's unused clip ID.
        let mut bytes = [0; 4];
        for (i, phase) in self.phase.iter_mut().enumerate() {
            let seconds = if moving { 0.45 } else { [1.2, 1.1, 0.85][i] };
            let step = dt.max(0.) as f32 / seconds;
            *phase = (*phase + if self.target[i] { step } else { -step }).clamp(0., 1.);
            bytes[i] = (*phase * 255.).round() as u8;
        }
        u32::from_le_bytes(bytes)
    }
}

fn coupe_moving(car: &eo_player::vehicle::Vehicle, cw: &eo_player::CollisionWorld) -> bool {
    let v = cw.physics.bodies[car.body].linvel();
    v.x.hypot(v.z) > 0.5
}

impl PlayerVisual {
    pub(crate) fn toggle_coupe_panel(&mut self, player: &eo_player::Player, cw: &eo_player::CollisionWorld, panel: usize) -> Option<String> {
        use eo_player::Mode;
        let pos = player.position(cw);
        let (index, _) = player.vehicles.iter().enumerate()
            .filter(|(i, car)| self.vehicle_body(*i, car) == "localCoupe" && match player.mode {
                Mode::Driving(k) => k == *i,
                Mode::OnFoot => pos.distance(car.datum(cw)) <= 4.0,
                _ => false,
            })
            .min_by(|(_, a), (_, b)| pos.distance_squared(a.datum(cw)).total_cmp(&pos.distance_squared(b.datum(cw))))?;
        self.toggle_panel_at(player, cw, index, panel)
    }

    pub(crate) fn toggle_panel_at(&mut self, player: &eo_player::Player, cw: &eo_player::CollisionWorld, index: usize, panel: usize) -> Option<String> {
        let car = player.vehicles.get(index)?;
        if self.vehicle_body(index, car) != "localCoupe" { return None; }
        if coupe_moving(car, cw) {
            return Some("Stop the coupe first - ".into());
        }
        self.coupe_panels.resize_with(player.vehicles.len(), Default::default);
        let open = &mut self.coupe_panels[index].target[panel];
        *open = !*open;
        let name = ["Hood", "Trunk", "Passenger door"][panel];
        Some(format!("{name} {} - ", if *open { "opening" } else { "closing" }))
    }
}

/// The player's car body (src/vehicles/hero-sedan-glb.js `HERO_SEDAN_ASSET`: the sedan LOD0).
pub const PLAYER_CAR_BODY: &str = "sedan";
/// The player's car paint (the civilian set's `red`; the JS hero sedan takes its paint from the presentation draw).
pub const PLAYER_CAR_PAINT: &str = "#a8332b";

fn workshop_or_factory_paint(model: eo_player::vehicle::VehicleModel, lib: Option<&eo_agents::library::Library>) -> &str {
    if model == eo_player::vehicle::VehicleModel::LocalCoupe
        && let Some(paint) = lib.and_then(|l| l.meta.workshop_paint.as_deref())
    {
        return paint;
    }
    player_car_paint(model, PLAYER_CAR_PAINT)
}

pub(crate) fn player_car_paint(model: eo_player::vehicle::VehicleModel, fallback: &str) -> &str {
    match model {
        eo_player::vehicle::VehicleModel::EmeraldLuxe => "#105540",
        eo_player::vehicle::VehicleModel::MetroSport => "#ef580b",
        eo_player::vehicle::VehicleModel::LocalCoupe => "#9e121e",
        _ => fallback,
    }
}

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

    /// Draw a taken vehicle with the body and paint it had on the street.
    pub fn set_vehicle_override(&mut self, idx: usize, body: String, paint: String) {
        if self.vehicle_overrides.len() <= idx {
            self.vehicle_overrides.resize(idx + 1, None);
        }
        self.paint.reset(idx);
        self.vehicle_overrides[idx] = Some((body, paint));
        if idx < self.fitted_chassis.len() {
            self.fitted_chassis[idx] = None;
        }
    }

    /// The player's car `idx` is gone (`Player::remove_last_vehicle`): its body and paint go too.
    pub fn forget_vehicle(&mut self, idx: usize) {
        self.paint.reset(idx);
        if let Some(v) = self.vehicle_overrides.get_mut(idx) {
            *v = None;
        }
        if let Some(v) = self.fitted_chassis.get_mut(idx) {
            *v = None;
        }
    }

    /// The player's cars are now car `i` alone, as car 0 (`Player::keep_only`), of `len` before.
    pub fn keep_vehicle(&mut self, i: usize, len: usize) {
        let body = self.vehicle_overrides.get(i).cloned().flatten();
        let fitted = self.fitted_chassis.get(i).cloned().flatten();
        let paint = self.paint.chosen(i);
        (0..len).for_each(|k| self.paint.reset(k));
        if let Some(choice) = paint {
            self.paint.put(0, choice);
        }
        self.vehicle_overrides = vec![body];
        self.fitted_chassis = vec![fitted];
        self.coupe_panels.clear();
        self.spins.truncate(1);
        self.steers.truncate(1);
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

    /// Update the smooth platform-bench sitting pose & camera drop from `SubwayLife`.
    pub fn set_bench_sit(&mut self, pose: crate::subway_life::PlayerBenchPose, camera_drop_m: f64) {
        self.bench_pose = pose;
        self.bench_camera_drop_m = camera_drop_m.max(0.0);
    }

    /// Smooth camera eye drop in metres while lounging or sitting on a bench (0 when standing).
    pub fn camera_drop_m(&self) -> f64 {
        let full = match self.last_lounge {
            eo_net::presence::Emote::SitLounge => 0.44,
            eo_net::presence::Emote::LieBack | eo_net::presence::Emote::LieSide | eo_net::presence::Emote::LieStomach => 0.72,
            _ => 0.0,
        };
        (self.lounge_blend * full).max(self.bench_camera_drop_m)
    }
}

fn workshop_pose(
    rig: &eo_agents::library::local_coupe::instruments::Instruments,
    v: &eo_player::vehicle::Vehicle,
    cw: &eo_player::CollisionWorld,
) -> eo_agents::library::local_coupe::instruments::Pose {
    let wheels = std::array::from_fn(|i| {
        let w = &v.controller.wheels()[i];
        (w.rotation, w.steering)
    });
    rig.pose(v.instruments.fractions(v.forward_speed(cw)),
             (v.controls.steer * v.spec.max_steer_rad) as f32, wheels)
}

pub fn fit_player_vehicles_with_lib(
    lib: &Library,
    visual: &mut PlayerVisual,
    player: &mut eo_player::Player,
    cw: &mut eo_player::CollisionWorld,
) -> usize {
    fit_player_vehicles_observed(lib, visual, player, cw, None)
}

fn fit_player_vehicles_observed(
    lib: &Library, visual: &mut PlayerVisual, player: &mut eo_player::Player,
    cw: &mut eo_player::CollisionWorld, mut evidence: Option<&mut vehicle_ground_evidence::Evidence>,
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
                if let Some(cabin) = vehicle_cabin(lib, model, scale) {
                    car.fit_cabin(cw, cabin);
                }
                if body == "localCoupe" && lib.meta.workshop_id.is_some() {
                    let m = &lib.models[model as usize];
                    car.fit_workshop_wheels(m.wheel, m.wheel_radius);
                }
                visual.fitted_chassis[k] = Some(body);
                if let Some(observer) = evidence.as_deref_mut() {
                    observer.note_fit(k, model, car, player.ticks);
                }
                fitted += 1;
            }
        }
    }
    fitted
}

impl PlayerVisual {
    /// Whether the player is holding a non-locomotion pose (emote, lounge, or bench sit)
    /// that overrides continuous locomotion.
    pub fn is_holding_pose(&self) -> bool {
        self.emote != eo_net::presence::Emote::None
            || self.bench_pose != crate::subway_life::PlayerBenchPose::None
    }

    fn can_anchor_on_foot_animation(&self) -> bool {
        !self.is_holding_pose()
            && self.lounge_blend == 0.0
            && self.bench_camera_drop_m == 0.0
            && self.house_action == eo_agents::player_rig::PlayerActionPose::None
            && self.stair_treads.is_none()
    }

    /// The paused local controller has already been armed by the caller.
    /// Establish the same avatar-relative animation origin on each arm;
    /// subsequent ordinary instances() calls consume the accepted step dt.
    /// Vehicle visuals and the installed model remain live and untouched.
    pub(crate) fn arm_on_foot_animation_trial(&mut self) -> Option<OnFootAnimationAnchor> {
        if !self.can_anchor_on_foot_animation() || !self.time.is_finite() || !self.phase.is_finite() {
            return None;
        }
        let anchor = OnFootAnimationAnchor {
            appearance: self.appearance.clone(),
            phase: std::mem::take(&mut self.phase),
            time: std::mem::take(&mut self.time),
            loco: std::mem::take(&mut self.loco),
            hero_loco: std::mem::take(&mut self.hero_loco),
            hero_loco_active: std::mem::take(&mut self.hero_loco_active),
            rig_state: std::mem::take(&mut self.rig_state),
            emote_started: std::mem::take(&mut self.emote_started),
            hero_rows: std::mem::take(&mut self.hero_rows),
            last_hero_pose: self.last_hero_pose.take(),
        };
        Some(anchor)
    }

    pub(crate) fn can_restore_on_foot_animation_trial(&self, anchor: &OnFootAnimationAnchor) -> bool {
        self.appearance.same_source(&anchor.appearance) && self.can_anchor_on_foot_animation()
    }

    /// Called only after the same local player's anchor was restored. A new
    /// ordinary feed/upload must precede the next receipt or presentation.
    /// A changed outfit, skin, model, groom or active pose excludes resume.
    pub(crate) fn restore_on_foot_animation_trial(&mut self, anchor: OnFootAnimationAnchor) -> bool {
        if !self.can_restore_on_foot_animation_trial(&anchor) {
            return false;
        }
        self.phase = anchor.phase;
        self.time = anchor.time;
        self.loco = anchor.loco;
        self.hero_loco = anchor.hero_loco;
        self.hero_loco_active = anchor.hero_loco_active;
        self.rig_state = anchor.rig_state;
        self.emote_started = anchor.emote_started;
        self.hero_rows = anchor.hero_rows;
        self.last_hero_pose = anchor.last_hero_pose;
        true
    }

    /// Drive both the local palette and the unified people feed from the fixed
    /// step, even if the player has a different bind skeleton from the base rig.
    fn swimmer(&mut self, lib: &Library, player: &eo_player::Player) -> Option<GpuAgent> {
        let hero = lib.hero_locomotion.as_ref();
        let model = lib.meta.player_model;
        let bind = lib.meta.model_bind(model).or_else(|| hero.map(|h| h.bind.as_slice()))?;
        if bind.len() < eo_agents::pose_pool::LIVE_POSE_JOINTS { return None; }
        let scale = lib.meta.model_scale(model) as f32;
        let s = player.swim;
        let vertical = if s.floating { 0.0 } else { -s.stroke.y };
        let pose = eo_agents::swim::pose(bind, &eo_agents::swim::Stroke {
            phase: s.phase as f32,
            effort: s.effort as f32,
            pitch: vertical.atan2(s.stroke.x.hypot(s.stroke.z).max(0.2)) as f32,
            surface: s.floating,
            waterline: eo_player::swim::DRAFT_M as f32 / scale.max(0.1),
        });
        self.last_hero_pose = Some(Arc::new(pose));
        let hl = hero?;
        let local = self.last_hero_pose.as_ref()?;
        self.hero_rows.clear();
        eo_agents::hero_locomotion::write_skin_rows_exact(local, bind, hl.joints as usize, &mut self.hero_rows);
        Some(GpuAgent {
            pos: player.drawn_feet().as_vec3().to_array(),
            model: hl.model,
            rot: glam::Quat::from_rotation_y(player.facing_yaw as f32).to_array(),
            color: lib.generator.map_or(0xffffffff, |g| g.player()),
            flags: eo_agents::AGENT_PLAYER,
            anim: 0.0, steer: 0.0, speed: 0.0, scale, clip_phase: 0.0, clip: eo_agents::CLIP_IDLE,
        })
    }

    /// The drawn body's feet (left, right) on the ground, for their sound: the motion
    /// matcher's where it drives, else the gait cycle's two halves.
    pub fn foot_contacts(&self) -> [bool; 2] {
        if self.hero_loco_active {
            return self.hero_loco.contacts();
        }
        [self.phase < 0.5, self.phase >= 0.5]
    }

    /// (`--hero-locomotion`) Evaluate one frame of the 6-layer continuous motion-matching
    /// locomotion controller, writing 55 live skinning rows into `self.hero_rows` and
    /// storing the posed `BipPose` in `self.last_hero_pose`.
    pub fn eval_hero_locomotion(
        &mut self,
        lib: &Library,
        player: &eo_player::Player,
        cw: &eo_player::world::CollisionWorld,
        dt: f64,
    ) -> Option<GpuAgent> {
        let hl = lib.hero_locomotion.as_ref()?;
        let f = player.drawn_feet();
        let active_model = lib.meta.player_model;
        let target_bind = hl.bind.as_slice();
        let pelvis_y_scale = if hl.bind[0][1] > 0.25 && target_bind[0][1] > 0.25 {
            (target_bind[0][1] / hl.bind[0][1]).clamp(0.75, 1.35)
        } else {
            1.0
        };
        let scale = lib.meta.model_scale(active_model) as f32;
        let idle_pose = lib
            .models
            .get(active_model as usize)
            .and_then(|m| lib.meshes.get(m.meshes[0] as usize))
            .map(|mesh| {
                let mo = &lib.meta.motion;
                let (slot, ph) = match mo.any().then(|| eo_agents::motion::player_stance_loop(mo)).flatten() {
                    Some((slot, l)) => (slot, mo.clip_phase(slot, l, self.time / mo.loop_seconds(slot, l).max(0.1))),
                    None => {
                        let secs = lib.meta.clip_seconds[eo_agents::CLIP_IDLE as usize].max(0.1) as f64;
                        let idle_s = if mo.looped(eo_agents::CLIP_IDLE as usize) {
                            mo.player_seconds[eo_agents::CLIP_IDLE as usize].max(0.1) as f64
                        } else {
                            secs
                        };
                        (eo_agents::CLIP_IDLE as usize, mo.clip_phase(eo_agents::CLIP_IDLE as usize, 0, self.time / idle_s))
                    }
                };
                let bip = eo_agents::pose_pool::sample_baked_slot(
                    lib,
                    mesh.pad[0] as usize,
                    mesh.pad[1] as usize,
                    slot,
                    ph,
                    target_bind,
                );
                eo_agents::cmu_retarget::core_pose_from_bip(&bip)
            });
        // A zero-time redraw still needs the current bind, gaze and ground.
        // The solver floors dt and appends a trajectory sample, so publish
        // its pose without committing a step to the paused controller.
        let mut preview = (dt == 0.).then(|| self.hero_loco.clone());
        let (pose, _diag) = preview.as_mut().unwrap_or(&mut self.hero_loco).step(
            &hl.db,
            target_bind,
            &eo_agents::hero_locomotion::HeroLocoInput {
                pos: glam::Vec3::new(f.x as f32, f.y as f32, f.z as f32),
                yaw: player.facing_yaw as f32,
                look_yaw: Some(player.yaw as f32),
                vel_xz: Some([player.momentum.vx as f32, player.momentum.vz as f32]),
                accel_xz: Some([player.momentum.ax as f32, player.momentum.az as f32]),
                plant_yaw: player.momentum.plant_yaw.map(|y| y as f32),
                sprint_blend: player.sprint as f32,
                speed: player.ground_speed as f32,
                dt: dt as f32,
                time: self.time,
                scale,
                crouching: player.character.crouched,
                airborne: !player.character.grounded,
                idle_pose,
                pelvis_y_scale,
            },
            |wx, wz| cw.surface_beside(f, wx, wz),
        );
        if dt != 0. && eo_agents::motion::player_stance() {
            let walking = player.ground_speed > 0.45 && player.character.grounded;
            if walking && !self.loco.stance_walking {
                eo_agents::motion::set_player_stance_n(eo_agents::motion::player_stance_n() + 1);
            }
            self.loco.stance_walking = walking;
        }
        self.hero_rows.clear();
        eo_agents::hero_locomotion::write_skin_rows_exact(&pose, target_bind, hl.joints as usize, &mut self.hero_rows);
        self.hero_loco_active = true;
        self.last_hero_pose = Some(Arc::new(pose));
        Some(GpuAgent {
            pos: [f.x as f32, f.y as f32, f.z as f32],
            model: hl.model,
            rot: glam::Quat::from_rotation_y(player.facing_yaw as f32).to_array(),
            color: lib.generator.map_or(0xffffffff, |g| g.player()),
            flags: eo_agents::AGENT_PLAYER,
            anim: self.phase as f32,
            steer: 0.0,
            speed: player.ground_speed as f32,
            scale,
            clip_phase: 0.0,
            clip: eo_agents::CLIP_IDLE,
        })
    }

    pub fn instances(&mut self, lib: &Library, player: &eo_player::Player, cw: &eo_player::world::CollisionWorld, body_visible: bool, dt: f64, out: &mut Vec<GpuAgent>) {
        self.instances_with_door(lib, player, cw, body_visible, dt, out, None);
    }

    /// The walker of a way to a car or its trunk in the gait of its pace, a walk or a jog; None once
    /// they stand at it, and with a library that has no such gaits.
    fn on_the_way(&mut self, lib: &Library, frame: &crate::boarding::Frame, dt: f64) -> Option<GpuAgent> {
        let mo = &lib.meta.motion;
        if frame.posture.is_some() || frame.walk_speed <= 0.0 || !(mo.realistic_gait || mo.npc_hero_gait) || !mo.styled() {
            return None;
        }
        // a way begins: from the stand, whatever the last one ended with
        if frame.walk_metres <= frame.walk_speed * dt * 1.5 {
            let stance = self.loco.stance_walking;
            self.loco.reset();
            self.loco.stance_walking = stance;
        }
        let (forward, feet) = (frame.orientation * glam::DVec3::Z, frame.position.to_array());
        let b = eo_agents::feed::player_body_loco(lib, &mut self.loco, feet, forward.x.atan2(forward.z), frame.walk_speed, false, false, self.time, dt)?;
        Some(b)
    }

    fn instances_with_door(&mut self, lib: &Library, player: &eo_player::Player, cw: &eo_player::world::CollisionWorld, body_visible: bool, dt: f64, out: &mut Vec<GpuAgent>, door: Option<(usize, f32)>) {
        use eo_net::presence::Emote;
        use eo_player::Mode;
        if !self.appearance.same_source(&lib.meta.live_mesh_spans) {
            self.appearance = lib.meta.live_mesh_spans.clone();
            self.last_hero_pose = None;
            self.hero_loco.reset();
            self.hero_loco_active = false;
            self.rig_state = Default::default();
        }
        self.time += dt;
        self.hero_rows.clear();
        self.last_hero_pose = None;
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
            let f = player.drawn_feet(); // (`--no-player-interp`: the feet at the newest step)
            // a held pose (an emote, a platform bench sit) steps the gait at rest.
            let held = self.is_holding_pose();
            let use_hero_loco = !held && !player.is_swimming(cw) && lib.hero_locomotion.is_some();
            let body = if player.swim_options.motion && player.is_swimming(cw) {
                self.swimmer(lib, player)
            } else if use_hero_loco {
                self.eval_hero_locomotion(lib, player, cw, dt)
            } else if (lib.meta.motion.realistic_gait || lib.meta.motion.npc_hero_gait) && lib.meta.motion.styled() {
                let b = eo_agents::feed::player_body_loco(
                    lib,
                    &mut self.loco,
                    [f.x, f.y, f.z],
                    player.facing_yaw,
                    if held { 0.0 } else { player.ground_speed },
                    player.character.crouched,
                    !player.character.grounded,
                    self.time,
                    dt,
                );
                self.phase = self.loco.phase;
                b
            } else {
                eo_agents::feed::player_body(lib, [f.x, f.y, f.z], player.facing_yaw, player.ground_speed, self.phase, self.time)
            };
            if let Some(mut b) = body {
                // (`--subway`) the platform bench's sit, seated and stand poses on whichever body was built.
                if self.bench_pose != crate::subway_life::PlayerBenchPose::None {
                    let (pose, prog) = match self.bench_pose {
                        crate::subway_life::PlayerBenchPose::SittingDown { progress } => {
                            (crate::subway_life::SubwayPose::SitDown, Some(progress))
                        }
                        crate::subway_life::PlayerBenchPose::Seated => {
                            (crate::subway_life::SubwayPose::SitBench, None)
                        }
                        crate::subway_life::PlayerBenchPose::StandingUp { progress } => {
                            (crate::subway_life::SubwayPose::StandUp, Some(progress))
                        }
                        crate::subway_life::PlayerBenchPose::None => unreachable!(),
                    };
                    crate::subway_life::apply_pose_to_agent(lib, &mut b, pose, "player-self", self.time, 0.0, prog);
                    // no gait blend weight over the pose (`--people-gait` encodes one in `steer`; 0 on the default path).
                    b.steer = 0.0;
                    b.rot = glam::Quat::from_rotation_y(player.facing_yaw as f32).to_array();
                } else if self.emote != Emote::None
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
                } else if !held && !player.is_swimming(cw) && !use_hero_loco {
                    // Live 55-joint procedural + analytical IK for stairs (up/down tread planting,
                    // high knee lift, climb lean, handrail poise) and interactive house actions
                    // (door handles, garage wall button, light switches, fireplace, seating).
                    let yaw_f = player.facing_yaw as f32;
                    let fwd = glam::DVec3::new(player.facing_yaw.sin(), 0.0, player.facing_yaw.cos());
                    let left = glam::DVec3::new(player.facing_yaw.cos(), 0.0, -player.facing_yaw.sin());
                    let sample_ground = |p: glam::DVec3| -> Option<f32> {
                        cw.raycast(
                            glam::DVec3::new(p.x, f.y + 0.72, p.z),
                            glam::DVec3::NEG_Y,
                            1.50,
                            eo_player::world::layer::WORLD | eo_player::world::layer::STREET,
                            None,
                        )
                        .map(|h| h.point.y as f32)
                    };
                    let y_ahead = sample_ground(f + fwd * 0.42);
                    let y_behind = sample_ground(f - fwd * 0.30);
                    let stair_grade = match (y_ahead, y_behind) {
                        (Some(a), Some(b)) if (a - f.y as f32).abs() <= 0.65 && (b - f.y as f32).abs() <= 0.65 => {
                            let g = (a - b) / 0.72;
                            if g.abs() >= 0.24 { g } else { 0.0 }
                        }
                        _ => 0.0,
                    };
                    let (left_foot_y, right_foot_y, handrail_side) = if stair_grade.abs() > 0.15 {
                        let lf = sample_ground(f + left * 0.11);
                        let rf = sample_ground(f - left * 0.11);
                        let l_wall = cw.raycast(f + glam::DVec3::Y * 0.92, left, 0.78, eo_player::world::layer::WORLD, None).is_some();
                        let r_wall = cw.raycast(f + glam::DVec3::Y * 0.92, -left, 0.78, eo_player::world::layer::WORLD, None).is_some();
                        let hr = if l_wall && !r_wall { -1 } else if r_wall { 1 } else { 0 };
                        (lf, rf, hr)
                    } else {
                        (None, None, 0)
                    };
                    let tread_frame = self.stair_treads.unwrap_or_else(|| {
                        let mut tf = eo_agents::player_rig::StairTreadFrame { tread_depth: 0.26, riser_height: 0.185, tread_y: [None; 5] };
                        if stair_grade.abs() > 0.15 {
                            for (slot, k) in (-2..=2).enumerate() {
                                tf.tread_y[slot] = sample_ground(f + fwd * (k as f64 * 0.26));
                            }
                        }
                        tf
                    });
                    let rig_in = eo_agents::player_rig::PlayerRigInput {
                        feet: glam::Vec3::new(f.x as f32, f.y as f32, f.z as f32),
                        yaw: yaw_f,
                        scale: b.scale,
                        ground_speed: player.ground_speed as f32,
                        walk_phase: self.phase,
                        clip: b.clip,
                        clip_phase: b.clip_phase,
                        dt: dt as f32,
                        time: self.time as f32,
                        stair_grade,
                        left_foot_y,
                        right_foot_y,
                        tread_frame,
                        handrail_side,
                        action: self.house_action,
                    };
                    if let Some(live_model) = self.rig_state.evaluate(lib, &rig_in, &mut self.hero_rows) {
                        b.model = live_model;
                        b.clip = 0;
                        b.clip_phase = 0.0;
                        b.speed = 0.0;
                        b.steer = 0.0;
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
        self.steers.resize(player.vehicles.len(), None);
        self.drawn_cars.clear();
        for (k, v) in player.vehicles.iter().enumerate() {
            let speed = v.forward_speed(cw);
            // (`--no-player-interp`: the newest step) the car at the frame's time
            let (_, rot) = player.drawn_vehicle_pose(k, cw);
            let datum = player.drawn_vehicle_datum(k, cw);
            let raw_steer = v.controller.wheels().first().map(|w| w.steering as f64).unwrap_or(0.0);
            let steer = if STEER_SLEW.load(std::sync::atomic::Ordering::Relaxed) {
                let s = steer_follow(self.steers[k].unwrap_or(raw_steer), raw_steer, dt);
                self.steers[k] = Some(s);
                s
            } else {
                raw_steer
            };
            // (a car left with its handbrake on burns no stop lamps)
            let occupied = player.mode == eo_player::Mode::Driving(k);
            let braking = occupied && (v.controls.brake > 0.0 || v.controls.handbrake);
            let model = v.spec.config.model;
            self.bind_garage_car(player, k, lib.meta.workshop_id.as_deref());
            let (body, paint) = self.vehicle_overrides.get(k).and_then(|o| o.as_ref())
                .map_or((model.body(), workshop_or_factory_paint(model, Some(lib))), |(b, p)| (b.as_str(), p.as_str()));
            // by the drawn tyre: the physics' radius is a reference body's, not this mesh's
            let radius = eo_agents::feed::drawn_wheel_radius(lib, body).unwrap_or(v.spec.wheel_radius);
            self.spins[k] += eo_agents::feed::wheel_angle(speed * dt, radius);
            if let Some(mut c) = eo_agents::feed::player_car(lib, body, [datum.x, datum.y, datum.z], [rot.x, rot.y, rot.z, rot.w], self.spins[k], steer, speed, braking, paint) {
                if body == "localCoupe" && let Some(panels) = self.coupe_panels.get_mut(k) {
                    c.clip = panels.step(coupe_moving(v, cw), dt);
                }
                // (`--bus-livery`) the player's bus: its scheme, or the one chosen in the garage
                let scheme = bus_livery::players(&mut c, lib, self.override_body(k).is_none());
                self.paint.apply_vehicle(k, &mut c);
                if let Some(n) = scheme && c.clip >> 24 != 0 {
                    c.color = eo_agents::bus_livery::encode(c.color, self.paint.livery(k).unwrap_or(n));
                }
                // the engine's speed for the tachometer (eo-agents cockpit.rs)
                if body != "localCoupe" {
                    c.clip = eo_agents::cockpit::clip_with_rpm(c.clip, v.telemetry(cw).engine_rpm);
                }
                if v.wrecked() { c.flags |= hazard_flags(self.time) }
                // (`--car-lights`) the driver's lamp switch and indicators (0 without the switch)
                eo_player::car_lights::damage(k, cw.damage.book.get(eo_player::damage::PLAYER_KEY | k as u64));
                c.flags |= eo_player::car_lights::drive(k, f64::from(self.time), occupied, v.telemetry(cw).reverse, raw_steer);
                if !occupied { c.flags |= eo_agents::CAR_EMPTY }
                // (`--wheel-travel`) the springs' own travel; the coupe's `clip` is its panels'.
                if WHEEL_TRAVEL.load(std::sync::atomic::Ordering::Relaxed) && body != "localCoupe" {
                    c.clip |= wheel_travel(v);
                }
                if let Some((i, fraction)) = door && i == k {
                    c.clip_phase = fraction;
                }
                self.drawn_cars.push((k, out.len()));
                out.push(c);
            }
        }
    }
}

/// (`--no-agent-interp`, `--no-motion-interp`: the newest whole step, as before) The traffic and
/// people drawn at the display time between the feed's last builds (eo-agents interp.rs), not at
/// the newest whole 1/60 s step: at frame times that are not whole steps a frame showed 0, 1 or 2
/// steps of motion, and a repeated frame lost its motion blur. Off with `--npc-hero`'s live
/// poses (the heroes' bodies are posed at the newest build) and online (the client blends the
/// server's frames already).
pub static AGENT_INTERP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// (`--no-player-interp`, `--no-motion-interp`: the newest step, as before) The player's body and
/// cars, the cameras on them and the contact-physics traffic drawn between their last two fixed
/// steps at the frame's time (eo-player `Player::step_blend`), up to one step (16.7 ms) behind
/// the physics.
pub static PLAYER_INTERP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// `--motion-interp` / `--no-motion-interp` (both parts), `--[no-]agent-interp`, `--[no-]player-interp`.
pub fn set_motion_interp(flag: &str) {
    let (agent, player) = motion_interp_parts(flag);
    if let Some(on) = agent {
        AGENT_INTERP.store(on, Ordering::Relaxed);
    }
    if let Some(on) = player {
        PLAYER_INTERP.store(on, Ordering::Relaxed);
    }
}

/// What a motion-interp switch sets: (the traffic and people's part, the player's part).
fn motion_interp_parts(flag: &str) -> (Option<bool>, Option<bool>) {
    let on = !flag.starts_with("--no-");
    (Some(on).filter(|_| !flag.contains("player")), Some(on).filter(|_| !flag.contains("agent")))
}

#[cfg(test)]
mod motion_interp_switch_tests {
    #[test]
    fn the_switches_set_their_parts() {
        let parts = super::motion_interp_parts;
        assert_eq!(parts("--no-motion-interp"), (Some(false), Some(false)));
        assert_eq!(parts("--motion-interp"), (Some(true), Some(true)));
        assert_eq!(parts("--no-agent-interp"), (Some(false), None));
        assert_eq!(parts("--player-interp"), (None, Some(true)));
        assert!(super::AGENT_INTERP.load(super::Ordering::Relaxed) && super::PLAYER_INTERP.load(super::Ordering::Relaxed), "on by default");
    }
}

/// (`--no-steer-slew`: the raw physics angle, as before) the player car's front wheels drawn at a
/// road wheel's pace. The road rack swings to full lock (35-41 degrees) in 0.10 s on keys and in one
/// step on a stick, 400-2,000 degrees a second, which read as the wheels snapping and lagging.
/// A road wheel turns about 25-65 degrees a second (a 14-16:1 rack at 360-1,000 degrees a second
/// on the hand wheel); a game wants it crisper, so the drawn angle eases towards the physics angle
/// (time constant `STEER_TAU_S`) and never turns faster than `STEER_RATE_RAD_S`. Physics and
/// handling are unchanged: only the drawn wheels trail a fast flick, by up to ~0.3 s.
pub static STEER_SLEW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
const STEER_TAU_S: f64 = 0.08;
const STEER_RATE_RAD_S: f64 = 120.0 * std::f64::consts::PI / 180.0;

/// The drawn front-wheel angle after `dt` seconds following `target` from `cur`.
fn steer_follow(cur: f64, target: f64, dt: f64) -> f64 {
    let dt = dt.clamp(0.0, 0.1);
    let eased = (target - cur) * (1.0 - (-dt / STEER_TAU_S).exp());
    let cap = STEER_RATE_RAD_S * dt;
    cur + eased.clamp(-cap, cap)
}

#[cfg(test)]
mod steer_follow_tests {
    use super::*;

    #[test]
    fn the_drawn_wheels_never_turn_faster_than_a_road_wheel_and_settle_on_the_rack() {
        let lock = 0.605_f64; // the fleet sedan's 34.7 degree rack
        for dt in [1.0 / 144.0, 1.0 / 60.0, 1.0 / 30.0, 0.1] {
            // a key tap to full lock, a reversal through the centre, a stick flick in one step
            let mut cur = 0.0;
            let mut t = 0.0;
            while t < 3.0 {
                let target = if t < 1.0 { lock } else if t < 2.0 { -lock } else { 0.0 };
                let next = steer_follow(cur, target, dt);
                assert!((next - cur).abs() <= STEER_RATE_RAD_S * dt + 1e-12, "dt {dt}: {} rad/s", (next - cur).abs() / dt);
                cur = next;
                t += dt;
                if (0.9..1.0).contains(&t) { assert!((cur - lock).abs() < 1e-3, "dt {dt}: settles on the lock, {cur}"); }
            }
            assert!(cur.abs() < 1e-3, "dt {dt}: back to centre, {cur}");
        }
        // lock to lock takes about 0.6 s, not the rack's 0.135 s
        let mut cur = lock;
        let mut t = 0.0;
        while cur > -lock + 0.01 { cur = steer_follow(cur, -lock, 1.0 / 60.0); t += 1.0 / 60.0; }
        assert!((0.55..0.9).contains(&t), "lock to lock {t} s");
        assert_eq!(steer_follow(0.2, 0.2, 1.0 / 60.0), 0.2, "at rest it stays");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paused_hero_republishes_current_gaze_without_advancing_locomotion() {
        use eo_agents::cmu_retarget::{FEATURE_DIM, HERO_DB_VERSION, MotionDatabase, core_pose_from_bip};
        use eo_agents::library::HeroLocomotionAssets;
        use eo_agents::pose_pool::{BipPose, J_HEAD, LIVE_POSE_JOINTS};
        use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player};
        use glam::DVec3;

        // A grounded idle drives the real gaze springs and IK without a motion pack.
        // Exercise the local hero palette, separately from facial animation in LivePosePool.
        let bind = eo_agents::npc_gait::canonical_adult_bind();
        let db = MotionDatabase {
            version: HERO_DB_VERSION, fps: 60., clips: vec![], poses: vec![], meta: vec![],
            search_features: vec![], search_frames: vec![], regime_buckets: Default::default(),
            feat_mean: [0.; FEATURE_DIM], feat_inv_std: [1.; FEATURE_DIM],
            idle_pose: core_pose_from_bip(&BipPose::bind(&bind)), bind: bind.clone(),
        };
        let mut lib = Library::default();
        lib.hero_locomotion = Some(HeroLocomotionAssets {
            model: 59, palette: 0, joints: LIVE_POSE_JOINTS as u32, db, bind: bind.clone(),
        });
        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0. }
        }
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 20.);
        let draw = |v: &mut PlayerVisual, x: f64, look: f64, dt: f64| {
            let mut player = Player::new(DVec3::new(x, 0., 0.), 0.);
            player.character.grounded = true;
            player.yaw = look;
            v.time += dt;
            let body = v.eval_hero_locomotion(&lib, &player, &world, dt).unwrap();
            assert_eq!((body.model, body.flags), (59, eo_agents::AGENT_PLAYER));
            assert_eq!(v.hero_rows.len(), LIVE_POSE_JOINTS * 3);
            assert!(v.hero_rows.iter().flatten().all(|f| f.is_finite()));
            let mut rows = Vec::new();
            eo_agents::hero_locomotion::write_skin_rows_exact(
                v.last_hero_pose.as_deref().unwrap(), &bind, LIVE_POSE_JOINTS, &mut rows,
            );
            assert_eq!(v.hero_rows, rows);
            rows.into_iter().map(|r| r.map(f32::to_bits)).collect::<Vec<_>>()
        };
        let mut paused = PlayerVisual::default();
        let mut control = PlayerVisual::default();
        let tick = 1. / 60.;
        // Prime the spring past the neck rotation deadband before changing gaze.
        for _ in 0..4 {
            assert_eq!(draw(&mut paused, 0., 0.65, tick), draw(&mut control, 0., 0.65, tick));
        }
        let a = draw(&mut paused, 0., 0.65, 0.);
        for _ in 0..32 {
            assert_eq!(draw(&mut paused, 0., 0.65, 0.), a);
        }
        let head = J_HEAD * 3..J_HEAD * 3 + 3;
        let b = draw(&mut paused, 0., -0.65, 0.);
        assert_ne!(a[head.clone()], b[head.clone()]);
        assert_eq!(draw(&mut paused, 0., 0.65, 0.), a);
        // Previewing a teleport resets only the temporary springs.
        let jumped = draw(&mut paused, 6., 0.65, 0.);
        assert_ne!(a[head.clone()], jumped[head]);
        assert_eq!(draw(&mut paused, 0., 0.65, 0.), a);
        let next = draw(&mut paused, 0., -0.65, tick);
        assert_eq!(next, draw(&mut control, 0., -0.65, tick));
        assert_ne!(next, a);

        // Keep the feet on support well beyond the contact acquisition
        // interval. Repainting the paused stance must not move either leg.
        for _ in 0..30 {
            assert_eq!(draw(&mut paused, 0., 0., tick), draw(&mut control, 0., 0., tick));
        }
        let settled = draw(&mut paused, 0., 0., 0.);
        for _ in 0..32 {
            assert_eq!(draw(&mut paused, 0., 0., 0.), settled);
        }
        assert_eq!(draw(&mut paused, 0., 0., tick), draw(&mut control, 0., 0., tick));
    }

    #[test]
    fn metahuman_capture_uses_current_frustum_before_the_first_draw() {
        use eo_render::camera::{Camera, frustum_planes};
        let eye = Vec3::new(1200., 1.65, -800.);
        let cam = Camera::new(eye, 0., 0., 16./9.);
        let focus = AgentRuntime::focus_of(eye, cam.forward());
        for prev in [None, Some(eye), Some(Vec3::ZERO)] {
            let stale = prev.map(|p| {
                let old = Camera::new(p, std::f32::consts::PI, 0., 16./9.);
                (old.view_proj(), p, old.forward(), old.fov_y_deg)
            });
            assert!(portrait_camera(AgentView::Parked, stale, focus).is_none());
            let (vp, e) = portrait_camera(AgentView::City(Some(&cam)), stale, focus).unwrap();
            assert_eq!(e, eye);
            let inside = |p: Vec3| frustum_planes(vp).iter().all(|n| n.truncate().dot(p) + n.w >= 0.);
            assert!(inside(eye + cam.forward() * 4.));
            assert!(!inside(eye - cam.forward() * 4.));
            assert_eq!(portrait_camera(AgentView::City(None), stale, focus).is_some(), prev == Some(eye));
        }
    }

    #[test]
    fn metahuman_actor_play_preserves_the_cast_and_binds_one_walker() {
        exercise_fitted_walker(false);
    }

    #[test]
    fn portrait_play_preserves_the_cast_and_binds_one_fitted_walker() {
        if std::env::var_os("EO_METAHUMAN_FIT").is_none()
            || std::env::var_os("EO_METAHUMAN_ACTOR").is_none()
        {
            eprintln!("skipping the optional matched actor and rest measurements");
            return;
        }
        exercise_fitted_walker(true);
    }

    fn verify_fitted_arm_swing(lib: &eo_agents::library::Library, model: u32) {
        use eo_agents::pose_pool::{J_L_HAND, J_R_HAND, LiveHeroRequest, LivePosePool};
        let bind = lib.meta.metahuman_actor.as_ref().unwrap().actor_bind(model).unwrap();
        let mut pool = LivePosePool::new(1);
        let mut samples = Vec::new();
        let motion = &lib.meta.motion;
        let style = if motion.styled() { motion.style_index("Neutral").unwrap() } else { 0 };
        let seconds = if motion.styled() {
            f64::from(motion.walk_of(0, style)[0]) / 1.28
        } else {
            f64::from(lib.meta.clip_seconds[eo_agents::CLIP_WALK as usize])
        };
        for frame in 0..150 {
            let t = frame as f64 / 60.;
            // The full walk slot spans multiple independent captures.
            // Drive one measured stride, just as the feeder does.
            let anim = motion.walk_anim(style, t / seconds);
            let actor = eo_agents::GpuAgent {
                model, speed: 1.28, clip: eo_agents::CLIP_WALK, anim,
                pos: [0., 0., 1.28 * t as f32], rot: glam::Quat::IDENTITY.to_array(), scale: 1.,
                color: u32::MAX, ..Default::default()
            };
            let request = LiveHeroRequest {
                citizen_key: 7, agent_index: 0, agent: &actor, rich: None, region_origin: [0.; 2],
                dist_to_cam: 1.25, seated_wheel_local: None, seated_steer_rad: 0.,
                ev100: 11.7, cold_fog: 0., rain_wetness: 0., wind_world: Vec3::ZERO,
                emit_strands: false, pose_override: None,
            };
            let (pose, _) = pool.evaluate(lib, &[request], t, |_, _| 0.);
            samples.push([J_L_HAND, J_R_HAND].map(|j| {
                let p = Vec3::from(bind[j]).extend(1.);
                Vec3::from_array(std::array::from_fn(|i| glam::Vec4::from(pose.live_bones[j * 3 + i]).dot(p)))
            }));
        }
        for hand in 0..2 {
            let (lo, hi) = samples.iter().map(|s| s[hand].z)
                .fold((f32::MAX, f32::MIN), |(a, b), z| (a.min(z), b.max(z)));
            assert!(hi - lo > 0.22, "wrist stopped swinging");
            for span in samples.windows(3) {
                // A sudden change of separating plane at the hip used to
                // shift the palm 38 mm further in one frame at 60 Hz.
                let change = span[2][hand] - 2. * span[1][hand] + span[0][hand];
                assert!(change.length() < 0.012, "wrist jumped at the hip {change:?}");
            }
        }
    }

    #[test]
    fn portrait_budget_follows_city_and_world_edits_only_when_enabled() {
        let mut budget = PortraitBudget::default();
        crate::house_settings::test_edit("{}");
        assert_eq!(budget.limit(false), None);
        assert_eq!(budget.limit(true), Some(2));
        let mut npc = crate::quality::NpcLifeOptions::OFF;
        npc.people_portrait = true;
        npc.portrait_tint = true;
        assert_eq!(budget.resolve(npc), (Some(2), 1.));
        let tint = |flags: &[&str]| {
            let raw = flags.iter().map(|f| f.to_string()).collect::<Vec<_>>();
            crate::parse_args_from(&raw).unwrap().npc.portrait_tint
        };
        assert!(!tint(&[]));
        assert!(tint(&["--portrait-tint"]));
        assert!(!tint(&["--portrait-tint", "--no-portrait-tint"]));
        crate::house_settings::test_edit(r#"{"world":{"npc/portrait.actor_lip_tint":0.1},"city/sf":{"npc/portrait.actor_lip_tint":0.7}}"#);
        assert_eq!(budget.limit(true), Some(2));
        npc.people_portrait = false;
        assert_eq!(budget.resolve(npc), (None, 0.));
        npc.people_portrait = true;
        assert_eq!(budget.resolve(npc), (Some(2), 0.7));
        npc.portrait_tint = false;
        assert_eq!(budget.resolve(npc), (Some(2), 0.));
        crate::house_settings::test_edit(r#"{"world":{"npc/portrait.live_poses":5.75}}"#);
        assert_eq!(budget.limit(true), Some(5));
        crate::house_settings::test_edit(r#"{"world":{"npc/portrait.live_poses":5},"city/sf":{"npc/portrait.live_poses":1}}"#);
        assert_eq!(budget.limit(true), Some(1));
        assert_eq!(budget.limit(false), None);
        crate::house_settings::test_edit("{}");
        assert_eq!(budget.limit(true), Some(2));
    }

    #[test]
    fn shot_walker_pool_keeps_the_traffic_and_next_region_unchanged() {
        for hour in [None, Some(12.0)] {
            let original = || region_config(1, hour, None, crate::quality::NpcLifeOptions::OFF);
            let mut cfg = original();
            let vehicles = cfg.vehicle_pool;
            let max = |c: &RegionConfig| match &c.people {
                People::Bubble(b) => b.max_bodies,
                _ => panic!("expected a pedestrian bubble"),
            };
            let prior = max(&cfg);
            set_shot_walker_pool(&mut cfg, 640);
            assert_eq!(max(&cfg), 640);
            assert_eq!(cfg.crowd.map(|x| x.max_bodies), hour.map(|_| 640));
            assert_eq!(cfg.vehicle_pool, vehicles);
            assert_eq!(max(&original()), prior);
        }
    }

    #[test]
    fn portrait_build_follows_the_city_layer_only_on_the_installed_actor() {
        use eo_assets::material_live::LiveRecords;
        use eo_data::scoped::Layer;
        use eo_agents::humans::Build;
        let raw = ["--resident-seed", "37", "--human-proportions",
            "--npc-hero", "--people-portrait"].map(String::from);
        let mut npc = crate::parse_args_from(&raw).unwrap().npc;
        let mut s = LiveRecords::default();
        let profile = |s: &mut LiveRecords, npc, installed| portrait_options(s, npc, installed).unwrap().2;
        assert_eq!(profile(&mut s, npc, true), Some(Build::starting(true)));
        s.add_settings().unwrap();
        assert_eq!(profile(&mut s, npc, true), Some(Build::starting(true)));
        let layer = |at: &str| Layer { at: serde_json::from_str(at).unwrap(), ..Layer::default() };
        s.set_layer(layer(r#"{
            "world":{"npc/portrait.actor_frame":-0.65,"npc/portrait.actor_height_m":1.89,
                     "npc/portrait.actor_muscle":0.76,"npc/portrait.actor_shoe":0.1},
            "city/sf":{"npc/portrait.actor_height_m":1.81,"npc/portrait.actor_hips":-0.22}
        }"#)).unwrap();
        let expected = Build { height_m: 1.81, frame: -0.65, muscle: 0.76,
            hips: -0.22, shoe: 0.1, ..Build::starting(true) };
        assert_eq!(profile(&mut s, npc, true), Some(expected));
        assert!(profile(&mut s, npc, false).is_none());
        npc.human_proportions = false;
        assert!(profile(&mut s, npc, true).is_none());
        assert!(s.set_layer(layer(r#"{"world":{"npc/portrait.actor_fat":1.15}}"#)).is_err());
    }

    #[test]
    fn portrait_sculpt_preserves_the_cut_and_respects_the_launch_switch() {
        use eo_assets::material_live::LiveRecords;
        use eo_data::scoped::Layer;
        let mut settings = LiveRecords::default();
        settings.add_settings().unwrap();
        let read = |s: &mut LiveRecords, flags: &[&str]| {
            let raw = flags.iter().map(|f| f.to_string()).collect::<Vec<_>>();
            let args = crate::parse_args_from(&raw).unwrap();
            let style = portrait_style(s, PortraitHair::SidePart, args.npc.portrait_sculpt).unwrap();
            assert_eq!(style.hair, PortraitHair::SidePart);
            (style.contour, style.brow_width)
        };
        let on = ["--portrait-sculpt"];
        assert_eq!(read(&mut settings, &[]), (0., 1.));
        assert_eq!(read(&mut settings, &on), (1., 0.60));
        assert_eq!(read(&mut LiveRecords::default(), &on), (1., 0.60));
        let layer = |at: &str| Layer { at: serde_json::from_str(at).unwrap(), ..Layer::default() };
        settings.set_layer(layer(r#"{
            "world":{"npc/portrait.actor_contour":0.25,"npc/portrait.actor_brow_width":0.75},
            "city/sf":{"npc/portrait.actor_contour":0.5}
        }"#)).unwrap();
        assert_eq!(read(&mut settings, &on), (0.5, 0.75));
        assert_eq!(read(&mut settings, &["--portrait-sculpt", "--no-portrait-sculpt"]), (0., 1.));
        assert!(settings.set_layer(layer(r#"{"world":{"npc/portrait.actor_brow_width":0.12}}"#)).is_err());
    }

    #[test]
    fn portrait_hair_resolves_the_cast_and_one_walker_before_cooking() {
        use eo_assets::material_live::LiveRecords;
        use eo_data::scoped::Layer;
        use PortraitHair::*;

        let mut s = LiveRecords::default();
        s.add_settings().unwrap();
        let read = |s: &mut LiveRecords, flags: &[&str]| {
            let raw = flags.iter().map(|f| f.to_string()).collect::<Vec<_>>();
            let args = crate::parse_args_from(&raw).unwrap();
            portrait_hair(s, args.npc.portrait_hair, args.npc.portrait_hair_all).unwrap()
        };
        assert!(matches!(read(&mut s, &[]), (Source, Source)));
        assert!(matches!(read(&mut s, &["--portrait-hair"]), (Varied, Varied)));
        assert!(matches!(read(&mut s, &["--portrait-hair", "--no-portrait-hair"]), (Source, Source)));
        assert_eq!(read(&mut s, &["--portrait-hair-all"]), (All, All));
        assert_eq!(read(&mut s, &["--portrait-hair-all", "--no-portrait-hair"]), (Source, Source));
        assert_eq!(read(&mut s, &["--portrait-hair", "--no-portrait-hair-all"]), (Varied, Varied));
        let mut older = LiveRecords::default();
        assert!(matches!(read(&mut older, &[]), (Source, Source)));
        assert!(matches!(read(&mut older, &["--portrait-hair"]), (Varied, Varied)));
        let layer = |at: &str| Layer { at: serde_json::from_str(at).unwrap(), ..Layer::default() };
        s.set_layer(layer(r#"{"world":{"npc/portrait.hair":"varied"}}"#)).unwrap();
        assert!(matches!(read(&mut s, &[]), (Varied, Varied)));
        s.set_layer(layer(r#"{
            "world":{"npc/portrait.hair":"varied","npc/portrait.actor_hair":"source"},
            "city/sf":{"npc/portrait.hair":"bun","npc/portrait.actor_hair":"side-part"}
        }"#)).unwrap();
        assert!(matches!(read(&mut s, &[]), (Bun, SidePart)));
        assert!(matches!(read(&mut s, &["--no-portrait-hair"]), (Source, Source)));
        assert!(matches!(read(&mut s, &["--no-portrait-hair", "--portrait-hair"]), (Bun, SidePart)));
        s.set_layer(layer(r#"{"world":{"npc/portrait.hair":"all","npc/portrait.actor_hair":"lob"}}"#)).unwrap();
        assert_eq!(read(&mut s, &[]), (All, Lob));
        assert_eq!(read(&mut s, &["--no-portrait-hair-all"]), (Varied, Lob));
        s.set_layer(layer(r#"{"world":{"npc/portrait.hair":"crop"}}"#)).unwrap();
        assert_eq!(read(&mut s, &["--portrait-hair-all"]), (Crop, Crop));
        assert!(matches!(read(&mut s, &[]), (Crop, Crop)));
        s.set_layer(layer(r#"{"world":{"npc/portrait.hair":"ponytail"}}"#)).unwrap();
        assert!(matches!(read(&mut s, &[]), (Ponytail, Ponytail)));
        s.set_layer(layer(r#"{"world":{"npc/portrait.actor_hair":"waves"}}"#)).unwrap();
        assert!(matches!(read(&mut s, &[]), (Source, Waves)));
        s.set_layer(layer(r#"{"world":{"npc/portrait.hair":"waves","npc/portrait.actor_hair":"lob"}}"#)).unwrap();
        assert!(matches!(read(&mut s, &[]), (Waves, Lob)));
        assert!(matches!(read(&mut s, &["--no-portrait-hair"]), (Source, Source)));
        s.set_layer(layer(r#"{"world":{"npc/portrait.hair":"varied","npc/portrait.actor_hair":"ponytail"}}"#)).unwrap();
        assert!(matches!(read(&mut s, &[]), (Varied, Ponytail)));
        assert!(s.set_layer(layer(r#"{"world":{"npc/portrait.hair":"unknown"}}"#)).is_err());
    }

    fn exercise_fitted_walker(portrait: bool) {
        let set = eo_data::external::METAHUMAN_ACTOR;
        let Some(dir) = set.root().filter(|p| set.from_env() || p.exists()) else {
            eprintln!("skipping the optional single-actor pack");
            return;
        };
        let mut raw = ["--play", "--metahuman-actor", "--no-metahuman-crowd",
            "--people-eye-chart", "--strand-hair", "--people-inset-shadows", "--strand-depth-order"]
            .into_iter().map(str::to_owned).collect::<Vec<_>>();
        if portrait {
            raw.extend(["--people-portrait".to_owned(), "--metahuman-fit".to_owned()]);
        }
        if set.from_env() {
            raw.push("--no-external".into());
        }
        let mut args = crate::play::parse_play_for_test(&raw).unwrap();
        let mut saved = eo_ui::settings::Settings::default();
        saved.apply_feature_preset("maxCinematic");
        crate::ui::apply_play_settings(&saved, &raw, &mut args);
        let npc = args.npc;
        let recipe = LibraryRecipe {
            repo: eo_data::DataPaths::discover().unwrap().repo_root,
            cache: Some(eo_assets::default_cache_dir()),
            people: eo_agents::library::PeopleSource::MetaHuman,
            cook: eo_agents::library::CookOptions {
                vehicle_poses: true, vehicle_cabins: true,
                ..Default::default()
            },
            opts: AgentOpts { npc, ..Default::default() },
            portrait_hair: PortraitHair::Source,
            metahuman_actor: args.metahuman_actor,
            metahuman_fit: args.metahuman_fit,
            metahuman_crowd: args.metahuman_crowd,
            actor_style: PortraitHair::Source.into(),
            actor_build: None,
            coupe: None,
            rail_ground: Ground::Flat,
            imports: Default::default(),
        };
        assert_eq!(recipe.metahuman_actor.as_ref().unwrap().checked_root(&recipe.repo).unwrap(), dir);
        assert!(npc.strand_depth_order && npc.eye_chart && npc.inset_shadows && npc.live_pose);
        assert_eq!(npc.people_portrait, portrait);
        let mut ordinary = recipe.clone();
        ordinary.metahuman_actor = None;
        ordinary.metahuman_fit = None;
        ordinary.metahuman_crowd = None;
        let base = ordinary.library(&Default::default()).unwrap();
        let library = recipe.library(&Default::default()).unwrap();
        let cast = library.meta.metahuman_actor.as_ref().expect("requested portrait missing");
        let [model] = cast.models[..] else { panic!("expected exactly one portrait") };
        assert!(cast.uses_collection());
        assert!(base.meta.people_models.is_empty());
        assert_eq!(library.meta.people_models, [model]);
        assert_eq!(library.meta.family_heights.len(), 1);
        assert_eq!(library.meta.player_model, model);
        assert_eq!(library.meta.resident_count(), 0);
        assert_eq!(library.meta.motion.group_bind, base.meta.motion.group_bind);
        assert_eq!(library.meta.motion.person_group, [0]);
        let palette_clones = usize::from(library.hero_locomotion.is_some() || library.player_live_rig.is_some()) * 4;
        if portrait {
            assert_eq!(library.meshes.len(), base.meshes.len() + 5 + palette_clones);
            assert!(cast.portrait_mesh.is_some() && cast.speech_rig);
            assert!(cast.actor_bind(model).is_some());
            verify_fitted_arm_swing(&library, model);
        } else {
            assert_eq!(library.meshes.len(), base.meshes.len() + 4 + palette_clones);
            assert!(cast.portrait_mesh.is_none() && !cast.speech_rig);
        }
        let m = library.models[model as usize];
        assert_eq!(m.joints, 55);
        assert!(!cast.eye_overlay(m.meshes[0]).is_empty());
        assert_eq!(library.strand_grooms.len(), 1);
        assert_eq!(library.hd_heads.len(), 1);
        let actor = library.meta.hero_models.iter().find(|h| h.model == model).unwrap();
        let base_vertex = actor.base_vertex;
        // The source has 188786 vertices. A close portrait with a
        // groom map compacts precisely the odd flyaway ribbons.
        if portrait {
            let path = dir.join("1/hair.eom");
            let hair = std::fs::read(path).unwrap();
            let n = u32::from_le_bytes(hair[4..8].try_into().unwrap()) as usize;
            let removed = hair[16..].chunks_exact(52).take(n).filter(|v|
                v[48] == eo_agents::HERO_GROOM_FLYAWAY && v[50] % 2 != 0 && v[51] == 0x86
            ).count();
            assert_eq!(removed, 52632);
            assert_eq!(actor.vertex_count + removed as u32, 188786);
        } else {
            assert_eq!(actor.vertex_count, 188786);
        }
        assert!(actor.has_morphs);
        let make = |lib| {
            let mut f = Feeder::new(Arc::new(lib), Ground::Flat, None, SEED_INT).unwrap();
            f.hero.live_pose = true;
            f.hero.max_live_slots = 12;
            f.hero.live_radius_m = eo_render::people_hero::HERO_PLAY_DRAW_RADIUS_M;
            f.hero.strand_hair = true;
            f.context.cam_pos = [0., 1.65, 0.];
            f
        };
        let Some(crowd) = eo_data::external::METAHUMAN_CROWD.root().filter(|p| p.join("cast.json").is_file()) else {
            let mut only = make(library);
            only.context.local_cast = Some(Arc::from([]));
            let mut out = Vec::new();
            let mut frame = eo_sim::world::Frame::default();
            frame.regions.push(Default::default());
            frame.regions[0].walkers.push(eo_sim::output::AgentInstance {
                id: 1, kind: eo_sim::output::KIND_WALKER_BASE, ..Default::default()
            });
            only.build(&frame, &mut out);
            assert!(out.is_empty(), "a private lead must never fill ambient roles");
            return;
        };
        let library = library.with_local_crowd(&crowd, PortraitHair::Source, false, None).unwrap();
        let mut control = library.clone();
        control.meta.metahuman_actor = None;
        let mut off = make(control);
        let installed = library.meta.metahuman_actor.as_ref().unwrap();
        let fitted_scale = installed.build_for(model).filter(|_| eo_data::stature::real())
            .map(|build| build.height_m * eo_data::groundscale::people() as f32
                / installed.stature_for(model).expect("fitted portrait height"));
        let mut on = make(library);
        use eo_sim::output::{AgentBuffer, AgentInstance, KIND_WALKER_BASE, NpcBodyKind, NpcRichState};
        let walkers = [2., -2.5, -3., -4., -6.].into_iter().enumerate().map(|(i, z)| AgentInstance {
            id: i as u32 + 1,
            kind: KIND_WALKER_BASE,
            pos: [0., 0., z],
            speed: 1.25,
            ..Default::default()
        }).collect();
        let npc_rich = vec![
            NpcRichState { walker_id: 2, body_kind: NpcBodyKind::Child, ..Default::default() },
            NpcRichState { walker_id: 3, avatar_override: 0, ..Default::default() },
            NpcRichState { walker_id: 4, ..Default::default() },
        ];
        let mut frame = eo_sim::world::Frame {
            regions: vec![AgentBuffer { walkers, npc_rich, ..Default::default() }],
            ..Default::default()
        };
        let mut previous = None;
        let eye = Vec3::new(0., 1.65, 0.);
        for step in 0..13 {
            if step == 1 {
                let camera = eo_render::camera::Camera::new(eye, 0., 0., 1.);
                on.context.cam_planes = Some(eo_render::camera::frustum_planes(camera.view_proj()));
            }
            if step == 2 {
                frame.regions[0].walkers.reverse();
                frame.regions[0].walkers[0].pos[2] = -1.5;
            }
            if step == 3 { frame.regions[0].walkers.retain(|w| w.id != 4); }
            if step == 4 {
                frame.regions[0].walkers.push(AgentInstance {
                    id: 4, kind: KIND_WALKER_BASE, pos: [0., 0., -4.], speed: 1.25, ..Default::default()
                });
            }
            if step == 5 {
                frame.regions[0].walkers.last_mut().unwrap().pos[2] = -80.;
            }
            if step == 6 {
                frame.regions[0].walkers.last_mut().unwrap().pos[2] = -4.;
            }
            if step == 7 {
                // Nearer off-camera adults must not exhaust all 12 live
                // poses before a previously assigned walker is considered.
                frame.regions[0].walkers.extend((20..36).map(|id| AgentInstance {
                    id, kind: KIND_WALKER_BASE, pos: [0., 0., 2.], ..Default::default()
                }));
            }
            if step >= 8 {
                on.life.npc_fade = true;
                off.life.npc_fade = true;
                frame.regions[0].npc_rich[2].visibility = if step == 8 { 0.4 } else { 1. };
            }
            // Gaps over 0.5 s restart the spawn ramp. Check the portal
            // while continuously visible, then exercise re-entry separately.
            frame.time += match step {
                8 => 0.45,
                10 => 1.,
                11 | 12 => 0.33,
                _ => 1. / 15.,
            };
            for w in &mut frame.regions[0].walkers { w.anim += 0.2; }
            let mut a = Vec::new();
            let mut b = Vec::new();
            off.build(&frame, &mut a);
            on.build(&frame, &mut b);
            let target = on.walker_slots.iter().find(|s| s.id == 4 && step > 0);
            assert_eq!(b.iter().filter(|p| p.model == model).count(), usize::from(target.is_some()));
            if let Some(w) = target {
                let i = w.index;
                assert_eq!(b[i].model, model);
                assert_eq!(b[i].color & 0xffffff, 0xffffff);
                assert_eq!(b[i].color >> 24, a[i].color >> 24);
                let alpha = b[i].color >> 24;
                match step {
                    8 => assert_eq!(alpha, 102, "40% portal visibility"),
                    9 | 12 => assert_eq!(alpha, 255, "full coverage"),
                    10 => assert_eq!(alpha, 0, "returned after an absence"),
                    11 => assert!((120..=140).contains(&alpha), "mid-fade alpha {alpha}"),
                    _ => {}
                }
                b[i].model = a[i].model;
                b[i].color = a[i].color;
                if let Some(scale) = fitted_scale {
                    assert_eq!(b[i].scale, scale);
                }
                b[i].scale = a[i].scale;
            }
            assert_eq!(a, b, "pose, placement or another resident changed at step {step}");
            let hero = &on.hero_output;
            assert!(hero.instances.len() <= 12);
            if step == 7 { assert_eq!(hero.instances.len(), 12); }
            let active = hero.instances.iter().find(|h| h.mesh_slice[0] == base_vertex);
            assert_eq!(active.is_some(), target.is_some() && !matches!(step, 5 | 8 | 10 | 11),
                       "wrong pose owner at step {step}");
            assert_eq!(hero.strand_instances.len(), usize::from(active.is_some()));
            if let Some(h) = active {
                assert_eq!(h.mesh_slice[3] as usize, target.unwrap().index);
                assert_eq!(&h.rig_info[1..3], &[55, 0]);
                let bits = eo_agents::HERO_FLAG_HD_HEAD | eo_agents::HERO_FLAG_HAS_HD_BODY | eo_agents::HERO_FLAG_MORPHS;
                assert_eq!(h.rig_info[3] & bits, bits);
                let slot = h.rig_info[0] as usize;
                assert_eq!(hero.strand_instances[0].hero_slot as usize, slot);
                let start = slot * eo_agents::HERO_MAX_JOINTS * 3;
                let rows = &hero.live_bones[start..start + 55 * 3];
                assert!(rows.iter().flatten().all(|v| v.is_finite()));
                if let Some(old) = previous.replace(rows.to_vec()) {
                    assert_ne!(old.as_slice(), rows, "unanimated body at step {step}");
                }
            }
        }
        let camera = on.context.cam_planes.take().unwrap();
        for parked in [true, false] {
            on.context.cam_planes = (!parked).then_some(camera);
            frame.regions[0].walkers.iter_mut().find(|w| w.id == 4).unwrap().pos[0] += 0.25;
            frame.time += 1. / 15.;
            let mut agents = vec![];
            on.build(&frame, &mut agents);
            let walker = on.walker_slots.iter().find(|s| s.id == 4).unwrap();
            assert_eq!(agents[walker.index].model, model);
            let posed = on.hero_output.instances.iter().any(|i| i.mesh_slice[0] == base_vertex);
            assert_eq!(posed, !parked, "only the active city view owns a live portrait slot");
            if !parked {
                let actor = on.hero_output.instances.iter().find(|i| i.mesh_slice[0] == base_vertex).unwrap();
                assert_eq!(actor.hair_dynamics[0], 0., "no velocity from pre-park feet");
            }
        }
        // No intervening parked post. A coalesced gap still breaks the
        // velocity baseline, even with the ordinary fade disabled.
        on.life.npc_fade = false;
        frame.time += 0.75;
        frame.regions[0].walkers.iter_mut().find(|w| w.id == 4).unwrap().pos[0] += 0.5;
        on.build(&frame, &mut vec![]);
        let returned = on.hero_output.instances.iter().find(|i| i.mesh_slice[0] == base_vertex).unwrap();
        assert_eq!(returned.hair_dynamics[0], 0., "no velocity across a coalesced gap");

        // Same time, same region and reused IDs, but a replacement
        // simulation. Walker 5 is now nearest. Old 4 has no claim.
        let context = on.context.clone();
        let feed = FeedThread::start(on);
        feed.replace_world();
        frame.regions[0].walkers.retain(|w| matches!(w.id, 4 | 5));
        frame.regions[0].npc_rich.clear();
        let new_owner = frame.regions[0].walkers.iter().position(|w| w.id == 5).unwrap();
        feed.post_with_context(frame, Default::default(), Some(context));
        let agents = feed.wait_output(2.).expect("new simulation");
        assert_eq!(agents.iter().filter(|a| a.model == model).count(), 1);
        assert_eq!(agents[new_owner].model, model);
    }

    #[test]
    fn crowd_walls_match_pavilion_mesh_and_clear_the_footway() {
        use eo_agents::feed::{keep_out_of_buildings, WALL_CLEARANCE_M};
        use eo_assets::placement::{pavilion_wall, place, PlacementConstants};
        use eo_street::BuildingIndex;
        use glam::{DVec2, DVec3};
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let manifest = eo_assets::load_blender_buildings(&paths.repo_root).unwrap();
        let model = manifest.iter().find(|b| b.record_key() == "112072207").unwrap();
        assert_eq!(model.report.as_ref().and_then(|r| r.ground.as_deref()), Some("pavilion"));
        let b = city.buildings.iter().find(|b| b.id == model.record_key()).unwrap();
        let placement_ring: Vec<_> = b.record_polygon().iter().map(|p| DVec2::from_array(p.map(f64::from))).collect();
        let pose = place(model, &placement_ring, b.height as f64, &PlacementConstants::load().unwrap(), &|_, _| Some(0.)).unwrap();
        let (mesh, _) = eo_assets::load_model(&paths.repo_root, None, &model.assets.exterior).unwrap();
        let vertices: Vec<_> = mesh.positions.iter().map(|p| {
            let w = pose.world_from_model.transform_point3(DVec3::from_array(p.map(f64::from)));
            DVec2::new(w.x, w.z)
        }).collect();
        let ring: Vec<_> = b.ring.iter().map(|p| p.map(f64::from)).collect();
        let wall = pavilion_wall(&ring).unwrap();
        assert_eq!(wall.len(), 39);
        for &p in &wall {
            assert!(vertices.iter().any(|v| v.distance(DVec2::from_array(p)) < 0.002), "wall misses mesh at {p:?}");
        }
        let chord_index = BuildingIndex::new(vec![ring]);
        let actual = BuildingIndex::new(vec![wall.clone()]);
        let footway = city.roads.iter().find(|r| r.id == "1311508636").unwrap();
        let mut original = Vec::new();
        for w in footway.points64.windows(2) {
            for i in 0..=80 {
                original.push(DVec2::from_array(w[0]).lerp(DVec2::from_array(w[1]), i as f64 / 80.).to_array());
            }
        }
        keep_out_of_buildings(&mut original, &chord_index, WALL_CLEARANCE_M);
        let inside = |v: &&[f64; 2]| actual.contains(v[0], v[1]);
        let before = original.iter().filter(inside).count();
        assert!(before > 0, "negative control must penetrate the rendered wall");
        keep_out_of_buildings(&mut original, &actual, WALL_CLEARANCE_M);
        assert_eq!(original.iter().filter(inside).count(), 0);
        let mut min_dist = f64::INFINITY;
        for p in original.iter().copied().map(DVec2::from_array) {
            for i in 0..wall.len() {
                let a = DVec2::from_array(wall[i]);
                let ab = DVec2::from_array(wall[(i + 1) % wall.len()]) - a;
                let t = (ab.dot(p - a) / ab.length_squared()).clamp(0., 1.);
                min_dist = min_dist.min(p.distance(a + t * ab));
            }
        }
        eprintln!("Pavilion, {} samples, {before} inside before, 0 after, closest {min_dist:.6} m", original.len());
        assert!(min_dist >= WALL_CLEARANCE_M - 1e-5);
    }

    #[test]
    fn crowd_walls_pavilion_motion_is_continuous_along_both_footways() {
        use eo_agents::feed::{PavilionWall, WALL_CLEARANCE_M};
        use eo_street::BuildingIndex;
        use glam::DVec2;
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let building = city.buildings.iter().find(|b| b.id == "112072207").unwrap();
        let ring: Vec<_> = building.ring.iter().map(|p| p.map(f64::from)).collect();
        let wall = eo_assets::placement::pavilion_wall(&ring).unwrap();
        let pavilion = PavilionWall::new(&wall).expect("convex ground wall");
        let chords = BuildingIndex::new(vec![ring]);
        let arcs = BuildingIndex::new(vec![wall.clone()]);
        let push = |b: &BuildingIndex, p: DVec2| {
            b.push_outside(p.x, p.y, WALL_CLEARANCE_M).map(DVec2::from_array).unwrap_or(p)
        };
        let fix = |p: DVec2| push(&chords, DVec2::from_array(pavilion.clear(p.to_array())));
        let distance = |p: DVec2| {
            wall.iter().enumerate().map(|(i, &v)| {
                let a = DVec2::from_array(v);
                let t = DVec2::from_array(wall[(i + 1) % wall.len()]) - a;
                p.distance(a + t * (t.dot(p - a) / t.length_squared()).clamp(0., 1.))
            }).fold(f64::INFINITY, f64::min)
        };
        for (id, a, b) in [
            ("1311508636", [-4952.6, -3284.4], [-4959.8, -3289.6]),
            ("1311508637", [-4947.6, -3281.2], [-4952.6, -3284.4]),
        ] {
            let road = city.roads.iter().find(|r| r.id == id).unwrap();
            let segment = road.points64.windows(2).find(|w| {
                DVec2::from_array(w[0]).distance(DVec2::from_array(a)) < 1e-6
                    && DVec2::from_array(w[1]).distance(DVec2::from_array(b)) < 1e-6
            }).expect("surveyed footway segment");
            let point = |t| DVec2::from_array(segment[0]).lerp(DVec2::from_array(segment[1]), t);
            if id == "1311508636" {
                // The nearest chord changes between consecutive points.
                let (u, v) = (point(1731. / 8000.), point(1732. / 8000.));
                let old = |p| push(&arcs, push(&chords, p));
                assert!(u.distance(v) < 0.0012);
                assert!(old(u).distance(old(v)) > 0.8);
                assert!(fix(u).distance(fix(v)) < 0.002);
                // Replacing the chord by the nearest arc still jumps two samples later.
                let (u, v) = (point(1733. / 8000.), point(1734. / 8000.));
                assert!(push(&arcs, u).distance(push(&arcs, v)) > 0.15);
                assert!(fix(u).distance(fix(v)) < 0.002);
            }
            let mut previous: Option<DVec2> = None;
            let (mut closest, mut stride) = (f64::INFINITY, 0.0f64);
            for i in 0..=800 {
                let raw = point(i as f64 / 800.);
                let p = fix(raw.as_vec2().as_dvec2());
                assert!(!arcs.contains(p.x, p.y));
                assert!(distance(p) >= WALL_CLEARANCE_M - 1e-7);
                assert!(fix(p).distance(p) < 1e-7);
                let foot = p.as_vec2().as_dvec2();
                closest = closest.min(distance(foot));
                if let Some(last) = previous { stride = stride.max(last.distance(foot)); }
                previous = Some(foot);
            }
            let step = point(0.).distance(point(1.)) / 800.;
            eprintln!("Pavilion {id}: 801 samples, raw step {step:.6} m, peak {stride:.6} m, closest {closest:.6} m");
            // Two rounded f32 positions at the local coordinate magnitude.
            let rounding = f64::from(f32::EPSILON) * point(0.).length();
            assert!(closest >= WALL_CLEARANCE_M - rounding);
            assert!(stride < 1.3 * step + 2. * rounding);
        }
    }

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
        let slot = |id, index| WalkerSlot { id, index, held: None, action: None, feet: [7., 0., 8.], style: 0, phase: 0., stride_m: 1.4 };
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
    fn held_props_share_their_owners_visibility_after_vehicle_removal() {
        use eo_agents::feed::{HeldSlot, WalkerSlot};
        let slot = |index, prop| WalkerSlot {
            id: index as u64, index, action: None, feet: [0.; 3],
            held: Some(HeldSlot { index: prop, kind: eo_sim::output::HeldPropKind::CoffeeCup, live: true }),
            style: 0, phase: 0., stride_m: 1.,
        };
        let body = GpuAgent { pos: [1., 0., 0.], ..Default::default() };
        let hidden = GpuAgent { pos: [-1., 0., 0.], ..body };
        let cup = GpuAgent { model: 2, ..hidden };
        let other = GpuAgent { model: 2, ..body };
        let mut out = vec![];
        filter_carriers(&mut dents::DentCars::default(), None, &[body, hidden, cup, other], &mut out,
            &[slot(1, 4), slot(3, 5)], &[0, 2], |a| a.pos[0] > 0.);
        assert_eq!(out, [body, cup]);
    }

    #[test]
    fn portrait_held_requires_the_same_walker_hand_item_and_published_transform() {
        use eo_agents::feed::{HeldSlot, PortraitFeed, PortraitHeld, WalkerSlot};
        use eo_agents::props::HandheldEmission;
        use eo_player::people_contact::WalkerPose;
        use eo_sim::output::HeldPropKind;
        use glam::Quat;
        let mut lib = Library::default();
        let kind = HeldPropKind::GroceryBag;
        let slot = eo_agents::props::prop_slot(kind).unwrap();
        lib.meta.handheld_prop_models = vec![eo_agents::NO_MESH; eo_agents::props::HANDHELD_PROP_COUNT];
        lib.meta.handheld_prop_models[slot] = 17;
        lib.meta.model_names = vec![String::new(); 18];
        lib.meta.model_names[17] = eo_agents::props::prop_model_name(kind).into();
        lib.meta.carry_grip_requested = true;
        lib.meta.carry_grip[slot] = true;
        let item = HeldSlot { index: 2, kind, live: true };
        let owner = WalkerSlot {
            id: (1 << 32) + 7, index: 1, action: None, feet: [2048., 1., -1700.],
            held: Some(item), style: 0, phase: 0., stride_m: 1.,
        };
        lib.models.resize_with(59, eo_agents::GpuModel::default);
        lib.models[58].class = eo_agents::CLASS_PERSON;
        let body = GpuAgent {
            model: 58, scale: 0.85, color: u32::MAX, pos: owner.feet,
            rot: Quat::from_rotation_y(0.3).to_array(), ..Default::default()
        };
        let bag = GpuAgent {
            model: 17, pos: [2048.3, 2.1, -1699.8], flags: eo_agents::AGENT_PLAYER, scale: 1., ..body
        };
        let wrist_world = Vec3::new(2048.3, 2.2, -1699.8);
        let origin = Vec3::from(body.pos);
        let owner_inverse = Quat::from_array(body.rot).inverse();
        let emission = HandheldEmission {
            hand: "right", wrist_owner_m: (owner_inverse * (wrist_world - origin)).to_array(),
            item_owner_m: (owner_inverse * (Vec3::from(bag.pos) - origin)).to_array(),
            item_owner_rot: Quat::IDENTITY.to_array(), grip_eligible: true,
            origin_weight: Some(1.), transition_settled: Some(true), transition_candidate: None,
        };
        use eo_agents::pose_pool::{J_R_HAND, LIVE_POSE_JOINTS};
        let mut bind = [[0.; 3]; LIVE_POSE_JOINTS];
        bind[J_R_HAND] = [0.12, 0.9, 0.17];
        let hand_spin = Quat::from_rotation_z(0.35);
        let posed_wrist = owner_inverse * (wrist_world - origin) / body.scale;
        let translation = posed_wrist - hand_spin * Vec3::from(bind[J_R_HAND]);
        let skin = glam::Mat4::from_rotation_translation(hand_spin, translation).transpose().to_cols_array_2d();
        let hand_rows = [
            [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
            [skin[0], skin[1], skin[2]],
        ];
        let emitted = PortraitHeld { owner_slot: 0, item, emission };
        let p = PortraitFeed {
            walker_id: Some(owner.id), agent_index: Some(owner.index), held: Some(emitted), ..Default::default()
        };

        // This is the real post-feed obstacle clamp. It moves the owner and
        // attachment before AgentRuntime stores source and updates the hero root.
        let zone = SubwayOpeningZone::from_ring(vec![
            [2047.5, -1700.5], [2048.5, -1700.5], [2048.5, -1699.5], [2047.5, -1699.5],
        ]).unwrap();
        let mut source = Arc::new(vec![bag, body, bag]);
        let mut owners = [owner];
        let mut feed_hero = Some(Arc::new(eo_agents::HeroFrameOutput {
            instances: vec![eo_agents::HeroInstanceData {
                pos_scale: [body.pos[0], body.pos[1], body.pos[2], body.scale],
                rot: body.rot, mesh_slice: [0, 0, 0, 1],
                rig_info: [3, LIVE_POSE_JOINTS as u32, 0, 0], ..Default::default()
            }],
            ..Default::default()
        }));
        clamp_fed_output_with_zones(&mut source, &mut owners, &mut feed_hero, Some(&lib), &Ground::Flat, &[zone], 0.35);
        let owner = owners[0];
        assert_ne!(source[1].pos, body.pos);
        assert_eq!(source[1].pos, owner.feet);
        let fed_hero = feed_hero.as_ref().unwrap();
        let clamped = portrait_held(&p, &owners, &lib, &source, &source, body.model,
            &fed_hero.instances[0], &bind, &hand_rows).unwrap();
        let clamp_delta = Vec3::from(source[1].pos) - origin;
        let clamped_wrist: [f32; 3] = serde_json::from_value(clamped["socket_wrist_m"].clone()).unwrap();
        assert!(Vec3::from(clamped_wrist).distance(wrist_world + clamp_delta) < 0.002);

        let pose = WalkerPose {
            model: body.model, route_feet: source[1].pos, feet: [2049., 1.2, -1699.],
            rotation: Quat::from_rotation_y(-0.8).to_array(), walking_speed: 0.2, phase: 0.24,
        };
        let mut list = source.as_ref().clone();
        apply_walker_poses(&mut list, &owners, &[(owner.id, pose)].into_iter().collect(), None);
        let hero = patch_hero_with_physical_walkers(fed_hero, &list).instances[0];
        let check = |p, owner, list: &[GpuAgent], lib: &Library| {
            portrait_held(&p, &[owner], lib, &source, list, body.model, &hero, &bind, &hand_rows)
        };
        let receipt = check(p, owner, &list, &lib).unwrap();
        assert_eq!(receipt["walker_id"], owner.id);
        assert_eq!(receipt["prop_index"], 2);
        assert_eq!(receipt["position_m"], serde_json::json!(list[2].pos));
        assert_eq!(receipt["active_hand"], "right");
        assert_eq!(receipt["wrist_joint"], J_R_HAND);
        assert!(receipt["wrist_pose_error_m"].as_f64().unwrap() <= 0.002);
        assert_eq!(receipt["role"], "prop-grocery-bag");
        assert_eq!(receipt["grip_eligible"], true);
        assert_eq!(receipt["origin_weight"], 1.);
        assert_eq!(receipt["transition_settled"], true);
        assert_eq!(receipt["grip_applied"], true);
        let turn = Quat::from_array(pose.rotation) * owner_inverse;
        let expected_wrist = Vec3::from(pose.feet) + turn * (wrist_world - origin);
        let logged_wrist: [f32; 3] = serde_json::from_value(receipt["socket_wrist_m"].clone()).unwrap();
        assert!(Vec3::from(logged_wrist).distance(expected_wrist) < 0.002);
        assert!((receipt["socket_to_item_m"].as_f64().unwrap() - f64::from(wrist_world.distance(Vec3::from(bag.pos)))).abs() < 0.002);
        // A pre-clamp item accidentally left behind must also fail even
        // when the final body and the item are otherwise a valid pair.
        let mut stale_source = source.as_ref().clone();
        stale_source[2] = bag;
        assert!(portrait_held(&p, &owners, &lib, &stale_source, &list, body.model, &hero, &bind, &hand_rows).is_none());
        let mut stale_rows = hand_rows;
        stale_rows[1][1][3] += 0.04;
        assert!(portrait_held(&p, &owners, &lib, &source, &list, body.model, &hero, &bind, &stale_rows).is_none());
        let mut invalid_rows = hand_rows;
        invalid_rows[1][0][0] = f32::NAN;
        assert!(portrait_held(&p, &owners, &lib, &source, &list, body.model, &hero, &bind, &invalid_rows).is_none());
        invalid_rows[1] = [[0.; 4]; 3];
        assert!(portrait_held(&p, &owners, &lib, &source, &list, body.model, &hero, &bind, &invalid_rows).is_none());
        assert!(portrait_held(&p, &owners, &lib, &source, &list, body.model, &hero, &bind[..J_R_HAND], &hand_rows).is_none());
        let release = PortraitFeed { held: None, ..p };
        assert!(check(release, owner, &list, &lib).is_none());
        assert!(check(p, WalkerSlot { held: None, ..owner }, &list, &lib).is_none());
        assert!(check(p, WalkerSlot { id: 7, ..owner }, &list, &lib).is_none());
        assert!(check(p, owner, &list[..2], &lib).is_none());
        let other = HeldSlot { index: 0, ..item };
        assert!(check(p, WalkerSlot { held: Some(other), ..owner }, &list, &lib).is_none());
        let cart = HeldSlot { kind: HeldPropKind::ShoppingCart, ..item };
        assert!(check(PortraitFeed { held: Some(PortraitHeld { item: cart, ..emitted }), ..p },
            WalkerSlot { held: Some(cart), ..owner }, &list, &lib).is_none());
        for wrong in [bag, GpuAgent { model: 18, ..list[2] }, GpuAgent { rot: body.rot, ..list[2] }] {
            assert!(check(p, owner, &[bag, list[1], wrong], &lib).is_none());
        }
        let with_emission = |emission| PortraitFeed { held: Some(PortraitHeld { emission, ..emitted }), ..p };
        let mut forged_wrist = emission;
        forged_wrist.wrist_owner_m[0] += 0.03;
        assert!(check(with_emission(forged_wrist), owner, &list, &lib).is_none());
        assert!(check(with_emission(HandheldEmission { hand: "left", ..emission }), owner, &list, &lib).is_none());
        for origin_weight in [None, Some(0.)] {
            let q = with_emission(HandheldEmission {
                origin_weight, transition_settled: origin_weight.map(|_| true), ..emission
            });
            assert_eq!(check(q, owner, &list, &lib).unwrap()["grip_applied"], false);
        }
        // The periodic log must also publish a short pickup/release or a
        // settling grip without waiting a full second.
        let state = |p: PortraitFeed| PortraitLogState {
            walker_id: p.walker_id, city: true, uploaded: true, pose_status: "complete_in_frustum",
            held_status: if p.held.is_some() { "verified" } else { "no_emitted_handheld" },
            held: check(p, owner, &list, &lib).and(p.held).map(PortraitHeldState::new),
        };
        let released = state(release);
        let settled = state(p);
        let in_transition = with_emission(HandheldEmission { transition_settled: Some(false), ..emission });
        let transitioning = check(in_transition, owner, &list, &lib).unwrap();
        assert_eq!(transitioning["grip_applied"], true);
        assert_eq!(transitioning["transition_settled"], false);
        assert!(transitioning["transition_candidate"].is_null());
        for found in [true, false] {
            let handover = with_emission(HandheldEmission {
                transition_settled: Some(false), transition_candidate: Some(found), ..emission
            });
            assert_eq!(check(handover, owner, &list, &lib).unwrap()["transition_candidate"], found);
            let stale = with_emission(HandheldEmission { transition_candidate: Some(found), ..emission });
            assert!(check(stale, owner, &list, &lib).is_none());
        }
        let pickup = state(in_transition);
        assert!(portrait_log_due(Some((1., released)), 1.01, pickup));
        assert!(!portrait_log_due(Some((1.01, pickup)), 1.10, pickup));
        assert!(portrait_log_due(Some((1.01, pickup)), 1.26, settled));
        assert!(portrait_log_due(Some((1.26, settled)), 1.30, released));
        lib.meta.carry_grip[slot] = false;
        assert!(check(p, owner, &list, &lib).is_none());
        let fallback = with_emission(HandheldEmission {
            grip_eligible: false, origin_weight: None, transition_settled: None, ..emission
        });
        assert_eq!(check(fallback, owner, &list, &lib).unwrap()["grip_applied"], false);
        lib.meta.model_names[17] = "wrong-role".into();
        assert!(check(fallback, owner, &list, &lib).is_none());
    }

    #[test]
    fn portrait_hand_rows_require_the_complete_matching_visible_upload() {
        use eo_agents::pose_pool::LIVE_POSE_JOINTS;
        use serde_json::json;
        let inst = eo_agents::HeroInstanceData {
            pos_scale: [10., 2., -12., 0.85], rot: glam::Quat::IDENTITY.to_array(),
            rig_info: [3, LIVE_POSE_JOINTS as u32, 0, 0], mesh_slice: [42, 573, 0, 7],
            ..Default::default()
        };
        let matrix = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];
        let rows = [matrix, matrix];
        let zero_matrix = [[0.0_f32; 4]; 3];
        let row = json!({
            "slot":1, "model":58, "lod":0, "agent_index":7, "pose_slot":3,
            "joints":LIVE_POSE_JOINTS, "mesh_slice":inst.mesh_slice, "position_scale":inst.pos_scale,
            "complete_pose":true, "pose_status":"complete", "body_in_frustum":true, "head_in_frustum":true,
            "pose_upload":{"hand_skin_rows": rows},
        });
        let check = |row: Option<&serde_json::Value>| portrait_hand_rows(row, 1, &inst, 58);
        assert_eq!(check(Some(&row)), Ok(rows));
        assert_eq!(check(None), Err("missing_draw_row"));
        let mut live = row.clone();
        live["lod"] = json!(1);
        live["reduced_live_mesh"] = json!(true);
        assert_eq!(check(Some(&live)), Ok(rows));
        live["mesh_slice"] = json!([42, 572, 0, 7]);
        assert_eq!(check(Some(&live)), Err("draw_row_mismatch"));
        for (key, value, reason) in [
            ("model", json!(51), "draw_row_mismatch"), ("pose_slot", json!(0), "draw_row_mismatch"),
            ("agent_index", json!(8), "draw_row_mismatch"), ("lod", json!(1), "draw_row_mismatch"),
            ("mesh_slice", json!([42, 573, 1, 7]), "draw_row_mismatch"),
            ("complete_pose", json!(false), "incomplete_pose"),
            ("pose_status", json!("velocity_mirror_unavailable"), "velocity_mirror_unavailable"),
            ("pose_status", json!("pose_mismatch"), "pose_mismatch"),
            ("pose_upload", serde_json::Value::Null, "missing_pose_upload"),
            ("pose_upload", json!({}), "missing_hand_rows"),
            ("pose_upload", json!({"hand_skin_rows":[matrix]}), "invalid_hand_rows"),
            ("pose_upload", json!({"hand_skin_rows":[matrix, zero_matrix]}), "invalid_hand_rows"),
            ("body_in_frustum", json!(false), "outside_frustum"),
            ("head_in_frustum", serde_json::Value::Null, "unknown_frustum"),
        ] {
            let mut wrong = row.clone();
            wrong[key] = value;
            assert_eq!(check(Some(&wrong)), Err(reason), "{key}");
        }
    }

    #[test]
    fn held_props_follow_their_live_roots_through_contact_and_separation() {
        use eo_agents::feed::{HeldSlot, WalkerSlot};
        use eo_player::people_contact::WalkerPose;
        use glam::Quat;
        let owner = |index, prop| WalkerSlot {
            id: index as u64, index, action: None, feet: [2., 0., 5.],
            held: Some(HeldSlot { index: prop, kind: eo_sim::output::HeldPropKind::Phone, live: true }),
            style: 0, phase: 0., stride_m: 1.,
        };
        let slots = [owner(0, 3), owner(1, 2)];
        let start = Quat::from_rotation_y(0.6);
        let end = Quat::from_rotation_y(-0.8) * Quat::from_rotation_z(0.35);
        let hand = Vec3::new(0.19, 1.15, 0.14);
        let grip = Quat::from_rotation_x(-0.4);
        let body = GpuAgent { pos: slots[0].feet, rot: start.to_array(), ..Default::default() };
        let phone = GpuAgent {
            pos: (Vec3::from(body.pos) + start * hand).to_array(),
            rot: (start * grip).to_array(), model: 2, ..body
        };
        let mut list = [body, body, phone, phone];
        let pose = WalkerPose {
            model: body.model, route_feet: body.pos, feet: [3., 0.2, 7.],
            rotation: end.to_array(), walking_speed: 0.1, phase: 0.5,
        };
        let poses = [(slots[0].id, pose)].into_iter().collect();
        apply_walker_poses(&mut list, &slots, &poses, None);
        let moved = list[0].pos;
        list[0].pos[0] += 0.6;
        translate_held(&mut list, &slots[0], moved);
        let expected = Vec3::from(list[0].pos) + end * hand;
        assert!(expected.distance(Vec3::from(list[3].pos)) < 1e-5);
        assert!((end * grip).dot(Quat::from_array(list[3].rot)).abs() > 0.99999);
        assert_eq!([list[1], list[2]], [body, phone]);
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

    /// A player in a station or on an upper floor is a player: no one before them is left out as
    /// before a film camera, who would then stand in their way unseen.
    #[test]
    fn a_player_below_the_street_is_no_film_camera() {
        struct Flat;
        impl eo_player::GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
        }
        let cw = eo_player::CollisionWorld::new(Arc::new(Flat), Arc::new(eo_player::BuildingSet::empty()), 1);
        let mut rt = make_rt(true, false);
        assert!(!rt.played);
        for depth in [0.0, -6.0, 5.0] {
            rt.set_traffic_obstacle(&eo_player::Player::new(glam::DVec3::new(0.0, depth, 0.0), 0.0), &cw);
            assert!(rt.played, "{depth} m from the street");
            rt.leave_player();
            assert!(!rt.played && rt.on_foot_player.is_none() && rt.traffic_obstacle.is_none());
        }
    }

    fn make_rt(on: bool, remote_mode: bool) -> AgentRuntime {
        AgentRuntime {
            opts: AgentOpts { on, ..Default::default() },
            walk_map: None,
            remote_visits: None,
            rail_anchors: Default::default(),
            exiting_driver: None,
            driver_pose: None,
            drivers: Default::default(),
            driver_eye: None,
            traffic_obstacle: None,
            left_cars: vec![],
            on_foot_player: None,
            player_at_wheel: false,
            played: false,
            shot_crowd: None,
            give_way_at: None,
            eye_start: Default::default(),
            lib: None,
            traffic_models: None,
            trains: None,
            rail_view_time: None,
            lib_rx: None,
            sim_rx: None,
            corridor_hour: None,
            last_hour: f64::NAN,
            gg_ground: None,
            sim: None,
            feed: None,
            feed_failed: false,
            footing: None,
            ground: Ground::Flat,
            structures: None,
            physical_traffic: Default::default(),
            walk_doors: None,
            wrecks: vec![],
            wreck_places: Default::default(),
            vehicle_slots: Vec::new(),
            damage_marks: Vec::new(),
            dent_cars: Default::default(),
            one_car: Default::default(),
            dent_extras: Vec::new(),
            traffic_observations: None,
            model_footprints: Arc::new(FootprintSlot::default()),
            remote_traffic: Default::default(),
            walker_selection: None,
            portrait_gallery: false,
            local_cast: None,
            walker_slots: Vec::new(),
            dog_slots: Vec::new(),
            dog_sounds: Vec::new(),
            physical_walkers: Default::default(),
            struck: Default::default(),
            physical_dogs: Default::default(),
            posed_agents: Vec::new(),
            vehicle_ground: None,
            vehicle_ground_armed: false,
            player_car_proof: None,
            reset_traffic: false,
            reset_gpu_history: false,
            reset_walkers: false,
            reset_dogs: false,
            last: None,
            interp: Default::default(),
            interp_drawn: Vec::new(),
            last_hero: None,
            portrait_budget: PortraitBudget::default(),
            last_portrait_log: None,
            hero_on_gpu: false,
            player_hero_input: None,
            placed: Default::default(),
            last_steps: 0,
            last_corridor_steps: 0,
            scratch: vec![],
            live_paint: Default::default(),
            car_parts: Default::default(),
            bus_livery: Default::default(),
            extras: vec![],
            extra_people: vec![],
            opening_rows: vec![],
            screen_rows: vec![],
            clip_extras: vec![],
            hero_rows: vec![],
            workshop_pose: None,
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
            feed_posted: 0,
            feed_taken: 0,
            capture_feed_timeout: None,
            cuts: 0,
            plazas: Default::default(),
            open_arcades: None,
            decks: None,
            crowd_walls: None,
            water_life: None,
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
            crow_habitat: None,
            fauna: None,
            npc_interact: false,
            stolen_sim_vehicles: std::collections::HashSet::new(),
            last_player_kinematics: None,
            audio_visemes: std::collections::HashMap::new(),
            dialogue_timelines: std::collections::HashMap::new(),
            npc_realism_cache: std::collections::HashMap::new(),
            capture_npc_meta: std::collections::HashMap::new(),
            recipe: None,
        }
    }

    #[test]
    fn capture_walker_id_requires_a_unique_current_upload_owner() {
        let mut rt = make_rt(true, false);
        let a = GpuAgent { model: 58, pos: [1., 2., 3.], scale: 0.875, ..Default::default() };
        let placement = [1., 2., 3., 0.875];
        rt.last = Some(Arc::new(vec![a, a]));
        rt.walker_slots.push(eo_agents::feed::WalkerSlot {
            id: 108, index: 1, held: None, action: None, feet: a.pos, style: 0, phase: 0., stride_m: 1.,
        });
        assert_eq!(rt.capture_walker_id(58, 1, placement), None);
        rt.hero_on_gpu = true;
        assert_eq!(rt.capture_walker_id(58, 1, placement), None); // no active feed
        for publication in [Some((0, 0)), Some((4, 3)), Some((3, 4))] {
            assert_eq!(rt.published_walker_id(58, 1, placement, publication), None);
        }
        let current = Some((4, 4));
        assert_eq!(rt.published_walker_id(58, 1, placement, current), Some(108));
        assert_eq!(rt.published_walker_id(58, 0, placement, current), None);
        assert_eq!(rt.published_walker_id(59, 1, placement, current), None);
        assert_eq!(rt.published_walker_id(58, 1, [1., 2., 3., 1.], current), None);
        rt.walker_slots.push(eo_agents::feed::WalkerSlot {
            id: 109, index: 1, held: None, action: None, feet: a.pos, style: 0, phase: 0., stride_m: 1.,
        });
        assert_eq!(rt.published_walker_id(58, 1, placement, current), None);
        rt.walker_slots.pop();
        rt.retire_publication();
        assert_eq!(rt.published_walker_id(58, 1, placement, current), None);
    }

    #[test]
    fn locked_riders_ignore_the_previous_world_until_the_replacement_arrives() {
        use eo_sim::activities::{Attachment, Pose};
        let mut rt = make_rt(true, false);
        let map = Arc::new(eo_sim::navigation::WalkMap::default());
        rt.walk_map = Some(map.clone());
        rt.sim_time = 17.5;
        rt.rail_anchors = Arc::new(vec![Attachment {
            key: 37, feet: [1., 0., 2.], rotation: [0., 0., 0., 1.],
            speed: 0., pose: Pose::Wait, lighting: 1.,
        }]);
        map.activities.attachments(rt.rail_anchors.clone());
        let paths = eo_data::DataPaths::discover().unwrap();
        let riders = || {
            let mut visits = RemoteVisits::new(&paths, map.clone()).unwrap();
            let mut frame = eo_sim::world::Frame::default();
            frame.regions.push(Default::default());
            visits.append(&mut frame, [0., 0.], 12.);
            frame.regions[0].activities.iter().filter(|(_, action)| action.moving == Some(37)).count()
        };
        let _ = rt.rail_frame([0.; 3], RiderFrame::Warmup);
        assert_eq!(riders(), 1, "unlocked warm-up left the live rider in place");
        rt.lock_capture_feed(Some(std::time::Duration::from_secs(5)));
        assert_eq!(rt.rider_time(RiderFrame::Warmup), Some(WARMUP_STEPS as f64 * eo_sim::consts::FIXED_STEP_S));
        // A replacement with no train must also retire the old catalog entry.
        let _ = rt.rail_frame([0.; 3], RiderFrame::Warmup);
        assert!(rt.rail_anchors.is_empty());
        assert_eq!(riders(), 0);
        rt.sim_rx = Some(std::sync::mpsc::channel().1);
        assert_eq!(rt.rider_time(RiderFrame::Draw(rt.sim_time)), None);
        rt.rail_view_time = Some(22.);
        assert_eq!(rt.rider_time(RiderFrame::Warmup), Some(22.));
        assert_eq!(rt.rider_time(RiderFrame::Draw(rt.sim_time)), None);
        rt.sim_rx = None;
        assert_eq!(rt.rider_time(RiderFrame::Draw(11.)), Some(22.));
        rt.rail_view_time = None;
        assert_eq!(rt.rider_time(RiderFrame::Draw(11.)), Some(11.));
        rt.lock_capture_feed(None);
        rt.sim_rx = Some(std::sync::mpsc::channel().1);
        assert_eq!(rt.rider_time(RiderFrame::Draw(17.5)), Some(17.5));
    }

    #[test]
    fn capture_feed_requires_the_exact_publication_and_a_settled_world() {
        use std::time::Duration;

        // A remote runtime lets the test drive the real mailbox without a world or GPU.
        let mut rt = make_rt(true, true);
        let paths = eo_data::DataPaths::discover().unwrap();
        let lib = Arc::new(Library::load_with(&paths.repo_root, None, &eo_agents::library::PeopleSource::Off).unwrap());
        let feed = FeedThread::start(Feeder::new(lib.clone(), Ground::Flat, None, SEED_INT).unwrap());
        rt.lib = Some(lib);
        rt.last = Some(Arc::new(Vec::new()));
        assert!(rt.ready() && rt.feed_caught_up());
        assert!(!rt.capture_feed_current());
        rt.feed = Some(feed);
        assert!(!rt.capture_feed_current()); // no publication yet

        rt.feed_posted = rt.feed.as_ref().unwrap().post(Default::default());
        rt.lock_capture_feed(Some(Duration::from_secs(5)));
        assert!(rt.can_take_feed(rt.feed.as_ref().unwrap()));
        assert!(!rt.capture_feed_current()); // built, still untaken
        let (out, seq) = rt.feed.as_ref().unwrap().take_with_walkers().0.unwrap();
        rt.last = Some(out.agents);
        rt.feed_taken = seq;
        assert!(rt.capture_feed_current());
        let feed = rt.feed.take();
        assert!(rt.feed_caught_up() && !rt.capture_feed_current());
        rt.feed = feed;
        let lib = rt.lib.take();
        assert!(!rt.capture_feed_current());
        rt.lib = lib;
        rt.cut_post = Some(0);
        assert!(!rt.capture_feed_current());
        rt.cut_post = None;

        // An unpublished successor cannot borrow the previous result.
        rt.feed_posted += 1;
        rt.lock_capture_feed(Some(Duration::ZERO));
        assert!(!rt.can_take_feed(rt.feed.as_ref().unwrap()));
        assert!(!rt.feed_caught_up() && !rt.capture_feed_current());
        rt.lock_capture_feed(None);
        assert!(rt.can_take_feed(rt.feed.as_ref().unwrap()));
        assert!(!rt.capture_feed_current());
    }

    #[test]
    fn shot_agents_rejects_pending_and_unpublished_traffic() {
        let mut live = make_rt(true, false);
        assert!(live.check_shot_publication().is_err());
        live.feed_posted = 5;
        live.feed_taken = 5;
        assert!(live.check_shot_publication().is_err()); // no taken list
        live.last = Some(Arc::new(Vec::new()));
        live.feed_taken = 4;
        assert!(live.check_shot_publication().is_err());
        live.feed_taken = 5;
        assert!(live.check_shot_publication().is_ok());
        let (_tx, rx) = std::sync::mpsc::channel();
        live.cut_rx = Some((rx, [0.; 3], 12.));
        assert!(live.check_shot_publication().is_err());
        live.cut_rx = None;
        live.cut_post = Some(0);
        assert!(live.check_shot_publication().is_err());
        live.cut_post = None;
        live.reset_traffic = true;
        assert!(live.check_shot_publication().is_err());
    }

    #[test]
    fn shot_agents_preserve_paused_contact_publication_on_return_error_and_unwind() {
        use eo_player::{BuildingSet, CollisionWorld, GroundProvider, WeatherPhysics};
        use eo_player::traffic_contact::{ContactTraffic, TrafficModel, TrafficTarget};
        use glam::DVec3;
        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0. }
        }
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        cw.load_blocking(DVec3::ZERO, eo_player::world::STEP_RADIUS_M);
        let car = GpuAgent { model: 14, pos: [0., 0., 2.], ..Default::default() };
        let id = parked_id(&car);
        let target = TrafficTarget {
            model: TrafficModel::Coupe, speed: 0., parked: true,
            pose: TrafficPose { id, datum: car.pos, yaw: 0., pitch: 0.,
                chassis: TrafficChassis::Class { length: 4.5, width: 2. } },
        };
        ContactTraffic::sync(&mut cw, &mut TrafficBodies::default(), DVec3::ZERO, 0., WeatherPhysics::default(), [target]);
        let mut live = make_rt(true, false);
        live.parked.push(car);
        live.last = Some(Arc::new(vec![car]));
        let feed = live.last.clone().unwrap();
        live.feed_posted = 42;
        live.feed_taken = 42;
        live.sim_time = 12.5;
        live.last_steps = 42;
        live.occupied_stalls.insert(81);
        live.stolen_sim_vehicles.insert(7);
        live.vehicle_slots.push(eo_agents::feed::VehicleSlot { id: 8, index: 0 });
        live.publish_physical_poses(&cw, None);
        let pose = live.physical_traffic[&id];
        live.traffic_models = Some(TrafficModels { catalog: AgentsJs::load().unwrap(),
            chassis: vec![Some(TrafficChassis::Class { length: 4.5, width: 2. })] });
        let chassis = live.traffic_models.as_ref().unwrap().chassis.as_ptr();

        for exit in 0..3 {
            live.hero_on_gpu = true;
            live.reset_gpu_history = false;
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                live.lend_shot_state(Box::new(make_rt(true, false)), |job| {
                    assert_eq!(job.traffic_models.as_ref().unwrap().chassis.as_ptr(), chassis);
                    job.sim_time = 99.;
                    job.physical_traffic.insert(id, ([3.; 3], car.rot, 7.));
                    job.retire_publication(); // actual restart boundary
                    job.occupied_stalls.insert(82);
                    match exit {
                        0 => Ok(()),
                        1 => anyhow::bail!("shot failed"),
                        _ => panic!("shot unwound"),
                    }
                })
            }));
            match exit {
                0 => assert!(matches!(result, Ok(Ok(())))),
                1 => assert!(matches!(result, Ok(Err(_)))),
                _ => assert!(result.is_err()),
            }
            assert_eq!(live.traffic_models.as_ref().unwrap().chassis.as_ptr(), chassis);
            assert!(Arc::ptr_eq(&feed, live.last.as_ref().unwrap()));
            assert_eq!((live.sim_time, live.last_steps), (12.5, 42));
            assert_eq!((live.feed_posted, live.feed_taken), (42, 42));
            live.check_shot_publication().unwrap();
            assert!(live.reset_gpu_history && !live.hero_on_gpu);
            assert!(!live.reset_traffic && !live.reset_walkers && !live.reset_dogs);
            assert_eq!(live.physical_traffic[&parked_id(&live.parked[0])], pose);
            assert_eq!(live.vehicle_slots[0].id, 8);
            assert!(live.stolen_sim_vehicles.contains(&7));
            assert!(live.occupied_stalls.contains(&81) && !live.occupied_stalls.contains(&82));
            // No fixed step between the job and the next paused publication.
            live.physical_traffic.clear();
            live.publish_physical_poses(&cw, None);
            assert_eq!(live.physical_traffic[&id], pose);
        }
    }

    #[test]
    fn replacement_retires_the_draw_and_contact_inputs_before_the_next_post() {
        let mut rt = make_rt(true, false);
        let a = GpuAgent::default();
        rt.last = Some(Arc::new(vec![a, a]));
        rt.last_hero = Some(Arc::default());
        rt.hero_on_gpu = true;
        rt.posed_agents.push(a);
        rt.interp_drawn.push(a);
        rt.walker_slots.push(eo_agents::feed::WalkerSlot {
            id: 3, index: 0, held: None, action: None, feet: a.pos, style: 0, phase: 0., stride_m: 1.,
        });
        rt.vehicle_slots.push(eo_agents::feed::VehicleSlot { id: 7, index: 1 });
        rt.physical_traffic.insert(7, (a.pos, a.rot, a.speed));
        rt.traffic_observations = Some(vec![]);
        rt.stolen_sim_vehicles.insert(7);
        rt.retire_publication();
        assert!(rt.last.is_none() && rt.last_hero.is_none() && !rt.hero_on_gpu);
        assert!(rt.posed_agents.is_empty() && rt.interp_drawn.is_empty());
        assert!(rt.walker_slots.is_empty() && rt.vehicle_slots.is_empty());
        assert!(rt.physical_traffic.is_empty() && rt.traffic_observations.is_none());
        assert!(rt.stolen_sim_vehicles.is_empty());
        assert!(rt.reset_traffic && rt.reset_walkers && rt.reset_dogs && rt.reset_gpu_history);
    }

    #[test]
    fn startup_failed_detects_terminal_loader_and_feed_failures() {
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
    fn car_damage_marks_ride_beside_the_instances_by_car_id() {
        use eo_agents::feed::{DamageMark, MARK_DENT, MARK_SCUFF, VehicleSlot};
        use eo_player::damage::{DamageBook, DamageHit, DamageRecord};
        assert_eq!(std::mem::size_of::<DamageMark>(), 64, "a GPU-friendly stride");
        let hit = DamageHit { point: [0.1, 0.5, 2.4], dir: [0.0, 0.0, -1.0], energy_j: 6645.0, closing_mps: 4.15, other_kg: 1575.0, tick: 61, hits: 1, slide: [0.2, 0.0, 0.0], other: Some(5) };
        let dent = eo_player::crash_marks::Dent {
            time_s: 1.0,
            point: glam::DVec3::new(0.1, 0.5, 2.4),
            inward: glam::DVec3::NEG_Z,
            energy_j: 3322.0,
            width_m: 1.39,
            depth_m: 0.031,
            radius_m: 1.55,
            zone_m: 0.71,
        };
        let mut book = DamageBook::default();
        book.put(17, DamageRecord { mass_kg: 1575.0, hits: vec![hit], dents: vec![dent], rev: 2, touched: 61 });
        let slots = [VehicleSlot { id: 18, index: 0 }, VehicleSlot { id: 17, index: 3 }];
        let mut marks = vec![DamageMark::default(); 5];
        damage_marks(&slots, &book, &mut marks);
        assert_eq!(marks.len(), 2, "the hit and the dent of car 17, nothing for car 18");
        assert_eq!((marks[0].instance, marks[0].kind, marks[0].point, marks[0].energy_j, marks[0].slide), (3, MARK_SCUFF, hit.point, 6645.0, hit.slide));
        assert_eq!((marks[1].instance, marks[1].kind, marks[1].depth_m, marks[1].radius_m, marks[1].zone_m), (3, MARK_DENT, 0.031, 1.55, 0.71));
        assert_eq!(marks[1].dir, [0.0, 0.0, -1.0]);
        damage_marks(&slots, &DamageBook::default(), &mut marks);
        assert!(marks.is_empty(), "no record, no marks");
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
    fn local_coupe_panels_reverse_independently_and_close_at_speed() {
        let mut panels = CoupePanels::default();
        panels.target[0] = true;
        let half = panels.step(false, 0.60).to_le_bytes();
        assert_eq!(half, [128, 0, 0, 0]);
        panels.target = [false, true, true];
        let reversing = panels.step(false, 0.15).to_le_bytes();
        assert!(reversing[0] < half[0] && reversing[0] > 0 && reversing[1] > 0 && reversing[2] > 0);
        assert_eq!(panels.step(false, 1.2).to_le_bytes(), [0, 255, 255, 0]);
        assert_eq!(panels.step(true, 0.5), 0);
        assert_eq!(panels.step(false, 1.), 0);
    }

    #[test]
    fn workshop_instruments_follow_a_driven_vehicle() {
        use eo_agents::library::{CookOptions, local_coupe::{LocalCoupe, workshop::WORKSHOP}};
        use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Mode, Player, StepInput};
        use eo_player::vehicle::VehicleModel;
        use glam::DVec3;

        if !WORKSHOP.from_env() { return; }
        let mut lib = Library::default();
        LocalCoupe::for_play(true).unwrap().with_instruments(true).install(&mut lib, CookOptions {
            vehicle_poses: false, car_materials: true, vehicle_materials: Some(Default::default()), ..Default::default()
        }).unwrap();
        assert!(lib.meta.workshop_id.is_some(), "fell back to the old car");
        assert!(lib.meta.driver_cabins.contains_key(&lib.model("localCoupe").unwrap()));
        let rig = lib.meta.instruments.as_ref().expect("expected an instrumented test vehicle");
        let model = &lib.models[lib.model("localCoupe").unwrap() as usize];
        assert_eq!(model.skeleton as usize * 3, rig.first_row + 27);
        for part in 17..=25 {
            assert!(lib.vertices.iter().any(|v| v.tag >> 16 & 255 == part), "missing live part {part}");
        }
        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
        }
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 90.);
        let mut player = Player::new(DVec3::new(2.,0.,0.), 0.);
        player.spawn_config.model = VehicleModel::LocalCoupe;
        let i = player.spawn_vehicle(&mut world, 0., 0., 0.);
        let mut visual = PlayerVisual::default();
        assert_eq!(fit_player_vehicles_with_lib(&lib, &mut visual, &mut player, &mut world), 1);
        for _ in 0..75 { player.fixed_step(&mut world, &Default::default()); }
        player.mode = Mode::Driving(i);
        let first = workshop_pose(rig, &player.vehicles[i], &world);
        let original = player.vehicles[i].instruments;
        for tick in 0..140 {
            player.fixed_step(&mut world, &StepInput {
                throttle: 0.7, steer: if tick >= 115 {0.23} else {0.}, analog_steer: true, ..Default::default()
            });
        }
        let v = &player.vehicles[i];
        let speed = v.forward_speed(&world);
        let d = v.instruments;
        let wheels = v.controller.wheels();
        eprintln!("{}: {speed} m/s, {d:?}, wheel (spin, steer) {:?}",
            lib.meta.workshop_id.as_ref().unwrap(), wheels.iter().map(|w|(w.rotation,w.steering)).collect::<Vec<_>>());
        assert!(speed > 1. && d.rpm > 780. && d.coolant_c > original.coolant_c && d.fuel_l < original.fuel_l);
        assert!(wheels[0].steering > wheels[1].steering && wheels[1].steering > 0.);
        assert!(wheels[2..].iter().all(|w| w.steering == 0.));
        let pose = workshop_pose(rig, v, &world);
        for j in 0..9 {
            assert_ne!(first.rows[3*j..3*j+3], pose.rows[3*j..3*j+3], "joint {j} stayed still");
        }
        for (j, wheel) in wheels.iter().enumerate() {
            let [x,y,z,_]=model.wheel[j];
            let center=glam::Vec4::new(x,y,z,1.);
            for a in 0..3 {
                let row=glam::Vec4::from_array(pose.rows[15+3*j+a]);
                assert!((row.dot(center)-center[a]).abs()<1e-5);
            }
            assert_eq!(wheel.radius, model.wheel_radius);
        }
        player.mode = Mode::OnFoot;
        player.fixed_step(&mut world,&Default::default());
        assert_eq!(player.vehicles[i].instruments.rpm,0.);
    }

    #[test]
    fn local_coupe_entry_and_exit_follow_the_drawn_wheels_and_driver_door() {
        use eo_agents::library::{CookOptions, local_coupe::{LocalCoupe, SET}};
        use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Mode, Player};
        use eo_player::vehicle::VehicleModel;
        use glam::DVec3;

        if !SET.root().is_some_and(|dir| dir.exists()) {
            eprintln!("private coupe absent, skipping entry check");
            return;
        }
        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
        }
        let mut lib = Library::default();
        LocalCoupe::load().unwrap().install(&mut lib, CookOptions {
            vehicle_poses: true, car_materials: true, ..Default::default()
        }).unwrap();
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, 60.0);
        let mut player = Player::new(DVec3::new(1.55, 0.0, 0.14), 0.0);
        player.spawn_config.model = VehicleModel::LocalCoupe;
        let i = player.spawn_vehicle(&mut world, 0., 0., 0.);
        let mut visual = PlayerVisual::default();
        assert_eq!(fit_player_vehicles_with_lib(&lib, &mut visual, &mut player, &mut world), 1);
        let model = &lib.models[lib.model("localCoupe").unwrap() as usize];
        let spec = &player.vehicles[i].spec;
        assert!((spec.wheel_radius - f64::from(model.wheel_radius)).abs() < 0.0001);
        for (pivot, (x, z)) in model.wheel.iter().zip([
            (spec.track_front / 2., spec.front_axle_z), (-spec.track_front / 2., spec.front_axle_z),
            (spec.track_rear / 2., spec.rear_axle_z), (-spec.track_rear / 2., spec.rear_axle_z),
        ]) {
            assert!((f64::from(pivot[0]) - x).abs() < 0.0001 && (f64::from(pivot[2]) - z).abs() < 0.0001);
        }
        for _ in 0..75 { player.fixed_step(&mut world, &Default::default()); }
        let mut out = Vec::new();
        for panel in [0, 2] {
            assert!(visual.toggle_coupe_panel(&player, &world, panel).is_some());
        }
        for goal in [Mode::Driving(i), Mode::OnFoot] {
            let transfer = crate::boarding::Transfer::start(&player, &world, &lib, None).unwrap();
            let mut open = 0.0_f32;
            while !transfer.expired(&player) {
                if let Some((index, angle)) = transfer.frame(&player, &world).unwrap().door {
                    assert_eq!(index, i);
                    open = open.max(angle);
                }
                player.fixed_step(&mut world, &crate::boarding::hold());
            }
            assert!(open > 0.9);
            transfer.finish(&mut player, &mut world);
            assert_eq!(player.mode, goal);
            out.clear();
            visual.instances_with_door(&lib, &player, &world, false, 1.5, &mut out, Some((i, 0.75)));
            let c = out.iter().find(|c| c.model == lib.model("localCoupe").unwrap()).unwrap();
            assert_eq!(c.clip_phase, 0.75);
            assert_eq!(c.clip.to_le_bytes(), [255, if goal == Mode::OnFoot {255} else {0}, 255, 0]);
            assert!(visual.toggle_coupe_panel(&player, &world, 1).is_some());
        }
        world.physics.bodies[player.vehicles[i].body].set_linvel([0., 0., 2.].into(), true);
        assert!(visual.toggle_coupe_panel(&player, &world, 0).unwrap().contains("Stop"));
        out.clear();
        visual.instances(&lib, &player, &world, false, 0.6, &mut out);
        assert_eq!(out.last().unwrap().clip, 0);
    }

    #[test]
    fn emerald_luxe_spawn_fits_and_draws_the_studio_car() {
        check_studio_spawn("emerald-luxe", "sedanLuxe", "#105540");
    }

    #[test]
    fn metro_sport_spawn_fits_and_draws_the_studio_car() {
        check_studio_spawn("metro-sport", "compactHatchSport", "#ef580b");
    }

    fn check_studio_spawn(selector: &str, body: &str, paint: &str) {
        use eo_agents::library::{CookOptions, PeopleSource};
        use eo_player::{BuildingSet, CollisionWorld, GroundProvider, Player};
        use eo_player::vehicle::VehicleModel;
        use glam::DVec3;

        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
        }

        let paths = eo_data::DataPaths::discover().unwrap();
        let opts = CookOptions { fleet_v4: true, studio_cars: true, ..Default::default() };
        let lib = Library::load_opts(&paths.repo_root, None, &PeopleSource::Off, opts).unwrap();
        let id = lib.model(body).unwrap();
        let geom = lib.vehicle_chassis_geometry(id, eo_data::groundscale::vehicles() as f32).unwrap();
        let mut world = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
        world.load_blocking(DVec3::ZERO, eo_player::world::STEP_RADIUS_M);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        player.spawn_config.model = VehicleModel::parse(selector).unwrap();
        let i = player.spawn_vehicle(&mut world, 0.0, 6.0, 0.0);
        let mut visual = PlayerVisual::default();
        assert_eq!(fit_player_vehicles_with_lib(&lib, &mut visual, &mut player, &mut world), 1);
        let spec = &player.vehicles[i].spec;
        assert!((spec.length - f64::from(geom.max_xyz_m[2] - geom.min_xyz_m[2])).abs() < 1e-4);
        assert!((spec.width - f64::from(geom.max_xyz_m[0] - geom.min_xyz_m[0])).abs() < 1e-4);
        let mut out = Vec::new();
        visual.instances_with_door(&lib, &player, &world, false, 0.0, &mut out, Some((i, 0.75)));
        let car = out.iter().find(|instance| instance.model == id).unwrap();
        assert_eq!(car.color, eo_agents::hex_packed(paint));
        assert_eq!(car.clip_phase, 0.75);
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
        let _world = crate::play::world_lock();
        let paths = eo_data::DataPaths::discover().unwrap();
        let people = eo_agents::library::PeopleSource::MetaHuman;
        let Some(crowd) = eo_data::external::METAHUMAN_CROWD.root().filter(|p| p.join("cast.json").is_file()) else {
            eprintln!("optional MetaHuman residents not installed");
            return;
        };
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
        let life = LifeContext { parked_start: None, walk_map: None, npc, places: Some(places), paths: Some(paths.clone()), beaver_door: None, supermarket_floor: None, hour: 12.0, rain_intensity: 0.0, dog_spots: None, dog_ground: None };
        // the play look's crowd (`--crowd`: groups, window stops, staggered lines, the evening's
        // footfall) and traffic by street class, set here without the process-wide statics.
        let mut cfg = region_config(1, Some(12.0), Some(12.0), npc);
        let density = cfg.crowd.expect("the crowd by place and hour");
        cfg.crowd = Some(eo_sim::consts::CrowdDensity { evening: true, ..density });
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
            ..Default::default() // (`--npc-hero` off)
        };
        let mut lib = Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &people, cook).unwrap()
            .with_local_crowd(&crowd, PortraitHair::Source, false, None).unwrap();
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
    /// steps the simulation's records and the feed's instances are hashed. The
    /// simulation's expected fingerprints are those of main `7dcb22fa`, run on its
    /// own. Keep the original full cast as a control and feed the same frames
    /// to the playable cast that reserves the player's body.
    /// The traffic corrections are off here too, as with `--no-osm-way-tags`,
    /// `--no-traffic-lane-openings` and `--no-traffic-recycle-spread`: they are
    /// passed to the loaders and the region rather than set process-wide, so the
    /// other tests in this binary keep the defaults.
    #[test]
    fn the_play_looks_population_runs_and_draws_as_on_main_with_the_switches_off() {
        use std::hash::{Hash, Hasher};
        let _world = crate::play::world_lock();
        let paths = eo_data::DataPaths::discover().unwrap();
        let people = eo_agents::library::PeopleSource::MetaHuman;
        let Some(crowd) = eo_data::external::METAHUMAN_CROWD.root().filter(|p| p.join("cast.json").is_file()) else {
            eprintln!("optional MetaHuman residents not installed");
            return;
        };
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
        let lib = Arc::new(Library::load_opts(&paths.repo_root, Some(&eo_assets::default_cache_dir()), &people, cook).unwrap()
            .with_local_crowd(&crowd, PortraitHair::Source, false, None).unwrap());
        let player = lib.meta.player_model;
        let cast = lib.meta.metahuman_crowd.as_ref().unwrap();
        let pool = cast.first_pool..cast.first_pool + cast.models.len();
        assert_eq!(cast.models.len(), 8);
        assert!(cast.models.contains(&player));
        let residents: Vec<_> = pool.clone().filter(|&i| lib.meta.people_models[i] != player).collect();
        assert_eq!(residents.len(), 7);
        assert_eq!(lib.meta.resident_slots.as_ref(), Some(&residents));
        let mut full = (*lib).clone();
        full.meta.resident_slots = Some(pool.collect());
        let plazas = Arc::new(eo_agents::feed::Plazas::new(prings.into_iter().map(|(_, r)| r).collect()));
        let make_feeder = |library| {
            let mut feeder = Feeder::new(library, Ground::Street(sw.clone()), None, SEED_INT).unwrap();
            feeder.separate = true;
            feeder.plazas = Some(plazas.clone());
            feeder
        };
        let mut feeder = make_feeder(Arc::new(full));
        let mut playable = make_feeder(lib);
        let mut included_player = false;
        let mut reserved = vec![];
        let mut drawn = vec![];
        let mut got = vec![];
        for s in 1..=900 {
            w.step();
            let mut frame = eo_sim::world::Frame::default();
            frame.time = w.time;
            frame.regions = w.regions.iter().map(|r| r.out.clone()).collect();
            let mut out = vec![];
            feeder.build(&frame, &mut out);
            drawn.clear();
            playable.build(&frame, &mut drawn);
            assert_eq!(drawn.len(), out.len(), "population changed at step {s}");
            included_player |= out.iter().any(|a| a.model == player);
            assert!(drawn.iter().all(|a| a.model != player), "player appeared in the crowd at step {s}");
            if s % 150 == 0 {
                let mut hs = std::collections::hash_map::DefaultHasher::new();
                for r in &frame.regions {
                    for a in r.vehicles.iter().chain(&r.walkers) {
                        a.pos.map(f32::to_bits).hash(&mut hs);
                        (a.heading.to_bits(), a.speed.to_bits(), a.anim.to_bits(), a.kind, a.flags, a.id).hash(&mut hs);
                    }
                }
                let fingerprint = |agents: &[GpuAgent]| {
                    let mut hf = std::collections::hash_map::DefaultHasher::new();
                    for a in agents {
                        a.pos.map(f32::to_bits).hash(&mut hf);
                        a.rot.map(f32::to_bits).hash(&mut hf);
                        (a.model, a.color, a.flags, a.anim.to_bits(), a.steer.to_bits(), a.speed.to_bits(), a.scale.to_bits(), a.clip_phase.to_bits(), a.clip).hash(&mut hf);
                    }
                    hf.finish()
                };
                let original = fingerprint(&out);
                let playing = fingerprint(&drawn);
                eprintln!("FP play-look step {s}: sim {:#018x}, full {original:#018x}, reserved {playing:#018x} ({} instances)", hs.finish(), out.len());
                got.push((s, hs.finish(), original));
                reserved.push((s, playing));
            }
        }
        let want: [(usize, u64, u64); 6] = [
            (150, 0x44f7bf2913b3ae57, 0x448d7e0ca0f33ab3),
            (300, 0x07b508439fef081b, 0x06c4661c34d3fb9a),
            (450, 0xdeb901433b7b2474, 0x3c6c580329f2910c),
            (600, 0xdf595afa4c8b2486, 0x5b2dcfdb4f580c55),
            (750, 0xde647215a5e490bd, 0x2fa427c2d8a3381e),
            (900, 0x8613b4e94075ecce, 0xdf9768db169bd5fd),
        ];
        assert_eq!(got, want, "with the switches off the play look's population runs and draws as on main");
        assert!(included_player, "the control must exercise reuse of the player's model");
        // Reproduced independently by removing just the player from the original cast.
        assert_eq!(reserved, [
            (150, 0x4bea1430964956e7),
            (300, 0x5ae45188570038cb),
            (450, 0xbf5a2a7f61bda549),
            (600, 0xea88140d2dd1894b),
            (750, 0x051a745d09c4153f),
            (900, 0xbd099404e7d59a72),
        ]);
    }

    #[test]
    fn onfoot_animation_trial_normalizes_gait_and_restores_local_pose_without_identity_or_car_changes() {
        let appearance = eo_agents::library::LiveMeshSpans::default();
        let mut a = PlayerVisual::default();
        let mut b = PlayerVisual::default();
        a.appearance = appearance.clone();
        b.appearance = appearance.clone();
        a.time = 120.125;
        b.time = 10.75;
        a.phase = 0.61;
        b.phase = 0.27;
        a.loco.shown_speed = 0.33;
        a.loco.phase = 0.9;
        b.loco.shown_speed = 0.12;
        b.loco.phase = 0.6;
        a.hero_loco_active = true;
        a.hero_rows = vec![[1., 2., 3., 4.]];
        a.spins = vec![0.2, 0.5];
        a.steers = vec![Some(0.17)];
        let anchor_a = a.arm_on_foot_animation_trial().unwrap();
        let anchor_b = b.arm_on_foot_animation_trial().unwrap();
        assert_eq!(a.time, b.time);
        assert_eq!(a.phase, b.phase);
        assert_eq!(a.loco.shown_speed, 0.0);
        assert_eq!(b.loco.phase, 0.0);
        assert!(!a.hero_loco_active && a.hero_rows.is_empty());
        assert!(a.appearance.same_source(&appearance));
        // Exercise the actual shared gait function at the agreed controller
        // speeds; neither prior pose's phase may leak into the walk trial.
        for speed in [0.0, 0.35, 0.75, 1.3, 1.2, 0.9, 0.0] {
            let dt = eo_player::tuning::FIXED_STEP_S;
            a.phase = eo_agents::gait::advance_phase(a.phase, speed, dt, 1.75);
            b.phase = eo_agents::gait::advance_phase(b.phase, speed, dt, 1.75);
            assert_eq!(a.phase, b.phase);
        }
        assert!(a.phase > 0.0);
        // Changes to unrelated live vehicle visuals during the trial stay.
        a.spins[0] = 0.8;
        assert!(a.restore_on_foot_animation_trial(anchor_a));
        assert_eq!(a.time, 120.125);
        assert_eq!(a.phase, 0.61);
        assert_eq!(a.loco.shown_speed, 0.33);
        assert_eq!(a.loco.phase, 0.9);
        assert!(a.hero_loco_active);
        assert_eq!(a.hero_rows, [[1., 2., 3., 4.]]);
        assert!(a.appearance.same_source(&appearance));
        assert_eq!(a.spins, [0.8, 0.5]);
        assert_eq!(a.steers, [Some(0.17)]);
        let changed = eo_agents::library::LiveMeshSpans::default();
        b.appearance = changed.clone();
        assert!(!b.can_restore_on_foot_animation_trial(&anchor_b));
        assert!(!b.restore_on_foot_animation_trial(anchor_b));
        assert!(b.appearance.same_source(&changed));
        assert_ne!(b.phase, 0.27);
    }

    #[test]
    fn onfoot_animation_trial_rejects_held_avatar_pose() {
        let mut visual = PlayerVisual::default();
        visual.phase = 0.8;
        visual.set_emote(eo_net::presence::Emote::LieBack);
        assert!(visual.arm_on_foot_animation_trial().is_none());
        assert_eq!(visual.phase, 0.8);
        assert_eq!(visual.emote, eo_net::presence::Emote::LieBack);
        visual.clear_emote();
        visual.lounge_blend = 0.1;
        assert!(visual.arm_on_foot_animation_trial().is_none());
        visual.lounge_blend = 0.0;
        visual.bench_pose = crate::subway_life::PlayerBenchPose::Seated;
        assert!(visual.arm_on_foot_animation_trial().is_none());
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

    #[test]
    fn walker_zone_lookup_preserves_overlapping_pushes_and_ignores_distant_points() {
        let zones = [
            SubwayOpeningZone::from_ring(vec![[2.2, 0.75], [5., 0.75], [5., 2.75], [2.2, 2.75]]).unwrap(),
            SubwayOpeningZone::from_ring(vec![[0., 0.], [2., 0.], [2., 2.], [0., 2.]]).unwrap(),
        ];
        let blocked = |_: f64, _: f64| false;
        let margin = CORRIDOR_OBSTACLE_PRE_MARGIN_M;
        let far = deflect_xz_around_zones(&zones, 400., 10., margin, &blocked, || panic!("unnecessary surface query"));
        assert_eq!(far, None);
        let other_level = deflect_xz_around_zones(&zones, 1.6, 0.79, margin, &blocked, || false);
        assert_eq!(other_level, None);
        // A push out of zone 1 reaches zone 0, which did not cover the original point.
        let first = zones[1].deflect_point(1.6, 0.79, margin, &blocked).unwrap();
        let second = zones[0].deflect_point(first[0], first[1], margin, &blocked).unwrap();
        assert_eq!(deflect_xz_around_zones(&zones, 1.6, 0.79, margin, &blocked, || true), Some(second));
    }

    #[test]
    fn walker_zone_lookup_respects_interiors_and_region_origins() {
        use eo_sim::output::{AgentBuffer, AgentInstance, KIND_WALKER_BASE, NpcRichState, level_flags};
        let zone = SubwayOpeningZone::from_ring(vec![[10., 12.], [14., 12.], [14., 16.], [10., 16.]]).unwrap();
        let walker = AgentInstance { id: 1, kind: KIND_WALKER_BASE, pos: [0.5, 0.0, 1.0], ..Default::default() };
        let inside = AgentInstance { id: 2, ..walker };
        let elevated = AgentInstance { id: 3, flags: level_flags(1), ..walker };
        let mut frame = eo_sim::world::Frame {
            regions: vec![AgentBuffer {
                origin: [10., 12.],
                walkers: vec![walker, inside, elevated],
                npc_rich: vec![NpcRichState { walker_id: inside.id, interior_y: 3.0, ..Default::default() }],
                ..Default::default()
            }],
            ..Default::default()
        };
        deflect_frame_with_zones(&mut frame, &[zone], SUBWAY_WELL_PRE_MARGIN_M, &Ground::Flat);
        let walkers = &frame.regions[0].walkers;
        assert!(walkers[0].pos[0] < 0.);
        assert_eq!(walkers[1], inside);
        assert_eq!(walkers[2], elevated);
    }

    #[test]
    fn daily_walk_connected_visitors_share_the_snapshot_without_duplicating_street_people() {
        use eo_sim::activities::{Pose, Site};
        let map = Arc::new(eo_sim::navigation::WalkMap::default());
        let mut site = Site::new("pier");
        let a = site.point([0., 0., 0.]);
        let b = site.point([5., 0., 0.]);
        site.start(a);
        site.path(a, b, 1.);
        site.action(b, Pose::Photo, 0., 4., [0., 24.]);
        map.activities.publish("pier", vec![site]);
        let mut visits = RemoteVisits::new(&eo_data::DataPaths::discover().unwrap(), map).unwrap();
        let mut draw = |time| {
            let mut f = eo_sim::world::Frame { time, ..Default::default() };
            let mut buf = eo_sim::output::AgentBuffer::default();
            buf.walkers.push(eo_sim::output::AgentInstance { id: 17, ..Default::default() });
            f.regions.push(buf);
            visits.append(&mut f, [0., 0.], 13.);
            let rows = &f.regions[0].walkers;
            assert_eq!(rows.len(), 2);
            assert_eq!(rows[0].id, 17);
            (rows[1].id, rows[1].pos)
        };
        let first = draw(1.);
        assert_eq!(draw(1.), first);
        let next = draw(1.1);
        assert_eq!(first.0, next.0);
        assert!(next.1[0] > first.1[0] && next.1[0] - first.1[0] < 0.15);
    }

    #[test]
    fn daily_walk_wave_reaches_only_visible_people_on_the_players_floor() {
        use eo_agents::feed::WalkerSlot;
        let spot=|id,feet| WalkerSlot {id,feet,index:0,held:None,action:None,style:0,phase:0.,stride_m:1.};
        let mut map=eo_sim::navigation::WalkMap::default();
        let people=[spot(1,[0.,-4.,1.]),spot(2,[0.,0.,-2.]),spot(3,[0.,0.,3.]),spot(4,[3.,0.,3.])];
        let choose=|map: &eo_sim::navigation::WalkMap| greeting_target(&people,glam::DVec3::ZERO,0.,map);
        assert_eq!(choose(&map),Some(3));
        map.add_barrier(&[[-1.,1.6],[0.5,1.6],[0.5,2.],[-1.,2.]],0.1);
        assert_eq!(choose(&map),Some(4));
        map.blocked=Some(Arc::new(|p|p[0]>1.));
        assert_eq!(choose(&map),None);
    }

    #[test]
    fn daily_walk_routes_the_full_length_of_each_real_station_opening() {
        let built = eo_landmarks::subway_deck::build(eo_landmarks::subway::station("Embarcadero").unwrap(),
            eo_landmarks::subway::dimensions().unwrap(), &|_,_| 2.5).unwrap();
        let mut map = eo_sim::navigation::WalkMap::default();
        let rings = eo_landmarks::subway_deck::all_opening_rings().unwrap();
        let zones: Vec<_> = rings.into_iter().map(|ring| {
            map.add_barrier(&ring, SUBWAY_WELL_PRE_MARGIN_M);
            SubwayOpeningZone::from_ring(ring).unwrap()
        }).collect();
        assert_eq!(zones.len(), 7);
        assert_eq!(built.wells.len(), 6);
        for well in &built.wells {
            // Two entrances can face each other. Start and finish on clear pavement.
            let pavement = |s: f64, dir: f64| (4..=40).map(|i| well.xz(s + dir * f64::from(i), 0.))
                .find(|&p| map.clear(p,p)).unwrap();
            let a = pavement(0., -1.);
            let b = pavement(well.open, 1.);
            let path = map.route(&[a,well.xz(well.arc_s(),0.),b]).unwrap();
            assert!(path.len()>2);
            assert_eq!(path[0],a);
            assert_eq!(*path.last().unwrap(),b);
            for span in path.windows(2) {
                for i in 0..=100 {
                    let t = i as f64 / 100.;
                    let p = [0,1].map(|j|span[0][j]*(1.-t)+span[1][j]*t);
                    assert!(zones.iter().all(|zone| !zone.contains_with_margin(p[0], p[1], SUBWAY_WELL_CLEARANCE_M)));
                }
            }
        }
    }

    #[test]
    fn exterior_street_walkers_deflect_clear_of_all_embarcadero_stairwells() {
        use eo_sim::output::{AgentBuffer, AgentInstance, KIND_WALKER_BASE};

        let rings = eo_landmarks::subway_deck::all_opening_rings().expect("Embarcadero opening rings");
        assert_eq!(rings.len(), 7, "Embarcadero has 6 street stairwell openings + 1 Market Street elevator shaft");
        let zones: Vec<SubwayOpeningZone> = rings.iter().cloned().filter_map(SubwayOpeningZone::from_ring).collect();
        assert_eq!(zones.len(), 7);

        let station = eo_landmarks::subway::station("Embarcadero").expect("Embarcadero");
        let dims = eo_landmarks::subway::dimensions().expect("dims");
        let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 2.5).expect("Embarcadero build");

        // 1. Place exterior walkers directly inside every stairwell pit, along the curved far end,
        // right on the railings, and inside the +0.55 m / +0.65 m clearance band, plus clear sidewalk walkers.
        let mut walkers = Vec::new();
        let mut clear_ids = Vec::new();
        let mut next_id = 1u32;
        for w in &built.wells {
            // Points inside the pit & within railing clearance
            for &s in &[-0.35, 0.0, 0.5, 2.5, w.arc_s(), w.open - 0.1, w.open + 0.45] {
                for &x in &[-(w.half + 0.60), -(w.half + 0.25), -0.8, 0.0, 0.8, w.half + 0.25, w.half + 0.60] {
                    let p = w.xz(s, x);
                    walkers.push(AgentInstance { id: next_id, kind: KIND_WALKER_BASE, pos: [p[0] as f32, 0.0, p[1] as f32], ..Default::default() });
                    next_id += 1;
                }
            }
            // Clear sidewalk walkers well outside the stairwell (> 2 m clear) must stay untouched
            let clear = w.xz(2.0, w.half + 3.0);
            clear_ids.push((next_id, clear));
            walkers.push(AgentInstance { id: next_id, kind: KIND_WALKER_BASE, pos: [clear[0] as f32, 0.0, clear[1] as f32], ..Default::default() });
            next_id += 1;
        }
        let mut frame = eo_sim::world::Frame {
            regions: vec![AgentBuffer { origin: [0.0, 0.0], walkers, ..Default::default() }],
            ..Default::default()
        };
        deflect_frame_with_zones(&mut frame, &zones, SUBWAY_WELL_PRE_MARGIN_M, &Ground::Flat);

        // Zero deflected exterior walkers may remain inside ANY stairwell opening ring + 0.65 m margin!
        let mut inside_after_pre = 0usize;
        for w in &frame.regions[0].walkers {
            let (wx, wz) = (f64::from(w.pos[0]), f64::from(w.pos[2]));
            if zones.iter().any(|z| z.contains_with_margin(wx, wz, SUBWAY_WELL_CLEARANCE_M)) {
                inside_after_pre += 1;
            }
        }
        assert_eq!(inside_after_pre, 0, "pre-feed deflection left {inside_after_pre} exterior walkers inside stairwell + {SUBWAY_WELL_CLEARANCE_M} m clearance");

        // Clear sidewalk walkers away from stairwells must not drift at all.
        for &(id, orig) in &clear_ids {
            let w = frame.regions[0].walkers.iter().find(|w| w.id == id).expect("clear walker present");
            let drift = (f64::from(w.pos[0]) - orig[0]).hypot(f64::from(w.pos[2]) - orig[1]);
            assert!(drift < 1e-4, "clear sidewalk walker {id} drifted by {drift:.4} m");
        }

        // 2. Post-feed clamp: catches walkers pushed back into the stairwell by crowd separation,
        // keeps HeroFrameOutput & WalkerSlot in sync, leaves AGENT_PLAYER untouched, and never touches
        // SubwayLife's extra_people commuters (which are appended separately after base).
        let paths = eo_data::DataPaths::discover().expect("city data");
        let mut lib = Library::load_with(&paths.repo_root, None, &eo_agents::library::PeopleSource::Off).expect("lib");
        let person_model = lib.models.iter().position(|m| m.class == eo_agents::CLASS_PERSON).unwrap_or_else(|| {
            lib.models.push(eo_agents::GpuModel { class: eo_agents::CLASS_PERSON, ..Default::default() });
            lib.models.len() - 1
        }) as u32;

        {
            let pit_pt = built.wells[0].xz(3.0, 0.0);
            let mut agents = Arc::new(vec![
                // Exterior fed walker pushed into the stairwell pit
                GpuAgent { pos: [pit_pt[0] as f32, 2.5, pit_pt[1] as f32], model: person_model, ..Default::default() },
                // Unified player avatar descending the stairs (AGENT_PLAYER) — MUST NOT be deflected!
                GpuAgent { pos: [pit_pt[0] as f32, 1.0, pit_pt[1] as f32], model: person_model, flags: eo_agents::AGENT_PLAYER, ..Default::default() },
            ]);
            let mut slots = vec![eo_agents::feed::WalkerSlot {
                id: 7,
                held: None,
                action: None,
                index: 0,
                feet: [pit_pt[0] as f32, 2.5, pit_pt[1] as f32],
                style: 0,
                phase: 0.0,
                stride_m: 1.4,
            }];
            let mut hero = Some(Arc::new(eo_agents::HeroFrameOutput {
                instances: vec![eo_agents::HeroInstanceData {
                    pos_scale: [pit_pt[0] as f32, 2.5, pit_pt[1] as f32, 1.0],
                    mesh_slice: [0, 0, 0, 0],
                    ..Default::default()
                }],
                ..Default::default()
            }));
            clamp_fed_output_with_zones(&mut agents, &mut slots, &mut hero, Some(&lib), &Ground::Flat, &zones, SUBWAY_WELL_CLEARANCE_M);

            let ext = agents[0];
            assert!(
                !zones.iter().any(|z| z.contains_with_margin(f64::from(ext.pos[0]), f64::from(ext.pos[2]), 0.55)),
                "post-feed clamped exterior walker still inside stairwell + 0.55 m margin: {:?}",
                ext.pos
            );
            assert_eq!(slots[0].feet, ext.pos, "WalkerSlot must stay synced with clamped exterior walker");
            let hi = &hero.as_ref().unwrap().instances[0];
            assert_eq!([hi.pos_scale[0], hi.pos_scale[1], hi.pos_scale[2]], ext.pos, "HeroInstanceData must stay synced");

            // Player inside stairwell stays completely untouched!
            assert_eq!(agents[1].pos, [pit_pt[0] as f32, 1.0, pit_pt[1] as f32], "AGENT_PLAYER inside stairwell must not be deflected");

            // Crowd the landing from each side. The well blocks some escapes,
            // but the free side must allow a second, outward correction.
            let mut separated = false;
            for k in 0..8 {
                let (sin, cos) = (k as f32 * std::f32::consts::FRAC_PI_4).sin_cos();
                let mut pair = Arc::new(vec![
                    GpuAgent { pos: [pit_pt[0] as f32, 2.5, pit_pt[1] as f32], ..ext },
                    GpuAgent { pos: [ext.pos[0] + 0.15 * cos, ext.pos[1], ext.pos[2] + 0.15 * sin], ..ext },
                ]);
                clamp_fed_output_with_zones(&mut pair, &mut slots, &mut hero, Some(&lib), &Ground::Flat, &zones, SUBWAY_WELL_CLEARANCE_M);
                separated |= pair[0].pos != ext.pos;
                assert_eq!(slots[0].feet, pair[0].pos);
                assert_eq!(hero.as_ref().unwrap().instances[0].pos_scale[..3], pair[0].pos);
            }
            assert!(separated, "exercise neighbour separation after deflection");
        }

        // 3. Verify SubwayLife commuters descending the street stairwells exist inside stairwell openings
        // and are strictly unaffected because extra_people are appended after exterior feed clamping.
        let roster = crate::subway_life::build_embarcadero_roster(&|_, _| 2.5).expect("Embarcadero roster");
        let stair_commuters_in_well = (0..120)
            .map(|tick| tick as f64 * 0.5)
            .flat_map(|t| roster.sample_all(t))
            .filter(|s| zones.iter().any(|z| z.contains_with_margin(s.pos.x, s.pos.z, 0.0)))
            .count();
        assert!(stair_commuters_in_well > 0, "SubwayLife must keep intentional stairwell commuters untouched");
    }

    /// Universal NPC soft contact anchors attach cleanly to every `CLASS_PERSON` model
    /// referenced by Embarcadero `SubwayLife` `extra_people` (standing, walking, bench-sitting,
    /// wall-leaning, station agents) and Golden Gate Bridge east-walk corridor walkers.
    #[test]
    fn subway_extra_people_and_corridor_walkers_resolve_contact_anchors() {
        use eo_agents::{AgentVertex, CLASS_PERSON, GpuMesh, GpuModel, NO_MESH};
        use eo_sim::output::{CorridorInstance, KIND_WALKER_BASE};

        let mut lib = Library::default();
        lib.meta.clip_frames = [2, 2, 2, 2];
        lib.meta.clip_base = [0, 2, 4, 6];
        let joints: &[(u8, [f32; 3])] = &[
            (49, [-0.10, 0.04, -0.06]), (49, [-0.10, 0.04, 0.10]),
            (53, [0.10, 0.04, -0.06]),  (53, [0.10, 0.04, 0.10]),
            (48, [-0.10, 0.35, 0.0]),   (52, [0.10, 0.35, 0.0]),
            (47, [-0.10, 0.72, 0.0]),   (51, [0.10, 0.72, 0.0]),
            (0,  [0.0, 0.96, 0.0]),
        ];
        for (i, &(j, pos)) in joints.iter().enumerate() {
            lib.vertices.push(AgentVertex { pos, joints: [j, 0, 0, 0], weights: [255, 0, 0, 0], ..Default::default() });
            lib.indices.push(i as u32);
        }
        lib.meshes.push(GpuMesh { first_index: 0, index_count: joints.len() as u32, base_vertex: 0, ..Default::default() });
        lib.models.push(GpuModel { class: CLASS_PERSON, meshes: [0, 0, NO_MESH, NO_MESH], radius: 0.9, ..Default::default() });
        lib.meta.people_models.push(0);
        lib.meta.player_model = u32::MAX;
        lib.meta.family_heights.push(1.72);
        eo_agents::people::add_contact_anchors(&mut lib);

        // 1. Embarcadero SubwayLife extra_people commuters & station agents.
        let roster = crate::subway_life::build_embarcadero_roster(&|_, _| 2.5).expect("Embarcadero roster");
        let mut extra = Vec::new();
        roster.emit_agents(&lib, 12.5, &mut extra);
        let extra_people_n = extra.iter().filter(|a| lib.models.get(a.model as usize).is_some_and(|m| m.class == CLASS_PERSON)).count();
        assert!(extra_people_n >= 20, "expected Embarcadero commuters + station agents, got {extra_people_n}");
        for a in &extra {
            let m = lib.models[a.model as usize];
            if m.class == CLASS_PERSON {
                assert_eq!(m.pad[1] as usize, eo_agents::people::CONTACT_JOINTS.len(), "SubwayLife commuter missing contact anchors");
                assert!((m.pad[0] as usize + m.pad[1] as usize) <= lib.bones.len());
            }
        }

        // 2. Golden Gate Bridge corridor walkers fed through Feeder.
        let lib_arc = Arc::new(lib);
        let mut feeder = Feeder::new(lib_arc.clone(), Ground::Flat, None, 42).expect("feeder");
        let frame = eo_sim::world::Frame {
            corridor: vec![
                CorridorInstance { id: 1, kind: KIND_WALKER_BASE, pos: [-1400.0, 68.5, -6200.0], heading: 0.0, speed: 1.3, ..Default::default() },
                CorridorInstance { id: 2, kind: KIND_WALKER_BASE, pos: [-1400.0, 71.2, -6100.0], heading: 3.14, speed: 1.2, ..Default::default() },
            ],
            ..Default::default()
        };
        let mut fed = Vec::new();
        feeder.build(&frame, &mut fed);
        assert_eq!(fed.len(), 2, "both bridge corridor walkers emitted");
        for a in &fed {
            let m = lib_arc.models[a.model as usize];
            assert_eq!(m.class, CLASS_PERSON);
            assert_eq!(m.pad[1] as usize, eo_agents::people::CONTACT_JOINTS.len(), "corridor walker missing contact anchors");
            assert!((m.pad[0] as usize + m.pad[1] as usize) <= lib_arc.bones.len());
        }
    }

    #[test]
    fn streetscape_2x2_tile_merge_from_preserves_traffic_laws_and_cross_tile_arcs() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let mut o = eo_street::StreetOptions::load().unwrap();
        o.streetscape = true;
        let lift = o.open_ground_lift;
        let rings: Vec<Vec<[f64; 2]>> = city
            .buildings
            .iter()
            .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            .collect();
        let sw = eo_street::StreetWorld::build(
            o,
            eo_street::StreetCity::load().unwrap(),
            eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        );
        sw.prebuild_streetscape_topology(Some(&city));

        // Merge 2x2 128 m tiles forming 256 m sim cell `(0, 1)` (`(0,2)..=(1,3)`).
        let mut merged: Option<eo_sim::contract::StreetContract> = None;
        for dz in 0..=1 {
            for dx in 0..=1 {
                let Some(json) = sw.streetscape_contract_json((dx, 2 + dz)) else { continue };
                let c: eo_sim::contract::StreetContract =
                    serde_json::from_str(&json).expect("StreetContract JSON must deserialize cleanly");
                match &mut merged {
                    Some(dst) => dst.merge_from(c),
                    None => merged = Some(c),
                }
            }
        }
        let merged = merged.expect("2x2 downtown SF tiles must yield merged StreetContract");
        assert!(!merged.traffic_graph.lanes.is_empty());
        assert!(!merged.traffic_graph.turn_arcs.is_empty());
        assert!(
            !merged.signs.is_empty(),
            "StreetContract::merge_from must preserve procedural signs"
        );
        assert!(
            !merged.signal_heads.is_empty(),
            "StreetContract::merge_from must preserve regional signal heads"
        );
        let lane_set: std::collections::HashSet<u64> =
            merged.traffic_graph.lanes.iter().map(|l| l.id).collect();
        let unresolved = merged
            .traffic_graph
            .turn_arcs
            .iter()
            .filter(|a| !lane_set.contains(&a.from_lane_id) || !lane_set.contains(&a.to_lane_id))
            .count();
        assert_eq!(
            unresolved, 0,
            "merged 256 m eo-sim StreetContract must resolve 100% of cross-tile TurnArcs"
        );
        assert!(
            merged.traffic_graph.lanes.iter().any(|l| !matches!(
                l.approach_control,
                eo_data::street_contract::ApproachControl::Uncontrolled
            )),
            "merged 256 m eo-sim StreetContract must preserve ApproachControl traffic laws"
        );
    }

    /// Full 200 m Ferry Building & Embarcadero corridor verification:
    /// * Populates ALL 7 corridor activity zones (Harry Bridges Plaza & crosswalks, F-Market
    ///   boarding islands, western promenade & Ribbon of Light, open north/south sandstone
    ///   arcade galleries, south-wing café frontage, bayfront Ferry Plaza pier & apron, and
    ///   Z7 Great Nave Interior Marketplace & cross-passages) at both daytime (14:00) and night
    ///   (21:00), plus indoor Great Nave focus, well within `CROWD_MAX_BODIES` (400).
    /// * Verifies zero pedestrians clip into Ferry Building sandstone piers/walls/merchant bays/
    ///   staircases, twin beacon plinths (`r = 3.45 m`), civic plaza lamps, spherical bollards,
    ///   crosswalk guide rails, wayfinding pylons, benches, bay/south café patios, or promenade props.
    /// * Verifies kill-switch parity: turning `--no-corridor-plaza-arch` restores empty zones/paths.
    #[test]
    fn a_wreck_goes_only_when_far_and_out_of_sight() {
        let (eye, ahead) = (glam::DVec3::new(0.0, 1.5, 0.0), glam::DVec3::Z);
        let at = |deg: f64, d: f64| glam::DVec3::new(deg.to_radians().sin() * d, 0.0, deg.to_radians().cos() * d);
        assert!(!gone_from_sight(eye, ahead, at(180.0, 110.0), false), "near: it stays");
        assert!(!gone_from_sight(eye, ahead, at(0.0, 500.0), false), "in view: it stays");
        assert!(!gone_from_sight(eye, ahead, at(65.0, 130.0), false), "at the picture's edge");
        assert!(gone_from_sight(eye, ahead, at(90.0, 130.0), true) && gone_from_sight(eye, ahead, at(180.0, 130.0), false));
        assert!(!gone_from_sight(eye, ahead, at(170.0, 130.0), true), "in a mirror: it stays");
    }

    #[test]
    fn the_players_body_fades_and_no_one_else_does() {
        let own = GpuAgent { color: 0xffaa_bbcc, flags: eo_agents::AGENT_PLAYER, ..Default::default() };
        // the body, someone else, and the player's own car
        let mut list = [own, GpuAgent { flags: 0, ..own }, GpuAgent { model: 7, ..own }];
        let person = |model| model != 7;
        fade_player(&mut list, 1.0, person);
        assert_eq!(list[0].color, 0xffaa_bbcc);
        fade_player(&mut list, 0.0, person);
        assert_eq!(list.map(|a| a.color), [0x00aa_bbcc, 0xffaa_bbcc, 0xffaa_bbcc]);
    }

    #[test]
    fn traffic_sees_a_placed_car_at_its_size_and_heading_and_no_prop() {
        let cabins = std::collections::BTreeMap::from([(7, eo_agents::library::DriverCabin { seat: [0.4, 0.5, 0.0], handle: None, min: [-1.0, 0.0, -2.4], max: [1.0, 1.5, 2.4] })]);
        let car = |model| GpuAgent { model, pos: [10.0, 0.0, 20.0], rot: glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array(), scale: 1.0, ..Default::default() };
        let seen = placed_car_observations(&cabins, &[car(7), car(3)], &Ground::Flat, None);
        assert_eq!(seen.len(), 1, "a body with no cabin is not a car");
        let o = seen[0].obstacle;
        assert_eq!(o.pos, [10.0, 20.0]);
        assert!((o.length - 4.8).abs() < 1e-5 && (o.width - 2.0).abs() < 1e-5 && (o.yaw - std::f64::consts::FRAC_PI_2).abs() < 1e-5, "{o:?}");
    }

    #[test]
    fn ferry_corridor_populates_all_six_zones_with_zero_obstacle_clipping() {
        let _world = crate::play::world_lock();
        struct Guard {
            ferry: bool,
            corridor: bool,
            transit: bool,
            interior: bool,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                eo_props::embarcadero_props::set_enabled(None);
                eo_landmarks::features::set_transit_stops(self.transit);
                eo_landmarks::features::set_corridor_plaza_arch(self.corridor);
                eo_landmarks::features::set_ferry_interior(self.interior);
                eo_landmarks::features::set_ferry_architecture(self.ferry);
            }
        }
        let _guard = Guard {
            ferry: eo_landmarks::features::ferry_architecture(),
            corridor: eo_landmarks::features::corridor_plaza_arch(),
            transit: eo_landmarks::features::transit_stops(),
            interior: eo_landmarks::features::ferry_interior(),
        };

        eo_landmarks::features::set_ferry_architecture(false);
        eo_landmarks::features::set_corridor_plaza_arch(false);
        eo_landmarks::features::set_ferry_interior(false);
        assert!(ferry_corridor_walk_paths().is_empty());
        assert!(ferry_open_arcade_rings().is_empty());
        assert!(corridor_arch_obstacle_zones().is_empty());

        eo_landmarks::features::set_corridor_plaza_arch(true);
        eo_landmarks::features::set_ferry_interior(true);
        eo_landmarks::features::set_transit_stops(true);
        eo_props::embarcadero_props::set_enabled(Some(true));

        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let o = eo_street::StreetOptions::load().unwrap();
        let sc = eo_street::StreetCity::load().unwrap();
        let plan = eo_street::plan::build_plan(&sc, &o);
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let sw = Arc::new(eo_street::StreetWorld::from_plan(
            o,
            sc,
            plan,
            eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        ));

        let prings = plaza_rings(&paths.repo_root, &sw);
        let base_src = eo_sim::native::load(&paths).unwrap();
        let inset = base_src.dims.frontage_zone_m + 0.5 * base_src.dims.throughway_m;
        let mut walks = walk_paths(&paths, &city);
        let mut ppaths = plaza_paths(&prings, inset);
        ppaths = prune_paths_around_zones(ppaths, corridor_arch_obstacle_zones(), PLAZA_PATH_OBSTACLE_CLEARANCE_M);
        ppaths = prune_paths_around_zones(ppaths, corridor_cafe_obstacle_zones(), PLAZA_PATH_OBSTACLE_CLEARANCE_M);
        walks.extend(ppaths);

        let centre = eo_landmarks::ferry_building::spec().tower.centre_surveyed;
        let (_, all_p) = eo_landmarks::transit_stops::platforms().unwrap();
        let (islands, _) = eo_landmarks::transit_stops::corridor_platforms(&all_p, centre, eo_landmarks::tram::CORRIDOR_M);
        let tracks = eo_landmarks::tram::load_corridor_ways(&paths.repo_root, centre).unwrap_or_default();
        walks.extend(transit_platform_walk_paths(&islands, &tracks));
        walks.extend(ferry_corridor_walk_paths());

        let src = base_src
            .with_frontage(frontage_edges(&city))
            .with_paths(walks)
            .with_sections(drawn_sections(&sw))
            .with_crossings(crossing_points(&paths))
            .with_zebras(drawn_zebras(&sw));

        let fg = FerryFrameGeom::compute();
        let to_uv_s = |x: f64, z: f64| -> (f64, f64) {
            let (dx, dz) = (x - fg.nw[0], z - fg.nw[1]);
            ((dx * fg.u[0] + dz * fg.u[1]) / fg.s, (dx * fg.n[0] + dz * fg.n[1]) / fg.s)
        };
        let open_arcades = Arc::new(eo_agents::feed::Plazas::new(ferry_open_arcade_rings()));
        let arch_zones = corridor_arch_obstacle_zones();
        let cafe_zones = corridor_cafe_obstacle_zones();
        let mezz_zones = ferry_mezzanine_obstacle_zones();
        assert!(!mezz_zones.is_empty(), "2F mezzanine obstacle zones must be active when ferry_interior is ON");
        let ground = Ground::Street(sw.clone());
        let focus_ext = fg.at_uv(100.0, 14.0);
        let focus_nave = fg.at_uv(100.0, -21.5);
        let focus_mezz = fg.at_uv(88.97, -21.47);

        // Synthetic 1F Great Nave floor (+0.02 m above base) + 2F mezzanine marble slab (+5.20 m)
        // to verify zero 1F shoppers snap upstairs to 2F AND zero 2F visitors ever fall to 1F.
        let base_y = sw.ground(focus_nave[0], focus_nave[1]) + lift;
        let mk_quad = |u0: f64, u1: f64, v0: f64, v1: f64, y: f32| -> [[[f32; 3]; 3]; 2] {
            let p00 = fg.at_uv(u0, v0);
            let p10 = fg.at_uv(u1, v0);
            let p11 = fg.at_uv(u1, v1);
            let p01 = fg.at_uv(u0, v1);
            let a = [p00[0] as f32, y, p00[1] as f32];
            let b = [p10[0] as f32, y, p10[1] as f32];
            let c = [p11[0] as f32, y, p11[1] as f32];
            let d = [p01[0] as f32, y, p01[1] as f32];
            [[a, b, c], [a, c, d]]
        };
        let mut nave_tris = Vec::new();
        nave_tris.extend_from_slice(&mk_quad(4.5, 196.5, -33.0, -10.2, (base_y + 0.02) as f32));
        nave_tris.extend_from_slice(&mk_quad(84.0, 116.0, -48.0, 10.0, (base_y + 0.02) as f32));
        nave_tris.extend_from_slice(&mk_quad(4.5, 196.5, -28.4, -14.6, (base_y + 5.20) as f32));
        let nave_decks = eo_agents::feed::Decks::new(nave_tris);

        for (label, hour, focus_xy, is_interior_focus) in [
            ("day-14h", 14.0_f64, focus_ext, false),
            ("evening-20h30", 20.5_f64, focus_nave, true),
            ("night-21h", 21.0_f64, focus_ext, false),
            ("nave-13h", 13.0_f64, focus_nave, true),
            ("mezzanine-13h30", 13.5_f64, focus_mezz, true),
        ] {
            let mut cfg = RegionConfig::game_default(SEED_INT);
            cfg.hour = hour;
            cfg.crowd = Some(eo_sim::consts::CrowdDensity { evening: true, ..eo_sim::consts::CrowdDensity::standard(1.0) });
            cfg.groups = true;
            cfg.windows = true;
            cfg.stagger = true;
            let w = build_sim_with(&src, [focus_xy[0], focus_xy[1], 0.0], 1, Some(hour), cfg, None, WARMUP_STEPS, &LifeContext::default());
            let r = &w.regions[0];
            let census = r.crowd_census(&w.net, r.cfg.crowd.unwrap(), hour);
            let mut frame = eo_sim::world::Frame {
                time: w.time,
                regions: vec![r.out.clone()],
                ..Default::default()
            };
            deflect_frame_around_subway_openings(&mut frame, &ground, Some(&open_arcades));

            let [ox, oz] = frame.regions[0].origin;
            let mut z1_plaza = 0usize;
            let mut z2_islands = 0usize;
            let mut z2_waiting = 0usize;
            let mut z3_promenade = 0usize;
            let mut z4_arcades = 0usize;
            let mut z5_cafes = 0usize;
            let mut z6_bayfront = 0usize;
            let mut z6_gazing = 0usize;
            let mut z7_nave = 0usize;
            let mut z7_browsing = 0usize;
            let mut z7_cross = 0usize;
            let mut z7_bad_y = 0usize;
            let mut z8_mezz = 0usize;
            let mut z8_plaza = 0usize;
            let mut z8_bad_y = 0usize;
            let mut z8_clipped = 0usize;
            let mut clipped = 0usize;
            let mut bay_v_min = f64::INFINITY;
            let mut bay_v_max = f64::NEG_INFINITY;
            for wk in &frame.regions[0].walkers {
                let (wx, wz) = (ox + f64::from(wk.pos[0]), oz + f64::from(wk.pos[2]));
                let (us, vs) = to_uv_s(wx, wz);
                let is_2f = eo_sim::output::level_of_flags(wk.flags) > 0;
                if is_2f {
                    z8_mezz += 1;
                    if (85.5..=115.5).contains(&us) && (-28.4..=-14.6).contains(&vs) {
                        z8_plaza += 1;
                    }
                    if mezz_zones.iter().any(|z| z.contains_with_margin(wx, wz, CORRIDOR_OBSTACLE_CLEARANCE_M)) {
                        z8_clipped += 1;
                    }
                    let wy = eo_agents::feed::walker_y_elevated(&ground, None, Some(&nave_decks), wx, wz, f64::from(wk.pos[1]));
                    if (wy - (base_y + 5.20)).abs() > 0.15 {
                        z8_bad_y += 1;
                    }
                    continue;
                }
                if (0.0..=201.0).contains(&us) && (-76.0..=75.0).contains(&vs) {
                    if arch_zones.iter().any(|z| z.contains_with_margin(wx, wz, CORRIDOR_OBSTACLE_CLEARANCE_M))
                        || cafe_zones.iter().any(|z| z.contains_with_margin(wx, wz, CORRIDOR_OBSTACLE_CLEARANCE_M))
                    {
                        clipped += 1;
                    }
                    if (40.0..=160.0).contains(&us) && (46.0..=72.0).contains(&vs) {
                        z1_plaza += 1;
                    }
                    if ((58.0..=86.0).contains(&us) && (33.5..=39.0).contains(&vs))
                        || ((116.0..=145.0).contains(&us) && (45.0..=50.5).contains(&vs))
                    {
                        z2_islands += 1;
                        if wk.speed <= 0.05 {
                            z2_waiting += 1;
                        }
                    }
                    if (0.0..=200.0).contains(&us) && (4.2..=18.0).contains(&vs) {
                        z3_promenade += 1;
                    }
                    if ((3.0..=75.0).contains(&us) || (124.0..=198.0).contains(&us)) && (-4.9..=0.0).contains(&vs) {
                        z4_arcades += 1;
                    }
                    if (145.0..=195.0).contains(&us) && (4.0..=9.0).contains(&vs) {
                        z5_cafes += 1;
                    }
                    if (4.0..=200.0).contains(&us) && (-73.0..=-50.0).contains(&vs) {
                        z6_bayfront += 1;
                        bay_v_min = bay_v_min.min(vs);
                        bay_v_max = bay_v_max.max(vs);
                        if wk.speed <= 0.05 {
                            z6_gazing += 1;
                        }
                    }
                    let in_nave = (5.5..=195.5).contains(&us) && (-26.0..=-17.0).contains(&vs);
                    let in_cross = (85.0..=115.0).contains(&us)
                        && ((-47.2..=-25.6).contains(&vs) || (-17.4..=8.95).contains(&vs));
                    if in_nave || in_cross {
                        z7_nave += 1;
                        if in_cross {
                            z7_cross += 1;
                        }
                        if in_nave && wk.speed <= 0.05 {
                            z7_browsing += 1;
                        }
                        let wy = eo_agents::feed::walker_y_parts(&ground, None, Some(&nave_decks), None, wx, wz, None);
                        if (wy - (base_y + 0.02)).abs() > 0.25 {
                            z7_bad_y += 1;
                        }
                    }
                }
            }
            eprintln!(
                "Ferry corridor {label}: total={} (expected {:.0}, shops={:.2}) | Z1-plaza={z1_plaza}, Z2-islands={z2_islands} (wait={z2_waiting}), Z3-promenade={z3_promenade}, Z4-arcades={z4_arcades}, Z5-cafes={z5_cafes}, Z6-bayfront={z6_bayfront} (gaze={z6_gazing}, v={bay_v_min:.1}..{bay_v_max:.1}), Z7-nave={z7_nave} (browse={z7_browsing}, cross={z7_cross}, bad_y={z7_bad_y}), Z8-2f-mezz={z8_mezz} (plaza={z8_plaza}, bad_y={z8_bad_y}, clip={z8_clipped}) | clipped={clipped}",
                r.crowd.walkers.len(),
                census.people,
                census.shops,
            );
            assert_eq!(clipped, 0, "{label}: {clipped} ground/1F walkers clipped into corridor/stall/patio obstacles");
            assert_eq!(z7_bad_y, 0, "{label}: {z7_bad_y} 1F Great Nave walkers sunk or snapped onto 2F mezzanine");
            assert_eq!(z8_clipped, 0, "{label}: {z8_clipped} 2F mezzanine visitors clipped into Great Seal / light wells / walls");
            assert_eq!(z8_bad_y, 0, "{label}: {z8_bad_y} 2F mezzanine visitors fell to 1F or drifted off 5.20 m deck");
            assert!(r.crowd.walkers.len() <= eo_sim::consts::CROWD_MAX_BODIES);
            assert!(census.shops >= 0.12, "{label}: expected marketplace shops share >= 0.12 (vs baseline 0.04..0.08), got {:.2}", census.shops);
            if label == "evening-20h30" {
                assert!(z7_nave >= 30, "{label}: evening Great Nave (20:30) needs >=30 active interior NPCs, got {z7_nave}");
            } else {
                assert!(z7_nave >= 20, "{label}: Great Nave interior needs >=20 active shoppers & portal commuters, got {z7_nave}");
            }
            assert!(z7_browsing >= 6, "{label}: Great Nave needs shoppers browsing/queuing at artisan stalls, got {z7_browsing}/{z7_nave}");
            assert!(z6_bayfront >= 4, "{label}: bayfront Ferry Plaza pier needs strollers & bay-gazers, got {z6_bayfront}");
            assert!(bay_v_max - bay_v_min >= 5.0, "{label}: bayfront walkers should spread across overhang & open pier apron, got v={bay_v_min:.1}..{bay_v_max:.1}");
            if hour < 18.0 {
                assert!(
                    (6..=16).contains(&z8_mezz),
                    "{label}: expected 6..=16 natural 2F mezzanine visitors during daytime, got {z8_mezz} (plaza={z8_plaza})"
                );
                assert!(
                    z8_plaza >= 4,
                    "{label}: expected >=4 visitors strolling/admiring on 2F Central Mosaic Plaza, got {z8_plaza}/{z8_mezz}"
                );
            }
            if !is_interior_focus {
                assert!(z1_plaza >= 4, "{label}: Harry Bridges Plaza needs active pedestrians, got {z1_plaza}");
                assert!(z2_islands >= 4, "{label}: F-Market boarding islands need waiting riders, got {z2_islands}");
                assert!(z2_waiting >= 2, "{label}: expected riders waiting patiently on boarding islands, got {z2_waiting}/{z2_islands}");
                assert!(z3_promenade >= 15, "{label}: western promenade needs lively crowds, got {z3_promenade}");
                assert!(z4_arcades >= 8, "{label}: open north/south sandstone arcades need shoppers, got {z4_arcades}");
                assert!(z5_cafes >= 3, "{label}: south-wing café frontage needs passersby, got {z5_cafes}");
                if hour < 18.0 {
                    assert!(z6_gazing >= 2, "{label}: expected tourists pausing to gaze at the Bay on pier, got {z6_gazing}");
                }
            }
        }

        // Kill-switch parity (`--no-ferry-interior`): keeps exterior plaza/pier life while
        // emitting ZERO 1F/2F interior walkways or 2F mezzanine obstacle zones.
        eo_landmarks::features::set_ferry_interior(false);
        assert!(ferry_mezzanine_obstacle_zones().is_empty(), "--no-ferry-interior must emit zero 2F mezzanine zones");
        let ext_paths = ferry_corridor_walk_paths();
        assert!(
            ext_paths.iter().all(|p| p.deck_height_m == 0.0
                && p.role != eo_sim::consts::WalkwayRole::MezzanineGallery
                && p.role != eo_sim::consts::WalkwayRole::MarketCounter
                && !p.id.starts_with("ferry-nave-")
                && !p.id.starts_with("ferry-2f-")),
            "--no-ferry-interior must emit zero 1F/2F interior walkways"
        );

        // Kill-switch parity (`--no-corridor-plaza-arch`): removes all custom walkways,
        // open-arcade overrides, and obstacle zones cleanly.
        eo_props::embarcadero_props::set_enabled(None);
        eo_landmarks::features::set_transit_stops(false);
        eo_landmarks::features::set_corridor_plaza_arch(false);
        assert!(ferry_open_arcade_rings().is_empty());
        assert!(corridor_arch_obstacle_zones().is_empty());
        assert!(corridor_cafe_obstacle_zones().is_empty());
        assert!(ferry_mezzanine_obstacle_zones().is_empty());
        assert!(ferry_corridor_walk_paths().is_empty());
    }

    #[test]
    fn ferry_corridor_ribbon_and_ag_apron_have_zero_sunk_pedestrians() {
        let _world = crate::play::world_lock();
        struct Guard {
            ferry: bool,
            corridor: bool,
            interior: bool,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                eo_landmarks::features::set_ferry_interior(self.interior);
                eo_landmarks::features::set_corridor_plaza_arch(self.corridor);
                eo_landmarks::features::set_ferry_architecture(self.ferry);
            }
        }
        let _guard = Guard {
            ferry: eo_landmarks::features::ferry_architecture(),
            corridor: eo_landmarks::features::corridor_plaza_arch(),
            interior: eo_landmarks::features::ferry_interior(),
        };
        eo_landmarks::features::set_ferry_architecture(true);
        eo_landmarks::features::set_corridor_plaza_arch(true);
        eo_landmarks::features::set_ferry_interior(true);
        let paths = eo_data::DataPaths::discover().unwrap();
        let elev = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let o = eo_street::StreetOptions::load().unwrap();
        let fw_lift = o.footway_lift;
        let open_lift = o.open_ground_lift;
        let sc = eo_street::StreetCity::load().unwrap();
        let plan = eo_street::plan::build_plan(&sc, &o);
        let sw = Arc::new(eo_street::StreetWorld::from_plan(
            o,
            sc,
            plan,
            eo_street::Terrain { grid: elev.clone(), carpet_lift: open_lift },
            eo_street::BuildingIndex::new(Vec::new()),
        ));
        let ground = Ground::Street(sw.clone());
        let ca = eo_data::CaStandards::bundled().unwrap();
        let mut lm = eo_landmarks::set::LandmarkSet::build(&paths.repo_root, &|x, z| elev.sample(x, z), &ca).unwrap();
        let _ = lm.add_plazas(
            &paths.repo_root,
            &|x, z| sw.buildings.contains(x, z),
            &[],
            &|x, z| sw.ground(x, z) + fw_lift,
            &|x, z| sw.paved_at(x, z),
            0.0,
        );
        let _ = lm.add_quay_fill(
            &|x, z| elev.sample(x, z),
            &|x, z| sw.paved_at(x, z),
            &|x, z| sw.buildings.contains(x, z),
            &|x, z| sw.carpet_y(x, z),
            sw.ramp_running_slope_max,
        );
        let _ = lm.add_ferry_building(
            &|x, z| sw.ground(x, z) + fw_lift,
            &|x, z| sw.paved_at(x, z),
            &|x, z| sw.carpet_y(x, z),
        );
        let decks = eo_agents::feed::Decks::new(footway_decks(&lm.structures));
        let fg = FerryFrameGeom::compute();

        // 1. Entire 200 m Ribbon of Light glass-block centerline (`v = 11.4`, `corridor8`):
        //    `footway_decks` must include `ferry-building:ribbon-glass:glass-block` so ZERO
        //    pedestrians drop through the -4 mm glass strip onto lower DEM terrain.
        let mut ribbon_checked = 0usize;
        for step in 0..=45 {
            let us = 10.0 + (step as f64) * 4.0;
            let [x, z] = fg.at_uv(us, 11.4);
            let Some(top) = decks.top(x, z) else {
                panic!("Ribbon of Light glass-block centerline missing footway deck at u={us:.1}, v=11.4 ({x:.1}, {z:.1})");
            };
            let y_fresh = eo_agents::feed::walker_y_parts(&ground, None, Some(&decks), None, x, z, None);
            let y_prev = eo_agents::feed::walker_y_parts(&ground, None, Some(&decks), None, x, z, Some(([x - 0.1, z], sw.ground(x, z))));
            assert!(y_fresh >= top - 0.01, "Ribbon fresh drop at u={us:.1}: y={y_fresh:.3} < deck={top:.3}");
            assert!(y_prev >= top - 0.01, "Ribbon prev drop at u={us:.1}: y={y_prev:.3} < deck={top:.3}");
            ribbon_checked += 1;
        }
        assert!(ribbon_checked >= 40);

        // 2. Agriculture Building north promenade apron (`card8/0041..0045`, x in 2320..2350, z in -1825..-1795):
        //    Every point covered by a solid at-grade quay/plaza deck must seat walkers flush on top
        //    even when stepping over a buried street/verge slope (`prev_y = ground.y`).
        let mut apron_checked = 0usize;
        for ix in 0..=15 {
            for iz in 0..=15 {
                let x = 2320.0 + ix as f64 * 2.0;
                let z = -1825.0 + iz as f64 * 2.0;
                let gy = ground.y(x, z);
                if let Some(top) = decks.support(x, z, gy + eo_agents::feed::DECK_HEADROOM_M) {
                    if top > gy + 0.05 {
                        let y_fresh = eo_agents::feed::walker_y_parts(&ground, None, Some(&decks), None, x, z, None);
                        let y_prev = eo_agents::feed::walker_y_parts(&ground, None, Some(&decks), None, x, z, Some(([x - 0.1, z], gy)));
                        assert!(y_fresh >= top - 0.01, "Ag apron fresh sunk at ({x:.1},{z:.1}): y={y_fresh:.3} < deck={top:.3} (gy={gy:.3})");
                        assert!(y_prev >= top - 0.01, "Ag apron prev sunk at ({x:.1},{z:.1}): y={y_prev:.3} < deck={top:.3} (gy={gy:.3})");
                        apron_checked += 1;
                    }
                }
            }
        }
        assert!(apron_checked >= 10, "expected raised Ag Bldg / Embarcadero apron samples, got {apron_checked}");

        // 3. Camera lens clearance helper clears foreground people inside `SHOT_LENS_PERSON_CLEAR_M`
        //    (5.8 m, eliminating extreme right-edge cropped walkers in `corridor7`) while keeping
        //    walkers >= 6.0 m away and vehicles completely untouched.
        let mut lib = Library::default();
        lib.models.push(eo_agents::GpuModel { class: eo_agents::CLASS_PERSON, ..Default::default() });
        lib.models.push(eo_agents::GpuModel { class: eo_agents::CLASS_VEHICLE, ..Default::default() });
        let focus = [100.0, 200.0, 0.0];
        let close_person = GpuAgent { pos: [101.0, 0.0, 201.0], model: 0, ..Default::default() };
        let edge_person = GpuAgent { pos: [105.5, 0.0, 200.0], model: 0, ..Default::default() };
        let mid_person = GpuAgent { pos: [106.0, 0.0, 200.0], model: 0, ..Default::default() };
        let close_car = GpuAgent { pos: [101.0, 0.0, 201.0], model: 1, ..Default::default() };
        assert!(should_clear_lens_agent(&close_person, focus, Some(&lib), SHOT_LENS_PERSON_CLEAR_M));
        assert!(should_clear_lens_agent(&edge_person, focus, Some(&lib), SHOT_LENS_PERSON_CLEAR_M));
        assert!(!should_clear_lens_agent(&mid_person, focus, Some(&lib), SHOT_LENS_PERSON_CLEAR_M));
        assert!(!should_clear_lens_agent(&close_car, focus, Some(&lib), SHOT_LENS_PERSON_CLEAR_M));

        // 3b. Bayfront Ferry Boarding Gate canopy benches (GATE C, GATE E) & granite gatehouse piers
        //     (GATE B, GATE G) are all covered by `build_corridor_arch_obstacle_zones` (`±1.35 u, ±0.80 v`
        //     for benches, `±0.95 u, ±1.20 v` for piers).
        let obs_zones = build_corridor_arch_obstacle_zones(true);
        let in_obs = |u_m: f64, v_m: f64| -> bool {
            let [px, pz] = fg.at_uv(u_m, v_m);
            obs_zones.iter().any(|z| {
                let ring = &z.ring;
                let mut inside = false;
                let n = ring.len();
                for i in 0..n {
                    let [ax, az] = ring[i];
                    let [bx, bz] = ring[(i + 1) % n];
                    if ((az > pz) != (bz > pz)) && (px < (bx - ax) * (pz - az) / (bz - az) + ax) {
                        inside = !inside;
                    }
                }
                inside
            })
        };
        for &(bu, bv, label) in &[
            (-5.4, -60.70, "GATE C canopy bench"),
            (163.4, -63.10, "GATE E north canopy bench"),
            (168.6, -63.10, "GATE E south canopy bench"),
            (178.0, -57.80, "south waterfront bench u=178"),
            (45.05, -59.20, "GATE B north granite pier"),
            (49.95, -59.20, "GATE B south granite pier"),
            (163.55, -81.00, "GATE G north granite pier"),
            (168.45, -81.00, "GATE G south granite pier"),
            // Sheet A-01: 2 flanking PORT OF SAN FRANCISCO banner poles & 4 crosswalk curb stanchions.
            (75.50, 13.80, "north PORT OF SF banner pole"),
            (123.70, 13.80, "south PORT OF SF banner pole"),
            (93.50, 16.65, "pavilion crosswalk north stanchion"),
            (106.90, 16.65, "pavilion crosswalk south stanchion"),
            (93.30, 49.95, "plaza crosswalk north stanchion"),
            (107.70, 49.95, "plaza crosswalk south stanchion"),
            // Sheet A-01: 6 Corinthian column-pair pedestals (`P1..P6`) & Right-bay 1898 Grand Stone Staircase.
            (78.96, fg.pd_s + 0.50, "P1 Corinthian pedestal"),
            (85.77, fg.pd_s + 0.50, "P2 Corinthian pedestal"),
            (95.00, fg.pd_s + 0.50, "P3 Corinthian pedestal"),
            (104.24, fg.pd_s + 0.50, "P4 Corinthian pedestal"),
            (113.47, fg.pd_s + 0.50, "P5 Corinthian pedestal"),
            (120.28, fg.pd_s + 0.50, "P6 Corinthian pedestal"),
            (108.85, 0.00, "right-bay 1898 Grand Stone Staircase lower run"),
            (108.85, -10.00, "right-bay 1898 Grand Stone Staircase upper run"),
        ] {
            assert!(in_obs(bu, bv), "{label} at ({bu:.2}, {bv:.2}) missing from corridor obstacle zones");
        }
        // Left (90.39) & Center (99.62) portals must stay 100% obstacle-free pass-throughs into the Great Nave.
        let wp_a01 = fg.west_central_portals();
        assert!((wp_a01[0] - 90.39).abs() < 0.02 && (wp_a01[1] - 99.62).abs() < 0.02 && (wp_a01[2] - 108.85).abs() < 0.02);
        for &(pu, label) in &[(wp_a01[0], "Left portal 90.39"), (wp_a01[1], "Center portal 99.62")] {
            for sv in [-18.0_f64, -10.0, 0.0, 6.5, fg.pd_s + 0.5, 11.4] {
                assert!(!in_obs(pu, sv), "{label} unexpectedly blocked at v={sv:.2}");
            }
        }

        // 3c. Night off-frustum vehicle headlight suppression keeps visible & nearby forward-shining
        //     vehicles untouched while suppressing unseen behind-camera / off-frustum cars so
        //     Harry Bridges Plaza clusters never overflow `LS_CLUSTER_CAP = 32`.
        let rot_fwd = glam::Quat::IDENTITY.to_array(); // +Z matches focus yaw=0
        let rot_back = glam::Quat::from_rotation_y(std::f32::consts::PI).to_array(); // -Z
        let mut cars = [
            GpuAgent { pos: [100.0, 0.0, 225.0], rot: rot_fwd, model: 1, flags: 0, ..Default::default() }, // visible ahead -> KEEP
            GpuAgent { pos: [102.0, 0.0, 192.0], rot: rot_fwd, model: 1, flags: 0, ..Default::default() }, // 8 m behind shining forward -> KEEP
            GpuAgent { pos: [102.0, 0.0, 175.0], rot: rot_fwd, model: 1, flags: 0, ..Default::default() }, // 25 m behind -> SUPPRESS
            GpuAgent { pos: [102.0, 0.0, 192.0], rot: rot_back, model: 1, flags: 0, ..Default::default() }, // 8 m behind facing away -> SUPPRESS
            GpuAgent { pos: [165.0, 0.0, 220.0], rot: rot_fwd, model: 1, flags: 0, ..Default::default() }, // 65 m off-side driving parallel -> SUPPRESS
        ];
        suppress_offscreen_vehicle_headlights(&mut cars, focus, Some(&lib), false);
        assert_eq!(cars[0].flags & eo_render::agents::FLAG_PARKED, 0, "visible car must keep headlights");
        assert_eq!(cars[1].flags & eo_render::agents::FLAG_PARKED, 0, "close behind-camera forward-shining car must keep headlights");
        assert_ne!(cars[2].flags & eo_render::agents::FLAG_PARKED, 0, "distant behind-camera car must suppress off-frustum headlights");
        assert_ne!(cars[3].flags & eo_render::agents::FLAG_PARKED, 0, "behind-camera car facing away must suppress headlights");
        assert_ne!(cars[4].flags & eo_render::agents::FLAG_PARKED, 0, "far off-side parallel car must suppress headlights");

        // 4. Real LandmarkSet 1F concrete (`+0.02 m`) vs 2F marble (`+5.20 m`) stacked decks:
        //    including `ferry-interior:floor-marble` in `footway_decks` must NEVER pull 1F shoppers
        //    up to 2F, and `walker_y_elevated` must seat 2F visitors flush on the real 2F marble slab.
        let [cx, cz] = fg.at_uv(100.40, -21.50);
        let y_1f_center = eo_agents::feed::walker_y_parts(&ground, None, Some(&decks), None, cx, cz, None);
        let y_2f_center = eo_agents::feed::walker_y_elevated(&ground, None, Some(&decks), cx, cz, 5.20);
        assert!(
            ((y_2f_center - y_1f_center) - 5.18).abs() < 0.08,
            "real LandmarkSet 2F marble must sit ~5.18 m above 1F concrete (1F={y_1f_center:.3}, 2F={y_2f_center:.3})"
        );
        for &(us, vs) in &[
            (93.80_f64, -17.40_f64),
            (107.00, -25.60),
            (113.75, -21.50),
            (87.05, -15.66),
            (45.14, -21.50),
            (155.67, -21.50),
            (65.00, -15.66),
            (135.00, -27.34),
        ] {
            let [x, z] = fg.at_uv(us, vs);
            let y1 = eo_agents::feed::walker_y_parts(&ground, None, Some(&decks), None, x, z, None);
            let y2 = eo_agents::feed::walker_y_elevated(&ground, None, Some(&decks), x, z, 5.20);
            assert!(
                (y1 - y_1f_center).abs() < 0.15,
                "1F shopper snapped off 1F at ({us:.1},{vs:.1}): y1={y1:.3} vs center={y_1f_center:.3}"
            );
            assert!(
                (y2 - y_2f_center).abs() < 0.05,
                "2F visitor missed real floor-marble slab at ({us:.1},{vs:.1}): y2={y2:.3} vs center={y_2f_center:.3}"
            );
        }

        eo_landmarks::features::set_corridor_plaza_arch(false);
        eo_landmarks::features::set_ferry_architecture(false);
    }

    #[test]
    fn ferry_corridor_sheet_a01_portals_pedestals_and_stairs_aligned() {
        let _world = crate::play::world_lock();
        struct Guard {
            ferry: bool,
            corridor: bool,
            interior: bool,
            transit: bool,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                eo_props::embarcadero_props::set_enabled(None);
                eo_landmarks::features::set_transit_stops(self.transit);
                eo_landmarks::features::set_ferry_interior(self.interior);
                eo_landmarks::features::set_corridor_plaza_arch(self.corridor);
                eo_landmarks::features::set_ferry_architecture(self.ferry);
            }
        }
        let _guard = Guard {
            ferry: eo_landmarks::features::ferry_architecture(),
            corridor: eo_landmarks::features::corridor_plaza_arch(),
            interior: eo_landmarks::features::ferry_interior(),
            transit: eo_landmarks::features::transit_stops(),
        };

        // 1. Kill-switch parity (`ferry_architecture == false`): legacy 8.40 m pitch, 3 west portal links,
        //    ZERO P1..P6 pedestal boxes and ZERO right-bay stair block at (108.85, 0.0).
        eo_landmarks::features::set_corridor_plaza_arch(true);
        eo_landmarks::features::set_ferry_interior(true);
        eo_landmarks::features::set_ferry_architecture(false);
        let fg_off = FerryFrameGeom::compute();
        let wp_off = fg_off.west_central_portals();
        assert!((wp_off[1] - wp_off[0] - 8.40).abs() < 0.02, "legacy pitch must stay 8.40 m");
        let off_paths = ferry_corridor_walk_paths();
        assert!(off_paths.iter().any(|p| p.id.starts_with("ferry-portal-west-2-")), "legacy mode keeps 3rd west portal link");
        let off_zones = corridor_arch_obstacle_zones();
        let [p2x, p2z] = fg_off.at_uv(85.77, fg_off.pd_s + 0.50);
        assert!(
            !off_zones.iter().any(|z| z.contains_with_margin(p2x, p2z, 0.0)),
            "legacy mode must not emit P2 pedestal obstacle"
        );
        let [stx, stz] = fg_off.at_uv(108.02, 0.0);
        assert!(
            !off_zones.iter().any(|z| z.contains_with_margin(stx, stz, 0.0)),
            "legacy mode must keep right portal pass-through unobstructed"
        );

        // 2. Sheet A-01 ON (`ferry_architecture == true`): 9.23 m pitch (90.39, 99.62, 108.85),
        //    6 Corinthian column-pair pedestals blocked, Right-bay 1898 Grand Stone Staircase blocked,
        //    Left (90.39) & Center (99.62) portals open, and ZERO simulated walkers clip any obstacle.
        eo_landmarks::features::set_ferry_architecture(true);
        eo_landmarks::features::set_transit_stops(true);
        eo_props::embarcadero_props::set_enabled(Some(true));
        let fg_on = FerryFrameGeom::compute();
        let wp_on = fg_on.west_central_portals();
        assert!((wp_on[0] - 90.39).abs() < 0.02 && (wp_on[1] - 99.62).abs() < 0.02 && (wp_on[2] - 108.85).abs() < 0.02);
        let on_paths = ferry_corridor_walk_paths();
        assert!(on_paths.iter().any(|p| p.id.starts_with("ferry-portal-west-0-")));
        assert!(on_paths.iter().any(|p| p.id.starts_with("ferry-portal-west-1-")));
        assert!(
            !on_paths.iter().any(|p| p.id.starts_with("ferry-portal-west-2-")),
            "Sheet A-01 must route crossing walkers through Left & Center portals, never right-bay stairs"
        );

        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let o = eo_street::StreetOptions::load().unwrap();
        let sc = eo_street::StreetCity::load().unwrap();
        let plan = eo_street::plan::build_plan(&sc, &o);
        let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let sw = Arc::new(eo_street::StreetWorld::from_plan(
            o,
            sc,
            plan,
            eo_street::Terrain { grid: Arc::new(elev), carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        ));
        let prings = plaza_rings(&paths.repo_root, &sw);
        let base_src = eo_sim::native::load(&paths).unwrap();
        let inset = base_src.dims.frontage_zone_m + 0.5 * base_src.dims.throughway_m;
        let mut walks = walk_paths(&paths, &city);
        let mut ppaths = plaza_paths(&prings, inset);
        ppaths = prune_paths_around_zones(ppaths, corridor_arch_obstacle_zones(), PLAZA_PATH_OBSTACLE_CLEARANCE_M);
        ppaths = prune_paths_around_zones(ppaths, corridor_cafe_obstacle_zones(), PLAZA_PATH_OBSTACLE_CLEARANCE_M);
        walks.extend(ppaths);
        walks.extend(on_paths);

        let src = base_src
            .with_frontage(frontage_edges(&city))
            .with_paths(walks)
            .with_sections(drawn_sections(&sw))
            .with_crossings(crossing_points(&paths))
            .with_zebras(drawn_zebras(&sw));
        let open_arcades = Arc::new(eo_agents::feed::Plazas::new(ferry_open_arcade_rings()));
        let arch_zones = corridor_arch_obstacle_zones();
        let cafe_zones = corridor_cafe_obstacle_zones();
        let ground = Ground::Street(sw.clone());
        let focus = fg_on.at_uv(99.62, 10.0);
        let to_uv_s = |x: f64, z: f64| -> (f64, f64) {
            let (dx, dz) = (x - fg_on.nw[0], z - fg_on.nw[1]);
            ((dx * fg_on.u[0] + dz * fg_on.u[1]) / fg_on.s, (dx * fg_on.n[0] + dz * fg_on.n[1]) / fg_on.s)
        };

        let mut cfg = RegionConfig::game_default(SEED_INT);
        cfg.hour = 14.0;
        cfg.crowd = Some(eo_sim::consts::CrowdDensity { evening: true, ..eo_sim::consts::CrowdDensity::standard(1.0) });
        cfg.groups = true;
        cfg.windows = true;
        cfg.stagger = true;
        let w = build_sim_with(&src, [focus[0], focus[1], 0.0], 1, Some(14.0), cfg, None, WARMUP_STEPS, &LifeContext::default());
        let r = &w.regions[0];
        let mut frame = eo_sim::world::Frame {
            time: w.time,
            regions: vec![r.out.clone()],
            ..Default::default()
        };
        deflect_frame_around_subway_openings(&mut frame, &ground, Some(&open_arcades));

        let [ox, oz] = frame.regions[0].origin;
        let mut clipped = 0usize;
        let mut stair_clipped = 0usize;
        let mut pedestal_clipped = 0usize;
        let mid_pav = 0.5 * (fg_on.pu0_s + fg_on.pu1_s);
        for wk in &frame.regions[0].walkers {
            if eo_sim::output::level_of_flags(wk.flags) > 0 {
                continue;
            }
            let (wx, wz) = (ox + f64::from(wk.pos[0]), oz + f64::from(wk.pos[2]));
            let (us, vs) = to_uv_s(wx, wz);
            if (0.0..=201.0).contains(&us) && (-76.0..=75.0).contains(&vs) {
                if arch_zones.iter().any(|z| z.contains_with_margin(wx, wz, CORRIDOR_OBSTACLE_CLEARANCE_M))
                    || cafe_zones.iter().any(|z| z.contains_with_margin(wx, wz, CORRIDOR_OBSTACLE_CLEARANCE_M))
                {
                    clipped += 1;
                }
                if (105.5..=112.2).contains(&us) && (-17.17..=(fg_on.pd_s - 1.8)).contains(&vs) {
                    stair_clipped += 1;
                }
                for off in [-20.66_f64, -13.85, -4.62, 4.62, 13.85, 20.66] {
                    let pu = mid_pav + off;
                    if (us - pu).abs() <= 1.10 && (fg_on.pd_s..=(fg_on.pd_s + 1.02)).contains(&vs) {
                        pedestal_clipped += 1;
                    }
                }
            }
        }
        assert_eq!(clipped, 0, "Sheet A-01: {clipped} ground/1F walkers clipped obstacles");
        assert_eq!(stair_clipped, 0, "Sheet A-01: {stair_clipped} walkers clipped right-bay 1898 Grand Stone Staircase");
        assert_eq!(pedestal_clipped, 0, "Sheet A-01: {pedestal_clipped} walkers clipped 6 Corinthian column pedestals");
    }

    #[test]
    fn npc_living_region_config_wires_stories_and_raw_dialogue() {
        let off = region_config(1, None, None, crate::quality::NpcLifeOptions::OFF);
        assert!(!off.npc_stories && !off.npc_raw_dialogue && !off.rich_life_enabled());

        let mut npc = crate::quality::NpcLifeOptions::OFF;
        npc.stories = true;
        let stories_only = region_config(1, None, None, npc);
        assert!(stories_only.npc_stories && !stories_only.npc_raw_dialogue && stories_only.rich_life_enabled());

        npc.raw_dialogue = true;
        let both = region_config(1, None, None, npc);
        assert!(both.npc_stories && both.npc_raw_dialogue);
    }

    #[test]
    fn npc_living_fallback_speech_emotion_covers_all_story_and_crime_tags() {
        let (_, v_rob, s_rob) = fallback_speech_emotion("terrified_robbery", 0.1, 0.0);
        assert!(s_rob >= 0.85 && v_rob <= -0.65);
        let (_, v_car, s_car) = fallback_speech_emotion("carjack_panic", 0.1, 0.0);
        assert!(s_car >= 0.85 && v_car <= -0.65);
        let (a_shove, v_shove, s_shove) = fallback_speech_emotion("shove_furious", 0.2, 0.0);
        assert!(a_shove >= 0.85 && v_shove <= -0.60 && (s_shove - 0.45).abs() < 1e-5);
        let (a_brawl, v_brawl, s_brawl) = fallback_speech_emotion("brawl_aggressive", 0.3, 0.0);
        assert!(a_brawl >= 0.85 && v_brawl <= -0.60 && (s_brawl - 0.45).abs() < 1e-5);
        let (_, v_911, s_911) = fallback_speech_emotion("whispered_911", 0.0, 0.0);
        assert!(v_911 <= -0.45 && (s_911 - 0.35).abs() < 1e-5);
        let (_, v_laugh, s_laugh) = fallback_speech_emotion("relaxed_corner_laugh", 0.0, 0.1);
        assert!(v_laugh >= 0.75 && (s_laugh - 0.15).abs() < 1e-5);
        let (_, _, s_calm) = fallback_speech_emotion("calm", 0.0, 0.2);
        assert_eq!(s_calm, 0.0);
    }

    #[test]
    fn npc_living_extended_realism_packs_vascular_pallor_and_mouth_open_ao() {
        let snap = NpcRealismSnap {
            flush: 0.10,
            fear_terror: 0.90,
            sweat_exertion: 0.65,
            sheltered: true,
            rain_wetness: Some(0.15),
            mouth_open_ao: 0.80,
        };
        let mut ag = GpuAgent::default();
        let mut hero = eo_agents::HeroInstanceData {
            rig_info: [2, 55, 0, 0],
            ..Default::default()
        };
        let mut morph_weights = vec![0.0f32; 4 * eo_agents::HERO_MORPH_WEIGHTS];
        apply_npc_realism_ext(snap, Some(&mut ag), Some((&mut hero, &mut morph_weights)));

        // Crowd GpuAgent carries pallor bits (20..=21), mouth_open_ao bits (22..=23), shelter & sweat.
        let pallor_q = (ag.flags >> eo_render::agents::AGENT_PERSON_PALLOR_SHIFT) & 3;
        let mouth_q = (ag.flags >> eo_render::agents::AGENT_PERSON_MOUTH_AO_SHIFT) & 3;
        assert!(pallor_q >= 2, "negative vascular (-0.8) packs adrenaline pallor bits: flags={:#x}", ag.flags);
        assert!(mouth_q >= 2, "mouth_open_ao (0.8) packs mouth AO bits: flags={:#x}", ag.flags);
        assert_ne!(ag.flags & eo_render::agents::AGENT_PERSON_SHELTERED, 0);

        // Hero receives signed vascular physiology[0] == -0.8 and AK_JAW_OPEN boost in slot 2.
        assert!((hero.physiology[0] - (-0.80)).abs() < 1e-4, "hero vascular={}", hero.physiology[0]);
        let jaw_idx = 2 * eo_agents::HERO_MORPH_WEIGHTS + eo_agents::morphs::AK_JAW_OPEN;
        assert!((morph_weights[jaw_idx] - 0.80).abs() < 1e-4, "hero jaw_open={}", morph_weights[jaw_idx]);
    }

    #[test]
    fn npc_living_proximity_helpers_filter_npcs_occupied_cars_and_commercial_storefronts() {
        use eo_agents::feed::{VehicleSlot, WalkerSlot};
        use eo_data::places::{DoorAnchor, Place, PlaceIndex, PlaceKind};

        // 1. Nearest regional NPC within range (ignores corridor walkers and other-floor walkers).
        let walkers = vec![
            WalkerSlot { held: None, action: None, id: (1u64 << 63) | 99, index: 0, feet: [0.5, 0.0, 0.0], style: 0, phase: 0.0, stride_m: 1.0 },
            WalkerSlot { held: None, action: None, id: 10, index: 1, feet: [1.0, 6.0, 0.0], style: 0, phase: 0.0, stride_m: 1.0 },
            WalkerSlot { held: None, action: None, id: 22, index: 2, feet: [2.4, 0.1, 0.0], style: 0, phase: 0.0, stride_m: 1.0 },
            WalkerSlot { held: None, action: None, id: 33, index: 3, feet: [5.5, 0.0, 0.0], style: 0, phase: 0.0, stride_m: 1.0 },
        ];
        let drawn = vec![
            GpuAgent { pos: [0.5, 0.0, 0.0], ..Default::default() },
            GpuAgent { pos: [1.0, 6.0, 0.0], ..Default::default() },
            GpuAgent { pos: [2.4, 0.1, 0.0], ..Default::default() },
            GpuAgent { pos: [5.5, 0.0, 0.0], ..Default::default() },
        ];
        let hit = nearest_npc_in_slots(&walkers, &Default::default(), &drawn, Vec3::ZERO, 4.5)
            .expect("must find nearest regional NPC within 4.5 m");
        assert_eq!(hit.0, 22);
        assert!((hit.2 - 2.4).abs() < 1e-4);
        assert!(nearest_npc_in_slots(&walkers, &Default::default(), &drawn, Vec3::ZERO, 2.0).is_none());

        // 2. Nearest occupied traffic car ignores parked cars, stolen cars, corridor cars, and bicycles.
        let vslots = vec![
            VehicleSlot { id: 1, index: 0 }, // parked -> skip
            VehicleSlot { id: 2, index: 1 }, // stolen -> skip
            VehicleSlot { id: 3, index: 2 }, // bicycle -> skip
            VehicleSlot { id: (1u64 << 63) | 4, index: 3 }, // corridor -> skip
            VehicleSlot { id: 5, index: 4 }, // occupied stopped traffic car -> match
        ];
        let vdrawn = vec![
            GpuAgent { pos: [1.0, 0.0, 0.0], flags: eo_render::agents::FLAG_PARKED, model: 1, ..Default::default() },
            GpuAgent { pos: [1.2, 0.0, 0.0], flags: 0, model: 1, ..Default::default() },
            GpuAgent { pos: [1.4, 0.0, 0.0], flags: 0, model: 9, ..Default::default() },
            GpuAgent { pos: [1.6, 0.0, 0.0], flags: 0, model: 1, ..Default::default() },
            GpuAgent { pos: [3.1, 0.0, 0.0], flags: eo_sim::output::FLAG_STOPPED as u32, model: 1, ..Default::default() },
        ];
        let mut stolen = std::collections::HashSet::new();
        stolen.insert(2);
        let car = nearest_occupied_car_in_slots(
            &vslots,
            &Default::default(),
            &stolen,
            &Default::default(),
            &vdrawn,
            Some(9),
            Vec3::ZERO,
            3.8,
        )
        .expect("must find occupied regional traffic car within 3.8 m");
        assert_eq!(car.0, 5);
        assert!((car.2 - 3.1).abs() < 1e-4);

        // 3. Nearest commercial storefront skips residential homes and resolves shops deterministically.
        let places = PlaceIndex::from_places(vec![
            Place {
                id: 0,
                building_id: "home-1".into(),
                name: "House".into(),
                kind: PlaceKind::Home,
                door: DoorAnchor { pos: [1.0, 0.0], normal: [0.0, 1.0] },
                centroid: [1.0, 0.0],
                residential_units: 1,
                storeys: 2,
                open_hours: [0.0, 24.0],
            },
            Place {
                id: 1,
                building_id: "shop-1".into(),
                name: "Corner Market".into(),
                kind: PlaceKind::Convenience,
                door: DoorAnchor { pos: [3.5, 0.0], normal: [0.0, 1.0] },
                centroid: [3.5, 0.0],
                residential_units: 0,
                storeys: 1,
                open_hours: [6.0, 23.0],
            },
        ]);
        let shop = nearest_commercial_place_within(&places, Vec3::ZERO, 5.0, false)
            .expect("must find Convenience storefront within 5.0 m");
        assert_eq!(shop.0, 1);
        assert!((shop.2 - 3.5).abs() < 1e-4);
        assert!(nearest_commercial_place_within(&places, Vec3::ZERO, 3.0, false).is_none());
    }

    #[test]
    fn a_drivers_mirrors_keep_the_lamps_of_the_cars_behind() {
        assert!(super::seen_in_mirrors(-14.0, 0.4), "the car right behind, past the 12 m kept for all");
        assert!(super::seen_in_mirrors(-40.0, 7.0), "down the street behind, both lanes");
        assert!(!super::seen_in_mirrors(-60.0, 0.0), "past the mirrors' reach");
        assert!(!super::seen_in_mirrors(-20.0, 30.0), "a side street");
        assert!(!super::seen_in_mirrors(10.0, 30.0), "ahead: the view's own cone decides");
    }
}

pub(crate) mod planning;
