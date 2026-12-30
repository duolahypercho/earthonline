//! `--play`: the player (eo-player) instead of the free-fly camera.
//!
//!   eo-app --play                  window: walk, run, jump, drive (see controls below)
//!   eo-app --bench --play          offscreen: scripted `walk_player` and `drive_player`,
//!                                  prints the player step cost with PASS/FAIL
//!
//! Click the window to capture the mouse (mouse look), Esc releases it, Esc
//! again quits. On foot: W/A/S/D move (camera relative), Shift run (held
//! straight ahead it opens into a sprint), C or Ctrl crouch, Space jump,
//! F enter the car within 2.5 m. When driving, W drives forward and S reverses.
//! Changing direction brakes first, and holding W and S together keeps braking.
//! A/D steer, Space handbrake, C look behind, F get out. V puts a new car
//! 6 m ahead of you (a play-mode helper, not a JS binding). O flies a free
//! camera over the running city and back (fly.rs, `--no-fly-mode`). The title
//! bar shows fps, mode, speed and the player step time.
//! Press F near a powered boat to board. W/S apply forward or reverse
//! thrust, A/D steer, and F disembarks at low speed.
//!
//! The agent renderer draws the player, cars and surrounding traffic. The
//! Use --metahuman-actor to choose the local player and --metahuman-crowd for residents.
//!
//! Play flag: --play-prefetch-materials warms kit/CC0 uploads before input; --no-play-prefetch-materials rolls back.
//! Incompatible with --texture-stream and --bench.
//!
//! Bench flags: `--frames N` (3600 per path), `--segments walk_player,drive_player`,
//! `--no-render` (player only, no GPU), `--collision-threads N` (2), and the
//! ordinary `--width/--height/--msaa/--cache/--no-cache/--no-kit/--no-models/--out`.

use crate::models::{ModelRuntime, make_renderer};
use crate::{Args, World};
use anyhow::{Context, Result, anyhow};
use eo_player::input::{ActionMap, RawInput};
use eo_player::routes::{self, DrivePilot, WalkPilot};
use eo_player::street_ground::StreetGround;
use eo_player::world::{self as pworld, BuildingSet, CollisionWorld, ElevationGround, GroundProvider};
use eo_player::{CameraView, Mode, Player, StepInput};
use eo_render::camera::Camera;
use eo_render::{GpuContext, GpuOptions, Renderer, Targets, wgpu};
use glam::{DVec3, Vec3};
use serde_json::json;
use std::sync::Arc;
use std::time::Instant;

/// The owner's budget for player + physics on the main thread.
const PLAYER_MEDIAN_BUDGET_MS: f64 = 0.5;
const PLAYER_HITCH_BUDGET_MS: f64 = 2.0;

/// (game_lane.rs test) The game lane's switches as the `--play` line's parser reads them.
#[cfg(test)]
pub(crate) fn parse_game(raw: &[String]) -> Result<crate::game_lane::GameSwitches> {
    parse_full(raw).map(|(a, _, _)| a.game)
}

mod starter_parking;
mod trace;
pub(crate) mod resident;
mod walk_lens;
mod drive_eye; // (F5 in a car) the driver's view
pub(crate) mod drive_hands; // the driver's hands on the wheel
#[cfg(unix)]
mod live;
mod train_view; // (--ride-train) on board, follow and nearest platform
mod boarding_bench;
mod bicycle_bench;
mod handling_bench;
mod vehicle_scenes;
mod forward_feed;
#[cfg(unix)]
mod moving_gold;
mod material_prefetch;
mod counters; // the play window's game-lane counters (`play-counters.json`)
mod tap_script; // (`--tap-script N`) scripted Jump taps through the play window's own key handler
mod tap_bench; // the scripted Jump taps at 144 and 240 fps (`--segments jump_taps`, `--latch-taps`)
mod swim_bench; // the scripted swims (`--segments swim_cove,swim_kelp,swim_surf,swim_channel,swim_reef`)
mod jump_bench; // (`--jump-assist`) the drawn coyote-time and jump-buffer demos (`--segments jump_demo_coyote,jump_demo_buffer`)
mod swim_surge; // (`--swim-surge`) the beach surf's push on a swimmer
mod swim_water; // what the `--swim-*` switches read from the drawn world
#[cfg(test)]
mod play_look_tests;
#[cfg(test)]
mod bridge_road_tests;
#[cfg(test)]
mod promenade_tests;
#[cfg(test)]
mod interior_floor_tests;
#[cfg(test)]
mod gas_station_tests;

use eo_player::vehicle::{VehicleConfig, VehicleModel};

struct PlayOpts {
    planet: crate::planet::Options,
    vehicle: VehicleConfig,
    coupe_panels: bool,
    coupe_textures: bool,
    coupe_optics: bool,
    clear_starter_parking: bool,
    contact_physics: bool,
    pedestrian_physics: bool,
    /// (`--dog-physics` / `--no-dog-physics`; on in `--play` with contact physics) realistic
    /// dynamic Rapier rigid bodies (11.5 kg mass, quadruped balance, slope alignment, contact
    /// impulses, taut-leash tension) for nearby `--npc-life` companion dogs.
    dog_physics: bool,
    /// Pedestrian contact remains opt-in, separate from vehicle access.
    npc_interact: bool,
    car_theft: bool,
    physics_location: Option<std::path::PathBuf>,
    gate_drive: bool,
    boat_drive: bool,
    bicycle_paint: u32,
    record_physics: bool,
    replay_physics: Option<std::path::PathBuf>,
    dive: Option<String>,
    beaver_spawn: bool,
    subway_spawn: bool,
    ride_train: Option<usize>,
    spawn: Option<[f64; 3]>,
    interior_eye: bool,
    walking_lens: walk_lens::WalkingLens,
    bench: bool,
    prefetch_materials: bool,
    /// Frames per path (default: walk 7200, drive 3600).
    frames: Option<usize>,
    segments: Option<Vec<String>>,
    render: bool,
    collision_threads: usize,
    /// The swimming switches (`--swim-waves`, `--swim-current`, `--swim-surge`, `--swim-entry`; eo-player swim.rs).
    swim: eo_player::swim::SwimOptions,
    real_tide: bool,
    /// Explicit frame interval for a play capture. Each route supplies its usual shots by default.
    capture_every: Option<usize>,
    /// (`--smooth-curb-step` / `--no-smooth-curb-step`) Smooth angled curb traversal without jumping.
    smooth_curb_step: bool,
    /// (`--camera-feel` / `--no-camera-feel`, `--no-camera-shake` / `--camera-shake`) The drive
    /// camera's heading lag, anchor spring and look-ahead, and trauma shake (eo-player
    /// `Player::camera_feel`); off by default: the cameras as before.
    camera_feel: eo_player::camera::feel::FeelSwitches,
    /// (`--head-bob`, `--no-head-bob`) the walking head in first person; the play look's on.
    head_bob: Option<bool>,
    /// (`--no-real-time-clock`) The world clock (water, clouds, the escalators' steps) advances by the
    /// real frame time the player's physics runs on; without it, 1/60 s a frame as before.
    real_time_clock: bool,
}

/// The play look's process-wide switches (statics and the one environment
/// variable the world builders read), set by `play_look_defaults` and applied
/// once before any worker thread starts: by `intercept` for `--play`, by
/// main.rs for `--play-look` (`Args::play_globals`).
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct PlayGlobals {
    landmark_trim: Option<bool>,
    bridge_detail: Option<bool>,
    garage_structures: Option<bool>,
    enterable_houses: Option<bool>,
    lot_surface: Option<bool>,
    lot_cars: Option<bool>,
    garage_lights: Option<bool>,
    pub(crate) grove_trees: Option<bool>,
    play_street_defaults: bool,
    play_facade_defaults: bool,
    yard_detail: Option<bool>,
    species_lod: Option<bool>,
    road_wear: Option<bool>,
    pavement_age: Option<bool>,
    street_tapers: Option<bool>,
    bikeways: Option<bool>,
    bike_lane_green: Option<bool>,
    white_posts: Option<bool>,
    matte_lane_paint: Option<bool>,
    survey_parking: Option<bool>,
    midblock_crossings: Option<bool>,
    streetscape: Option<bool>,
    streetscape_look: Option<bool>,
    aged_signs: Option<bool>,
    optics_pbr: Option<bool>,
    rough_mips: Option<bool>,
    pbr_pipeline_mask: Option<u32>,
    auto_merge_gaps: Option<bool>,
    procedural_signs: Option<bool>,
    streetscape_traffic_laws: Option<bool>,
    sidewalk_blend: Option<bool>,
    surveyed_frontages: Option<bool>,
    bike_separators: Option<bool>,
    driveway_cuts: Option<bool>,
    real_paving: Option<bool>,
    switchback_streets: Option<bool>,
    market_brick: Option<bool>,
    pub(crate) people_motions: Option<bool>,
    palm_detail: Option<bool>,
    mown_grass: Option<bool>,
    lawn_mix: Option<bool>,
    lawn_kinds: Option<bool>,
    lawn_photoreal: Option<bool>,
    foliage_photoreal: Option<bool>,
    corridor_grass: Option<bool>,
    vlog_street_assets: Option<bool>,
    street_props_4k: Option<bool>,
    frontage_paths: Option<bool>,
    real_switchbacks: Option<bool>,
    car_density: Option<bool>,
    car_panels: Option<bool>,
    car_rt: Option<bool>,
    car_rt_maps: Option<bool>,
    car_damage: Option<bool>,
    crash_crumple: Option<bool>,
    car_decals: Option<bool>,
    car_surfaces: Option<bool>,
    /// `--car-day-glass`, set by the play look alone.
    car_day_glass: Option<bool>,
    struck_joints: Option<bool>,
    all_drivers: Option<bool>,
    parked_knock: Option<bool>,
    traffic_street_plan: Option<bool>,
    traffic_incidents: Option<bool>,
    traffic_emergencies: Option<bool>,
    injury_fx: Option<bool>,
    crowd: Option<bool>,
    people_groups: Option<bool>,
    people_crosswalks: Option<bool>,
    people_windows: Option<bool>,
    people_stagger: Option<bool>,
    people_evening: Option<bool>,
    people_space: Option<bool>,
    people_shading: Option<bool>,
    people_bounce: Option<bool>,
    pub(crate) people_capsules: Option<bool>,
    people_lamps: Option<bool>,
    people_motion: Option<bool>,
    people_idles: Option<bool>,
    people_gait: Option<bool>,
    hero_locomotion: Option<bool>,
    npc_hero_gait: Option<bool>,
    // (the blind review of 2026-12-05) switches read by their own crates
    kit_relief: Option<bool>,
    night_light: Option<bool>,
    window_glass: Option<bool>,
    tree_crowns: Option<bool>,
    // (its third round) the underground stations, a world switch, and their baked art
    subway: Option<bool>,
    subway_art: Option<bool>,
    // Ferry Building & Embarcadero corridor architectural fidelity, citywide transit island
    // dressing, civic plaza furniture, and clear-glass arcade storefront depth
    ferry_architecture: Option<bool>,
    ferry_interior: Option<bool>,
    transit_stops: Option<bool>,
    transit_stop_furniture: Option<bool>,
    corridor_plaza_arch: Option<bool>,
    shop_depth: Option<bool>,
}

/// The vegetation globals the play look sets, for the switch registry's probes (switches.rs:
/// read-only, so a renamed field breaks the build there, not a test's string match).
impl PlayGlobals {
    /// Publish only choices the parser made. An unset global can still
    /// inherit from another system at startup.
    pub(crate) fn launch_options(&self, result: &mut crate::switch_census::activation::Values) {
        macro_rules! publish {
            ($($field:ident),+ $(,)?) => {$(
                if let Some(on) = self.$field {
                    result.insert(stringify!($field).replace('_', "-"), on);
                }
            )+}
        }
        publish!(
            landmark_trim, bridge_detail, garage_structures, enterable_houses, lot_surface, lot_cars,
            garage_lights, grove_trees, yard_detail, species_lod, road_wear, pavement_age, street_tapers,
            bikeways, bike_lane_green, white_posts, matte_lane_paint, survey_parking, midblock_crossings,
            streetscape, streetscape_look, aged_signs, optics_pbr, rough_mips, procedural_signs,
            streetscape_traffic_laws, sidewalk_blend, surveyed_frontages, bike_separators, driveway_cuts,
            real_paving, switchback_streets, market_brick, people_motions, palm_detail, mown_grass, lawn_mix,
            lawn_kinds, lawn_photoreal, foliage_photoreal, corridor_grass, vlog_street_assets, street_props_4k,
            frontage_paths, real_switchbacks, car_density, car_panels, car_rt, car_rt_maps, car_damage,
            crash_crumple, car_decals, car_surfaces, car_day_glass, struck_joints, all_drivers, parked_knock,
            traffic_street_plan, traffic_incidents, traffic_emergencies, injury_fx, crowd, people_groups,
            people_crosswalks, people_windows, people_stagger, people_evening, people_space, people_shading,
            people_bounce, people_lamps, people_motion, people_idles,
            people_gait, hero_locomotion, npc_hero_gait, kit_relief, night_light,
            window_glass, tree_crowns, subway, subway_art, ferry_architecture, ferry_interior, transit_stops,
            transit_stop_furniture, corridor_plaza_arch, shop_depth,
        );
    }

    pub(crate) fn material_mask(&self) -> Option<u32> {
        self.pbr_pipeline_mask
    }

    pub(crate) fn facade_defaults(&self) -> bool {
        self.play_facade_defaults
    }

    pub(crate) fn set_facade_defaults(&mut self, on: bool) {
        self.play_facade_defaults = on;
    }

    pub(crate) fn yard_detail(&self) -> Option<bool> {
        self.yard_detail
    }

    pub(crate) fn street_defaults(&self) -> bool {
        self.play_street_defaults
    }
    pub(crate) fn species_lod(&self) -> Option<bool> {
        self.species_lod
    }
    pub(crate) fn tree_crowns(&self) -> Option<bool> {
        self.tree_crowns
    }
    pub(crate) fn mown_grass(&self) -> Option<bool> {
        self.mown_grass
    }
    pub(crate) fn lawn_mix(&self) -> Option<bool> {
        self.lawn_mix
    }
    pub(crate) fn lawn_kinds(&self) -> Option<bool> {
        self.lawn_kinds
    }
    pub(crate) fn lawn_photoreal(&self) -> Option<bool> {
        self.lawn_photoreal
    }
    pub(crate) fn foliage_photoreal(&self) -> Option<bool> {
        self.foliage_photoreal
    }
    pub(crate) fn corridor_grass(&self) -> Option<bool> {
        self.corridor_grass
    }
    pub(crate) fn vlog_street_assets(&self) -> Option<bool> {
        self.vlog_street_assets
    }
    pub(crate) fn street_props_4k(&self) -> Option<bool> {
        self.street_props_4k
    }
    pub(crate) fn frontage_paths(&self) -> Option<bool> {
        self.frontage_paths
    }
    pub(crate) fn real_switchbacks(&self) -> Option<bool> {
        self.real_switchbacks
    }
}

impl PlayGlobals {
    pub(crate) fn apply_parking(&self) {
        if let Some(v) = self.garage_structures { eo_kit::garages::set_enabled(v); }
        if let Some(v) = self.garage_lights { eo_kit::garages::set_lights(v); }
        if let Some(v) = self.lot_surface { eo_street::options::set_lot_surface(v); }
        if let Some(v) = self.lot_cars { eo_props::lots::set_lot_cars(v); }
    }

    pub fn apply(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(v) = self.landmark_trim { eo_render::look::set_landmark_trim(v); }
        if let Some(v) = self.bridge_detail { crate::set_bridge_detail(v); }
        self.apply_parking();
        if let Some(v) = self.enterable_houses { eo_render::kit::set_enterable_houses(v); }
        if self.play_street_defaults {
            crate::models::set_play_street_defaults(true);
        }
        if self.play_facade_defaults {
            eo_render::facade::set_play_defaults(true);
        }
        if let Some(v) = self.yard_detail {
            eo_props::yards::set_enabled(v);
        }
        if let Some(v) = self.species_lod {
            // SAFETY: as above (eo-props `eztree::species_lod_enabled` reads it).
            unsafe { std::env::set_var("EO_SPECIES_LOD", if v { "on" } else { "off" }) };
        }
        if let Some(v) = self.road_wear { crate::models::set_play_road_wear(v); }
        if let Some(v) = self.pavement_age { crate::models::set_play_pavement_age(v); }
        if let Some(v) = self.street_tapers { eo_street::options::set_tapers(v); }
        if let Some(v) = self.bikeways { eo_street::options::set_bikeways(v); }
        if let Some(v) = self.bike_lane_green { eo_street::options::set_bike_lane_green(v); }
        if let Some(v) = self.white_posts { eo_render::weathering::set_white_posts(v); }
        if let Some(v) = self.matte_lane_paint { eo_render::weathering::set_matte_lane_paint(v); }
        if let Some(v) = self.survey_parking { eo_street::options::set_survey_parking(v); }
        if let Some(v) = self.midblock_crossings { eo_street::options::set_midblock(v); }
        if let Some(v) = self.streetscape { eo_street::options::set_streetscape(v); }
        if let Some(v) = self.streetscape_look { eo_render::street::set_streetscape_look(v); }
        if let Some(v) = self.aged_signs {
            eo_render::props::set_aged_signs(v);
            eo_props::signs::set_aged_signs(v);
        }
        if let Some(v) = self.optics_pbr {
            eo_render::optics_pbr::set_enabled(v);
        }
        if let Some(v) = self.rough_mips {
            eo_assets::cc0::set_rough_mips(v);
        }
        let raw_env: Vec<String> = std::env::args().skip(1).collect();
        eo_render::pbr_pipeline::set_texture_pool_mb(eo_render::pbr_pipeline::pool_mb_from_args(&raw_env));
        if let Some(m) = self.material_mask() {
            eo_render::pbr_pipeline::set_mask(m);
        } else {
            eo_render::pbr_pipeline::set_from_args(&raw_env);
        }
        if let Some(v) = self.auto_merge_gaps { eo_street::options::set_auto_merge_gaps(v); }
        if let Some(v) = self.procedural_signs { eo_street::options::set_procedural_signs(v); }
        if let Some(v) = self.streetscape_traffic_laws { eo_street::options::set_streetscape_traffic_laws(v); }
        if let Some(v) = self.sidewalk_blend { eo_street::options::set_sidewalk_blend(v); }
        if let Some(v) = self.surveyed_frontages { eo_street::options::set_surveyed_frontages(v); }
        if let Some(v) = self.bike_separators { eo_street::options::set_bike_separators(v); }
        if let Some(v) = self.driveway_cuts { eo_street::options::set_driveway_cuts(v); }
        if let Some(v) = self.real_paving {
            eo_street::options::set_real_paving(v);
            eo_render::street_pbr::set_real_paving(v);
        }
        if let Some(v) = self.switchback_streets { eo_street::options::set_switchback_streets(v); }
        if let Some(v) = self.real_switchbacks { eo_street::options::set_real_switchbacks(v); }
        if let Some(v) = self.market_brick { eo_street::options::set_market_brick(v); }
        if let Some(v) = self.people_motions { eo_agents::motion::set_enabled(v); }
        if let Some(v) = self.palm_detail { eo_landmarks::features::set_palm_detail(v); }
        if let Some(v) = self.mown_grass { eo_landmarks::ground_cover::set_mown_grass(v); }
        if let Some(v) = self.lawn_mix { eo_render::lawn_blades::sward::set_lawn_mix(v); }
        if let Some(v) = self.lawn_kinds { eo_render::lawn_blades::sward::set_lawn_kinds(v); }
        if let Some(v) = self.lawn_photoreal { eo_render::lawn_blades::sward::set_lawn_photoreal(v); }
        if let Some(v) = self.foliage_photoreal { eo_render::props_lib2::set_foliage_photoreal(v); }
        if let Some(v) = self.corridor_grass { eo_landmarks::ground_cover::set_corridor_grass(v); }
        if let Some(v) = self.vlog_street_assets { eo_props::vlog_street_props::set_enabled(v); }
        if let Some(v) = self.street_props_4k { eo_assets::street_props_4k::set_enabled(v); }
        if let Some(v) = self.frontage_paths { eo_render::front_yard::set_frontage_paths(v); }
        if let Some(v) = self.car_density { crate::agents::set_car_density(v); }
        if let Some(v) = self.car_panels { eo_render::agents::set_car_panels(v); }
        if let Some(v) = self.car_rt { eo_render::agents::set_car_rt(v); }
        if let Some(v) = self.car_rt_maps { eo_render::agents::set_car_rt_maps(v); }
        if let Some(v) = self.car_damage { eo_player::damage::set_car_damage(v); }
        if let Some(v) = self.crash_crumple { eo_player::vehicle::settings::set_crash_crumple(v); }
        if let Some(v) = self.car_decals { eo_render::car_decals::set_car_decals(v); }
        if let Some(v) = self.car_surfaces { eo_render::car_surfaces::set_car_surfaces(v); }
        if let Some(v) = self.car_day_glass { eo_render::agents::set_car_day_glass(v); }
        if let Some(v) = self.struck_joints { eo_player::people_joints::set_struck_joints(v); }
        if let Some(v) = self.all_drivers { crate::agents::parked::set_all_drivers(v); }
        if let Some(v) = self.parked_knock { crate::agents::parked::set_parked_knock(v); }
        if let Some(v) = self.traffic_street_plan { crate::agents::set_traffic_street_plan(v); }
        if let Some(v) = self.traffic_incidents { crate::agents::set_traffic_incidents(v); }
        if let Some(v) = self.traffic_emergencies { crate::agents::set_traffic_emergencies(v); }
        if let Some(v) = self.injury_fx { crate::agents::set_injury_fx(v); }
        if let Some(v) = self.crowd { crate::agents::CROWD.store(v, Relaxed); }
        if let Some(v) = self.people_groups { crate::agents::PEOPLE_GROUPS.store(v, Relaxed); }
        if let Some(v) = self.people_crosswalks { crate::agents::PEOPLE_CROSSWALKS.store(v, Relaxed); }
        if let Some(v) = self.people_windows { crate::agents::PEOPLE_WINDOWS.store(v, Relaxed); }
        if let Some(v) = self.people_stagger { crate::agents::PEOPLE_STAGGER.store(v, Relaxed); }
        if let Some(v) = self.people_evening { crate::agents::PEOPLE_EVENING.store(v, Relaxed); }
        if let Some(v) = self.people_space { eo_agents::feed::set_personal_space(v); }
        if let Some(v) = self.people_shading { eo_render::agents::set_people_shading(v); }
        if let Some(v) = self.people_bounce { eo_render::agents::set_people_bounce(v); }
        if let Some(v) = self.people_capsules { eo_render::agents::set_people_capsules(v); }
        if let Some(v) = self.people_lamps { eo_render::agents::set_people_lamps(v); }
        if let Some(v) = self.people_motion { eo_agents::motion::set_steady_heads(v); }
        if let Some(v) = self.people_idles { eo_agents::motion::set_more_idles(v); }
        if let Some(v) = self.people_gait { eo_agents::motion::set_realistic_gait(v); }
        if let Some(v) = self.hero_locomotion { eo_agents::hero_locomotion::set_enabled(v); }
        if let Some(v) = self.npc_hero_gait { eo_agents::npc_gait::set_enabled(v); }
        if let Some(v) = self.kit_relief { eo_kit::relief::set_enabled(v); }
        if let Some(v) = self.night_light { eo_sky::night::set_night_light(v); }
        if let Some(v) = self.window_glass { eo_render::hybrid_rooms::set_window_glass(v); }
        if let Some(v) = self.tree_crowns { eo_props::eztree::crown::set_tree_crowns_enabled(v); }
        if let Some(v) = self.subway_art { eo_landmarks::features::set_subway_art(v); }
        // `--subway`: the stations and the street's and terrain's openings over their stairwells
        // (as eo-server and main.rs set them), before any street world draws; not again when
        // `--subway` itself already set them.
        if let Some(v) = self.subway {
            if v != eo_landmarks::features::subway() || (v && eo_street::ground_openings().is_empty()) {
                eo_net::game::set_subway(v);
            }
        }
        if let Some(v) = self.ferry_architecture { eo_landmarks::features::set_ferry_architecture(v); }
        if let Some(v) = self.ferry_interior { eo_landmarks::features::set_ferry_interior(v); }
        if let Some(v) = self.transit_stops { eo_landmarks::features::set_transit_stops(v); }
        if let Some(v) = self.transit_stop_furniture { eo_landmarks::features::set_transit_stop_furniture(v); }
        if let Some(v) = self.corridor_plaza_arch { eo_landmarks::features::set_corridor_plaza_arch(v); }
        if let Some(v) = self.shop_depth { eo_landmarks::features::set_shop_depth(v); }
    }
}

/// A local install may opt in to the private coupe for ordinary game launches.
/// Keep explicit vehicles, scripted runs and other app modes independent of user settings.
fn startup_args(mut raw: Vec<String>, installed: impl FnOnce() -> bool) -> Vec<String> {
    if (!raw.is_empty() && !raw.iter().any(|s| s == "--play"))
        || raw.iter().any(|s| matches!(s.as_str(),
            "--bench" | "--connect" | "--tap-script" | "--no-render" | "--no-agents"
            | "--no-external" | "--no-local-coupe" | "--vehicle" | "--physics-location"
            | "--ride-bicycle" | "--drive-boat" | "--dive-site"))
        || crate::last_switch_in(&raw, "ride-train") == Some(true)
        || !installed()
    {
        return raw;
    }

    if raw.is_empty() {
        raw.push("--play".into());
    }
    // Prefix the preset so explicit detail, optics and material switches win.
    let preset = [
        "--vehicle", "local-coupe", "--vehicle-entry", "--vehicle-occupants",
        "--car-finish", "--coupe-optics", "--coupe-reflections", "--coupe-metallic",
        "--coupe-lens-glass", "--car-detail", "1",
    ];
    let mut args: Vec<_> = preset.into_iter().map(String::from).collect();
    if !raw.iter().any(|s| matches!(s.as_str(),
        "--spawn" | "--embarcadero" | "--spawn-subway" | "--beaver-house"
        | "--drive-golden-gate" | "--no-landmarks") || s.starts_with("--house-"))
    {
        args.push("--drive-golden-gate".into());
    }
    args.append(&mut raw);
    args
}

// Some Metal drivers cannot link the combined play shaders. A local
// installation can select the existing High tier without that extra bundle.
// Keep explicit choices, scripted runs and the shared play defaults intact.
fn apply_coupe_tier(raw: &mut Vec<String>) {
    if !raw.iter().any(|s| s == "--play")
        || !raw.windows(2).any(|w| w == ["--vehicle", "local-coupe"])
        || raw.iter().any(|s| matches!(s.as_str(), "--bench" | "--connect" | "--tap-script"
            | "--quality" | "--play-look" | "--no-local-coupe" | "--no-play-look"))
    {
        return;
    }
    let defaults = ["--no-play-look", "--quality", "high", "--stable-car-shadows",
        "--structures", "--tunnels", "--screen-gi", "--wet-surfaces"];
    raw.splice(0..0, defaults.into_iter().map(String::from));
}

pub(crate) fn local_drive_enabled() -> bool {
    if std::env::var("EO_AUTO_LOCAL_COUPE").as_deref() != Ok("1") {
        return false;
    }
    if eo_agents::library::local_coupe::workshop::available() { return true; }
    let installed = eo_agents::library::local_coupe::SET.root().is_some_and(|root| {
        root.join("coupe.glb").is_file() && root.join("coupe.provenance.json").is_file()
    });
    if !installed {
        eprintln!("Local coupe files missing. Using normal startup.");
    }
    installed
}

// The saved preference only affects local play. Explicit switches win.
fn enable_local_finishes(raw: &mut Vec<String>) {
    if !raw.iter().any(|s| s == "--play")
        || crate::last_switch_in(raw, "car-materials") == Some(false)
        || raw.iter().any(|s| matches!(s.as_str(), "--bench" | "--connect" | "--no-render" | "--no-agents"
            | "--no-vehicle-materials" | "--tap-script"))
    {
        return;
    }
    if !raw.iter().any(|s| matches!(s.as_str(), "--vehicle-materials" | "--vehicle-paint" | "--vehicle-instance")) {
        raw.insert(0, "--vehicle-materials".into());
    }
    for (on, off) in [
        ("--caliper-pbr", "--no-caliper-pbr"),
        ("--rotor-pbr", "--no-rotor-pbr"),
        ("--wheel-finish", "--no-wheel-finish"),
    ] {
        if !raw.iter().any(|s| s == on || s == off) {
            raw.insert(0, on.into());
        }
    }
}

fn enable_vehicle_workshop(raw: &mut Vec<String>, available: impl FnOnce() -> bool) {
    if raw.iter().any(|v| v == "--play")
        && crate::last_switch_in(raw, "car-materials") != Some(false)
        && !raw.iter().any(|v| matches!(v.as_str(), "--vehicle-workshop" | "--no-vehicle-workshop"
            | "--bench" | "--connect" | "--no-render" | "--no-agents" | "--no-external" | "--no-vehicle-materials"))
        && available()
    {
        raw.insert(0, "--vehicle-workshop".into());
    }
    if raw.iter().any(|s| s == "--vehicle-workshop")
        && !raw.iter().any(|s| matches!(s.as_str(), "--no-workshop-instruments" | "--workshop-instruments"))
    {
        raw.insert(0, "--workshop-instruments".into());
    }
    // Mirror glass needs a view beyond the screen. Use the existing near-car
    // scene rays, without sharing the low-resolution probe across the mirrors.
    if raw.windows(2).any(|pair| pair == ["--vehicle", "local-coupe"])
        && raw.iter().any(|s| s == "--vehicle-workshop")
        && raw.iter().any(|s| s == "--play")
        && !raw.iter().any(|s| matches!(s.as_str(), "--bench" | "--connect" | "--no-vehicle-workshop"
            | "--no-vehicle-materials" | "--no-car-rt" | "--no-glass-rt" | "--no-render" | "--no-agents"
            | "--no-car-materials" | "--tap-script"))
    {
        raw.splice(0..0, ["--rt-contact", "--car-rt", "--no-car-rt-maps"].map(String::from));
    }
}

/// The hook main.rs calls for interactive play and play benchmarks.
pub fn intercept(process_start: Instant) -> Option<Result<()>> {
    let mut raw = startup_args(std::env::args().skip(1).collect(), local_drive_enabled);
    // the cars' named finishes (silvered mirrors, hide, carpet, lit screens) are a play default:
    // without them a body shows its file's bare factors. The workshop's exports stay a choice.
    let finishes = std::env::var("EO_VEHICLE_MATERIALS");
    let workshop = raw.iter().any(|v| v == "--vehicle-workshop");
    if workshop || finishes.as_deref() != Ok("0") {
        enable_local_finishes(&mut raw);
    }
    if workshop || finishes.as_deref() == Ok("1") {
        enable_vehicle_workshop(&mut raw, eo_agents::library::local_coupe::workshop::available);
    }
    if std::env::var("EO_LOCAL_COUPE_TIER").as_deref() == Ok("high") {
        apply_coupe_tier(&mut raw);
    }
    if !raw.iter().any(|a| a == "--play") {
        return None;
    }
    apply_population_default(&mut raw);
    Some(prepare_play(&raw).and_then(|(args, opts, settings_apply)| {
        if opts.bench { bench(&args, &opts, process_start) } else { window::run(&args, &opts, &raw, settings_apply, process_start) }
    }))
}

pub(crate) struct TraceScene {
    pub wanted: bool,
    pub canopy: bool,
    pub underground: bool,
    pub emissive: bool,
}

pub(crate) fn trace_scene(args: &Args, raw: &[String]) -> TraceScene {
    let look = &args.look;
    let light = &look.lighting;
    let path = light.path_trace || light.pt_restir_di || light.sharc || light.restir_gi || light.pt_specular || light.pt_reference;
    let indirect = look.radiance_cache || path;
    let workshop = args.game.vehicle_workshop && eo_render::agents::car_rt() && look.car_materials > 0;
    TraceScene {
        wanted: workshop || light.rt_gi || light.rt_reflect || indirect || look.glass_rt || look.rt_shadows || look.restir_di,
        canopy: eo_render::rt_scene::rt_canopy_last_given(raw).unwrap_or(indirect),
        underground: eo_render::rt_scene::rt_underground_last_given(raw).unwrap_or(indirect || look.trace_authored),
        emissive: eo_render::rt_scene::rt_emissive_bounce_resolved(raw, indirect || light.rt_gi),
    }
}

fn apply_saved_settings(opts: &PlayOpts, raw: &[String]) -> bool {
    !opts.bench && !raw.iter().any(|a| a == "--no-settings-apply")
}

// An allowed editor still needs a socket in the environment to connect.
fn editor_options(opts: &PlayOpts, raw: &[String]) -> Option<bool> {
    (cfg!(unix) && !opts.bench && !raw.iter().any(|a| a == "--no-live-editor"))
        .then(|| !raw.iter().any(|a| a == "--no-hot-reload"))
}

// Offscreen pipeline checks need the same switch resolution as play before
// constructing the World and its renderer. They stop short of the window.
fn prepare_play(raw: &[String]) -> Result<(Args, PlayOpts, bool)> {
    parse_full(raw).and_then(|(mut args, opts, globals)| {
        let settings_apply = apply_saved_settings(&opts, raw);
        crate::startup::apply_street_setup(raw);
        eo_render::lawn_blades::set_lawn_mask_threads(crate::last_switch_in(raw, "lawn-mask-threads").unwrap_or(true));
        eo_render::lawn_blades::sward::set_lawn_mix_from_args(&raw);
        eo_render::lawn_blades::sward::set_lawn_kinds_from_args(&raw);
        eo_render::lawn_blades::sward::set_lawn_photoreal_from_args(&raw);
        eo_render::props_lib2::set_foliage_photoreal(eo_render::props_lib2::foliage_photoreal_in_args(&raw));
        eo_landmarks::ground_cover::set_corridor_grass_from_args(&raw);
        eo_props::vlog_street_props::set_from_args(&raw);
        eo_assets::street_props_4k::set_from_args(&raw);
        eo_render::front_yard::set_frontage_paths_from_args(&raw);
        eo_street::options::set_real_switchbacks_from_args(&raw);
        globals.apply();
        eo_agents::npc_live_motion::set_enabled(args.agents && args.npc.live_motion);
        eo_render::agents::set_npc_realism(args.agents && args.npc.realism);
        eo_water::tide::set_on(opts.real_tide);
        eo_water::tide::set_clock(eo_look::sun::day_of_year(), args.time_of_day);
        let mut before_settings = crate::switch_census::activation::values(&args, raw);
        before_settings.extend(play_options(&args, &opts, raw));
        if settings_apply {
            let stored = eo_ui::settings::default_path().map(|p| eo_ui::settings::Settings::load(&p)).unwrap_or_default();
            crate::ui::apply_play_settings(&stored, &raw, &mut args);
        } else if !opts.bench {
            crate::display::apply_settings(&mut args, &raw, &Default::default());
        }
        args.lighting_launch.refresh(&raw, &mut args.look);
        crate::switch_census::activation::record(&args, raw, before_settings, play_choices(&args, &opts, raw));
        args.lighting_launch.lumen.apply();
        // Play intercepts before the capture parser. Resolve the same survey
        // choices here, after the quality tier and stored settings have applied.
        if args.props2.photoreal_trees || args.props2.photoreal_impostors || args.props2.natural_leaves {
            crate::configure_survey_foliage(&args)?;
        }
        crate::props::ground_plants::apply(&args);
        eo_kit::typology::set_detail(args.kit_detail);
        eo_street::options::set_urban_curb_edges(args.urban_curb_edges);
        let trace = trace_scene(&args, raw);
        eo_render::rt_scene::set_wanted(trace.wanted);
        eo_render::rt_scene::set_rt_canopy(trace.canopy);
        eo_render::rt_scene::set_rt_underground(trace.underground);
        eo_render::rt_scene::set_rt_emissive_bounce(trace.emissive);
        eo_render::shade_fix::set_enabled(crate::quality::photoreal_shade_fix(&raw, args.look.photoreal)); // (`--shade-fix` / `--photoreal`) before any pipeline or the traced library
        eo_render::rt_match::set_from_args(&raw); // (`--rt-scene-match`) before the traced scene or the agents
        eo_render::hybrid_rooms::set_enabled(args.look.hybrid_rooms);
        eo_render::light_balance::set_enabled(crate::quality::photoreal_light_balance(&raw, args.look.photoreal)); // (`--light-balance` / `--photoreal`)
        Ok((args, opts, settings_apply))
    })
}

#[cfg(test)]
mod planet_draw;

/// main.rs's defaults (`parse_args`), field by field: `Args` has no Default.
fn base_args() -> Args {
    Args {
        lighting_launch: Default::default(),
        realtime_gi: false,
        unified_gi: false,
        game: Default::default(),
        interior_lighting: true,
        house_finishes: false,
        house_patina: false,
        house_furniture: false,
        house_photo: false,
        house_photo_lod: false,
        house_blender_bedroom: false,
        house_mission_roof: false,
        house_dining_light: false,
        house_downstairs_light: false,
        house_table_light: false,
        house_oak_finish: false,
        house_oak_joinery: false,
        house_floor_reflections: false,
        house_fitted_dining: false,
        house_fitted_finishes: false,
        house_kitchen_light: false,
        house_window_linen: false,
        house_street_garden: false,
        house_front_daylight: false,
        house_wall_daylight: false,
        house_window_optics: false,
        house_joinery_light: false,
        house_porch_lamp: false,
        house_fired_stoop: false,
        house_site_camera: false,
        house_dining_meter: false,
        house_glazing: true,
        beaver_house: false,
        golden_gate_park: false,
        capture_park: false,
        park_materials: false,
        park_trees: false,
        park_canopy: false,
        park_crown_views: false,
        park_ground_cover: false,
        park_habitat: false,
        park_margins: false,
        park_aerial_ground: false,
        park_polo_track: false,
        park_cycle_alignment: false,
        park_cycle_grade: false,
        park_cycle_verge: false,
        park_upper_track: false,
        park_upper_wear: false,
        park_verge_life: false,
        park_turf_fibres: false,
        park_polo_hedge: false,
        park_conservatory: false,
        park_flower_detail: false,
        park_bed_edges: false,
        park_bank_relief: false,
        park_bank_flowers: false,
        park_birds: false,
        water_life: false,
        beach_life: false,
        park_trails: false,
        park_lake_optics: false,
        park_widths: false,
        park_aaa_assets: false,
        bench: false,
        start_underwater: false,
        dive_site: None,
        underwater_habitats: false,
        cove_detail: false,
        floating_docks: true,
        citywide_lakes: true,
        black_point_intertidal: false,
        black_point_rockweed: false,
        cove_pile_contact: false,
        surface_start: false,
        quality: Default::default(),
        frames: 720,
        warmup: 60,
        width: 1920,
        height: 1080,
        msaa: 1,
        indirect_validation: true,
        split_finish: false,
        no_indirect_count: false,
        no_count_emulation: false,
        bounded_draws: false,
        shader_lab: false,
        lab_smoke: false,
        vsync: true,
        hdr: false,
        window_hdr: Default::default(),
        out_dir: None,
        label: None,
        capture: false,
        far: eo_render::camera::GAME_FAR_M,
        multiply: 1,
        check_budget: false,
        budget_ms: None,
        models: true,
        terrain_lod: true,
        cache_dir: None,
        no_cache: false,
        no_pbr_maps_cache: false,
        no_street_world_cache: false,
        shop_light_cache: true,
        no_structures_cache: false,
        no_lawn_blades_cache: false,
        stream_threads: 6,
        stream_radius: f32::INFINITY,
        segments: None,
        kit: true,
        kit_threads: 6,
        kit_split_materials: false,
        upload_budget: 4 << 20,
        kit_vertices: 16_000_000,
        kit_indices: 26_000_000,
        kit_objects: 32_768,
        kit_radii: eo_render::kit::KitRadii::default(),
        drive_frames: 3600,
        streets: true,
        // noon, default shadow quality.
        time_of_day: eo_render::look::DEFAULT_HOUR,
        look: Default::default(),
        agents: true, // agents
        crowd_walls: false,
        agent_density: 1,
        bicycle: false,
        vehicle_occupants: false,
        vehicle_entry: false,
        people_motions: true,
        sf_patrol_sedan: false,
        fleet_v4: false, // `--fleet-v4`
        studio_cars: false,
        fleet_v5: false,
        walk_in_vehicles: false,
        sf_city_bus: false,
        transit: Default::default(),
        lounge_motions: true, // `--no-lounge` turns off
        props: true, // props
        props2: Default::default(),
        boat_interiors: false,
        palm_leaflets: false,
        perf: Default::default(), // occlusion / hitch
        landmarks: true,          // landmarks
        landmarks2: true,
        structures: None, // `--structures` (quality::Switches)
        facade_clutter: 0, // `--facade-clutter` (quality::Switches)
        kit_detail: false, // `--kit-detail` (quality::Switches)
        urban_curb_edges: false, // `--urban-curb-edges` (quality::Switches)
        player_contact: false, // set by net.rs (`--connect`)
        landmark_access: true,
        car_detail: 0, // `--car-detail` (quality::Switches)
        play_globals: None, // set below for `--play` and `--play-look`
        geometry: Default::default(),
        npc: crate::quality::NpcLifeOptions::OFF,
        pigeons: false, // `--pigeons` (off; `--play-round3` turns it on in the play look)
        crows: false, // `--crows` (off, also in the play look)
        animal_sounds: true, // `--no-animal-sounds`
        metahuman_actor: None,
        metahuman_fit: None,
        metahuman_crowd: None,
        supermarket: false, // `--supermarket` (off; on in the play look)
        gas_station: false, // enabled by the play look
        aged_signs: true, // `--aged-signs` / `--no-aged-signs` (gated on `--gas-station`)
        site_driveways: true, // `--site-driveways` / `--no-site-driveways` (gated on `--gas-station`)
        audio_cues: false, // `--audio-cues` (off, also in the play look)
        light: Default::default(), // the critic-gated lighting switches: the play tier's (quality::Switches)
    }
}

/// Population policy belongs to the game launch, independently of graphics
/// tiers. Keep the plain timing harness on its reference settings. A play
/// look benchmark uses the same people as a player or a camera capture.
pub(crate) fn apply_population_default(raw: &mut Vec<String>) {
    if raw.iter().any(|s| matches!(s.as_str(), "--npc-daily" | "--no-npc-daily"))
        || (raw.iter().any(|s| s == "--bench") && !raw.iter().any(|s| s == "--play-look"))
    {
        return;
    }
    raw.insert(0, "--npc-daily".into());
}

pub(crate) fn daily_life_options(raw: &[String], a: &mut Args) {
    a.npc.daily = flag_default(raw, "--npc-daily", "--no-npc-daily", false);
    if !a.npc.daily { return; }
    let enabled = flag_default(raw, "--npc-life", "--no-npc-life", true);
    (a.npc.routines, a.npc.vehicles, a.npc.social, a.npc.props) = (enabled, enabled, enabled, enabled);
    a.water_life = flag_default(raw, "--water-life", "--no-water-life", enabled);
    a.vehicle_occupants = flag_default(raw, "--vehicle-occupants", "--no-vehicle-occupants", true);
    a.vehicle_entry = raw.iter().rev().find_map(|s| entry_switch(s)).unwrap_or(true);
}

fn entry_switch(word: &str) -> Option<bool> {
    match word {
        "--vehicle-entry" | "--car-door-animation" => Some(true),
        "--no-vehicle-entry" | "--no-car-door-animation" => Some(false),
        _ => None,
    }
}

/// The last explicit choice wins. Otherwise keep the mode's default.
pub(crate) fn flag_default(raw: &[String], on: &str, off: &str, default: bool) -> bool {
    raw.iter().rev().find(|a| *a == on || *a == off).map_or(default, |a| a == on)
}

/// Like `flag_default`, where either an individual sub-flag or its canonical group switch may override `default`.
pub(crate) fn group_flag_default(raw: &[String], on: &str, off: &str, g_on: &str, g_off: &str, default: bool) -> bool {
    raw.iter()
        .rev()
        .find(|a| *a == on || *a == off || *a == g_on || *a == g_off)
        .map_or(default, |a| a == on || a == g_on)
}

#[cfg(test)]
fn parse(raw: &[String]) -> Result<(Args, PlayOpts)> {
    parse_full(raw).map(|(a, o, _)| (a, o))
}

/// Construct the normal play world and collision provider without a window
/// or GPU. This fixture runs alone because the play globals are process-wide.
#[cfg(test)]
pub(crate) fn planet_world_for_test(
    raw: &[String],
) -> Result<(World, crate::planet::Options, Arc<eo_data::planet::Terrain>, CollisionWorld)> {
    let (args, opts, globals) = parse_full(raw)?;
    globals.apply();
    anyhow::ensure!(opts.planet.enabled(crate::fly::enabled()), "planet flight disabled");
    let world = load_world(&args)?;
    let terrain = Arc::new(eo_farshore::planet::terrain(&world.paths, world.farshore.clone())?);
    let (cw, _) = collision_world_in_region(
        &world, opts.collision_threads, args.landmark_access, Some(terrain.clone()),
    )?;
    Ok((world, opts.planet, terrain, cw))
}

#[cfg(test)]
pub(crate) fn planet_options_for_test(raw: &[String]) -> Result<crate::planet::Options> {
    parse_full(raw).map(|(_, opts, _)| opts.planet)
}

/// (tests) Whether this `--play` line starts the player at another place than the usual one.
#[cfg(test)]
pub(crate) fn starts_elsewhere_for_test(raw: &[String]) -> bool {
    let o = parse_full(raw).unwrap_or_else(|e| panic!("{raw:?}: {e:#}")).1;
    o.subway_spawn || o.beaver_spawn || o.gate_drive || o.dive.is_some() || o.spawn.is_some()
}

/// (tests) Whether `--play`'s parser takes this line.
#[cfg(test)]
pub(crate) fn parse_full_for_test(raw: &[String]) -> Result<()> {
    parse_full(raw).map(|_| ())
}

/// `parse_full`'s arguments (with the play look's globals in `Args::play_globals`), for the
/// switch registry's census (switches.rs).
pub(crate) fn parse_args(raw: &[String]) -> Result<Args> {
    parse_full(raw).map(|(a, ..)| a)
}

/// Fresh installation, without a private workshop or a saved profile.
pub(crate) fn look_by_default(raw: &[String], interactive_play: bool) -> bool {
    flag_default(raw, "--play-look", "--no-play-look", interactive_play)
}

/// Camera layers selected by the play look. Keep the bit and both parser
/// forms together so a launch report names the layer the shader receives.
pub(crate) const CAMERA_LAYERS: &[(&str, &str, u32)] = &[
    ("--camera-tone", "--no-camera-tone", eo_render::cine_post::CAM_BIT_TONE),
    ("--white-balance", "--no-white-balance", eo_render::cine_post::CAM_BIT_WB),
    ("--lens-halation", "--no-lens-halation", eo_render::cine_post::CAM_BIT_HALATION),
    ("--camera-sharpen", "--no-camera-sharpen", eo_render::cine_post::CAM_BIT_SHARPEN),
    ("--lens-flare", "--no-lens-flare", eo_render::cine_post::CAM_BIT_FLARE),
    ("--camera-resolve", "--no-camera-resolve", eo_render::cine_post::CAM_BIT_RESOLVE),
    ("--camera-print", "--no-camera-print", eo_render::cine_post::CAM_BIT_PRINT),
    // (the photo-library round, 2026-11-29: the owner's measured look by default) the
    // hue-preserving curve and the stills camera's day key
    ("--camera-hue", "--no-camera-hue", eo_render::cine_post::CAM_BIT_HUE),
    ("--photo-meter", "--no-photo-meter", eo_render::cine_post::CAM_BIT_METER),
    // (2026-12-01, matched against SF photographs) the balance set by the sunlit
    // surfaces' light, so one street's asphalt keeps one colour from frame to frame
    ("--wb-luma-weight", "--no-wb-luma-weight", eo_render::cine_post::CAM_BIT_WB_LUMA),
    // (2026-12-01, matched against SF photographs) a half-shaded street keeps its
    // sunlit asphalt where a sunlit street's is; the local exposure lifts the shade
    ("--sunlit-meter", "--no-sunlit-meter", eo_render::cine_post::CAM_BIT_SUNLIT),
    // (2026-12-01, matched against SF photographs) the shade's sky-blue cast half taken off
    ("--shade-balance", "--no-shade-balance", eo_render::cine_post::CAM_BIT_SHADE_BAL),
    // transient dark-to-light eye-adaptation glare (dazzling burst + decaying streak; auto-ON in play)
    ("--adapt-glare", "--no-adapt-glare", eo_render::cine_post::CAM_BIT_ADAPT_GLARE),
];

fn play_options(args: &Args, opts: &PlayOpts, raw: &[String]) -> crate::switch_census::activation::Values {
    let swim = opts.swim;
    let slow = !opts.bench && opts.render && eo_render::slow_spots::rule_from_args(raw).is_some();
    let fly = !opts.bench && crate::fly::enabled_in(raw);
    let solids = eo_player::solids::SolidOptions::from_args(raw);
    let kit = args.streets && args.kit;
    let coupe = opts.vehicle.model == VehicleModel::LocalCoupe;
    let editor = editor_options(opts, raw);
    [
        ("play", true),
        ("record-physics", opts.record_physics),
        ("replay-physics", opts.replay_physics.is_some()),
        ("settings-apply", apply_saved_settings(opts, raw)),
        ("live-editor", editor.is_some()),
        ("hot-reload", editor == Some(true)),
        ("street-near-ring", args.streets && crate::solids::street_near_ring_in(raw)),
        ("kit-prisms", kit && solids.prisms),
        ("kit-part-colliders", kit && solids.parts),
        ("landmark-colliders", args.landmarks && solids.landmarks),
        ("claimed-prism-swap", args.landmarks && solids.swap),
        ("prop-colliders", args.props && solids.props),
        ("local-coupe", coupe),
        ("coupe-panels", coupe && opts.coupe_panels),
        ("coupe-textures", coupe && opts.coupe_textures),
        ("real-time-clock", !opts.bench && opts.real_time_clock),
        ("fly-mode", fly), ("map-teleport", !opts.bench && crate::fly::map_teleport_in(raw)),
        ("clear-starter-parking", opts.clear_starter_parking),
        ("drive-boat", opts.boat_drive), ("drive-golden-gate", opts.gate_drive),
        ("spawn-subway", opts.spawn.is_none() && opts.subway_spawn),
        ("ride-train", opts.ride_train.is_some()),
        ("dive-site", !opts.bench && opts.dive.is_some()),
        ("smooth-curb-step", opts.smooth_curb_step), ("play-prefetch-materials", opts.prefetch_materials),
        ("player-focus", opts.walking_lens.focus), ("close-camera", opts.walking_lens.close),
        ("real-tide", opts.real_tide), ("water-forces", swim.rigid_bodies),
        ("water-physics", opts.real_tide && swim == eo_player::swim::SwimOptions::local_play()),
        ("swim-motion", swim.motion), ("swim-waves", swim.waves),
        ("swim-current", swim.current), ("swim-surge", swim.surge),
        ("swim-entry", swim.entry), ("swim-rocks", swim.rocks),
        ("slow-spots", slow), ("slow-spots-ms", slow && raw.iter().any(|s| s == "--slow-spots-ms")),
        ("head-bob", opts.head_bob.unwrap_or_default()),
        ("camera-feel", opts.camera_feel.on), ("camera-shake", opts.camera_feel.shaking()),
        ("house-eye-camera", opts.interior_eye), ("coupe-optics", opts.coupe_optics),
        ("contact-physics", opts.contact_physics), ("pedestrian-physics", opts.pedestrian_physics),
        ("dog-physics", opts.dog_physics), ("car-theft", opts.car_theft),
        ("npc-interact", opts.npc_interact),
    ].into_iter()
        .chain(opts.bench.then_some(("render", opts.render)))
        .chain(opts.planet.launch(raw, fly))
        .map(|(name, on)| (name.to_owned(), on)).collect()
}

fn play_choices(args: &Args, opts: &PlayOpts, raw: &[String]) -> crate::switch_census::activation::Choices {
    crate::switch_census::activation::Choices::new(args, raw, play_options(args, opts, raw), &[
        ("frames", serde_json::json!(opts.frames)),
        ("capture-every", serde_json::json!(opts.capture_every)),
        ("collision-threads", serde_json::json!(opts.collision_threads)),
    ])
}

pub(crate) fn census_start(raw: &mut Vec<String>) -> Result<(Args, crate::switch_census::activation::Choices)> {
    enable_local_finishes(raw);
    apply_population_default(raw);
    let (args, opts, _) = parse_full(raw)?;
    let choices = play_choices(&args, &opts, raw);
    Ok((args, choices))
}

/// (tests) `--play`'s `Args` for this line (quality.rs `light_switch_tests`).
#[cfg(test)]
pub(crate) fn parse_play_for_test(raw: &[String]) -> Result<Args> {
    parse_full(raw).map(|(a, _, _)| a)
}

fn parse_full(raw: &[String]) -> Result<(Args, PlayOpts, PlayGlobals)> {
    crate::agents::launch::local_defaults();
    let mut a = base_args();
    a.geometry = crate::cluster_scene::Geometry::from_args(raw, false);
    a.bicycle = raw.iter().any(|s| s == "--ride-bicycle")
        && !raw.iter().any(|s| matches!(s.as_str(), "--no-bicycle" | "--no-ride-bicycle"));
    a.boat_interiors = raw.iter().any(|s| s == "--boat-interiors")
        && !raw.iter().any(|s| s == "--no-boat-interiors");
    let mut g = PlayGlobals::default();
    let interactive_play = raw.iter().any(|s| s == "--play") && !raw.iter().any(|s| s == "--bench");
    // The play look: interactive play always, `--play --bench` only when `--play-look` asks
    // (so the walk/drive bench can time the frame the player sees).
    let look_defaults = look_by_default(raw, interactive_play);
    let mut o = PlayOpts { planet: Default::default(), walking_lens: walk_lens::WalkingLens::from_args(raw, look_defaults), coupe_panels: true, coupe_textures: true, coupe_optics: false, vehicle: VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }, clear_starter_parking: false, contact_physics: true, pedestrian_physics: false, dog_physics: true, npc_interact: false, car_theft: true, physics_location: None, gate_drive: false, boat_drive: false, bicycle_paint: eo_agents::hex_packed("#187d7b"), record_physics: false, replay_physics: None, dive: None, beaver_spawn: false, subway_spawn: false, ride_train: None, spawn: None, interior_eye: true, bench: false, frames: None, segments: None, render: true, collision_threads: 2, swim: eo_player::swim::SwimOptions::local_play(), real_tide: true, capture_every: None, smooth_curb_step: false, camera_feel: Default::default(), head_bob: None, real_time_clock: true, prefetch_materials: false };
    let mut tier = crate::quality::Switches::default(); // `--quality` and the lighting switches
    if look_defaults {
        play_tier(&mut tier)?;
        if !raw.iter().any(|s| s == "--no-measured-defaults") {
            o.camera_feel.on = true;
        }
    }
    let (mut screen_gi, mut wet_surfaces, mut signals) = (None::<bool>, None::<bool>, None::<bool>);
    let mut it = raw.iter();
    while let Some(s) = it.next() {
        if let Some(n) = crate::house_plans_switch(s, it.as_slice().first().map(String::as_str)) {
            it.by_ref().take(n).for_each(drop); // the plan id, if one was given
            continue;
        }
        if let Some(n) = tier.take(s, it.as_slice().first().map(String::as_str))? {
            it.by_ref().take(n).for_each(drop); // the value it took, if any
            continue;
        }
        if let Some(n) = crate::diagnostics::take(s, it.as_slice().first().map(String::as_str))? {
            it.by_ref().take(n).for_each(drop);
            continue;
        }
        if let Some(n) = a.game.take(s, it.as_slice().first().map(String::as_str))? {
            it.by_ref().take(n).for_each(drop); // (game_lane.rs) the game lane's switches
            continue;
        }
        if let Some(entry) = entry_switch(s) {
            a.vehicle_entry = entry;
            continue;
        }
        let mut val = || it.next().cloned().ok_or_else(|| anyhow!("{s} needs a value"));
        match s.as_str() {
            "--play" | "--play-look" | "--no-play-look" | "--ui" | "--no-settings-apply" => {}
            // Hosted stills use the same pack and feed controls as --shots.
            // Neither switch changes the live simulation or the play clock.
            "--sync-capture" | "--no-sync-capture" | "--capture-lock" | "--no-capture-lock" => {}
            "--play-prefetch-materials" | "--no-play-prefetch-materials" => {
                o.prefetch_materials = s == "--play-prefetch-materials";
            }
            "--switch-report" => {} // main.rs prints the `switch report:` line (switch_census.rs)
            "--vehicle" => o.vehicle.model = match val()?.as_str() {
                "local-coupe" => VehicleModel::LocalCoupe,
                name => VehicleModel::parse(name)?,
            },
            "--no-local-coupe" => {}
            "--no-coupe-panels" => o.coupe_panels = false,
            "--coupe-optics" => o.coupe_optics = true,
            "--no-coupe-optics" => o.coupe_optics = false,
            "--coupe-reflections" | "--no-coupe-reflections" => a.look.coupe_reflections = s == "--coupe-reflections",
            "--coupe-metallic" | "--no-coupe-metallic" => a.look.coupe_metallic = s == "--coupe-metallic",
            "--coupe-lens-glass" | "--no-coupe-lens-glass" => a.look.coupe_lens_glass = s == "--coupe-lens-glass",
            "--no-coupe-textures" => o.coupe_textures = false,
            "--cargo-kg" => o.vehicle.cargo_kg = val()?.parse()?,
            "--occupants-kg" => o.vehicle.occupants_kg = val()?.parse()?,
            "--drive-golden-gate" => o.gate_drive = true,
            "--ride-bicycle" | "--no-ride-bicycle" | "--no-bicycle" => {}
            "--bicycle-color" => o.bicycle_paint = eo_agents::bicycle::paint(&val()?)?,
            "--drive-boat" => o.boat_drive = true,
            "--embarcadero" | "--spawn-subway" => o.subway_spawn = true,
            "--ride-train" => o.ride_train = Some(train_view::line(&val()?)?),
            "--no-ride-train" => o.ride_train = None,
            "--no-embarcadero" | "--no-spawn-subway" => o.subway_spawn = false,
            "--spawn" => {
                let v: Vec<f64> = val()?.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
                anyhow::ensure!(v.len() == 2 || v.len() == 3, "--spawn expects X,Z or X,Z,YAW");
                o.spawn = Some([v[0], v[1], v.get(2).copied().unwrap_or(0.0)]);
            }
            "--walk-scoring" => a.look.cc0 |= eo_render::cc0::RUN_WALK_SCORING,
            "--no-walk-scoring" => a.look.cc0 &= !eo_render::cc0::RUN_WALK_SCORING,
            "--palm-leaflets" => a.palm_leaflets = true,
            "--no-palm-leaflets" => a.palm_leaflets = false,
            "--boat-interiors" | "--no-boat-interiors" => {}
            "--physics-location" => o.physics_location = Some(val()?.into()),
            "--pedestrian-physics" => o.pedestrian_physics = true,
            "--no-pedestrian-physics" => o.pedestrian_physics = false,
            "--dog-physics" => o.dog_physics = true,
            "--no-dog-physics" => o.dog_physics = false,
            // (`--npc-interact`; off by default) bumps, shoves and car theft; with the pedestrian
            // physics (a later `--no-pedestrian-physics` still wins).
            "--npc-daily" | "--no-npc-daily" => {}
            "--npc-interact" => {
                o.npc_interact = true;
                o.pedestrian_physics = true;
            }
            "--no-npc-interact" => o.npc_interact = false,
            "--car-theft" | "--no-car-theft" => o.car_theft = s == "--car-theft",
            "--clear-starter-parking" | "--no-clear-starter-parking" => o.clear_starter_parking = s == "--clear-starter-parking",
            "--contact-physics" => o.contact_physics = true,
            "--no-contact-physics" => o.contact_physics = false,
            "--record-physics" => o.record_physics = true,
            "--replay-physics" => o.replay_physics = Some(val()?.into()),
            "--vehicle-occupants" | "--no-vehicle-occupants" => a.vehicle_occupants = s == "--vehicle-occupants",
            "--house-eye-camera" => o.interior_eye = true,
            "--no-house-eye-camera" => o.interior_eye = false,
            "--golden-gate-park-all" => a.set_golden_gate_park_all(true),
            "--no-golden-gate-park-all" => a.set_golden_gate_park_all(false),
            "--golden-gate-park" => a.golden_gate_park = true,
            "--no-golden-gate-park" => a.golden_gate_park = false,
            "--park-widths" => a.park_widths = true,
            "--no-park-widths" => a.park_widths = false,
            "--park-aaa-assets" => a.park_aaa_assets = true,
            "--no-park-aaa-assets" => a.park_aaa_assets = false,
            "--park-lake-optics" => a.park_lake_optics = true,
            "--no-park-lake-optics" => a.park_lake_optics = false,
            "--park-trails" => a.park_trails = true,
            "--no-park-trails" => a.park_trails = false,
            "--park-bank-flowers" => a.park_bank_flowers = true,
            "--no-park-bank-flowers" => a.park_bank_flowers = false,
            "--park-bank-relief" => a.park_bank_relief = true,
            "--no-park-bank-relief" => a.park_bank_relief = false,
            "--park-bed-edges" => a.park_bed_edges = true,
            "--no-park-bed-edges" => a.park_bed_edges = false,
            "--park-flower-detail" => a.park_flower_detail = true,
            "--no-park-flower-detail" => a.park_flower_detail = false,
            "--park-birds" => a.park_birds = true,
            "--no-park-birds" => a.park_birds = false,
            "--park-conservatory" => a.park_conservatory = true,
            "--no-park-conservatory" => a.park_conservatory = false,
            "--park-margins" => a.park_margins = true,
            "--no-park-margins" => a.park_margins = false,
            "--park-aerial-ground" => a.park_aerial_ground = true,
            "--no-park-aerial-ground" => a.park_aerial_ground = false,
            "--park-polo-track" => a.park_polo_track = true,
            "--park-cycle-alignment" => a.park_cycle_alignment = true,
            "--park-cycle-grade" => a.park_cycle_grade = true,
            "--no-park-cycle-grade" => a.park_cycle_grade = false,
            "--no-park-cycle-alignment" => a.park_cycle_alignment = false,
            "--no-park-polo-track" => a.park_polo_track = false,
            "--park-cycle-verge" => a.park_cycle_verge = true,
            "--park-upper-track" => a.park_upper_track = true,
            "--park-verge-life" => a.park_verge_life = true,
            "--park-turf-fibres" => a.park_turf_fibres = true,
            "--no-park-verge-life" => a.park_verge_life = false,
            "--no-park-turf-fibres" => a.park_turf_fibres = false,
            "--park-upper-wear" => a.park_upper_wear = true,
            "--park-polo-hedge" => a.park_polo_hedge = true,
            "--no-park-polo-hedge" => a.park_polo_hedge = false,
            "--no-park-cycle-verge" => a.park_cycle_verge = false,
            "--no-park-upper-track" => a.park_upper_track = false,
            "--no-park-upper-wear" => a.park_upper_wear = false,
            "--park-habitat" => a.park_habitat = true,
            "--no-park-habitat" => a.park_habitat = false,
            "--park-ground-cover" => a.park_ground_cover = true,
            "--no-park-ground-cover" => a.park_ground_cover = false,
            "--park-crown-views" => a.park_crown_views = true,
            "--no-park-crown-views" => a.park_crown_views = false,
            "--park-canopy" => a.park_canopy = true,
            "--no-park-canopy" => a.park_canopy = false,
            "--park-trees" => a.park_trees = true,
            "--no-park-trees" => a.park_trees = false,
            "--park-materials" => a.park_materials = true,
            "--no-park-materials" => a.park_materials = false,
            "--beaver-house" => {
                a.beaver_house = true;
                o.beaver_spawn = true;
                if let Some(level) = it.as_slice().first().map(String::as_str) {
                    match level {
                        "basic" => {
                            it.next();
                        }
                        "furnished" => {
                            it.next();
                            a.house_finishes = true;
                            a.house_patina = true;
                            a.house_furniture = true;
                        }
                        "photo" => {
                            it.next();
                            a.house_finishes = true;
                            a.house_patina = true;
                            a.house_furniture = true;
                            a.house_photo = true;
                        }
                        "fitted" => {
                            it.next();
                            a.house_finishes = true;
                            a.house_patina = true;
                            a.house_furniture = true;
                            a.house_photo = true;
                            a.house_fitted_dining = true;
                            a.house_fitted_finishes = true;
                        }
                        _ => {}
                    }
                }
            }
            "--no-interior-lighting" => a.interior_lighting = false,
            "--house-finishes" => { a.house_finishes = true; o.beaver_spawn = true; }
            "--house-patina" => { a.house_finishes = true; a.house_patina = true; o.beaver_spawn = true; }
            "--no-house-patina" => { a.house_patina = false; a.house_furniture = false; a.house_photo = false; }
            "--house-furniture" => { a.beaver_house = true; a.house_finishes = true; a.house_patina = true; a.house_furniture = true; o.beaver_spawn = true; }
            "--no-house-furniture" => { a.house_furniture = false; a.house_photo = false; }
            "--house-photo" => { a.beaver_house = true; a.house_finishes = true; a.house_patina = true; a.house_furniture = true; a.house_photo = true; o.beaver_spawn = true; }
            "--no-house-photo" => a.house_photo = false,
            "--house-blender-bedroom" | "--house-mission-roof" | "--house-dining-light" | "--house-downstairs-light" | "--house-table-light" | "--house-oak-finish" | "--house-oak-joinery" | "--house-floor-reflections" | "--house-dining-meter" | "--house-fitted-dining" | "--house-fitted-finishes" | "--house-kitchen-light" | "--house-window-linen" | "--house-street-garden" | "--house-front-daylight" | "--house-wall-daylight" | "--house-site-camera" | "--house-window-optics" | "--house-joinery-light" | "--house-porch-lamp" | "--house-fired-stoop" => {
                a.beaver_house = true;
                o.beaver_spawn = true;
                a.house_finishes = true;
                a.house_patina = true;
                a.house_furniture = true;
                a.house_photo = true;
                match s.as_str() {
                    "--house-dining-light" => a.house_dining_light = true,
                    "--house-downstairs-light" => a.house_downstairs_light = true,
                    "--house-table-light" => a.house_table_light = true,
                    "--house-street-garden" => a.house_street_garden = true,
                    "--house-site-camera" => a.house_site_camera = true,
                    "--house-porch-lamp" => a.house_porch_lamp = true,
                    "--house-fired-stoop" => a.house_fired_stoop = true,
                    "--house-joinery-light" => a.house_joinery_light = true,
                    "--house-window-optics" => a.house_window_optics = true,
                    "--house-wall-daylight" => a.house_wall_daylight = true,
                    "--house-front-daylight" => { a.house_street_garden = true; a.house_front_daylight = true; }
                    "--house-window-linen" => { a.house_fitted_dining = true; a.house_window_linen = true; }
                    "--house-kitchen-light" => { a.house_fitted_dining = true; a.house_kitchen_light = true; }
                    "--house-fitted-finishes" => { a.house_fitted_dining = true; a.house_fitted_finishes = true; }
                    "--house-fitted-dining" => a.house_fitted_dining = true,
                    "--house-oak-finish" => a.house_oak_finish = true,
                    "--house-dining-meter" => a.house_dining_meter = true,
                    "--house-floor-reflections" => a.house_floor_reflections = true,
                    "--house-oak-joinery" => a.house_oak_joinery = true,
                    "--house-mission-roof" => a.house_mission_roof = true,
                    _ => a.house_blender_bedroom = true,
                }
            }
            "--no-house-dining-light" => a.house_dining_light = false,
            "--no-house-downstairs-light" => a.house_downstairs_light = false,
            "--no-house-table-light" => a.house_table_light = false,
            "--no-house-fitted-finishes" => a.house_fitted_finishes = false,
            "--no-house-street-garden" => a.house_street_garden = false,
            "--no-house-site-camera" => a.house_site_camera = false,
            "--no-house-porch-lamp" => a.house_porch_lamp = false,
            "--no-house-fired-stoop" => a.house_fired_stoop = false,
            "--no-house-joinery-light" => a.house_joinery_light = false,
            "--no-house-window-optics" => a.house_window_optics = false,
            "--no-house-wall-daylight" => a.house_wall_daylight = false,
            "--no-house-front-daylight" => a.house_front_daylight = false,
            "--no-house-window-linen" => a.house_window_linen = false,
            "--no-house-kitchen-light" => a.house_kitchen_light = false,
            "--no-house-fitted-dining" => a.house_fitted_dining = false,
            "--no-house-oak-finish" => a.house_oak_finish = false,
            "--no-house-dining-meter" => a.house_dining_meter = false,
            "--no-house-floor-reflections" => a.house_floor_reflections = false,
            "--no-house-oak-joinery" => a.house_oak_joinery = false,
            "--no-house-mission-roof" => a.house_mission_roof = false,
            "--no-house-blender-bedroom" => a.house_blender_bedroom = false,
            "--house-photo-lod" => a.house_photo_lod = true,
            "--no-house-photo-lod" => a.house_photo_lod = false,
            "--no-house-glazing" => a.house_glazing = false,
            "--no-house-finishes" => a.house_finishes = false,
            "--no-beaver-house" => {
                a.beaver_house = false;
                a.house_finishes = false;
                a.house_patina = false;
                a.house_furniture = false;
                a.house_photo = false;
                a.house_fitted_dining = false;
                a.house_fitted_finishes = false;
            }
            "--bench" => o.bench = true,
            "--capture" => a.capture = true,
            "--check-max" => a.perf.check_max = true,
            "--frames" => o.frames = Some(val()?.parse()?),
            "--warmup" => a.warmup = val()?.parse()?,
            "--segments" => {
                anyhow::ensure!(o.segments.is_none(), "specify --segments once as a comma-separated list");
                o.segments = Some(val()?.split(',').map(|s| s.trim().to_string()).collect());
            }
            "--no-render" => o.render = false,
            "--no-sky" | "--no-cc0" | "--no-farshore" => {} // shared look and terrain readers
            "--no-ssr" => a.look.sky.ssr = false,
            "--no-contact-shadows" => a.look.sky.contact = false,
            "--collision-threads" => o.collision_threads = val()?.parse::<usize>()?.max(1),
            "--blender-camera" => a.look.blender_camera = true,
            "--no-blender-camera" => a.look.blender_camera = false,
            "--stable-car-shadows" | "--no-stable-car-shadows" => a.look.stable_car_shadows = s == "--stable-car-shadows",
            "--virtual-shadow-maps" | "--no-virtual-shadow-maps" => a.look.virtual_shadow_maps = s == "--virtual-shadow-maps",
            "--vsm-compact-receivers" | "--no-vsm-compact-receivers" => a.look.vsm_compact_receivers = s == "--vsm-compact-receivers",
            "--wheel-finish" | "--no-wheel-finish" => a.look.wheel_finish = s == "--wheel-finish",
            "--rotor-pbr" | "--no-rotor-pbr" => a.look.rotor_pbr = s == "--rotor-pbr",
            "--caliper-pbr" | "--no-caliper-pbr" => a.look.caliper_pbr = s == "--caliper-pbr",
            "--rail-lighting" | "--no-rail-lighting" => a.look.rail_lighting = s == "--rail-lighting",
            "--rail-finish" | "--no-rail-finish" => a.look.rail_finish = s == "--rail-finish",
            "--liquid-physics" | "--no-liquid-physics" => a.look.liquid_physics = s == "--liquid-physics",
            "--water-profiles" | "--no-water-profiles" => a.look.water_profiles = s == "--water-profiles",
            "--water-life" | "--no-water-life" => a.water_life = s == "--water-life",
            "--beach-life" | "--no-beach-life" => a.beach_life = s == "--beach-life",
            "--clear-water" | "--no-clear-water" => a.look.clear_water = s == "--clear-water",
            "--water-waves" | "--no-water-waves" => a.look.water_waves = s == "--water-waves",
            "--wave-optics" | "--no-wave-optics" => a.look.wave_optics = s == "--wave-optics",
            "--liquid-micro" | "--no-liquid-micro" => a.look.liquid_micro = s == "--liquid-micro",
            s if crate::environment_options::water_surface(s, &mut a.look.water_features, false) => {}
            "--water-gi" => a.look.water_features |= eo_render::water::FEAT_WATER_GI,
            "--no-water-gi" => a.look.water_features &= !eo_render::water::FEAT_WATER_GI,
            "--water-bubbles" => a.look.water_features |= eo_render::water::FEAT_BUBBLES,
            "--no-water-bubbles" => a.look.water_features &= !eo_render::water::FEAT_BUBBLES,
            "--water-ppr" => a.look.water_features |= eo_render::water::FEAT_PPR,
            "--no-water-ppr" => a.look.water_features &= !eo_render::water::FEAT_PPR,
            "--aerial-ocean" => a.look.water_features |= eo_render::water::FEAT_AERIAL_OCEAN,
            "--no-aerial-ocean" => a.look.water_features &= !eo_render::water::FEAT_AERIAL_OCEAN,
            "--dive-site" => o.dive = Some(val()?.to_string()),
            // Local play and its scripted routes share one set of defaults. Last switch wins.
            arg if eo_water::transport::is_switch(arg) => {}
            "--water-physics" | "--no-water-physics" => {
                o.real_tide = s == "--water-physics";
                o.swim = if o.real_tide { eo_player::swim::SwimOptions::local_play() } else { Default::default() };
            }
            "--real-tide" | "--no-real-tide" => o.real_tide = s == "--real-tide",
            "--water-forces" | "--no-water-forces" => o.swim.rigid_bodies = s == "--water-forces",
            "--swim-motion" | "--no-swim-motion" => o.swim.motion = s == "--swim-motion",
            "--swim-waves" | "--no-swim-waves" => o.swim.waves = s == "--swim-waves",
            "--swim-current" | "--no-swim-current" => o.swim.current = s == "--swim-current",
            "--swim-surge" | "--no-swim-surge" => o.swim.surge = s == "--swim-surge",
            "--swim-entry" | "--no-swim-entry" => o.swim.entry = s == "--swim-entry",
            "--swim-rocks" | "--no-swim-rocks" => o.swim.rocks = s == "--swim-rocks",
            "--capture-every" => o.capture_every = Some(val()?.parse::<usize>()?.max(1)),
            "--floating-docks" => a.floating_docks = true,
            "--no-floating-docks" => a.floating_docks = false,
            "--citywide-lakes" => a.citywide_lakes = true,
            "--no-citywide-lakes" => a.citywide_lakes = false,
            // canonical group 20: coastal & underwater habitats (`--underwater-habitats` / `--no-underwater-habitats`)
            "--underwater-habitats" => a.underwater_habitats = true,
            "--no-underwater-habitats" => a.underwater_habitats = false,
            // canonical group 3: volumetric clouds (`--volumetric-clouds` / `--no-volumetric-clouds`)
            "--volumetric-clouds" | "--no-volumetric-clouds" => {
                let on = s == "--volumetric-clouds";
                a.look.sky.volumetric_clouds = on;
                a.look.sky.cloud_depth_haze = on;
                if on {
                    a.look.sky.clouds = true;
                    a.look.sky.cloud_shadows = true;
                }
            }
            // canonical group 4: weather FX & rain (`--weather-fx` / `--no-weather-fx`)
            "--weather-fx" | "--no-weather-fx" => a.look.sky.weather_fx = s == "--weather-fx",
            "--continuous-weather" | "--no-continuous-weather" => a.look.sky.continuous_weather = s == "--continuous-weather",
            "--fair-cumulus" => a.look.sky.fair_cumulus = true,
            "--no-fair-cumulus" => a.look.sky.fair_cumulus = false,
            "--sky-ground-light" => a.look.sky.sky_ground_light = true,
            "--no-sky-ground-light" => a.look.sky.sky_ground_light = false,
            "--haze-medium" => a.look.sky.haze_medium = true,
            "--no-haze-medium" => a.look.sky.haze_medium = false,
            "--far-haze" | "--no-far-haze" => a.look.far_haze = s == "--far-haze",
            "--far-filter" | "--no-far-filter" => a.look.far_filter = s == "--far-filter",
            // every glass path on one pane model (off everywhere; eo-render `LookOptions::pane_grid`)
            "--pane-grid" | "--no-pane-grid" => a.look.pane_grid = s == "--pane-grid",
            "--rt-leaf-shadows" | "--no-rt-leaf-shadows" => a.look.rt_leaf_shadows = s == "--rt-leaf-shadows",
            "--rt-wind-leaf-shadows" | "--no-rt-wind-leaf-shadows" => a.look.rt_wind_leaf_shadows = s == "--rt-wind-leaf-shadows",
            "--foliage-velocity" | "--no-foliage-velocity" => a.look.foliage_velocity = s == "--foliage-velocity",
            // the night's windows (off unless asked, not in the play look; eo-render
            // `LookOptions::shop_luminance`, `LookOptions::lit_windows`)
            "--shop-luminance" | "--no-shop-luminance" => a.look.shop_luminance = s == "--shop-luminance",
            "--lit-windows" | "--no-lit-windows" => a.look.lit_windows = s == "--lit-windows",
            "--deck-sun" => a.look.sky.deck_sun = true,
            "--no-deck-sun" => a.look.sky.deck_sun = false,
            "--ground-light" => a.look.sky.ground_light = true,
            "--no-ground-light" => a.look.sky.ground_light = false,
            "--cloud-fringe" => a.look.sky.cloud_fringe = true,
            "--no-cloud-fringe" => a.look.sky.cloud_fringe = false,
            "--cloud-sculpt" => a.look.sky.cloud_sculpt = true,
            "--no-cloud-sculpt" => a.look.sky.cloud_sculpt = false,
            "--cloud-lab" => a.look.sky.cloud_lab = true,
            "--no-cloud-lab" => a.look.sky.cloud_lab = false,
            "--spectral-sky" => a.look.sky.spectral_sky = true,
            "--no-spectral-sky" => a.look.sky.spectral_sky = false,
            "--photo-tonemap" => a.look.photo_tonemap = true,
            "--no-photo-tonemap" => a.look.photo_tonemap = false,
            "--hyper-tonemap" => a.look.hyper_tonemap = true,
            "--no-hyper-tonemap" => a.look.hyper_tonemap = false,
            "--natural-grade" | "--no-natural-grade" => a.look.natural_grade = s == "--natural-grade",
            "--neutral-sun-key" | "--no-neutral-sun-key" => a.look.neutral_sun_key = s == "--neutral-sun-key",
            "--scene-tonemap" | "--no-scene-tonemap" => a.look.scene_tonemap = s == "--scene-tonemap",
            "--weather" => {
                let v = val()?;
                a.look.sky.weather = match v.as_str() {
                    "schedule" | "auto" => eo_render::sky::WeatherMode::Schedule,
                    k => eo_render::sky::WeatherMode::Preset(eo_sky::Kind::parse(k).ok_or_else(|| anyhow!("--weather clear|marine|overcast|fog|drizzle|light-rain|sun-rain|rain|heavy-rain|storm|damp|schedule, not {k}"))?),
                };
            }
            "--weather-seed" => a.look.sky.seed = val()?.parse()?,
            "--world-time" => a.look.sky.world_time_s = val()?.parse()?,
            "--time-of-day" | "--time" => a.time_of_day = val()?.parse()?,
            "--sky-quality" => {
                a.look.sky.quality = match val()?.as_str() {
                    "low" => 0,
                    "high" => 2,
                    _ => 1,
                };
            }
            // canonical group 7: physical atmosphere (`--phys-sky` / `--no-phys-sky`)
            "--phys-sky" | "--no-phys-sky" => {
                let on = s == "--phys-sky";
                a.look.sky.phys_sky = on;
                a.look.sky.ap_lut = on;
                a.look.sky.atmosphere = on;
                a.look.sky.sky_vis = on;
            }
            // canonical group 10: bridge architectural detail
            "--bridge-detail" | "--no-bridge-detail" => {} // read by `crate::bridge_detail`
            "--width" => a.width = val()?.parse()?,
            "--height" => a.height = val()?.parse()?,
            "--msaa" => a.msaa = val()?.parse()?,
            "--leaf-diag" => a.props2.veg.leaf_diag = crate::props::VegSwitches::parse_leaf_diag(&val()?)?, // (the vegetation programme's debug path)
            "--no-vsync" => a.vsync = false,
            "--hdr" => a.hdr = true,
            "--no-hdr" => a.hdr = false,
            "--pavement-distress" | "--no-pavement-distress" | "--sf-street-profiles" | "--no-sf-street-profiles" => {}
            "--out" => a.out_dir = Some(val()?.into()),
            "--cache" => a.cache_dir = Some(val()?.into()),
            "--no-cache" => a.no_cache = true,
            "--no-pbr-maps-cache" => a.no_pbr_maps_cache = true,
            "--pbr-maps-cache" => a.no_pbr_maps_cache = false,
            "--no-street-world-cache" => a.no_street_world_cache = true,
            "--no-shop-light-cache" => a.shop_light_cache = false,
            "--no-structures-cache" => a.no_structures_cache = true,
            "--no-lawn-blades-cache" => a.no_lawn_blades_cache = true,
            "--no-lawn-mask-threads" | "--lawn-mask-threads" => {} // applied by prepare_play
            "--no-kit" => a.kit = false,
            "--no-models" => a.models = false,
            "--no-streets" => a.streets = false,
            "--no-landmarks" => a.landmarks = false,
            "--no-landmarks2" => a.landmarks2 = false,
            "--no-water" => a.look.water = false,
            "--no-gg2-camera" | "--no-camera-look" | "--no-scene-meter" | "--no-lamp-photocell" => {}
            s if eo_look::season::SWITCHES.contains(&s) => {}
            "--no-gg2-ground" => {}
            s if s.strip_prefix("--no-").is_some_and(|k| eo_landmarks::features::SHORE_GROUND_SWITCHES.contains(&k)) => {}
            "--no-gg3-perf" | "--no-draw-ranges" => {}
            s if s == eo_render::sky::UndergroundCull::SWITCH => {}
            "--no-pavement-repairs" => {} // main selects the geometry before loading the world
            "--gutter-pan" | "--no-gutter-pan" => {} // main selects the gutter geometry before loading the world
            "--no-osm-way-tags" => {} // main turns the OSM road table off before loading the world
            "--no-agents" => a.agents = false, // agents
            "--no-audio" | "--audio-null" => {} // read by audio::AudioRuntime::start
            "--no-photo-mode" => {} // read by photo.rs (`--no-dof` is handled by quality::Switches + photo.rs)
            "--planet" => o.planet.on = true,
            "--planet-lumen" | "--no-planet-lumen" => o.planet.lumen = s == "--planet-lumen",
            "--planet-clusters" | "--no-planet-clusters" => o.planet.clusters = s == "--planet-clusters",
            "--planet-surface-detail" | "--no-planet-surface-detail" => o.planet.surface_detail = s == "--planet-surface-detail",
            "--planet-ground-albedo" | "--no-planet-ground-albedo" => {}
            "--planet-trace-finishes" | "--no-planet-trace-finishes" => {}
            "--planet-cover" | "--no-planet-cover" => o.planet.cover = s == "--planet-cover",
            "--planet-parking" | "--no-planet-parking" => o.planet.parking = s == "--planet-parking",
            "--planet-turf" | "--no-planet-turf" => o.planet.turf = s == "--planet-turf",
            "--planet-footways" | "--no-planet-footways" => o.planet.footways = s == "--planet-footways",
            "--planet-furniture" | "--no-planet-furniture" => o.planet.furniture = s == "--planet-furniture",
            "--planet-trees" | "--no-planet-trees" => o.planet.trees = s == "--planet-trees",
            "--no-planet" => o.planet.off = true,
            "--no-planet-cache" => o.planet.no_cache = true,
            "--planet-at" => o.planet.start = Some(crate::planet::parse_pos(&val()?)?),
            "--planet-package" => o.planet.add_package(val()?.into()),
            "--no-planet-package" => o.planet.package_off = true,
            "--no-fly-mode" | "--no-map-teleport" => {} // read by fly.rs
            s if eo_data::drive_next::is_flag(s) => {} // the DRIVE switches, after the loop (drive_switches.rs)
            "--sf-patrol-sedan" | "--no-sf-patrol-sedan" => a.sf_patrol_sedan = s == "--sf-patrol-sedan", // the new patrol sedan (on in the play look)
            "--fleet-v4" | "--no-fleet-v4" => a.fleet_v4 = s == "--fleet-v4", // the fleet-v4 car bodies (off by default)
            "--studio-cars" | "--no-studio-cars" => a.studio_cars = s == "--studio-cars",
            "--fleet-v5" | "--no-fleet-v5" => a.fleet_v5 = s == "--fleet-v5", // the next road cars (on in the play look)
            "--walk-in-vehicles" | "--no-walk-in-vehicles" => a.walk_in_vehicles = s == "--walk-in-vehicles", // walk into the city bus (on in the play look)
            "--sf-city-bus" | "--no-sf-city-bus" => a.sf_city_bus = crate::sf_city_bus(s)?, // the new city bus (on in the play look)
            s if a.transit.parse(s, &mut val)? => {}
            "--lounge" | "--no-lounge" => a.lounge_motions = s == "--lounge", // ground-lounging loops & controls (on by default)
            "--no-props" => a.props = false, // props
            // canonical group 21: walkable landmark decks (`--landmark-access` / `--no-landmark-access`)
            "--landmark-access" => a.landmark_access = true,
            "--no-landmark-access" => a.landmark_access = false,
            // canonical group 14: traffic signals & furniture (`--signals` / `--no-signals`)
            "--signals" | "--no-signals" => {
                let on = s == "--signals";
                signals = Some(on);
                a.set_signals(on);
            }
            s if a.props2.parse_flag(s) => {}
            "--no-thread-priority" => a.perf.thread_priority = false, // hitch
            "--no-submit-pacing" => a.perf.submit_pacing = false,
            "--split-finish" | "--no-split-finish" => a.split_finish = s == "--split-finish",
            "--indirect-validation" | "--no-indirect-validation" => a.indirect_validation = s == "--indirect-validation",
            // (`--no-steer-slew`: the raw rack angle) the player car's front wheels at a road wheel's pace (agents.rs `steer_follow`)
            "--steer-slew" | "--no-steer-slew" => crate::agents::STEER_SLEW.store(s == "--steer-slew", std::sync::atomic::Ordering::Relaxed),
            // (`--no-motion-interp`: the newest whole step, as before) the movers at the display time (agents.rs `AGENT_INTERP`, `PLAYER_INTERP`)
            "--motion-interp" | "--no-motion-interp" | "--agent-interp" | "--no-agent-interp" | "--player-interp" | "--no-player-interp" => crate::agents::set_motion_interp(s),
            "--no-occlusion" => a.perf.occlusion = false,           // occlusion
            "--no-view-detail" => a.perf.view_detail.enabled = false,
            "--agent-density" => a.agent_density = val()?.parse::<u32>()?.clamp(1, 64),
            // read by main's `groundscale_flags`.
            "--ground-scale" | "--height-scale" | "--people-scale" | "--vehicle-scale" => {
                val()?;
            }
            "--low-camera" | "--default-camera" => {}
            "--close-camera" | "--no-close-camera" | "--player-focus" | "--no-player-focus" => {} // WalkingLens::from_args
            s if crate::ROAD_REVIEW_SWITCHES.contains(&s) => {}
            "--no-surveyed-junction" | "--no-driveway-groups" | "--driveway-groups"
            | "--no-load-tile-hold" | "--load-tile-hold" | eo_structures::NO_JOIN_WARM_SWITCH
            | eo_structures::NO_FIRST_SOLVE_WARM_SWITCH => {}
            s if crate::SURFACE_OVERRIDES.contains(&s) => {}
            s if crate::site_options::SWITCHES.contains(&s) => {}
            s if crate::models::street_detail_switch(s) => {}
            // canonical groups 18 & 26: rear yards and distant tree crowns (applied in `roofs_flags` / `PlayGlobals`),
            // plus `--species-lod` (applied in `roofs_flags`).
            "--yard-detail" | "--no-yard-detail" => g.yard_detail = Some(s == "--yard-detail"),
            "--tree-crowns" | "--no-tree-crowns" | "--species-lod" | "--no-species-lod" => {}
            s if crate::environment_options::local(s) => {}
            s if eo_landmarks::vegetation::GG3_SWITCHES.contains(&s) || eo_landmarks::flora::FLORA_SWITCHES.contains(&s) => {}
            s if eo_landmarks::vegetation::GRASS2_SWITCHES.contains(&s) || eo_landmarks::vegetation::GRASS3_SWITCHES.contains(&s) => {} // read by its crate (the grass passes)
            s if eo_landmarks::vegetation::PLANT_DETAIL_SWITCHES.contains(&s) => {} // read by its crate (the near-plant detail pass)
            "--open-scrub" => {} // read by eo-render (vegetation_models::open_scrub)
            "--sward-light" | "--no-sward-light" => {} // read by eo-render (lawn_blades_sward_light.rs)
            "--one-lawn" | "--no-one-lawn" => {} // read by eo-render (one_lawn.rs)
            s if eo_render::props_leaf_vein::SWITCHES.contains(&s) => {} // read by its crate (the leaves' venation programs)
            s if s == eo_landmarks::park_verge_life::NO_SWARD_PARK_MAP_SWITCH => {} // read by its crate (with --turf-sward, the park's open lawn in the sward's lawn map)
            // a timing switch of the free camera's bench (main.rs); never in play
            "--one-cascade" => anyhow::bail!("--one-cascade is bench-only (eo-app --bench), never in play"),
            "--no-aerial-ground" => {} // read by eo-render (aerial_ground.rs)
            "--no-deck-ground" => {} // read by eo-data (decks.rs)
            "--no-real-stature" => {} // read by eo-data (stature.rs)
            "--no-hill-outcrops" => {} // read by eo-landmarks (rocks/hills.rs)
            "--no-outcrop-cache" => {} // read by eo-landmarks (rocks/outcrop_cache.rs)
            eo_landmarks::palace::SWITCH | eo_landmarks::palace::CACHE_SWITCH | eo_landmarks::palace::CINEMATIC | eo_landmarks::palace::NO_CINEMATIC
            | eo_landmarks::palace::GARDEN | eo_landmarks::palace::NO_GARDEN
            | eo_landmarks::palace::EVENT_HALL | eo_landmarks::palace::NO_EVENT_HALL | eo_landmarks::palace::NO_APPROACH
            | eo_landmarks::palace::VERGE | eo_landmarks::palace::NO_VERGE => {} // read by eo-landmarks
            eo_render::landmarks::PALACE_LAWN_LAYERS | eo_render::landmarks::NO_PALACE_LAWN_LAYERS => {} // read by eo-render
            eo_render::landmarks::PALACE_TURF_COVER | eo_render::landmarks::NO_PALACE_TURF_COVER => {} // read by eo-render
            eo_render::cine_post::SURFACES | eo_render::cine_post::NO_SURFACES => {} // read by eo-render
            "--no-dolores-park" | "--no-dolores-landmarks" | "--no-dolores-foliage" | "--no-lawn-blades" | "--no-dolores-life" | "--dolores-optics" | "--no-dolores-optics" => {} // read by their crates (Mission Dolores Park 1:1)
            "--no-embarcadero-detail" => {} // read by eo-landmarks (embarcadero_detail.rs) & eo-props (embarcadero_props.rs)
            "--market-street-detail" | "--no-market-street-detail" | "--no-market-street-detail-cache" => {} // read by eo-landmarks & eo-props (Market Street 1:1 corridor)
            "--stockton-tunnel" | "--no-stockton-tunnel" => {} // read by eo-structures, eo-landmarks, eo-props, eo-kit & eo-app (Stockton Tunnel 1:1 corridor)
            "--fillmore-geary-detail" | "--no-fillmore-geary-detail" | "--no-fillmore-geary-detail-cache" => {} // read by eo-landmarks (Fillmore St Bridge & Geary Blvd Underpass 1:1)
            "--underpass-bridge-fix" | "--no-underpass-bridge-fix" => {} // read by eo-structures & eo-street (grade-separated bridge/underpass geometry fix)
            "--no-russian-hill-detail" | "--no-russian-hill-detail-cache" => {} // read by eo-landmarks (russian_hill_detail.rs)
            "--no-filbert-steps" | "--no-filbert-steps-cache" => {} // read by eo-landmarks (filbert_steps.rs)
            "--corridor-life" | "--no-corridor-life" => {} // read by eo-agents & eo-app (corridor_life.rs)
            s if s == eo_landmarks::vegetation::DOLORES_PALM_RECORDS_SWITCH => {} // read by its crates (the Dolores palm rows as their records give them)
            "--no-city-canopy-trees" => {} // read by props/vegetation.rs (park_tree_canopy_ok)
            "--no-lidar-trees" => {} // read by props/lidar_trees.rs
            s if eo_render::shade_fix::SWITCHES.contains(&s) => {} // read by its crate (`--shade-fix`)
            s if eo_render::rt_scene::RT_CANOPY_SWITCHES.contains(&s) => {} // read by its crate (`--rt-canopy` / `--no-rt-canopy`)
            s if eo_render::rt_scene::RT_UNDERGROUND_SWITCHES.contains(&s) => {} // read by its crate (`--rt-underground` / `--no-rt-underground`)
            s if eo_render::rt_scene::RT_EMISSIVE_BOUNCE_SWITCHES.contains(&s) => {} // read by its crate (`--rt-emissive-bounce` / `--no-rt-emissive-bounce`)
            s if eo_render::rt_match::SWITCHES.contains(&s) => {} // read by its crate (`--rt-scene-match`)
            "--no-tree-variety" => {} // read by props/lidar_trees.rs
            "--grove-trees" | "--no-grove-trees" => {} // read by props/grove_trees.rs
            "--measured-canopy" | "--no-measured-canopy" => {} // read by props/lidar_trees.rs
            s if s == crate::props::lidar_trees::PARK_FAR_DEDUPE_SWITCH => {} // read by props/lidar_trees.rs (the lidar far cards in the surveyed park)
            "--no-city-relief" => {} // read by eo-render (terrain_detail.rs `cooked`)
            "--no-mountain-collision" => eo_render::farshore::set_close_detail_on(false), // also read by eo-player (world_ground.rs)
            s if eo_player::solids::SWITCHES.contains(&s) => {} // read by eo-player (solids.rs): the drawn solids' collision
            "--no-street-near-ring" => {} // read by solids.rs `street_near_ring` (eo-render street.rs `set_collision_ring`)
            "--no-hillside-grounding" => {} // read by eo-street (grounding.rs)
            s if eo_render::street_render::accepts(s) => {} // read by eo-render (street_render.rs: the street render fixes)
            s if eo_render::virtual_texture::visible::accepts(s) => {} // read by eo-render (virtual_texture/visible.rs)
            s if eo_render::virtual_texture::resolved::accepts(s) => {} // read by eo-render (virtual_texture/resolved.rs)
            s if eo_render::lawn_blades::depth_first::accepts(s) => {} // read by eo-render (lawn_blades/depth_first.rs)
            s if eo_render::rest_order::accepts(s) => {} // read by eo-render (rest_order.rs)
            s if eo_render::city_solid::accepts(s) => {} // read by eo-render (city_solid.rs)
            s if eo_render::city_bins::accepts(s) => {} // read by eo-render (city_bins.rs)
            s if eo_render::city_counts::accepts(s) => {} // read by eo-render (city_counts.rs)
            s if crate::site_options::art_switch(s) => {}
            s if crate::flags::renderer_override(s, &mut a.look) => {}
            s if eo_render::city_clusters::accepts(s) => {} // read by eo-render (city_clusters.rs)
            s if eo_render::surface_wear::accepts(s) => {} // read by eo-render (surface_wear.rs)
            s if crate::agents::life_switch(s) => {} // `--people-loose`, `--car-street-mix` (agents.rs)
            s if eo_agents::people_variety::accepts(s) => {} // read by eo-agents (people_variety.rs)
            s if eo_render::plate_blur::accepts(s) => {} // read by eo-render (plate_blur.rs)
            s if eo_render::animal_coats::accepts(s) => {} // read by eo-render (animal_coats.rs)
            s if eo_render::people_surface::accepts(s) => {} // read by eo-render (people_surface.rs)
            s if eo_agents::alive::accepts(s) => {} // read by eo-agents (alive.rs)
            s if eo_agents::unique::accepts(s) => {} // read by eo-agents (unique.rs)
            s if eo_player::train_cab::accepts(s) => {} // read by eo-player (train_cab.rs)
            s if eo_agents::props::umbrella_hold_accepts(s) => {} // read by eo-agents (props.rs)
            s if eo_render::far_cars::accepts(s) => {} // read by eo-render (far_cars.rs)
            s if eo_render::model_lods::accepts(s) => {} // read by eo-render (model_lods.rs)
            s if eo_render::lens_detail::accepts(s) => {} // read by eo-render (lens_detail.rs)
            s if eo_render::still_water::accepts(s) || eo_render::lit_rain::accepts(s) || eo_render::long_reflections::accepts(s) || eo_render::true_streaks::accepts(s) || eo_render::rain_beads::accepts(s) || eo_render::bay_water::accepts(s) || eo_render::water_line::accepts(s) || eo_render::surf::accepts(s) => {} // read by eo-render (the water's switches)
            s if eo_render::crown_gaps::accepts(s) => {} // read by eo-render (crown_gaps.rs)
            s if eo_render::crown_form::accepts(s) => {} // read by eo-render (crown_form.rs)
            s if eo_render::crown_rim::accepts(s) => {} // read by eo-render (crown_rim.rs)
            s if eo_render::leaf_size::accepts(s) => {} // read by eo-render (leaf_size.rs)
            s if eo_render::leaf_glow::accepts(s) => {} // read by eo-render (leaf_glow.rs)
            s if eo_render::lawn_patches::accepts(s) => {} // read by eo-render (lawn_patches.rs)
            s if eo_render::lamp_leaves::accepts(s) => {} // read by eo-render (lamp_leaves.rs)
            s if eo_render::twig_groups::accepts(s) => {} // read by eo-render (twig_groups.rs)
            s if eo_render::wild_slopes::accepts(s) => {} // read by eo-render (wild_slopes.rs)
            s if eo_render::tree_individual::accepts(s) => {} // read by eo-render (tree_individual.rs) and props/surveyed.rs
            s if eo_render::crown_shade::accepts(s) => {} // read by eo-render (crown_shade.rs)
            s if eo_render::bluff_relief::accepts(s) => {} // read by eo-render (bluff_relief.rs)
            s if eo_landmarks::headland::bluffs_accepts(s) => {} // read by eo-landmarks (headland.rs)
            s if eo_render::park_soil_tone::accepts(s) => {} // read by eo-render (park_soil_tone.rs)
            s if crate::props::tree_stature_accepts(s) => {} // read by eo-app (props/surveyed.rs)
            s if eo_render::scattered_undersides::accepts(s) => {} // read by eo-render (scattered_undersides.rs)
            s if eo_render::motion_blur::accepts(s) => {} // read by eo-render (motion_blur.rs)
            "--light-calendar" => {
                let v = val()?;
                if !["plain", "holiday", "auto"].contains(&v.as_str()) {
                    return Err(anyhow::anyhow!("--light-calendar plain|holiday|auto, not {v}"));
                }
            }
            s if eo_render::far_wear::accepts(s) => {} // read by eo-render (far_wear.rs)
            s if eo_render::edge_history::accepts(s) => {} // read by eo-render (edge_history.rs)
            s if eo_render::history_sharp::accepts(s) => {} // read by eo-render (history_sharp.rs)
            s if eo_render::light_list::accepts(s) => {} // read by eo-render (light_list.rs)
            s if eo_render::true_sources::accepts(s) => {} // read by eo-render (true_sources.rs)
            s if eo_render::landmarks::accepts_flood(s) => {} // read by eo-render (landmarks.rs)
            s if eo_render::lamp_air::accepts(s) => {} // read by eo-render (lamp_air.rs)
            s if eo_render::cloud_form::accepts(s) => {} // read by eo-render (cloud_form.rs)
            s if eo_render::glass_runs::accepts(s) => {} // read by eo-render (glass_runs.rs)
            s if eo_render::light_by_cause::accepts(s) => {} // read by eo-render (light_by_cause.rs)
            s if eo_render::bounce_by_ray::accepts(s) => {} // read by eo-render (bounce_by_ray.rs)
            s if eo_render::one_light_cache::accepts(s) => {} // read by eo-render (one_light_cache.rs)
            s if eo_render::lamps_once::accepts(s) => {} // read by eo-render (lamps_once.rs)
            s if eo_render::storey_lamps::accepts(s) => {} // read by eo-render (storey_lamps.rs)
            s if eo_render::seamless_detail::accepts(s) => {} // read by eo-render (seamless_detail.rs)
            s if eo_render::own_detail::accepts(s) => {} // read by eo-render (own_detail.rs)
            s if eo_render::probe_handover::accepts(s) => {} // read by eo-render (probe_handover.rs)
            s if eo_render::thin_edges::accepts(s) => {} // read by eo-render (thin_edges.rs)
            s if eo_render::plain_stucco::accepts(s) => {} // read by eo-render (plain_stucco.rs)
            s if eo_render::fence_boards::accepts(s) => {} // read by eo-render (fence_boards.rs)
            s if eo_render::one_exposure_meter::accepts(s) => {} // read by eo-render (one_exposure_meter.rs)
            s if eo_render::trim_on_masonry::accepts(s) => {} // read by eo-render (trim_on_masonry.rs)
            s if eo_render::foot_dirt::accepts(s) => {} // read by eo-render (foot_dirt.rs)
            s if eo_render::sill_runs::accepts(s) => {} // read by eo-render (sill_runs.rs)
            s if eo_street::options::accepts(s) => {} // read by eo-street (options.rs)
            s if eo_landmarks::headland::accepts(s) => {} // read by eo-landmarks (headland.rs)
            s if eo_props::bed_variety::accepts(s) => {} // read by eo-props (bed_variety.rs)
            s if eo_render::front_yard::PLAIN_SWITCHES.contains(&s) => {} // read by eo-render (front_yard.rs)
            s if eo_render::front_fit::SWITCHES.contains(&s) => {} // read by eo-render (front_fit.rs)
            s if eo_render::indoor_finish::accepts(s) => {} // read by eo-render (indoor_finish.rs)
            s if eo_render::radiance_cache::accepts_local_light(s) => {} // read by eo-render (radiance_cache.rs)
            s if eo_render::frontage_walk_tone::accepts(s) => {} // read by eo-render (frontage_walk_tone.rs)
            s if eo_render::lens_streaks::accepts(s) => {} // read by eo-render (lens_streaks.rs)
            s if eo_render::lamp_kinds::accepts(s) => {} // read by eo-render (lamp_kinds.rs)
            s if eo_render::natural_sky::accepts(s) => {} // read by eo-render (natural_sky.rs)
            s if eo_render::lamp_maps_rest::accepts(s) => {} // read by eo-render (lamp_maps_rest.rs)
            s if eo_render::rt_scene::room::accepts(s) => {} // read by eo-render (rt_scene/room.rs)
            s if eo_render::rt_leaf::every_tree::accepts(s) => {} // read by eo-render (rt_leaf/every_tree.rs)
            s if eo_render::pane_mirror::accepts(s) => {} // read by eo-render (pane_mirror.rs)
            s if eo_render::lumen_haze::accepts(s) => {} // read by eo-render (lumen_haze.rs)
            s if eo_render::sealed_rooms::accepts(s) => {} // read by eo-render (sealed_rooms.rs)
            s if eo_render::quiet_probe_faces::accepts(s) => {} // read by eo-render (quiet_probe_faces.rs)
            s if eo_render::sun_rule::accepts(s) => {} // read by eo-render (sun_rule.rs)
            s if eo_render::far_shade_by_ray::accepts(s) => {} // read by eo-render (far_shade_by_ray.rs)
            s if eo_render::rays_leave_stand_ins::accepts(s) => {} // read by eo-render (rays_leave_stand_ins.rs)
            s if eo_render::probe_rest::accepts(s) => {} // read by eo-render (probe_rest.rs)
            s if eo_render::rooms_reflect_rooms::accepts(s) => {} // read by eo-render (rooms_reflect_rooms.rs)
            s if eo_render::rooms_traced_light::accepts(s) => {} // read by eo-render (rooms_traced_light.rs)
            s if eo_render::room_bounce_mean::accepts(s) => {} // read by eo-render (room_bounce_mean.rs)
            s if eo_render::room_light_frames::accepts(s) => {} // read by eo-render (room_light_frames.rs)
            s if eo_render::room_light_frames::STILL_SWITCHES.contains(&s) => {} // read by eo-render (room_light_frames.rs)
            s if eo_render::room_base::accepts(s) => {} // read by eo-render (room_base.rs)
            s if eo_render::room_smooth::accepts(s) => {} // read by eo-render (room_smooth.rs)
            s if eo_render::room_edge_light::accepts(s) => {} // read by eo-render (room_edge_light.rs)
            s if eo_render::room_lamp_limit::accepts(s) => {} // read by eo-render (room_lamp_limit.rs)
            s if eo_render::room_lamp_body::accepts(s) => {} // read by eo-render (room_lamp_body.rs)
            s if eo_render::room_cell_blend::accepts(s) => {} // read by eo-render (room_cell_blend.rs)
            s if eo_render::room_cell_memory::accepts(s) => {} // read by eo-render (room_cell_memory.rs)
            s if eo_render::room_sun_patch::accepts(s) => {} // read by eo-render (room_sun_patch.rs)
            s if eo_render::ray_true_albedo::accepts(s) => {} // read by eo-render (ray_true_albedo.rs)
            s if eo_render::bulb_light::accepts(s) => {} // read by eo-render (bulb_light.rs)
            s if eo_render::room_contact_shade::accepts(s) => {} // read by eo-render (room_contact_shade.rs)
            s if eo_render::thin_cloth::accepts(s) => {} // read by eo-render (thin_cloth.rs)
            s if eo_render::room_shared_weights::accepts(s) => {} // read by eo-render (room_shared_weights.rs)
            s if eo_render::room_window_rays::accepts(s) => {} // read by eo-render (room_window_rays.rs)
            s if eo_render::indoor_meter::REACH_SWITCHES.contains(&s) => {} // read by eo-render (indoor_meter.rs)
            s if eo_render::coat_ledger::accepts(s) => {} // read by eo-render (coat_ledger.rs)
            s if eo_render::ray_turf::accepts(s) => {} // read by eo-render (ray_turf.rs)
            s if eo_render::room_air::accepts(s) => {} // read by eo-render (room_air.rs)
            s if eo_render::city_bins::old_light::accepts(s) => {} // read by eo-render (city_bins/old_light.rs)
            s if eo_render::city_bins::surfaces::accepts(s) => {} // read by eo-render (city_bins/surfaces.rs)
            s if eo_render::hex_skip::accepts(s) => {} // read by eo-render (hex_skip.rs)
            s if crate::measured::accepts(s) => {} // read by main (measured.rs)
            s if eo_render::one_joint::accepts(s) => {} // read by eo-render (one_joint.rs)
            s if eo_render::even_classes::accepts(s) => {} // read by eo-render (even_classes.rs)
            s if eo_render::class_turns::accepts(s) => {} // read by eo-render (class_turns.rs)
            s if eo_render::kit::accepts_shared_room(s) => {} // read by eo-render (kit.rs)
            s if eo_render::kit_weld::accepts(s) => {} // read by eo-render (kit_weld.rs)
            s if eo_render::agents::accepts_by_kind(s) => {} // read by eo-render (agents/by_kind.rs)
            s if eo_render::receivers_first::accepts(s) => {} // read by eo-render (receivers_first.rs)
            s if eo_render::agents::depth_first::accepts(s) => {} // read by eo-render (agents/depth_first.rs)
            s if eo_render::shadow_bounds::accepts(s) => {} // read by eo-render (shadow_bounds.rs)
            s if eo_render::shadow_bounds::keep::accepts(s) => {} // read by eo-render (shadow_bounds/keep.rs)
            s if eo_render::props_page_cull::accepts(s) => {} // read by eo-render (props_page_cull.rs)
            s if eo_render::shadow_local::accepts(s) => {} // read by eo-render (shadow_local.rs)
            s if eo_render::reflect_read_only::accepts(s) => {} // read by eo-render (reflect_read_only.rs)
            s if eo_render::drawn_ground::accepts(s) => {} // read by eo-render (drawn_ground.rs)
            s if crate::startup::TILE_RELEASE_SWITCHES.contains(&s) => {} // read by startup.rs
            s if eo_render::ray_guards::accepts(s) => {} // read by eo-render (ray_guards.rs)
            s if eo_render::water::near_fine::accepts(s) => {} // read by eo-render (water/near_fine.rs)
            s if eo_render::light_field::accepts_history(s) => {} // read by eo-render (light_field/history.rs)
            s if eo_render::rt_scene::local::accepts(s) => {} // read by eo-render (rt_scene/local.rs)
            s if eo_render::rt_scene::refit::accepts(s) => {} // read by eo-render (rt_scene/refit.rs)
            s if eo_render::rt_scene::moved::accepts(s) => {} // read by eo-render (rt_scene/moved.rs)
            s if eo_render::rt_scene::lamp_table::accepts(s) => {} // read by eo-render (rt_scene/lamp_table.rs)
            s if eo_render::shadow_merge::SWITCHES.contains(&s) => {} // read by eo-render (shadow_merge.rs)
            s if eo_render::ao_chain::SWITCHES.contains(&s) => {} // read by eo-render (ao_chain.rs)
            s if eo_render::sky::POST_MRT_SWITCHES.contains(&s) => {} // read by eo-render (sky.rs)
            s if eo_render::early_tests::accepts(s) => {} // read by eo-render (early_tests.rs)
            s if eo_render::small_tiles::accepts(s) => {} // read by eo-render (small_tiles.rs)
            s if eo_render::people_hero::station_lamps::accepts(s) => {} // read by eo-render (people_hero/station_lamps.rs)
            s if eo_render::people_hero::bounce_light::accepts(s) => {} // read by eo-render (people_hero/bounce_light.rs)
            s if eo_render::rooms::STEADY_SWITCHES.contains(&s) => {} // read by eo-render (rooms.rs)
            s if eo_render::people_strands::accepts(s) => {} // read by eo-render (people_strands.rs)
            s if eo_render::pipeline_threads::loop_switch(s) => {}
            s if eo_render::pipeline_threads::ray_structure_switch(s) => {}
            s if eo_render::settled_uniforms::accepts(s) => {}
            s if eo_render::frame_order::accepts(s) => {}
            s if eo_render::pipeline_threads::archive_switch(s) => {}
            s if eo_render::pipeline_threads::command_buffer_switch(s) => {}
            s if eo_render::icb_draws::SWITCHES.contains(&s) || eo_render::icb_draws::RAY_SWITCHES.contains(&s) || eo_render::icb_draws::COLOUR_SWITCHES.contains(&s) => {} // read by eo-render (icb_draws.rs)
            "--no-city-planting" => {} // read by props/vegetation.rs
            s if s == crate::props::vegetation::CITY_LITHOLOGY_SWITCH => {} // read by props/vegetation.rs (the city's bedrock map)
            s if s == eo_landmarks::vegetation::CITY_GRASS_SWITCH => {} // read by its crate (the city's annual grassland)
            "--no-external" => {} // main's `external_flag`
            "--cc0-4k" | "--no-cc0-4k" | "--rough-mips" | "--no-rough-mips" => {} // main's `cc0_res_flags`
            s if eo_render::pbr_pipeline::SWITCHES.contains(&s) => {} // read by its crate (Priorities 2-8)
            s if s == eo_render::pbr_pipeline::TEXTURE_POOL_MB_SWITCH => { val()?; }
            "--uv0-maps" | "--no-uv0-maps" | "--world-decals" | "--no-world-decals" => {} // main's Phase 3 UV0 hero & world decal switches
            "--cc0-res" => {
                val()?;
            }
            // Canonical feature groups & test-locked overrides
            "--soft-shadows" | "--no-soft-shadows" => a.look.soft_shadows = s == "--soft-shadows",
            "--screen-gi" | "--no-screen-gi" => screen_gi = Some(s == "--screen-gi"),
            "--sun-bounce-reach" | "--no-sun-bounce-reach" => a.look.sun_bounce_reach = s == "--sun-bounce-reach",
            // (`--bounce-color`, eo-render far_shadow.rs) the sun bounce in each sunlit wall's own colour; off by default everywhere
            "--bounce-color" | "--no-bounce-color" => a.look.bounce_color = s == "--bounce-color",
            // (`--canopy-light`, eo-render canopy.rs) the trees' crowns over the ground; off by default everywhere
            "--canopy-light" | "--no-canopy-light" => a.look.canopy_light = s == "--canopy-light",
            // (`--no-canopy-shade` anywhere on the line keeps the frame before: eo-look light_truth reads the same)
            "--canopy-shade" => a.look.canopy_light |= !raw.iter().any(|s| s == "--no-canopy-shade"),
            "--no-canopy-shade" => {}
            "--no-vol-sky-state" | "--no-measured-aerosol" | "--no-wb-high-sun" => {} // eo-look daylight crate switches
            "--sky-fit" | "--no-sky-fit" => {} // eo-look features::sky_fit (the clear sky inside the CIE clear skies)
            "--overcast-measured" | "--no-overcast-measured" => {} // eo-look features::overcast_measured (no display lift of a dry overcast sky)
            "--overcast-sky-light" | "--no-overcast-sky-light" => {} // eo-look features::overcast_sky_light (under cloud the fill takes the drawn sky's colour)
            "--deck-law" | "--no-deck-law" => {} // eo-look features::deck_law (a dry deck from its optical depth under the CIE overcast law)
            "--spectral-air" | "--no-spectral-air" => {} // eo-look features::spectral_air (the clear air's aerial perspective per colour channel, Koschmieder)
            "--wet-surfaces" | "--no-wet-surfaces" => wet_surfaces = Some(s == "--wet-surfaces"),
            "--car-finish" | "--no-car-finish" => {
                let on = s == "--car-finish";
                let v = u8::from(on);
                a.look.car_materials = v;
                a.look.car_contact = v;
                a.look.car_reflections = v;
                a.look.car_finish = v;
                g.car_panels = Some(on);
                g.car_density = Some(on);
            }
            "--car-lamps" | "--no-car-lamps" => {
                a.look.car_lamps = u8::from(s == "--car-lamps");
                if a.look.car_lamps > 0 {
                    a.look.car_materials = 1;
                }
            }
            "--car-wet" | "--no-car-wet" => {
                a.look.car_wet = u8::from(s == "--car-wet");
                if a.look.car_wet > 0 {
                    a.look.car_materials = 1;
                }
            }
            "--traffic-incidents" | "--no-traffic-incidents" => g.traffic_incidents = Some(s == "--traffic-incidents"),
            "--traffic-emergencies" | "--no-traffic-emergencies" => g.traffic_emergencies = Some(s == "--traffic-emergencies"),
            "--streetscape" | "--no-streetscape" => g.streetscape = Some(s == "--streetscape"),
            "--auto-merge" | "--no-auto-merge" => g.auto_merge_gaps = Some(s == "--auto-merge"),
            "--procedural-signs" | "--no-procedural-signs" => g.procedural_signs = Some(s == "--procedural-signs"),
            "--streetscape-traffic-laws" | "--no-streetscape-traffic-laws" => g.streetscape_traffic_laws = Some(s == "--streetscape-traffic-laws"),
            "--smooth-curb-step" | "--no-smooth-curb-step" => o.smooth_curb_step = s == "--smooth-curb-step",
            "--camera-feel" | "--no-camera-feel" => o.camera_feel.on = s == "--camera-feel",
            "--head-bob" | "--no-head-bob" => o.head_bob = Some(s == "--head-bob"),
            "--camera-shake" | "--no-camera-shake" => o.camera_feel.no_shake = s == "--no-camera-shake",
            "--real-time-clock" | "--no-real-time-clock" => o.real_time_clock = s == "--real-time-clock",
            "--no-live-editor" | "--no-hot-reload" => {} // checked before opening the local play socket
            "--sidewalk-blend" | "--no-sidewalk-blend" => g.sidewalk_blend = Some(s == "--sidewalk-blend"),
            "--surveyed-frontages" | "--no-surveyed-frontages" => g.surveyed_frontages = Some(s == "--surveyed-frontages"),
            "--bike-separators" | "--no-bike-separators" => g.bike_separators = Some(s == "--bike-separators"),
            "--driveway-cuts" | "--no-driveway-cuts" => g.driveway_cuts = Some(s == "--driveway-cuts"),
            "--real-paving" | "--no-real-paving" => g.real_paving = Some(s == "--real-paving"),
            "--switchback-streets" | "--no-switchback-streets" => g.switchback_streets = Some(s == "--switchback-streets"),
            "--structure-weather" => a.look.structure_weather = true,
            "--no-structure-weather" => a.look.structure_weather = false,
            "--car-signals" => a.look.car_signals = true,
            "--no-car-signals" => a.look.car_signals = false,
            // the shop rooms' people by the hour: opt-in, not a play-look default until it passes its gate
            // the cinematic grade's retuned keys: opt-in, not a play-look default until it passes its gate
            "--grade-retune" | "--no-grade-retune" => a.look.grade_retune = s == "--grade-retune",
            // the air and the lens: opt-in, not a play-look default until it passes its gate
            "--air-lens" | "--no-air-lens" => a.look.air_lens = s == "--air-lens",
            // Phase 5/6 cinematic photoreal shaders: opt-in, not a play-look default until it passes its gate
            "--cinematic-shaders" | "--no-cinematic-shaders" => a.look.cinematic_shaders = s == "--cinematic-shaders",
            // Physically based game cinematography lookdev: opt-in, not a play-look default until it passes its gate
            "--game-cinematic" | "--no-game-cinematic" => a.look.game_cinematic = s == "--game-cinematic",
            "--injury-fx" => {
                a.look.injury_fx = true;
                g.injury_fx = Some(true);
            }
            "--no-injury-fx" => {
                a.look.injury_fx = false;
                g.injury_fx = Some(false);
            }
            "--night-photometry" | "--no-night-photometry" => {
                let on = s == "--night-photometry";
                a.look.sky.night_photometry = on;
                a.look.sky.lamp_bounce = on;
                a.look.sky.urban_sky = on;
                a.look.sky.office_floors = on;
                a.look.sky.room_depth = on;
                a.look.sky.lamp_units = on;
                a.look.sky.luminaires = on;
                a.props2.luminaires = on;
                a.look.sky.rear_lamps = on;
                a.look.sky.lit_rooms = on;
                a.look.sky.wire_light = on;
                if signals.is_none() {
                    a.look.sky.signal_spill = on;
                }
                eo_render::sky::set_headlamp_stray(on);
            }
            "--foliage-light" => {
                a.look.nature = eo_render::look::NATURE_ALL;
                g.palm_detail = Some(true);
            }
            "--no-foliage-light" => {
                a.look.nature = 0;
                g.palm_detail = Some(false);
            }
            "--shade-exposure" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE,
            "--no-shade-exposure" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE,
            "--daylight-shoulder" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER,
            "--no-daylight-shoulder" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER,
            "--cine-camera" | "--no-cine-camera" => a.set_cine_camera(s == "--cine-camera"),
            "--anamorphic" | "--no-anamorphic" => a.look.anamorphic = s == "--anamorphic",
            "--cinematic-reflections" | "--no-cinematic-reflections" => a.look.cinematic_reflections = s == "--cinematic-reflections",
            "--mown-grass" => g.mown_grass = Some(true),
            "--no-mown-grass" => g.mown_grass = Some(false),
            "--lawn-mix" => g.lawn_mix = Some(true),
            "--no-lawn-mix" => g.lawn_mix = Some(false),
            "--lawn-kinds" => g.lawn_kinds = Some(true),
            "--no-lawn-kinds" => g.lawn_kinds = Some(false),
            "--lawn-photoreal" => g.lawn_photoreal = Some(true),
            "--no-lawn-photoreal" => g.lawn_photoreal = Some(false),
            "--foliage-photoreal" => g.foliage_photoreal = Some(true),
            "--no-foliage-photoreal" => g.foliage_photoreal = Some(false),
            "--corridor-grass" => g.corridor_grass = Some(true),
            "--no-corridor-grass" => g.corridor_grass = Some(false),
            "--vlog-street-assets" => g.vlog_street_assets = Some(true),
            "--no-vlog-street-assets" => g.vlog_street_assets = Some(false),
            "--street-props-4k" => g.street_props_4k = Some(true),
            "--no-street-props-4k" => g.street_props_4k = Some(false),
            "--frontage-paths" => g.frontage_paths = Some(true),
            "--no-frontage-paths" => g.frontage_paths = Some(false),
            "--real-switchbacks" => g.real_switchbacks = Some(true),
            "--no-real-switchbacks" => g.real_switchbacks = Some(false),
            "--optics-pbr" => g.optics_pbr = Some(true),
            "--no-optics-pbr" => g.optics_pbr = Some(false),
            "--lawn-pattern" => a.look.nature |= eo_render::look::NATURE_LAWN_PATTERN,
            "--no-lawn-pattern" => a.look.nature &= !eo_render::look::NATURE_LAWN_PATTERN,
            "--lawn-tone" => a.look.nature |= eo_render::look::NATURE_LAWN_TONE,
            "--no-lawn-tone" => a.look.nature &= !eo_render::look::NATURE_LAWN_TONE,
            "--lawn-keep" => a.look.nature |= eo_render::look::NATURE_LAWN_KEEP,
            "--no-lawn-keep" => a.look.nature &= !eo_render::look::NATURE_LAWN_KEEP,
            // (`--turf-sward`; off by default, in every tier and the play look) the mapped lawns as a mown sward
            "--turf-sward" | "--no-turf-sward" => a.look.turf_sward = s == "--turf-sward",
            // (`--natural-ground`; off by default, not part of the play look) the hills' natural ground as a canopy (eo-render terrain_cover.rs)
            "--natural-ground" | "--no-natural-ground" => a.look.natural_ground = s == "--natural-ground",
            "--natural-grass" | "--no-natural-grass" => a.look.natural_grass = s == "--natural-grass",
            "--clump-sward" | "--no-clump-sward" => a.look.clump_sward = s == "--clump-sward",
            "--camera-hue" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_HUE,
            "--no-camera-hue" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_HUE,
            "--anamorphic-lens" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_ANAMORPHIC,
            "--no-anamorphic-lens" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_ANAMORPHIC,
            "--adapt-glare" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_ADAPT_GLARE,
            "--no-adapt-glare" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_ADAPT_GLARE,
            // (`--npc-life`; off by default, not part of the play look) resident NPC life.
            "--npc-life" | "--no-npc-life" => a.npc = a.npc.relife(s == "--npc-life"),
            "--npc-dogs" | "--no-npc-dogs" => a.npc.no_dogs = s == "--no-npc-dogs",
            "--pigeons" | "--no-pigeons" => a.pigeons = s == "--pigeons", // (off by default; `--play-round3` turns it on in the play look)
            "--crows" | "--no-crows" => a.crows = s == "--crows", // (off by default, not in the play look)
            "--animal-sounds" | "--no-animal-sounds" => a.animal_sounds = s == "--animal-sounds", // (on with the animals)
            // (`--supermarket`; off by default, on in the play look) the walkable Bay Market.
            "--supermarket" | "--no-supermarket" => a.supermarket = s == "--supermarket",
            // (`--gas-station`; off by default, not part of the play look) the fuel station on 19th Avenue.
            "--gas-station" | "--no-gas-station" => a.gas_station = s == "--gas-station",
            // (`--aged-signs` / `--no-aged-signs`) coastal sign-aging shader kill switch (active only with `--gas-station`),
            // and the streetscape's weathered signage (`SF_AGED_SIGNS`, eo-props `signs::set_aged_signs`).
            "--aged-signs" | "--no-aged-signs" => {
                a.aged_signs = s == "--aged-signs";
                g.aged_signs = Some(s == "--aged-signs");
            }
            "--site-driveways" | "--no-site-driveways" => a.site_driveways = s == "--site-driveways",
            // (`--audio-cues`; off by default, not part of the play look) the procedural sound cues.
            "--audio-cues" | "--no-audio-cues" => a.audio_cues = s == "--audio-cues",
            // (`--rt-contact`; off by default, not part of the play look) traced contact grounding.
            "--rt-contact" | "--no-rt-contact" => a.look.rt_contact = s == "--rt-contact",
            "--crowd-walls" | "--no-crowd-walls" => a.crowd_walls = s == "--crowd-walls",
            "--crowd" | "--no-crowd" => {
                let on = s == "--crowd";
                g.crowd = Some(on);
                g.people_groups = Some(on);
                g.people_crosswalks = Some(on);
                g.people_windows = Some(on);
                g.people_stagger = Some(on);
                g.people_evening = Some(on);
                g.people_space = Some(on);
                g.people_shading = Some(on);
                g.people_bounce = Some(on);
                g.people_capsules = Some(on);
                g.people_lamps = Some(on);
                g.people_motion = Some(on);
                g.people_idles = Some(on);
                g.people_gait = Some(on);
                g.npc_hero_gait = Some(on);
            }
            "--street-survey" | "--no-street-survey" => {
                let on = s == "--street-survey";
                g.street_tapers = Some(on);
                g.bikeways = Some(on);
                g.survey_parking = Some(on);
                g.midblock_crossings = Some(on);
            }
            "--street-tapers" | "--no-street-tapers" => g.street_tapers = Some(s == "--street-tapers"),
            "--bikeways" | "--no-bikeways" => g.bikeways = Some(s == "--bikeways"),
            "--bike-lane-green" | "--no-bike-lane-green" => g.bike_lane_green = Some(s == "--bike-lane-green"),
            "--white-posts" | "--no-white-posts" => g.white_posts = Some(s == "--white-posts"),
            "--matte-lane-paint" | "--no-matte-lane-paint" => g.matte_lane_paint = Some(s == "--matte-lane-paint"),
            "--survey-parking" | "--no-survey-parking" => g.survey_parking = Some(s == "--survey-parking"),
            "--midblock-crossings" | "--no-midblock-crossings" => g.midblock_crossings = Some(s == "--midblock-crossings"),
            "--market-brick" | "--no-market-brick" => g.market_brick = Some(s == "--market-brick"),
            "--street-pbr" | "--no-street-pbr" => {
                let on = s == "--street-pbr";
                g.road_wear = Some(on);
                g.pavement_age = Some(on);
            }
            "--road-wear" | "--no-road-wear" => g.road_wear = Some(s == "--road-wear"),
            "--pavement-age" | "--no-pavement-age" => g.pavement_age = Some(s == "--pavement-age"),
            "--streetscape-look" | "--no-streetscape-look" => g.streetscape_look = Some(s == "--streetscape-look"),
            "--streetscape-far-lod" | "--no-streetscape-far-lod" => {} // read by main's eo_street::options::set_streetscape_far_lod
            // read by main before any mode (eo-kit `typology::set_wall_feet`, eo-props `signal_poles`, `sign_atlas::art`)
            "--kit-wall-feet" | "--no-kit-wall-feet" | "--signal-corridor-finishes" | "--no-signal-corridor-finishes"
            | "--fit-name-blades" | "--no-fit-name-blades" | "--sign-art-fallback" | "--no-sign-art-fallback"
            | "--pad-cap-hull" | "--no-pad-cap-hull" | "--far-walk-yield" | "--no-far-walk-yield"
            | "--streetscape-level-sections" | "--no-streetscape-level-sections"
            | "--streetscape-close-kerbs" | "--no-streetscape-close-kerbs"
            | "--streetscape-apron-ownership" | "--no-streetscape-apron-ownership"
            | "--streetscape-verge-banks" | "--no-streetscape-verge-banks"
            | "--streetscape-paint-over" | "--no-streetscape-paint-over" => {}
            "--facade-glass" | "--no-facade-glass" | "--far-facades" | "--no-far-facades" => {}
            eo_render::CityClasses::SWITCH | eo_render::CityGlass::SWITCH | eo_render::VolumeClasses::SWITCH => {}
            "--far-city" | "--no-far-city" => {} // read by eo_render::facade::far_city_from_args (and the far plane below)
            s if eo_render::far_city::SWITCHES.contains(&s) => {}
            s if eo_render::hlod::HlodOptions::FLAGS.contains(&(s, false)) => {}
            "--far-canopy" | "--no-far-canopy" => {} // read by eo_render::farshore::far_canopy
            "--night-light" | "--no-night-light" => {} // (the night-light track; off by default) read by eo_sky::night::night_light
            // (plan LI0, LI1; opt-in) read by eo_look::light_truth::light_truth
            "--real-sun" | "--no-real-sun" | "--true-dark" | "--no-true-dark" | "--luminance-view" | "--no-luminance-view" | "--one-lux-scale" | "--no-one-lux-scale" => {}
            // (the corridor's date palm leaflets lit as a measured leaf; opt-in) read by eo_look::light_truth::light_truth
            "--palm-leaf-light" | "--no-palm-leaf-light" => {}
            "--sun-year" => {
                val()?;
            }
            "--traffic-street-plan" | "--no-traffic-street-plan" => g.traffic_street_plan = Some(s == "--traffic-street-plan"),
            "--no-corridor-traffic" | "--no-deck-walkers" => {}
            "--no-traffic-passing" | "--no-traffic-model-footprints"
            | "--no-traffic-recycle-spread" | "--no-traffic-lane-openings"
            | "--traffic-bend-braking" | "--no-traffic-bend-braking" => {}
            "--photo-meter" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_METER,
            "--no-photo-meter" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_METER,
            "--camera-chroma" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_CHROMA,
            "--no-camera-chroma" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_CHROMA,
            "--people-shading" => g.people_shading = Some(true),
            "--no-people-shading" => g.people_shading = Some(false),
            "--people-bounce" => g.people_bounce = Some(true),
            "--no-people-bounce" => g.people_bounce = Some(false),
            s if crate::agents::launch::VISUAL.contains(&s) => {}
            "--people-capsules" => g.people_capsules = Some(true),
            "--no-people-capsules" => g.people_capsules = Some(false),
            "--people-lamps" => g.people_lamps = Some(true),
            "--no-people-lamps" => g.people_lamps = Some(false),
            "--people-space" => g.people_space = Some(true),
            "--no-people-space" => g.people_space = Some(false),
            "--people-groups" => g.people_groups = Some(true),
            "--no-people-groups" => g.people_groups = Some(false),
            "--people-crosswalks" => g.people_crosswalks = Some(true),
            "--no-people-crosswalks" => g.people_crosswalks = Some(false),
            "--people-windows" => g.people_windows = Some(true),
            "--no-people-windows" => g.people_windows = Some(false),
            "--people-stagger" => g.people_stagger = Some(true),
            "--no-people-stagger" => g.people_stagger = Some(false),
            "--people-evening" => g.people_evening = Some(true),
            "--no-people-evening" => g.people_evening = Some(false),
            "--people-motion" => g.people_motion = Some(true),
            "--no-people-motion" => g.people_motion = Some(false),
            // (`--car-rt`; on in the play look, below) traced reflections on the near cars (main.rs)
            "--car-rt" | "--no-car-rt" => eo_render::agents::set_car_rt(s == "--car-rt"),
            // (`--car-rt-maps`; on with `--car-rt` in the play look, below) the near cars' traced maps (main.rs)
            "--car-rt-maps" | "--no-car-rt-maps" => eo_render::agents::set_car_rt_maps(s == "--car-rt-maps"),
            // (`--car-split`) the cars' pipelines per list (main.rs)
            "--car-split" | "--no-car-split" => eo_render::agents::set_car_split(s == "--car-split"),
            // (`--car-glass-master`) the windows by position and body type (main.rs)
            "--car-glass-master" | "--no-car-glass-master" => eo_render::agents::set_car_glass_master(s == "--car-glass-master"),
            // (`--car-day-glass`; on in the play look) dark cabins and windows that show what their ray met (main.rs)
            "--car-day-glass" | "--no-car-day-glass" => eo_render::agents::set_car_day_glass(s == "--car-day-glass"),
            // (`--car-fleet-finish`) the fleet's metallic paint by record (main.rs)
            "--car-fleet-finish" | "--no-car-fleet-finish" => eo_render::agents::set_car_fleet_finish(s == "--car-fleet-finish"),
            // (`--car-lamp-master`) the cars' lamps from their records (main.rs)
            "--car-lamp-master" | "--no-car-lamp-master" => eo_render::car_lamp_master::set_car_lamp_master(s == "--car-lamp-master"),
            // (`--car-wheel-master`) the wheels from their records (main.rs)
            "--car-wheel-master" | "--no-car-wheel-master" => eo_render::car_wheel_master::set_car_wheel_master(s == "--car-wheel-master"),
            // (`--car-paint-master`) the cars' layered paint (main.rs)
            "--car-paint-master" | "--no-car-paint-master" => {
                eo_render::agents::set_car_paint_master(s == "--car-paint-master");
                eo_agents::car_paint::set_colour_shares(s == "--car-paint-master");
            }
            // (`--car-damage`; on in the play look) the per-car crash record (main.rs)
            "--car-damage" | "--no-car-damage" => eo_player::damage::set_car_damage(s == "--car-damage"),
            // (`--car-body-shape`) cars collide as their lower body and cabin (main.rs)
            "--car-body-shape" | "--no-car-body-shape" => eo_player::vehicle::set_body_shapes(s == "--car-body-shape"),
            // (`--car-tyre-slip`) wheels that lock and spin (main.rs)
            "--car-tyre-slip" | "--no-car-tyre-slip" => eo_player::vehicle::settings::set_tyre_slip(s == "--car-tyre-slip"),
            // (`--car-own-drive`) each car's own power and top speed (main.rs)
            "--car-own-drive" | "--no-car-own-drive" => eo_player::vehicle::settings::set_own_drive(s == "--car-own-drive"),
            // (`--crash-drive`) a crash changes how the car drives (main.rs)
            "--crash-drive" | "--no-crash-drive" => eo_player::vehicle::settings::set_crash_drive(s == "--crash-drive"),
            // (`--struck-people`; on) a person whom a car hits is thrown as far as measured (main.rs)
            "--struck-people" | "--no-struck-people" => eo_player::people_contact::set_struck_people(s == "--struck-people"),
            // (`--struck-joints`; on in the play look) a person whom a car hits falls as a body with joints (main.rs)
            "--struck-joints" | "--no-struck-joints" => eo_player::people_joints::set_struck_joints(s == "--struck-joints"),
            "--all-drivers" | "--no-all-drivers" => crate::agents::parked::set_all_drivers(s == "--all-drivers"),
            "--parked-knock" | "--no-parked-knock" => crate::agents::parked::set_parked_knock(s == "--parked-knock"),
            "--parked-occupants" | "--no-parked-occupants" => crate::agents::parked::set_parked_occupants(s == "--parked-occupants"),
            // (`--crash-crumple`; on in the play look) a car folds up against what it hits (main.rs)
            "--crash-crumple" | "--no-crash-crumple" => eo_player::vehicle::settings::set_crash_crumple(s == "--crash-crumple"),
            // (`--crash-sound`) what the cars strike and scrape is heard (main.rs)
            "--crash-sound" | "--no-crash-sound" => eo_player::impacts::set_crash_sound(s == "--crash-sound"),
            // (`--breakaway-props`) street furniture that gives way to a car (main.rs)
            "--breakaway-props" | "--no-breakaway-props" => crate::props::set_breakaway(s == "--breakaway-props"),
            // (`--solid-traffic`) trains, cyclists and yard fences a car can hit (main.rs)
            "--solid-traffic" | "--no-solid-traffic" => eo_player::moving_solids::set_solid_traffic(s == "--solid-traffic"),
            // (`--car-wear`) the fleet bodies' baked masks (main.rs)
            "--car-wear" | "--no-car-wear" => eo_render::car_wear::set_car_wear(s == "--car-wear"),
            // (`--car-live-look`) the cars' look constants editable live (main.rs)
            "--car-live-look" | "--no-car-live-look" => eo_render::car_records::set_live_look(s == "--car-live-look"),
            // (`--car-decals`; on in the play look) the cars' stickers (main.rs)
            "--car-decals" | "--no-car-decals" => eo_render::car_decals::set_car_decals(s == "--car-decals"),
            // (`--car-surfaces`; on in the play look) the cars' grain from the surface library (main.rs)
            "--car-surfaces" | "--no-car-surfaces" => eo_render::car_surfaces::set_car_surfaces(s == "--car-surfaces"),
            // (`--settings-layer <file>`) scoped settings to start with (scoped_settings.rs)
            "--settings-layer" => crate::scoped_settings::load(&val()?)?,
            // (`--car-full`) the seven car switches together (car_full.rs)
            "--car-full" | "--no-car-full" => crate::car_full::set(raw, s == "--car-full"),
            "--people-idles" => g.people_idles = Some(true),
            "--no-people-idles" => g.people_idles = Some(false),
            "--people-gait" => g.people_gait = Some(true),
            "--no-people-gait" => g.people_gait = Some(false),
            "--hero-locomotion" => g.hero_locomotion = Some(true),
            "--no-hero-locomotion" => g.hero_locomotion = Some(false),
            "--npc-hero-gait" => g.npc_hero_gait = Some(true),
            "--no-npc-hero-gait" => g.npc_hero_gait = Some(false),
            "--facade-weather" | "--no-facade-weather"
            | "--canyon-glass" | "--no-canyon-glass" | "--far-relief" | "--no-far-relief" | "--facade-patina" | "--no-facade-patina" | "--drip-grime" | "--no-drip-grime"
            | "--window-depth" | "--no-window-depth"
            | "--lot-surface" | "--no-lot-surface" | "--lot-oil" | "--no-lot-oil" | "--lot-cars" | "--no-lot-cars" | "--garage-structures" | "--no-garage-structures" | "--garage-excavation" | "--no-garage-excavation" | "--garage-lights" | "--no-garage-lights" | "--garage-deck-fill" | "--no-garage-deck-fill" | "--garage-enclosure" | "--no-garage-enclosure" | "--garage-cinematic" | "--no-garage-cinematic" | "--garage-grime" | "--no-garage-grime" | "--ref-lookdev" | "--no-ref-lookdev" | "--garage-deck-finish" | "--no-garage-deck-finish" | "--garage-floor" | "--no-garage-floor" | "--garage-floor-decals" | "--no-garage-floor-decals" | "--garage-patina" | "--no-garage-patina" | "--garage-arrows" | "--no-garage-arrows" | "--garage-pillars" | "--no-garage-pillars" | "--garage-bays" | "--no-garage-bays" | "--garage-recorded-levels" | "--no-garage-recorded-levels" | "--garage-cores" | "--no-garage-cores" | "--garage-ceiling" | "--no-garage-ceiling" | "--kerb-stalls" | "--no-kerb-stalls"
            | "--slab-pours" | "--no-slab-pours" | "--lane-wear" | "--no-lane-wear" | "--walk-chroma" | "--no-walk-chroma" | "--brick-tone" | "--no-brick-tone" => {}
            "--market-corridor-look" | "--no-market-corridor-look" => {
                let on = s == "--market-corridor-look";
                eo_landmarks::features::set_market_corridor_look(on);
                eo_render::street_pbr::set_market_corridor_look(on);
            }
            // the map's marks over its cartography (map_pois.rs): on by default, `--no-map-pois` leaves the map as before,
            // `--no-map-places` leaves out only the places built by hand (the landmarks, a fuel station)
            "--map-pois" | "--no-map-pois" | "--map-places" | "--no-map-places" | "--map-rail-lines" | "--no-map-rail-lines" | "--map-station-icons" | "--no-map-station-icons" | "--map-layers" | "--no-map-layers" | "--map-hide-lines" | "--no-map-hide-lines" | "--map-declutter" | "--no-map-declutter" | "--map-walk-time" | "--no-map-walk-time" | "--map-palette" | "--no-map-palette" | "--map-palette-harbor" | "--map-palette-signal" | "--map-palette-glass" => {}
            // the CC0 set A uses: opt-in, not in the play look (models.rs, eo-landmarks rocks::scan read them)
            s if eo_render::cc0::SET_A_FLAGS.contains(&s) => {}
            // the camera track's opt-in switches; eo-render reads each from the command line itself
            // (scene_light, one_camera, indoor_meter, sensor_noise, camera_colour, camera_curve)
            s if eo_render::indoor_meter::SWITCHES.contains(&s) => {}
            s if eo_render::room_glass::SWITCHES.contains(&s) => {}
            s if eo_render::room_pixels::SWITCHES.contains(&s) || eo_render::room_pixels::SLATS.contains(&s) => {}
            s if eo_render::furnished_rooms::SWITCHES.contains(&s) => {}
            s if eo_render::window_habits::SWITCHES.contains(&s) || eo_render::window_habits::RELIEF.contains(&s) => {}
            s if eo_render::finish::COATED.contains(&s) => {}
            s if eo_render::lamp_glow::SWITCHES.contains(&s) => {}
            s if eo_render::window_view::SWITCHES.contains(&s) => {}
            s if crate::shops::LIFE_SWITCHES.contains(&s) => {}
            s if eo_render::indoor_white::SWITCHES.contains(&s) => {}
            s if eo_render::facade_sun::SWITCHES.contains(&s) => {}
            s if eo_render::reflected_city::SWITCHES.contains(&s) => {}
            s if eo_render::tower_glass::SWITCHES.contains(&s) => {}
            s if eo_render::pane_weather::SWITCHES.contains(&s) => {}
            s if eo_render::window_joinery::SWITCHES.contains(&s) || eo_render::whole_panes::SWITCHES.contains(&s) || eo_render::mirrored_windows::SWITCHES.contains(&s) => {}
            s if eo_render::window_openings::SCREEN_SWITCHES.contains(&s) => {}
            s if eo_render::window_openings::OPEN_SWITCHES.contains(&s) => {}
            "--scene-light-capture" | "--no-scene-light-capture" | "--one-camera" | "--no-one-camera" | "--sensor-noise" | "--no-sensor-noise" | "--camera-colour" | "--no-camera-colour" | "--camera-curve" | "--no-camera-curve" => {}
            // eo-data tables.rs reads `--no-live-data` (every data table from the binary's built-in copy)
            s if s == eo_data::tables::NO_LIVE_DATA_SWITCH => {}
            // the underwater environment's opt-in parts (read by apply_cove_look)
            s if eo_render::ocean_life::is_env_switch(s) => {}
            // the underwater light and effects (eo-render water.rs reads them)
            "--dynamic-lighting" | "--no-dynamic-lighting" | "--cluster-geometry" | "--no-cluster-geometry" => {}
            "--virtual-geometry" | "--no-virtual-geometry" | "--shared-geometry" | "--no-shared-geometry" => {}
            "--nanite-pages" | "--no-nanite-pages" | "--nanite-lod" | "--no-nanite-lod"
            | "--nanite-foliage" | "--no-nanite-foliage"
            | "--nanite-groves" | "--no-nanite-groves"
            | "--grove-transmission" | "--no-grove-transmission"
            | "--grove-ovate" | "--no-grove-ovate"
            | "--nanite-city" | "--no-nanite-city" => {}
            "--light-field" | "--no-light-field" => {} // quality.rs `apply_light_field`
            "--cluster-cache" | "--no-cluster-cache" | "--cluster-view" | "--no-cluster-view" => {}
            "--light-samples" | "--no-light-samples" => {}
            "--enclosed-light" | "--no-enclosed-light" => {}
            "--source-lighting" | "--no-source-lighting" => {}
            "--rt-interior-emitters" | "--no-rt-interior-emitters" => {}
            "--lamp-ownership" | "--no-lamp-ownership" | "--far-lamp-photometry" | "--no-far-lamp-photometry" => {}
            "--pool-return" | "--no-pool-return" | "--cluster-fit" | "--no-cluster-fit" | "--true-lamp-colour" | "--no-true-lamp-colour" => {}
            "--visible-bounce" | "--no-visible-bounce" => {}
            "--sky-transport" | "--no-sky-transport" | "--shadow-grain" | "--no-shadow-grain" => {}
            "--gi-visibility" | "--no-gi-visibility" => {}
            "--contact-visibility" | "--no-contact-visibility" => {} // read in models.rs (the shader feature; the traced pass is made with it)
            "--night-sky" | "--no-night-sky" => {} // read in models.rs (the shader feature)
            "--cache-precision" | "--no-cache-precision" | "--cache-visibility" | "--no-cache-visibility" => {}
            "--stable-shadows" | "--no-stable-shadows" => {}
            "--daylight-highlights" | "--no-daylight-highlights" => {}
            "--shade-tone" | "--no-shade-tone" => {}
            "--continuous-surfaces" | "--no-continuous-surfaces" => {}
            "--cladding-finish" | "--no-cladding-finish" | "--cladding-flood" | "--no-cladding-flood" => {}
            s if eo_render::water::WATER_REPROJECTION_SWITCHES.contains(&s) => {}
            s if eo_render::cc0::PLANET_ROOF_LAP_SWITCHES.contains(&s) => {}
            s if eo_render::water::UNDERWATER_FX_SWITCHES.contains(&s) || eo_render::water::UNDERWATER_FX_OPT_IN.contains(&s) => {}
            // a switch the play look reads with no arm above (`--reef-canopy-light` was refused):
            // play_look_defaults reads it from `raw`.
            flag if play_look_switches().iter().any(|n| n == flag) => {}
            "--no-chinatown" => {} // eo-kit and the props setup read this once at startup
            // `--stucco-variety`, `--wall-palette-v2` (main.rs `kit_look_switch`)
            flag if crate::kit_look_switch(flag) => {}
            // `--no-road-seams`, `--no-street-ground`, ... (main.rs `street_geometry_switch`)
            flag if crate::street_geometry_switch(flag) => {}
            // the terrain surface's switches (`--no-terrain-detail`, `--no-gg3-ground`, ...): read
            // by eo-landmarks `features` from the command line, as in main.rs; the drawn 2 m
            // relief beside the streets (and the collision that follows it) can be A/B'd in play
            s if eo_landmarks::features::GG3_SWITCHES.contains(&s) => {}
            // (`--light-balance`, eo-render light_balance.rs) read from `raw` in `intercept`
            flag if eo_render::light_balance::is_switch(flag) => {}
            flag if eo_render::transport::is_switch(flag) => {}
            // (`--window-glass`; off by default, not in the play look) read by eo_render::hybrid_rooms::window_glass_from_args
            "--window-glass" | "--no-window-glass" => {}
            // (`--player-stance`; off by default, not in the play look) eo-agents motion::set_player_stance
            "--player-stance" | "--no-player-stance" => eo_agents::motion::set_player_stance(s == "--player-stance"),
            // (on; `--no-pane-reflectance` gives clear kit panes the traced windows' own F0 again) read by eo_render::rooms::RoomFixes
            "--pane-reflectance" | "--no-pane-reflectance" => {}
            // (BU6, off by default, not in the play look) read by eo_render::rooms::RoomFixes
            "--window-daylight" | "--no-window-daylight" => {}
            "--unified-reflect" | "--no-unified-reflect" => a.look.unified_reflect = s == "--unified-reflect",
            "--window-sunlight" | "--no-window-sunlight" => a.look.window_sunlight = s == "--window-sunlight",
            // (every window by day in real light units; off by default, not in the play look) read by eo_render::rooms::real_windows
            "--glass-detail" | "--no-glass-detail" => {} // read by eo-render `rt_reflect::glass_detail_from_args`
            "--real-windows" | "--no-real-windows" => {}
            // (`--traced-windows`; off by default, not in the play look) read by eo_render::rt_reflect::traced_windows_from_args
            "--traced-windows" | "--no-traced-windows" => {}
            // Opt-in glass tracing and history controls read by eo_render::rt_reflect.
            "--adaptive-glass" | "--no-adaptive-glass" => {}
            "--glass-reproject" | "--no-glass-reproject" => {}
            // Underground stations (opt-in; initialized once at startup by main.rs `subway_flags()`).
            s if crate::SUBWAY_SWITCHES.contains(&s) => {}
            s if crate::flags::lumen::recognizes(s) => {}
            s if crate::flags::parse_switch(s).is_some() => {}
            other => anyhow::bail!("--play: unknown argument {other} (see native/eo-app/src/play.rs)"),
        }
    }
    tier.apply(&mut a);
    g.people_motions = Some(a.people_motions);
    anyhow::ensure!(!o.bench || !o.prefetch_materials, "--play-prefetch-materials requires interactive play");
    a.bench = o.bench;
    if eo_render::facade::far_city_from_args() {
        a.far = eo_render::camera::FAR_CITY_FAR_M; // (`--far-city`) the play camera reaches across the Bay
    }
    if let Some(on) = screen_gi {
        a.look.screen_gi = on;
        a.look.dome_env = on;
        a.look.dome_yield = on;
        a.look.ao_albedo = on;
        a.look.occluder_light = on && a.look.lighting.ambient_volume > 0;
        a.look.sun_bounce = on && a.look.lighting.far_shadows > 0;
    }
    if let Some(on) = wet_surfaces {
        a.look.sky.wet_surfaces = on;
        a.look.sky.wet_relief = on;
        a.look.sky.screen_reflect = on;
        a.look.sky.lamp_streaks = on;
        a.look.sky.probe_sky = on && a.look.lighting.probe_grid > 0;
    }
    if o.dive.is_some() && !raw.iter().any(|f| f == "--no-underwater-habitats") {
        a.underwater_habitats = true;
    }
    crate::apply_cove_look(&mut a, raw);
    if look_defaults {
        play_look_defaults(raw, &mut a, &mut g);
        a.play_globals = Some(g.clone());
    }
    crate::apply_natural_grass(&mut a, raw);
    crate::quality::apply_photoreal_bundle(raw, &mut a);
    if crate::streetscape_look_auto_in(raw) {
        g.streetscape_look.get_or_insert(true);
        g.aged_signs.get_or_insert(true);
        g.real_paving.get_or_insert(true);
        g.matte_lane_paint.get_or_insert(true);
        g.market_brick.get_or_insert(true);
        let has_flag = |on: &str, off: &str| raw.iter().any(|s| s == on || s == off);
        if !has_flag("--street-pbr", "--no-street-pbr") {
            a.look.street_pbr = true;
        }
        if !has_flag("--wire-light", "--no-wire-light")
            && raw.iter().rev().find(|s| *s == "--night-photometry" || *s == "--no-night-photometry").map(|s| s.as_str()) != Some("--no-night-photometry")
        {
            a.look.sky.wire_light = true;
        }
        if !has_flag("--lamp-streaks", "--no-lamp-streaks")
            && raw.iter().rev().find(|s| *s == "--wet-surfaces" || *s == "--no-wet-surfaces").map(|s| s.as_str()) != Some("--no-wet-surfaces")
        {
            a.look.sky.lamp_streaks = true;
        }
        if look_defaults {
            a.play_globals = Some(g.clone());
        }
    }
    crate::quality::apply_dynamic_lighting(raw, &mut a);
    crate::quality::apply_light_field(raw, &mut a);
    if let Some(name) = &o.dive {
        anyhow::ensure!(crate::ocean_habitat::STARTS.iter().any(|s| s.0 == name), "unknown swim site {name}; choose bay, black-point, pacific, channel, east-bay, south-bay, shelf, reef or kelp");
        anyhow::ensure!(a.look.ocean_life && a.look.water, "playable dive sites require --underwater-habitats and water");
    }
    if o.ride_train.is_some() {
        anyhow::ensure!(interactive_play && a.agents && o.render, "--ride-train requires interactive play with rendered agents");
        anyhow::ensure!(g.subway == Some(true) && flag_default(raw, "--trains", "--no-trains", true), "--ride-train requires --subway and --trains");
        a.look.rail_lighting = flag_default(raw, "--rail-lighting", "--no-rail-lighting", true);
    }
    if o.boat_drive {
        anyhow::ensure!(!o.bench && o.dive.is_none() && o.physics_location.is_none() && !o.gate_drive && !o.beaver_spawn && !o.subway_spawn && o.spawn.is_none(),
            "--drive-boat selects the interactive starting location");
        anyhow::ensure!(a.moving_boats(),
            "--drive-boat requires water, boats and boat motion at floating docks with props enabled");
    }
    if a.bicycle {
        anyhow::ensure!(o.bench || a.agents && o.render, "--ride-bicycle needs the agent renderer in interactive play");
        anyhow::ensure!(o.dive.is_none() && !o.gate_drive && !o.boat_drive && o.physics_location.is_none(),
            "--ride-bicycle starts beside the bicycle on land");
    }
    daily_life_options(raw, &mut a);
    if a.npc.daily {
        o.npc_interact = flag_default(raw, "--npc-interact", "--no-npc-interact", true);
        o.pedestrian_physics = flag_default(raw, "--pedestrian-physics", "--no-pedestrian-physics", o.npc_interact);
    }
    a.boat_interiors |= a.vehicle_entry && !raw.iter().any(|s| s == "--no-boat-interiors");
    anyhow::ensure!(o.bench || (!o.record_physics && o.replay_physics.is_none()), "physics route recording and replay require --play --bench");
    anyhow::ensure!(o.physics_location.is_none() || (!o.bench && o.dive.is_none()), "--physics-location selects the interactive starting location");
    if o.record_physics {
        anyhow::ensure!(o.segments.as_ref().is_none_or(|ss| ss.iter().all(|s| trace::supported_route(s))),
            "--record-physics supports walk_player, drive_player and keyboard_drive");
    }
    if o.bench {
        anyhow::ensure!(o.frames != Some(0), "--frames must be positive for a play benchmark");
        if let Some(segments) = &o.segments {
            for (i, name) in segments.iter().enumerate() {
                let route = name.as_str();
                anyhow::ensure!(
                    PLAYER_ROUTES.contains(&route) || swim_bench::ROUTES.contains(&route)
                        || jump_bench::ROUTES.contains(&route) || route == tap_bench::ROUTE,
                    "unknown play route {route:?} in --segments"
                );
                anyhow::ensure!(!segments[..i].contains(name), "duplicate play route {route:?} in --segments");
            }
        }
    }
    if o.vehicle.model == VehicleModel::LocalCoupe {
        if raw.iter().any(|arg| arg == "--no-local-coupe") {
            o.vehicle.model = VehicleModel::Sedan;
        } else {
            anyhow::ensure!(a.agents || !o.render, "local coupe requires the agent renderer");
        }
    }
    if a.game.vehicle_materials { a.look.car_materials = 1; }
    crate::bus_livery_needs(&mut a);
    o.vehicle.validated()?;
    crate::flags::resolve_cli(raw, &mut a.look);
    let fade = a.npc.daily;
    crate::agents::launch::apply(&mut a, raw, fade, g.people_capsules.unwrap_or(false));
    a.lighting_launch = crate::flags::lumen::Launch::resolve(raw, &mut a.look);
    crate::drive_switches::launch(raw);
    // The play look drives with the weighted camera (the boom trails, the lens rides its
    // spring, the aim leads), unshaken; any of the feel's own switches decides instead.
    let asked = |s: &String| matches!(s.as_str(), "--camera-feel" | "--no-camera-feel" | "--camera-shake" | "--no-camera-shake");
    if look_defaults && !raw.iter().any(|s| asked(s) || s == "--no-measured-defaults") {
        o.camera_feel = eo_player::camera::feel::FeelSwitches { on: true, no_shake: true };
    }
    o.head_bob = o.head_bob.or(Some(look_defaults));
    a.apply_lake_defaults(raw);
    Ok((a, o, g))
}

/// `--play`'s tier before the switches are read: High, with the grade-separated
/// roads, tunnels, Real-Time GI (`--realtime-gi`), ReSTIR DI / MegaLights
/// (`--restir-di`), and near-field hero people (`--npc-hero`); any explicit
/// `--quality`, `--no-structures`, `--no-tunnels`, `--no-realtime-gi`,
/// `--no-restir-di` / `--no-megalights`, `--no-npc-hero`, or granular kill
/// switch later on the line overrides it. Shared with main.rs for `--play-look`.
pub fn play_tier(tier: &mut crate::quality::Switches) -> Result<()> {
    tier.take("--quality", Some("high"))?;
    tier.take("--structures", None)?;
    tier.take("--tunnels", None)?;
    tier.take("--realtime-gi", None)?;
    tier.take("--restir-di", None)?;
    tier.take("--npc-hero", None)?;
    Ok(())
}

/// The play look over `a` (after `tier.apply` and `apply_cove_look`): every
/// merged feature `--play` promotes to a default, each with its
/// `--no-<feature>` kill switch read from `raw`. Shared with main.rs, so
/// `--shots`, `--scene-cards`, `--clip` and `--bench` with `--play-look` draw
/// exactly the frame the player sees.
/// Round 3 of the blind review (residents, pigeons, pier piles): off in the play
/// look until their cost comes down; `--play-round3` turns the three on. (The
/// stations, which passed the same round, are map places: step 13.)
const ROUND3: (&str, &str) = ("--play-round3", "--no-play-round3");

pub fn play_look_defaults(raw: &[String], a: &mut Args, g: &mut PlayGlobals) {
    g.people_motions = Some(a.people_motions);
    play_look_defaults_with(a, g, &mut |on, off, group| match group {
        Some(grp) if grp == ROUND3 => group_flag_default(raw, on, off, grp.0, grp.1, false),
        Some((g_on, g_off)) => group_flag_default(raw, on, off, g_on, g_off, true),
        None if on == "--dof" => flag_default(
            raw, on, off,
            flag_default(raw, "--portrait-dof", "--no-portrait-dof", false)
                || flag_default(raw, "--player-focus", "--no-player-focus", false),
        ),
        None => flag_default(raw, on, off, true),
    });
    // Direct choices win over the glass and hybrid room presets.
    if let Some(on) = crate::last_switch_in(raw, "unified-reflect") {
        a.look.unified_reflect = on;
    }
    if let Some(on) = crate::last_switch_in(raw, "window-sunlight") {
        a.look.window_sunlight = on;
    }
    // Preserve explicit opt-in bits (`--scan-colour`, `--texture-stream`, `--cluster-hzb`)
    // that are not part of `PLAY_DEFAULT_SWITCH_BITS`.
    if let Some(m) = g.pbr_pipeline_mask.as_mut() {
        *m |= eo_render::pbr_pipeline::mask_from_args(raw) & !eo_render::pbr_pipeline::PLAY_DEFAULT_MASK;
    }
    // Boarding safety uses a veto, even if the positive flag follows it.
    a.boat_interiors = !raw.iter().any(|s| s == "--no-boat-interiors");
}

/// Every switch `play_look_defaults` reads, both forms (main.rs accepts them
/// with `--play-look` even where it has no switch of its own).
pub fn play_look_switches() -> &'static [String] {
    static NAMES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| {
        let mut a = base_args();
        let mut tier = crate::quality::Switches::default();
        play_tier(&mut tier).expect("the play tier's own switches parse");
        tier.apply(&mut a); // so every switch behind a tier condition is read too
        let mut names = Vec::new();
        play_look_defaults_with(&mut a, &mut PlayGlobals::default(), &mut |on, off, group| {
            names.extend([on.to_string(), off.to_string()]);
            if let Some((g_on, g_off)) = group {
                names.extend([g_on.to_string(), g_off.to_string()]);
            }
            true
        });
        names.sort();
        names.dedup();
        names
    })
}

/// Every switch pair `play_look_defaults` reads, with whether the play look
/// turns it on when neither form is given (`--switch-census`, EN12).
pub(crate) fn play_look_default_table() -> Vec<(String, String, bool)> {
    let mut a = base_args();
    let mut tier = crate::quality::Switches::default();
    if play_tier(&mut tier).is_err() {
        return Vec::new();
    }
    tier.apply(&mut a);
    let raw = vec!["--play-look".to_string()];
    let mut rows = Vec::new();
    play_look_defaults_with(&mut a, &mut PlayGlobals::default(), &mut |on, off, group| {
        let on_by_default = match group {
            Some(grp) if grp == ROUND3 => group_flag_default(&raw, on, off, grp.0, grp.1, false),
            Some((g_on, g_off)) => group_flag_default(&raw, on, off, g_on, g_off, true),
            None if on == "--dof" => false,
            None => flag_default(&raw, on, off, true),
        };
        rows.push((on.to_string(), off.to_string(), on_by_default));
        true // read every pair, as `play_look_switches` does
    });
    rows.sort();
    rows.dedup();
    rows
}

/// Whether play's own parser (`--play`) takes `name`: Ok, or its error (`--switch-census`).
pub(crate) fn census_parse(name: &str) -> Result<()> {
    parse_full(&["--play".to_string(), name.to_string()]).map(|_| ())
}

/// Use the same habitat dependencies for the title settings and play.
/// Each caller supplies its own defaults and the order of explicit choices.
pub(crate) fn apply_reef_layers(a: &mut Args, mut select: impl FnMut(&str, &str, bool) -> bool) {
    let sea = &mut a.look;
    sea.ocean_life = select("--ocean-life", "--no-ocean-life", sea.ocean_life);
    sea.ocean_reef = sea.ocean_life && select("--ocean-reef", "--no-ocean-reef", sea.ocean_reef);
    sea.coastal_habitat = sea.ocean_reef && select("--coastal-habitat", "--no-coastal-habitat", sea.coastal_habitat);
    let rocks = sea.reef_kelp || sea.reef_materials || sea.reef_canopy_light || sea.reef_rocks;
    let rocky = sea.coastal_habitat && select("--rocky-reef", "--no-rocky-reef", rocks);
    sea.water_optics = select("--water-optics", "--no-water-optics", sea.water_optics);
    sea.dive_detail = select("--dive-detail", "--no-dive-detail", sea.dive_detail);
    sea.reef_materials = rocky && select("--reef-materials", "--no-reef-materials", sea.reef_materials);
    sea.dive_daylight = sea.coastal_habitat && select("--dive-daylight", "--no-dive-daylight", sea.dive_daylight) && sea.water_optics;
    sea.reef_kelp = rocky && select("--reef-kelp", "--no-reef-kelp", sea.reef_kelp);
    sea.reef_canopy_light = rocky && select("--reef-canopy-light", "--no-reef-canopy-light", sea.reef_canopy_light) && sea.water_optics;
    sea.reef_rocks = rocky && select("--reef-rocks", "--no-reef-rocks", rocky);
}

fn play_look_defaults_with(
    a: &mut Args,
    g: &mut PlayGlobals,
    query: &mut dyn FnMut(&str, &str, Option<(&str, &str)>) -> bool,
) {
    if query("--virtual-geometry", "--no-virtual-geometry", None)
        && a.geometry != crate::cluster_scene::Geometry::Clustered
    {
        a.geometry = crate::cluster_scene::Geometry::Virtual;
    }
    // Promote every merged Metal-safe AAA feature group into the default playable game mode
    // while preserving every canonical group switch and granular `--no-<feature>` kill switch.
    // 1. Diveable SF coastal habitats, kelp reefs, rocky intertidal & underwater optics (`--underwater-habitats`)
    let uh = query("--underwater-habitats", "--no-underwater-habitats", None);
    a.underwater_habitats = uh;
    apply_reef_layers(a, |on, off, _| query(on, off, Some(("--underwater-habitats", "--no-underwater-habitats"))));
    let cove = query("--cove-detail", "--no-cove-detail", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.cove_detail = cove;
    a.look.cove_detail = cove;
    a.look.cove_canopy = cove && query("--cove-canopy", "--no-cove-canopy", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.look.cove_sediment = cove && query("--cove-sediment", "--no-cove-sediment", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.look.cove_daylight = cove && query("--cove-daylight", "--no-cove-daylight", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.cove_pile_contact = cove && query("--cove-pile-contact", "--no-cove-pile-contact", Some(("--underwater-habitats", "--no-underwater-habitats")));
    let intertidal = cove && query("--black-point-intertidal", "--no-black-point-intertidal", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.black_point_intertidal = intertidal;
    a.black_point_rockweed = intertidal && query("--black-point-rockweed", "--no-black-point-rockweed", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.look.dive_exposure = query("--dive-exposure", "--no-dive-exposure", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.look.sky.cove_cumulus = (uh || cove) && a.look.sky.clouds;
    // 2. Playable furnished 21 Beaver Street house in the city map (keeps downtown spawn unless `--beaver-house`/`--house-*` asked)
    if query("--beaver-house", "--no-beaver-house", None) {
        a.beaver_house = true;
        if query("--house-finishes", "--no-house-finishes", None) {
            a.house_finishes = true;
            if query("--house-patina", "--no-house-patina", None) {
                a.house_patina = true;
                if query("--house-furniture", "--no-house-furniture", None) {
                    a.house_furniture = true;
                    if query("--house-photo", "--no-house-photo", None) {
                        a.house_photo = true;
                        a.house_photo_lod = query("--house-photo-lod", "--no-house-photo-lod", None);
                    }
                }
            }
        }
    }
    a.gas_station = query("--gas-station", "--no-gas-station", None);
    g.landmark_trim = Some(query("--landmark-trim", "--no-landmark-trim", None));
    g.bridge_detail = Some(query("--bridge-detail", "--no-bridge-detail", None));
    g.garage_structures = Some(query("--garage-structures", "--no-garage-structures", None));
    g.garage_lights = Some(query("--garage-lights", "--no-garage-lights", None));
    g.grove_trees = Some(query("--grove-trees", "--no-grove-trees", None));
    g.enterable_houses = Some(query("--enterable-houses", "--no-enterable-houses", None));
    g.lot_surface = Some(query("--lot-surface", "--no-lot-surface", None));
    g.lot_cars = Some(query("--lot-cars", "--no-lot-cars", None));
    // 3. Street PBR, rear yards, surveyed street trees & surveyed streets
    g.play_street_defaults = query("--street-pbr", "--no-street-pbr", None);
    g.play_facade_defaults = a.look.aaa_buildings != 0;
    g.yard_detail = Some(query("--yard-detail", "--no-yard-detail", None));
    a.props2.tree_keep = query("--tree-keep", "--no-tree-keep", Some(("--street-trees", "--no-street-trees")));
    a.props2.tree_sizes = query("--tree-sizes", "--no-tree-sizes", Some(("--street-trees", "--no-street-trees")));
    a.props2.tree_species = query("--tree-species", "--no-tree-species", Some(("--street-trees", "--no-street-trees")));
    a.props2.inventory_trees = query("--inventory-trees", "--no-inventory-trees", Some(("--street-trees", "--no-street-trees")));
    g.road_wear = Some(query("--road-wear", "--no-road-wear", Some(("--street-pbr", "--no-street-pbr"))));
    g.pavement_age = Some(query("--pavement-age", "--no-pavement-age", Some(("--street-pbr", "--no-street-pbr"))));
    g.street_tapers = Some(query("--street-tapers", "--no-street-tapers", Some(("--street-survey", "--no-street-survey"))));
    g.bikeways = Some(query("--bikeways", "--no-bikeways", Some(("--street-survey", "--no-street-survey"))));
    // the bike lane's green at the standards' colour (eo-street `bikeway::srgb_bytes`; with `--bikeways`)
    g.bike_lane_green = Some(query("--bike-lane-green", "--no-bike-lane-green", None));
    // (`--white-posts`, `--matte-lane-paint`: opt-in, not in the play look; parse_full reads them)
    g.survey_parking = Some(query("--survey-parking", "--no-survey-parking", Some(("--street-survey", "--no-street-survey"))));
    g.midblock_crossings = Some(query("--midblock-crossings", "--no-midblock-crossings", Some(("--street-survey", "--no-street-survey"))));
    // Market Street's footways in the surveyed red brick herringbone (eo-street `special_paving`, HALS CA-164)
    g.market_brick = Some(query("--market-brick", "--no-market-brick", None));
    // (TE1, S16) `--one-ground` and `--street-relief` are opt-in, not the play look's, until their
    // captures, bench and gate; `street_geometry_switch` reads them in every parser
    // Vegetation V1/V2: each street species' own distant forms (`--species-lod`), the SF
    // species table's street forms, and the cited size corrections and young-tree sizing
    // (`--allometry-fix`, `--young-trees`, read with `--tree-sizes`). Each its own switch.
    g.species_lod = Some(query("--species-lod", "--no-species-lod", None));
    a.props2.species_table = query("--species-table", "--no-species-table", None);
    a.props2.allometry_fix = query("--allometry-fix", "--no-allometry-fix", None);
    a.props2.young_trees = query("--young-trees", "--no-young-trees", None);
    // (V4) the hero species grown by the arbor generator, their leaves in the leaf pipeline
    a.props2.arbor = query("--arbor", "--no-arbor", None);
    a.props2.leaf_pbr = query("--leaf-pbr", "--no-leaf-pbr", None);
    // (the blind review of 2026-12-05: five critics, each switch judged on its own poses, on
    // against off; a switch passes when, on every pose, at most one critic prefers it off and no
    // defect of the on image alone is reported by two) the grown arbor trees (5-0 on both poses),
    // the falling leaves (2-0-3 and 0-0-5), the palms' leaflets (5-0), the crown hulls (1-1-3)
    a.props2.arbor2 = query("--arbor2", "--no-arbor2", None);
    // (`--arbor-fit`, with `--arbor2`) not read here: opt-in (`--play --arbor-fit`, `--play-look
    // --arbor-fit`) until matched captures and a blind review put it in the play look
    a.props2.leaf_fall = query("--leaf-fall", "--no-leaf-fall", None);
    // (the leaf-shapes round of 2026-12-12, on in play at the owner's word on 12-13) the 306
    // survey species' models with natural leaves, the close leaf geometry cut into each kind's
    // own leaves, the Brisbane box's own leaves, and the photoreal, geometry and plane-crown
    // impostors. `--no-photoreal-trees` takes its impostors with it.
    let survey = query("--photoreal-trees", "--no-photoreal-trees", None);
    a.props2.photoreal_trees = survey;
    a.props2.photoreal_impostors = survey && query("--photoreal-impostors", "--no-photoreal-impostors", Some(("--photoreal-trees", "--no-photoreal-trees")));
    a.props2.natural_leaves = query("--natural-leaves", "--no-natural-leaves", None);
    a.props2.leaf_geometry = query("--leaf-geometry", "--no-leaf-geometry", None);
    a.props2.leaf_shapes = query("--leaf-shapes", "--no-leaf-shapes", None);
    a.props2.botanical_box = query("--botanical-box", "--no-botanical-box", None);
    a.props2.box_growth = query("--box-growth", "--no-box-growth", None);
    a.props2.tree_impostors = query("--tree-impostors", "--no-tree-impostors", None);
    a.props2.geometry_impostors = query("--geometry-impostors", "--no-geometry-impostors", None);
    a.props2.plane_crowns = query("--plane-crowns", "--no-plane-crowns", None);
    a.palm_leaflets =query("--palm-leaflets", "--no-palm-leaflets", None);
    g.tree_crowns = Some(query("--tree-crowns", "--no-tree-crowns", None));
    // (the AAA vegetation programme, wave 1) its switches, each with its `--no-` form; carried
    // inert by the base (V0) until its package lands; `--veg-baseline` turns them all off
    // (props.rs `VegSwitches::resolved`)
    for (on, off, f) in crate::props::VegSwitches::SWITCHES {
        *f(&mut a.props2.veg) = query(on, off, None);
    }
    // 5b. Sky track (San Francisco's fair-weather cumulus; the haze in the sky's own medium)
    a.look.sky.fair_cumulus = query("--fair-cumulus", "--no-fair-cumulus", None);
    a.look.sky.haze_medium = query("--haze-medium", "--no-haze-medium", None);
    // the far city in the air's own haze away from the sun (`--far-haze`: the skyline aerial's
    // day pull-back toward the sun only) and its far glass filtered by its pixel footprint
    // (`--far-filter`); each `--no-` form draws the far city as before
    a.look.far_haze = query("--far-haze", "--no-far-haze", None);
    a.look.far_filter = query("--far-filter", "--no-far-filter", None);
    a.look.sky.sky_ground_light = query("--sky-ground-light", "--no-sky-ground-light", None);
    a.look.sky.deck_sun = query("--deck-sun", "--no-deck-sun", None);
    a.look.sky.ground_light = query("--ground-light", "--no-ground-light", None);
    a.look.sky.cloud_fringe = query("--cloud-fringe", "--no-cloud-fringe", None);
    a.look.photo_tonemap = query("--photo-tonemap", "--no-photo-tonemap", None);
    a.look.hyper_tonemap = query("--hyper-tonemap", "--no-hyper-tonemap", None);
    a.look.sky.god_rays = query("--god-rays", "--no-god-rays", None);
    a.look.sky.marine_fog = query("--marine-fog", "--no-marine-fog", None);
    // 4. Light track (`--soft-shadows`, `--screen-gi`)
    a.look.dome_env = query("--dome-env", "--no-dome-env", Some(("--screen-gi", "--no-screen-gi")));
    a.look.dome_yield = query("--dome-yield", "--no-dome-yield", Some(("--screen-gi", "--no-screen-gi")));
    a.look.ao_albedo = query("--ao-albedo", "--no-ao-albedo", Some(("--screen-gi", "--no-screen-gi")));
    a.look.occluder_light = a.look.lighting.ambient_volume > 0 && query("--occluder-light", "--no-occluder-light", Some(("--screen-gi", "--no-screen-gi")));
    a.look.sun_bounce = a.look.lighting.far_shadows > 0 && query("--sun-bounce", "--no-sun-bounce", Some(("--screen-gi", "--no-screen-gi")));
    a.look.screen_gi = query("--screen-gi", "--no-screen-gi", None);
    a.look.soft_shadows = query("--soft-shadows", "--no-soft-shadows", None);
    a.look.rt_contact = query("--rt-contact", "--no-rt-contact", None);
    a.look.radiance_cache = a.look.radiance_cache && query("--radiance-cache", "--no-radiance-cache", Some(("--realtime-gi", "--no-realtime-gi")));
    // 5. Reflect track (`--wet-surfaces`)
    a.look.sky.wet_surfaces = query("--wet-surfaces", "--no-wet-surfaces", None);
    a.look.sky.screen_reflect = query("--screen-reflect", "--no-screen-reflect", Some(("--wet-surfaces", "--no-wet-surfaces")));
    a.look.sky.wet_relief = a.look.sky.wet_surfaces && query("--wet-relief", "--no-wet-relief", Some(("--wet-surfaces", "--no-wet-surfaces")));
    a.look.sky.lamp_streaks = query("--lamp-streaks", "--no-lamp-streaks", Some(("--wet-surfaces", "--no-wet-surfaces")));
    a.look.sky.probe_sky = a.look.lighting.probe_grid > 0 && query("--probe-sky", "--no-probe-sky", Some(("--wet-surfaces", "--no-wet-surfaces")));
    // 6. Vehicles track (`--car-finish`; Metal-safe set with `--tunnels`: car-lamps/car-wet remain opt-in due to MTLCompilerService abort)
    a.look.car_materials = u8::from(query("--car-materials", "--no-car-materials", Some(("--car-finish", "--no-car-finish"))));
    a.look.car_contact = u8::from(query("--car-contact", "--no-car-contact", Some(("--car-finish", "--no-car-finish"))));
    a.look.car_reflections = u8::from(query("--car-reflections", "--no-car-reflections", Some(("--car-finish", "--no-car-finish"))));
    a.look.car_finish = u8::from(query("--car-finish", "--no-car-finish", None));
    // the fleet-v4 car bodies (`--fleet-v4`): on in the play look since the gated merge of
    // 2026-11-30 (blind A/B 6-1-2 against fleet-v3, no frame cost); `--no-fleet-v4` draws fleet-v3's.
    a.fleet_v4 = query("--fleet-v4", "--no-fleet-v4", None);
    a.studio_cars = query("--studio-cars", "--no-studio-cars", Some(("--fleet-v4", "--no-fleet-v4")));
    // the next road cars (`--fleet-v5`): on in the play look on the owner's word of 2026-12-25;
    // `--no-fleet-v5` draws the studio car it replaces. A line without the studio cars has none of
    // these either, unless it asks for them.
    a.fleet_v5 = query("--fleet-v5", "--no-fleet-v5", Some(("--studio-cars", "--no-studio-cars")));
    // the new city bus and patrol sedan, on the owner's word of 2026-12-25; their kill switches
    // draw the fleet's own
    a.sf_city_bus = query("--sf-city-bus", "--no-sf-city-bus", Some(("--studio-cars", "--no-studio-cars")));
    // (`--walk-in-vehicles`) the doors are the new bus's; local play only
    a.walk_in_vehicles = query("--walk-in-vehicles", "--no-walk-in-vehicles", Some(("--sf-city-bus", "--no-sf-city-bus")));
    a.sf_patrol_sedan = query("--sf-patrol-sedan", "--no-sf-patrol-sedan", Some(("--studio-cars", "--no-studio-cars")));
    g.car_panels = Some(query("--car-panels", "--no-car-panels", Some(("--car-finish", "--no-car-finish"))));
    g.car_density = Some(query("--car-density", "--no-car-density", Some(("--car-finish", "--no-car-finish"))));
    let car_rt = query("--car-rt", "--no-car-rt", None);
    g.car_rt = Some(car_rt);
    g.car_rt_maps = Some(car_rt && query("--car-rt-maps", "--no-car-rt-maps", None));
    // cars fold up in a crash (the owner's word, 2026-12-24), with the crash record they fold and
    // are drawn by; of the rest of `--car-full` only the stickers are on, and `--no-car-full` turns the record off
    // (online: net.rs `cars_fold`)
    let car_damage = query("--car-damage", "--no-car-damage", Some(("--car-full", "--no-car-full")));
    g.car_damage = Some(car_damage);
    g.crash_crumple = Some(car_damage && query("--crash-crumple", "--no-crash-crumple", None));
    // the cars' stickers and the parcel vans' brands (the owner's word, 2026-12-25)
    g.car_decals = Some(query("--car-decals", "--no-car-decals", Some(("--car-full", "--no-car-full"))));
    // the interior's and trim's grain, from the surface library (external/vehicle-surfaces)
    g.car_surfaces = Some(query("--car-surfaces", "--no-car-surfaces", None));
    // the cabin lit through its windows, readable from the seat (the owner's word on the driver's view, 2026-12-25)
    g.car_day_glass = Some(query("--car-day-glass", "--no-car-day-glass", Some(("--car-full", "--no-car-full"))));
    // the owner's word of 2026-12-25: a person whom a car hits is not one stiff shape
    g.struck_joints = Some(query("--struck-joints", "--no-struck-joints", None));
    // the owner's word of 2026-12-25: a driver in every driven car, and parked cars are hit too
    g.all_drivers = Some(query("--all-drivers", "--no-all-drivers", None));
    g.parked_knock = Some(query("--parked-knock", "--no-parked-knock", None));
    g.traffic_street_plan = Some(query("--traffic-street-plan", "--no-traffic-street-plan", None));
    if a.game.vehicle_materials || a.look.car_lamps > 0 || a.look.car_wet > 0 {
        a.look.car_materials = 1;
    }
    // 7. People & Crowds track (`--crowd`)
    let crowd = query("--crowd", "--no-crowd", None);
    // (V3) the distant trees as octahedral impostors of the near tier's own forms
    a.props2.tree_impostors = query("--tree-impostors", "--no-tree-impostors", None);
    g.crowd = Some(crowd);
    g.people_groups = Some(crowd && query("--people-groups", "--no-people-groups", None));
    g.people_crosswalks = Some(crowd && query("--people-crosswalks", "--no-people-crosswalks", None));
    g.people_windows = Some(crowd && query("--people-windows", "--no-people-windows", None));
    g.people_stagger = Some(crowd && query("--people-stagger", "--no-people-stagger", None));
    g.people_evening = Some(crowd && query("--people-evening", "--no-people-evening", None));
    g.people_space = Some(crowd && query("--people-space", "--no-people-space", None));
    g.people_shading = Some(query("--people-shading", "--no-people-shading", Some(("--crowd", "--no-crowd"))));
    g.people_bounce = Some(query("--people-bounce", "--no-people-bounce", Some(("--crowd", "--no-crowd"))));
    g.people_capsules = Some(query("--people-capsules", "--no-people-capsules", Some(("--crowd", "--no-crowd"))));
    g.people_lamps = Some(query("--people-lamps", "--no-people-lamps", Some(("--crowd", "--no-crowd"))));
    g.people_motion = Some(query("--people-motion", "--no-people-motion", Some(("--crowd", "--no-crowd"))));
    g.people_idles = Some(query("--people-idles", "--no-people-idles", Some(("--crowd", "--no-crowd"))));
    g.people_gait = Some(query("--people-gait", "--no-people-gait", Some(("--crowd", "--no-crowd"))));
    g.hero_locomotion = Some(query("--hero-locomotion", "--no-hero-locomotion", None));
    g.npc_hero_gait = Some(query("--npc-hero-gait", "--no-npc-hero-gait", Some(("--crowd", "--no-crowd"))));
    // 8. Night photometry, lit interiors, luminaires & signal spill (`--night-photometry`, `--signals`)
    a.look.sky.night_photometry = query("--night-photometry", "--no-night-photometry", None);
    a.look.sky.lamp_bounce = query("--lamp-bounce", "--no-lamp-bounce", Some(("--night-photometry", "--no-night-photometry")));
    a.look.sky.urban_sky = query("--urban-sky", "--no-urban-sky", Some(("--night-photometry", "--no-night-photometry")));
    a.look.sky.office_floors = query("--office-floors", "--no-office-floors", Some(("--night-photometry", "--no-night-photometry")));
    a.look.sky.room_depth = query("--room-depth", "--no-room-depth", Some(("--night-photometry", "--no-night-photometry")));
    a.look.sky.lamp_units = query("--lamp-units", "--no-lamp-units", Some(("--night-photometry", "--no-night-photometry")));
    let lum = query("--luminaires", "--no-luminaires", Some(("--night-photometry", "--no-night-photometry")));
    a.look.sky.luminaires = lum;
    a.props2.luminaires = lum;
    a.look.sky.rear_lamps = query("--rear-lamps", "--no-rear-lamps", Some(("--night-photometry", "--no-night-photometry")));
    a.look.sky.neon_lights = query("--neon-lights", "--no-neon-lights", None);
    a.look.sky.vehicle_signal_lights = query("--vehicle-signal-lights", "--no-vehicle-signal-lights", Some(("--car-signals", "--no-car-signals")));
    let sig = query("--signals", "--no-signals", None);
    a.look.sky.signal_spill = sig && query("--signal-spill", "--no-signal-spill", Some(("--night-photometry", "--no-night-photometry")));
    a.look.sky.lit_rooms = query("--lit-rooms", "--no-lit-rooms", Some(("--night-photometry", "--no-night-photometry")));
    a.look.sky.wire_light = query("--wire-light", "--no-wire-light", Some(("--night-photometry", "--no-night-photometry")));
    // 9. Nature track (subsurface foliage, palms, hillside turf & relief)
    let mut nat = 0u32;
    for (on, off, bit) in [
        ("--foliage-light", "--no-foliage-light", eo_render::look::NATURE_FOLIAGE),
        ("--temporal-lod-fade", "--no-temporal-lod-fade", eo_render::look::NATURE_LOD_FADE),
        ("--turf", "--no-turf", eo_render::look::NATURE_TURF),
        ("--palm-detail", "--no-palm-detail", eo_render::look::NATURE_PALM),
        ("--hill-cover", "--no-hill-cover", eo_render::look::NATURE_HILLS),
        ("--ground-cover", "--no-ground-cover", eo_render::look::NATURE_COVER),
        ("--bare-ground", "--no-bare-ground", eo_render::look::NATURE_BARE),
        ("--palm-variety", "--no-palm-variety", eo_render::look::NATURE_PALM_VARIETY),
        ("--crown-light", "--no-crown-light", eo_render::look::NATURE_CROWN),
        ("--far-palms", "--no-far-palms", eo_render::look::NATURE_FAR_PALMS),
        ("--prop-far-shadow", "--no-prop-far-shadow", eo_render::look::NATURE_PROP_FAR),
        ("--hill-relief", "--no-hill-relief", eo_render::look::NATURE_HILL_RELIEF),
        ("--leaf-shade", "--no-leaf-shade", eo_render::look::NATURE_LEAF_SHADE),
        ("--wet-foliage", "--no-wet-foliage", eo_render::look::NATURE_WET_FOLIAGE),
        ("--lawn-albedo", "--no-lawn-albedo", eo_render::look::NATURE_LAWN_ALBEDO),
        ("--lawn-pattern", "--no-lawn-pattern", eo_render::look::NATURE_LAWN_PATTERN),
        ("--lawn-tone", "--no-lawn-tone", eo_render::look::NATURE_LAWN_TONE),
        ("--lawn-keep", "--no-lawn-keep", eo_render::look::NATURE_LAWN_KEEP),
    ] {
        if query(on, off, None) {
            nat |= bit;
        }
    }
    a.look.nature = nat;
    g.palm_detail = Some(nat & eo_render::look::NATURE_PALM != 0);
    // (`--mown-grass`) OSM's mown grass planted and toned as lawn, not as wild grassland
    g.mown_grass = Some(query("--mown-grass", "--no-mown-grass", None));
    // (`--lawn-mix`, `--lawn-kinds`, `--lawn-photoreal`, `--foliage-photoreal`) warm SF lawn palette/mix, blade kinds, photoreal turf and foliage
    g.lawn_mix = Some(query("--lawn-mix", "--no-lawn-mix", None));
    g.lawn_kinds = Some(query("--lawn-kinds", "--no-lawn-kinds", None));
    g.lawn_photoreal = Some(query("--lawn-photoreal", "--no-lawn-photoreal", None));
    g.foliage_photoreal = Some(query("--foliage-photoreal", "--no-foliage-photoreal", None));
    // (`--clump-sward`) global 4K patchy park/yard turf PBR, 1:1 3D multi-species blades, rolling wind, and olive-cypress foliage harmony (on in `--play` and `--play-look`; off on default `medium`)
    a.look.clump_sward = query("--clump-sward", "--no-clump-sward", None);
    // (`--corridor-grass`) photorealistic corridor hillside grass blades, Market St open-parcel ground cover & Filbert/Embarcadero understory
    g.corridor_grass = Some(query("--corridor-grass", "--no-corridor-grass", None));
    // (`--vlog-street-assets`) citywide SF street-vlog 4K hero props & maximized shipped street-prop reuse
    g.vlog_street_assets = Some(query("--vlog-street-assets", "--no-vlog-street-assets", None));
    // (`--street-props-4k`) Cycles-baked 4K PBR hero upgrades for recurring sidewalk street furniture
    g.street_props_4k = Some(query("--street-props-4k", "--no-street-props-4k", None));
    // (`--frontage-paths`) 4K CC0 residential/commercial entry paths, beveled path curbs, and narrow between-building side passages
    g.frontage_paths = Some(query("--frontage-paths", "--no-frontage-paths", None));
    // (`--real-switchbacks`) localized 1:1 curve-aligned 4K brick switchbacks, curved architectural concrete retaining walls, flanking brick stairs, and terraced gardens
    g.real_switchbacks = Some(query("--real-switchbacks", "--no-real-switchbacks", None));
    // AAA PBR & Geometry Pipeline + Earth-wide `--tag-materials` (4K Chinatown dragon lamp, 4K BC7 hero props,
    // Toksvig rough-mips, unified GGX BRDF, hex anti-tiling, micro-detail, age model, far surface, POM,
    // mesh decals, screen culling, auto-LODs, 4K trim sheets, beveled/rounded/organic/smooth-UV polish):
    // ON by default in `--play` and `--play-look` with individual `--no-<feature>` kill switches; default `medium` stays untouched.
    g.rough_mips = Some(query("--rough-mips", "--no-rough-mips", None));
    let mut pbr_mask = 0u32;
    for &(on, off, bit) in &eo_render::pbr_pipeline::PLAY_DEFAULT_SWITCH_BITS {
        if query(on, off, None) {
            pbr_mask |= bit;
        }
    }
    g.pbr_pipeline_mask = Some(pbr_mask);
    // (`--optics-pbr`, `--aged-signs`) remain opt-in until reviewed under the visual gate (AGENTS.md).
    // V8. The street's ground plants (eo-props `ground_plants`; the owner's word of 2026-11-29:
    // default in the game): every part on, each `--no-<part>` turning its part off and
    // `--no-ground-plants` all of them.
    let all = query("--ground-plants", "--no-ground-plants", None);
    a.props2.native_street_grass = query("--native-street-grass", "--no-native-street-grass", None);
    // (`--caused-weeds` and `--planted-areas` are opt-in, outside the four parts: only their own bits are kept)
    a.props2.ground_plants &= if all { eo_props::ground_plants::OPT_IN } else { 0 };
    for (on, off, bit) in eo_props::ground_plants::PARTS {
        if query(on, off, None) && all {
            a.props2.ground_plants |= bit;
        }
    }
    // 10. Camera model under cinematic look (tone, white balance, lens halation, flare, print)
    // The aperture shapes the existing defocus and metered flares. The extra
    // cylindrical streak layer (--anamorphic-lens) stays independently selectable.
    a.look.anamorphic = query("--anamorphic", "--no-anamorphic", None);
    a.look.sky.cine_camera = a.look.look.is_cinematic() && query("--cine-camera", "--no-cine-camera", None);
    if a.look.sky.cine_camera {
        let mut cb = 0u32;
        for &(on, off, bit) in CAMERA_LAYERS {
            if query(on, off, None) {
                cb |= bit;
            }
        }
        // Keep explicitly requested camera options (`--camera-chroma`, `--anamorphic-lens`,
        // `--shade-exposure` and `--daylight-shoulder`) out of the standard play bundle.
        let opt_in = eo_render::cine_post::CAM_BIT_CHROMA
            | eo_render::cine_post::CAM_BIT_ANAMORPHIC
            | eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE
            | eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER;
        a.look.sky.cam_bits = cb | (a.look.sky.cam_bits & opt_in);
    } else {
        a.look.sky.cam_bits = 0;
    }
    // 10a. Authentic 35mm film shadow tone, optical halation, subtle vignetting & film grain
    // (`--cinematic-shaders` / `--no-cinematic-shaders`; on in `--play` / `--play-look`, off on default `medium`).
    a.look.cinematic_shaders = a.look.look.is_cinematic() && query("--cinematic-shaders", "--no-cinematic-shaders", None);
    // 10b. Pillar 5 camera & post-processing polish (on in --play / --play-look; every switch individually toggleable; DRS stays OFF by default per R36)
    let tsr_q = query("--tsr", "--no-tsr", None);
    a.look.sky.tsr = if a.look.sky.cmaa2 || a.look.sky.metalfx { a.look.sky.tsr && tsr_q } else { tsr_q };
    a.look.sky.taa_polish = query("--taa-polish", "--no-taa-polish", None);
    a.look.sky.rcas = query("--rcas", "--no-rcas", None);
    a.look.sky.auto_exposure_v2 = query("--auto-exposure-v2", "--no-auto-exposure-v2", None);
    // Gameplay stays sharp unless a deliberate focus or cinematic effect is requested.
    a.look.sky.dof = query("--dof", "--no-dof", None);
    a.look.sky.motion_blur = query("--motion-blur", "--no-motion-blur", None);
    a.look.sky.bloom_karis = query("--bloom-karis", "--no-bloom-karis", None);
    a.look.sky.motion_vectors = query("--motion-vectors", "--no-motion-vectors", None);
    a.look.aniso_16x = query("--aniso-16x", "--no-aniso-16x", None);
    a.look.procedural_aa = query("--procedural-aa", "--no-procedural-aa", None);
    a.look.z_stabilize = query("--z-stabilize", "--no-z-stabilize", None);
    // 10c. Hardware RT glass reflections and Stage 2 Hybrid 3D rooms
    // (on in --play / --play-look; off in plain/tier runs; every switch individually toggleable).
    let glass_rt = query("--glass-rt", "--no-glass-rt", None);
    a.look.glass_rt = glass_rt;
    if glass_rt {
        if query("--rt-reflect", "--no-rt-reflect", None) {
            a.look.lighting.rt_reflect = true;
        }
    }
    a.look.unified_reflect |= glass_rt;
    // (`--rt-shadows`: out of the play look since 2026-12-03, opt-in as in every tier: it
    // cut straight-edged sunlit blocks into the leaf shadows on the road, PR #49's street
    // regression; the tier's own switch, `quality.rs`, still turns it on.)
    let hybrid_rooms = query("--hybrid-rooms", "--no-hybrid-rooms", None);
    a.look.hybrid_rooms = hybrid_rooms;
    a.look.window_sunlight |= glass_rt || hybrid_rooms;
    // 11. (the blind review of 2026-12-05, as in section 3) the cinematic shaders (1-0-4 and
    // 4-1-0), the night's unlit fill (3-1-1 and 3-0-2), the windows' glass (4-1-0 and 1-1-3),
    // the RT refinement (0-1-4 and 0-0-5, as `--glass-rt` alone turns it on), the kit's relief
    // (5-0 on both poses) and the walk-in supermarket (4-1-0 and 5-0-0)
    a.look.cinematic_shaders = query("--cinematic-shaders", "--no-cinematic-shaders", None);
    g.night_light = Some(query("--night-light", "--no-night-light", None));
    g.window_glass = Some(query("--window-glass", "--no-window-glass", None));
    a.look.rt_refine = query("--rt-refine", "--no-rt-refine", None);
    g.kit_relief = Some(query("--kit-relief", "--no-kit-relief", None));
    a.supermarket = query("--supermarket", "--no-supermarket", None);
    // 12. (the blind review's third round, 2026-12-05; off unless `--play-round3`) the residents (4-0-1 where they show),
    // the pigeons (0-1-4) and the pier piles (1-0-4). The residents' parts alone: the hero
    // renderer's switches and `--no-npc-dogs` stay as they were given.
    let life = query("--npc-life", "--no-npc-life", Some(ROUND3));
    (a.npc.routines, a.npc.vehicles, a.npc.social, a.npc.props) = (life, life, life, life);
    a.pigeons = query("--pigeons", "--no-pigeons", Some(ROUND3));
    let piles = eo_render::ocean_life::ENV_PIER_PILES;
    if query("--pier-piles", "--no-pier-piles", Some(ROUND3)) {
        a.look.habitat_env |= piles;
    } else {
        a.look.habitat_env &= !piles;
    }
    // 13. The map's real places (owner, 2026-12-08): places that stand in San Francisco are part
    // of the map, not looks waiting on a review. Golden Gate Park with all 27 of its layers
    // (`--no-golden-gate-park-all` clears them, any one `--no-park-*` its own), and the underground
    // stations (5-0 on both street poses in round 3) with their baked art (5-0 on both platforms).
    const PARK: (&str, &str) = ("--golden-gate-park-all", "--no-golden-gate-park-all");
    for (off, layer) in a.park_layers_mut() {
        let on = format!("--{}", &off["--no-".len()..]);
        *layer = query(&on, off, Some(PARK));
    }
    let subway = query("--subway", "--no-subway", None);
    g.subway = Some(subway);
    g.subway_art = Some(query("--subway-art", "--no-subway-art", None));
    // The stations' own light, as `--subway` brings it on the literal line (quality.rs `subway_seen`)
    // and as round 3 reviewed them: the interior volumes, the station patina and the GI that follows
    // the patina, each with its `--no-` switch. Without the stations, what the tier set stays.
    let volumes = query("--interior-volumes", "--no-interior-volumes", None);
    let patina = query("--station-patina", "--no-station-patina", None);
    let station_gi = query("--station-gi", "--no-station-gi", None);
    if subway {
        a.look.interior_volumes |= volumes;
        a.look.station_patina = patina;
        a.look.station_gi = patina && station_gi;
    } else if eo_render::kit::enterable_houses() && eo_render::enterable::house_interior_detail() {
        a.look.interior_volumes |= volumes;
    }
    // 14. Waterfront corridor architectural fidelity, citywide transit island architecture,
    //     civic plaza furniture, and clear-glass arcade storefront depth (`--no-<feature>` kill switches).
    g.ferry_architecture = Some(query("--ferry-architecture", "--no-ferry-architecture", None));
    g.ferry_interior = Some(query("--ferry-interior", "--no-ferry-interior", None));
    let ts = query("--transit-stops", "--no-transit-stops", None);
    g.transit_stops = Some(ts);
    g.transit_stop_furniture = Some(ts && query("--transit-stop-furniture", "--no-transit-stop-furniture", None));
    g.corridor_plaza_arch = Some(query("--corridor-plaza-arch", "--no-corridor-plaza-arch", None));
    g.shop_depth = Some(query("--shop-depth", "--no-shop-depth", None));
}

fn load_world(args: &Args) -> Result<World> {
    // (`--no-street-near-ring` off) the street drawn near wherever a body collides with it (eo-render street.rs)
    eo_render::street::set_collision_ring(pworld::LOAD_RADIUS_M as f32, crate::solids::street_near_ring());
    crate::load_world_with_footways(args, true, true)
}

/// Only replace the footprint prisms when the Palace's column barriers are installed.
/// BuildingSet indexes each footprint by its centroid, including the curved wings.
fn open_palace_arches(buildings: &mut BuildingSet, records: &[eo_data::Building], surfaces: &[eo_landmarks::promenade::Surfaces]) {
    if !surfaces.iter().any(|s| s.name == eo_landmarks::palace::NAME && !s.barrier.is_empty()) { return; }
    remove_palace_prisms(buildings, records, eo_landmarks::palace::event_hall());
}

fn remove_palace_prisms(buildings: &mut BuildingSet, records: &[eo_data::Building], hall: bool) {
    use eo_landmarks::palace;
    // Bounds of the rotunda, peristyles and exhibition hall OSM rings in sf-city.json.gz. Their centroids
    // scale with the map even when the reconstructed columns stay life-sized.
    let [lo, hi] = [[-2655.0, -2910.0], [-2500.2, -2610.0]].map(|p| {
        let [x, z] = eo_data::groundscale::plan(p);
        pworld::TileKey::of(x, z)
    });
    for x in lo.x..=hi.x {
        for z in lo.z..=hi.z {
            if let Some(ids) = buildings.by_tile.get_mut(&pworld::TileKey { x, z }) {
                ids.retain(|&i| {
                    let id = records[i as usize].id.trim_start_matches("sf-building-");
                    !(palace::CLAIMS.contains(&id) || hall && id == palace::HALL_RECORD)
                });
            }
        }
    }
}

/// The collision world over the loaded city: every footprint as its JS prism
/// (lifted by the construction lift the renderer uses), standing on the drawn
/// street surface (eo-street: carpet, carriageway, kerbs, sidewalks) when the
/// streets are loaded, else on the elevation grid.
pub(crate) fn collision_world(
    world: &World,
    threads: usize,
    access: bool,
) -> Result<(CollisionWorld, Option<crate::house::Door>)> {
    collision_world_in_region(world, threads, access, None)
}

fn collision_world_in_region(
    world: &World, threads: usize, access: bool, planet: Option<Arc<eo_data::planet::Terrain>>,
) -> Result<(CollisionWorld, Option<crate::house::Door>)> {
    let lift = eo_assets::placement::PlacementConstants::load()?.construction_lift_m;
    // (`--enterable-houses`) each building's prism its own collider, so a house can stand open
    let mut buildings = BuildingSet::from_city(&world.city, lift).with_separate_prisms(eo_render::kit::enterable_houses());
    buildings.open_tunnel_approaches(world.structures.as_deref());
    let mut decks = if access {
        eo_net::game::landmark_decks(&world.elevation)
    } else if world.landmarks.is_some() {
        pworld::Decks { parts: vec![eo_net::game::base_bridge_walk(&world.elevation)], ..Default::default() }
    } else {
        pworld::Decks::default()
    };
    if world.landmarks.is_some() && !world.structures.as_ref().is_some_and(|s| s.has_landmark_roads()) {
        decks.parts.extend(eo_net::game::bridge_roads(&world.paths, &world.elevation)?);
    }
    decks.parts.extend(world.promenades.iter().map(pworld::DeckPart::from));
    open_palace_arches(&mut buildings, &world.city.buildings, &world.promenades);
    if !world.footway_decks.is_empty() {
        decks.parts.push(pworld::DeckPart {
            name: "landmark paving".into(),
            walk: world.footway_decks.iter().map(|tri| tri.map(|p| p.map(f64::from))).collect(),
            ..Default::default()
        });
    }
    let elevation = Arc::new(world.elevation.clone());
    if !world.dock_walls.is_empty() {
        decks.parts.push(pworld::DeckPart {
            name: "floating dock sides and piles".into(),
            barrier: world.dock_walls.clone(),
            ..Default::default()
        });
    }
    let ground: Arc<dyn GroundProvider> = match &world.street {
        Some(s) => {
            let g = StreetGround::new(s.world.clone(), world.structures.clone());
            // (`--garage-structures`) the terrain the scene leaves out under the garages
            Arc::new(match &world.garage_cuts {
                Some(c) => g.with_extra_cuts(c.clone()),
                None => g,
            })
        }
        None => Arc::new(ElevationGround(elevation.clone())),
    };
    let ground: Arc<dyn GroundProvider> = if eo_player::world_ground::mountain_collision_enabled() {
        let openings = world.structures.as_ref().map(|s| s.road_openings());
        let outcrops = eo_player::world_ground::OutcropColliders::from_global(openings).map(Arc::new);
        let region = if let Some(terrain) = planet {
            use eo_player::world_ground::{FarshoreDem, PlanetDem, RegionalDem};
            let fallback = world.farshore.clone().map(|t| Arc::new(FarshoreDem::new(t)) as Arc<dyn RegionalDem>);
            let dem = PlanetDem::city(terrain, elevation.clone(), eo_data::geo::GeoFrame::of_city(&world.city.meta), fallback)?;
            eo_player::WorldGround::new(ground, elevation, Some(Arc::new(dem)))
        } else {
            eo_player::WorldGround::with_farshore(ground, elevation, world.farshore.clone())
        };
        Arc::new(region.with_detail_or_cached_relief().with_outcrops(outcrops))
    } else {
        ground
    };
    let ground: Arc<dyn GroundProvider> = match &world.park {
        Some(park) => Arc::new(crate::park::ParkGround { base: ground, park: park.clone() }),
        None => ground,
    };
    if let Some(house) = &world.house {
        let index = world.city.buildings.iter().position(|b| crate::house::owns(&b.id)).unwrap();
        for ids in buildings.by_tile.values_mut() { ids.retain(|&id| id as usize != index); }
        decks.parts.push(house.collision.clone());
    }
    if let Some(sm) = &world.supermarket {
        // (`--supermarket`) the market's own floor, walls and fixtures in place of its footprint's box
        if let Some(index) = world.city.buildings.iter().position(|b| crate::supermarket::owns(&b.id)) {
            for ids in buildings.by_tile.values_mut() { ids.retain(|&id| id as usize != index); }
        }
        decks.parts.push(sm.collision.clone());
    }
    if let Some(gs) = &world.gas_station {
        // (`--gas-station`) the station's own slab and solids in place of its two records' boxes, and
        // no collision where the phantom footprint stands (open ground in OpenStreetMap and the aerial)
        for (index, b) in world.city.buildings.iter().enumerate() {
            if crate::gas_station::owns(&b.id) || crate::gas_station::is_phantom(&b.id) {
                for ids in buildings.by_tile.values_mut() { ids.retain(|&id| id as usize != index); }
            }
        }
        decks.parts.push(gs.collision.clone());
    }
    if let Some(park) = &world.park {
        park.exclude_walkable_buildings(&world.city, &mut buildings);
    }
    if let Some(s) = world.street.as_ref().filter(|_| eo_kit::garages::enabled()) {
        // (`--garage-structures`) each garage's decks, ramps, walls and columns in place of its footprint's box
        for (key, part) in crate::garage_decks::collision_parts(&s.world) {
            if let Some(index) = world.city.buildings.iter().position(|b| b.id == key) {
                for ids in buildings.by_tile.values_mut() { ids.retain(|&id| id as usize != index); }
            }
            decks.parts.push(part);
        }
    }
    // the drawn solids besides the ground, the street and the prisms (solids.rs, eo-player solids.rs)
    let mut solids: Vec<Arc<dyn eo_player::solids::SolidSource>> = vec![];
    if let Some(ls) = &world.landmark_solids {
        if eo_player::solids::claimed_prism_swap() {
            let (dropped, kept) = crate::solids::drop_claimed_prisms(&world.city, &world.landmark_claims, ls, &mut buildings);
            eprintln!("collision: {dropped} claimed records take the landmark's own walls for their prism ({kept} keep it)");
        }
        solids.push(ls.clone());
    }
    let (kit_prisms, kit_parts) = (eo_player::solids::kit_prisms(), eo_player::solids::kit_part_colliders());
    if let Some(s) = world.street.as_ref().filter(|_| kit_prisms || kit_parts) {
        let claimed: std::collections::HashSet<usize> = world.city.buildings.iter().enumerate()
            .filter(|(_, b)| world.landmark_claims.contains(b.id.trim_start_matches("sf-building-")))
            .map(|(i, _)| i)
            .collect();
        solids.push(Arc::new(crate::solids::KitSolids::new(world.kit_city_shared.clone(), s.world.clone(), Arc::new(claimed), kit_prisms, kit_parts)));
    }
    if eo_player::solids::prop_colliders() {
        crate::solids::want_props();
        solids.push(Arc::new(crate::solids::prop_slot().clone()));
    }
    if crate::yards::fences_are_solid() {
        solids.push(Arc::new(crate::yards::fence_slot().clone()));
    }
    let ground = crate::ocean_habitat::swim_ground(world, ground);
    let mut collision = CollisionWorld::new(ground, Arc::new(buildings.with_decks(decks).with_solids(solids)), threads);
    // (`--car-damage`) play's own world is authoritative: it keeps the cars' crash record
    if eo_player::damage::car_damage() {
        collision.damage.set_mode(eo_player::damage::DamageMode::Record);
    }
    collision.breakaway.set_on(eo_player::breakaway::breakaway_props());
    // play's own world takes the late solids (kit, props) as they arrive; a lockstep one shuts them out
    collision.buildings.open_late_solids();
    // (the door's leaf is cut from the scene's vertices: once the renderer has taken them, as
    // in the play bench's routes, there is no door to open and the doorway keeps its collision)
    let door = world.house.as_ref().filter(|_| !world.scene_released).map(|house| {
        crate::house::Door::new(house, &world.scene, world.house_vertex_base, &mut collision)
    }).transpose()?;
    Ok((collision, door))
}

/// Market Street sidewalk pose 3 m outside Embarcadero Station's central street
/// entrance, aligned with the descending stair side so walking forward enters the
/// concourse cleanly (`--embarcadero` / `--spawn-subway`).
pub(crate) fn embarcadero_spawn(elevation: &eo_data::ElevationGrid) -> Result<(DVec3, f64)> {
    let dims = eo_landmarks::subway::dimensions()?;
    let station = eo_landmarks::subway::station(crate::station::STATION)?;
    let built = eo_landmarks::subway_deck::build_on_terrain(station, dims, &|x, z| elevation.sample(x, z).unwrap_or(0.0))?;
    let (eye, _) = built.deck.deck_camera;
    let well = built
        .wells
        .iter()
        .min_by(|a, b| {
            let d = |w: &eo_landmarks::subway_well::Well| (w.p[0] - eye[0]).hypot(w.p[1] - eye[2]);
            d(a).total_cmp(&d(b))
        })
        .ok_or_else(|| anyhow!("Embarcadero station has no street entrance"))?;
    // Looking down the well, the stair sits on the +r (right) side and the up-escalator on the -r (left) side.
    let [x, z] = well.xz(-3.0, well.half * 0.5);
    let yaw = well.u[0].atan2(well.u[1]);
    Ok((DVec3::new(x, well.top_y, z), yaw))
}

/// Friendly concise floor label for station elevator HUD prompts.
fn elevator_floor_label(name: &str) -> String {
    match name {
        "concourse" => "Concourse".into(),
        "light rail platform" => "Muni".into(),
        "regional rail platform" => "BART".into(),
        "Market Street" => "Market Street".into(),
        other => {
            let mut chars = other.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        }
    }
}

/// Format an interactive station elevator HUD state (`eo_player::lift::LiftHud`) into `(key_badge, label)`.
pub(crate) fn format_lift_hud_prompt(hud: &eo_player::lift::LiftHud) -> (String, String) {
    use eo_player::lift::LiftHud;
    match hud {
        LiftHud::Call { .. } => ("E".into(), "Call Elevator".into()),
        LiftHud::Arriving { .. } => ("...".into(), "Elevator Arriving".into()),
        LiftHud::Board { .. } => ("WASD".into(), "Walk In to Board".into()),
        LiftHud::SelectFloor { current_stop, stops, .. } => {
            if stops.len() == 2 {
                let other = 1 - (*current_stop).min(1);
                ("E".into(), format!("Ride to {}", elevator_floor_label(&stops[other])))
            } else {
                let list = stops
                    .iter()
                    .enumerate()
                    .map(|(i, s)| format!("{} {}", i + 1, elevator_floor_label(s)))
                    .collect::<Vec<_>>()
                    .join("  ");
                let key = if stops.len() <= 1 { "E".into() } else { format!("1-{}", stops.len()) };
                (key, format!("{list}  (E: ride)"))
            }
        }
        LiftHud::DoorsClosing { target_name, .. } => ("...".into(), format!("Doors Closing — {}", elevator_floor_label(target_name))),
        LiftHud::Riding { target_name, .. } => ("...".into(), format!("Riding to {}", elevator_floor_label(target_name))),
    }
}

/// (`--npc-behavior` / `--npc-stories`) Interaction reach & timing constants.
pub(crate) const NPC_TALK_RANGE_M: f32 = 4.5;
pub(crate) const NPC_SHOVE_RANGE_M: f32 = 2.8;
pub(crate) const NPC_CARJACK_RANGE_M: f32 = 3.8;
pub(crate) const NPC_STOREFRONT_RANGE_M: f32 = 5.0;
pub(crate) const NPC_HUD_RANGE_M: f32 = 3.8;
pub(crate) const NPC_SPRINT_BUMP_SPEED_MPS: f64 = 3.2;
pub(crate) const NPC_SPRINT_BUMP_RANGE_M: f32 = 0.85;
pub(crate) const NPC_SPRINT_BUMP_COOLDOWN_S: f64 = 1.2;
pub(crate) const NPC_TOAST_DURATION_S: f64 = 2.5;

/// (`--npc-behavior` / `--npc-stories`) Contextual proximity & toast inputs for `compute_hud_prompt`.
/// When both `behavior` and `stories` are false (default), `compute_hud_prompt` returns `None`
/// for all NPC prompts (strict OFF parity).
#[derive(Clone, Debug, Default)]
pub(crate) struct NpcHudContext<'a> {
    pub behavior: bool,
    pub stories: bool,
    pub near_occupied_car: bool,
    pub near_storefront: bool,
    pub near_npc: bool,
    pub toast: Option<&'a str>,
}

/// (`--npc-behavior` / `--npc-stories`) Discrete keyboard interaction resolved on foot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NpcKeyAction {
    Greet(u32),
    Shove(u32),
    Strike(u32),
    RobStore(u32),
    BrandishWeapon,
}

/// Pure resolver for live on-foot `KeyT` / `KeyG` / `Shift+G` / `KeyX` interactions.
/// Strict no-op (`None`) whenever `behavior` and `stories` are both OFF, or when not on foot,
/// in photo/fly mode, or during vehicle entry/exit animations.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_npc_key_action(
    code: winit::keyboard::KeyCode,
    shift: bool,
    on_foot: bool,
    photo_on: bool,
    fly_on: bool,
    car_access_active: bool,
    behavior: bool,
    stories: bool,
    nearest_talk_npc: Option<u32>,
    nearest_shove_npc: Option<u32>,
    nearest_storefront: Option<u32>,
) -> Option<NpcKeyAction> {
    if !(behavior || stories) || !on_foot || photo_on || fly_on || car_access_active {
        return None;
    }
    match code {
        winit::keyboard::KeyCode::KeyT => nearest_talk_npc.map(NpcKeyAction::Greet),
        winit::keyboard::KeyCode::KeyG if stories => {
            if shift {
                nearest_shove_npc.map(NpcKeyAction::Strike)
            } else {
                nearest_shove_npc.map(NpcKeyAction::Shove)
            }
        }
        winit::keyboard::KeyCode::KeyX if stories => match nearest_storefront {
            Some(shop_id) => Some(NpcKeyAction::RobStore(shop_id)),
            None => Some(NpcKeyAction::BrandishWeapon),
        },
        _ => None,
    }
}

/// Pure resolver for `KeyF` occupied-traffic-car carjack hook (strictly gated on `stories`,
/// on foot, not near a player car/bicycle/boat, within `NPC_CARJACK_RANGE_M`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_occupied_carjack_target(
    stories: bool,
    on_foot: bool,
    photo_on: bool,
    fly_on: bool,
    car_access_active: bool,
    player_vehicle_nearby: bool,
    occupied_car: Option<(u32, f32)>,
) -> Option<u32> {
    if !stories || !on_foot || photo_on || fly_on || car_access_active || player_vehicle_nearby {
        return None;
    }
    occupied_car
        .filter(|&(_, dist)| dist <= NPC_CARJACK_RANGE_M)
        .map(|(car_id, _)| car_id)
}

/// (`--npc-behavior` / `--npc-stories`) Per-NPC sprint-bump cooldowns and transient 2.5 s HUD toast.
#[derive(Default)]
pub(crate) struct NpcLiveState {
    bump_cooldowns: std::collections::HashMap<u32, f64>,
    toast: Option<(String, f64)>,
}

impl NpcLiveState {
    pub(crate) fn show_toast(&mut self, msg: impl Into<String>, now_s: f64) {
        self.toast = Some((msg.into(), now_s + NPC_TOAST_DURATION_S));
    }

    pub(crate) fn active_toast(&self, now_s: f64) -> Option<&str> {
        self.toast
            .as_ref()
            .filter(|(_, until)| now_s < *until)
            .map(|(msg, _)| msg.as_str())
    }

    /// Evaluate automatic sprint-bump physical shove when moving fast on foot
    /// (`horiz_speed >= 3.2 m/s`) within `0.85 m` of an NPC, enforcing a per-NPC `1.2 s` cooldown.
    /// Strict no-op (`None`) when `stories_enabled` is false.
    pub(crate) fn check_sprint_bump(
        &mut self,
        stories_enabled: bool,
        on_foot_eligible: bool,
        horiz_speed: f64,
        nearest_npc: Option<(u32, Vec3, f32)>,
        now_s: f64,
    ) -> Option<u32> {
        if !stories_enabled || !on_foot_eligible || horiz_speed < NPC_SPRINT_BUMP_SPEED_MPS {
            return None;
        }
        let (npc_id, _, dist) = nearest_npc?;
        if dist > NPC_SPRINT_BUMP_RANGE_M {
            return None;
        }
        if self
            .bump_cooldowns
            .get(&npc_id)
            .is_some_and(|&last| now_s - last < NPC_SPRINT_BUMP_COOLDOWN_S)
        {
            return None;
        }
        if self.bump_cooldowns.len() > 64 {
            self.bump_cooldowns
                .retain(|_, &mut t| now_s - t < NPC_SPRINT_BUMP_COOLDOWN_S * 2.0);
        }
        self.bump_cooldowns.insert(npc_id, now_s);
        Some(npc_id)
    }
}

/// Contextual on-screen HUD prompt priority during on-foot `--play`:
/// 1. Interactive station elevator prompt (call / walk in / floor select / riding).
/// 2. Legacy tower elevator prompt (`E: Take Elevator — ...`) or in-car floor choice.
/// 3. Active Embarcadero SubwayLife prompt (Faregate tap / Ticket Required / TVM / Agent Booth / OK toast).
/// 4. Opt-in `--npc-living` / `--npc-behavior` / `--npc-stories` status toast & contextual prompts
///    (strictly `None` when both `npc_behavior` and `npc_stories` are OFF).
pub(crate) fn compute_hud_prompt(
    player: &Player,
    cw: &CollisionWorld,
    subway_life: Option<&crate::subway_life::SubwayLife>,
    npc: Option<&NpcHudContext<'_>>,
    photo_on: bool,
    fly_on: bool,
) -> Option<(String, String)> {
    if photo_on || fly_on || player.mode != Mode::OnFoot {
        return None;
    }
    // (`--walk-in-vehicles`)
    if let Some(p) = player.walk_in_prompt(cw) {
        return Some(("F".into(), p.into()));
    }
    if let Some(hud) = player.lift_hud(cw) {
        return Some(format_lift_hud_prompt(&hud));
    }
    if let Some(p) = player.lift_prompt(cw) {
        return Some(("E".into(), format!("Take Elevator — {}", crate::fade::prompt_text(&p))));
    }
    if let Some((other, now)) = player.lift_choice(cw) {
        return Some(("E".into(), crate::fade::choice_text(&other, &now)));
    }
    if let Some(sl) = subway_life {
        if let Some(p) = sl.hud_prompt() {
            return Some(p);
        }
    }
    if let Some(n) = npc {
        if !n.behavior && !n.stories {
            return None;
        }
        if let Some(msg) = n.toast {
            return Some(("!".into(), msg.to_owned()));
        }
        if n.stories && n.near_occupied_car {
            return Some(("F".into(), "Carjack Vehicle".into()));
        }
        if n.stories && n.near_storefront && n.near_npc {
            return Some(("T/G/X".into(), "Talk · Shove · Rob Store".into()));
        }
        if n.stories && n.near_storefront {
            return Some(("X".into(), "Rob Store".into()));
        }
        if n.near_npc {
            return Some(if n.stories {
                ("T / G".into(), "Talk · Shove".into())
            } else {
                ("T".into(), "Talk".into())
            });
        }
    }
    None
}

/// The F action remaining after bus, car-part and other more specific prompts.
/// Use the same reach and obstruction checks as mounting and boarding.
fn vehicle_prompt(
    player: &Player,
    world: &CollisionWorld,
    traffic: impl FnOnce() -> Option<&'static str>,
    ready: impl FnOnce(usize) -> bool,
) -> Option<&'static str> {
    if player.mode != Mode::OnFoot || player.lift.is_some() || player.is_swimming(world)
        || player.aboard_boat(world).is_some() || player.nearby_boat(world).is_some()
    {
        return None;
    }
    if player.nearby_bicycle(world).is_some() {
        return Some("Mount bicycle");
    }
    traffic().or_else(|| player.nearby_vehicle(world).filter(|&i| ready(i)).map(|_| "Enter car"))
}

/// The park, furnished rooms, and boat decks use the character's eye height.
/// Underground transit stations, elevator cabs, and Bay Market default to
/// collision-aware interior third-person (with cab/ceiling clamping), and
/// `first_person` (toggled via `F5`) switches cleanly to first-person anywhere.
/// `kit_room`: the body stands in a room of an open kit house (`KitDoors::room_at`,
/// `--enterable-houses`; `--no-house-eye-camera` keeps the chase camera): the eye camera there too.
fn player_view(player: &mut Player, cw: &CollisionWorld, world: &World, eye_camera: bool, dt: f64, aspect: f64) -> CameraView {
    player_view_ext(player, cw, world, eye_camera, false, None, false, dt, aspect)
}

pub(crate) fn player_view_ext(
    player: &mut Player,
    cw: &CollisionWorld,
    world: &World,
    eye_camera: bool,
    first_person: bool,
    subway_ceiling_y: Option<f64>,
    kit_room: bool,
    dt: f64,
    aspect: f64,
) -> CameraView {
    let feet = player.character.feet();
    // Forced first-person only in tight spaces where a trailing boom has no room (park, house, boat);
    // underground subway concourses, elevator cabs, and Bay Market use bounded interior third-person
    // unless the user toggles first-person (F5).
    let forced_eye = world.park.as_ref().is_some_and(|p| p.contains(feet.x, feet.z))
        || (eye_camera && (world.house.as_ref().is_some_and(|h| h.contains_feet(feet)) || player.aboard_boat(cw).is_some()))
        || kit_room;
    let supermarket_ceil = world.supermarket.as_ref().and_then(|sm| sm.contains_feet(feet).then_some(sm.layout.ceiling_y));
    walk_view(player, cw, forced_eye, first_person, subway_ceiling_y, supermarket_ceil, dt, aspect)
}

/// `player_view_ext` with what it asks the world answered: whether the place is seen by the body's
/// own eye (`forced_eye`), and the ceiling over a market's hall.
#[allow(clippy::too_many_arguments)]
pub(crate) fn walk_view(
    player: &mut Player,
    cw: &CollisionWorld,
    forced_eye: bool,
    first_person: bool,
    subway_ceiling_y: Option<f64>,
    supermarket_ceil: Option<f64>,
    dt: f64,
    aspect: f64,
) -> CameraView {
    let feet = player.character.feet();
    let underground = cw.is_underground(feet.x, feet.z, feet.y);
    let interior = underground || supermarket_ceil.is_some();
    let ceiling_y = underground.then_some(subway_ceiling_y).flatten().or(supermarket_ceil);
    let swimming = player.is_swimming(cw);
    let close = player.on_foot_cam.close_follow;
    player.on_foot_cam.close_follow = close && !swimming;
    let view = player.camera_with_bounds(cw, dt, aspect, interior, ceiling_y);
    player.on_foot_cam.close_follow = close;
    // (`--train-boarding`) in a car the chase boom would go through its wall
    let eye = forced_eye || first_person || player.riding() || player.aboard.is_some();
    if swimming || player.mode != Mode::OnFoot {
        player.view_blend = None;
        return if swimming && eye { eo_player::swim::view(player) } else { on_foot_eye_view(player, eye, view) };
    }
    // a room's threshold (and the first-person key) moves the lens between the two, no cut; out of
    // the eye once the lens behind has room for the body, not while a door frame crushes it
    let leaves = view.body_visible || player.view_blend.is_none_or(|at| at <= 0.0);
    let s = eo_player::camera::view_blend(&mut player.view_blend, eye || !leaves, dt);
    if s <= 0.0 {
        return view;
    }
    let mut seen = on_foot_eye_view(player, true, view);
    // the walking head: what the feet covered since the last frame moves the eye
    if player.head_bob_on && dt > 0.0 {
        let feet = player.drawn_feet();
        let moved = player.head_bob_feet.replace(feet).map_or(DVec3::ZERO, |was| feet - was);
        let moved = if moved.length() > 1.0 { DVec3::ZERO } else { moved / dt };
        let (up, side) = player.head_bob.step(moved.x.hypot(moved.z), moved.y, dt);
        let right = DVec3::new(-player.yaw.cos(), 0.0, player.yaw.sin());
        seen.eye += DVec3::Y * up + right * side;
    }
    view.toward_eye(seen, s, cw)
}

fn on_foot_eye_view(player: &Player, eye: bool, view: CameraView) -> CameraView {
    if player.mode == Mode::OnFoot && eye {
        let crouch_drop = 2. * (eo_player::tuning::capsule::CENTER_FROM_FEET_M - player.character.half_extent_y());
        CameraView {
            // (`--no-player-interp`: the feet at the newest step) the eye over the body as drawn
            eye: player.drawn_feet() + DVec3::Y * (f64::from(crate::bench::EYE_HEIGHT_M) - crouch_drop),
            forward: DVec3::new(player.yaw.sin() * player.pitch.cos(), -player.pitch.sin(), player.yaw.cos() * player.pitch.cos()),
            body_visible: false,
            ..view
        }
    } else {
        view
    }
}

/// Gently lower the third-person camera eye while the player is lounging on the ground,
/// keeping at least `0.38 m` clearance above terrain underneath the lens so slopes never clip.
pub(crate) fn apply_lounge_camera(view: &mut CameraView, cw: &CollisionWorld, drop_m: f64) {
    if drop_m <= 1e-4 {
        return;
    }
    let floor_y = cw.ground.ground_y(view.eye.x, view.eye.z) + 0.38;
    view.eye.y = (view.eye.y - drop_m).max(floor_y).min(view.eye.y);
}

/// Use a motor yacht whose stern faces open water for the local driving start.
pub(super) fn starting_boat(world: &World) -> Option<usize> {
    starting_hull(world, eo_player::harbour::Motor::Yacht)
}

fn starting_hull(world: &World, motor: eo_player::harbour::Motor) -> Option<usize> {
    let fleet = world.fleet.as_ref()?;
    let water = world.water.as_ref()?;
    let clearance = |boat: &eo_player::harbour::Moored| {
        let ahead = DVec3::new(boat.yaw().sin(), 0.0, boat.yaw().cos());
        let stern = DVec3::new(boat.pos[0], 0.0, boat.pos[1]) - ahead * (0.5 * boat.hull.loa + 8.0);
        water.field.signed_at(stern.x, stern.z)
    };
    fleet.boats.iter().enumerate()
        .filter(|(_, boat)| boat.motor == Some(motor))
        .max_by(|(_, a), (_, b)| clearance(a).total_cmp(&clearance(b)))
        .map(|(i, _)| i)
}

/// Put the lens above the cooked cushion and follow the interpolated chassis.
fn workshop_view(view: &mut CameraView, player: &Player, cw: &CollisionWorld, lib: Option<&eo_agents::library::Library>) -> bool {
    let Mode::Driving(i) = player.mode else { return false };
    if player.vehicles[i].spec.config.model != VehicleModel::LocalCoupe { return false; }
    let Some(lib) = lib.filter(|lib| lib.meta.workshop_id.is_some()) else { return false };
    let Some(seat) = lib.model("localCoupe").and_then(|m| lib.meta.driver_cabins.get(&m)) else { return false };
    let (_, rotation) = player.drawn_vehicle_pose(i, cw);
    let eye = Vec3::from_array(seat.seat).as_dvec3() + DVec3::new(0.18, 0.725, 0.);
    let cam = player.drawn_drive_cam();
    let pitch = cam.pitch - eo_player::camera::DriveCamera::default().pitch + 0.30;
    view.eye = player.drawn_vehicle_datum(i, cw) + rotation * eye;
    let turn = rotation * glam::DQuat::from_rotation_y(cam.orbit_yaw) * glam::DQuat::from_rotation_x(pitch);
    view.forward = turn * DVec3::Z;
    view.roll = drive_eye::roll_of(view.forward, turn * DVec3::Y);
    view.fov_deg = 77.;
    view.body_visible = false;
    true
}

/// The player's view as the renderer's camera. It sees from an arm's length everywhere, not indoors
/// alone: at the city camera's half metre a passer-by's face was cut open, and a wall beside the lens.
pub(crate) fn to_camera(v: &CameraView, aspect: f32, far: f32) -> Camera {
    let f = v.forward.normalize_or(DVec3::Z);
    let yaw = f.x.atan2(-f.z) as f32;
    let pitch = f.y.clamp(-1.0, 1.0).asin() as f32;
    Camera { fov_y_deg: v.fov_deg as f32, near: eo_render::camera::INDOOR_NEAR_M, far, roll: v.roll as f32, ..Camera::new(Vec3::new(v.eye.x as f32, v.eye.y as f32, v.eye.z as f32), yaw, pitch, aspect) }
}

fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((p / 100.0 * (s.len() - 1) as f64).round() as usize).min(s.len() - 1)]
}

fn summary(v: &[f64]) -> serde_json::Value {
    json!({ "median": percentile(v, 50.0), "p95": percentile(v, 95.0), "max": percentile(v, 100.0), "n": v.len() })
}

/// Arc length to the steepest point of a route, and the route oriented so it is climbed.
fn uphill_route(path: &[[f64; 2]], elevation: &eo_data::ElevationGrid) -> (Vec<[f64; 2]>, f64) {
    let dense = |p: &[[f64; 2]]| {
        let mut out = vec![(p[0], 0.0)];
        let mut s = 0.0;
        for w in p.windows(2) {
            let l = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            let k = (l / 5.0).ceil().max(1.0) as usize;
            for j in 1..=k {
                let t = j as f64 / k as f64;
                out.push(([w[0][0] + (w[1][0] - w[0][0]) * t, w[0][1] + (w[1][1] - w[0][1]) * t], s + l * t));
            }
            s += l;
        }
        out
    };
    let d = dense(path);
    let mut best = (0.0, 0usize);
    let mut j = 0;
    for i in 0..d.len() {
        while j < d.len() && d[j].1 - d[i].1 < 20.0 {
            j += 1;
        }
        if j >= d.len() {
            break;
        }
        let g = (elevation.ground(d[j].0[0], d[j].0[1]) - elevation.ground(d[i].0[0], d[i].0[1])) / (d[j].1 - d[i].1);
        if g.abs() > best.0 {
            best = (g.abs(), i);
        }
    }
    let i = best.1;
    let j = (i + 4).min(d.len() - 1);
    let rising = elevation.ground(d[j].0[0], d[j].0[1]) > elevation.ground(d[i].0[0], d[i].0[1]);
    if rising {
        (path.to_vec(), d[i].1)
    } else {
        let mut r = path.to_vec();
        r.reverse();
        let total = routes::polyline_length(path);
        (r, total - d[i].1)
    }
}

/// The part of a polyline from arc length `s0` on.
fn from_arc(path: &[[f64; 2]], s0: f64) -> Vec<[f64; 2]> {
    let mut out = vec![];
    let mut s = 0.0;
    for w in path.windows(2) {
        let l = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        if s + l >= s0 {
            if out.is_empty() {
                let t = ((s0 - s) / l.max(1e-9)).clamp(0.0, 1.0);
                out.push([w[0][0] + (w[1][0] - w[0][0]) * t, w[0][1] + (w[1][1] - w[0][1]) * t]);
            }
            out.push(w[1]);
        }
        s += l;
    }
    out
}

struct Gpu<'a> {
    ctx: &'a GpuContext,
    renderer: &'a Renderer,
}

/// The play bench's GPU: context, renderer, colour target and its view, targets, model streaming.
type GpuState = (GpuContext, Renderer, wgpu::Texture, wgpu::TextureView, Targets, ModelRuntime);

fn settle(g: &Gpu, world: &World, models: &mut ModelRuntime, cam: &Camera, timeout_s: f64) -> Result<f64> {
    let t = Instant::now();
    models.set_camera(cam.eye);
    loop {
        models.pump(g.ctx, g.renderer, world, &cam)?;
        g.renderer.update(&g.ctx.queue, cam);
        g.ctx.queue.submit([]);
        let _ = g.ctx.device.poll(wgpu::PollType::Poll);
        if models.settled() || t.elapsed().as_secs_f64() > timeout_s {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    g.ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    Ok(t.elapsed().as_secs_f64() * 1e3)
}

/// A route stalls when its body has moved under this (m, in plan) ...
const STALL_MOVE_M: f64 = 0.5;
/// ... for this long (s): longer than a car's stop at a stop line.
const STALL_S: f64 = 3.0;
/// The stall probe's rays: heights over the feet (m: a car's bumper and a
/// walker's knee, waist, chest and head) and their reach (m: past a car's nose).
const STALL_PROBE_HEIGHTS_M: [f64; 4] = [0.3, 0.9, 1.5, 1.75];
const STALL_PROBE_REACH_M: f64 = 3.0;
/// The margin round a stalled walker's capsule within which a drawn solid's box
/// counts as touching it (m).
const STALL_TOUCH_M: f64 = 0.1;

/// What a stalled body meets (the play bench's `first_stall`): where it is, and
/// the nearest collider (its kind, `CollisionWorld::collider_kind`, and where)
/// along rays in eight directions at a few heights, the driven car left out.
fn stall_probe(cw: &CollisionWorld, player: &Player, pos: DVec3, frame: usize) -> serde_json::Value {
    let car = match player.mode {
        Mode::Driving(k) => player.vehicles.get(k).map(|v| v.body),
        _ => None,
    };
    let mut hits = vec![];
    for h in STALL_PROBE_HEIGHTS_M {
        for k in 0..8 {
            let a = k as f64 * std::f64::consts::FRAC_PI_4;
            let dir = DVec3::new(a.sin(), 0.0, a.cos());
            let from = pos + DVec3::Y * h;
            if let Some(hit) = cw.raycast(from, dir, STALL_PROBE_REACH_M, pworld::layer::WORLD | pworld::layer::STREET, car) {
                let mut j = json!({"kind": cw.collider_kind(hit.collider), "height_m": h, "heading_deg": (a.to_degrees()).round(), "distance_m": (hit.distance * 100.0).round() / 100.0, "at": [hit.point.x, hit.point.y, hit.point.z]});
                // a drawn solid: its source, and the box it met (centre, half extents, yaw)
                if let Some(name) = cw.solid_source_name(hit.collider) {
                    j["source"] = json!(name);
                }
                if let Some((c, half, yaw)) = cw.solid_box_hit(hit.collider, from, dir, STALL_PROBE_REACH_M) {
                    j["box"] = json!({"center": c, "half": half, "yaw": yaw});
                }
                hits.push((hit.distance, j));
            }
        }
    }
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    let near: Vec<serde_json::Value> = hits.into_iter().take(6).map(|h| h.1).collect();
    // on foot: the drawn solids' boxes the capsule's bounds (and a hand's breadth) meet
    let touching: Vec<serde_json::Value> = if matches!(player.mode, Mode::OnFoot) {
        let r = eo_player::tuning::capsule::RADIUS_M + STALL_TOUCH_M;
        let half_h = eo_player::tuning::capsule::CENTER_FROM_FEET_M + STALL_TOUCH_M;
        cw.solid_boxes_near(pos + DVec3::Y * eo_player::tuning::capsule::CENTER_FROM_FEET_M, DVec3::new(r, half_h, r))
            .into_iter()
            .take(8)
            .map(|(h, c, half, yaw)| json!({"source": cw.solid_source_name(h), "center": c, "half": half, "yaw": yaw}))
            .collect()
    } else {
        vec![]
    };
    // every collider whose bounds meet the body's (and a hand's breadth): what it stands on and in
    let (centre, half) = match player.mode {
        Mode::OnFoot => {
            let r = eo_player::tuning::capsule::RADIUS_M + STALL_TOUCH_M;
            (pos + DVec3::Y * eo_player::tuning::capsule::CENTER_FROM_FEET_M, DVec3::new(r, eo_player::tuning::capsule::CENTER_FROM_FEET_M + STALL_TOUCH_M, r))
        }
        _ => (pos + DVec3::Y * STALL_PROBE_HEIGHTS_M[1], DVec3::splat(STALL_PROBE_HEIGHTS_M[1] + STALL_TOUCH_M)),
    };
    let around: Vec<serde_json::Value> = cw
        .colliders_near(centre, half)
        .into_iter()
        .map(|(h, kind, source, lo, hi)| {
            let mut j = json!({"kind": kind, "source": source, "min": lo, "max": hi});
            // a traffic body (traffic_contact.rs): which, parked or driving, its target and its speed (m/s)
            if let Some((id, parked, target)) = cw.contact_traffic.driver_of(h) {
                let speed = cw.physics.colliders.get(h).and_then(|c| c.parent()).and_then(|b| cw.physics.bodies.get(b)).map(|b| b.linvel().length());
                j["traffic"] = json!({"id": id, "parked": parked, "target_mps": target, "speed_mps": speed});
            }
            j
        })
        .collect();
    eprintln!("stall: frame {frame} at ({:.1}, {:.2}, {:.1}) yaw {:.2}: {} touching {} around {}", pos.x, pos.y, pos.z, player.yaw, serde_json::to_string(&near).unwrap_or_default(), serde_json::to_string(&touching).unwrap_or_default(), serde_json::to_string(&around).unwrap_or_default());
    json!({"frame": frame, "at": [pos.x, pos.y, pos.z], "yaw": player.yaw, "mode": format!("{:?}", player.mode), "nearest": near, "touching": touching, "around": around})
}

/// The walk pilot's feelers (the play bench): a walker steps round a solid or
/// a car on its line as a person steps round a parked car or a pole (the pilot walks
/// straight at its next waypoint). A ray at `FEELER_HEIGHT_M` over the feet
/// (over a kerb, and over a stair's risers up to 45 degrees) reaching
/// `FEELER_REACH_M` (past the capsule's radius) along the heading; where it
/// meets a wall (a normal under `FEELER_WALL_NY` up) the heading turns by the
/// first of `FEELER_TURNS_RAD` whose ray is clear, the side it last turned to
/// first.
const FEELER_HEIGHT_M: f64 = 1.0;
const FEELER_REACH_M: f64 = 1.0;
const FEELER_WALL_NY: f64 = 0.5;
const FEELER_TURNS_RAD: [f64; 4] = [0.4, 0.8, 1.2, 1.6];

/// The heading a walker at `feet` takes instead of `yaw` (`FEELER_HEIGHT_M`),
/// and the side it turned to (+1 or -1; `side` kept when it walks straight on).
fn feel_round(cw: &CollisionWorld, feet: DVec3, yaw: f64, side: f64) -> (f64, f64) {
    let blocked = |a: f64| {
        cw.raycast(feet + DVec3::Y * FEELER_HEIGHT_M, DVec3::new(a.sin(), 0.0, a.cos()), FEELER_REACH_M, pworld::layer::WORLD | pworld::layer::VEHICLE, None)
            .is_some_and(|h| h.normal.y.abs() < FEELER_WALL_NY)
    };
    if !blocked(yaw) {
        return (yaw, side);
    }
    for turn in FEELER_TURNS_RAD {
        for s in [side, -side] {
            if !blocked(yaw + s * turn) {
                return (yaw + s * turn, s);
            }
        }
    }
    (yaw, side)
}

const PLAYER_ROUTES: &[&str] = &[
    "walk_player", "drive_player", "keyboard_drive", "car_access", "pedestrian_crossing",
    "boat_access", "boat_board", "fishing_board", "fishing_helm", "sail_helm", "npc_driver",
    "cabins_empty", "cabins_one", "cabins_eight", "bicycle_mount", "bicycle_ride", "van_kerb",
    "fishing_dock", "npc_turn", "house_walk_in", "hero_showcase", "npc_gait_showcase",
];

fn bench(args: &Args, opts: &PlayOpts, process_start: Instant) -> Result<()> {
    // the player steps on this thread: above normal, workers below.
    let raised = args.perf.thread_priority && eo_render::hitch::raise_render_thread();
    eo_render::alloc::claim_render_thread();
    eo_render::hitch::set_worker_priority_lowered(args.perf.thread_priority);
    eprintln!("hitch: main thread priority {} (raised: {raised}); thread cycles per ms {:.0}", eo_render::hitch::thread_priority(), eo_render::hitch::cycles_per_ms());
    let mut world = load_world(args)?;
    let t = Instant::now();
    let walk = routes::walk_route(&world.city, &world.elevation);
    let routes_ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("play bench: data at {:.0} ms, routes {:.0} ms", process_start.elapsed().as_secs_f64() * 1e3, routes_ms);
    let aspect = args.width as f32 / args.height as f32;
    // GPU (optional).
    let gpu_opts = GpuOptions { indirect_validation: args.indirect_validation, force_no_indirect_count: args.no_indirect_count, force_no_count_emulation: args.no_count_emulation, bounded_draws: args.bounded_draws, ..Default::default() };
    let mut gpu_state: Option<GpuState> = None;
    if opts.render {
        let ctx = GpuContext::new(GpuContext::create_instance(&gpu_opts), None, gpu_opts)?;
        let format = crate::display::capture_format(args.hdr);
        let (renderer, bases) = make_renderer(&ctx, &mut world, args, format, false)?;
        let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("play-offscreen"),
            size: wgpu::Extent3d { width: args.width, height: args.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = color.create_view(&Default::default());
        let targets = Targets::new(&ctx.device, args.width, args.height, format, args.msaa);
        let start_eye = Vec3::new(walk.path[0][0] as f32, 0.0, walk.path[0][1] as f32);
        let models = ModelRuntime::start(&mut world, args, bases, start_eye, process_start);
        gpu_state = Some((ctx, renderer, color, view, targets, models));
    }
    // the simulated traffic and people around the player, and the player's body and car.
    let replay = opts.replay_physics.as_deref().map(trace::Trace::load).transpose()?;
    let player_model = replay.as_ref().map_or(opts.vehicle.model, |r| r.vehicle.model);
    let mut agents_rt = gpu_state.as_ref().map(|_| {
        crate::agents::AgentRuntime::start_play(&world, args, [walk.path[0][0], walk.path[0][1], 0.0], player_model, opts.coupe_textures, opts.coupe_optics)
    }).transpose()?;
    // the street props (furniture, trees, signals, signs, overhead, parked cars) in --play too.
    let mut props_rt = gpu_state.as_ref().map(|_| crate::props::PropsRuntime::start(&world, args));
    let mut visual = crate::agents::PlayerVisual::with_paint(&args.game);
    let mut reports = vec![];
    let mut verdicts = vec![];
    let layout = trace::Layout::of(&world, args);
    if let Some(want) = replay.as_ref().and_then(|r| r.layout) {
        anyhow::ensure!(layout.matches_recording(want), "physics trace world differs: expected {want:?}, loaded {layout:?}");
    }
    if let (Some(r), Some(segments)) = (&replay, &opts.segments) {
        anyhow::ensure!(segments.len() == 1 && segments[0] == r.route, "--segments must match the recorded route {}", r.route);
    }
    for &name in PLAYER_ROUTES {
        if replay.as_ref().is_some_and(|r| r.route != name) { continue; }
        let keyboard_drive = name == "keyboard_drive";
        let mut handling = handling_bench::HandlingRun::default();
        let parked_van = name == "van_kerb";
        let dock_to_helm = name == "fishing_dock";
        let npc_turn = name == "npc_turn";
        let access_path = name == "car_access" || parked_van;
        let crossing = name == "pedestrian_crossing";
        // (`--enterable-houses`) walk up a stucco row's stair porch on 37th Avenue and in through its front door
        let walk_in = name == "house_walk_in";
        // Opt-in multi-angle locomotion lookdev showcase (walk -> run -> sprint curve -> 180° pivot -> stop -> idle)
        let hero_showcase = name == "hero_showcase";
        // Opt-in 8-archetype NPC locomotion parade (frames 0..180: 4 distinct walk types; frames 180..360: 4 distinct run types)
        let npc_gait_showcase = name == "npc_gait_showcase";
        let boat_gate = matches!(name, "boat_board" | "fishing_board");
        let boat_access = matches!(name, "boat_access" | "fishing_helm" | "sail_helm") || boat_gate || dock_to_helm;
        let boat_motor = match name {
            "fishing_board" | "fishing_helm" => eo_player::harbour::Motor::Fishing,
            "sail_helm" => eo_player::harbour::Motor::Auxiliary,
            _ => eo_player::harbour::Motor::Yacht,
        };
        let cabin_count = match name { "cabins_empty" => Some(0), "cabins_one" => Some(1), "cabins_eight" => Some(8), _ => None };
        let npc_driver = name == "npc_driver" || cabin_count.is_some() || npc_turn;
        let bicycle_ride = name == "bicycle_ride";
        let bicycle_mount = name == "bicycle_mount" || bicycle_ride;
        let fixed_view = access_path || crossing || boat_access || npc_driver || bicycle_mount;
        let mut recording = (opts.record_physics && !access_path).then(|| trace::Trace::new(name, replay.as_ref().map_or(opts.vehicle, |r| r.vehicle), layout));
        if let Some(only) = &opts.segments {
            if !only.iter().any(|s| s == name) {
                continue;
            }
        } else if replay.is_none() && (fixed_view || keyboard_drive || walk_in || hero_showcase || npc_gait_showcase) {
            continue;
        }
        let walk_entry = if walk_in {
            anyhow::ensure!(opts.render && eo_render::kit::enterable_houses(), "house_walk_in needs a rendered world and --enterable-houses");
            let sw = world.street.as_ref().map(|s| s.world.clone()).ok_or_else(|| anyhow!("house_walk_in needs the streets"))?;
            let kc = eo_kit::city::KitCity::build(&world.city, &eo_kit::tenancy::Tenancy::load(&world.paths.repo_root).map_err(|e| anyhow!("{e}"))?, &eo_kit::city::load_exclusions());
            Some(crate::kit_doors::walk_in_house(&kc, &world.city, &sw).ok_or_else(|| anyhow!("house_walk_in: no stucco row with a stair porch on 37th Avenue"))?)
        } else {
            None
        };
        if npc_driver { anyhow::ensure!(opts.render && args.agents, "{name} needs rendered agents"); }
        let driving = name == "drive_player" || keyboard_drive || crossing;
        if crossing { anyhow::ensure!(opts.render && args.agents, "pedestrian_crossing needs rendered agents"); }
        if access_path {
            anyhow::ensure!(opts.render && args.agents, "car_access needs rendered agents");
        }
        const ACCESS_ENTER: usize = 1;
        const ACCESS_EXIT: usize = 240;
        const ACCESS_FRAMES: usize = 450;
        let (path, steep_s) = uphill_route(&walk.path, &world.elevation);
        // Start far enough before the steepest stretch that the path crosses
        // several blocks on the level and then climbs it.
        let lead = if driving { 500.0 } else { 450.0 };
        let frames = replay.as_ref().map(|r| r.frames.len()).or(opts.frames).unwrap_or(if keyboard_drive { 390 } else if hero_showcase || npc_gait_showcase { 360 } else if crossing { 180 } else if access_path { ACCESS_FRAMES } else if walk_in { 2650 } else if dock_to_helm { 420 } else if boat_access || npc_turn { 150 } else if npc_driver { 90 } else if bicycle_ride { bicycle_bench::FRAMES } else if bicycle_mount { 220 } else if driving { 3600 } else { 7200 });
        let mut cabin_timer = cabin_count.and_then(|_| crate::bench::FrameTimer::new(&gpu_state.as_ref()?.0, frames));
        let path = from_arc(&path, (steep_s - lead).max(0.0));
        let (mut cw, _door) = collision_world(&world, opts.collision_threads, args.landmark_access)?;
        cw.lockstep = recording.is_some() || replay.is_some();
        if cw.lockstep {
            // (a recorded or replayed route's tiles never depend on when the late solids arrived)
            cw.buildings.late_gate.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        let mut start = DVec3::new(path[0][0], world.elevation.ground(path[0][0], path[0][1]), path[0][1]);
        let walk_from = walk_entry.as_ref().map(crate::kit_doors::walk_in_start);
        if let Some(([x, z], _)) = walk_from {
            start = DVec3::new(x, world.elevation.ground(x, z), z);
        }
        let config = if parked_van { VehicleConfig { model: VehicleModel::DeliveryVan, ..opts.vehicle } } else { opts.vehicle };
        let yaw0 = if parked_van {
            let berth = vehicle_scenes::van_kerb(&world, start, config)?;
            start = berth.0;
            berth.1
        } else if let Some((_, yaw)) = walk_from {
            yaw
        } else { (path[1][0] - path[0][0]).atan2(path[1][1] - path[0][1]) };
        let t_spawn = Instant::now();
        cw.load_blocking(start, pworld::LOAD_RADIUS_M);
        let spawn_load_ms = t_spawn.elapsed().as_secs_f64() * 1e3;
        start.y = cw.arrival_y(start.x, start.z);
        let mut player = Player::new(start, yaw0);
        player.swim_options = opts.swim;
        player.on_foot_cam.close_follow = opts.walking_lens.close;
        player.character.smooth_curb_step = opts.smooth_curb_step;
        player.character.jump_assist = args.game.jump_assist; // (`--jump-assist`, game_lane.rs)
        player.camera_feel = opts.camera_feel; // (`--camera-feel`, `--no-camera-shake`)
        player.spawn_config = replay.as_ref().map_or(config, |r| r.vehicle);
        if bicycle_mount {
            let q = glam::DQuat::from_rotation_y(yaw0);
            let side = start + q * DVec3::new(0.93, 0.0, -0.20);
            player.character.teleport_feet(DVec3::new(side.x, cw.surface_beside(start, side.x, side.z), side.z));
            if args.bicycle {
                anyhow::ensure!(player.spawn_bicycle(&mut cw, start, yaw0, opts.bicycle_paint).is_some(), "bicycle_mount: blocked starting position");
            }
            for _ in 0..90 { player.fixed_step(&mut cw, &StepInput::default()); }
        }
        if access_path {
            let car = player.spawn_vehicle(&mut cw, start.x, start.z, yaw0);
            let q = glam::DQuat::from_rotation_y(yaw0);
            let side = start + q * DVec3::new(1.55, 0.0, 0.14) * eo_data::groundscale::vehicles();
            let feet = player.vehicle_footing(&cw, car, side).ok_or_else(|| anyhow!("car_access: driver's side is blocked"))?;
            player.character.teleport_feet(feet);
            for _ in 0..90 {
                player.fixed_step(&mut cw, &StepInput::default());
            }
        }
        if driving {
            player.spawn_vehicle(&mut cw, path[0][0], path[0][1], yaw0);
            if keyboard_drive {
                let target = start + glam::DQuat::from_rotation_y(yaw0) * DVec3::new(0.55, 0.0, 27.0);
                player.spawn_vehicle(&mut cw, target.x, target.z, yaw0 + 0.19);
            }
            let side = start + DVec3::new(yaw0.cos() * 3.0, 0.0, -yaw0.sin() * 3.0);
            player.character.teleport_feet(DVec3::new(side.x, cw.surface_beside(start, side.x, side.z), side.z));
            for _ in 0..60 {
                player.fixed_step(&mut cw, &StepInput::default());
            }
            player.fixed_step(&mut cw, &StepInput { vehicle_toggle: true, ..Default::default() });
            if !matches!(player.mode, Mode::Driving(_)) {
                anyhow::bail!("drive_player: could not enter the car");
            }
            if keyboard_drive { handling.start(&player, &mut cw, yaw0); }
        }
        let mut walk_pilot = WalkPilot::new(path.clone(), true);
        let mut feel_side = 1.0;
        let mut drive_pilot = DrivePilot::new(path.clone(), 50.0 / 3.6);
        let dt = eo_player::tuning::FIXED_STEP_S;
        // Settle the renderer at the start.
        let road_heading = glam::DQuat::from_rotation_y(yaw0);
        let crossing_at = start + road_heading * DVec3::new(0.65, 0., 6.);
        let mut dock_walk = if dock_to_helm { Some(vehicle_scenes::DockWalk::start(args, &world, &mut cw, &mut player)?) } else { None };
        let helm_camera = if let Some(walk) = &dock_walk { Some(walk.start_view) } else if boat_access { Some(boarding_bench::station(args, &world, &mut cw, &mut player, boat_gate, boat_motor)?) } else { None };
        let first = if let Some((at, rotation)) = helm_camera {
            let (offset, aim, fov) = match name {
                "fishing_helm" => (DVec3::new(0.68, 0.68, -1.0), DVec3::new(0.0, 0.23, 0.27), 68.0),
                "sail_helm" => (DVec3::new(0.88, 0.65, -1.25), DVec3::new(0.0, 0.22, 0.24), 64.0),
                _ if boat_gate || dock_to_helm => (DVec3::new(3.6, 1.35, 3.5), DVec3::ZERO, 54.0),
                _ => (DVec3::new(2.55, 1.05, 2.35), DVec3::ZERO, 54.0),
            };
            let eye = at + rotation * offset;
            let forward = (at + rotation * aim - eye).normalize();
            Camera { far: args.far, fov_y_deg: fov, ..Camera::new(eye.as_vec3(), forward.x.atan2(-forward.z) as f32, forward.y.asin() as f32, aspect) }
        } else if bicycle_ride {
            bicycle_bench::camera(start, road_heading, aspect, args.far)
        } else if bicycle_mount {
            let at = start + road_heading * DVec3::new(0.08, 0.94, 0.25);
            let eye = at + road_heading * DVec3::new(3.35, 0.62, 0.80);
            let forward = (at-eye).normalize();
            Camera { far: args.far, fov_y_deg: 44.0, ..Camera::new(eye.as_vec3(), forward.x.atan2(-forward.z) as f32, forward.y.asin() as f32, aspect) }
        } else if cabin_count.is_some() {
            let at = start + road_heading * DVec3::new(1.75, 1.1, 8.25);
            let eye = start + road_heading * DVec3::new(12.0, 5.5, -8.0);
            let forward = (at - eye).normalize();
            Camera { far: args.far, fov_y_deg: 58.0, ..Camera::new(eye.as_vec3(), forward.x.atan2(-forward.z) as f32, forward.y.asin() as f32, aspect) }
        } else if npc_driver {
            let at = start + road_heading * DVec3::new(0.37, 1.00, 0.07);
            let eye = at + road_heading * DVec3::new(2.7, 0.42, 1.65);
            let forward = (at-eye).normalize();
            Camera { far: args.far, fov_y_deg: 43.0, ..Camera::new(eye.as_vec3(), forward.x.atan2(-forward.z) as f32, forward.y.asin() as f32, aspect) }
        } else if crossing {
            let impact = DVec3::new(crossing_at.x, cw.surface_y(crossing_at.x, crossing_at.z) + 0.8, crossing_at.z);
            let eye = impact + road_heading * DVec3::new(8.5, 2.0, 1.4);
            let forward = (impact + road_heading * DVec3::Z * 4.2 - eye).normalize();
            Camera { far: args.far, fov_y_deg: 62., ..Camera::new(eye.as_vec3(), forward.x.atan2(-forward.z) as f32, forward.y.asin() as f32, aspect) }
        } else if let Some(e) = &walk_entry {
            // at the recess's mouth, low, looking up the stair at the door (under the stair's soffit)
            let n = DVec3::new(e.normal[0], 0.0, e.normal[1]);
            let at = DVec3::new(e.leaf_mid[0], e.sill + 1.0, e.leaf_mid[1]);
            let eye = DVec3::new(e.mouth[0], e.floor + 1.1, e.mouth[1]) + n * 1.2;
            let forward = (at - eye).normalize();
            Camera { far: args.far, fov_y_deg: 50.0, ..Camera::new(eye.as_vec3(), forward.x.atan2(-forward.z) as f32, forward.y.asin() as f32, aspect) }
        } else if access_path {
            let at = player.vehicles[0].datum(&cw) + DVec3::Y * 0.8;
            let offset = if config.model == VehicleModel::LocalCoupe {
                DVec3::new(-4.5, 1.55, 2.25)
            } else {
                DVec3::new(4.5, 1.05, 1.8)
            };
            let eye = at + glam::DQuat::from_rotation_y(yaw0) * offset;
            let forward = (at - eye).normalize();
            Camera { far: args.far, fov_y_deg: 45.0, ..Camera::new(eye.as_vec3(), forward.x.atan2(-forward.z) as f32, forward.y.asin() as f32, aspect) }
        } else {
            to_camera(&player_view(&mut player, &cw, &world, args.house_finishes && args.house_furniture && opts.interior_eye, dt, aspect as f64), aspect, args.far)
        };
        let mut turn_feeder = None;
        let mut first_driver_pose = None;
        let mut turned_driver_pose = false;
        let mut turn_steer = 0.0_f32;
        let mut driven_metres = 0.0_f32;
        let mut previous_car: Option<Vec3> = None;
        let mut settle_ms = 0.0;
        if let Some((ctx, renderer, _c, _view, _targets, models)) = &mut gpu_state {
            let g = Gpu { ctx, renderer };
            settle_ms = settle(&g, &world, models, &first, 600.0)?;
            if let Some(p) = props_rt.as_mut() {
                // until the props around the start are resident.
                let t = Instant::now();
                while !p.settled() && t.elapsed().as_secs_f64() < 600.0 {
                    p.pump(ctx, renderer, &mut models.uploads, first.eye, None, 0.0);
                    models.pump(ctx, renderer, &world, &first)?;
                    ctx.queue.submit([]);
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                settle_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            if let Some(rt) = agents_rt.as_mut() {
                rt.hide_near.clear();
                rt.restart_sim(&world, [first.eye.x as f64, first.eye.z as f64, 0.0], args.agent_density); // around this path's start
                rt.wait_ready(ctx, renderer, [first.eye.x as f64, first.eye.z as f64, 0.0], 300.0);
                if crossing {
                    // A stationary pedestrian in the travel lane of a coasting sedan.
                    // Feed the route target once, so both runs start with the same actor.
                    use eo_sim::output::{AgentBuffer, AgentInstance, FLAG_CROSSING, KIND_WALKER_BASE};
                    let person = AgentInstance { id: 41, kind: KIND_WALKER_BASE, flags: FLAG_CROSSING,
                        heading: (yaw0 - std::f64::consts::FRAC_PI_2) as f32, ..Default::default() };
                    let region = AgentBuffer { origin: [crossing_at.x, crossing_at.z], walkers: vec![person], ..Default::default() };
                    rt.hold_bench_frame(&eo_sim::world::Frame { regions: vec![region], ..Default::default() })?;
                    let v = (road_heading * DVec3::Z * 8.0).as_vec3();
                    cw.physics.bodies[player.vehicles[0].body].set_linvel(v.to_array().into(), true);
                }
                if npc_driver || access_path || boat_access || bicycle_mount {
                    rt.driver_eye = Some(first.eye);
                    let frame = if npc_driver { boarding_bench::residents(start, yaw0, if cabin_count.is_some() { 8 } else { 1 }, cabin_count.unwrap_or(1)) } else { Default::default() };
                    rt.hold_bench_frame(&frame)?;
                    if npc_turn {
                        turn_feeder = Some(rt.make_feeder(rt.lib.clone().context("npc_turn needs the resident library")?)?);
                    }
                    if npc_driver {
                        let feet = start.as_vec3();
                        let car = rt.lib.as_deref().and_then(|l| l.model("sedan")).context("resident sedan is missing")?;
                        let actors = rt.snapshot();
                        anyhow::ensure!(actors.iter().any(|a| a.model == car && Vec3::from(a.pos).distance(feet) < 1.0), "resident sedan must be at the capture mark");
                        anyhow::ensure!(actors.iter().filter(|a| a.clip == eo_agents::occupants::CABIN_CLIP).count() == if args.vehicle_occupants { cabin_count.unwrap_or(1) } else { 0 },
                            "{name}: resident count must match the occupied seats and visibility switch");
                    }
                }
                if access_path || bicycle_mount {
                    // Keep the fixed-camera comparison clear of passing traffic.
                    let datum = start.as_vec3().to_array();
                    rt.hide_near = vec![(datum, 3.0)];
                }
                if player_model == VehicleModel::LocalCoupe {
                    rt.fit_player_vehicles(&mut visual, &mut player, &mut cw);
                    anyhow::ensure!(rt.lib.as_ref().and_then(|lib| lib.model(player_model.body())).is_some(),
                        "local coupe failed to load: {:?}", rt.errors);
                }
            }
        }
        let inserted0 = cw.stats.tiles_inserted;
        cw.stats.pump_ms_max = 0.0;
        let mut player_ms = Vec::with_capacity(frames);
        // how long the thread actually ran during the step, and the rest.
        let mut player_ran = Vec::with_capacity(frames);
        // Process page faults during the step (all threads: an indication, not an attribution).
        let mut player_faults: Vec<f64> = Vec::with_capacity(frames);
        let mut pump_ms = Vec::with_capacity(frames);
        let mut frame_cpu_ms = Vec::with_capacity(frames);
        let mut complete_frame_ms = Vec::new();
        let mut track: Vec<DVec3> = vec![];
        let mut crossing_stop = None;
        let mut brake_hold_drift = 0.0_f64;
        let mut under_ground = 0usize;
        let mut first_floor_breach = None;
        // the first stall: the pilot pushes on, the body has not moved for a while (what it meets, `stall_probe`)
        let mut stall_anchor = (0usize, DVec3::ZERO);
        let ring_stats = |g: &Option<GpuState>| g.as_ref().and_then(|g| g.5.street.as_ref()).map(|s| (s.stats.ring_far_tiles, s.stats.ring_far_updates, s.updates));
        let ring0 = ring_stats(&gpu_state);
        let mut first_stall: Option<serde_json::Value> = None;
        let mut min_gap = f64::MAX;
        let mut four_wheels = 0usize;
        let mut weather_second = None;
        let mut peak_walker_bodies = 0;
        let mut step_ms = Vec::with_capacity(frames);
        let mut camera_ms = Vec::with_capacity(frames);
        let mut subs: Vec<wgpu::SubmissionIndex> = vec![];
        let mut pacer = eo_render::pace::WaitPacer::new(args.perf.submit_pacing);
        let mut car_access = crate::car_access::CarAccess::default();
        let mut max_door = [0.0f32; 2];
        let mut got_in = false;
        // (`house_walk_in`) the doors' controller and the frame the body first stood inside
        let mut house_interact = walk_in
            .then(|| crate::house_interact::for_world(world.stucco_house_dynamic.clone()))
            .flatten();
        let mut kit_doors = walk_in.then(|| {
            let mut kd = crate::kit_doors::KitDoors::default();
            kd.items = world.house_items.clone();
            if let Some(sh) = &world.stucco_house {
                kd.set_extra_boxes(sh.building, &sh.colliders);
                if house_interact.is_some() {
                    kd.set_manual_only(sh.building, true);
                }
            }
            kd
        });
        let mut garage_stage: u8 = 0; // 0 = walk to wall button, 1 = press button, 2 = watch garage door open
        let mut garage_btn_pause: usize = 0;
        let mut garage_opened_at: Option<usize> = None;
        let mut door_wait = false;
        let mut inside_at: Option<usize> = None;
        // (`house_walk_in`) once in: tour the living room (with a standing showcase pause), dining room,
        // and down/up the interior flight to the next storey, routing cleanly around placed furniture.
        let obs = world.stucco_house.as_ref().map_or(&[][..], |sh| sh.colliders.as_slice());
        let stair = walk_entry.as_ref().and_then(|e| crate::kit_doors::tour_route(e, obs));
        let mut stair_next = 0usize;
        let mut stand_pause = 0usize;
        let mut stand_paused_once = false;
        let mut stair_done: Option<usize> = None;
        let mut showcase_zone: Option<i32> = None;
        let mut showcase_eye = DVec3::ZERO;
        let mut showcase_target = DVec3::ZERO;
        let mut showcase_feet = DVec3::ZERO;
        let mut in_room_frames = 0usize;
        let mut entry_handoff = None;
        let mut traffic = Default::default();
        let mut people = Default::default();
        let mut ride = bicycle_bench::Ride::default();
        let mut crank_travel = 0.0_f64;
        let mut deepest_tire = 0.0_f64;
        let live_contacts = !bicycle_mount && !access_path && recording.is_none() && replay.is_none();
        let capture_dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
        if args.capture {
            std::fs::create_dir_all(&capture_dir)?;
        }
        for i in 0..frames {
            let mut charged_ms = 0.0; // a prepay the wait did not absorb
            if let Some((ctx, ..)) = &gpu_state {
                if i >= 2 {
                    let (r, w) = pacer.around(&ctx.device, &ctx.queue, || ctx.device.poll(wgpu::PollType::Wait { submission_index: Some(subs[i - 2].clone()), timeout: None }));
                    r.map_err(|e| anyhow!("{e}"))?;
                    charged_ms = w.charged_ms;
                }
            }
            let pf0 = eo_render::hitch::process_page_faults(); // hitch
            let c0 = eo_render::hitch::thread_cycles(); // hitch
            let t0 = Instant::now();
            let prior = player.position(&cw);
            if cw.lockstep { cw.ensure_step_tiles(prior); }
            let expected = replay.as_ref().map(|r| &r.frames[i]);
            let input = if let Some(f) = expected {
                player.yaw = f.yaw;
                f.input
            } else if keyboard_drive {
                handling.input(i)
            } else if crossing {
                StepInput { brake: f64::from(i >= 45), ..Default::default() }
            } else if bicycle_ride {
                bicycle_bench::input(i, args.bicycle)
            } else if bicycle_mount {
                StepInput {
                    vehicle_toggle: args.bicycle && matches!(i, 1 | 155),
                    keyboard_forward: (63..102).contains(&i),
                    keyboard_reverse: (102..155).contains(&i),
                    ..Default::default()
                }
            } else if let Some(walk) = &mut dock_walk {
                walk.input(&mut player, &cw, car_access.is_active(), i)
            } else if boat_access || npc_driver {
                StepInput { vehicle_toggle: boat_access && i == ACCESS_ENTER, ..Default::default() }
            } else if access_path {
                if config.model == VehicleModel::LocalCoupe && opts.coupe_panels {
                    // Exercise the same parked-car controls from outside and inside.
                    for (panel, start) in [0, 12, 24].into_iter().enumerate() {
                        if i == start || i == 150 + start {
                            visual.toggle_coupe_panel(&player, &cw, panel);
                        }
                    }
                }
                StepInput { vehicle_toggle: i == ACCESS_ENTER || i == ACCESS_EXIT, handbrake: true, ..Default::default() }
            } else if walk_in {
                door_wait = false;
                if let (Some(hi), Some(kd)) = (house_interact.as_mut(), kit_doors.as_mut()) {
                    door_wait = hi.script_open_nearby_doors(prior, kd);
                }
                if let (Some(_), Some(tour)) = (inside_at, stair.as_ref()) {
                    // inside: walk furniture-clear waypoints, pause briefly standing cleanly in the living room
                    // (lighting the fireplace), then continue through closed interior doors & down the stairs
                    // before walking up to the garage wall button and pressing it to roll up the garage door!
                    let p = player.position(&cw);
                    if door_wait {
                        StepInput::default()
                    } else if stand_pause > 0 {
                        stand_pause -= 1;
                        let target_yaw = if stand_pause > 46
                            && let Some(fp) = house_interact.as_ref().and_then(|hi| hi.fireplace_world_pos())
                        {
                            (fp.x - p.x).atan2(fp.z - p.z)
                        } else {
                            tour.stand_yaw
                        };
                        if stand_pause == 62
                            && let Some(hi) = house_interact.as_mut()
                        {
                            hi.script_light_fireplace();
                        }
                        let mut diff = target_yaw - player.yaw;
                        while diff > std::f64::consts::PI {
                            diff -= std::f64::consts::TAU;
                        }
                        while diff < -std::f64::consts::PI {
                            diff += std::f64::consts::TAU;
                        }
                        player.yaw += diff.clamp(-4.2 * dt, 4.2 * dt);
                        StepInput::default()
                    } else {
                        while stair_next < tour.waypoints.len() && (tour.waypoints[stair_next][0] - p.x).hypot(tour.waypoints[stair_next][1] - p.z) < 0.35 {
                            if !stand_paused_once && tour.stand_index == Some(stair_next) {
                                stand_paused_once = true;
                                stand_pause = 78;
                                stair_next += 1;
                                break;
                            }
                            stair_next += 1;
                        }
                        if stand_pause > 0 {
                            StepInput::default()
                        } else if stair_next < tour.waypoints.len() {
                            player.yaw = (tour.waypoints[stair_next][0] - p.x).atan2(tour.waypoints[stair_next][1] - p.z);
                            StepInput { move_y: 1.0, ..Default::default() }
                        } else {
                            let done_at = *stair_done.get_or_insert(i);
                            if eo_render::enterable::house_interior_detail() {
                                if let Some(hi) = house_interact.as_mut()
                                    && let Some((wb_stand, wb_yaw)) = hi.wall_button_stand_pose()
                                {
                                    match garage_stage {
                                        0 => {
                                            let dist = (wb_stand.x - p.x).hypot(wb_stand.z - p.z);
                                            if dist > 0.24 {
                                                player.yaw = (wb_stand.x - p.x).atan2(wb_stand.z - p.z);
                                                StepInput { move_y: 1.0, ..Default::default() }
                                            } else {
                                                garage_stage = 1;
                                                garage_btn_pause = 44;
                                                StepInput::default()
                                            }
                                        }
                                        1 => {
                                            let mut diff = wb_yaw - player.yaw;
                                            while diff > std::f64::consts::PI {
                                                diff -= std::f64::consts::TAU;
                                            }
                                            while diff < -std::f64::consts::PI {
                                                diff += std::f64::consts::TAU;
                                            }
                                            player.yaw += diff.clamp(-4.2 * dt, 4.2 * dt);
                                            if garage_btn_pause == 34 {
                                                hi.press_garage_wall_button();
                                                println!("house_walk_in: pressed garage wall button at frame {i}");
                                            }
                                            if garage_btn_pause > 0 {
                                                garage_btn_pause -= 1;
                                            } else {
                                                garage_stage = 2;
                                            }
                                            StepInput::default()
                                        }
                                        _ => {
                                            if let Some(e) = &walk_entry {
                                                let bs = e.door.basis;
                                                let door_s = e.interior.garage_opening.as_ref().map_or((e.door.s0 + e.door.s1) * 0.5, |g| (g.s0 + g.s1) * 0.5);
                                                let (gx, gz) = bs.at(door_s, 0.0);
                                                let want_yaw = (gx - p.x).atan2(gz - p.z);
                                                let mut diff = want_yaw - player.yaw;
                                                while diff > std::f64::consts::PI {
                                                    diff -= std::f64::consts::TAU;
                                                }
                                                while diff < -std::f64::consts::PI {
                                                    diff += std::f64::consts::TAU;
                                                }
                                                player.yaw += diff.clamp(-2.2 * dt, 2.2 * dt);
                                            }
                                            StepInput::default()
                                        }
                                    }
                                } else {
                                    if let Some(e) = &walk_entry {
                                        let bs = e.door.basis;
                                        let door_s = e.interior.garage_opening.as_ref().map_or((e.door.s0 + e.door.s1) * 0.5, |g| (g.s0 + g.s1) * 0.5);
                                        let (gx, gz) = bs.at(door_s, 0.0);
                                        let want_yaw = (gx - p.x).atan2(gz - p.z) + 0.35 * ((i - done_at) as f64 / 90.0).min(1.0);
                                        let mut diff = want_yaw - player.yaw;
                                        while diff > std::f64::consts::PI {
                                            diff -= std::f64::consts::TAU;
                                        }
                                        while diff < -std::f64::consts::PI {
                                            diff += std::f64::consts::TAU;
                                        }
                                        player.yaw += diff.clamp(-1.8 * dt, 1.8 * dt);
                                    }
                                    StepInput::default()
                                }
                            } else {
                                player.yaw += std::f64::consts::FRAC_PI_2 * dt;
                                StepInput::default()
                            }
                        }
                    }
                } else {
                    // straight in; the body waits while the closed front door swings open (reach IK plays!)
                    let wait = i < 30 || door_wait || kit_doors.as_ref().is_some_and(|d| d.swinging()) || inside_at.is_some();
                    StepInput { move_y: if wait { 0.0 } else { 1.0 }, ..Default::default() }
                }
            } else if npc_gait_showcase {
                StepInput::default()
            } else if hero_showcase {
                // Multi-regime locomotion showcase:
                //   0..95  : steady city walk (1.6 m/s)
                //  95..170 : walk -> jog -> full run (5.6 m/s)
                // 170..240 : full sprint (7.4 m/s) + gentle left arc
                // 240..295 : sharp 180° plant-and-cut pivot reversal
                // 295..360 : hard braking stop -> settled idle
                if i < 95 {
                    player.yaw = yaw0;
                    StepInput { move_y: 1.0, sprint: false, ..Default::default() }
                } else if i < 170 {
                    player.yaw = yaw0;
                    StepInput { move_y: 1.0, sprint: true, ..Default::default() }
                } else if i < 240 {
                    let t_arc = (i - 170) as f64 * dt;
                    player.yaw = yaw0 - (t_arc * 0.24).min(0.26);
                    StepInput { move_y: 1.0, sprint: true, ..Default::default() }
                } else if i < 295 {
                    player.yaw = yaw0;
                    StepInput { move_y: -1.0, sprint: true, ..Default::default() }
                } else {
                    player.yaw = yaw0 + std::f64::consts::PI;
                    StepInput::default()
                }
            } else if driving {
                drive_pilot.input(&player, &cw)
            } else {
                let input = walk_pilot.input(&mut player, &cw);
                // (a drawn solid on the pilot's line) step round it (`feel_round`)
                (player.yaw, feel_side) = feel_round(&cw, player.position(&cw), player.yaw, feel_side);
                input
            };
            let second = (args.look.sky.world_time_s + i as f64 * dt).floor();
            if args.look.sky.weather_fx && weather_second != Some(second) {
                let wx = eo_render::sky::weather_of(&args.look.sky, second);
                player.set_weather(eo_net::weather::physical_conditions(&wx));
                weather_second = Some(second);
            }
            if let Some(f) = expected { player.set_weather(f.weather); }
            let previous_speed = if keyboard_drive { player.vehicles[0].forward_speed(&cw) } else { 0.0 };
            let input_yaw = player.yaw;
            if live_contacts && let Some(rt) = agents_rt.as_mut() {
                rt.sync_local_bodies(&mut traffic, &mut people, &player, &mut cw, opts.contact_physics, opts.pedestrian_physics, opts.dog_physics, props_rt.as_ref());
            }
            player.step_blend = crate::agents::PLAYER_INTERP.load(std::sync::atomic::Ordering::Relaxed); // (`--no-player-interp`)
            if (access_path || boat_access) && args.vehicle_entry {
                let lib = agents_rt.as_ref().and_then(|rt| rt.lib.as_deref());
                car_access.advance_all(&mut player, &mut cw, lib, &visual, input, dt);
            } else {
                player.advance(&mut cw, &input, dt);
            }
            if keyboard_drive { handling.sample(&player, &cw, yaw0, i, previous_speed); }
            peak_walker_bodies = peak_walker_bodies.max(cw.walking_bodies.len());
            if access_path {
                got_in |= matches!(player.mode, Mode::Driving(_));
            }
            if let Some(e) = &walk_entry {
                let p = player.position(&cw);
                if inside_at.is_none() && crate::kit_doors::depth_inside(e, p) > 0.45 && (p.y - e.sill).abs() < 0.3 {
                    inside_at = Some(i);
                }
            }
            if bicycle_mount && let Some(rider) = player.bicycle_rider() {
                got_in |= rider.mount_fraction >= 1.0;
                crank_travel = crank_travel.max(player.bicycles[rider.index].crank_angle);
            }
            if bicycle_mount && args.bicycle {
                let bike = &player.bicycles[0];
                if bicycle_ride { ride.step(i, bike); }
                let wheel_gap = |axle_z: f64| {
                    let centre = bike.datum + bike.rotation() * DVec3::new(0.0, eo_player::bicycle::WHEEL_RADIUS, axle_z);
                    let road = cw.surface_below(centre.x, centre.z, centre.y + 0.5);
                    (centre.y - eo_player::bicycle::WHEEL_RADIUS - road, road)
                };
                let front = wheel_gap(eo_player::bicycle::FRONT_AXLE_Z);
                let rear = wheel_gap(eo_player::bicycle::REAR_AXLE_Z);
                deepest_tire = deepest_tire.min(front.0).min(rear.0);
                if matches!(i, 0 | 34 | 85 | 155 | 214) {
                    println!("bicycle frame {i} datum {:?}, front/rear tire to surface {:.3}/{:.3} m, road elevations {:.3}/{:.3} m", bike.datum, front.0, rear.0, front.1, rear.1);
                }
            }
            if i >= ACCESS_ENTER && entry_handoff.is_none() {
                let ready = if access_path || bicycle_mount { got_in }
                    else if boat_gate { !car_access.is_active() && player.aboard_boat(&cw).is_some() }
                    else { boat_access && matches!(player.mode, Mode::Boating(_)) };
                if ready { entry_handoff = Some(i - ACCESS_ENTER + 1); }
            }
            let pos = player.position(&cw);
            let tp = Instant::now();
            cw.pump(pos);
            let tc = Instant::now();
            let kit_room = opts.interior_eye && kit_doors.as_ref().is_some_and(|d| d.room_at(player.character.feet()));
            let mut view = player_view_ext(&mut player, &cw, &world, args.house_finishes && args.house_furniture && opts.interior_eye, false, None, kit_room, dt, aspect as f64);
            let cockpit = args.game.workshop_cockpit && driving
                && workshop_view(&mut view, &player, &cw, agents_rt.as_ref().and_then(|rt| rt.lib.as_deref()));
            let t1 = Instant::now();
            let ran = eo_render::hitch::on_cpu_ms(c0, eo_render::hitch::thread_cycles()); // hitch
            player_faults.push(eo_render::hitch::process_page_faults().saturating_sub(pf0) as f64);
            player_ran.push(ran);
            player_ms.push((t1 - t0).as_secs_f64() * 1e3);
            pump_ms.push((tc - tp).as_secs_f64() * 1e3);
            step_ms.push((tp - t0).as_secs_f64() * 1e3);
            camera_ms.push((t1 - tc).as_secs_f64() * 1e3);
            if crossing && input.brake > 0.0 {
                let car = &player.vehicles[0];
                anyhow::ensure!(car.controls.throttle == 0.0, "pedestrian_crossing: service brake commanded drive torque at frame {i}");
                if car.forward_speed(&cw).abs() < 0.12 {
                    crossing_stop.get_or_insert(pos);
                }
                if let Some(stopped) = crossing_stop {
                    brake_hold_drift = brake_hold_drift.max(pos.distance(stopped));
                }
            }
            if recording.is_some() || expected.is_some() {
                let contact = trace::Contact::sample(&player, &cw, prior);
                if let Some(f) = expected {
                    anyhow::ensure!(contact == f.contact, "{name} physics diverged on step {i}: expected {:?}, observed {contact:?}", f.contact);
                }
                if let Some(r) = &mut recording {
                    r.frames.push(trace::Frame { input, yaw: input_yaw, weather: player.weather, contact });
                }
            }
            let gap = pos.y - cw.surface_below(pos.x, pos.z, prior.y.max(pos.y) + 0.25);
            min_gap = min_gap.min(gap);
            // A walker's feet may not sink; a car's datum (body centre minus half
            // its height) rides its springs, so its test is its wheels.
            match player.mode {
                Mode::OnFoot if gap < -0.05 => {
                    under_ground += 1;
                    if first_floor_breach.is_none() {
                        let options = trace::LocationWorld::of(args, world.street.as_deref());
                        first_floor_breach = Some(trace::Location::capture(&player,&cw,&world.city,options,eo_render::sky::SkyOptions { world_time_s: args.look.sky.world_time_s + i as f64 * dt, ..args.look.sky },&capture_dir)?.0);
                    }
                }
                Mode::Driving(k) if player.vehicles[k].wheels_in_contact() == 4 => four_wheels += 1,
                _ => {}
            }
            if i % 10 == 0 {
                track.push(pos);
            }
            if (pos - stall_anchor.1).with_y(0.0).length() > STALL_MOVE_M || i == 0 || (walk_in && (stand_pause > 0 || door_wait || garage_stage >= 1)) {
                stall_anchor = (i, pos);
            } else if first_stall.is_none() && (i - stall_anchor.0) as f64 * dt >= STALL_S && !(crossing && crossing_stop.is_some()) {
                first_stall = Some(stall_probe(&cw, &player, pos, i));
            }
            if let Some((ctx, renderer, color, tv, targets, models)) = &mut gpu_state {
                let cam = if let Some(c) = dock_walk.as_ref().and_then(|w| w.camera(&cw, i, aspect, args.far)) {
                    c
                } else if let (Some(feeder), Some(rt)) = (turn_feeder.as_mut(), agents_rt.as_mut()) {
                    let (frame, mut at, heading) = vehicle_scenes::traffic_arc(start, yaw0, i as f64 * dt);
                    at.y = cw.surface_beside(start, at.x, at.z);
                    let rot = glam::DQuat::from_rotation_y(heading);
                    let aim = at + rot * DVec3::new(0.38, 1.03, 0.15);
                    let eye = aim + rot * DVec3::new(1.65, 0.34, 1.40);
                    feeder.driver_eye = args.vehicle_occupants.then_some(eye.as_vec3());
                    rt.feed_bench_frame(feeder, &frame);
                    let actors = rt.snapshot();
                    let body = actors.iter().find(|a| a.clip == eo_agents::occupants::CABIN_CLIP).context("npc_turn needs --vehicle-occupants and a seated resident")?;
                    let first = first_driver_pose.get_or_insert((body.model, body.clip_phase));
                    anyhow::ensure!(first.0 == body.model, "the resident changed through the turn");
                    turned_driver_pose |= (body.clip_phase - first.1).abs() > 0.001;
                    let car_model = rt.lib.as_ref().and_then(|lib| lib.model("sedan")).context("resident sedan is missing")?;
                    let car = actors.iter().find(|a| a.model == car_model).context("the resident car disappeared")?;
                    let position = Vec3::from(car.pos);
                    if let Some(last) = previous_car.replace(position) { driven_metres += position.distance(last); }
                    turn_steer = turn_steer.max(car.steer.abs());
                    vehicle_scenes::camera(eye, aim, aspect, args.far, 48.0)
                } else if bicycle_ride && let Some(bike) = player.bicycles.first() {
                    bicycle_bench::camera(bike.datum, road_heading, aspect, args.far)
                } else if walk_in {
                    // (`house_walk_in`) architectural showcase camera when `--house-interior-detail` is on
                    // (showing the full character climbing with clear headroom, standing on the oak floor & rug,
                    // touring the furnished rooms and stairs); bare mode keeps the fixed porch -> eye camera.
                    if let Some(e) = walk_entry.as_ref().filter(|_| eo_render::enterable::house_interior_detail()) {
                        let stand_t = if let Some(done_at) = stair_done {
                            ((i.saturating_sub(done_at)) as f64 / 220.0).clamp(0.0, 1.0)
                        } else if stand_paused_once {
                            (1.0 - stand_pause as f64 / 78.0).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        if showcase_zone.is_none() {
                            showcase_feet = pos;
                        } else {
                            let a_xz = (1.0 - (-6.5 * dt).exp()).clamp(0.0, 1.0);
                            let a_y = (1.0 - (-4.5 * dt).exp()).clamp(0.0, 1.0);
                            showcase_feet.x += (pos.x - showcase_feet.x) * a_xz;
                            showcase_feet.z += (pos.z - showcase_feet.z) * a_xz;
                            showcase_feet.y += (pos.y - showcase_feet.y) * a_y;
                        }
                        let (raw_cam, zone, raw_eye, raw_target) =
                            crate::kit_doors::showcase_camera(e, showcase_feet, inside_at.is_some(), stand_t, aspect, args.far);
                        if showcase_zone != Some(zone) {
                            showcase_zone = Some(zone);
                            showcase_eye = raw_eye;
                            showcase_target = raw_target;
                            raw_cam
                        } else {
                            let alpha = (1.0 - (-5.5 * dt).exp()).clamp(0.0, 1.0);
                            showcase_eye = showcase_eye.lerp(raw_eye, alpha);
                            showcase_target = showcase_target.lerp(raw_target, alpha);
                            let fwd = (showcase_target - showcase_eye).normalize_or(DVec3::Z);
                            let cyaw = fwd.x.atan2(-fwd.z) as f32;
                            let cpitch = fwd.y.clamp(-1.0, 1.0).asin() as f32;
                            Camera {
                                fov_y_deg: raw_cam.fov_y_deg,
                                far: args.far,
                                ..Camera::new(
                                    Vec3::new(showcase_eye.x as f32, showcase_eye.y as f32, showcase_eye.z as f32),
                                    cyaw,
                                    cpitch,
                                    aspect,
                                )
                            }
                        }
                    } else if inside_at.is_some() {
                        to_camera(&view, aspect, args.far)
                    } else {
                        first.clone()
                    }
                } else if npc_gait_showcase {
                    // 4-lane side-by-side NPC gait parade down the sunlit street:
                    //   0..180  (3.0 s): 4 distinct NPC Walking Types (Stroll, Everyday, Confident, Brisk)
                    // 180..360  (3.0 s): 4 distinct NPC Running Types (Easy Jog, Tempo Jog, Urgent Run, Full Sprint)
                    let is_run_half = i >= 180;
                    let t_half = (if is_run_half { i - 180 } else { i }) as f64 * dt;
                    let t_rel = t_half - 1.5;
                    let cam_speed = if is_run_half { 3.90 } else { 1.36 };
                    let fwd_dir = DVec3::new(yaw0.sin(), 0.0, yaw0.cos());
                    let right_dir = DVec3::new(-yaw0.cos(), 0.0, yaw0.sin());
                    let center_xz = start + fwd_dir * (18.0 + t_rel * cam_speed);
                    let center_y = cw.surface_y(center_xz.x, center_xz.z);
                    let center = DVec3::new(center_xz.x, center_y, center_xz.z);
                    // Street-side 3/4 front-side tracking camera kept cleanly inside the open roadway
                    // (zero sidewalk trees/hydrants ever entering the frame across all 360 frames).
                    let (dist_fwd, dist_side, elev) = if is_run_half {
                        (6.1, -3.6, 1.92)
                    } else {
                        (4.9, -3.2, 1.66)
                    };
                    let eye = center + fwd_dir * dist_fwd + right_dir * dist_side + DVec3::Y * elev;
                    let target = center + DVec3::Y * 0.95;
                    let cfwd = (target - eye).normalize_or(DVec3::Z);
                    let cyaw = cfwd.x.atan2(-cfwd.z) as f32;
                    let cpitch = cfwd.y.clamp(-1.0, 1.0).asin() as f32;
                    Camera {
                        fov_y_deg: 46.0,
                        far: args.far,
                        ..Camera::new(Vec3::new(eye.x as f32, eye.y as f32, eye.z as f32), cyaw, cpitch, aspect)
                    }
                } else if hero_showcase {
                    // Multi-angle lookdev camera tracking the character cleanly from 3/4 side profile,
                    // 3/4 front-side, rear chase, pivot flank, and settled front close-up.
                    let feet_d = player.drawn_feet();
                    let (cam_yaw_off, dist, elev, look_y) = if i < 95 {
                        // Steady walk: low 3/4 side-rear profile (clear stride, arm swing, toe-off)
                        (62.0f64.to_radians(), 2.85, 1.08, 0.96)
                    } else if i < 170 {
                        // Acceleration walk -> jog -> run: smooth sweep into 3/4 front-side profile
                        let u = (i - 95) as f64 / 75.0;
                        let u = u * u * (3.0 - 2.0 * u);
                        ((62.0 + 54.0 * u).to_radians(), 2.85 + 0.25 * u, 1.08 + 0.08 * u, 0.98)
                    } else if i < 240 {
                        // Sprint + curve bank: crisp 3/4 rear-side chase
                        (34.0f64.to_radians(), 3.25, 1.32, 1.02)
                    } else if i < 295 {
                        // 180° plant-and-cut pivot: side flank view
                        (80.0f64.to_radians(), 3.10, 1.22, 0.98)
                    } else {
                        // Braking stop -> settled idle: 3/4 front-side close-up
                        let u = ((i - 295) as f64 / 45.0).clamp(0.0, 1.0);
                        let u = u * u * (3.0 - 2.0 * u);
                        ((80.0 - 110.0 * u).to_radians(), 3.10 - 0.55 * u, 1.22 - 0.06 * u, 1.02)
                    };
                    let base_yaw = if i >= 170 && i < 240 { player.facing_yaw } else { yaw0 };
                    let ang = base_yaw + cam_yaw_off;
                    // Eye stands at (-sin(ang), +elev, -cos(ang)) * dist from character feet.
                    let eye = DVec3::new(feet_d.x - ang.sin() * dist, feet_d.y + elev, feet_d.z - ang.cos() * dist);
                    let target = DVec3::new(feet_d.x, feet_d.y + look_y, feet_d.z);
                    let fwd = (target - eye).normalize_or(DVec3::Z);
                    let cyaw = fwd.x.atan2(-fwd.z) as f32;
                    let cpitch = fwd.y.clamp(-1.0, 1.0).asin() as f32;
                    Camera {
                        fov_y_deg: 46.0,
                        far: args.far,
                        ..Camera::new(Vec3::new(eye.x as f32, eye.y as f32, eye.z as f32), cyaw, cpitch, aspect)
                    }
                } else if fixed_view { first.clone() } else { to_camera(&view, aspect, args.far) };
                let cam = if cockpit {
                    Camera { near: 0.035, ..cam }
                } else {
                    cam
                };
                if walk_in && inside_at.is_some() && kit_doors.as_ref().is_some_and(|d| d.room_at(pos)) {
                    in_room_frames += 1;
                }
                // (`house_walk_in`) the houses open round the body; its front door swings as it is reached
                if let (Some(d), Some(kit)) = (kit_doors.as_mut(), models.kit.as_ref()) {
                    d.update(dt, pos, &mut cw, kit);
                    if d.started {
                        visual.set_emote(eo_net::presence::Emote::OpenDoor);
                        println!("house_walk_in: the front door swings at frame {i}");
                    }
                    d.upload(kit, renderer, &ctx.queue);
                }
                models.set_camera(cam.eye);
                crate::house_items::before_pump(models.items.as_mut(), house_interact.as_ref(), pos, cam.forward(), true);
                models.set_open_doors(house_interact.as_ref(), kit_doors.as_ref());
                models.pump(ctx, renderer, &world, &cam)?;
                crate::house_items::after_pump(models.items.as_mut(), house_interact.as_mut());
                if let Some(hi) = house_interact.as_mut() {
                    hi.step(dt, &mut player, false, kit_doors.as_ref(), &mut cw);
                    if let Some(doors) = &mut kit_doors {
                        doors.set_exit_moves(hi.exit_moves());
                    }
                    visual.house_action = hi.player_action_pose();
                    hi.upload(renderer, &ctx.queue, models.stucco_house_light_base, models.shop_lights_generation);
                }
                visual.stair_treads = kit_doors.as_ref().and_then(|d| d.stair_tread_frame(player.drawn_feet(), player.facing_yaw));
                if let (Some(p), Some(rt)) = (props_rt.as_mut(), agents_rt.as_mut()) {
                    // tiles, lamps on the simulation clock, parked cars to the agents.
                    if boat_access && let Some(h) = &cw.harbour { p.set_boat_physics(h.poses(&cw.physics), |i| h.is_unmoored(i)); }
                    p.pump(ctx, renderer, &mut models.uploads, cam.eye, Some(rt.sim_time), dt);
                    p.set_occupied_stalls(rt.occupied_stalls()); // (`--npc-life`; empty without it)
                    rt.parked = p.parked_agents(rt.lib.as_deref(), cam.eye).to_vec();
                    if let Some(&(center, radius)) = rt.hide_near.first() {
                        rt.parked.retain(|a| (a.pos[0] - center[0]).hypot(a.pos[2] - center[2]) >= radius + 2.5);
                    }
                }
                if let Some(rt) = agents_rt.as_mut() {
                    if live_contacts {
                        rt.publish_physical_poses(&cw, player.step_alpha());
                        rt.set_traffic_obstacle(&player,&cw);
                    }
                    let boarding = car_access.boarding.as_ref().and_then(|entry| entry.frame(&player, &cw));
                    if let Some((_, fraction)) = boarding.and_then(|f| f.door) {
                        let stage = usize::from(i >= ACCESS_EXIT);
                        max_door[stage] = max_door[stage].max(fraction);
                    }
                    let body_visible = !npc_driver && !npc_gait_showcase && (access_path || bicycle_mount || crossing || (walk_in && (inside_at.is_none() || eo_render::enterable::house_interior_detail())) || view.body_visible || boat_access && (args.vehicle_occupants || player.mode == Mode::OnFoot));
                    rt.set_player_entry(&mut visual, &player, &cw, body_visible, dt, boarding.as_ref());
                    if npc_gait_showcase && let Some(lib) = rt.lib.as_deref() {
                        // Spawn 4 distinct full-body NPCs (2 men + 2 women with visible legs & shoes)
                        // moving in parallel lanes along the sunlit street at their exact natural
                        // speeds, passing abreast at the midpoint of each 3-second act.
                        let mo = &lib.meta.motion;
                        let is_run_half = i >= 180;
                        let t_half = (if is_run_half { i - 180 } else { i }) as f64 * dt;
                        let t_rel = t_half - 1.5;
                        let cam_speed = if is_run_half { 3.90 } else { 1.36 };
                        let names: [&str; 4] = if is_run_half {
                            eo_agents::npc_gait::NPC_RUN_NAMES
                        } else {
                            eo_agents::npc_gait::NPC_WALK_NAMES
                        };
                        let lanes: [f64; 4] = if is_run_half {
                            [-2.4, -0.8, 0.8, 2.4]
                        } else {
                            [-2.1, -0.7, 0.7, 2.1]
                        };
                        let fwd_dir = DVec3::new(yaw0.sin(), 0.0, yaw0.cos());
                        let right_dir = DVec3::new(-yaw0.cos(), 0.0, yaw0.sin());
                        let center_xz = start + fwd_dir * (18.0 + t_rel * cam_speed);
                        let center_y = cw.surface_y(center_xz.x, center_xz.z);
                        // Keep traffic & parked cars clear of our 4-lane street showcase corridor.
                        rt.hide_near = vec![([center_xz.x as f32, center_y as f32, center_xz.z as f32], 18.0)];
                        rt.parked.retain(|a| (a.pos[0] - center_xz.x as f32).hypot(a.pos[2] - center_xz.z as f32) >= 20.5);
                        let mut avatar_picks = [None; 4];
                        for key in 0..lib.meta.resident_count() {
                            let Some(pool) = lib.meta.resident_pool(key) else { continue };
                            let Some(female) = lib.meta.person_female(pool) else { continue };
                            if let Some(lane) = (usize::from(female)..4).step_by(2).find(|&i| avatar_picks[i].is_none()) {
                                avatar_picks[lane] = Some(pool);
                            }
                        }
                        let q_yaw = glam::Quat::from_rotation_y(yaw0 as f32).to_array();
                        for lane_idx in 0..4usize {
                            let Some(pool) = avatar_picks[lane_idx] else { continue };
                            let model = lib.meta.people_models[pool];
                            let scale = lib.meta.model_scale(model) as f32;
                            let style_idx = mo
                                .style_index(names[lane_idx])
                                .unwrap_or(lane_idx.min(mo.styles.len().saturating_sub(1)));
                            let [stride_m, nat_speed] = mo.walk_of(pool, style_idx);
                            let spd = (nat_speed as f64 * scale as f64).max(0.7);
                            let stride = (stride_m as f64 * scale as f64).max(0.5);
                            let along = 18.0 + t_rel * spd;
                            let p_xz = start + fwd_dir * along + right_dir * lanes[lane_idx];
                            let py = cw.surface_y(p_xz.x, p_xz.z);
                            let phase = ((t_half * spd / stride) + lane_idx as f64 * 0.23).rem_euclid(1.0);
                            let anim = mo.walk_anim(style_idx, phase);
                            rt.extras.push(eo_agents::GpuAgent {
                                pos: [p_xz.x as f32, py as f32, p_xz.z as f32],
                                model,
                                rot: q_yaw,
                                color: 0xffffffff,
                                flags: 0,
                                anim,
                                steer: eo_agents::locomotion::encode_blend(1.0),
                                speed: spd as f32,
                                scale,
                                clip_phase: 0.0,
                                clip: eo_agents::CLIP_IDLE,
                            });
                        }
                        if i == 0 || i == 180 {
                            let label = if is_run_half { "RUN" } else { "WALK" };
                            let desc: Vec<String> = (0..4)
                                .filter_map(|k| {
                                    let pool = avatar_picks[k]?;
                                    let model = lib.meta.people_models[pool];
                                    let name = lib.meta.model_names.get(model as usize).map(String::as_str).unwrap_or("");
                                    let si = mo.style_index(names[k]).unwrap_or(0);
                                    let [st, sp] = mo.walk_of(pool, si);
                                    Some(format!("L{}={}({}:{:.2}m/s,stride={:.2}m)", k + 1, names[k], name, sp, st))
                                })
                                .collect();
                            println!("npc_gait_showcase [{label}]: {}", desc.join(" | "));
                        }
                    }
                    if bicycle_ride && player.bicycle_rider().is_some_and(|r| r.mount_fraction >= 1.0) {
                        ride.contacts(rt.lib.as_deref().context("bicycle_ride needs the rider library")?, &rt.extras)?;
                    }
                    rt.driver_eye = Some(cam.eye);
                    rt.pump(ctx, renderer, [pos.x, pos.z, player.yaw], dt);
                }
                let following = name == "walk_player" && agents_rt.as_ref().is_some_and(|rt| rt.lib.is_some());
                opts.walking_lens.apply_focus(renderer, &player, &view, following);
                renderer.update(&ctx.queue, &cam);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                let (attach, resolve) = match &targets.msaa {
                    Some(m) => (m, Some(&*tv)),
                    None => (&*tv, None),
                };
                renderer.encode(&mut enc, attach, resolve, &targets.depth, cabin_timer.as_ref().map(|t| t.slot(i)));
                if let Some(t) = &mut cabin_timer { t.resolve_ready(&mut enc, i); }
                subs.push(eo_render::pace::submit(&ctx.queue, [enc.finish()])); // counted
                if args.capture && opts.capture_every.map_or_else(|| {
                    (access_path && matches!(i, 0 | 67 | 225 | 299 | 440)) || (crossing && matches!(i, 0 | 37 | 66 | 150))
                        || (boat_access && matches!(i, 15 | 60 | 120)) || (npc_driver && i == 60)
                        || (walk_in && (i % 30 == 0 || (i >= 360 && i % 15 == 0)))
                        || (bicycle_ride && bicycle_bench::keyframe(i)) || (name == "bicycle_mount" && matches!(i, 0 | 34 | 85 | 181 | 214)) || (!fixed_view && !walk_in && matches!(i, 0 | 180))
                }, |interval| i % interval == 0) {
                    let stem = if name == "car_access" { "car-access" } else if walk_in { "house-walk-in" } else { name };
                    let path = capture_dir.join(format!("{stem}-{i:03}.png"));
                    if opts.capture_every.is_some() {
                        crate::bench::write_capture(ctx, color, &path)?;
                    } else {
                        crate::bench::capture(ctx, renderer, color, attach, resolve, &targets.depth, &cam, &path)?;
                    }
                    if let Some(samples) = renderer.light_samples.get() {
                        let mut v = samples.read(ctx)?;
                        v["lighting_state"] = renderer.look.sky.lighting_state();
                        v["drawn_exposure"] = serde_json::json!(renderer.look.sky.drawn_exposure());
                        std::fs::write(path.with_extension("light.json"), serde_json::to_vec(&v)?)?;
                    }
                    println!("wrote {}", path.display());
                }
            }
            frame_cpu_ms.push(t0.elapsed().as_secs_f64() * 1e3 + charged_ms);
            if cabin_count.is_some() && let Some((ctx, ..)) = &gpu_state {
                ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
                complete_frame_ms.push(t0.elapsed().as_secs_f64() * 1e3 + charged_ms);
            }
            if walk_in {
                if let Some(hi) = house_interact.as_ref()
                    && hi.garage_open_fraction() >= 0.99
                {
                    garage_opened_at.get_or_insert(i);
                }
                let garage_done = if house_interact.as_ref().is_some_and(|hi| hi.wall_button_stand_pose().is_some()) {
                    garage_opened_at.is_some_and(|f| i > f + 55) || stair_done.is_some_and(|f| i > f + 340)
                } else {
                    stair_done.is_some_and(|f| i > f + 90)
                };
                // a one-storey house: a look from inside the door; else tour the rooms, stairs, and garage finale
                if inside_at.is_some_and(|f| i > f + 90) && stair.is_none() || garage_done {
                    break;
                }
            } else if !access_path && ((driving && drive_pilot.done()) || (!driving && walk_pilot.done())) {
                break;
            }
        }
        if let Some((ctx, ..)) = &gpu_state {
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
        }
        if keyboard_drive && frames >= 390 { handling.verify(&player, &cw)?; }
        if crossing && frames >= 150 {
            anyhow::ensure!(crossing_stop.is_some() && brake_hold_drift < 0.10,
                "pedestrian_crossing: car did not hold after braking, stopped {crossing_stop:?}, drift {brake_hold_drift:.3} m");
        }
        if crossing && frames >= 90 {
            anyhow::ensure!((cw.walking_bodies.vehicle_impacts > 0) == (opts.contact_physics && opts.pedestrian_physics),
                "pedestrian_crossing: unexpected contact count {}", cw.walking_bodies.vehicle_impacts);
        }
        if walk_in {
            let p = player.position(&cw);
            anyhow::ensure!(inside_at.is_some(), "house_walk_in: the body did not get in (ended {:.2} m behind the leaf's plane at y {:.2})", walk_entry.as_ref().map_or(0.0, |e| crate::kit_doors::depth_inside(e, p)), p.y);
            println!("house_walk_in: inside at frame {}", inside_at.unwrap_or(0));
            if let Some(tour) = &stair {
                let up = tour.dest_y;
                anyhow::ensure!(stair_done.is_some() && (p.y - up).abs() < 0.3, "house_walk_in: the body did not take the stair (at y {:.2}, the next storey's floor at {up:.2})", p.y);
                println!("house_walk_in: down or up the stair at frame {}, on the next storey's floor at y {:.2} ({up:.2}); the eye camera in the rooms {in_room_frames} frames", stair_done.unwrap_or(0), p.y);
            }
        }
        if bicycle_ride && args.bicycle && frames >= bicycle_bench::FRAMES {
            ride.finish(player.mode == Mode::OnFoot, opts.render)?;
        }
        if name == "bicycle_mount" && args.bicycle && frames >= 215 {
            anyhow::ensure!(deepest_tire >= -0.03, "bicycle_mount: tire penetrated the road by {:.3} m", -deepest_tire);
            anyhow::ensure!(got_in && crank_travel > 0.1 && player.mode == Mode::OnFoot,
                "bicycle_mount: the rider must reach the saddle, pedal and dismount (crank {crank_travel:.3}, {:?})", player.mode);
        }
        if let Some(walk) = &dock_walk {
            anyhow::ensure!(walk.boarded.is_some() && walk.at_wheel.is_some(), "fishing_dock must walk from the surveyed dock to the wheel. Boarded {:?}, player {:?}, feet {:?}", walk.boarded, player.mode, player.character.feet());
        }
        if npc_turn { anyhow::ensure!(turn_steer > 0.12 && turned_driver_pose && driven_metres > 1.0, "npc_turn needs steering wheel motion and a changed driver pose. Wheel {turn_steer}, hands {turned_driver_pose}"); }
        if boat_gate && frames >= 120 {
            anyhow::ensure!(player.mode == Mode::OnFoot && player.aboard_boat(&cw).is_some() && !car_access.is_active(), "boat_board must reach the walkable deck");
        } else if boat_access && frames >= 120 {
            anyhow::ensure!(matches!(player.mode, Mode::Boating(_)) && !car_access.is_active(), "boat_access must walk to the helm and take control");
        }
        if access_path && frames >= ACCESS_FRAMES {
            anyhow::ensure!(got_in && player.mode == Mode::OnFoot && !car_access.is_active(),
                "car_access: the two F taps must reach driving and return to foot");
            anyhow::ensure!(!args.vehicle_entry || max_door.iter().all(|&fraction| fraction > 0.9),
                "car_access: both transitions must fully open the driver door: {max_door:?}");
            println!("car access: door maxima {max_door:?}, reached driving and back on foot");
        }
        let distance: f64 = track.windows(2).map(|w| (w[1] - w[0]).length()).sum();
        let climbed = track.iter().map(|p| p.y).fold(f64::MIN, f64::max) - track.iter().map(|p| p.y).fold(f64::MAX, f64::min);
        let crossed = walk.intersections.iter().filter(|q| track.iter().any(|p| (p.x - q[0]).hypot(p.z - q[1]) < 10.0)).count();
        // Steepest 20 m stretch actually travelled.
        let mut steepest: f64 = 0.0;
        for a in 0..track.len() {
            for b in a + 1..track.len() {
                let run = (track[b].x - track[a].x).hypot(track[b].z - track[a].z);
                if run >= 20.0 {
                    steepest = steepest.max((track[b].y - track[a].y).abs() / run);
                    break;
                }
            }
        }
        let (med, p95, max) = (percentile(&player_ms, 50.0), percentile(&player_ms, 95.0), percentile(&player_ms, 100.0));
        let pass_med = med <= PLAYER_MEDIAN_BUDGET_MS;
        let pass_max = max <= PLAYER_HITCH_BUDGET_MS;
        let v = |b: bool| if b { "PASS" } else { "FAIL" };
        let inserted = cw.stats.tiles_inserted - inserted0;
        println!(
            "\n[{name}] {} frames, {:.0} m travelled, {:.1} m climbed, steepest 20 m stretch {:.1} %, {} intersections crossed, {} collision tiles streamed in ({} resident)\n  PLAYER STEP (input + fixed step + physics + collision streaming + camera) ms: median {med:.3} [{}]  p95 {p95:.3}  max {max:.3} [{}]   (budget: median <= {PLAYER_MEDIAN_BUDGET_MS} ms, no hitch > {PLAYER_HITCH_BUDGET_MS} ms)\n  split (median / max ms): fixed step {:.3} / {:.3}, collision streaming (owner thread) {:.3} / {:.3} (one tile insert max {:.3}, remove max {:.3}), camera {:.3} / {:.3}; tile cook (worker threads) max {:.2} ms\n  frame CPU incl. render encode/submit ms: median {:.3}  p95 {:.3}  max {:.3}\n  ground: {}; spawn load {spawn_load_ms:.0} ms; render settle {settle_ms:.0} ms",
            player_ms.len(),
            distance,
            climbed,
            steepest * 100.0,
            crossed,
            inserted,
            cw.stats.tiles_resident,
            v(pass_med),
            v(pass_max),
            percentile(&step_ms, 50.0),
            percentile(&step_ms, 100.0),
            percentile(&pump_ms, 50.0),
            percentile(&pump_ms, 100.0),
            cw.stats.insert_ms_max,
            cw.stats.remove_ms_max,
            percentile(&camera_ms, 50.0),
            percentile(&camera_ms, 100.0),
            cw.stats.cook_ms_max,
            percentile(&frame_cpu_ms, 50.0),
            percentile(&frame_cpu_ms, 95.0),
            percentile(&frame_cpu_ms, 100.0),
            if driving {
                format!("all four wheels on the ground {:.1} % of frames, datum min {min_gap:.3} m from the collider under it", four_wheels as f64 * 100.0 / player_ms.len().max(1) as f64)
            } else {
                format!("feet min {min_gap:.3} m from the ground collider, {under_ground} frames more than 5 cm under it")
            },
        );
        // the longest step: did the thread run, or wait?
        let worst = player_ms.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(k, _)| k).unwrap_or(0);
        // A platform without a thread cycle counter has wall times only.
        // Keep the indexed readings for the longest frame and summarize observed pairs.
        let (on_cpu, off_cpu): (Vec<_>, Vec<_>) = player_ran.iter().zip(&player_ms)
            .filter(|(ran, _)| ran.is_finite())
            .map(|(&ran, &wall)| (ran, (wall - ran).max(0.0)))
            .unzip();
        let cpu_detail = match player_ran.get(worst).filter(|ran| ran.is_finite()) {
            Some(ran) => format!("thread ran {ran:.3} ms; off-CPU time per step median {:.3} / max {:.3} ms", percentile(&off_cpu, 50.0), percentile(&off_cpu, 100.0)),
            None => String::from("thread CPU time unavailable"),
        };
        println!(
            "  hitch: longest step frame {worst}: {:.3} ms wall, process page faults during it {:.0} (median a step {:.0}) (fixed step {:.3}, collision {:.3}, camera {:.3}); {cpu_detail}; thread priority {}",
            player_ms.get(worst).copied().unwrap_or(f64::NAN),
            player_faults.get(worst).copied().unwrap_or(f64::NAN),
            percentile(&player_faults, 50.0),
            step_ms.get(worst).copied().unwrap_or(f64::NAN),
            pump_ms.get(worst).copied().unwrap_or(f64::NAN),
            camera_ms.get(worst).copied().unwrap_or(f64::NAN),
            eo_render::hitch::thread_priority(),
        );
        let warmup = args.warmup.min(frames.saturating_sub(1));
        let gpu_samples = if let (Some(t), Some((ctx, ..))) = (cabin_timer, &gpu_state) {
            let stamps = t.read(ctx, frame_cpu_ms.len())?;
            let (gpu, _) = crate::bench::frame_times(&frame_cpu_ms, &stamps, ctx.queue.get_timestamp_period().into())
                .ok_or_else(|| anyhow!("incomplete GPU timestamps for {name}"))?;
            Some(gpu.into_iter().skip(warmup).collect::<Vec<_>>())
        } else { None };
        verdicts.push((name, pass_med && pass_max && under_ground == 0));
        if let Some(trace) = recording { trace.save(&capture_dir)?; }
        let mut report = json!({
            "name": name,
            "frames": player_ms.len(),
            "entry_handoff_ticks": entry_handoff,
            "rendered": opts.render,
            "keyboard_drive": keyboard_drive.then(|| handling.report(&player, &cw)),
            "dock_to_helm": dock_walk.as_ref().map(|w| json!({"starting_dock": w.dock.to_array(), "on_deck_tick": w.boarded, "at_helm_tick": w.at_wheel})),
            "resident_turn": npc_turn.then(|| json!({"travelled_m": driven_metres, "frames": player_ms.len(), "wheel_angle_rad": turn_steer, "hands_turned": turned_driver_pose})),
            "resident_fixture": cabin_count.map(|occupied| json!({ "cars": 8, "visible_driver_instances": if args.vehicle_occupants { occupied } else { 0 },
                "warmup_frames": warmup, "completed_frame_wall_ms": summary(&complete_frame_ms[warmup.min(complete_frame_ms.len())..]), "gpu_cull_to_post_ms": gpu_samples.as_deref().map(summary), "frame_cpu_ms": summary(&frame_cpu_ms[warmup.min(frame_cpu_ms.len())..]) })),
            "distance_m": distance,
            "climbed_m": climbed,
            "steepest_grade_travelled": steepest,
            "intersections_crossed": crossed,
            "collision_tiles_streamed": inserted,
            "player_step_ms": summary(&player_ms),
            "player_step_definition": "input pilot + Player::advance (fixed 1/60 s step: controller or car + Rapier world step) + collision tile pump (owner-thread insert/remove) + camera rig with its probes",
            "collision_pump_ms": summary(&pump_ms),
            "fixed_step_ms": summary(&step_ms),
            "camera_ms": summary(&camera_ms),
            "tile_insert_ms_max": cw.stats.insert_ms_max,
            "tile_remove_ms_max": cw.stats.remove_ms_max,
            "tile_cook_ms_max_worker": cw.stats.cook_ms_max,
            "frame_cpu_ms": summary(&frame_cpu_ms),
            "median_verdict": v(pass_med),
            "max_verdict": v(pass_max),
            "min_ground_gap_m": min_gap,
            "frames_feet_under_ground": under_ground,
            "first_floor_breach": first_floor_breach,
            "first_stall": first_stall,
            "frames_four_wheels_down": four_wheels,
            "peak_physical_walkers": peak_walker_bodies,
            "walker_vehicle_impacts": cw.walking_bodies.vehicle_impacts,
            "brake_hold_drift_m": crossing_stop.map(|_| brake_hold_drift),
            // hitch
            "player_step_on_cpu_ms": summary(&on_cpu),
            "player_step_off_cpu_ms": summary(&off_cpu),
            "longest_step": { "frame": worst, "wall_ms": player_ms.get(worst), "ran_ms": player_ran.get(worst), "fixed_step_ms": step_ms.get(worst), "collision_pump_ms": pump_ms.get(worst), "camera_ms": camera_ms.get(worst) },
            "thread_priority": eo_render::hitch::thread_priority(),
        });
        // the drawn solids' share (eo-player solids.rs: props, kit parts; tiles cooked again once they came)
        report["tile_cook_ms_total_worker"] = json!(cw.stats.cook_ms_total);
        report["collision_solid_boxes_inserted"] = json!(cw.stats.solid_boxes_inserted);
        report["collision_tiles_refreshed"] = json!(cw.stats.tiles_refreshed);
        // the drawn solids: their triangles inserted and the cook time each source took (ms over the tiles)
        report["collision_solid_triangles_inserted"] = json!(cw.stats.solid_triangles_inserted);
        report["collision_solid_source_ms"] = json!(cw.buildings.solid_names().into_iter().zip(cw.stats.solid_source_ms.iter().copied()).collect::<std::collections::BTreeMap<_, _>>());
        // (eo-render street.rs `collision_ring`) street tiles in the collision ring seen drawn as far strips
        if let (Some(a), Some(b)) = (ring0, ring_stats(&gpu_state)) {
            report["street_ring_far_tiles"] = json!(b.0 - a.0);
            report["street_ring_far_updates"] = json!(b.1 - a.1);
            report["street_updates"] = json!(b.2 - a.2);
        }
        reports.push(report);
    }
    // the scripted swims (swim_bench.rs), each only when `--segments` names it
    for name in swim_bench::ROUTES {
        if !opts.segments.as_ref().is_some_and(|only| only.iter().any(|s| s == name)) {
            continue;
        }
        let capture_dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
        let (report, ok) = swim_bench::run(name, args, opts, &world, &mut gpu_state, &mut agents_rt, &mut props_rt, &mut visual, &capture_dir)?;
        verdicts.push((name, ok));
        reports.push(report);
    }
    // (`--jump-assist`) the drawn jump-assist demos (jump_bench.rs), each only when `--segments` names it
    for name in jump_bench::ROUTES {
        if !opts.segments.as_ref().is_some_and(|only| only.iter().any(|s| s == name)) {
            continue;
        }
        let capture_dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
        let (report, ok) = jump_bench::run(name, args, opts, &world, &mut gpu_state, &mut agents_rt, &mut props_rt, &mut visual, &capture_dir)?;
        verdicts.push((name, ok));
        reports.push(report);
    }
    // (`--latch-taps`) the scripted Jump taps (tap_bench.rs), only when `--segments` names them
    if opts.segments.as_ref().is_some_and(|only| only.iter().any(|s| s == tap_bench::ROUTE)) {
        let latch = args.game.latch_taps;
        let (report, ok) = tap_bench::run(args, opts, &world, walk.path[0], latch)?;
        verdicts.push((tap_bench::ROUTE, ok));
        reports.push(report);
    }
    let dir = args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
    std::fs::create_dir_all(&dir)?;
    let out = dir.join("play.json");
    std::fs::write(&out, serde_json::to_vec_pretty(&json!({
        "schema_version": 2, "build": crate::bench::shots::build_json(&world.paths.repo_root),
        "binary_sha256": eo_assets::glb::sha256_hex(&std::fs::read(std::env::current_exe()?)?),
        "command": std::env::args_os().map(|s| s.to_string_lossy().into_owned()).collect::<Vec<_>>(),
        "width": args.width, "height": args.height, "look_digest": crate::bench::shots::look_digest(args),
        "segments": reports, "budget": { "median_ms": PLAYER_MEDIAN_BUDGET_MS, "hitch_ms": PLAYER_HITCH_BUDGET_MS } }))?)?;
    println!("\nwrote {}", out.display());
    let failed: Vec<&str> = verdicts.iter().filter(|v| !v.1).map(|v| v.0).collect();
    if !failed.is_empty() {
        println!("player route checks failed for {failed:?}");
        anyhow::ensure!(!args.perf.check_max, "player route checks failed for {failed:?}");
        // (`--segments jump_taps`) a check, not a timing: its failure is the run's, with or
        // without `--check-max`
        anyhow::ensure!(!failed.contains(&tap_bench::ROUTE), "player route checks failed for {failed:?}");
    }
    anyhow::ensure!(reports.iter().all(|r| r["frames_feet_under_ground"].as_u64() == Some(0)),
        "character penetrated the route floor, see {}", out.display());
    Ok(())
}

// The O key starts from the player's SF camera. A supervised restore must
// retire the same remote cut as leaving flight with O, including its walker.
fn park_flight(fly: &mut crate::fly::FlyMode, planet: Option<&mut crate::planet::Flight>) {
    if let Some(p) = planet {
        p.city_view();
    }
    fly.leave();
}

#[cfg(unix)]
fn city_controls_idle(raw: &eo_player::input::RawInput) -> bool {
    raw.held.is_empty()
        && raw.down_since.is_empty()
        && !raw.direction_pressed
        && raw.mouse_dx == 0.
        && raw.mouse_dy == 0.
        && raw.gamepad.as_ref().is_none_or(|pad| {
            use eo_player::input::{apply_stick_curve, apply_trigger, gamepad};
            // Use gameplay's own radial deadzones and trigger thresholds.
            pad.axes.chunks_exact(2).all(|xy| apply_stick_curve(xy[0], xy[1]).2 == 0.)
                && pad.buttons.iter().enumerate().all(|(i, &v)| {
                    v.is_finite() && if i == gamepad::LT as usize || i == gamepad::RT as usize {
                        apply_trigger(v) == 0.
                    } else {
                        v <= 0.5
                    }
                })
        })
}

mod window {
    use super::*;
    use super::resident::world_abi as water;
    use winit::application::ApplicationHandler;
    use winit::dpi::PhysicalSize;
    use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, EventLoop};
    use winit::keyboard::{KeyCode, PhysicalKey};
    use winit::window::{CursorGrabMode, Window, WindowId};

    struct Gfx {
        window: Arc<Window>,
        offscreen: Option<wgpu::Texture>,
        /// (the shared engine) what a frame is drawn into while its window is covered or on another space.
        covered: Option<wgpu::Texture>,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        display: crate::display::Display,
        ctx: GpuContext,
        renderer: Renderer,
        targets: Targets,
        models: ModelRuntime,
        agents: crate::agents::AgentRuntime, // agents
        visual: crate::agents::PlayerVisual,
        audio: crate::audio::AudioRuntime, // the device (`--no-audio`, `--audio-null`)
        props: crate::props::PropsRuntime,
        pacer: eo_render::pace::WaitPacer, // the driver's submission spike, taken in the swapchain wait
        /// the photo mode panel (made the first time photo mode opens).
        ui: Option<eo_ui::Ui>,
        fade: crate::fade::Fade, // the landmark lift's fade
        perf: crate::perf_log::LivePerfTracker,
        devlogs_seq: u64,
        /// (`EO_LIVE_AB=1`) the shared live game's A/B jobs (bench/lab.rs).
        ab: Option<crate::bench::lab::Host>,
    }

    /// A frame's output with no swapchain behind it, the size of the window.
    fn off_screen(ctx: &GpuContext, config: &wgpu::SurfaceConfiguration) -> wgpu::Texture {
        ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("live game offscreen output"),
            size: wgpu::Extent3d { width: config.width, height: config.height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format: config.format, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &config.view_formats,
        })
    }

    impl Gfx {
        /// The next A/B job, if one waits, between two frames; true when one ran.
        fn run_ab(&mut self, world: &World, args: &Args, cam: &Camera, recording: bool, _cw: &CollisionWorld) -> bool {
            !recording && self.ab.as_mut().is_some_and(|ab| ab.poll(&self.ctx, &mut self.renderer, world, &mut self.models, &mut self.props, &mut self.agents, args, cam, #[cfg(eo_resident_host)] _cw))
        }
    }

    struct App {
        #[cfg(unix)]
        live: Option<live::Session>,
        starter_parking: Option<starter_parking::Reservation>,
        /// The player's cars whose places the parked cars have left (`props.stand_down`).
        cars_placed: usize,
        original_starter: Option<(usize, (u32, u32))>,
        contact_physics: bool,
        pedestrian_physics: bool,
        dog_physics: bool,
        npc_interact: bool,
        car_theft: bool,
        interior_eye: bool,
        walking_lens: walk_lens::WalkingLens,
        /// (`--house-eye-camera`, `--enterable-houses`) the eye camera in a room of an open kit house.
        kit_room_eye: bool,
        /// User-toggled first-person camera (`F5`); false = third-person (including underground stations).
        first_person: bool,
        workshop_cockpit: bool,
        /// (`first_person` while driving) the lens at the driver's eye.
        drive_eye: drive_eye::DriveEye,
        coupe_panels: bool,
        coupe_textures: bool,
        coupe_optics: bool,
        car_access: crate::car_access::CarAccess,
        world: World,
        args: Args,
        cli_raw: Vec<String>,
        settings_apply: bool,
        prefetch_materials: bool,
        material_prefetch: Option<material_prefetch::State>,
        prefetch_startup_error: Option<anyhow::Error>,
        paused: bool,
        /// (`--subway`) Interactive BART / Clipper Ticket Kiosk mini-game overlay open.
        clipper_kiosk_open: bool,
        ui_input: eo_ui::Input,
        ui_mouse_down: bool,
        cursor: [f32; 2],
        last_time_pref: (Option<f64>, Option<bool>),
        last_weather_pref: Option<String>,
        gfx: Option<Gfx>,
        /// photo mode (P), None with `--no-photo-mode`.
        photo: Option<crate::photo::PhotoMode>,
        /// fly mode (O), None with `--no-fly-mode`.
        fly: Option<crate::fly::FlyMode>,
        planet: Option<crate::planet::Flight>,
        surveyed_turf: bool,
        ride: train_view::Ride,
        cw: CollisionWorld,
        traffic_bodies: eo_player::traffic::TrafficBodies,
        people_bodies: eo_player::people_contact::PeopleBodies,
        /// (`--crash-sound`) what the cars struck and scraped in the frame.
        impacts: eo_player::impacts::Impacts,
        car_fx: eo_player::car_fx::CarFx,
        /// (`--solid-traffic`) the trains and cyclists near the player as bodies.
        moving_solids: eo_player::moving_solids::MovingSolids,
        /// (`--train-boarding`) the time this frame's trains are pinned to.
        train_time: Option<f64>,
        door: Option<crate::house::Door>,
        /// (`--enterable-houses`) the kit houses opened round the player and their front doors.
        kit_doors: Option<crate::kit_doors::KitDoors>,
        /// (`--enterable-houses` + `--house-interior-detail`) interactive doors, garage wall button, lights, hearth & seating.
        house_interact: Option<crate::house_interact::HouseInteraction>,
        /// Last rendered camera world `(eye, forward)` for exact 3D left-click raycast picking.
        last_cam_ray: Option<(DVec3, DVec3)>,
        /// (`--supermarket`) the market's sliding doors (they open for the player and the walkers near them).
        supermarket_doors: Option<crate::supermarket::SlidingDoors>,
        /// (`--subway`) Embarcadero commuters, ticketed faregates, and TVM/booth prompts.
        subway_life: Option<crate::subway_life::SubwayLife>,
        /// (`--npc-behavior` / `--npc-stories`) Live interactive NPC sprint-bump cooldowns & HUD toast.
        npc_live: NpcLiveState,
        player: Player,
        start_boat: Option<usize>,
        map: ActionMap,
        raw: RawInput,
        interact_requested: bool,
        click_requested: bool,
        lift_floor_requested: u8,
        vehicle_toggle_requested: bool,
        /// (`--play-hud`) The HUD drawn on every frame of play, minimal unless the player chose.
        play_hud: bool,
        context_hud: bool,
        hud_revision: Option<u64>,
        /// The game lane's counters of this run (`play-counters.json`, play/counters.rs).
        forward_field: forward_feed::Window,
        #[cfg(unix)]
        moving_gold: moving_gold::Cadence,
        counters: counters::PlayCounters,
        /// (`--tap-script N`) the scripted taps fed through `key_input`, and their clock.
        tap_script: Option<tap_script::TapScript>,
        script_t0: Option<Instant>,
        grab_frame: bool,
        /// The last frame an offscreen game sent, still on the card while the next one is made.
        offscreen_sent: Option<wgpu::SubmissionIndex>,
        /// (`--tap-script`) The saved play frame and the clock's line box drawn in it
        /// (`HudReadout::clock_box`), for the clock's contrast in `play-counters.json`.
        grabbed: Option<(std::path::PathBuf, [f32; 4])>,
        looking: bool,
        last: Instant,
        location_notice: Option<(Instant, String)>,
        fps_frames: u32,
        fps_t: Instant,
        player_ms_max: f64,
        player_ms_sum: f64,
        process_start: Instant,
        water_state: water::WaterState,
        liquid_impulses: Vec<eo_render::liquid::LiquidImpulse>,
        /// What the swimmer's `--swim-*` switches read from the drawn world (swim_water.rs).
        swim_feed: swim_water::SwimWaterFeed,
        /// (`--no-real-time-clock`: off) the world clock advances by the real frame time.
        real_time_clock: bool,
    }

    pub fn run(args: &Args, opts: &PlayOpts, cli_raw: &[String], settings_apply: bool, process_start: Instant) -> Result<()> {
        #[cfg(unix)]
        let live = match super::editor_options(opts, cli_raw) {
            Some(hot_reload) => live::Session::from_env(hot_reload)?,
            None => None,
        };
        // A fresh on-foot resume must never inherit a saved physics timeline.
        // Check resolved starts (including presets) before opening a location or loading the world.
        #[cfg(unix)]
        if let Some(session) = &live {
            session.validate_prefetch_start(args, opts)?;
        }
        let saved = opts.physics_location.as_deref().map(trace::Location::load).transpose()?;
        let mut resolved = args.clone();
        if let Some(loc) = &saved { loc.apply_world(&mut resolved)?; }
        let args = &resolved;
        let mut world = load_world(args)?;
        #[cfg(unix)]
        if live.is_some() {
            crate::scoped_settings::set_city(&world.city);
        }
        let terrain = opts.planet.enabled(crate::fly::enabled())
            .then(|| eo_farshore::planet::terrain(&world.paths, world.farshore.clone()).map(Arc::new)).transpose()?;
        let (mut cw, door) = collision_world_in_region(&world, opts.collision_threads, args.landmark_access, terrain.clone())?;
        let supermarket_doors = match (&world.supermarket, world.supermarket_handles) {
            (Some(sm), Some(handles)) => Some(crate::supermarket::SlidingDoors::new(sm, &world.scene, handles, &mut cw)?),
            _ => None,
        };
        let subway_life = if eo_landmarks::features::subway() {
            match crate::subway_life::SubwayLife::new(&world, &mut cw) {
                Ok(sl) => Some(sl),
                Err(e) => {
                    eprintln!("subway-life: unavailable ({e:#})");
                    None
                }
            }
        } else {
            None
        };
        let s = crate::bench::spawn(); // the spawn on the scaled plan
        let mut feet = DVec3::new(s[0] as f64, world.elevation.ground(s[0] as f64, s[1] as f64), s[1] as f64);
        let mut yaw = 0.0;
        if world.park.is_some() { (feet, yaw) = crate::park::lakeshore(&world); }
        let start_boat = if opts.boat_drive {
            anyhow::ensure!(args.moving_boats(),
                "--drive-boat requires water, boats and boat motion at floating docks with props enabled");
            let index = starting_boat(&world).context("no motor yacht is available at the marina")?;
            let fleet = world.fleet.as_ref().unwrap();
            let boat = &fleet.boats[index];
            feet = DVec3::new(boat.pos[0], fleet.sea_y + boat.hull.freeboard(), boat.pos[1]);
            yaw = boat.yaw();
            Some(index)
        } else {
            None
        };

        if opts.beaver_spawn && let Some(h) = &world.house {
            feet = h.entry_position();
            yaw = h.entry_yaw();
        }
        if opts.subway_spawn {
            let (pos, heading) = embarcadero_spawn(&world.elevation)?;
            feet = pos;
            yaw = heading;
        }
        if let Some([x, z, heading]) = opts.spawn {
            feet = DVec3::new(x, world.elevation.ground(x, z), z);
            yaw = heading;
        }
        if opts.gate_drive {
            anyhow::ensure!(args.landmarks && opts.dive.is_none() && saved.is_none(), "--drive-golden-gate requires landmarks and selects its own starting location");
            let js = eo_landmarks::LandmarksJs::get();
            let gate = eo_landmarks::golden_gate::data(js);
            let site = eo_landmarks::golden_gate::Site::new(&gate);
            let plan = eo_landmarks::golden_gate::plan(js, &site, &|x,z| world.elevation.ground(x,z));
            // Start on the middle northbound lane at the south approach arch.
            let lane = eo_landmarks::data::num(&gate.dimensions, "roadwayM") / 4.0;
            let [x,z] = site.deck_point(plan.arch_north_c, lane);
            let ahead = site.deck_point(plan.arch_north_c + 1., lane);
            feet = DVec3::new(x, plan.deck_top(plan.arch_north_c) + 0.5, z);
            yaw = (ahead[0] - x).atan2(ahead[1] - z);
        }
        if let Some(name) = &opts.dive {
            let start = crate::ocean_habitat::start(world.marine_floor.as_ref().expect("play validated the dive"), name)?;
            feet = start.0;
            yaw = start.1;
            eprintln!("Playable dive {name} at {feet:.2}, facing {yaw:.2} radians");
        }
        let mut starter_parking = None;
        let mut original_starter = None;
        let mut player = if let Some(location) = &saved {
            location.restore(&mut cw)?
        } else {
            cw.load_blocking(feet, pworld::LOAD_RADIUS_M);
            if opts.dive.is_none() && !opts.gate_drive && start_boat.is_none() { feet.y = cw.arrival_y(feet.x, feet.z); }
            let mut player = Player::new(feet, yaw);
            player.spawn_config = opts.vehicle;
            if opts.dive.as_deref() == Some("kelp") { player.pitch = -12_f64.to_radians(); }
            if args.bicycle {
                crate::bicycle::spawn_beside(&mut player, &mut cw, opts.bicycle_paint)?;
            }
            if opts.gate_drive {
                let car = player.spawn_vehicle_below(&mut cw, feet, yaw);
                player.enter_vehicle(car);
            } else if opts.dive.is_none() && start_boat.is_none() && !opts.subway_spawn {
                if opts.clear_starter_parking && args.props && args.agents
                    && eo_data::groundscale::vehicles() == 1.0
                    && !opts.record_physics && opts.replay_physics.is_none()
                {
                    starter_parking = starter_parking::spawn(&world, &mut player, &mut cw, feet, yaw, &args);
                } else {
                    cw.step_physics(); // what was just loaded is met by the placing
                    let (x, z) = (feet.x - yaw.cos() * 4.0, feet.z + yaw.sin() * 4.0);
                    let at = player.free_car_spot(&cw, player.spawn_config, x, z, yaw).map_or((x, z), |p| (p.x, p.z));
                    let slot = player.spawn_vehicle(&mut cw, at.0, at.1, yaw);
                    original_starter = Some((slot, player.vehicles[slot].body.into_raw_parts()));
                }
            }
            player
        };
        player.swim_options = opts.swim;
        player.on_foot_cam.close_follow = opts.walking_lens.close;
        player.character.smooth_curb_step = opts.smooth_curb_step;
        player.camera_feel = opts.camera_feel; // (`--camera-feel`, `--no-camera-shake`)
        player.head_bob_on = opts.head_bob == Some(true);
        player.latch_taps = args.game.latch_taps; // (`--latch-taps`, game_lane.rs)
        player.character.jump_assist = args.game.jump_assist; // (`--jump-assist`, game_lane.rs)
        let mut event_loop = EventLoop::builder();
        #[cfg(target_os = "macos")]
        if crate::bench::lab::Host::requested() {
            winit::platform::macos::EventLoopBuilderExtMacOS::with_activate_ignoring_other_apps(&mut event_loop, false);
        }
        let event_loop = event_loop.build()?;
        let swim_feed = swim_water::SwimWaterFeed::new(opts.swim, &world);
        let house_interact = eo_render::kit::enterable_houses()
            .then(|| crate::house_interact::for_world(world.stucco_house_dynamic.clone()))
            .flatten();
        let kit_doors = eo_render::kit::enterable_houses().then(|| {
            let mut kd = crate::kit_doors::KitDoors::default();
            kd.items = world.house_items.clone();
            if let Some(sh) = &world.stucco_house {
                kd.set_extra_boxes(sh.building, &sh.colliders);
                if house_interact.is_some() {
                    kd.set_manual_only(sh.building, true);
                }
            }
            kd
        });
        let mut fly = crate::fly::enabled().then(crate::fly::FlyMode::default);
        let planet = if let (Some(terrain), Some(fl)) = (terrain, fly.as_mut()) {
            Some(crate::planet::Flight::in_world(&opts.planet, terrain, &mut world, fl)?)
        } else { None };
        // A supervised on-foot restart must restore the player camera.
        // The planetary controller remains available through the flight key.
        #[cfg(unix)]
        let mut planet = planet;
        #[cfg(unix)]
        if live.as_ref().is_some_and(live::Session::has_resume_pose)
            && let Some(fly) = &mut fly
        {
            park_flight(fly, planet.as_mut());
        }
        let mut app = App {
            #[cfg(unix)]
            live,
            starter_parking,
            cars_placed: 0,
            original_starter,
            contact_physics: opts.contact_physics,
            pedestrian_physics: opts.pedestrian_physics,
            dog_physics: opts.dog_physics,
            npc_interact: opts.npc_interact,
            car_theft: opts.car_theft,
            interior_eye: args.house_finishes && args.house_furniture && opts.interior_eye,
            walking_lens: opts.walking_lens,
            kit_room_eye: opts.interior_eye,
            first_person: false,
            workshop_cockpit: args.game.workshop_cockpit,
            drive_eye: Default::default(),
            coupe_panels: opts.coupe_panels,
            coupe_textures: opts.coupe_textures,
            coupe_optics: opts.coupe_optics,
            car_access: Default::default(),
            world,
            args: args.clone(),
            cli_raw: cli_raw.to_vec(),
            settings_apply,
            prefetch_materials: opts.prefetch_materials,
            material_prefetch: None,
            prefetch_startup_error: None,
            paused: false,
            clipper_kiosk_open: false,
            ui_input: eo_ui::Input::default(),
            ui_mouse_down: false,
            cursor: [0.0, 0.0],
            last_time_pref: (None, None),
            last_weather_pref: None,
            gfx: None,
            photo: crate::photo::enabled().then(|| crate::photo::PhotoMode::new(false, args.time_of_day)),
            fly,
            surveyed_turf: planet.is_some() && opts.planet.surveyed_turf(),
            planet,
            ride: train_view::Ride::new(opts.ride_train),
            cw,
            traffic_bodies: Default::default(),
            people_bodies: Default::default(),
            impacts: Default::default(),
            car_fx: Default::default(),
            moving_solids: Default::default(),
            train_time: None,
            door,
            kit_doors,
            house_interact,
            last_cam_ray: None,
            supermarket_doors,
            subway_life,
            npc_live: NpcLiveState::default(),
            player,
            start_boat,
            map: { let mut m = ActionMap::default(); m.latch_taps = args.game.latch_taps; m }, // (`--latch-taps`)
            raw: RawInput::default(),
            interact_requested: false,
            click_requested: false,
            lift_floor_requested: 0,
            vehicle_toggle_requested: false,
            play_hud: args.game.play_hud,
            context_hud: args.game.context_hud,
            hud_revision: None,
            forward_field: forward_feed::Window::from_env(),
            #[cfg(unix)]
            moving_gold: moving_gold::Cadence::from_env(),
            counters: counters::PlayCounters::default(),
            tap_script: (args.game.tap_script > 0).then(|| tap_script::TapScript::new(args.game.tap_script)),
            script_t0: None,
            grab_frame: false,
            offscreen_sent: None,
            grabbed: None,
            looking: false,
            last: Instant::now(),
            location_notice: None,
            water_state: water::WaterState::default(),
            liquid_impulses: Vec::with_capacity(eo_render::liquid::MAX_IMPULSES),
            fps_frames: 0,
            fps_t: Instant::now(),
            player_ms_max: 0.0,
            player_ms_sum: 0.0,
            process_start,
            swim_feed,
            real_time_clock: opts.real_time_clock,
        };
        event_loop.run_app(&mut app)?;
        if let Some(error) = app.prefetch_startup_error.take() {
            return Err(error);
        }
        if app.material_prefetch.is_some() {
            // The user closed the window before the first play frame.
            return Ok(());
        }
        app.write_counters()
    }

    impl App {
        fn init(&mut self, el: &ActiveEventLoop) -> Result<()> {
            // Restore before choosing the renderer, model and simulation origins.
            // No load redraw advances the camera or the player.
            #[cfg(unix)]
            if self.prefetch_materials
                && let Some(live) = &mut self.live
                && live.has_resume_pose()
            {
                live.resume_for_prefetch(&mut self.player, &mut self.cw, &mut self.first_person)?;
            }
            #[cfg(unix)]
            let hidden = self.live.as_ref().is_some_and(|s| s.offscreen);
            #[cfg(not(unix))]
            let hidden = false;
            // (the shared engine's window comes up behind what the user works in: a restart takes no focus)
            let engine = crate::bench::lab::Host::requested();
            let title = if engine { "Earth Online - shared engine" } else { "Earth Online native - play" };
            let attrs = Window::default_attributes().with_visible(!hidden).with_active(!engine).with_title(title).with_inner_size(PhysicalSize::new(self.args.width, self.args.height));
            let window = Arc::new(el.create_window(attrs)?);
            let scripted = self.tap_script.is_some();
            #[cfg(unix)]
            let scripted = scripted || self.live.as_ref().is_some_and(live::Session::timed_test);
            if scripted && !hidden {
                // (`--tap-script`) a covered window presents nothing (wgpu Occluded): the scripted
                // run keeps its window above the others
                window.set_window_level(winit::window::WindowLevel::AlwaysOnTop);
                if self.tap_script.is_some() { window.focus_window(); }
            }
            let opts = GpuOptions { indirect_validation: self.args.indirect_validation, force_no_indirect_count: self.args.no_indirect_count, force_no_count_emulation: self.args.no_count_emulation, bounded_draws: self.args.bounded_draws, ..Default::default() };
            let instance = GpuContext::create_instance(&opts);
            let surface = instance.create_surface(window.clone())?;
            let ab = crate::bench::lab::Host::requested();
            if ab {
                eo_render::lab::keep_builders(true);
            }
            let ctx = GpuContext::new(instance, Some(&surface), opts)?;
            let size = window.inner_size();
            let (config, display) = crate::display::Display::configure(&ctx, &surface, size, &self.args, crate::display::Overlay::Backdrop)?;
            let format = config.format;
            let offscreen = hidden.then(|| off_screen(&ctx, &config));
            let t_r = Instant::now();
            let p = self.player.position(&self.cw);
            let (renderer, base) = crate::models::make_renderer_at(
                &ctx, &mut self.world, &self.args, format, false, Some([p.x as f32, p.z as f32]),
            )?;
            let ab = ab.then(|| crate::bench::lab::Host::new(&ctx, format, &self.args)).and_then(|h| {
                h.inspect_err(|e| eprintln!("live A/B: off: {e:#}")).ok()
            });
            crate::startup::phase("gpu: renderer", t_r);
            crate::perf_log::log_config("play", &ctx, &self.args, &renderer);
            crate::perf_log::log_window("init", config.width, config.height, window.scale_factor(), self.args.msaa, config.present_mode);
            let mut perf = crate::perf_log::LivePerfTracker::new(&ctx);
            perf.set_drs_active(renderer.look.drs_active());
            let targets = Targets::new(&ctx.device, config.width, config.height, format, self.args.msaa);
            let mut models = ModelRuntime::start_with_prefetch(
                &mut self.world, &self.args, base, p.as_vec3(), self.process_start, self.prefetch_materials,
            );
            models.surveyed_turf = self.surveyed_turf;
            let model = if self.player.vehicles.iter().any(|v| v.spec.config.model == VehicleModel::LocalCoupe) {
                VehicleModel::LocalCoupe
            } else {
                self.player.spawn_config.model
            };
            let mut agents = crate::agents::AgentRuntime::start_play_with_parking(&self.world, &self.args, [p.x, p.z, self.player.yaw], model, self.coupe_textures, self.coupe_optics,
                self.starter_parking.as_ref().map(starter_parking::Reservation::weak), self.original_starter)?;
            agents.npc_interact = self.npc_interact; // (`--npc-interact`)
            self.player.character.push_pedestrians = self.npc_interact;
            let props = crate::props::PropsRuntime::start(&self.world, &self.args);
            let pacer = eo_render::pace::WaitPacer::new(self.args.perf.submit_pacing);
            let mut audio = crate::audio::AudioRuntime::start_car_audio(&self.world, &self.args);
            if self.settings_apply {
                if let Some(path) = eo_ui::settings::default_path() {
                    let s = eo_ui::settings::Settings::load(&path);
                    audio.set_volume(&s);
                    self.map.settings = eo_player::input::InputSettings {
                        look_x: s.input.look_x,
                        look_y: s.input.look_y,
                        aim_multiplier: s.input.aim_multiplier,
                        invert_y: s.input.invert_y,
                    };
                    self.last_time_pref = (s.features.time_of_day, s.features.live_sf_time);
                    self.last_weather_pref = s.features.weather.clone();
                    crate::devlog::apply_stored_bool(s.player.devlogs);
                }
            }
            // A seated driver can move on the very first frame. Finish attaching
            // the private car before handing over control, as the driving captures do.
            if model == VehicleModel::LocalCoupe {
                // A loader that fails ends the wait at once. The limit is for one that hangs, so it
                // leaves room for a big file on slow cores (a stream or a build beside the game).
                agents.wait_ready(&ctx, &renderer, [p.x, p.z, self.player.yaw], 1800.0);
                anyhow::ensure!(agents.lib.as_ref().and_then(|lib| lib.model(model.body())).is_some(),
                    "local coupe failed to load: {:?}", agents.errors);
            }
            let fade = crate::fade::Fade::new(&ctx.device, format);
            if self.prefetch_materials {
                self.material_prefetch = Some(material_prefetch::State::new(&renderer, &self.world, title, self.process_start)?);
                window.set_title("Earth Online - loading materials");
            }
            self.gfx = Some(Gfx { window, surface, offscreen, covered: None, config, display, ctx, renderer, targets, models, agents, visual: crate::agents::PlayerVisual::interactive_paint(&self.args.game), audio, props, pacer, ui: None, fade, perf, devlogs_seq: 0, ab });
            if !self.prefetch_materials {
                self.note_play_ready(p);
            }
            Ok(())
        }

        fn note_play_ready(&self, p: DVec3) {
            eo_render::devlog_msg!(
                eo_render::devlog::Channel::Sim,
                eo_render::devlog::Level::Info,
                "play ready spawn=({:.1},{:.1},{:.1}) quality={} vehicles={}",
                p.x,
                p.y,
                p.z,
                self.args.quality.name(),
                self.player.vehicles.len(),
            );
        }

        fn ensure_ui(&mut self) {
            let Some(g) = self.gfx.as_mut() else { return };
            if g.ui.is_some() {
                return;
            }
            let land = eo_data::LandCover::load(&self.world.paths).ok();
            let path = self.settings_apply.then(eo_ui::settings::default_path).flatten();
            let pois = crate::map_pois::build(&self.world.paths, &self.world.city);
            let mut u = eo_ui::Ui::new(
                &g.ctx.device,
                &g.ctx.queue,
                Some(&self.world.paths.repo_root),
                path,
                Some(eo_ui::MapInputs {
                    city: &self.world.city,
                    land: land.as_ref(),
                    tunnels: self.args.structures.is_some_and(|o| o.tunnels),
                    pois: Some(&pois),
                    backdrop_centre: crate::bench::spawn(),
                }),
            );
            u.play_defaults = true;
            crate::game_lane::apply_play_hud(&mut u, self.play_hud); // (`--play-hud`)
            u.set_context_hud(self.context_hud);
            u.map_teleport = crate::fly::map_teleport_enabled(); // the pause map's pin and teleport
            u.set_map_places(crate::map_pois::places_for_run(&self.world, &self.args)); // the places built this run (`--no-map-places`)
            if u.settings.features.is_empty()
                && u.settings.performance.lighting == eo_ui::settings::DEFAULT_LIGHTING_LEVEL
                && u.settings.world.structures == "off"
            {
                u.settings.performance.lighting = self.args.quality.name().into();
                u.settings.world.structures = match self.args.structures {
                    Some(s) if s.tunnels => "tunnels",
                    Some(_) => "on",
                    None => "off",
                }
                .into();
            }
            u.settings.keep_play_map();
            let mut snap = eo_ui::settings::StartupSnapshot::from_settings(&u.settings, u.play_defaults);
            let sf = eo_render::look::shader_features();
            snap.tsr_compiled = sf.tsr;
            snap.drs_compiled = sf.drs;
            snap.ssaa_compiled = sf.ssaa;
            snap.metalfx_compiled = sf.metalfx || sf.tsr || sf.taa_polish;
            snap.metalfx_supported = eo_render::metalfx::supports_device(&g.ctx.device);
            u.set_startup_snapshot(snap);
            crate::devlog::apply_stored_setting(&mut u);
            self.last_time_pref = (u.settings.features.time_of_day, u.settings.features.live_sf_time);
            self.last_weather_pref = u.settings.features.weather.clone();
            u.set_screen(eo_ui::Screen::Hud);
            g.ui = Some(u);
        }

        // Clear both the latest frame and taps waiting for a physics step.
        fn clear_play_input(&mut self) {
            #[cfg(unix)]
            if let Some(live) = &mut self.live {
                live.cancel_player_look();
            }
            self.raw.direction_pressed = false;
            self.raw.held.clear();
            self.raw.down_since.clear();
            self.raw.mouse_dx = 0.0;
            self.raw.mouse_dy = 0.0;
            self.interact_requested = false;
            self.click_requested = false;
            self.lift_floor_requested = 0;
            self.vehicle_toggle_requested = false;
            self.player.clear_pending_taps();
        }

        fn open_pause(&mut self) {
            self.paused = true;
            self.set_looking(false);
            self.clear_play_input();
            self.ui_input = eo_ui::Input::default();
            self.ui_mouse_down = false;
            self.ensure_ui();
            if let Some(u) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                u.photo = None;
                u.set_screen(eo_ui::Screen::Pause);
            }
            eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "pause opened");
        }

        fn open_clipper_kiosk(&mut self) {
            self.clipper_kiosk_open = true;
            self.set_looking(false);
            self.clear_play_input();
            self.ui_input = eo_ui::Input::default();
            self.ui_mouse_down = false;
            let (balance, has_card) = self
                .subway_life
                .as_ref()
                .map_or((0, false), |s| (s.clipper_balance_cents, s.has_clipper_card));
            if let Some(subway) = &mut self.subway_life {
                subway.cancel_bench_sit();
            }
            self.ensure_ui();
            if let Some(u) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                u.photo = None;
                u.open_clipper_kiosk(balance, has_card, "Embarcadero Station");
            }
            eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "clipper kiosk opened");
        }

        fn close_clipper_kiosk(&mut self) {
            self.clipper_kiosk_open = false;
            self.ui_mouse_down = false;
            self.ui_input = eo_ui::Input::default();
            self.raw.held.clear();
            if let Some(u) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                u.close_clipper_kiosk();
                u.set_screen(eo_ui::Screen::Hud);
            }
            self.set_looking(true);
            eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "clipper kiosk closed");
        }

        /// One key of the play window, as winit delivers it (`window_event`) and as the scripted
        /// taps of `--tap-script` feed it (play/tap_script.rs): the same handler for both.
        fn key_input(&mut self, code: KeyCode, state: ElementState, repeat: bool) {
            // Consume preview keys before driving, panels, live commands or interaction.
            if !self.paused && !self.clipper_kiosk_open && self.args.game.vehicle_materials
                && let Some(g) = &mut self.gfx
                && g.visual.paint.active()
            {
                if state == ElementState::Pressed && !repeat { g.visual.paint.key(code); }
                return;
            }
            #[cfg(unix)]
            if state == ElementState::Pressed && !self.paused && !self.photo.as_ref().is_some_and(|p| p.on)
                && self.live.as_mut().is_some_and(|live| live.key(code, repeat))
            {
                self.set_looking(false);
                return;
            }
            let name = format!("{code:?}");
            if self.paused || self.clipper_kiosk_open {
                if state == ElementState::Pressed {
                    let shift = self.raw.held.contains("ShiftLeft") || self.raw.held.contains("ShiftRight");
                    if !repeat && crate::devlog::handle_hotkey(code, shift, self.gfx.as_mut().and_then(|g| g.ui.as_mut())) {
                        return;
                    }
                    self.ui_input.keys |= match code {
                        KeyCode::ArrowUp => eo_ui::key::UP,
                        KeyCode::ArrowDown => eo_ui::key::DOWN,
                        KeyCode::ArrowLeft => eo_ui::key::LEFT,
                        KeyCode::ArrowRight => eo_ui::key::RIGHT,
                        KeyCode::Enter | KeyCode::NumpadEnter | KeyCode::Space => eo_ui::key::ENTER,
                        KeyCode::Escape => eo_ui::key::ESCAPE,
                        KeyCode::Tab if shift => eo_ui::key::SHIFT_TAB,
                        KeyCode::Tab => eo_ui::key::TAB,
                        KeyCode::KeyR => eo_ui::key::RESET,
                        KeyCode::Digit1 => eo_ui::key::DIGIT_1,
                        KeyCode::Digit2 => eo_ui::key::DIGIT_2,
                        KeyCode::Digit3 => eo_ui::key::DIGIT_3,
                        KeyCode::Digit4 => eo_ui::key::DIGIT_4,
                        _ => 0,
                    };
                    self.raw.held.insert(name);
                } else {
                    self.raw.held.remove(&name);
                }
                return;
            }
            match state {
                ElementState::Pressed => {
                    let shift = self.raw.held.contains("ShiftLeft") || self.raw.held.contains("ShiftRight");
                    if !repeat && crate::devlog::handle_hotkey(code, shift, self.gfx.as_mut().and_then(|g| g.ui.as_mut())) {
                        return;
                    }
                    let photo_on = self.photo.as_ref().is_some_and(|p| p.on);
                    if self.fly.as_ref().is_some_and(|f| f.on) {
                        // fly mode: O or Esc lands back on the player; the clock and weather keys
                        // work as on foot; every other key flies the camera or does nothing.
                        if (code == crate::fly::TOGGLE || code == KeyCode::Escape) && !repeat {
                            self.toggle_fly();
                            return;
                        }
                        if !repeat && self.planet.as_mut().is_some_and(|p| p.key(&name)) {
                            return;
                        }
                        if code == crate::fly::TELEPORT && !repeat {
                            self.teleport_here();
                            return;
                        }
                        if !matches!(code, KeyCode::BracketLeft | KeyCode::BracketRight | KeyCode::Backslash | KeyCode::KeyK) {
                            self.raw.held.insert(name);
                            return;
                        }
                    }
                    // In free flight T keeps its existing teleport meaning. On foot it
                    // visits the running train without moving the player's collision body,
                    // except when `--npc-living` / `--npc-behavior` / `--npc-stories` is active
                    // and a pedestrian is within conversation range (4.5 m).
                    let npc_talk_ready = !repeat
                        && (self.args.npc.behavior || self.args.npc.stories)
                        && !self.ride.active
                        && !photo_on
                        && self.player.mode == Mode::OnFoot
                        && !self.car_access.is_active()
                        && !self.player.is_swimming(&self.cw)
                        && code == KeyCode::KeyT
                        && self.gfx.as_ref().is_some_and(|g| {
                            let feet = self.player.position(&self.cw).as_vec3();
                            g.agents.nearest_npc_within(feet, NPC_TALK_RANGE_M).is_some()
                        });
                    let enter_ride = !npc_talk_ready
                        && code == train_view::TOGGLE
                        && !photo_on
                        && self.player.mode == Mode::OnFoot
                        && !self.car_access.is_active()
                        && self.gfx.as_ref().is_some_and(|g| g.agents.trains.is_some());
                    if (self.ride.active || enter_ride)
                        && !matches!(code, KeyCode::BracketLeft | KeyCode::BracketRight | KeyCode::Backslash | KeyCode::KeyK)
                    {
                        if !repeat && self.ride.key(code) {
                            self.clear_play_input();
                        }
                        return;
                    }
                    if (code == crate::photo::TOGGLE && !repeat && self.photo.is_some()) || (code == KeyCode::Escape && photo_on) {
                        self.toggle_photo();
                        return;
                    }
                    if photo_on && self.photo.as_mut().is_some_and(|p| p.key(code)) {
                        return;
                    }
                    // (in photo mode O is the photo camera's orbit, taken above)
                    if code == crate::fly::TOGGLE && !repeat && self.fly.is_some() {
                        self.toggle_fly();
                        return;
                    }
                    if code == KeyCode::KeyY && self.args.game.vehicle_materials && !repeat
                        && !photo_on && !self.car_access.is_active()
                    {
                        if self.gfx.as_mut().is_some_and(|g| g.visual.open_paint(&self.player, &self.cw, g.agents.lib.as_deref())) {
                            self.clear_play_input();
                            self.ensure_ui();
                        } else {
                            self.location_notice = Some((Instant::now(), "Move closer to your car - ".into()));
                        }
                        return;
                    }
                    if self.coupe_panels && !repeat && !photo_on && !self.car_access.is_active()
                        && let Some(panel) = [KeyCode::KeyH, KeyCode::KeyB, KeyCode::KeyJ].iter().position(|&k| k == code)
                        && let Some(g) = &mut self.gfx
                        && let Some(text) = g.visual.toggle_coupe_panel(&self.player, &self.cw, panel)
                    {
                        self.location_notice = Some((Instant::now(), text));
                        return;
                    }
                    if code == KeyCode::F5 && !repeat && !photo_on
                        && let Mode::Driving(i) = self.player.mode
                        && self.player.vehicles[i].spec.config.model == VehicleModel::LocalCoupe
                        && self.args.game.vehicle_workshop
                    {
                        self.workshop_cockpit = !self.workshop_cockpit;
                        return;
                    }
                    if code == KeyCode::F5 && !repeat && !photo_on && matches!(self.player.mode, Mode::OnFoot | Mode::Driving(_)) {
                        self.first_person = !self.first_person;
                        let label = if self.first_person { "First-person camera - " } else { "Third-person camera - " };
                        self.location_notice = Some((Instant::now(), label.to_owned()));
                        return;
                    }
                    if code == KeyCode::F8 && !repeat && !photo_on {
                        let dir = self.args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
                        let sky = self.gfx.as_ref().map_or(self.args.look.sky, |g| {
                            let live = &g.renderer.look.sky;
                            eo_render::sky::SkyOptions { world_time_s: live.world_time(), ..live.options() }
                        });
                        let options = trace::LocationWorld::of(&self.args, self.world.street.as_deref());
                        let notice = match trace::Location::capture(&self.player, &self.cw, &self.world.city, options, sky, &dir) {
                            Ok((_, street)) => format!("Location saved near {} - ", street.as_deref().unwrap_or("unnamed road")),
                            Err(error) => {
                                eprintln!("could not save physics location: {error:#}");
                                "Could not save physics location - ".to_owned()
                            }
                        };
                        if let Some(g) = &self.gfx { g.window.set_title(&format!("{notice}Earth Online")); }
                        self.location_notice = Some((Instant::now(), notice));
                        return;
                    }
                    // A quick tap may start and finish between redraws.
                    // (in photo mode E flies the camera up: no interaction)
                    if code == KeyCode::KeyE && !repeat && !photo_on {
                        self.interact_requested = true;
                    }
                    // (in photo mode F belongs to the photo panel: no car)
                    if code == KeyCode::KeyF && !repeat && !photo_on {
                        self.vehicle_toggle_requested = true;
                    }
                    if code == KeyCode::Escape && !repeat {
                        self.open_pause();
                        return;
                    }
                    // (photo mode holds the player and the hour: no sleeping; nor while getting in or out of the car)
                    if code == KeyCode::KeyR && !repeat && self.player.mode == Mode::OnFoot && !photo_on && !self.car_access.is_active() {
                        if let (Some(house), Some(g)) = (&self.world.house, &self.gfx) {
                            if house.by_bed(self.player.character.feet()) {
                                g.renderer.look.set_time_of_day(7.0);
                                self.player.character.teleport_feet(house.wake_position());
                            }
                        }
                    }
                    if code == KeyCode::KeyV && !repeat && !photo_on {
                        self.spawn_car_ahead();
                    }
                    // Interactive elevator cab direct floor buttons (`1`, `2`, `3`) take priority
                    // over emotes while standing inside a station elevator cab.
                    if !photo_on
                        && !repeat
                        && self.player.mode == Mode::OnFoot
                        && !self.car_access.is_active()
                        && self.player.in_lift_cab(&self.cw)
                    {
                        let floor = match code {
                            KeyCode::Digit1 | KeyCode::Numpad1 => Some(1),
                            KeyCode::Digit2 | KeyCode::Numpad2 => Some(2),
                            KeyCode::Digit3 | KeyCode::Numpad3 => Some(3),
                            _ => None,
                        };
                        if let Some(f) = floor {
                            self.lift_floor_requested = f;
                            return;
                        }
                    }
                    // Lounging & emotes on foot: L cycles relaxed ground lounging poses
                    // (lie back -> side elbow -> stomach -> lean-back sit -> stand up);
                    // Digit5..Digit8 pick each lounging pose directly; Digit1..Digit4 play
                    // wave/point/crouch/selfie; Digit0 stands back up.
                    if !photo_on
                        && !repeat
                        && self.player.mode == Mode::OnFoot
                        && !self.car_access.is_active()
                        && !self.player.is_swimming(&self.cw)
                        && let Some(g) = &mut self.gfx
                    {
                        use eo_net::presence::Emote;
                        match code {
                            KeyCode::KeyL if self.args.lounge_motions => {
                                g.visual.cycle_lounge();
                                return;
                            }
                            KeyCode::Digit5 if self.args.lounge_motions => {
                                g.visual.set_emote(Emote::LieBack);
                                return;
                            }
                            KeyCode::Digit6 if self.args.lounge_motions => {
                                g.visual.set_emote(Emote::LieSide);
                                return;
                            }
                            KeyCode::Digit7 if self.args.lounge_motions => {
                                g.visual.set_emote(Emote::LieStomach);
                                return;
                            }
                            KeyCode::Digit8 if self.args.lounge_motions => {
                                g.visual.set_emote(Emote::SitLounge);
                                return;
                            }
                            KeyCode::Digit1 => {
                                g.visual.set_emote(Emote::Wave);
                                if self.npc_interact {
                                    g.agents.wave_at(self.player.position(&self.cw),self.player.yaw);
                                }
                                return;
                            }
                            KeyCode::Digit2 => {
                                g.visual.set_emote(Emote::Point);
                                return;
                            }
                            KeyCode::Digit3 => {
                                g.visual.set_emote(Emote::Sit);
                                return;
                            }
                            KeyCode::Digit4 => {
                                g.visual.set_emote(Emote::Selfie);
                                return;
                            }
                            KeyCode::Digit0 => {
                                g.visual.clear_emote();
                                return;
                            }
                            _ => {}
                        }
                    }
                    // Opt-in `--npc-living` / `--npc-behavior` / `--npc-stories` interactive on-foot keys:
                    // T = Talk/Greet, G = Shove, Shift+G = Strike, X = Rob Store (near shopfront) / Brandish.
                    if (self.args.npc.behavior || self.args.npc.stories)
                        && !repeat
                        && !photo_on
                        && !self.ride.active
                        && !self.fly.as_ref().is_some_and(|f| f.on)
                        && self.player.mode == Mode::OnFoot
                        && !self.car_access.is_active()
                        && !self.player.is_swimming(&self.cw)
                        && matches!(code, KeyCode::KeyT | KeyCode::KeyG | KeyCode::KeyX)
                        && let Some(g) = &mut self.gfx
                    {
                        let feet_d = self.player.position(&self.cw);
                        let feet = feet_d.as_vec3();
                        let nearest_talk = (code == KeyCode::KeyT)
                            .then(|| g.agents.nearest_npc_within(feet, NPC_TALK_RANGE_M).map(|(id, _, _)| id))
                            .flatten();
                        let nearest_shove = (code == KeyCode::KeyG)
                            .then(|| g.agents.nearest_npc_within(feet, NPC_SHOVE_RANGE_M).map(|(id, _, _)| id))
                            .flatten();
                        let nearest_shop = (code == KeyCode::KeyX)
                            .then(|| {
                                g.agents
                                    .nearest_storefront_within(feet, NPC_STOREFRONT_RANGE_M, self.world.supermarket.as_deref())
                                    .map(|(id, _, _)| id)
                            })
                            .flatten();
                        if let Some(action) = resolve_npc_key_action(
                            code,
                            shift,
                            true,
                            false,
                            false,
                            false,
                            self.args.npc.behavior,
                            self.args.npc.stories,
                            nearest_talk,
                            nearest_shove,
                            nearest_shop,
                        ) {
                            let now_s = self.process_start.elapsed().as_secs_f64();
                            match action {
                                NpcKeyAction::Greet(npc_id) => {
                                    if g.agents.greet_npc(npc_id, feet) {
                                        g.visual.set_emote(eo_net::presence::Emote::Wave);
                                        self.npc_live.show_toast("Greeted pedestrian", now_s);
                                    }
                                }
                                NpcKeyAction::Shove(npc_id) => {
                                    if g.agents.shove_npc_by_id(npc_id, feet, self.player.yaw) {
                                        self.npc_live.show_toast("Shoved pedestrian", now_s);
                                    }
                                }
                                NpcKeyAction::Strike(npc_id) => {
                                    if g.agents.strike_npc_by_id(npc_id, feet, self.player.yaw) {
                                        self.npc_live.show_toast("Struck pedestrian — witnesses reacting", now_s);
                                    }
                                }
                                NpcKeyAction::RobStore(shop_id) => {
                                    if g.agents.rob_store(shop_id, feet_d, true) {
                                        self.npc_live.show_toast("Store robbery — witnesses reacting", now_s);
                                    }
                                }
                                NpcKeyAction::BrandishWeapon => {
                                    if g.agents.brandish_weapon(feet_d, self.player.yaw) {
                                        self.npc_live.show_toast("Brandished weapon — crowd reacting", now_s);
                                    }
                                }
                            }
                            return;
                        }
                    }
                    if code == KeyCode::KeyM && !repeat && !photo_on
                        && matches!(self.player.mode, Mode::Driving(_)) && !self.car_access.is_active()
                        && let Some(g) = self.gfx.as_mut()
                    {
                        g.audio.cycle_radio();
                    }
                    // Live realistic clock & weather controls in play mode:
                    // `[` / `]` scrub time by 30 minutes, `\` syncs to current San Francisco time,
                    // `K` cycles weather presets and dynamic weather schedule.
                    if !photo_on && let Some(g) = &self.gfx {
                        if code == KeyCode::BracketLeft || code == KeyCode::BracketRight {
                            let step = if code == KeyCode::BracketRight { 0.5 } else { -0.5 };
                            let next = (g.renderer.look.time_of_day() + step).rem_euclid(24.0);
                            g.renderer.look.set_time_of_day(next);
                            return;
                        }
                        if code == KeyCode::Backslash && !repeat {
                            g.renderer.look.set_time_of_day(sf_clock_hour_now());
                            return;
                        }
                        if code == KeyCode::KeyK && !repeat {
                            let mut sky = g.renderer.look.sky.options();
                            sky.weather = next_weather(sky.weather);
                            g.renderer.look.set_sky_options(sky);
                            return;
                        }
                    }
                    // (`--car-lights`) the driver's lamp keys: L, comma, period, slash
                    if let Mode::Driving(k) = self.player.mode && !repeat && eo_player::car_lights::key(k, &format!("{code:?}")) {
                        return;
                    }
                    if code == KeyCode::KeyR {
                        if photo_on { return; }
                        self.raw.direction_pressed |= !repeat;
                    }
                    if !repeat {
                        // (`--latch-taps`) a press the action map reads as a tap of every action
                        // bound to the key, even if it is released before the next frame; the fly
                        // camera's and photo mode's keys returned above, so they never reach it
                        self.raw.down_since.insert(name.clone());
                    }
                    self.raw.held.insert(name);
                }
                ElementState::Released => {
                    self.raw.held.remove(&name);
                }
            }
        }

        /// (`--tap-script N`) The script's keys for this frame, fed through `key_input` before
        /// the redraw reads them.
        fn run_tap_script(&mut self, el: &ActiveEventLoop) {
            let Some(mut script) = self.tap_script.take() else { return };
            let t0 = *self.script_t0.get_or_insert_with(Instant::now);
            let seen = tap_script::Seen {
                now_s: t0.elapsed().as_secs_f64(),
                grounded: self.player.mode == Mode::OnFoot && self.player.character.grounded && !self.player.is_swimming(&self.cw),
                jumps_started: self.player.jump_counts.jumps_started,
                fly_exists: self.fly.is_some(),
                fly_on: self.fly.as_ref().is_some_and(|f| f.on),
                presented_frames: self.counters.presented_frames,
                accumulator_s: self.player.accumulator_s(),
                last_frame_s: self.counters.frame_ms.last().map_or(0.0, |ms| f64::from(*ms) / 1000.0),
                stepless_jump_inputs: self.player.jump_counts.inputs_on_stepless_frames,
                jump_latched: self.player.jump_latched(),
            };
            for act in script.before_frame(&seen) {
                match act {
                    tap_script::Act::Key(code, down) => {
                        self.key_input(code, if down { ElementState::Pressed } else { ElementState::Released }, false);
                    }
                    tap_script::Act::Grab => self.grab_frame = true,
                    tap_script::Act::Exit => el.exit(),
                }
            }
            self.tap_script = Some(script);
        }

        /// Writes `play-counters.json` (play/counters.rs) when any game switch or `--tap-script`
        /// was given; with `--tap-script` a failed verdict is the run's error (a non-zero exit).
        fn write_counters(&self) -> Result<()> {
            let game = self.args.game;
            if game == crate::game_lane::GameSwitches::default() {
                return Ok(());
            }
            let script = self.tap_script.as_ref().map(|s| s.report(game.latch_taps));
            let hud = self.gfx.as_ref().and_then(|g| g.ui.as_ref()).map(|u| u.hud_readout());
            let mut report = self.counters.report(game, &self.map, self.player.jump_counts, hud, script.as_ref().map(|s| s.0.clone()));
            // the clock in the frame the window presented (`--tap-script`'s grab), measured
            report["hud"]["clock_contrast"] = match &self.grabbed {
                Some((path, clock_box)) => match crate::ui::read_png_rgba(path) {
                    Ok((rgba, w, h)) => match eo_ui::contrast::measure_text(&rgba, w as usize, h as usize, *clock_box) {
                        Some(m) => serde_json::json!({ "frame": path, "clock_box": clock_box, "glyph_px": m.glyph_px, "ring_px": m.ring_px,
                            "pale_in_box": m.pale_in_box, "pale_in_margin": m.pale_in_margin,
                            "glyph_luminance": m.glyph, "ring_median": m.ring_median, "ring_p90": m.ring_p90,
                            "ratio_p90": m.ratio_p90(), "ratio_median": m.ratio_median(),
                            "passes": m.passes(eo_ui::contrast::WCAG_TEXT_MIN) }),
                        None => serde_json::json!({ "frame": path, "clock_box": clock_box, "error": "no glyph in the clock's box" }),
                    },
                    Err(e) => serde_json::json!({ "frame": path, "error": format!("{e:#}") }),
                },
                None => serde_json::Value::Null,
            };
            let feet = self.player.character.feet();
            report["end"] = serde_json::json!({ "feet": [feet.x, feet.y, feet.z], "grounded": self.player.character.grounded,
                "swimming": self.player.is_swimming(&self.cw), "on_foot": self.player.mode == Mode::OnFoot });
            let dir = self.args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
            std::fs::create_dir_all(&dir)?;
            let path = dir.join("play-counters.json");
            std::fs::write(&path, serde_json::to_string_pretty(&report)?)?;
            eprintln!("play counters: {} ({})", path.display(), serde_json::to_string(&report)?);
            if let Some((r, false)) = script {
                anyhow::bail!("--tap-script failed: {}", r["verdict"]);
            }
            if game.tap_script > 0 && game.play_hud {
                // (`--play-hud`) with the script, measured in the window a player sees: the HUD
                // drew on the frames of play, minimal for this run's player (who never set the
                // interface: no radar), the clock on its halo on every one of them, and the
                // clock in the saved frame keeps 4.5:1 against the pale side of the pixels next
                // to its ink, with no pale pixel round its line box (`contrast::measure_text`)
                let h = &report["hud"];
                let (drawn, radar, halo) = (h["frames_drawn"].as_u64(), h["frames_with_radar"].as_u64(), h["frames_with_clock_halo"].as_u64());
                anyhow::ensure!(drawn > Some(0) && radar == Some(0) && halo == drawn,
                    "--play-hud: the HUD drew {drawn:?} frames, {radar:?} with the radar, {halo:?} with the clock's halo");
                let c = &report["hud"]["clock_contrast"];
                anyhow::ensure!(c["passes"].as_bool() == Some(true),
                    "--play-hud: the clock in the play frame fails WCAG 2.2 SC 1.4.3's {}:1 (ratio_p90 {}, {} pale pixels round its line box): {c}",
                    eo_ui::contrast::WCAG_TEXT_MIN, c["ratio_p90"], c["pale_in_margin"]);
            }
            Ok(())
        }

        #[cfg(unix)]
        fn editor_pointer_click(&mut self) -> bool {
            if self.photo.as_ref().is_some_and(|p| p.on) {
                return false;
            }
            let cursor = self.cursor;
            let vp = self.gfx.as_ref().map(|g| [g.config.width, g.config.height]);
            let (Some(live), Some(vp)) = (self.live.as_mut(), vp) else {
                return false;
            };
            live.pointer_click(cursor, vp)
        }

        #[cfg(not(unix))]
        fn editor_pointer_click(&mut self) -> bool {
            false
        }

        #[cfg(unix)]
        fn editor_pointer_wheel(&mut self, delta: winit::event::MouseScrollDelta) -> bool {
            let cursor = self.cursor;
            let vp = self.gfx.as_ref().map(|g| [g.config.width, g.config.height]);
            let (Some(live), Some(vp)) = (self.live.as_mut(), vp) else {
                return false;
            };
            let steps = match delta {
                winit::event::MouseScrollDelta::LineDelta(_, y) => y as f64,
                winit::event::MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
            };
            live.pointer_wheel(cursor, vp, steps)
        }

        #[cfg(not(unix))]
        fn editor_pointer_wheel(&mut self, _delta: winit::event::MouseScrollDelta) -> bool {
            false
        }

        fn set_looking(&mut self, on: bool) {
            self.looking = on;
            if let Some(g) = &self.gfx {
                if on {
                    let _ = g.window.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| g.window.set_cursor_grab(CursorGrabMode::Confined));
                } else {
                    let _ = g.window.set_cursor_grab(CursorGrabMode::None);
                }
                g.window.set_cursor_visible(!on);
            }
        }

        fn redraw(&mut self, el: &ActiveEventLoop) {
            crate::drive_switches::sync();
            let revision = eo_assets::material_live::scoped_revision();
            if self.hud_revision.replace(revision) != Some(revision) {
                self.context_hud = crate::game_lane::hud_setting("ui/hud.context", self.args.game.context_hud);
                if let Some(ui) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                    ui.set_context_hud(self.context_hud);
                }
            }
            // the live row `car/screen.open`: the pause map, Settings or back to play; a tool's
            // screen closes itself, the player's never
            let tab = self.gfx.as_ref().and_then(|g| g.ui.as_ref()).map(|u| u.pause_tab);
            let photo = self.photo.as_ref().is_some_and(|p| p.on);
            match crate::ui::screen_step(crate::ui::shown_screen(self.paused, photo, self.clipper_kiosk_open, tab)) {
                Some(crate::ui::ScreenDo::Open(tab)) => {
                    self.open_pause();
                    if let Some(u) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                        u.set_pause_tab(tab);
                    }
                }
                Some(crate::ui::ScreenDo::Close) => {
                    if photo {
                        self.toggle_photo();
                    }
                    if self.clipper_kiosk_open {
                        self.close_clipper_kiosk();
                    }
                    if self.paused {
                        self.paused = false;
                        if let Some(u) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                            u.set_screen(eo_ui::Screen::Hud);
                            u.release_pause_map();
                        }
                        self.set_looking(true);
                    }
                }
                None => {}
            }
            if self.prefetch_startup_error.is_some() {
                return;
            }
            if let Some(prefetch) = &mut self.material_prefetch {
                let Some(g) = &mut self.gfx else {
                    self.prefetch_startup_error = Some(anyhow!("material prefetch: renderer unavailable"));
                    el.exit();
                    return;
                };
                match prefetch.step(&g.ctx, &g.renderer, &mut g.models, &self.world) {
                    Ok(false) => {}
                    Ok(true) => {
                        g.models.resume_authored(&self.world, &self.args, self.player.position(&self.cw).as_vec3());
                        g.window.set_title(prefetch.title());
                        self.material_prefetch = None;
                        // The final GPU callback retired. The loading time
                        // never enters gameplay, the world clock or the FPS.
                        self.last = Instant::now();
                        self.fps_t = self.last;
                        el.set_control_flow(if g.offscreen.is_some() {
                            winit::event_loop::ControlFlow::Poll
                        } else {
                            g.window.request_redraw();
                            winit::event_loop::ControlFlow::Wait
                        });
                        self.note_play_ready(self.player.position(&self.cw));
                    }
                    Err(error) => {
                        eprintln!("init failed: {error:#}");
                        self.prefetch_startup_error = Some(error);
                        el.exit();
                    }
                }
                return;
            }
            #[cfg(target_os = "macos")]
            let profile = crate::bench::submissions::play::Redraw::begin();
            macro_rules! detail {
                ($phase:expr) => {{
                    #[cfg(target_os = "macos")]
                    if let Some(p) = &profile { p.detail_boundary($phase); }
                }};
            }
            self.run_tap_script(el);
            let photo_on = self.photo.as_ref().is_some_and(|p| p.on);
            // The same handler as window events and --tap-script. Walking and
            // looking are sampled per redraw and never latched into raw input.
            #[cfg(unix)]
            let (planet_walk, planet_look) = {
                let view = self.planet.as_ref().zip(self.fly.as_ref())
                    .filter(|_| !self.paused && !photo_on && !self.ride.active && !self.clipper_kiosk_open
                        && self.raw.held.is_empty() && self.raw.mouse_dx == 0. && self.raw.mouse_dy == 0.)
                    .map(|(p, fly)| p.live_view(fly));
                match self.live.as_mut().and_then(|live| live.planet_input(
                    view, &self.player, &self.cw,
                    city_controls_idle(&self.raw) && !self.car_access.is_active()
                        && self.gfx.as_ref().is_some_and(|g| !g.visual.paint.active()),
                )) {
                    Some(live::PlanetInput::Key(KeyCode::KeyW)) => (true, None),
                    Some(live::PlanetInput::Key(key)) => {
                        self.key_input(key, ElementState::Pressed, false);
                        self.key_input(key, ElementState::Released, false);
                        (false, None)
                    }
                    Some(live::PlanetInput::Look(look)) => (false, Some(look)),
                    None => (false, None),
                }
            };
            // Both detached cameras leave physics at the player, move the streamed
            // scene, simulation focus and sound to the camera, and hide play prompts.
            let fly_on = self.ride.active || self.fly.as_ref().is_some_and(|f| f.on);
            // Keep the instruments visible between prompts without changing the HUD on foot.
            let drive_hud = matches!(self.player.mode, Mode::Driving(_)) && eo_data::drive_next::on("car-hud");
            let want_hud = !self.paused
                && !photo_on
                && !fly_on
                && (self.play_hud || self.context_hud || drive_hud
                    || self.subway_life.is_some()
                    || self.player.lift_hud(&self.cw).is_some()
                    || self.player.lift_prompt(&self.cw).is_some()
                    || self.player.lift_choice(&self.cw).is_some()
                    || self.args.npc.behavior
                    || self.args.npc.stories);
            if (crate::devlog::hud_visible() || want_hud) && self.gfx.as_ref().is_some_and(|g| g.ui.is_none()) {
                self.ensure_ui();
            }
            let now = Instant::now();
            let dt = (now - self.last).as_secs_f64().min(0.1);
            self.last = now;
            #[cfg(unix)]
            let dt = if let (Some(s), Some(g)) = (&mut self.live, &self.gfx) {
                let Some(step) = s.recording_dt(&g.ctx.device, dt, photo_on || self.paused) else { return; };
                step
            } else { dt };
            let aspect = self.gfx.as_ref().map(|g| g.config.width as f64 / g.config.height.max(1) as f64).unwrap_or(16.0 / 9.0);
            #[cfg(unix)]
            let walk_step = if let (Some(s), Some(g)) = (&mut self.live, &mut self.gfx)
                && s.walk_busy()
            {
                let idle = self.lift_floor_requested == 0
                    && self.args.quality == crate::quality::Quality::High
                    && (g.config.width, g.config.height) == (1920, 1080)
                    && (!s.walk_queued() || self.moving_gold.walk_available())
                    && !fly_on && !photo_on && !self.paused && !self.first_person
                    && !self.clipper_kiosk_open && !self.car_access.is_active()
                    && !self.interact_requested && !self.click_requested && !self.vehicle_toggle_requested
                    && city_controls_idle(&self.raw) && !g.visual.paint.active()
                    && g.offscreen.is_some() && g.renderer.planet_scene().is_none()
                    && g.renderer.trace_camera_supported() && !g.renderer.live_game_active()
                    && !eo_agents::motion::player_stance()
                    && !self.args.look.lighting.smooth_time
                    && g.agents.lib.is_some()
                    && g.renderer.agents.get().is_some_and(|a| a.enabled())
                    && self.moving_gold.enabled()
                    && g.renderer.light_samples.get().is_some_and(|s| s.moving_gold_configured());
                s.walk_step(&mut self.player, &self.cw, &mut g.visual, idle)
            } else { false };
            #[cfg(unix)]
            let dt = if walk_step { live::WALK_DT } else { dt };
            let tick_before = self.player.ticks;
            #[cfg(unix)]
            let gold_before = (self.moving_gold.enabled() && self.gfx.as_ref()
                .and_then(|g| g.renderer.light_samples.get())
                .is_some_and(|s| s.moving_gold_configured()))
                .then(|| self.player.position(&self.cw));
            #[cfg(unix)]
            let mut gold_forward = false;
            #[cfg(unix)]
            let mut starter_solve = None;
            // Player: input, fixed steps, collision streaming, camera.
            detail!("player");
            let t0 = Instant::now();
            // photo mode and Pause menu freeze the player's input and the local world.
            let frozen = photo_on || self.paused;
            #[cfg(unix)]
            let frozen = frozen || (!walk_step && self.live.as_ref().is_some_and(live::Session::paused));
            // fly mode: the world runs on, the player gets no input (the keys and mouse fly the camera).
            let wdt = if frozen { 0.0 } else { dt };
            self.counters.frame(dt, !frozen && !fly_on); // (play/counters.rs)
            // The world clock runs on the frame's real time, as the player's fixed steps do: a running
            // escalator's steps (draw.wgsl `esc_move`) then keep pace with the belt that carries the body
            // at any frame rate (at 1/60 s a frame they lagged it at under 60 fps).
            if self.real_time_clock
                && let Some(g) = &self.gfx
            {
                let sky = &g.renderer.look.sky;
                sky.set_clock(sky.world_time(), wdt);
            }
            let mut bench_step = crate::subway_life::BenchSitStep::default();
            let mut open_kiosk_now = false;
            let mut faregate_tapped = false;
            if frozen || fly_on || self.clipper_kiosk_open {
                // (`--latch-taps`) no frame of the player's reads these presses: none is kept for later
                self.raw.down_since.clear();
            }
            if !frozen {
                let frame = if fly_on || self.clipper_kiosk_open { Default::default() } else { self.map.resolve(&mut self.raw, dt, false) };
                #[cfg(unix)]
                let frame = match &mut self.live {
                    Some(live) => {
                        // Only count movement injected by the live control
                        // path, not a keyboard press or a planetary camera.
                        let remote_only = gold_before.is_some() && moving_gold::idle_input(&frame);
                        if let Some(eye) = live.camera_asked() {
                            self.first_person = eye;
                        }
                        let frame = live.input(frame, dt, fly_on || self.clipper_kiosk_open);
                        gold_forward = remote_only && moving_gold::forward_input(&frame);
                        frame
                    }
                    None => frame,
                };
                let mut interact = if self.clipper_kiosk_open {
                    self.interact_requested = false;
                    self.click_requested = false;
                    false
                } else {
                    std::mem::take(&mut self.interact_requested)
                        || frame.tapped(eo_player::input::Action::Interact)
                };
                let clicked = if self.clipper_kiosk_open || fly_on || photo_on {
                    self.click_requested = false;
                    false
                } else {
                    std::mem::take(&mut self.click_requested)
                };
                let lift_floor = if self.clipper_kiosk_open || fly_on {
                    self.lift_floor_requested = 0;
                    0
                } else {
                    std::mem::take(&mut self.lift_floor_requested)
                };
                if let Some(door) = &mut self.door {
                    let feet = self.player.position(&self.cw);
                    // The door waits while the player enters or exits a vehicle.
                    if self.player.mode == Mode::OnFoot && !self.car_access.is_active() && interact {
                        door.toggle(feet);
                    }
                    if door.advance(dt, feet, &mut self.cw)
                        && let Some(g) = &mut self.gfx
                    {
                        g.renderer.look.set_front_door_angle(door.opening_angle());
                        door.upload(&g.renderer, &g.ctx.queue);
                    }
                }
                // (`--enterable-houses`) the kit houses round the player open; a front door swings as it is reached
                if let (Some(doors), Some(g)) = (&mut self.kit_doors, &mut self.gfx)
                    && let Some(kit) = &g.models.kit
                {
                    if self.player.mode == Mode::OnFoot {
                        let feet = self.player.position(&self.cw);
                        if crate::shops::on() {
                            doors.walkers = g.agents.nearby_npc_positions(feet, 40.0);
                        }
                        doors.update(dt, feet, &mut self.cw, kit);
                        for e in doors.take_shops() {
                            g.agents.open_shop(&e);
                        }
                        if doors.started {
                            g.visual.set_emote(eo_net::presence::Emote::OpenDoor);
                        }
                    }
                    doors.upload(kit, &g.renderer, &g.ctx.queue);
                }
                if let Some(hi) = &mut self.house_interact {
                    let feet = self.player.position(&self.cw);
                    let (ray_eye, ray_fwd) = self.last_cam_ray.unwrap_or_else(|| {
                        let fwd = DVec3::new(
                            self.player.yaw.sin() * self.player.pitch.cos(),
                            -self.player.pitch.sin(),
                            self.player.yaw.cos() * self.player.pitch.cos(),
                        );
                        (feet + DVec3::Y * f64::from(crate::bench::EYE_HEIGHT_M), fwd)
                    });
                    let can_house = self.player.mode == Mode::OnFoot
                        && !self.car_access.is_active()
                        && !fly_on
                        && !photo_on
                        && !self.clipper_kiosk_open;
                    if can_house {
                        if clicked {
                            if let Some((tgt, _)) = hi.hovered_target(ray_eye, ray_fwd, feet, true) {
                                hi.trigger(tgt, &mut self.player, self.kit_doors.as_mut(), &mut self.cw);
                            }
                        } else if interact {
                            if let Some((tgt, _)) = hi.hovered_target(ray_eye, ray_fwd, feet, false) {
                                if hi.trigger(tgt, &mut self.player, self.kit_doors.as_mut(), &mut self.cw) {
                                    interact = false;
                                }
                            }
                        }
                    }
                    let move_req = frame.move_x.abs() > 0.1
                        || frame.move_y.abs() > 0.1
                        || frame.tapped(eo_player::input::Action::Jump);
                    hi.step(dt, &mut self.player, move_req, self.kit_doors.as_ref(), &mut self.cw);
                    if let Some(doors) = &mut self.kit_doors {
                        doors.set_exit_moves(hi.exit_moves());
                    }
                }
                if let Some(doors) = &mut self.supermarket_doors {
                    // (`--supermarket`) the sliding doors open for the player and the walkers within 6 m of them
                    let feet = self.player.position(&self.cw);
                    let walkers = self.gfx.as_ref().map(|g| g.agents.nearby_npc_positions(doors.world_center(), 6.0)).unwrap_or_default();
                    if doors.advance(dt, Some(feet), &walkers, &mut self.cw)
                        && let Some(g) = &mut self.gfx
                    {
                        if doors.just_started_moving() {
                            g.audio.market_doors(doors.world_center()); // (`--audio-cues`) their motor and rail; nothing without it
                        }
                        doors.upload(&g.renderer, &g.ctx.queue);
                    }
                }
                if let Some(subway) = &mut self.subway_life {
                    let feet = self.player.position(&self.cw);
                    let lift_active = self.player.lift_hud(&self.cw).is_some()
                        || self.player.lift_prompt(&self.cw).is_some()
                        || self.player.lift_choice(&self.cw).is_some();
                    let can_interact = self.player.mode == Mode::OnFoot
                        && !self.car_access.is_active()
                        && !fly_on
                        && !lift_active
                        && !self.clipper_kiosk_open
                        && subway.bench_sit_phase() == crate::subway_life::BenchSitPhase::Standing;
                    subway.set_walkers(self.gfx.as_ref().and_then(|g| g.agents.daily_walkers()));
                    let step = subway.step(dt, feet, can_interact, interact && can_interact, &mut self.cw);
                    if step.consumed_interact {
                        interact = false;
                    }
                    if step.open_clipper_kiosk {
                        open_kiosk_now = true;
                    }
                    if step.faregate_tapped {
                        faregate_tapped = true;
                    }
                    if !step.door_writes.is_empty()
                        && let Some(g) = &mut self.gfx
                    {
                        for (at, verts) in step.door_writes {
                            g.renderer.write_vertices(&g.ctx.queue, at, &verts);
                        }
                    }
                    // Smooth contextual Hold-W / Hold-S platform bench sitting.
                    let bench_eligible = !self.clipper_kiosk_open
                        && !fly_on
                        && self.player.mode == Mode::OnFoot
                        && !self.car_access.is_active()
                        && self.player.lift.is_none()
                        && !self.player.in_lift_cab(&self.cw)
                        && !self.player.is_swimming(&self.cw);
                    bench_step = subway.step_bench_sit(
                        dt,
                        crate::subway_life::BenchSitInput {
                            feet,
                            look_yaw: self.player.yaw,
                            facing_yaw: self.player.facing_yaw,
                            move_y: frame.move_y,
                            w_just_pressed: frame.tapped(eo_player::input::Action::WalkForward),
                            jump_pressed: frame.tapped(eo_player::input::Action::Jump),
                            eligible: bench_eligible,
                        },
                    );
                    if let Some(g) = &mut self.gfx {
                        g.visual.set_bench_sit(bench_step.visual_pose, bench_step.camera_drop_m);
                    }
                }
                if open_kiosk_now {
                    self.open_clipper_kiosk();
                }
                if bench_step.look_yaw_override.is_none() {
                    // (the driver's view turns as a head does; the chase view all round)
                    let in_cabin = matches!(self.player.mode, Mode::Driving(_)) && (self.first_person || self.workshop_cockpit);
                    self.player.drive_cam.yaw_limit = if in_cabin { eo_player::camera::drive::HEAD_YAW_MAX } else { std::f64::consts::PI };
                    self.player.look(frame.look_yaw, frame.look_pitch);
                }
                if let Some(ly) = bench_step.look_yaw_override {
                    self.player.yaw = ly;
                }
                if let Some(fy) = bench_step.facing_yaw_override {
                    self.player.facing_yaw = fy;
                }
                if let Some(p) = bench_step.feet_override {
                    self.player.character.teleport_feet(p);
                    self.player.ground_speed = 0.0;
                }
                // the interact tap (a quick one between redraws too) also rides a landmark lift from its stop
                // (photo mode takes no input: no ride starts in it, and one under way waits).
                let mut input = StepInput { interact, lift_floor, ..StepInput::from_frame(&frame) };
                // (`--enterable-houses`) the player stands while a front door swings in or while seated
                if self.kit_doors.as_ref().is_some_and(|d| d.swinging())
                    || self.house_interact.as_ref().is_some_and(|h| h.is_seated())
                {
                    (input.move_x, input.move_y, input.sprint, input.jump) = (0.0, 0.0, false, false);
                }
                if fly_on && matches!(self.player.mode, Mode::Driving(_)) {
                    // (fly mode) the car left behind holds on its brakes.
                    input.brake = 1.0;
                    input.handbrake = true;
                }
                // F (VehicleToggle) accepts a quick tap between redraws.

                if self.player.is_swimming(&self.cw) {
                    input.jump |= frame.held(eo_player::input::Action::Jump);
                }
                input.vehicle_toggle |= std::mem::take(&mut self.vehicle_toggle_requested);
                if self.gfx.as_ref().map_or(self.args.look.sky.weather_fx, |g| g.renderer.look.sky.options().weather_fx) {
                    // the weather at the world clock's whole second, as eo-net and eo-server step it
                    let wx = self.gfx.as_ref().map(|g| g.renderer.look.sky.weather_tick())
                        .unwrap_or_else(|| eo_render::sky::weather_of(&self.args.look.sky, self.args.look.sky.world_time_s.floor()));
                    self.player.set_weather(eo_net::weather::physical_conditions(&wx));
                } else {
                    self.player.set_weather(Default::default());
                }
                // the moored boats near the player: bodies on the drawn sea (eo-player `harbour`), its clock the water's.
                if let Some(g) = self.gfx.as_ref() {
                    if let (Some(fleet), Some(sea)) = (self.world.fleet.clone(), g.props.boat_sea()) {
                        let clock = g.renderer.water_clock();
                        match self.cw.harbour.as_mut() {
                            None => self.cw.set_harbour(fleet, sea, clock),
                            Some(h) => {
                                if !Arc::ptr_eq(&h.sea, &sea) {
                                    h.sea = sea;
                                }
                                if (h.time - clock).abs() > 0.1 {
                                    h.time = clock;
                                }
                            }
                        }
                    }
                }
                let feet = self.player.position(&self.cw);
                self.cw.stream_harbour(feet);
                if let Some(index) = self.start_boat
                    && let Some(pose) = self.cw.harbour.as_ref().and_then(|h| h.boat(&self.cw.physics, index))
                {
                    self.start_boat = None;
                    let local_helm = self.cw.harbour.as_ref().and_then(|h| h.interior(index)).and_then(|deck| deck.helm)
                        .unwrap_or(DVec3::Y * pose.hull.freeboard());
                    self.player.character.teleport_feet(pose.position + pose.rotation * local_helm);
                    if self.player.try_board_boat_id(&mut self.cw, index) {
                        input.vehicle_toggle = false;
                    } else {
                        eprintln!("boat: could not take the helm at the starting berth");
                        self.location_notice = Some((Instant::now(), "F: board the boat - ".to_owned()));
                    }
                }
                // (`--swim-*`) the swimmer's sea and clock, the surf, the tide
                if let Some(g) = self.gfx.as_ref() {
                    self.swim_feed.attach_rocks(&g.renderer, &self.world);
                    self.swim_feed.feed(&mut self.player, &g.renderer, g.props.boat_sea());
                }
                // (`--walk-in-vehicles`) a standing bus's door, or a rider's ask, takes F first
                self.player.walk_in.on = self.args.walk_in_vehicles && self.args.sf_city_bus;
                if input.vehicle_toggle && !bench_step.controls_locked && !self.clipper_kiosk_open && !self.car_access.is_active()
                    && self.player.walk_in_toggle(&self.cw)
                {
                    input.vehicle_toggle = false;
                }
                if let Some(g) = &mut self.gfx {
                    g.agents.fit_player_vehicles(&mut g.visual, &mut self.player, &mut self.cw);
                    g.agents.sync_local_bodies(&mut self.traffic_bodies, &mut self.people_bodies, &self.player, &mut self.cw, self.contact_physics, self.pedestrian_physics, self.dog_physics, Some(&g.props));
                    // (`--npc-stories`) Occupied traffic-car carjack hook on `F` when no player car/bike/boat is nearby.
                    if self.args.npc.stories
                        // (`--car-pull-out`) the real takeover has F then
                        && !eo_agents::npc_live_motion::pull_out::enabled()
                        && self.player.lift.is_none()
                        && !bench_step.controls_locked && !self.clipper_kiosk_open
                        && input.vehicle_toggle
                    {
                        let player_vehicle_nearby = self.player.nearby_bicycle(&self.cw).is_some()
                            || self.player.nearby_vehicle(&self.cw).is_some()
                            || self.player.aboard_boat(&self.cw).is_some()
                            || self.player.nearby_boat(&self.cw).is_some();
                        let feet_v = self.player.position(&self.cw).as_vec3();
                        let occupied = g
                            .agents
                            .nearest_occupied_traffic_car_within(feet_v, NPC_CARJACK_RANGE_M)
                            .map(|(id, _, dist)| (id, dist));
                        if let Some(car_id) = resolve_occupied_carjack_target(
                            self.args.npc.stories,
                            self.player.mode == Mode::OnFoot,
                            photo_on,
                            fly_on,
                            self.car_access.is_active(),
                            player_vehicle_nearby,
                            occupied,
                        ) && g.agents.attempt_carjack_by_id(car_id, feet_v, self.player.yaw, false)
                        {
                            let now_s = self.process_start.elapsed().as_secs_f64();
                            self.npc_live.show_toast("Carjack attempt", now_s);
                            input.vehicle_toggle = false;
                        }
                    }
                    let near = self.player.position(&self.cw);
                    g.agents.sync_moving_solids(&mut self.moving_solids, &mut self.cw, near, dt);
                    if eo_player::train_cab::on() {
                        let (time, cars) = g.agents.train_cars(near);
                        self.player.set_train_cars(cars);
                        self.train_time = Some(time);
                        g.agents.give_way_at = self.player.aboard.as_ref().map(|a| a.feet().as_vec3());
                    }
                    // Keep normal vehicle, bicycle and boat interaction ahead of a new handoff.
                    if self.car_theft
                        && self.player.lift.is_none()
                        && !bench_step.controls_locked && !self.clipper_kiosk_open
                        && !self.car_access.is_active()
                        && input.vehicle_toggle
                        && self.player.mode == Mode::OnFoot
                        && self.player.nearby_bicycle(&self.cw).is_none()
                        // (the nearest door in front is the one `F` means, and what the prompt says goes first)
                        && eo_agents::occupants::openings::live().prompt.is_none()
                        && g.agents.door_beats_own(&self.player, &self.cw)
                        && self.player.aboard_boat(&self.cw).is_none()
                        && self.player.nearby_boat(&self.cw).is_none()
                        && g.agents.try_steal_nearby_vehicle(&mut self.player, &mut self.cw, &mut g.visual,
                            &mut self.traffic_bodies, &mut g.props, self.args.vehicle_entry.then_some(&mut self.car_access))
                    {
                        input.vehicle_toggle = false;
                    }
                }
                if let Some(g) = &mut self.gfx {
                    if g.visual.emote != eo_net::presence::Emote::None
                        && (input.move_x.abs() > 0.05
                            || input.move_y.abs() > 0.05
                            || input.jump
                            || input.crouch
                            || input.vehicle_toggle
                            || self.car_access.is_active()
                            || self.player.mode != Mode::OnFoot)
                    {
                        g.visual.clear_emote();
                    }
                }
                // (`--vehicle-check`) a car that fails its profile's check is not entered
                if input.vehicle_toggle && self.player.mode == Mode::OnFoot
                    && let Some(g) = &self.gfx && let Some(lib) = g.agents.lib.as_deref()
                    && let Some(i) = self.player.nearby_vehicle(&self.cw)
                    && !eo_agents::vehicle_rig::may_enter(lib, g.visual.vehicle_body(i, &self.player.vehicles[i]))
                {
                    input.vehicle_toggle = false;
                    self.location_notice = Some((Instant::now(), "That car is not ready to drive".into()));
                }
                self.player.step_blend = crate::agents::PLAYER_INTERP.load(std::sync::atomic::Ordering::Relaxed); // (`--no-player-interp`)
                // (`--enterable-houses`) a start or a saved place on a house's floor waits for it
                let feet = self.player.position(&self.cw);
                let raised = self.player.mode == Mode::OnFoot && feet.y > self.cw.ground.ground_y(feet.x, feet.z) + 0.6;
                let held = self.kit_doors.as_mut().is_some_and(|d| d.holds_start(dt, raised));
                if !held && self.start_boat.is_none() && !bench_step.controls_locked && !self.clipper_kiosk_open {
                    #[cfg(unix)]
                    let before_advance = self.player.ticks;
                    // (one call with the whole frame, unless `--crash-sound` reads the contacts)
                    self.impacts.advance(&mut self.player, &mut self.cw, input, dt, |player, cw, input, dt| {
                        if self.args.vehicle_entry && let Some(g) = &self.gfx {
                            self.car_access.advance_all(player, cw, g.agents.lib.as_deref(), &g.visual, input, dt);
                        } else {
                            player.advance(cw, &input, dt);
                        }
                    });
                    if let Some(g) = &mut self.gfx {
                        g.audio.note_impacts(&self.impacts);
                        g.audio.note_breaks(&self.cw.breakaway.take_events());
                    }
                    // Each completed player fixed step calls world.step_physics before
                    // incrementing ticks. Freeze only this frame's advance interval.
                    #[cfg(unix)]
                    { starter_solve = Some((before_advance, self.player.ticks)); }
                }
            }
            if let Some(g) = &mut self.gfx {
                g.agents.publish_physical_poses(&self.cw, self.player.step_alpha());
                g.agents.walk_doors = self.player.walk_doors();
                g.agents.publish_cyclists(&self.moving_solids, &self.cw);
                if self.cw.damage.measuring() {
                    g.agents.publish_damage(&self.cw.damage.book); // (`--car-damage`) the record beside the cars
                }
                if self.npc_interact {
                    let p = self.player.position(&self.cw);
                    g.agents.drain_player_bumps(&mut self.cw, p); // (`--npc-interact`) the walkers bumped, to the residents
                }
                // (`--npc-stories`) Automatic sprint-bump physical shove when running into pedestrians on foot.
                if self.args.npc.stories
                    && !frozen
                    && !fly_on
                    && !photo_on
                    && !self.clipper_kiosk_open
                    && self.player.mode == Mode::OnFoot
                    && !self.car_access.is_active()
                    && !self.player.is_swimming(&self.cw)
                {
                    let now_s = self.process_start.elapsed().as_secs_f64();
                    let feet_v = self.player.position(&self.cw).as_vec3();
                    let nearest = g.agents.nearest_npc_within(feet_v, NPC_SPRINT_BUMP_RANGE_M);
                    if let Some(npc_id) = self.npc_live.check_sprint_bump(
                        true,
                        true,
                        self.player.ground_speed,
                        nearest,
                        now_s,
                    ) && g.agents.shove_npc_by_id(npc_id, feet_v, self.player.yaw)
                    {
                        self.npc_live.show_toast("Shoved pedestrian", now_s);
                    }
                }
            }
            if self.starter_parking.as_ref().is_some_and(|owner| !owner.remains(&self.player, &self.cw)) {
                self.starter_parking = None;
            }
            let pos = self.player.position(&self.cw);
            self.cw.pump(pos);
            let kit_room = self.kit_room_eye && self.kit_doors.as_ref().is_some_and(|d| d.room_at(self.player.character.feet()));
            let boarding = self.car_access.boarding.as_ref().and_then(|entry| entry.frame(&self.player, &self.cw));
            let subway_ceil_y = self.subway_life.as_ref().and_then(|s| s.ceiling_y_at(pos));
            let mut view = player_view_ext(
                &mut self.player,
                &self.cw,
                &self.world,
                self.interior_eye && boarding.is_none(),
                self.first_person && boarding.is_none(),
                subway_ceil_y,
                kit_room,
                wdt,
                aspect,
            );
            if self.args.vehicle_occupants && matches!(self.player.mode, Mode::Boating(_)) { view.body_visible = true; }
            if let Some(frame) = boarding.as_ref() {
                // Follow the moving body during the approach, keeping the player's camera angle.
                if self.player.mode == Mode::OnFoot {
                    let target = frame.position + DVec3::Y * 1.05;
                    let offset = view.eye - (self.player.character.feet() + DVec3::Y * 1.05);
                    let distance = offset.length();
                    let direction = offset.normalize_or(DVec3::NEG_Z);
                    let chosen = self.cw.sphere_cast(target, direction, distance, 0.10, eo_player::character::Character::filter(), None)
                        .map_or(distance, |(hit, _)| (hit - 0.12).max(0.18));
                    view.eye = target + direction * chosen;
                    view.forward = (target - view.eye).normalize_or(view.forward);
                }
                view.body_visible = true;
            }
            detail!("timer_poll_and_frame_begin");
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            self.player_ms_max = self.player_ms_max.max(ms);
            self.player_ms_sum += ms;
            let Some(g) = self.gfx.as_mut() else { return };
            let mut fg = g.perf.frame_begin(&g.ctx.device);
            if let Some(gpu_ms) = g.perf.take_last_gpu_ms() {
                g.renderer.observe_drs_gpu_ms(gpu_ms);
            }
            detail!("camera_view_and_display");
            if !photo_on && !fly_on && self.player.mode == Mode::OnFoot && self.player.lift.is_none() && !self.player.in_lift_cab(&self.cw) {
                let house_drop = self.house_interact.as_ref().map_or(0.0, |h| h.camera_drop_m());
                if house_drop > 1e-4 {
                    view.eye.y = (view.eye.y - house_drop).max(pos.y + 0.55);
                } else if bench_step.camera_drop_m > 1e-4 {
                    // Smooth 3rd-person seated framing (subtle torso-level drop) and 1st-person eye-level drop.
                    if view.body_visible {
                        view.eye.y = (view.eye.y - bench_step.camera_drop_m * 0.72).max(pos.y + 0.65);
                    } else {
                        view.eye.y = (view.eye.y - bench_step.camera_drop_m).max(pos.y + 0.55);
                        view.eye += bench_step.eye_seat_offset;
                    }
                    if let Some(ceil) = subway_ceil_y {
                        view.eye.y = view.eye.y.min(ceil - eo_player::camera::on_foot::CEILING_CLEARANCE_M);
                    }
                } else if !self.cw.is_underground(pos.x, pos.z, pos.y) {
                    apply_lounge_camera(&mut view, &self.cw, g.visual.camera_drop_m());
                } else if g.visual.camera_drop_m() > 1e-4 {
                    view.eye.y = (view.eye.y - g.visual.camera_drop_m()).max(pos.y + 0.38);
                }
            }
            let cockpit = self.workshop_cockpit && boarding.is_none()
                && workshop_view(&mut view, &self.player, &self.cw, g.agents.lib.as_deref());
            let mut cam = to_camera(&view, aspect as f32, self.args.far);
            if cockpit { cam.near = 0.035; }
            // (F5 in a car) the driver's view of every body, unless the workshop coupe's own holds
            let body = match self.player.mode { Mode::Driving(i) => g.visual.override_body(i), _ => boarding.and_then(|_| self.player.nearby_vehicle(&self.cw)).and_then(|i| g.visual.override_body(i)) };
            // (with `--car-eye-flow` the view goes through the door: drive_eye.rs takes the boarding frame)
            let seat_near = (self.first_person && !cockpit && !fly_on && !photo_on)
                .then(|| self.drive_eye.view(&mut view, &self.player, &self.cw, g.agents.lib.as_deref(), body, boarding.as_ref(), dt)).flatten();
            if let Some(near) = seat_near {
                cam = to_camera(&view, aspect as f32, self.args.far);
                cam.near = near;
            }
            // (`--car-eye-flow`) the chase and walk views keep out of cars and show the door
            let chasing = seat_near.is_none() && !cockpit && !fly_on && !photo_on;
            if chasing && self.drive_eye.chase(&mut view, &self.player, &self.cw, boarding.as_ref(), dt) {
                cam = to_camera(&view, aspect as f32, self.args.far);
            }
            // how much of the player's body that lens draws: it fades as the lens comes to it
            let body_share = if chasing { self.drive_eye.player_share() } else { 1.0 };
            crate::ocean_habitat::swim_lens(&mut cam, self.player.swim_options.waves && self.player.is_swimming(&self.cw));
            if self.player.aboard_boat(&self.cw).is_some()
                || self.player.lift.is_some()
                || self.player.in_lift_cab(&self.cw)
                || self.cw.is_underground(pos.x, pos.z, pos.y)
                || self.world.supermarket.as_ref().is_some_and(|sm| sm.contains_feet(pos))
                || self.kit_doors.as_ref().is_some_and(|d| d.room_at(pos))
            {
                cam.near = seat_near.unwrap_or(eo_render::camera::INDOOR_NEAR_M);
            }
            if let (Some(ph), true) = (self.photo.as_mut(), photo_on) {
                let mouse = [std::mem::take(&mut self.raw.mouse_dx), std::mem::take(&mut self.raw.mouse_dy)];
                ph.step(&crate::photo::Feed { held: &self.raw.held, mouse, dt, aspect, anchor: crate::photo::anchor_of(pos), cw: Some(&self.cw) });
                if let Some(h) = ph.hour_to_set() {
                    g.renderer.look.set_time_of_day(h); // local only
                }
                g.renderer.photo_mode.set(Some(ph.params()));
                cam = ph.camera(aspect, self.args.far);
                view.body_visible = true; // the player is in the picture
            }
            let mut remote_visible = false;
            if let Some(fl) = self.fly.as_mut().filter(|fl| fl.on) {
                let mouse = [std::mem::take(&mut self.raw.mouse_dx), std::mem::take(&mut self.raw.mouse_dy)];
                if !self.paused {
                    let before = fl.eye;
                    let held = &self.raw.held;
                    #[cfg(unix)]
                    let walk = planet_walk.then(|| std::collections::HashSet::from(["KeyW".to_owned()]));
                    #[cfg(unix)]
                    let held = walk.as_ref().unwrap_or(held);
                    #[cfg(unix)]
                    let relative_look = planet_look.map(|look| look.delta(dt));
                    #[cfg(not(unix))]
                    let relative_look = None;
                    if let Some(delta) = relative_look {
                        fl.step_with_look(held, delta, dt);
                    } else {
                        fl.step(held, mouse, dt, &self.map.settings);
                    }
                    if let Some(p) = &mut self.planet {
                        p.navigate(fl, held, self.player.ticks.saturating_sub(tick_before));
                    }
                    if let Some(p) = &mut self.planet
                        && let Err(err) = p.advance(before, fl, &self.world.elevation) {
                        eprintln!("planet flight stopped, returning to SF: {err:#}");
                        if g.renderer.planet_scene().is_none() {
                            g.renderer.cc0.retire_virtual_interest();
                        }
                        fl.leave();
                        self.planet = None;
                    }
                }
                // Keep SF streamers and the local audio listener in their own
                // coordinates. Install a remote camera only at submission.
                let remote = self.planet.as_ref().and_then(|p| p.view(fl, aspect as f32));
                remote_visible = fl.on && remote.is_some();
                if g.models.cc0.is_none() {
                    g.models.ground_priority = remote
                        .filter(|(_, _, space)| fl.on && !*space)
                        .and_then(|(_, scene, _)| scene.direct_ground_layers());
                }
                if fl.on && !remote_visible {
                    cam = fl.camera(aspect as f32, self.args.far);
                }
                view.body_visible = true; // the player is left standing in the world
            }
            // pump can advance the simulation after this point. The vehicle
            // instance and the camera must use exactly the same sample.
            g.agents.rail_view_time = self.train_time.take();
            if self.ride.active && !remote_visible {
                let mouse = [std::mem::take(&mut self.raw.mouse_dx), std::mem::take(&mut self.raw.mouse_dy)];
                let time = g.agents.sim_time;
                if let Some(pose) = g.agents.trains.as_ref().and_then(|rail| self.ride.pose(rail, time)) {
                    g.agents.rail_view_time = Some(time);
                    cam = self.ride.camera(pose, mouse, &self.map.settings, aspect as f32, self.args.far);
                    view.body_visible = true;
                } else if g.agents.ready() || g.agents.startup_failed() {
                    self.ride.active = false;
                    self.location_notice = Some((Instant::now(), "Train service unavailable".into()));
                }
            }
            crate::ocean_habitat::dive_lens(&self.world, &mut cam);
            g.display.update(&g.ctx, &g.surface, &mut g.renderer, g.ui.as_mut());
            detail!(if g.offscreen.is_none() { "surface_acquire" } else { "offscreen_target_select" });
            let t_acq = Instant::now();
            let acquired = g.offscreen.is_none().then(|| g.pacer.around(&g.ctx.device, &g.ctx.queue, || g.surface.get_current_texture()).0);
            g.perf.note_present_wait(&mut fg, t_acq.elapsed().as_secs_f64() * 1e3);
            detail!("frame_inputs_and_streaming");
            let surf = match acquired {
                Some(wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t)) => Some(t),
                None => None,
                // (the shared engine goes on behind other windows: sessions watch, record and test in it)
                Some(wgpu::CurrentSurfaceTexture::Occluded | wgpu::CurrentSurfaceTexture::Timeout) if g.ab.is_some() => {
                    if g.covered.as_ref().is_none_or(|t| (t.width(), t.height(), t.format()) != (g.config.width, g.config.height, g.config.format)) {
                        g.covered = Some(off_screen(&g.ctx, &g.config));
                    }
                    None
                }
                _ => {
                    self.counters.unpresented_frames += 1; // (a covered window: wgpu Occluded)
                    #[cfg(unix)]
                    if let Some(s) = &mut self.live { s.recording_interrupted(); }
                    g.surface.configure(&g.ctx.device, &g.config);
                    if g.run_ab(&self.world, &self.args, &cam, false, &self.cw) { self.last = Instant::now(); } // (a covered window still serves A/B jobs)
                    return;
                }
            };
            let frame_texture = g.offscreen.as_ref().or_else(|| surf.as_ref().map(|s| &s.texture)).or(g.covered.as_ref()).unwrap();
            self.counters.presented_frames += 1;
            #[cfg(unix)]
            if let Some(live) = &mut self.live {
                // A loaded library alone cannot draw. Avoid advertising assets
                // if their GPU pipelines failed to attach.
                let available = g.renderer.agents.get().and(g.agents.lib.as_deref());
                let temporary_view = fly_on || self.ride.active || self.car_access.boarding.is_some();
                live.begin(&mut g.renderer, &mut cam, &self.cw, &self.player, &mut g.audio, available,
                    photo_on || self.paused, self.first_person, temporary_view,
                    city_controls_idle(&self.raw) && !self.car_access.is_active()
                        && !self.clipper_kiosk_open && !g.visual.paint.active(),
                    self.planet.as_ref().zip(self.fly.as_ref()));
                live.transfer(&mut self.player, &mut self.cw, &mut g.visual, &mut self.first_person);
                live.upload(&g.renderer, &g.ctx.queue);
                live.import_cars(&g.ctx, &mut g.renderer, &mut g.agents);
                live.sync_plants(&mut g.props, &self.cw);
            }
            #[cfg(unix)]
            let editor_panel = self.live.as_ref().and_then(live::Session::panel);
            #[cfg(not(unix))]
            let editor_panel: Option<eo_ui::photo::PhotoPanel> = None;
            let tv = frame_texture.create_view(&Default::default());
            // Publish the scene before models.pump can consume old VT reads.
            // The local streamers still use the SF pose until renderer.update.
            let remote = self.fly.as_ref().filter(|fl| fl.on)
                .and_then(|fl| self.planet.as_ref()?.view(fl, aspect as f32));
            let (remote_camera, replaced) = if let Some((eye, scene, space)) = remote {
                (Some(eye), g.renderer.set_planet(&g.ctx, Some(scene), space))
            } else {
                (None, g.renderer.set_planet(&g.ctx, None, false))
            };
            // Consume both view changes even when the replacement already
            // invalidated this generation. Multiple inputs can share a frame.
            let rail_cut = self.ride.camera_cut(g.agents.rail_view_time.map(|_| cam.eye));
            let jump = self.planet.as_mut().is_some_and(|p| p.take_camera_cut());
            // between the chase view and the driver's the lens jumps metres: no history holds
            // (`--near-shadows`) the player's own body or car near the lens gets the first cascade
            eo_look::shadow::set_subject(match self.player.mode {
                _ if photo_on || fly_on || cockpit || self.first_person => eo_look::shadow::Subject::None,
                Mode::OnFoot if view.body_visible => eo_look::shadow::Subject::Walker,
                Mode::Driving(_) => eo_look::shadow::Subject::Car,
                _ => eo_look::shadow::Subject::None,
            });
            if self.drive_eye.cut(seat_near.is_some()) {
                g.renderer.invalidate_planet_history();
            }
            if !replaced && (jump || rail_cut) {
                if remote_camera.is_some() {
                    g.renderer.invalidate_planet_history();
                } else {
                    g.renderer.cc0.retire_virtual_interest();
                }
            }
            g.models.set_camera(cam.eye);
            let feet = self.player.position(&self.cw);
            let on_foot = self.player.mode == Mode::OnFoot;
            crate::house_items::before_pump(g.models.items.as_mut(), self.house_interact.as_ref(), feet, cam.forward(), on_foot);
            g.models.set_open_doors(self.house_interact.as_ref(), self.kit_doors.as_ref());
            if let Err(e) = g.models.pump(&g.ctx, &g.renderer, &self.world, &cam) {
                eprintln!("model streaming: {e:#}");
            }
            crate::house_items::after_pump(g.models.items.as_mut(), self.house_interact.as_mut());
            self.last_cam_ray = Some((cam.eye.as_dvec3(), cam.forward().as_dvec3()));
            if let Some(hi) = &mut self.house_interact {
                g.visual.house_action = hi.player_action_pose();
                hi.upload(&g.renderer, &g.ctx.queue, g.models.stucco_house_light_base, g.models.shop_lights_generation);
            }
            g.visual.stair_treads = self.kit_doors.as_ref().and_then(|d| d.stair_tread_frame(self.player.drawn_feet(), self.player.facing_yaw));
            if let Some(h) = self.cw.harbour.as_ref() {
                g.props.set_boat_physics(h.poses(&self.cw.physics), |i| h.is_unmoored(i));
            }
            detail!("props_pump");
            eo_render::hitch::timed(eo_render::hitch::Phase::PropsPump, || {
                g.props.pump(&g.ctx, &g.renderer, &mut g.models.uploads, cam.eye, Some(g.agents.sim_time), wdt);
                g.props.follow_breakaway(&g.ctx, &g.renderer, &g.models.uploads, &self.cw.breakaway, self.player.step_alpha());
            });
            crate::tyre_fx::frame(&g.ctx, &g.renderer, &self.player, &self.cw, self.player.weather.wetness, wdt as f32);
            crate::car_strike::frame(&self.player, &mut self.cw);
            detail!("agents_prepare");
            g.props.set_occupied_stalls(g.agents.occupied_stalls()); // (`--npc-life`; empty without it)
            // no parked car stands where one of the player's cars was put
            self.cars_placed = self.cars_placed.min(self.player.vehicles.len());
            for car in &self.player.vehicles[self.cars_placed..] {
                let p = car.datum(&self.cw);
                g.props.stand_down(p.x, p.z, car.yaw(&self.cw), car.spec.length, car.spec.width);
            }
            self.cars_placed = self.player.vehicles.len();
            g.agents.parked = eo_render::hitch::timed(eo_render::hitch::Phase::ParkedAgents, || {
                g.props.parked_agents(g.agents.lib.as_deref(), cam.eye).to_vec()
            });
            g.agents.set_player_entry(&mut g.visual, &self.player, &self.cw, view.body_visible, wdt, boarding.as_ref()); // agents
            g.agents.fade_player(body_share);
            if let Some(gpu) = g.renderer.agents.get() {
                g.visual.paint.flush(gpu, &g.ctx.queue);
            }
            #[cfg(unix)]
            if let Some(live) = &self.live {
                let placed = g.agents.extras.len();
                live.append(&mut g.agents.extras, g.agents.sim_time);
                g.agents.see_placed_cars(placed);
            }
            g.agents.set_traffic_obstacle(&self.player, &self.cw);
            // (`--car-wreck-cleanup`) a wreck far off and out of sight goes
            g.agents.clear_far_wrecks(cam.eye.as_dvec3(), cam.forward().as_dvec3(), self.first_person && matches!(self.player.mode, Mode::Driving(_)));
            // The simulation follows the framed position. A live transfer can
            // already have moved the player's contact with the water.
            let mut input = water::WaterInput {
                state: self.water_state,
                player_xz: [pos.x, pos.z],
                eye: cam.eye.to_array(),
                forward: cam.forward().to_array(),
                detached: fly_on,
                enabled: self.args.look.liquid_physics,
                dt: wdt,
                ..Default::default()
            };
            if input.enabled && !fly_on {
                input.position = self.player.position(&self.cw).to_array();
                input.yaw = self.player.yaw;
                input.mode = match self.player.mode {
                    Mode::OnFoot if self.player.swim_options.motion && self.player.is_swimming(&self.cw) => {
                        input.facing = self.player.facing_yaw;
                        input.phase = self.player.swim.phase;
                        input.effort = self.player.swim.effort;
                        input.floating = self.player.swim.floating;
                        input.draft = eo_player::swim::DRAFT_M;
                        water::SWIM
                    }
                    Mode::OnFoot => water::WALK,
                    Mode::Driving(_) => water::DRIVE,
                    Mode::Cycling(_) => water::CYCLE,
                    Mode::Boating(_) => water::BOAT,
                };
            }
            let contacts = resident::water(&input);
            self.water_state = contacts.state;
            let focus = contacts.focus;
            g.agents.driver_eye = Some(cam.eye);
            if g.agents.daily_walkers().is_none() && let Some(subway) = &self.subway_life {
                let focus_xz = [focus[0], focus[1]];
                let extra = match g.agents.lib.as_deref() {
                    Some(lib) => subway.commuter_agents(lib, focus_xz),
                    None => Vec::new(),
                };
                g.agents.set_extra_people(extra);
            }
            detail!("agents_pump");
            #[cfg(unix)]
            let starter_upload_tick = self.player.ticks;
            #[cfg(unix)]
            let driver_frame = {
                let requested = g.agents.arm_vehicle_ground(|| !remote_visible &&
                    self.live.as_ref().is_some_and(|s| s.vehicle_observation_requested()));
                if requested && surf.is_none() && !fly_on && !photo_on
                    && let Mode::Driving(index) = self.player.mode
                    && self.live.as_ref().is_some_and(|s| s.driver_frame_requested())
                {
                    g.agents.arm_player_car_proof(self.counters.presented_frames, index, true);
                    usize::try_from(self.counters.presented_frames).ok()
                } else { None }
            };
            eo_render::hitch::timed(eo_render::hitch::Phase::Agents, || {
                // The scene upload belongs to SF. On return from a regional cut
                // the last submitted view is still in its own tangent frame.
                let agent_view = if remote_visible {
                    crate::agents::AgentView::Parked
                } else {
                    crate::agents::AgentView::City(Some(&cam))
                };
                g.agents.pump_for_scene(&g.ctx, &g.renderer, focus, wdt, agent_view);
            });
            detail!("post_agents_and_water");
            g.agents.fit_player_vehicles(&mut g.visual, &mut self.player, &mut self.cw);
            if let Some(ocean) = g.renderer.ocean_life.get() {
                // (`--fish-flight`) the fish give way to the swimmer's body, not the camera behind it.
                let feet = self.player.position(&self.cw);
                ocean.set_body(self.player.is_swimming(&self.cw).then(|| glam::Vec3::new(feet.x as f32, feet.y as f32 + 0.9, feet.z as f32)));
            }
            // (`--liquid-physics`) Couple player shoes/feet, vehicle tires, or piloted boat hull,
            // plus nearby swimming ducks, moving AI vehicles (wet streets), and moving pedestrians
            // (wet streets / beaches) into the unified 2D liquid solver (zero per-frame heap alloc).
            if self.args.look.liquid_physics {
                self.liquid_impulses.clear();
                for impulse in contacts.impulses.iter().take(contacts.count as usize) {
                    self.liquid_impulses.push(eo_render::liquid::LiquidImpulse {
                        pos_r: impulse.pos_r,
                        vel_s: impulse.vel_s,
                    });
                }
                if let Some(park) = &self.world.park {
                    park.append_waterfowl_impulses(
                        cam.eye,
                        g.agents.sim_time,
                        &mut self.liquid_impulses,
                        eo_render::liquid::MAX_IMPULSES,
                    );
                }
                // (`--skid-marks`, `--tyre-smoke`, `--road-dust`, `--impact-sparks`,
                // `--glass-pieces`) what the eye sees round the driven car.
                if eo_player::car_fx::switches() != 0 {
                    let street = self.world.street.as_ref().map(|s| &s.world);
                    let car = match self.player.mode {
                        Mode::Driving(i) => self.player.vehicles.get(i),
                        _ => None,
                    };
                    self.car_fx.frame(&self.cw, car, &self.impacts, |x, z| street.is_some_and(|s| s.paved_heights(x, z).is_empty()), glam::Vec3::ZERO, wdt);
                    crate::agents::draw_car_fx(&self.car_fx, &g.ctx, &g.renderer, &cam);
                }
                let weather = g.renderer.look.sky.weather();
                let wetness = weather.wetness.max(weather.puddle_fill) as f32;
                let shore = self.world.water.as_deref().map(|w| &w.field);
                g.agents.append_liquid_impulses(
                    cam.eye,
                    wetness,
                    shore,
                    &mut self.liquid_impulses,
                    eo_render::liquid::MAX_IMPULSES,
                );
                g.renderer.set_liquid_impulses(&self.liquid_impulses);
            }
            // a lift's car on a ride, or live interactive station shafts (lifts.rs)
            if let Some(cars) = &self.world.lift_cars
                && let Ok(mut cars) = cars.lock()
            {
                let ride = self.player.lift_ride_car(&self.cw);
                let shafts = self.player.lift_shaft_cars(&self.cw);
                for (at, v) in cars.update_all(ride, &shafts, dt) {
                    g.renderer.write_vertices(&g.ctx.queue, at, &v);
                }
            }
            // (`--ferry-architecture`) Live 4-face Ferry Building clock hands synced to `time_of_day`
            if let Some(clock) = &self.world.ferry_clock
                && let Ok(mut clock) = clock.lock()
                && let Some((at, v)) = clock.update(g.renderer.look.time_of_day())
            {
                g.renderer.write_vertices(&g.ctx.queue, at, &v);
            }
            detail!("camera_update");
            eo_render::hitch::timed(eo_render::hitch::Phase::CameraUpdate, || {
                if let Some(water) = g.renderer.water.get() {
                    water.set_transport(self.cw.water_motion.as_ref().and_then(|m| m.window.as_deref()), cam.eye);
                }
                let following = !photo_on && !fly_on && !self.ride.active && boarding.is_none()
                    && g.agents.lib.is_some() && !self.player.is_swimming(&self.cw);
                self.walking_lens.apply_focus(&g.renderer, &self.player, &view, following);
                if let Some(eye) = remote_camera {
                    cam = eye;
                }
                g.renderer.update(&g.ctx.queue, &cam);
            });
            detail!("encoder_setup");
            // (diagnostic) EO_WGPU_REPORT=1: how many wgpu resources live, which is what a pass costs (reports/cpu-3).
            if self.counters.presented_frames % 600 == 0 && std::env::var_os("EO_WGPU_REPORT").is_some() {
                eprintln!("[wgpu] {:?}", g.ctx.instance.generate_report().map(|r| (r.hub.buffers, r.hub.textures, r.hub.texture_views, r.hub.bind_groups)));
            }
            #[cfg(target_os = "macos")]
            if let Some(p) = &profile { p.capture().begin_encoder(); }
            let mut enc = g.ctx.device.create_command_encoder(&Default::default());
            let (attach, resolve) = match &g.targets.msaa {
                Some(m) => (m, Some(&tv)),
                None => (&tv, None),
            };
            #[cfg(unix)]
            let previews = self.live.as_mut().map(|live|live.outputs(&g.ctx.device, &tv)).unwrap_or_default();
            #[cfg(not(unix))]
            let previews = [];
            #[cfg(unix)]
            let region_requested = surf.is_none() && self.planet.is_some() && self.fly.is_some()
                && self.live.as_ref().is_some_and(|s| s.regional_observation_requested());
            #[cfg(not(unix))]
            let region_requested = false;
            // Same presentation and live revision for the draw and its optional LF record.
            #[cfg(unix)]
            let revision = self.live.as_ref().map(|live| live.camera_revision());
            #[cfg(not(unix))]
            let revision = None;
            let origin = eo_render::cluster_draw::PresentedFrame {
                frame: self.counters.presented_frames,
                revision,
            };
            #[cfg(unix)]
            let driver_atlas = driver_frame.map(|frame|
                eo_render::light_shadow::LiveAtlasCandidate::begin(&g.renderer, frame));
            #[cfg(unix)]
            let gold_ticket = if self.moving_gold.requested() {
                g.renderer.light_samples.get().filter(|s| s.moving_gold_configured()).and_then(|samples| {
                    let eligible = g.offscreen.is_some() && surf.is_none() && !fly_on && !frozen
                        && !self.clipper_kiosk_open && origin.revision.is_some()
                        && remote_camera.is_none() && g.renderer.planet_scene().is_none()
                        && g.renderer.trace_camera_supported()
                        && self.player.mode == Mode::OnFoot && view.body_visible && !self.first_person
                        && boarding.is_none();
                    let native = self.live.as_ref().is_some_and(|live| live.driver_frame_requested() || live.walk_native_frame());
                    let feet = self.player.position(&self.cw);
                    let moved = gold_forward && gold_before.is_some_and(|p| moving_gold::advanced(p, feet));
                    let ticket = self.moving_gold.take(origin.frame, eligible, moved, native);
                    samples.set_moving_gold_capture(ticket.is_some());
                    ticket.map(|t| self.moving_gold.pre_encode(t, origin, &g.renderer, samples.moving_gold_serial()))
                })
            } else { None };
            let field_sample = self.forward_field.arm(
                &g.renderer, origin.frame, !fly_on && !photo_on && !self.paused,
                self.player.mode == Mode::OnFoot && view.body_visible && !self.first_person
                    && boarding.is_none(),
            );
            {
                let ts = g.perf.gpu_ts_begin(&g.renderer, &fg);
                if g.renderer.city_coverage_frame(fg.frame_id) {
                    g.models.report_city_coverage(&self.world, &g.renderer, cam.eye, fg.frame_id);
                }
                detail!("encode");
                eo_render::hitch::timed(eo_render::hitch::Phase::Encode, || {
                    // An explicitly requested command witness needs the selector,
                    // draw and copy in the same encoder, even under --split-finish.
                    if !region_requested { g.renderer.arm_split_finish(); }
                    #[cfg(unix)]
                    let sample_live_grass = self.live.as_ref().is_some_and(|live| live.grass_observation_requested());
                    #[cfg(not(unix))]
                    let sample_live_grass = false;
                    g.renderer.encode_camera(&mut enc, attach, resolve, &g.targets.depth, None, ts,
                        &previews, Some(origin), sample_live_grass);
                });
                detail!("post_encode_ui_audio_capture");
            }
            g.perf.gpu_ts_resolve(&mut enc, &g.renderer);
            if !photo_on && !fly_on && !self.paused {
                g.fade.draw(&mut enc, &tv, self.player.lift_fade()); // a landmark lift ride (photo and fly mode's free cameras are not faded)
            }
            let plain_format = g.config.format.remove_srgb_suffix();
            let use_plain = g.config.view_formats.contains(&plain_format);
            let ui_format = if use_plain { plain_format } else { g.config.format };
            let house_prompt = if !photo_on && !fly_on && self.player.mode == Mode::OnFoot {
                self.house_interact.as_ref().and_then(|hi| hi.hud_prompt(cam.eye.as_dvec3(), cam.forward().as_dvec3(), pos))
            } else {
                None
            };
            let npc_hud = if (self.args.npc.behavior || self.args.npc.stories)
                && !photo_on
                && !fly_on
                && self.player.mode == Mode::OnFoot
                && !self.car_access.is_active()
                && !self.player.is_swimming(&self.cw)
            {
                let pos_v = pos.as_vec3();
                let now_s = self.process_start.elapsed().as_secs_f64();
                let player_vehicle_nearby = self.player.nearby_bicycle(&self.cw).is_some()
                    || self.player.nearby_vehicle(&self.cw).is_some()
                    || self.player.aboard_boat(&self.cw).is_some()
                    || self.player.nearby_boat(&self.cw).is_some();
                let near_occupied_car = self.args.npc.stories
                    && !player_vehicle_nearby
                    && g.agents.nearest_occupied_traffic_car_within(pos_v, NPC_CARJACK_RANGE_M).is_some();
                let near_storefront = self.args.npc.stories
                    && g.agents
                        .nearest_storefront_within(pos_v, NPC_STOREFRONT_RANGE_M, self.world.supermarket.as_deref())
                        .is_some();
                let near_npc = g.agents.nearest_npc_within(pos_v, NPC_HUD_RANGE_M).is_some();
                Some(NpcHudContext {
                    behavior: self.args.npc.behavior,
                    stories: self.args.npc.stories,
                    near_occupied_car,
                    near_storefront,
                    near_npc,
                    toast: self.npc_live.active_toast(now_s),
                })
            } else {
                None
            };
            let hud_prompt = g.visual.paint.prompt().or_else(|| {
                compute_hud_prompt(&self.player, &self.cw, self.subway_life.as_ref(), npc_hud.as_ref(), photo_on, fly_on)
                    .or(house_prompt)
            })
            .or_else(|| {
                if self.context_hud && (photo_on || fly_on || self.car_access.is_active() || self.clipper_kiosk_open) {
                    return None;
                }
                // Doors, trunk and bonnet take F before mounting or getting in.
                let part = eo_agents::occupants::openings::live().prompt;
                let label = part.or_else(|| {
                    let traffic = || g.agents.door_prompt(&self.player, &self.cw);
                    if !self.context_hud {
                        return traffic();
                    }
                    vehicle_prompt(&self.player, &self.cw,
                        || if self.car_theft { traffic() } else { None },
                        |i| g.agents.lib.as_deref().is_none_or(|lib| {
                            eo_agents::vehicle_rig::may_enter(lib, g.visual.vehicle_body(i, &self.player.vehicles[i]))
                        }),
                    )
                })?;
                Some(("F".into(), label.into()))
            });
            let clipper_badge = self.subway_life.as_ref().and_then(|s| s.clipper_badge(pos));
            let mut ui_event = None;
            let mut clipper_events: [Option<eo_ui::Event>; 2] = [None, None];
            let mut kiosk_still_open = self.clipper_kiosk_open;
            let mut ui_cues = if faregate_tapped { eo_ui::cue::CONFIRM } else { 0u32 };
            if self.paused {
                if let Some(ui) = g.ui.as_mut() {
                    let ui_view = if use_plain {
                        frame_texture.create_view(&wgpu::TextureViewDescriptor { format: Some(plain_format), ..Default::default() })
                    } else {
                        frame_texture.create_view(&Default::default())
                    };
                    ui.photo = None;
                    ui.hud_chrome = true;
                    ui.hud.player = [pos.x as f32, pos.z as f32];
                    ui.hud.heading = self.player.yaw as f32;
                    ui.hud.hour = g.renderer.look.time_of_day().rem_euclid(24.0) as f32;
                    ui.hud.prompt = hud_prompt.clone();
                    ui.hud.clipper_badge = clipper_badge.clone();
                    ui.set_time(self.process_start.elapsed().as_secs_f64());
                    crate::devlog::sync_ui(ui, &mut g.devlogs_seq);
                    let input = std::mem::take(&mut self.ui_input);
                    ui.set_scene_preview(ui.pause_tab == eo_ui::PauseTab::Settings);
                    ui_event = ui.prepare(&g.ctx.device, &g.ctx.queue, &mut enc, g.config.width, g.config.height, &input);
                    self.ui_input.mouse = input.mouse;
                    ui.update_backdrop_from_texture(&g.ctx.device, &g.ctx.queue, &mut enc, frame_texture, None);
                    ui.draw(&g.ctx.device, &mut enc, &ui_view, ui_format, None);
                    ui_cues |= ui.take_cues();
                    if ui_event == Some(eo_ui::Event::SettingsChanged) {
                        crate::devlog::sync_from_ui_setting(ui.settings.player.devlogs);
                        eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "settings changed (pause) devlogs={}", ui.settings.player.devlogs);
                        g.audio.set_volume(&ui.settings);
                        self.map.settings = eo_player::input::InputSettings {
                            look_x: ui.settings.input.look_x,
                            look_y: ui.settings.input.look_y,
                            aim_multiplier: ui.settings.input.aim_multiplier,
                            invert_y: ui.settings.input.invert_y,
                        };
                        if self.settings_apply {
                            crate::ui::apply_live_settings(
                                &self.cli_raw,
                                &self.args,
                                &ui.settings,
                                &mut g.renderer,
                                &g.ctx.device,
                                true,
                                &mut self.last_time_pref,
                                &mut self.last_weather_pref,
                            );
                            g.perf.set_drs_active(g.renderer.look.drs_active());
                        }
                    }
                }
            } else if self.clipper_kiosk_open {
                // Interactive BART / Clipper Ticket Kiosk mini-game modal over blurred station backdrop.
                if let Some(ui) = g.ui.as_mut() {
                    let ui_view = if use_plain {
                        frame_texture.create_view(&wgpu::TextureViewDescriptor { format: Some(plain_format), ..Default::default() })
                    } else {
                        frame_texture.create_view(&Default::default())
                    };
                    ui.photo = None;
                    ui.hud.clipper_badge = clipper_badge.clone();
                    ui.set_time(self.process_start.elapsed().as_secs_f64());
                    let mut input = std::mem::take(&mut self.ui_input);
                    input.held = self.ui_mouse_down;
                    if self.raw.held.contains("Space")
                        || self.raw.held.contains("Enter")
                        || self.raw.held.contains("NumpadEnter")
                    {
                        input.keys |= eo_ui::key::HOLD_CONFIRM;
                    }
                    // Tick before prepare so the radial NFC ring & emerald confirm render freshly each frame!
                    let tick_ev = ui.tick_clipper_kiosk(dt as f32);
                    let prep_ev = ui.prepare(&g.ctx.device, &g.ctx.queue, &mut enc, g.config.width, g.config.height, &input);
                    self.ui_input.mouse = input.mouse;
                    ui.update_backdrop_from_texture(&g.ctx.device, &g.ctx.queue, &mut enc, frame_texture, None);
                    ui.draw(&g.ctx.device, &mut enc, &ui_view, ui_format, None);
                    ui_cues |= ui.take_cues();
                    clipper_events = [tick_ev, prep_ev];
                    kiosk_still_open = ui.is_clipper_kiosk_open();
                }
            } else if photo_on || editor_panel.is_some() {
                // the photo panel over the picture (never in a saved photo).
                let ui = g.ui.get_or_insert_with(|| {
                    let mut u = eo_ui::Ui::new(&g.ctx.device, &g.ctx.queue, Some(&self.world.paths.repo_root), None, None);
                    u.set_screen(eo_ui::Screen::Hud);
                    u
                });
                ui.set_screen(eo_ui::Screen::Hud);
                ui.photo = if photo_on { self.photo.as_ref().map(|ph| ph.panel(aspect)) } else { editor_panel };
                ui.set_time(self.process_start.elapsed().as_secs_f64());
                let ui_view = if use_plain {
                    frame_texture.create_view(&wgpu::TextureViewDescriptor { format: Some(plain_format), ..Default::default() })
                } else {
                    frame_texture.create_view(&Default::default())
                };
                let _ = ui.prepare(&g.ctx.device, &g.ctx.queue, &mut enc, g.config.width, g.config.height, &eo_ui::Input::default());
                ui.update_backdrop_from_texture(&g.ctx.device, &g.ctx.queue, &mut enc, frame_texture, None);
                ui.draw(&g.ctx.device, &mut enc, &ui_view, ui_format, None);
            } else if !fly_on && (self.play_hud || self.context_hud || drive_hud || hud_prompt.is_some() || self.subway_life.is_some()) {
                // (`--play-hud`) on every frame of play, not only with a prompt
                // Live gameplay HUD with unmistakable on-screen contextual prompts (elevator, faregates, TVMs, agent booths, benches)
                // and underground Clipper balance pill.
                self.counters.hud_branch_frames += u64::from(g.ui.is_some()); // with or without the switch
                if let Some(ui) = g.ui.as_mut() {
                    ui.set_screen(eo_ui::Screen::Hud);
                    ui.photo = None;
                    ui.hud_chrome = true;
                    ui.hud.player = [pos.x as f32, pos.z as f32];
                    ui.hud.heading = (std::f64::consts::PI - self.player.yaw) as f32;
                    ui.hud.hour = g.renderer.look.time_of_day().rem_euclid(24.0) as f32;
                    ui.hud.mode = match self.player.mode {
                        Mode::Driving(i) => eo_ui::HudMode::Drive {
                            first_person: self.first_person,
                            speed_kph: (self.player.vehicles[i].forward_speed(&self.cw).abs() * 3.6) as f32,
                        },
                        _ => eo_ui::HudMode::OnFoot,
                    };
                    ui.hud.drive = crate::ui::drive_hud(eo_data::drive_next::on("car-hud"), self.context_hud, &self.player, &self.cw, g.agents.lib.as_deref(),
                        match self.player.mode { Mode::Driving(i) => g.visual.override_body(i), _ => None },
                        g.renderer.look.sky_terms().is_some_and(|t| t.vehicle_lamps > 0.0), boarding.is_some());
                    // (`--car-hud`) the streets on the car's centre screen (the map is read once)
                    if eo_data::drive_next::on("car-hud") {
                        ui.car_nav_load(&self.world.city);
                    }
                    g.agents.screen_rows = crate::ui::car_screen_rows(eo_data::drive_next::on("car-hud"), Some(&*ui), &self.player, &self.cw, g.agents.lib.as_deref(),
                        match self.player.mode { Mode::Driving(i) => g.visual.override_body(i), _ => None }, g.renderer.look.time_of_day() as f32);
                    ui.hud.prompt = hud_prompt;
                    ui.hud.clipper_badge = clipper_badge;
                    ui.set_time(self.process_start.elapsed().as_secs_f64());
                    if crate::devlog::hud_visible() {
                        crate::devlog::sync_ui(ui, &mut g.devlogs_seq);
                    } else {
                        ui.devlogs.visible = false;
                    }
                    let ui_view = if use_plain {
                        frame_texture.create_view(&wgpu::TextureViewDescriptor { format: Some(plain_format), ..Default::default() })
                    } else {
                        frame_texture.create_view(&Default::default())
                    };
                    let _ = ui.prepare(&g.ctx.device, &g.ctx.queue, &mut enc, g.config.width, g.config.height, &eo_ui::Input::default());
                    // (`--car-hud`) the frame under the instruments' glass; nothing without them
                    ui.update_backdrop_from_texture(&g.ctx.device, &g.ctx.queue, &mut enc, frame_texture, None);
                    ui.draw(&g.ctx.device, &mut enc, &ui_view, ui_format, None);
                }
            } else if crate::devlog::hud_visible() {
                // Live DevLogs HUD drawer over gameplay (no other HUD chrome).
                if let Some(ui) = g.ui.as_mut() {
                    ui.set_screen(eo_ui::Screen::Hud);
                    ui.photo = None;
                    ui.hud_chrome = false;
                    ui.hud.prompt = None;
                    ui.hud.clipper_badge = None;
                    ui.set_time(self.process_start.elapsed().as_secs_f64());
                    crate::devlog::sync_ui(ui, &mut g.devlogs_seq);
                    let ui_view = if use_plain {
                        frame_texture.create_view(&wgpu::TextureViewDescriptor { format: Some(plain_format), ..Default::default() })
                    } else {
                        frame_texture.create_view(&Default::default())
                    };
                    let _ = ui.prepare(&g.ctx.device, &g.ctx.queue, &mut enc, g.config.width, g.config.height, &eo_ui::Input::default());
                    ui.draw(&g.ctx.device, &mut enc, &ui_view, ui_format, None);
                }
            }
            // (fly mode) the city heard from the flying camera, as in the fly-through.
            // (`--car-sound`) a body other than the model's own (a taken van), and the horn on N
            if let Mode::Driving(i) = self.player.mode { g.audio.note_player_car(g.visual.vehicle_body(i, &self.player.vehicles[i])); }
            g.audio.note_horn(matches!(self.player.mode, Mode::Driving(_)) && self.raw.held.contains("KeyN"));
            let mut audio_in = if fly_on {
                crate::audio::FrameIn::camera(&cam, dt, &mut g.agents, &g.renderer, &self.world.elevation)
            } else {
                crate::audio::FrameIn::player(&view, dt, &self.player, &self.cw, &mut g.agents, &g.renderer, &self.world.elevation)
            };
            if self.paused {
                audio_in.menu = eo_audio::city::Menu::Paused;
                audio_in.ui = ui_cues;
            } else if ui_cues != 0 {
                audio_in.ui = ui_cues;
            }
            audio_in.contacts = Some(g.visual.foot_contacts());
            audio_in.radio_audible = !frozen && !self.car_access.is_active() && matches!(self.player.mode, Mode::Driving(_));
            g.audio.frame(audio_in); // audio
            #[cfg(unix)]
            if let Some(live) = &mut self.live { live.capture(&g.ctx.device, &mut enc, frame_texture); }
            #[cfg(unix)]
            let region_readback = self.live.as_ref().filter(|_| region_requested).map(|live| {
                live.capture_region(&g.ctx.device, &mut enc, &g.renderer,
                    self.counters.presented_frames, &cam, [g.config.width, g.config.height],
                    self.planet.as_ref().zip(self.fly.as_ref()).expect("requested planetary controller"))
            });
            detail!("finish");
            let cbs = eo_render::hitch::timed(eo_render::hitch::Phase::Finish, || g.renderer.finish_frame(enc)); // (and the parts' workers)
            detail!("submit");
            #[cfg(target_os = "macos")]
            if let Some(p) = &profile { p.capture().begin_main_submit(); }
            let submitted = eo_render::hitch::timed(eo_render::hitch::Phase::Submit, || {
                eo_render::pace::submit(&g.ctx.queue, cbs) // counted
            });
            detail!("post_submit");
            #[cfg(target_os = "macos")]
            if let Some(p) = &profile { p.capture().end_main_submit(); }
            if std::mem::take(&mut self.grab_frame) {
                // (`--tap-script`) the frame the player sees, HUD and all, as presented
                let dir = self.args.out_dir.clone().unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"));
                let path = dir.join("play-frame.png");
                match crate::ui::save_surface_png(&g.ctx, frame_texture, g.config.format, &path) {
                    Ok(()) => {
                        eprintln!("play frame: {}", path.display());
                        let clock_box = g.ui.as_ref().map_or([0.0; 4], |u| u.hud_readout().clock_box);
                        self.grabbed = Some((path, clock_box));
                    }
                    Err(e) => eprintln!("play frame: not saved: {e:#}"),
                }
            }
            g.perf.record_render_work(&g.renderer, &fg);
            #[cfg(target_os = "macos")]
            let offscreen = surf.is_none();
            if let Some(surface) = surf {
                detail!("present");
                g.window.pre_present_notify();
                g.ctx.queue.present(surface);
            } else {
                // No swapchain to bound queued frames: two at most, as in the window. The
                // frame before this one is done here (one queue: they share the output in
                // order), which also services the map callbacks.
                detail!("offscreen_gpu_wait");
                let before = self.offscreen_sent.replace(submitted);
                if let Some(before) = before && let Err(e) = g.ctx.device.poll(wgpu::PollType::Wait { submission_index: Some(before), timeout: None }) {
                    eprintln!("offscreen GPU submission failed: {e}");
                    el.exit();
                    return;
                }
            }
            detail!("profile_finalize");
            #[cfg(target_os = "macos")]
            if let Some(profile) = profile {
                profile.finish(
                    fg.frame_id, self.counters.presented_frames, &g.renderer, &cam,
                    (g.config.width, g.config.height), offscreen,
                );
            }
            g.perf.frame_end(&g.renderer, cam.eye, fg);
            g.perf.slow_spot(&g.renderer, &cam, || crate::perf_log::SlowContext {
                size: [g.config.width, g.config.height],
                weather: window::weather_label(g.renderer.look.sky.options().weather),
                loading: !(g.models.settled() && g.props.settled()),
                uploads_pending: g.models.uploads.pending(),
            });
            if field_sample {
                forward_feed::record(&mut self.forward_field, &g.ctx, &g.renderer, origin, &cam,
                    [g.config.width, g.config.height]);
            }
            #[cfg(unix)]
            let walk_sample = gold_ticket.and_then(|ticket| {
                let receipt = moving_gold::record(ticket, &g.ctx, &g.renderer, origin, &cam,
                    [g.config.width, g.config.height], gold_before, self.player.position(&self.cw),
                    self.player.ticks, gold_forward);
                if let Some(samples) = g.renderer.light_samples.get() {
                    samples.set_moving_gold_capture(false);
                }
                receipt
            });
            #[cfg(unix)]
            if let Some(s) = self.live.as_mut() && s.walk_busy() {
                let visible = !fly_on && !photo_on && !self.first_person && !self.paused
                    && g.offscreen.is_some() && remote_camera.is_none() && g.renderer.planet_scene().is_none()
                    && self.player.mode == Mode::OnFoot && view.body_visible
                    && boarding.is_none() && origin.revision.is_some();
                s.walk_presented(origin.frame, &self.player, &cam, &g.renderer, &g.agents.hero_rows, visible, walk_sample);
            }
            #[cfg(unix)]
            if self.live.as_mut().is_some_and(|s| s.presented(
                self.counters.presented_frames, &cam, &g.config, &g.perf, &g.renderer,
                self.planet.as_ref().zip(self.fly.as_ref()),
                region_readback,
                (&g.models, &g.props),
                &g.agents,
                self.context_hud,
                || {
                    let viewport = [g.config.width, g.config.height];
                    let mut ground = g.agents.vehicle_ground_evidence(
                        &cam, viewport, &self.cw, &self.player, starter_solve, starter_upload_tick,
                        || self.starter_parking.as_ref()
                            .filter(|r| r.remains(&self.player, &self.cw))
                            .map(starter_parking::Reservation::weak),
                    )?;
                    // The live offscreen submission (and its image copy) drained
                    // above. Inspect this atlas before any further scene work.
                    if driver_atlas.is_some() && ui_event == Some(eo_ui::Event::SettingsChanged) {
                        ground["player_car"] = serde_json::json!({
                            "status":"unavailable", "reason":"settings_changed_before_readback",
                            "presented_frame":origin.frame,
                        });
                    } else if let Some(candidate) = driver_atlas {
                        let mut atlas = candidate.read(&g.renderer, &g.ctx, origin.frame as usize)
                            .unwrap_or_else(|e| serde_json::json!({
                                "frame":origin.frame, "status":"read_failed", "reason":e.to_string(),
                            }));
                        if let Some(proof) = g.agents.player_car_proof(
                            origin.frame, &cam, viewport, &self.cw, &self.player, Some(&mut atlas),
                        ) {
                            ground["player_car"] = proof;
                        }
                    }
                    Some(ground)
                },
            )) {
                el.exit();
            }
            #[cfg(unix)]
            let recording = self.live.as_ref().is_some_and(|s| s.recording_now());
            #[cfg(not(unix))]
            let recording = false;
            #[cfg(unix)]
            if !photo_on && !recording && let Some(host) = &mut g.ab {
                let idle = self.live.as_ref().is_some_and(live::Session::isolated_shots_idle)
                    && frozen && !self.paused && !self.first_person && !fly_on
                    && g.offscreen.is_some() && remote_camera.is_none() && g.renderer.planet_scene().is_none()
                    && !g.renderer.live_game_active() && !g.visual.paint.active()
                    && self.player.mode == Mode::OnFoot && self.player.lift.is_none()
                    && !self.player.in_lift_cab(&self.cw) && !self.player.is_swimming(&self.cw)
                    && !self.interact_requested && !self.click_requested && !self.vehicle_toggle_requested
                    && self.lift_floor_requested == 0 && !self.clipper_kiosk_open
                    && !self.car_access.is_active() && boarding.is_none()
                    && !self.player.has_pending_local_taps() && city_controls_idle(&self.raw);
                host.set_offscreen_paused(idle);
            }
            if !photo_on && g.run_ab(&self.world, &self.args, &cam, recording, &self.cw) {
                // the job's wall time is not the game's: no jump, no hitch logged as play's.
                self.last = Instant::now();
                self.fps_t = Instant::now();
                self.fps_frames = 0;
            }
            if let Some(ph) = self.photo.as_mut() {
                if let Some(scale) = ph.request.take() {
                    let r = crate::photo::capture(&g.ctx, &g.renderer, &cam, (g.config.width, g.config.height), g.config.format, scale, ph.describe(&cam));
                    match r {
                        Ok(p) => ph.say(format!("Saved {}", p.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default())),
                        Err(e) => ph.say(format!("Not saved: {e:#}")),
                    }
                }
            }
            self.fps_frames += 1;
            let el_s = self.fps_t.elapsed().as_secs_f64();
            if el_s >= 1.0 {
                // A cadence proof uses only its exact submitted rows, never
                // a periodic sample that may precede the requested image.
                #[cfg(unix)]
                let periodic_light_samples = !self.moving_gold.requested()
                    || !g.renderer.light_samples.get().is_some_and(|s| s.moving_gold_configured());
                #[cfg(not(unix))]
                let periodic_light_samples = true;
                if let Some(samples) = g.renderer.light_samples.get().filter(|_| periodic_light_samples) {
                    match samples.read(&g.ctx) {
                        Ok(mut v) => {
                            v["lighting_state"] = g.renderer.look.sky.lighting_state();
                            v["drawn_exposure"] = serde_json::json!(g.renderer.look.sky.drawn_exposure());
                            eprintln!("light samples {v}");
                        }
                        Err(e) => eprintln!("light samples unavailable {e}"),
                    }
                }
                let (mut mode, speed) = match self.player.mode {
                    Mode::OnFoot => (g.visual.emote.label().unwrap_or("on foot"), self.player.ground_speed),
                    Mode::Driving(i) => {
                        let car = &self.player.vehicles[i];
                        (if car.reverse_selected() { "driving (R)" } else { "driving (D)" }, car.forward_speed(&self.cw).abs())
                    }
                    Mode::Cycling(i) => ("cycling", self.player.bicycles[i].speed),
                    Mode::Boating(_) => ("at the helm", self.player.piloted_boat(&self.cw).map_or(0.0, |boat| boat.forward_speed().abs())),
                };
                if self.start_boat.is_some() {
                    mode = "preparing boat";
                }
                if self.car_access.is_active() {
                    mode = if self.car_access.boarding.is_some() { "boarding or leaving vehicle" } else if self.player.mode == Mode::OnFoot { "entering car" } else { "exiting car" };
                }
                // (fly mode) the camera's speed, and only the keys that work while flying.
                let fly_speed = self.fly.as_ref().filter(|f| f.on).map(|f| f.speed_now(&self.raw.held));
                let (mode, speed) = match fly_speed {
                    Some(s) => ("flying", s),
                    None => (mode, speed),
                };
                let on_foot_here = self.player.mode == Mode::OnFoot && !fly_on;
                let door_hint = self
                    .door
                    .as_ref()
                    .filter(|d| on_foot_here && d.in_reach(pos))
                    .map_or("", |d| d.action_hint());
                let bed_hint = if on_foot_here && self.world.house.as_ref().is_some_and(|h| h.by_bed(pos)) { " - R: sleep until 07:00" } else { "" };
                // a landmark lift's stop or subway prompt also mirrors into the window title bar as backup.
                let prompt = compute_hud_prompt(&self.player, &self.cw, self.subway_life.as_ref(), npc_hud.as_ref(), photo_on, fly_on)
                    .or_else(|| {
                        (!photo_on && !fly_on && self.player.mode == Mode::OnFoot)
                            .then(|| self.house_interact.as_ref().and_then(|hi| hi.hud_prompt(cam.eye.as_dvec3(), cam.forward().as_dvec3(), pos)))
                            .flatten()
                    })
                    .map(|(k, t)| format!("{k}: {t} - "))
                    .unwrap_or_default();
                let keys = if self.ride.active {
                    "T or Esc return, V view, R direction, left/right line, click to look, Home recenter"
                } else if fly_on {
                    "O or Esc: back to the player, T: teleport here, W A S D: fly, E/Space and Q: up and down, Shift/Ctrl: faster/slower, wheel: cruising speed, [/]: time, \\: live SF time, K: weather"
                } else if self.coupe_panels && self.player.spawn_config.model == VehicleModel::LocalCoupe {
                    "When parked, H hood, B trunk, J passenger door. F enter or exit, V new car, P photo, Esc pause"
                } else if self.fly.is_some() {
                    "F: car, V: new car, L: lounge, E: interact, F5: 1st/3rd cam, P: photo, O: fly, F8: location, F9: devlogs, [/]: time, \\: live SF time, K: weather, Esc: pause/settings"
                } else {
                    "F: car, V: new car, L: lounge, E: interact, F5: 1st/3rd cam, P: photo, F8: location, F9: devlogs, [/]: time, \\: live SF time, K: weather, Esc: pause/settings"
                };
                let hour = g.renderer.look.time_of_day().rem_euclid(24.0);
                let hh = hour.floor() as u32;
                let mm = ((hour - hour.floor()) * 60.0).floor() as u32;
                let wx_label = weather_label(g.renderer.look.sky.options().weather);
                let saved = self.location_notice.as_ref().filter(|(at,_)| at.elapsed().as_secs() < 12).map_or("", |(_,s)| s.as_str());
                let radio_hint = g.audio.radio_label()
                    .filter(|_| !photo_on && matches!(self.player.mode, Mode::Driving(_)))
                    .map(|station| format!(" - M: radio ({station})"))
                    .unwrap_or_default();
                let vehicle_hint = match self.player.mode {
                    Mode::Boating(i) if self.cw.harbour.as_ref().is_some_and(|h| h.interior(i).is_some()
                        && h.fleet.boats[i].motor != Some(eo_player::harbour::Motor::Jet)) => "F: step away from helm",
                    Mode::Boating(_) => "F: leave boat when slow",
                    Mode::Cycling(_) => "W: pedal, S: brake, A/D: steer, F: dismount when stopped",
                    Mode::OnFoot if !photo_on && self.player.nearby_bicycle(&self.cw).is_some() => "F: mount bicycle",
                    Mode::OnFoot if self.player.aboard_boat(&self.cw).is_some() => "F: helm or disembark at a deck access point",
                    Mode::OnFoot if !photo_on && self.player.nearby_boat(&self.cw).is_some() => "F: board boat",
                    _ => "F: car",
                };
                let mut keys = keys.replacen("F: car", vehicle_hint, 1);
                if on_foot_here && !photo_on && !self.car_access.is_active() && g.agents.trains.is_some() {
                    keys.insert_str(0, "T: ride train, ");
                }
                let travel = if self.ride.active && g.agents.trains.is_none() {
                    "Loading train service".into()
                } else if self.ride.active {
                    self.ride.title()
                } else {
                    format!("{mode} {speed:.1} m/s")
                };
                g.window.set_title(&format!(
                    "{saved}{prompt}Earth Online - {hh:02}:{mm:02} {wx_label} - {:.0} fps - {travel} - player {:.2} ms avg / {:.2} max - {keys}{door_hint}{bed_hint}{radio_hint}",
                    self.fps_frames as f64 / el_s,
                    self.player_ms_sum / self.fps_frames.max(1) as f64,
                    self.player_ms_max
                ));
                if eo_render::devlog::channel_on(eo_render::devlog::Channel::Sim) {
                    eo_render::devlog::debug(
                        eo_render::devlog::Channel::Sim,
                        &format!(
                            "fps={:.1} mode={mode} speed={speed:.1}m/s pos=({:.1},{:.1},{:.1}) tod={hh:02}:{mm:02} wx={wx_label} player_ms={:.2}/{:.2}",
                            self.fps_frames as f64 / el_s,
                            pos.x,
                            pos.y,
                            pos.z,
                            self.player_ms_sum / self.fps_frames.max(1) as f64,
                            self.player_ms_max,
                        ),
                    );
                }
                self.fps_frames = 0;
                self.player_ms_max = 0.0;
                self.player_ms_sum = 0.0;
                self.fps_t = Instant::now();
            }
            for ev in clipper_events.into_iter().flatten() {
                match ev {
                    eo_ui::Event::ClipperPurchased { added_cents, new_card } => {
                        if let Some(subway) = &mut self.subway_life {
                            subway.credit_clipper(added_cents, new_card);
                        }
                    }
                    eo_ui::Event::ClipperClosed => {
                        self.close_clipper_kiosk();
                    }
                    _ => {}
                }
            }
            if self.clipper_kiosk_open && !kiosk_still_open {
                self.close_clipper_kiosk();
            }
            match ui_event {
                Some(eo_ui::Event::Resume) => {
                    self.paused = false;
                    if let Some(u) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                        u.set_screen(eo_ui::Screen::Hud);
                        u.release_pause_map();
                    }
                    self.set_looking(true);
                }
                Some(eo_ui::Event::Teleport { x, z }) => self.map_teleport_to(f64::from(x), f64::from(z)),
                Some(eo_ui::Event::QuitToTitle | eo_ui::Event::Exit) => el.exit(),
                _ => {}
            }
        }

        /// The pause map's pin (`eo_ui::Event::Teleport`): stand the player there (fly.rs
        /// `map_landing`) and resume; or say on the pin's card why not and stay on the map.
        fn map_teleport_to(&mut self, x: f64, z: f64) {
            let landed = if self.car_access.is_active() {
                Err("getting in or out of the car")
            } else {
                crate::fly::map_landing(&mut self.cw, &self.world.city, x, z)
            };
            let feet = match landed {
                Ok(feet) => feet,
                Err(why) => {
                    if let Some(u) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                        u.set_map_note(Some(format!("Can't land here: {why}")));
                    }
                    return;
                }
            };
            let yaw = self.player.yaw;
            crate::fly::teleport(&mut self.player, &mut self.cw, feet, yaw);
            if self.fly.as_ref().is_some_and(|f| f.on) {
                self.toggle_fly();
            } else if let Some(g) = &self.gfx {
                g.renderer.cc0.retire_virtual_interest();
            }
            let street = crate::fly::nearest_street(&self.world.city, feet.x, feet.z).unwrap_or("unnamed road");
            eprintln!("teleport: map pin ({x:.1}, {z:.1}) landed at {feet:.2} near {street}");
            self.location_notice = Some((Instant::now(), format!("Teleported near {street} - ")));
            self.paused = false;
            if let Some(u) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                u.set_screen(eo_ui::Screen::Hud);
                u.release_pause_map();
            }
            self.set_looking(true);
        }

        /// P: enter or leave photo mode.
        fn toggle_photo(&mut self) {
            let (Some(ph), Some(g)) = (self.photo.as_mut(), self.gfx.as_ref()) else { return };
            if ph.on {
                if let Some(h) = ph.leave() {
                    g.renderer.look.set_time_of_day(h); // the game's hour again
                }
                g.renderer.photo_mode.set(None);
                g.renderer.cc0.retire_virtual_interest();
            } else {
                let aspect = g.config.width as f64 / g.config.height.max(1) as f64;
                // the game's view (respecting F5 1st/3rd person and station ceiling bounds) and its hour.
                let pos = self.player.position(&self.cw);
                let kit_room = self.kit_room_eye && self.kit_doors.as_ref().is_some_and(|d| d.room_at(self.player.character.feet()));
                let ceil = self.subway_life.as_ref().and_then(|s| s.ceiling_y_at(pos));
                let view = player_view_ext(&mut self.player, &self.cw, &self.world, self.interior_eye, self.first_person, ceil, kit_room, 0.0, aspect);
                let cam = to_camera(&view, aspect as f32, self.args.far);
                ph.game_hour = g.renderer.look.time_of_day();
                ph.enter(&cam, crate::photo::anchor_of(self.player.position(&self.cw)));
                self.clear_play_input();
            }
        }

        /// O: enter or leave fly mode (the free camera leaves from, and returns to, the player's view).
        fn toggle_fly(&mut self) {
            let (Some(fl), Some(g)) = (self.fly.as_mut(), self.gfx.as_ref()) else { return };
            if fl.on {
                if self.planet.is_none() {
                    g.renderer.cc0.retire_virtual_interest();
                }
                park_flight(fl, self.planet.as_mut());
            } else {
                let aspect = g.config.width as f64 / g.config.height.max(1) as f64;
                let pos = self.player.position(&self.cw);
                let kit_room = self.kit_room_eye && self.kit_doors.as_ref().is_some_and(|d| d.room_at(self.player.character.feet()));
                let ceil = self.subway_life.as_ref().and_then(|s| s.ceiling_y_at(pos));
                let view = player_view_ext(&mut self.player, &self.cw, &self.world, self.interior_eye, self.first_person, ceil, kit_room, 0.0, aspect);
                fl.enter(&to_camera(&view, aspect as f32, self.args.far));
            }
            // nothing held carries across: the flight's keys never move the player, nor the player's the camera.
            self.clear_play_input();
        }

        /// T in fly mode: stand the player on the spot below the camera (fly.rs `landing`),
        /// facing the way the camera looked, and fly mode ends there; or say why not and fly on.
        fn teleport_here(&mut self) {
            let Some(fl) = self.fly.as_ref().filter(|f| f.on) else { return };
            let (eye, yaw) = (fl.eye, fl.heading());
            let notice = if self.car_access.is_active() {
                "Can't teleport while getting in or out of the car - ".to_owned()
            } else {
                match crate::fly::landing(&mut self.cw, eye) {
                    Ok(feet) => {
                        crate::fly::teleport(&mut self.player, &mut self.cw, feet, yaw);
                        self.toggle_fly();
                        let street = crate::fly::nearest_street(&self.world.city, feet.x, feet.z).unwrap_or("unnamed road");
                        eprintln!("teleport: landed at {feet:.2} near {street}");
                        format!("Teleported near {street} - ")
                    }
                    Err(why) => format!("Can't land here: {why} - "),
                }
            };
            if let Some(g) = &self.gfx {
                g.window.set_title(&format!("{notice}Earth Online"));
            }
            self.location_notice = Some((Instant::now(), notice));
        }

        fn spawn_car_ahead(&mut self) {
            if self.player.mode != Mode::OnFoot || self.car_access.is_active() {
                return;
            }
            let f = self.player.character.feet();
            let y = self.player.yaw;
            let (x, z) = (f.x + y.sin() * 6.0, f.z + y.cos() * 6.0);
            let (x, z) = self.player.free_car_spot(&self.cw, self.player.spawn_config, x, z, y).map_or((x, z), |p| (p.x, p.z));
            if let Some(g) = &mut self.gfx {
                g.agents.spawn_player_vehicle(&mut self.player, &mut self.cw, &mut g.visual, x, z, y);
            } else {
                self.player.spawn_vehicle(&mut self.cw, x, z, y);
            }
        }
    }

    pub(super) fn sf_clock_hour_now() -> f64 {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(eo_render::look::DEFAULT_HOUR * 3600.0);
        ((secs / 3600.0) + eo_look::sun::UTC_OFFSET_HOURS).rem_euclid(24.0)
    }

    pub(super) const WEATHER_CYCLE: [eo_render::sky::WeatherMode; 13] = [
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Clear),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Marine),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::SunRain),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Fog),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Overcast),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Drizzle),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::LightRain),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Rain),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::HeavyRain),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Storm),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Damp),
        eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Snow),
        eo_render::sky::WeatherMode::Schedule,
    ];

    pub(super) fn next_weather(cur: eo_render::sky::WeatherMode) -> eo_render::sky::WeatherMode {
        let i = WEATHER_CYCLE.iter().position(|&m| m == cur).unwrap_or(0);
        WEATHER_CYCLE[(i + 1) % WEATHER_CYCLE.len()]
    }

    pub(super) fn weather_label(m: eo_render::sky::WeatherMode) -> &'static str {
        match m {
            eo_render::sky::WeatherMode::Schedule => "schedule",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Clear) => "clear",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Marine) => "marine",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::SunRain) => "sun-rain",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Fog) => "fog",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Overcast) => "overcast",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Drizzle) => "drizzle",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::LightRain) => "light-rain",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Rain) => "rain",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::HeavyRain) => "heavy-rain",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Storm) => "storm",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Damp) => "damp",
            eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Snow) => "snow",
        }
    }

    fn mouse_code(b: MouseButton) -> Option<&'static str> {
        match b {
            MouseButton::Left => Some("Mouse0"),
            MouseButton::Middle => Some("Mouse1"),
            MouseButton::Right => Some("Mouse2"),
            _ => None,
        }
    }

    impl ApplicationHandler for App {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            if self.gfx.is_none() {
                if let Err(e) = self.init(el) {
                    eprintln!("init failed: {e:#}");
                    if self.prefetch_materials {
                        self.prefetch_startup_error = Some(e);
                    }
                    el.exit();
                }
            }
        }

        fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
            if self.material_prefetch.is_some() {
                match &event {
                    WindowEvent::KeyboardInput { event, .. }
                        if event.physical_key == PhysicalKey::Code(KeyCode::Escape)
                            && event.state == ElementState::Pressed =>
                    {
                        el.exit();
                        return;
                    }
                    WindowEvent::CloseRequested | WindowEvent::Resized(_) | WindowEvent::Focused(false)
                        | WindowEvent::RedrawRequested => {}
                    // Do not accumulate input or activate gameplay/UI during loading.
                    _ => return,
                }
            }
            // Buttons and wheel may be consumed before the action map sees them.
            #[cfg(unix)]
            if matches!(&event, WindowEvent::MouseInput { .. } | WindowEvent::MouseWheel { .. }
                | WindowEvent::CursorMoved { .. } | WindowEvent::KeyboardInput { .. })
                && let Some(live) = &mut self.live
            {
                live.cancel_player_look();
            }
            match event {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::Resized(s) => {
                    if let Some(g) = self.gfx.as_mut() {
                        if g.offscreen.is_none() && s.width > 0 && s.height > 0 {
                            g.config.width = s.width;
                            g.config.height = s.height;
                            g.surface.configure(&g.ctx.device, &g.config);
                            g.targets = Targets::new(&g.ctx.device, s.width, s.height, g.config.format, self.args.msaa);
                            crate::perf_log::log_window("resize", s.width, s.height, g.window.scale_factor(), self.args.msaa, g.config.present_mode);
                        }
                    }
                }
                WindowEvent::Focused(false) => {
                    self.clear_play_input();
                    self.set_looking(false);
                }
                WindowEvent::CursorMoved { position, .. } if self.paused || self.clipper_kiosk_open => {
                    let p = [position.x as f32, position.y as f32];
                    self.cursor = p;
                    if self.ui_mouse_down {
                        if let Some(old) = self.ui_input.mouse {
                            self.ui_input.drag[0] += p[0] - old[0];
                            self.ui_input.drag[1] += p[1] - old[1];
                        }
                        self.ui_input.held = true;
                    }
                    self.ui_input.mouse = Some(p);
                }
                WindowEvent::CursorMoved { position, .. } => {
                    self.cursor = [position.x as f32, position.y as f32];
                }
                WindowEvent::MouseInput { state, button, .. } => {
                    if self.paused || self.clipper_kiosk_open {
                        if button == MouseButton::Left {
                            self.ui_mouse_down = state == ElementState::Pressed;
                            if self.ui_mouse_down {
                                self.ui_input.click = true;
                            } else {
                                self.ui_input.release = true; // (the pause map's click-to-mark / kiosk NFC release)
                            }
                        }
                        return;
                    }
                    if button == MouseButton::Left
                        && state == ElementState::Pressed
                        && self.editor_pointer_click()
                    {
                        return;
                    }
                    if state == ElementState::Pressed && !self.looking {
                        self.set_looking(true);
                        return;
                    }
                    if state == ElementState::Pressed && button == MouseButton::Left && self.looking {
                        self.click_requested = true;
                    }
                    if let Some(c) = mouse_code(button) {
                        match state {
                            ElementState::Pressed => {
                                self.raw.held.insert(c.to_string());
                            }
                            ElementState::Released => {
                                self.raw.held.remove(c);
                            }
                        }
                    }
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if let PhysicalKey::Code(code) = event.physical_key {
                        #[cfg(unix)]
                        if let Some(live) = &mut self.live {
                            live.cancel_planet_input();
                        }
                        self.key_input(code, event.state, event.repeat);
                    }
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    if self.paused {
                        self.ui_input.wheel += match delta {
                            winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                            winit::event::MouseScrollDelta::PixelDelta(p) => (p.y / 40.0) as f32,
                        };
                    } else if let Some(ph) = self.photo.as_mut().filter(|p| p.on) {
                        let n = match delta {
                            winit::event::MouseScrollDelta::LineDelta(_, y) => y as f64,
                            winit::event::MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                        };
                        ph.wheel(n);
                    } else if self.editor_pointer_wheel(delta) {
                        return;
                    } else if let Some(fl) = self.fly.as_mut().filter(|f| f.on) {
                        fl.wheel(match delta {
                            winit::event::MouseScrollDelta::LineDelta(_, y) => y as f64,
                            winit::event::MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                        });
                    }
                }
                WindowEvent::RedrawRequested => {
                    if self.gfx.as_ref().is_some_and(|g| g.offscreen.is_some()) { return; }
                    self.redraw(el);
                }
                _ => {}
            }
        }

        fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
            if self.material_prefetch.is_some() {
                return;
            }
            if let DeviceEvent::MouseMotion { delta } = event {
                if self.looking {
                    #[cfg(unix)]
                    if delta != (0., 0.) && let Some(live) = &mut self.live {
                        live.cancel_player_look();
                    }
                    self.raw.mouse_dx += delta.0;
                    self.raw.mouse_dy += delta.1;
                }
            }
        }

        fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
            #[cfg(unix)]
            if self.live.as_ref().is_some_and(live::Session::test_finished) {
                _el.exit();
                return;
            }
            if let Some(prefetch) = &self.material_prefetch {
                // The same incremental gate works for visible, minimized and
                // hidden windows, without waiting for compositor redraws.
                if Instant::now() >= prefetch.next_pump() {
                    self.redraw(_el);
                }
                if self.prefetch_startup_error.is_none()
                    && let Some(prefetch) = &self.material_prefetch {
                    _el.set_control_flow(winit::event_loop::ControlFlow::WaitUntil(prefetch.next_pump()));
                }
                return;
            }
            if let Some(g) = &self.gfx {
                if g.offscreen.is_some() {
                    // Hidden windows are not sent compositor redraw events.
                    _el.set_control_flow(winit::event_loop::ControlFlow::Poll);
                    self.redraw(_el);
                } else {
                    g.window.request_redraw();
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn world_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod house_tests {
    use super::*;

    /// The tests that load the whole world take turns. Each load holds several
    /// GB and spawns its own worker threads; run in parallel (the test
    /// harness's default), a dozen of them at once drove the machine into a
    /// kernel spinlock-timeout panic (2026-11-21, panic-full reports naming
    /// this test binary, four reboots). A poisoned lock (a failed test) still
    /// lets the next test run.
    pub(super) fn world_lock() -> std::sync::MutexGuard<'static, ()> {
        super::world_lock()
    }

    /// The camera track's opt-in switches parse in interactive play, each form.
    #[test]
    fn the_camera_switches_parse_in_play() {
        for form in ["--scene-light-capture", "--no-scene-light-capture", "--indoor-meter", "--no-indoor-meter", "--room-glass", "--no-room-glass", "--room-pixels", "--no-room-pixels", "--furnished-rooms", "--no-furnished-rooms", "--window-habits", "--no-window-habits", "--lamp-glow", "--no-lamp-glow", "--window-view", "--no-window-view", "--cafe-life", "--no-cafe-life", "--indoor-white", "--no-indoor-white", "--facade-sun", "--no-facade-sun", "--reflected-city", "--no-reflected-city", "--tower-glass", "--no-tower-glass", "--pane-weather", "--no-pane-weather", "--window-joinery", "--no-window-joinery", "--insect-screens", "--no-insect-screens", "--open-windows", "--no-open-windows", "--one-camera", "--no-one-camera", "--sensor-noise", "--no-sensor-noise", eo_render::camera_colour::SWITCH, eo_render::camera_colour::SWITCH_OFF, eo_render::camera_curve::SWITCH, eo_render::camera_curve::SWITCH_OFF] {
            assert!(parse(&[form.to_string()]).is_ok(), "{form}");
        }
    }

    #[test]
    fn the_drawn_golden_gate_east_sidewalk_catches_the_player_with_each_railing() {
        let _guard = world_lock();
        let (mut args, _) = parse(&["--no-landmark-access".into()]).unwrap();
        args.models = false;
        args.agents = false;
        args.kit = false;
        let world = load_world(&args).unwrap();
        let deck = eo_landmarks::access::golden_gate_sidewalk(eo_landmarks::LandmarksJs::get(),
            &|x, z| world.elevation.sample(x, z));
        // Physical landings in the southern, middle and northern sections.
        let mut surfaces = Vec::new();
        for part in [0.25, 0.5, 0.75] {
            let t = deck.walk[(part * deck.walk.len() as f64) as usize];
            surfaces.push(t.into_iter().map(DVec3::from_array).sum::<DVec3>() / 3.);
        }
        for access in [false, true] {
            let (mut cw, _) = collision_world(&world, 1, access).unwrap();
            cw.load_blocking(surfaces[0], 32.);
            let mut max_error = 0.0_f64;
            for triangle in &deck.walk {
                let feet = triangle.iter().copied().map(DVec3::from_array).sum::<DVec3>() / 3.;
                let hit = cw.raycast(feet + DVec3::Y * 0.05, DVec3::NEG_Y, 0.10,
                    pworld::layer::STREET, None).unwrap_or_else(|| panic!("missing bridge plate at {feet:?}, access {access}"));
                max_error = max_error.max((hit.point.y - feet.y).abs());
            }
            eprintln!("bridge physical floor: {} plate triangles, maximum error {max_error:.6} m, access {access}", deck.walk.len());
            assert!(max_error < 0.02);
            for &feet in &surfaces {
                cw.load_blocking(feet, 32.);
                let hit = cw.raycast(feet + DVec3::Y * 0.25, DVec3::NEG_Y, 0.5,
                    pworld::layer::STREET, None).unwrap_or_else(|| panic!("drawn bridge walk missing at {feet:?}, access {access}"));
                assert!((hit.point.y - feet.y).abs() < 0.02);
                let mut player = Player::new(feet + DVec3::Y * 0.6, 0.);
                for _ in 0..120 { player.fixed_step(&mut cw, &StepInput::default()); }
                let settled = player.character.feet();
                eprintln!("bridge floor {feet:.3?}, physical feet {settled:.3?}, access {access}");
                assert!(player.character.grounded && (settled.y - feet.y).abs() < 0.05);
            }
        }
    }

    #[test]
    fn municipal_pier_supports_the_player_at_the_drawn_deck_height() {
        let _guard = world_lock();
        let (mut args, _) = parse(&["--no-crowd".into(), "--no-landmark-access".into()]).unwrap();
        args.models = false;
        args.agents = false;
        args.kit = false;
        let world = load_world(&args).unwrap();
        // The tip used to identify Municipal Pier in eo-landmarks::waterfront.
        let [tip, z] = eo_data::groundscale::plan([-431.5, -3610.0]);
        let x = tip - 6.0;
        let paving = eo_agents::feed::Decks::new(world.footway_decks.as_ref().clone());
        let y = paving.top(x, z).expect("drawn Municipal Pier deck");
        let start = DVec3::new(x, y + 0.6, z);
        let (mut cw, _) = collision_world(&world, 1, false).unwrap();
        cw.load_blocking(start, 32.0);
        assert!(cw.floor_y(x, z) < y - 0.1, "probe must distinguish the pier from the ground");
        let mut p = Player::new(start, 0.0);
        for _ in 0..120 { p.fixed_step(&mut cw, &StepInput::default()); }
        assert!(p.character.grounded && (p.character.feet().y - y).abs() < 0.03,
            "walker at {:?}, drawn deck at {y}", p.character.feet());
    }
    /// The planner's city built beside the load is the one the kit's thread built for itself:
    /// every record, and every building planned from it with its drawn materials and measured
    /// roof colour, under a launch's switches.
    #[test]
    #[ignore = "plans the whole city twice: EO_LOAD_ARGS=<file> ... --ignored the_early_planner_city"]
    fn the_early_planner_city_is_the_kit_threads_own() {
        use std::hash::Hasher as _;
        let _guard = world_lock();
        let given: Vec<String> = std::env::var("EO_LOAD_ARGS")
            .map(|f| std::fs::read_to_string(f).unwrap().lines().map(str::to_owned).collect())
            .unwrap_or_default();
        let (_, _, globals) = parse_full(&given).unwrap();
        globals.apply();
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = std::sync::Arc::new(eo_data::City::load(&paths).unwrap());
        let early = crate::planner_city_job(city.clone(), paths.repo_root.clone()).join().unwrap().unwrap();
        // as the kit's thread built it
        eo_data::roof_colours::install(&paths.repo_root);
        assert!(!eo_data::roof_colours::cache_tag().is_empty(), "the roof colour table is here");
        let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
        let later = eo_kit::city::KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
        let digest = |kc: &eo_kit::city::KitCity| -> (usize, Vec<u64>) {
            let part = kc.records.len().div_ceil(16).max(1);
            std::thread::scope(|s| {
                let parts: Vec<_> = kc.records.chunks(part).enumerate().map(|(n, records)| s.spawn(move || {
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    let mut planned = 0;
                    for (i, rec) in records.iter().enumerate() {
                        let at = (n * part + i) as u32;
                        h.write(format!("{rec:?}{}", kc.excluded.contains(&(at as usize))).as_bytes());
                        if let Some(p) = eo_kit::pipeline::plan_building(rec, &kc.world, at, 0.0) {
                            planned += 1;
                            let drawn = eo_kit::pipeline::drawn_materials(&p, 0);
                            h.write(format!("{:?}{:?}{:?}{drawn:?}", p.classified, p.street_returns, p.plan).as_bytes());
                        }
                    }
                    (planned, h.finish())
                })).collect();
                let done: Vec<(usize, u64)> = parts.into_iter().map(|t| t.join().unwrap()).collect();
                (done.iter().map(|d| d.0).sum(), done.iter().map(|d| d.1).collect())
            })
        };
        let (a, b) = (digest(&early), digest(&later));
        eprintln!("planner city: {} records, {} planned, both ways", early.records.len(), a.0);
        assert!(a.0 > 100_000);
        assert_eq!(a, b);
    }

    /// The start's processor work with a launch's own switches, for its `startup:` lines
    /// (`EO_LOAD_ARGS`: a file with one argument a line). No window and no device.
    #[test]
    #[ignore = "a measurement: EO_LOAD_ARGS=<file> ... --ignored start_load_times --nocapture"]
    fn start_load_times() {
        let _guard = world_lock();
        let file = std::env::var("EO_LOAD_ARGS").expect("EO_LOAD_ARGS");
        let given: Vec<String> = std::fs::read_to_string(file).unwrap().lines().map(str::to_owned).collect();
        let (args, _, globals) = parse_full(&given).unwrap();
        globals.apply();
        let start = std::time::Instant::now();
        let world = load_world(&args).unwrap();
        eprintln!("start_load_times: the world in {:.1} s", start.elapsed().as_secs_f64());
        drop(world);
    }

    #[test]
    fn beaver_street_to_bed_and_top_floor() {
        check_beaver_walk(false, false, false, false, false);
    }

    #[test]
    fn rendered_floorboards_have_support_on_every_storey_of_the_beaver_house() {
        let _guard = world_lock();
        let (mut args, _) = parse(&["--house-fitted-dining".into()]).unwrap();
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        let world = load_world(&args).unwrap();
        let house = world.house.as_ref().unwrap();
        let (mut collision, _) = collision_world(&world, 1, false).unwrap();
        collision.load_blocking(house.entry_position(), 32.0);
        let base = house.point(0., 0., 0.).y;
        let storey_height = house.point(0., 10. / 3., 0.).y - base;
        let mut samples = [0; 3];
        let mut largest_gap = 0.0_f64;
        for board in world.scene.objects.iter().filter(|o| o.kind & eo_render::scene::FLOOR_SCAN_BIT != 0) {
            let first = board.first_index as usize;
            for tri in world.scene.indices[first..first + board.index_count as usize].chunks_exact(3) {
                let vertices = [0, 1, 2].map(|i| world.scene.vertices[(i64::from(board.base_vertex) + i64::from(tri[i])) as usize]);
                if vertices.iter().any(|v| eo_assets::glb::unpack_normal(v.normal).y < 0.99) {
                    continue;
                }
                let points = vertices.map(|v| Vec3::from(v.pos).as_dvec3());
                let centre = (points[0] + points[1] + points[2]) / 3.0;
                let level = ((centre.y - base) / storey_height).round() as usize;
                for p in std::iter::once(centre).chain(points.map(|corner| corner.lerp(centre, 0.05))) {
                    let hit = collision.raycast(p + DVec3::Y * 0.025, DVec3::NEG_Y, 0.05, pworld::layer::STREET, None)
                        .unwrap_or_else(|| panic!("missing floor under drawn board on storey {level} at {p:?}"));
                    largest_gap = largest_gap.max((p.y - hit.point.y).abs());
                    samples[level] += 1;
                }
            }
        }
        assert!(samples.iter().all(|&count| count > 0), "missing drawn floor on a storey: {samples:?}");
        assert!(largest_gap <= 0.025, "support differs from a drawn board by {largest_gap:.4} m");
        // Drop over the actual opening and beside it. The staircase supports the
        // first capsule below the landing and the top floor supports the second.
        for (x, on_landing) in [(5.95, false), (4.15, true)] {
            let level = house.point(x, 20. / 3., 6.8);
            let start = level + DVec3::Y * 0.08;
            let hit = collision.raycast(start, DVec3::NEG_Y, storey_height, pworld::layer::STREET, None)
                .expect("missing upper floor or stair flight");
            if on_landing {
                assert!((hit.point.y - level.y).abs() < 0.03, "missing upper landing");
            } else {
                assert!(hit.point.y < level.y - 0.4, "a collider seals the stair opening");
            }
            let mut walker = eo_player::character::Character::new(start);
            for _ in 0..100 {
                walker.step(&collision, 0., 0., true);
            }
            let feet = walker.feet();
            let below = collision.raycast(feet + DVec3::Y * 0.16, DVec3::NEG_Y, 0.32, pworld::layer::STREET, None)
                .unwrap_or_else(|| {
                    let support = collision.raycast(feet + DVec3::Y * 0.16, DVec3::NEG_Y, 1., pworld::layer::STREET, None);
                    panic!("feet lost the landing or stair tread after falling at {feet:?}, grounded {}, closest height {:?}",
                        walker.grounded, support.map(|hit| hit.point.y));
                });
            assert!(walker.grounded && (feet.y - below.point.y).abs() < 0.12, "unsupported feet at {feet:?}");
            assert_eq!(feet.y > level.y - 0.15, on_landing, "wrong floor at {feet:?}");
            for _ in 0..300 {
                walker.step(&collision, 0., 0., true);
                assert!(walker.feet().distance(feet) < 0.025, "resting stance drifted from {feet:?} to {:?}", walker.feet());
            }
            eprintln!("21 Beaver Street at local x {x}, drop {:.3} m, standing clearance {:.3} m",
                start.y - feet.y, feet.y - below.point.y);
        }
        eprintln!("Beaver Street drawn board probes by storey {samples:?}, maximum height difference {largest_gap:.4} m");
    }

    #[test]
    fn the_drawn_presidio_tunnel_approach_ground_supports_a_body() {
        let _guard = world_lock();
        let (mut args, _) = parse(&["--structures".into(), "--tunnels".into()]).unwrap();
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        let world = load_world(&args).unwrap();
        let roads = world.structures.as_ref().unwrap();
        let bore = roads.chains().iter().find(|c| c.pieces.iter().any(|p| p.way == "167952618")).unwrap();
        let citywide = std::env::var("EO_AUDIT_ALL_TUNNEL_GROUND").as_deref() == Ok("1");
        let open = roads.terrain_cuts().iter().filter(|c| !c.canopy && (citywide || c.chain == bore.id));
        let (mut collision, _) = collision_world(&world, 1, false).unwrap();
        let mut samples = 0usize;
        let mut misses = 0usize;
        let mut worst = 0.0_f64;
        let mut missed = String::new(); // each point with nothing solid under it, for the message
        for cut in open {
            let centre = DVec3::new((cut.min[0] + cut.max[0]) * 0.5, cut.floor, (cut.min[1] + cut.max[1]) * 0.5);
            let diagonal = (cut.max[0] - cut.min[0]).hypot(cut.max[1] - cut.min[1]);
            collision.load_blocking(centre, diagonal * 0.5 + 4.0);
            let terrain = world.scene.objects.iter().filter(|o| {
                o.kind & 255 == eo_render::scene::ObjectKind::Terrain as u32
                    && f64::from(o.max[0]) >= cut.min[0] && f64::from(o.min[0]) <= cut.max[0]
                    && f64::from(o.max[2]) >= cut.min[1] && f64::from(o.min[2]) <= cut.max[1]
            });
            for obj in terrain {
                let first = obj.first_index as usize;
                for tri in world.scene.indices[first..first + obj.index_count as usize].chunks_exact(3) {
                    let [a, b, c] = [0, 1, 2].map(|i| {
                        let index = (i64::from(obj.base_vertex) + i64::from(tri[i])) as usize;
                        Vec3::from(world.scene.vertices[index].pos).as_dvec3()
                    });
                    let p = (a + b + c) / 3.0;
                    if !cut.contains(p.x, p.z) {
                        continue;
                    }
                    if let Some(hit) = collision.raycast(p + DVec3::Y * 0.025, DVec3::NEG_Y, 0.05, pworld::layer::WORLD, None) {
                        worst = worst.max((hit.point.y - p.y).abs());
                    } else {
                        misses += 1;
                        {
                            use std::fmt::Write as _;
                            let near = collision.raycast(p + DVec3::Y * 20.0, DVec3::NEG_Y, 60.0, pworld::layer::WORLD, None);
                            let _ = write!(missed, "\n  x {:.3} z {:.3} drawn y {:.4}, nearest solid {}, analytic {:.4}; object {} '{}' x {:.0}..{:.0} z {:.0}..{:.0}; cut floor {:.3} x {:.0}..{:.0} z {:.0}..{:.0}",
                                p.x, p.z, p.y, near.map_or("none".to_owned(), |h| format!("{:.4}", h.point.y)), collision.floor_y(p.x, p.z),
                                obj.first_index, world.authored.materials.names.get(obj.material as usize).map_or("?", String::as_str),
                                obj.min[0], obj.max[0], obj.min[2], obj.max[2], cut.floor, cut.min[0], cut.max[0], cut.min[1], cut.max[1]);
                        }
                        if misses <= 8 {
                            let near = collision.raycast(p + DVec3::Y * 2.0, DVec3::NEG_Y, 4.0, pworld::layer::WORLD, None);
                            eprintln!("drawn terrain miss at {p:?}, analytic {:.4}, nearby physical height {:?}, cut {:.3}, canopies {}",
                                collision.floor_y(p.x, p.z), near.map(|h| h.point.y), cut.floor,
                                roads.terrain_cuts().iter().filter(|c| c.canopy && c.contains(p.x, p.z)).count());
                            eprintln!("triangle {:?}, projected area {:.8} m²", [a, b, c], (b - a).cross(c - a).y * 0.5);
                        }
                    }
                    samples += 1;
                }
            }
        }
        assert_eq!(misses, 0, "{misses}/{samples} drawn terrain centres lack support{missed}");
        assert!(samples > 10, "expected drawn triangles in the open cuts, found {samples}");
        let area = if citywide { "Citywide" } else { "Presidio" };
        println!("{area} drawn terrain: {samples} supported triangle centres, maximum {worst:.4} m height error");
    }

    #[test]
    fn furnished_variant_reaches_bed_and_top_floor() {
        check_beaver_walk(true, false, false, false, false);
    }

    #[test]
    fn weathered_variant_keeps_the_entry_and_stairs_clear() {
        check_beaver_walk(true, true, false, false, false);
    }

    #[test]
    fn sewn_furniture_keeps_the_door_and_upstairs_route_clear() {
        check_beaver_walk(true, true, true, false, false);
    }

    #[test]
    fn photo_terrace_keeps_the_door_bed_and_stairs_reachable() {
        check_beaver_walk(true, true, true, true, false);
    }

    #[test]
    fn play_allows_hosted_shot_controls_without_entering_bench_mode() {
        for switches in [
            ["--sync-capture", "--capture-lock"],
            ["--no-sync-capture", "--no-capture-lock"],
        ] {
            let input = ["--play", switches[0], switches[1]].map(str::to_owned);
            let (_, opts, _) = parse_full(&input).unwrap();
            assert!(!opts.bench);
            assert!(opts.render);
        }
    }

    /// `--play` accepts the underwater light-and-effects switches (eo-render reads them).
    #[test]
    fn play_accepts_the_underwater_effect_switches() {
        for name in eo_render::water::UNDERWATER_FX_SWITCHES.iter().chain(eo_render::water::UNDERWATER_FX_OPT_IN) {
            assert!(parse(&[name.to_string()]).is_ok(), "{name}");
        }
    }

    /// `--play` accepts the street layout fixes' switches and the kit and props gates', in
    /// both forms (eo-street, eo-kit and eo-props read them before any world is built).
    #[test]
    fn play_accepts_the_street_layout_switches() {
        for name in [
            "pad-cap-hull",
            "far-walk-yield",
            "streetscape-level-sections",
            "streetscape-close-kerbs",
            "streetscape-apron-ownership",
            "streetscape-verge-banks",
            "streetscape-paint-over",
            "kit-wall-feet",
            "signal-corridor-finishes",
            "fit-name-blades",
            "sign-art-fallback",
        ] {
            for flag in [format!("--{name}"), format!("--no-{name}")] {
                assert!(parse(&[flag.clone()]).is_ok(), "{flag}");
            }
        }
    }

    /// `--play` accepts the walk's opt-in surface switches, both ways (eo-app models.rs reads them).
    #[test]
    fn play_accepts_the_walk_surface_switches() {
        for name in [
            "--slab-pours",
            "--no-slab-pours",
            "--lane-wear",
            "--no-lane-wear",
            "--walk-chroma",
            "--no-walk-chroma",
            "--brick-tone",
            "--no-brick-tone",
            "--market-corridor-look",
            "--no-market-corridor-look",
        ] {
            assert!(parse(&[name.to_string()]).is_ok(), "{name}");
        }
        // Reset global toggle after test parsing.
        eo_landmarks::features::set_market_corridor_look(false);
        eo_render::street_pbr::set_market_corridor_look(false);
    }

    /// `--connect` accepts the underwater light-and-effects switches too (render-only).
    #[test]
    fn connect_accepts_the_underwater_effect_switches() {
        for name in eo_render::water::UNDERWATER_FX_SWITCHES.iter().chain(eo_render::water::UNDERWATER_FX_OPT_IN) {
            let raw: Vec<String> = ["--connect", "local", name].iter().map(|s| s.to_string()).collect();
            assert!(crate::net::parse_connect_for_test(&raw).is_ok(), "{name}");
        }
    }

    #[test]
    fn blender_bedroom_reads_its_cut_pattern_and_directional_light() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        use eo_render::scene::{BEDROOM_LIGHT_BIT, CUT_COTTON_BIT};
        let (args, _) = parse(&["--house-blender-bedroom".to_owned()]).unwrap();
        let mut args = args;
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        let world = load_world(&args).unwrap();
        let cotton = world.scene.objects.iter().find(|p| p.kind & CUT_COTTON_BIT != 0)
            .expect("expected the cut cotton surface");
        assert_ne!(cotton.kind & BEDROOM_LIGHT_BIT, 0);
        let start = cotton.first_index as usize;
        let coords: std::collections::BTreeSet<_> = world.scene.indices[start..start+cotton.index_count as usize]
            .iter().map(|&i| world.scene.vertices[(cotton.base_vertex as i64+i64::from(i)) as usize].color >> 16)
            .collect();
        assert!(coords.len() >= 8_000, "the cut coordinates must distinguish points across the cloth");
        assert!(coords.contains(&0) && coords.contains(&0xffff));
        let (off, _) = parse(&["--house-blender-bedroom".to_owned(), "--no-house-blender-bedroom".to_owned()]).unwrap();
        assert!(off.house_photo && !off.house_blender_bedroom);
    }

    #[test]
    fn dining_light_registers_the_two_pages_on_the_installed_floor() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        use eo_render::scene::{DINING_FLOOR_LIGHT_BIT, FLOOR_SCAN_BIT};
        let (mut args, _) = parse(&["--house-dining-light".into()]).unwrap();
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        let world = load_world(&args).unwrap();
        let floor = world.house.as_ref().unwrap().point(0.,0.,0.).y as f32;
        let boards: Vec<_> = world.scene.objects.iter().filter(|o| o.kind & DINING_FLOOR_LIGHT_BIT != 0).collect();
        assert!(!boards.is_empty());
        assert!(boards.iter().all(|o| o.kind & FLOOR_SCAN_BIT != 0 && o.min[1] <= floor + 0.04));
        let maps = crate::house::Finishes::load(&world.paths.repo_root, &args).unwrap();
        let lamp = &maps.yard_reflections.as_ref().unwrap().orm;
        let sky = &maps.atlas.orm;
        let res = eo_assets::kit::HIGH_RES;
        assert_eq!((lamp.len(),sky.len()),(4*res*res,4*res*res));
        // The neutral floor receives direct lamp light beside the table. The
        // tabletop blocks it at the centre. The kernel's origin is the street.
        let texel = |page: &[u8], x: f32, z: f32, channel: usize| {
            page[4*((z*res as f32/13.) as usize*res+(x*res as f32/7.) as usize)+channel]
        };
        assert!(texel(lamp,2.55,5.9,0) > texel(lamp,2.55,7.1,0));
        assert!(sky.chunks_exact(4).any(|t| t[0] > 5 && t[3] > 5));
        let (off, _) = parse(&["--house-dining-light".into(),"--no-house-dining-light".into()]).unwrap();
        assert!(off.house_photo && !off.house_dining_light);
        let original = crate::house::Finishes::load(&world.paths.repo_root, &off).unwrap();
        assert!(original.atlas.orm.iter().all(|&b| b==0));
        assert!(original.yard_reflections.unwrap().orm.iter().all(|&b| b==0));
    }

    #[test]
    fn table_survey_lights_the_board_and_place_settings_independently_of_the_floor() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        use eo_render::scene::{DINING_FLOOR_LIGHT_BIT, TABLE_BOARD_BIT, TABLE_LIGHT_BIT};
        let (mut args, _) = parse(&["--house-table-light".into()]).unwrap();
        assert!(args.house_photo && !args.house_downstairs_light && !args.house_dining_light);
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        let world = load_world(&args).unwrap();
        let marked: Vec<_> = world.scene.objects.iter().filter(|o| o.kind & TABLE_LIGHT_BIT != 0).collect();
        assert_eq!(marked.iter().filter(|o| o.kind & TABLE_BOARD_BIT != 0).count(), 4);
        // Cups and cabinetry share the porcelain draw. Its bounds extend
        // well beyond the table although some of its vertices sit on the wood.
        assert!(marked.iter().any(|o| (glam::Vec3::from(o.max) - glam::Vec3::from(o.min)).length() > 4.0));
        assert!(world.scene.objects.iter().all(|o| o.kind & DINING_FLOOR_LIGHT_BIT == 0));
        let house = world.house.as_ref().unwrap();
        assert!((house.table_light()[0][3] - 0.75).abs() < 0.0001);
        assert!(house.dining_lamp().is_some());

        args.house_downstairs_light = true;
        let atlas = |args: &Args| crate::house::Finishes::load(&world.paths.repo_root, args)
            .unwrap().street_reflections.unwrap().orm;
        let on = atlas(&args);
        args.house_table_light = false;
        let off = atlas(&args);
        let mut changed = 0;
        for (i, (a,b)) in on.chunks_exact(4).zip(off.chunks_exact(4)).enumerate() {
            if a != b {
                assert!(i % 512 >= 256 && i / 512 < 256);
                changed += 1;
            }
        }
        assert!(changed > 4096);
        let (disabled, _) = parse(&["--house-table-light".into(), "--no-house-table-light".into()]).unwrap();
        assert!(!disabled.house_table_light);
        args.house_table_light = true;
        args.interior_lighting = false;
        assert!(atlas(&args).iter().all(|&c| c == 0));
    }

    #[test]
    fn cut_face_material_and_edge_meters_preserve_the_place_settings_and_roughness() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        use eo_render::scene::{TABLE_BOARD_BIT, TABLE_LIGHT_BIT};
        let (mut args, _) = parse(&["--house-oak-finish".into(), "--house-table-light".into(),
            "--house-oak-joinery".into()]).unwrap();
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        let world = load_world(&args).unwrap();
        let house = world.house.as_ref().unwrap();
        let light = house.table_light();
        assert!((0.025..0.085).contains(&light[1][3]));
        let boards: Vec<_> = world.scene.objects.iter().filter(|o| o.kind & TABLE_BOARD_BIT != 0).collect();
        assert_eq!(boards.len(),4);
        assert!(boards.iter().all(|o| o.kind & TABLE_LIGHT_BIT != 0));
        let root = &world.paths.repo_root;
        let with = crate::house::Finishes::load(root, &args).unwrap();
        args.house_oak_joinery = false;
        let prior = crate::house::Finishes::load(root, &args).unwrap();
        let row = 512*4;
        assert_eq!(&with.floorboards.orm[..416*row], &prior.floorboards.orm[..416*row]);
        assert!(with.floorboards.orm.chunks_exact(4).zip(prior.floorboards.orm.chunks_exact(4))
            .all(|(a,b)| a[1] == b[1]));
        assert_ne!(&with.floorboards.orm[416*row..], &prior.floorboards.orm[416*row..]);
        let a = &with.street_reflections.as_ref().unwrap().orm;
        let b = &prior.street_reflections.as_ref().unwrap().orm;
        assert_eq!(&a[192*row..], &b[192*row..]);
        assert_eq!(&a[..26*row], &b[..26*row]);
        assert_eq!(&a[96*row..122*row], &b[96*row..122*row]);
        let (off, _) = parse(&["--house-oak-joinery".into(),"--no-house-oak-joinery".into()]).unwrap();
        assert!(!off.house_oak_joinery && !off.house_table_light);
    }

    #[test]
    fn ground_floor_reflections_upload_the_survey_on_its_four_board_materials() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        use eo_render::scene::{FLOOR_REFLECTION_BIT, WAXED_BOARD_BIT};
        let (mut args, _) = parse(&["--house-floor-reflections".into(), "--house-oak-finish".into()]).unwrap();
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        let world = load_world(&args).unwrap();
        let boards: Vec<_> = world.scene.objects.iter().filter(|o| o.kind & FLOOR_REFLECTION_BIT != 0).collect();
        assert_eq!(boards.len(), 4);
        let floor = world.house.as_ref().unwrap().point(0.,0.,0.).y as f32;
        for o in boards {
            assert_ne!(o.kind & WAXED_BOARD_BIT, 0);
            assert!(o.min[1] <= floor && o.max[1] >= floor);
            let start = o.first_index as usize;
            let cells = &world.scene.indices[start..start + o.index_count as usize];
            let mut rows = std::collections::BTreeSet::new();
            for &i in cells {
                let vertex = world.scene.vertices[(o.base_vertex as i64 + i64::from(i)) as usize];
                if (vertex.pos[1] - floor).abs() > 0.04 { continue; }
                let v = (vertex.color >> 16) as f32 / 65535.;
                let strip = 8. * v;
                assert!((0.06..=0.94).contains(&strip.fract()));
                rows.insert(strip as usize);
            }
            assert_eq!(rows.len(), 8);
        }
        let root = &world.paths.repo_root;
        let maps = crate::house::Finishes::load(root, &args).unwrap().into_maps();
        assert_eq!(world.house_layer_count as usize, maps.len());
        let survey = &maps[maps.len()-5].orm;
        assert!(survey.chunks_exact(4).any(|p| p[2] > p[0] && p[2] > 100));
        args.house_floor_reflections = false;
        let previous = crate::house::Finishes::load(root, &args).unwrap().into_maps();
        assert_eq!(previous.len()+1, maps.len());
        for (a, b) in maps.iter().rev().take(4).zip(previous.iter().rev()) {
            assert_eq!(a.orm, b.orm);
        }
        let (disabled, _) = parse(&["--house-floor-reflections".into(),"--no-house-floor-reflections".into()]).unwrap();
        assert!(!disabled.house_floor_reflections && disabled.house_photo);
    }

    #[test]
    fn oak_reflections_keep_the_original_roughness_and_only_mark_the_four_boards() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        use eo_render::scene::{OAK_FINISH_BIT, TABLE_BOARD_BIT};
        let (mut args, _) = parse(&["--house-oak-finish".into()]).unwrap();
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        assert!(args.house_photo && !args.house_table_light && !args.house_dining_light);
        let world = load_world(&args).unwrap();
        let oak: Vec<_> = world.scene.objects.iter().filter(|o| o.kind & OAK_FINISH_BIT != 0).collect();
        assert_eq!(oak.len(), 4);
        assert!(oak.iter().all(|o| o.kind & TABLE_BOARD_BIT != 0));
        let [bounds, material, extent] = world.house.as_ref().unwrap().oak_finish();
        assert!(extent[0] < bounds[0] && extent[3] > bounds[3]);
        assert!(bounds[2] > bounds[0] && bounds[3] > bounds[1]);
        for (measured, expected) in material.into_iter().zip([1., 0.15, 0.36, 0.04]) {
            assert!((measured-expected).abs() < 0.0001);
        }
        let atlas = |args: &Args| crate::house::Finishes::load(&world.paths.repo_root, args).unwrap().floorboards.orm;
        let on = atlas(&args);
        let (disabled, _) = parse(&["--house-oak-finish".into(), "--no-house-oak-finish".into()]).unwrap();
        assert!(!disabled.house_oak_finish);
        let old = atlas(&disabled);
        assert!(on.chunks_exact(4).zip(old.chunks_exact(4)).all(|(a,b)| a[1] == b[1]));
        assert!(on.chunks_exact(4).take(512*224).filter(|p| p[0] > 8).count() > 4096);
        args.interior_lighting = false;
        assert_eq!(atlas(&args), old);
    }

    #[test]
    fn furnished_floors_share_separate_rows_in_the_light_atlas() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        use eo_render::scene::{DOWNSTAIRS_LIGHT_BIT, ENCLOSURE_TRANSFER_BIT};
        let (mut args, _) = parse(&["--house-downstairs-light".into(), "--house-blender-bedroom".into()]).unwrap();
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        let world = load_world(&args).unwrap();
        let mut marked = world.scene.objects.iter().filter(|o| o.kind & DOWNSTAIRS_LIGHT_BIT != 0).peekable();
        assert!(marked.peek().is_some());
        assert!(marked.all(|o| o.kind & ENCLOSURE_TRANSFER_BIT != 0));
        let rows = |args: &Args| {
            crate::house::Finishes::load(&world.paths.repo_root, args).unwrap()
                .street_reflections.unwrap().orm
        };
        let both = rows(&args);
        let half = both.len() / 2;
        args.house_downstairs_light = false;
        let upstairs = rows(&args);
        assert_eq!(&both[..half], &upstairs[..half]);
        assert!(both[half..].chunks_exact(4).any(|c| c[0] > 8 && c[1] > 8));
        assert!(!upstairs[half..].chunks_exact(4).any(|c| c[..3] != [0; 3]));
        args.house_downstairs_light = true;
        args.house_blender_bedroom = false;
        let ground = rows(&args);
        assert_eq!(&both[half..], &ground[half..]);
        assert!(ground[..half].iter().all(|&c| c == 0));
        args.interior_lighting = false;
        assert!(rows(&args).iter().all(|&c| c == 0));
        let (off, _) = parse(&["--house-downstairs-light".into(), "--no-house-downstairs-light".into()]).unwrap();
        assert!(off.house_photo && !off.house_downstairs_light);
    }

    #[test]
    fn mission_roof_replaces_only_the_high_clay_and_packs_its_firing_patches() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        use eo_render::scene::LOCAL_UV_SCAN_BIT;
        let (mut args, _) = parse(&["--house-mission-roof".into()]).unwrap();
        args.kit = false;
        args.models = false;
        args.landmarks = false;
        let world = load_world(&args).unwrap();
        let floor = world.house.as_ref().unwrap().point(0., 0., 0.).y as f32;
        let names = &world.authored.materials.names;
        let roof = world.scene.objects.iter().find(|o|
            names.get(o.material as usize).is_some_and(|s| s.ends_with("/mission-roof-clay"))
        ).expect("expected the installed clay roof");
        assert!(roof.min[1] > floor + 9.8 && roof.max[1] < floor + 11.5);
        assert_ne!(roof.kind & LOCAL_UV_SCAN_BIT, 0);
        let start = roof.first_index as usize;
        let cells: std::collections::BTreeSet<_> = world.scene.indices[start..start+roof.index_count as usize]
            .iter().map(|&i| {
                let v = world.scene.vertices[(roof.base_vertex as i64+i64::from(i)) as usize];
                ((v.color >> 22) & 3, v.color >> 30)
            }).collect();
        assert_eq!(cells.len(), 16, "all fired clay samples must reach the renderer");
        let old: Vec<_> = world.scene.objects.iter().filter(|o|
            names.get(o.material as usize).is_some_and(|s| s.contains("/fired-clay@"))
        ).collect();
        assert!(!old.is_empty() && old.iter().all(|o| o.max[1] < floor + 4.0),
                "the original porch awning must survive on its own");
        let (disabled, _) = parse(&["--house-mission-roof".into(), "--no-house-mission-roof".into()]).unwrap();
        assert!(disabled.house_photo && !disabled.house_mission_roof);
    }

    #[test]
    fn fitted_dining_is_walkable_from_the_closed_door_to_the_bed_and_kitchen() {
        check_beaver_walk(true, true, true, true, true);
        let (off, _) = parse(&["--house-fitted-dining".into(),"--no-house-fitted-dining".into()]).unwrap();
        assert!(off.house_photo && !off.house_fitted_dining);
    }

    #[test]
    fn fired_stoop_follows_installed_grade_with_its_own_materials() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        for enabled in [false, true] {
            let mut flags=vec!["--house-fired-stoop".into()];
            if !enabled { flags.push("--no-house-fired-stoop".into()); }
            let (mut args,_)=parse(&flags).unwrap();
            args.kit=false;
            args.models=false;
            args.agents=false;
            let world=load_world(&args).unwrap();
            let house=world.house.as_ref().unwrap();
            let table=&world.authored.materials;
            let installed: Vec<_>=world.scene.objects.iter().filter(|o|
                table.names[o.material as usize].starts_with("21-beaver-fitted/Entrance/")).collect();
            assert_eq!(installed.is_empty(), !enabled);
            if enabled {
                let materials: std::collections::BTreeSet<_> = installed.iter().map(|o|o.material).collect();
                assert_eq!(materials.len(),2);
                assert!(materials.iter().all(|s|table.gpu[*s as usize].layer>=0));
                assert!(installed.iter().all(|o|o.kind & eo_render::scene::FITTED_ROOM_BIT != 0));
                let (_, door) = collision_world(&world, 2, false).unwrap();
                assert!(door.unwrap().is_shut());
                let origin = house.point(5.95,0.,0.);
                let depths: Vec<_>=installed.iter().map(|o|o.min[1] as f64-origin.y).collect();
                assert!(depths.iter().any(|h|h.abs()<0.04) && depths.iter().any(|h|*h < -0.5));
            }
        }
    }

    #[test]
    fn porch_switch_uses_the_emitting_shade_and_its_own_atlas_layer() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        for (walls, enabled) in [(false, true), (true, true), (true, false)] {
            let mut flags = ["--house-porch-lamp", "--house-street-garden", "--no-interior-lighting"]
                .map(str::to_owned).to_vec();
            if walls { flags.push("--house-wall-daylight".into()); }
            if !enabled { flags.push("--no-house-porch-lamp".into()); }
            let (mut args, _) = parse(&flags).unwrap();
            args.kit = false;
            args.models = false;
            args.agents = false;
            args.props = false;
            let world = load_world(&args).unwrap();
            let house = world.house.as_ref().unwrap();
            let table = &world.authored.materials;
            let light = house.porch_light(world.house_first_layer());
            let shade = table.names.iter().position(|n| n == "21-beaver/opal-porch-lamp");
            assert_eq!(light.is_some(), enabled);
            assert_eq!(shade.is_some(), enabled);
            if let (Some(field), Some(id)) = (light, shade) {
                let [r,g,b,_] = table.gpu[id].emissive;
                assert!(r > g && g > b && b > 1.);
                assert!(world.scene.objects.iter().any(|o| o.material == id as u32));
                let slot = field[1][3] as usize;
                if let Some(wall) = house.wall_daylight_layer {
                    assert_eq!(world.house_first_layer() + wall + 1, slot);
                }
                assert!(table.names.iter().zip(&table.gpu)
                    .filter(|(n,_)| n.starts_with("21-beaver-fitted/Street garden/"))
                    .all(|(_, material)| material.layer > slot as i32));
                assert!(field[5][3] > 2. && field[6][2] > 0.75);
                assert_eq!(field[6][3], 0.);
            }
        }
    }

    #[test]
    fn window_scene_follows_the_photo_house_and_glazing_switches() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        for (flags, expected) in [
            (vec!["--house-window-optics"], true),
            (vec!["--house-photo", "--house-window-optics", "--no-house-glazing"], false),
            (vec!["--house-photo", "--house-window-optics", "--no-house-window-optics"], false),
            (vec!["--house-joinery-light", "--no-house-glazing"], true),
            (vec!["--house-joinery-light", "--no-house-joinery-light"], false),
            (vec!["--house-window-optics", "--house-joinery-light", "--no-house-window-optics"], true),
        ] {
            let (mut args, _) = parse(&flags.iter().map(|v| v.to_string()).collect::<Vec<_>>()).unwrap();
            args.kit = false;
            args.models = false;
            args.agents = false;
            args.props = false;
            let world = load_world(&args).unwrap();
            assert_eq!(world.house.unwrap().window_optics.is_some(), expected);
        }
    }

    #[test]
    fn plaster_survey_keeps_the_fitted_atlases_and_camera_independent() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        for (walls, camera) in [(true,false),(false,true),(true,true),(false,false)] {
            let mut flags = ["--house-wall-daylight","--house-site-camera","--blender-camera",
                "--house-front-daylight","--house-fitted-dining","--no-interior-lighting"]
                .map(str::to_owned).to_vec();
            if !walls { flags.push("--no-house-wall-daylight".into()); }
            if !camera { flags.push("--no-house-site-camera".into()); }
            let (mut args, _) = parse(&flags).unwrap();
            args.kit = false;
            args.models = false;
            args.agents = false;
            args.props = false;
            let world = load_world(&args).unwrap();
            let house = world.house.as_ref().unwrap();
            assert_eq!(house.site_camera().is_some(),camera);
            assert!(house.interior_meter().is_none());
            assert_eq!(house.wall_daylight_layer.is_some(),walls);
            let table = &world.authored.materials;
            let mut marked = 0;
            for o in &world.scene.objects {
                if o.kind & eo_render::scene::WALL_DAYLIGHT_BIT == 0 { continue; }
                marked += 1;
                let name = &table.names[o.material as usize];
                assert!(["painted-stucco@", "float-finish-stucco@", "lime-plaster@", "painted-white@"].iter().any(|f| name.contains(f)), "{name}");
            }
            assert_eq!(marked>0,walls);
            if let Some(slot) = house.wall_daylight_layer {
                let layer = (world.house_first_layer() + slot) as i32;
                assert!(table.names.iter().zip(&table.gpu).filter(|(n,_)| n.starts_with("21-beaver-fitted/Street garden/")).all(|(_,m)| m.layer>layer));
            }
        }
    }

    #[test]
    fn exterior_daylight_reaches_only_the_fitted_bed_and_survives_disabled_room_light() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        for (enabled, room_light) in [(false, true), (true, false)] {
            let mut flags = vec!["--house-front-daylight".to_owned()];
            if !enabled {
                flags.push("--no-house-front-daylight".into());
            }
            let (mut args, _) = parse(&flags).unwrap();
            assert!(args.house_street_garden);
            assert_eq!(args.house_front_daylight, enabled);
            args.kit = false;
            args.models = false;
            args.landmarks = false;
            args.interior_lighting = room_light;
            let world = load_world(&args).unwrap();
            let house = world.house.as_ref().unwrap();
            assert_eq!(house.front_daylight.is_some(), enabled);
            if !room_light {
                assert!(house.interior_meter().is_none());
            }
            let local = house.parcel_to_world().inverse().transform_point3(house.point(2.62, 0.4, -1.78).as_vec3());
            assert!(local.distance(glam::Vec3::new(2.62, 0.4, -1.78)) < 0.001);
            let table = &world.authored.materials;
            let mut marked = 0;
            for obj in &world.scene.objects {
                let idx = obj.material as usize;
                let surveyed = table.names[idx].starts_with("21-beaver-fitted/Street garden/");
                let receives = table.gpu[idx].flags & eo_render::authored::F_FRONT_DAYLIGHT != 0;
                assert_eq!(receives, surveyed && enabled);
                marked += usize::from(receives);
            }
            assert_eq!(marked, if enabled { 3 } else { 0 });
        }
    }

    #[test]
    fn street_garden_preserves_the_entry_and_the_fitted_room_maps() {
        check_street_garden(&[]);
    }

    #[test]
    fn fitted_maps_follow_the_house_items_and_front_fittings() {
        crate::switch_census::isolated_test("play::house_tests::fitted_maps_follow_the_house_items_and_front_fittings", || {
            check_street_garden(&["--enterable-houses", "--house-plans", "--front-fittings"]);
        });
    }

    fn check_street_garden(extra: &[&str]) {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        let common = [
            "--house-window-linen",
            "--house-fitted-finishes",
            "--house-floor-reflections",
            "--house-mission-roof",
        ];
        let mut control = None;
        for enabled in [false, true] {
            let mut flags = common.map(String::from).to_vec();
            flags.extend(extra.iter().copied().map(String::from));
            flags.push("--house-street-garden".into());
            if !enabled {
                flags.push("--no-house-street-garden".into());
            }
            let (mut args, _) = parse(&flags).unwrap();
            assert_eq!(args.house_street_garden, enabled);
            args.kit = false;
            args.landmarks = false;
            args.models = false;
            let world = load_world(&args).unwrap();
            let house = world.house.as_ref().unwrap();
            let table = &world.authored.materials;
            if !extra.is_empty() {
                let pack = eo_data::external::HOUSEHOLD_ITEMS;
                if pack.installed(std::env::var_os(pack.env), Some(&world.paths.repo_root)).is_some() {
                    assert!(world.hero_uv0_layer_count > 0, "no item texture layers installed before the house");
                    assert!(world.house_first_layer() > table.layers.len());
                } else {
                    assert_eq!(world.hero_uv0_layer_count, 0, "missing models reserved texture layers");
                    assert!(world.fittings_uv4k.is_empty());
                }
            }
            let name = |o: &eo_render::scene::GpuObject| table.names[o.material as usize].as_str();
            let old = world
                .scene
                .objects
                .iter()
                .filter(|o| name(o).contains("agave-leaf@"))
                .count();
            assert_eq!(old > 0, !enabled);
            let garden: Vec<_> = world
                .scene
                .objects
                .iter()
                .filter(|o| name(o).starts_with("21-beaver-fitted/Street garden/"))
                .collect();
            assert_eq!(garden.len(), if enabled { 3 } else { 0 });
            let maps = crate::house::Finishes::load(&world.paths.repo_root, &args)
                .unwrap()
                .into_maps();
            assert_eq!(world.house_layer_count as usize, maps.len());
            let bound = |o: &eo_render::scene::GpuObject| {
                let layer = usize::try_from(table.gpu[o.material as usize].layer).unwrap();
                let page = layer.checked_sub(world.house_first_layer()).expect("house material bound before its maps");
                assert!(page < maps.len(), "house material bound past its maps");
                page
            };
            let blind = world
                .scene
                .objects
                .iter()
                .find(|o| name(o).ends_with("/Sun-filtering plainweave flax"))
                .unwrap();
            let stable = (
                house.entry_position(),
                house.lowest_tread_corners(),
                maps[bound(blind)].albedo.clone(),
                maps[maps.len() - 6].albedo.clone(),
            );
            if let Some(prior) = &control {
                assert_eq!(&stable, prior);
            } else {
                control = Some(stable);
                continue;
            }
            for o in garden {
                assert_ne!(o.kind & eo_render::scene::FITTED_ROOM_BIT, 0);
                assert_eq!(o.kind & eo_render::scene::DOWNSTAIRS_LIGHT_BIT, 0);
                let page = &maps[bound(o)];
                assert!(
                    page.normal
                        .chunks_exact(4)
                        .any(|p| p[2] > 190 && p[1] != 128)
                );
                let begin = o.first_index as usize;
                let contact = world.scene.indices[begin..begin + o.index_count as usize]
                    .iter()
                    .map(|&index| {
                        (world.scene.vertices[(o.base_vertex as i64 + i64::from(index)) as usize]
                            .normal
                            >> 24) as i8
                    });
                assert!(contact.clone().any(|v| v < -25));
                assert!(contact.clone().any(|v| v > -5));
            }
        }
        let (standalone, _) = parse(&["--house-street-garden".into()]).unwrap();
        assert!(standalone.house_photo && !standalone.house_fitted_dining);
    }

    #[test]
    fn fitted_window_replaces_one_blind_and_binds_both_cloth_faces() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        for (lighting, enabled) in [(true, true), (false, true), (true, false)] {
            let mut flags = vec!["--house-window-linen".to_owned(), "--house-fitted-finishes".to_owned(), "--house-kitchen-light".to_owned()];
            if !enabled { flags.push("--no-house-window-linen".to_owned()); }
            let (mut args, _) = parse(&flags).unwrap();
            args.interior_lighting = lighting;
            args.kit = false;
            args.landmarks = false;
            args.models = false;
            let world = load_world(&args).unwrap();
            let table = &world.authored.materials;
            let material_name = |obj: &eo_render::scene::GpuObject| table.names[obj.material as usize].as_str();
            let old = world.scene.objects.iter().filter(|o| material_name(o).ends_with("/Unbleached translucent Roman blind")).count();
            let installed: Vec<_> = world.scene.objects.iter().filter(|o|material_name(o).starts_with("21-beaver-fitted/Window/")).collect();
            assert_eq!(old,usize::from(!enabled));
            assert_eq!(installed.len(),if enabled {4} else {0});
            if !enabled { continue; }
            let cloth = installed.iter().find(|o|material_name(o).ends_with("/Sun-filtering plainweave flax")).unwrap();
            let mat = table.gpu[cloth.material as usize];
            assert_eq!(mat.flags,0);
            assert_eq!(mat.thin_absorption,if lighting {-1.} else {0.});
            if lighting {
                let pages = crate::house::Finishes::load(&world.paths.repo_root,&args).unwrap().into_maps();
                assert_eq!(world.house_layer_count as usize, pages.len());
                let i = usize::try_from(mat.layer).unwrap().checked_sub(world.house_first_layer()).unwrap();
                let maps = &pages[i];
                // Each face carries eight different light sources, and the third
                // image is neutral-centred yarn detail. A kit layer is invalid here.
                assert_ne!(maps.albedo,maps.normal);
                assert!(maps.albedo.chunks_exact(maps.albedo.len()/8).all(|row|row.chunks_exact(4).any(|v| v[0] > 10)));
                assert!(mat.base[0] > 9. && mat.base[2] < -2. && mat.base[3] >= 0.99);
                let arclengths: std::collections::BTreeSet<_> = maps.orm.chunks_exact(4).map(|p| u16::from_be_bytes([p[1],p[2]])).collect();
                assert!(arclengths.len() > 1024);
            } else {
                assert_eq!(mat.layer,-1);
            }
        }
    }

    #[test]
    fn fitted_kitchen_light_binds_the_tile_wall_and_both_sides_of_the_pendant() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        for (switches, kitchen, dining) in [
            (vec!["--house-kitchen-light"], true, false),
            (vec!["--house-kitchen-light", "--house-fitted-finishes"], true, true),
            (vec!["--house-fitted-finishes", "--house-kitchen-light", "--no-house-kitchen-light"], false, true),
        ] {
            let flags: Vec<_> = switches.into_iter().map(String::from).collect();
            let (mut args, _) = parse(&flags).unwrap();
            assert!(args.house_fitted_dining);
            assert_eq!((args.house_kitchen_light, args.house_fitted_finishes), (kitchen, dining));
            args.kit = false;
            args.landmarks = false;
            args.models = false;
            let world = load_world(&args).unwrap();
            let table = &world.authored.materials;
            let material = |name: &str| {
                let name = format!("21-beaver-fitted/{name}");
                table.gpu[table.names.iter().position(|s| s == &name).unwrap()]
            };
            let tile = material("Warm white glazed kitchen tile 1");
            let shade = material("Black stove enamel");
            let lining = material("Cream vitreous reflector");
            let bowl = material("Fired sage ash glaze");
            assert_eq!(tile.thin_absorption, if kitchen { 8. } else { 0. });
            assert_eq!(shade.thin_absorption, if kitchen { 6. } else { 0. });
            assert_eq!(lining.thin_absorption, if kitchen { 7. } else { 0. });
            assert_eq!(bowl.thin_absorption, if dining { 2. } else { 0. });
            let frame = world.house.as_ref().unwrap().kitchen_frame();
            if kitchen {
                assert_eq!(tile.params[3], shade.params[3]);
                assert_eq!(tile.params[3], lining.params[3]);
                if dining { assert_eq!(tile.params[3], bowl.params[3] + 1.); }
                let [along, across, heights, low, high] = frame;
                assert!(low[0] < high[0]);
                let oak = material("Chopping board oak");
                assert_eq!(material("oiled-oak@ae906f").layer, -1);
                assert_eq!(oak.thin_absorption, 13.);
                assert_eq!(oak.layer, tile.params[3] as i32 + 1);
                assert_eq!(oak.base, [1.; 4]);
                assert!(along[2] < 0. && across[0] < 0. && heights[2] < heights[0]
                    && heights[0] < heights[1] && heights[1] < heights[3]);
            } else {
                assert_eq!(frame, [[0.; 4]; 5]);
            }
        }
    }

    #[test]
    fn fitted_finishes_bind_the_registered_coats_and_restore_the_prior_room() {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        let (mut args, _) = parse(&["--house-fitted-finishes".into()]).unwrap();
        assert!(args.house_fitted_dining && args.house_fitted_finishes);
        args.kit = false;
        args.landmarks = false;
        args.models = false;
        let world = load_world(&args).unwrap();
        let table = &world.authored.materials;
        let find = |name: &str| {
            let i = table.names.iter().position(|s| s == name).unwrap();
            table.gpu[i]
        };
        let glaze = find("21-beaver-fitted/Fired sage ash glaze");
        let rail = find("21-beaver-fitted/Waxed walnut stair handrail");
        assert_eq!(rail.thin_absorption, 1.);
        assert_eq!(glaze.thin_absorption, 2.);
        assert!((rail.emissive[3] - 0.24).abs() < 1e-5 && (rail.rough_flatten - 0.19).abs() < 1e-5);
        assert!((glaze.emissive[3] - 0.32).abs() < 1e-5);
        assert_eq!(rail.params[3], glaze.params[3]);
        let linen = find("21-beaver-fitted/Laundered flax with woven indigo borders");
        assert_eq!(linen.thin_absorption, 5.);
        assert_eq!(linen.params[3], glaze.params[3]);
        let [bounds, heights] = world.house.as_ref().unwrap().fitted_finish();
        assert!(
            bounds[0] < bounds[2]
                && bounds[1] < bounds[3]
                && heights[0] < heights[1]
                && heights[1] < heights[2]
        );
        let (off, _) = parse(&[
            "--house-fitted-finishes".into(),
            "--no-house-fitted-finishes".into(),
        ])
        .unwrap();
        assert!(off.house_fitted_dining && !off.house_fitted_finishes);
    }

    fn check_beaver_walk(finishes: bool, patina: bool, furniture: bool, photo: bool, fitted: bool) {
        let _world = world_lock(); // (one whole-world load at a time: see world_lock)
        let mut args = base_args();
        args.house_finishes = finishes;
        args.house_patina = patina;
        args.house_furniture = furniture;
        args.house_photo = photo;
        args.house_fitted_dining = fitted;
        args.house_fired_stoop = fitted;
        args.house_photo_lod = photo;
        args.beaver_house = true;
        args.kit = false;
        args.landmarks = false;
        args.models = false;
        let mut world = load_world(&args).unwrap();
        let house = world.house.as_ref().unwrap();
        if photo {
            use eo_render::scene::{LOD_AUTHORED_DETAIL, TABLE_BOARD_BIT, THIN_FIBRE_BIT};
            let parts = &world.scene.objects;
            let boards: std::collections::BTreeSet<_> = parts.iter()
                .filter(|p| if fitted {
                    p.kind & eo_render::scene::FITTED_ROOM_BIT != 0 && world.authored.materials.names[p.material as usize].starts_with("21-beaver-fitted/Dining tabletop · plank")
                } else {p.kind & TABLE_BOARD_BIT != 0}).map(|p| p.material).collect();
            assert_eq!(boards.len(), 4, "every dining plank retains its grain mapping");
            assert!(parts.iter().any(|p| {
                let centre = (Vec3::from(p.min) + Vec3::from(p.max)) * 0.5;
                let yard = house.point(3., 0., 26.).as_vec3();
                p.kind & THIN_FIBRE_BIT != 0 && (centre - yard).length() < 11. && p.index_count > 30
            }), "expected planted meshes at courtyard grade");
            let reduced: Vec<_> = parts.iter().filter(|p| p.lod_role == LOD_AUTHORED_DETAIL).collect();
            assert!(reduced.iter().all(|p| p.far_index_count < p.index_count));
            assert!(reduced.iter().map(|p| p.index_count - p.far_index_count).sum::<u32>() > 100_000);
        }
        if patina {
            use eo_render::scene::{BLEND_BIT, FRONT_SASH_BIT};
            let panes: Vec<_> = world.scene.objects.iter().filter(|o| o.kind & FRONT_SASH_BIT != 0).collect();
            assert!(!panes.is_empty(), "the front windows lost their reflection");
            assert!(panes.iter().all(|o| o.kind & BLEND_BIT != 0), "glass must still transmit the furnished rooms");
        }
        let (mut cw, door) = collision_world(&world, 2, false).unwrap();
        let mut door = door.unwrap();
        assert!(door.is_shut());
        if furniture {
            let floor = house.point(2., 0., 5.);
            let mut resident = Player::new(floor, 0.);
            assert!((2. * resident.character.half_extent_y() - 1.80).abs() < 1e-6);
            for (crouch, height) in [(false, 1.70), (true, 1.10)] {
                resident.character.set_crouched(&cw, crouch);
                let view = player_view(&mut resident, &cw, &world, true, 1. / 60., 16. / 9.);
                assert!((view.eye.y - floor.y - height).abs() < 1e-5 && !view.body_visible);
            }
            assert!(!house.contains_feet(house.entry_position()));
        }
        let mut start = house.entry_position();
        if finishes {
            assert!(
                start.distance(house.point(5.95, 0., -3.3)) > 0.01,
                "private path must reach the mapped paving"
            );
            let ground = &world.street.as_ref().unwrap().world;
            for corner in house.lowest_tread_corners() {
                assert!(
                    corner.y > ground.surface_at(corner.x, corner.z, None) + 0.03,
                    "the hillside cuts the lowest tread"
                );
            }
        }
        cw.load_blocking(start, pworld::LOAD_RADIUS_M);
        start.y = cw.surface_y(start.x, start.z);
        if furniture {
            let origin = house.point(0., 0., 0.);
            let x_axis = (house.point(1., 0., 0.) - origin).normalize();
            let z_axis = x_axis.cross(DVec3::Y) * x_axis.cross(DVec3::Y).dot(house.point(0., 0., 1.) - origin).signum();
            // Collision probes are measured from the installed centre of each table.
            let dining = if fitted { house.point(3.137,0.,6.537) } else { house.point(2.375, 0., 7.575) + if photo {
                x_axis * 0.17 - z_axis * 0.70
            } else { DVec3::ZERO } };
            let table_axis = if fitted {
                (house.point(3.281,0.,7.555) - dining).normalize()
            } else if photo { -x_axis } else { z_axis };
            let near_chair = if photo { 1.053 } else { 1.233 };
            let kitchen = house.point(0.15, 0., 12.72);
            for (label, surface, height) in [
                ("dining table", dining, 0.75),
                ("chair seat", dining - table_axis * near_chair, 0.45),
                ("far chair seat", dining + table_axis * 1.327, 0.45),
                ("kitchen counter", kitchen + x_axis * 0.4 - z_axis * 0.24, 0.92),
                ("fridge", kitchen + x_axis * 1.50 - z_axis * 0.36, 1.8952),
            ] {
                let above = surface + DVec3::Y * (height + 0.10);
                let hit = cw.raycast(above, DVec3::NEG_Y, 0.2, pworld::layer::WORLD, None)
                    .unwrap_or_else(|| panic!("{label} has no collision at its authored height"));
                assert!((hit.distance - 0.10).abs() < 0.003, "{label} collider is at the wrong height");
            }
        }
        // Use the play window's controller and keyboard mapping for the
        // approach, including its acceleration, slope and step handling.
        let inside = house.point(5.95, 0., 1.05);
        let mut player = Player::new(start, house.entry_yaw());
        let mut raw = RawInput::default();
        raw.held.insert("KeyW".to_owned());
        let mut actions = ActionMap::default();
        for _ in 0..360 {
            let frame = actions.resolve(&mut raw, 1. / 60., false);
            player.advance(&mut cw, &StepInput::from_frame(&frame), 1. / 60.);
        }
        let mut body = player.character;
        assert!(
            body.feet().distance(inside) > 1.0,
            "walked through the shut front door"
        );
        raw.held.clear();
        raw.held.insert("KeyE".to_owned());
        assert!(
            actions
                .resolve(&mut raw, 1. / 60., false)
                .tapped(eo_player::input::Action::Interact)
        );
        assert!(
            door.toggle(body.feet()),
            "cannot operate the front door from the stoop: {:?}",
            body.feet()
        );
        for _ in 0..35 {
            door.advance(1. / 60., body.feet(), &mut cw);
            cw.physics.step();
        }
        let outside = house.point(5.89, 1.03, -0.35);
        let ray = house.point(5.89, 1.03, 0.65) - outside;
        assert!(
            cw.raycast(
                outside,
                ray.normalize(),
                ray.length(),
                pworld::layer::WORLD,
                None
            )
            .is_none(),
            "open leaf still blocks the opening"
        );
        if furniture {
            // Measure the installed opening at the player's shoulders and above the lintel.
            let across = (house.point(1., 0., 0.) - house.point(0., 0., 0.)).normalize();
            let clear = |offset, height| {
                let start = house.point(5.95, height, -0.35) + across * offset;
                cw.raycast(start, ray.normalize(), ray.length(), pworld::layer::WORLD, None)
                    .is_none()
            };
            assert!(clear(-0.42, 1.4) && clear(0.42, 1.4), "shoulders catch the open door");
            assert!(!clear(-0.53, 1.4) && !clear(0.53, 1.4), "missing fixed side returns");
            assert!(clear(0., 2.03) && !clear(0., 2.11), "door head clearance changed");
            // A whole standing character fits on level ground outside the shut leaf.
            let approach = (house.point(0., 0., 1.) - house.point(0., 0., 0.)).normalize();
            let shoulder = house.point(5.95, 1.4, -0.32);
            let ground = house.point(5.95, 0., -0.32);
            for travel in [0., 0.35, 0.70, 0.96] {
                let above = ground + approach * travel + DVec3::Y * 0.10;
                let hit = cw.raycast(above, DVec3::NEG_Y, 0.13, pworld::layer::WORLD, None)
                    .expect("missing entrance landing surface");
                assert!((hit.distance - 0.10).abs() < 0.015, "step in front of the latch");
            }
            let jamb = cw.raycast(shoulder - across * 0.54, approach, 1.2, pworld::layer::WORLD, None)
                .expect("missing fixed wall beside the leaf");
            assert!(jamb.distance >= 0.84, "player cannot stand inside the sheltered landing");
        }
        let mut walk = |x, z| {
            let target = house.point(x, 0.0, z);
            for _ in 0..1200 {
                let p = body.feet();
                let delta = glam::DVec2::new(target.x - p.x, target.z - p.z);
                if delta.length() < 0.035 {
                    return p;
                }
                let d = delta.clamp_length_max(0.033);
                body.step(&cw, d.x, d.y, true);
            }
            panic!("blocked at {:?} walking to ({x}, {z})", body.feet());
        };
        if fitted {
            // Walk from the entrance to the table, along the kitchen, to the window bench
            // and back around the chairs to the stair. Each point is in the native parcel.
            for (x,z) in [(5.95,1.30),(4.55,2.60),(4.28,4.20),(1.80,4.20),
                (1.80,6.64),(1.35,9.38),(1.35,11.53),(3.50,11.53),(4.36,9.23),
                (4.45,7.62),(4.55,5.20),(4.50,3.65),(5.95,2.10)] {
                let feet = walk(x,z);
                assert!((feet.y-house.point(x,0.,z).y).abs()<0.06,"climbed furniture on the fitted route");
            }
        } else if furniture {
            // Walk both aisles between the sideboard, the six chairs, and the stairs.
            for (x, z) in [(5.95, 1.3), (4.10, 1.3), (4.10, 5.60), (1.00, 5.60),
                           (1.00, 9.35), (4.10, 9.35), (4.10, 2.10), (5.95, 2.10)] {
                let feet = walk(x, z);
                assert!((feet.y - house.point(x, 0., z).y).abs() < 0.06, "stepped onto furniture in dining aisle");
            }
        }
        walk(5.95, 9.8);
        walk(3.35, 9.8);
        assert!(house.by_bed(walk(3.35, 10.8)));
        walk(4.15, 10.8);
        walk(4.15, 2.1);
        walk(5.95, 2.1);
        let loft = walk(5.95, 9.8);
        assert!(loft.y > house.wake_position().y + 2.5);
        walk(5.95, 2.1);
        walk(4.15, 2.1);
        walk(4.15, 9.8);
        walk(5.95, 9.8);
        let street = walk(5.95, -3.3);
        assert!((street.y - start.y).abs() < 0.3);
        assert!((cw.surface_below(loft.x, loft.z, loft.y + 0.2) - loft.y).abs() < 0.05,
            "level queries must find the same upstairs floor the walker stood on");
        // The open knob is on the inside. A resident can close the door,
        // it then blocks the opening, and either side can operate it again.
        let resident = house.point(5.24, 0., 1.42);
        assert!(door.toggle(resident));
        let in_swing = house.point(5.91, 0., 0.93);
        for _ in 0..12 {
            door.advance(0.1, in_swing, &mut cw);
            cw.physics.step();
        }
        assert!(
            !door.is_shut(),
            "the door closed through a person standing in its swing"
        );
        for _ in 0..35 {
            door.advance(1. / 60., resident, &mut cw);
            cw.physics.step();
        }
        assert!(door.is_shut());
        assert!(
            cw.raycast(
                outside,
                ray.normalize(),
                ray.length(),
                pworld::layer::WORLD,
                None
            )
            .is_some(),
            "closed leaf no longer blocks the opening"
        );
        assert!(door.toggle(resident));
        assert!(
            !door.toggle(house.point(2., 6.7, 8.)),
            "door can be operated from another floor"
        );
    }
}

#[cfg(test)]
mod teleport_tests {
    use super::*;

    /// Stand still for 2 s; where the feet settle.
    fn settle(player: &mut Player, cw: &mut CollisionWorld) -> DVec3 {
        for _ in 0..120 {
            player.fixed_step(cw, &StepInput::default());
        }
        player.character.feet()
    }

    /// Fly mode's teleport (T) on the drawn city: a street, a car left behind,
    /// a flat roof, a camera inside that building, and the bay.
    #[test]
    fn a_teleport_lands_the_player_where_the_fly_camera_looks_down() {
        let _guard = house_tests::world_lock();
        // (`--play`: the interactive game's world, its swimmable sea included)
        let (mut args, _) = parse(&["--play".into(), "--no-landmark-access".into()]).unwrap();
        args.models = false;
        args.agents = false;
        args.kit = false;
        let world = load_world(&args).unwrap();
        assert!(world.marine_floor.is_some(), "the play world's sea");
        let (mut cw, _) = collision_world(&world, 2, false).unwrap();
        let s = crate::bench::spawn();
        let (sx, sz) = (f64::from(s[0]), f64::from(s[1]));
        let (mut player, _) = eo_net::game::spawn_player(&mut cw, sx, sz, 0.0, true);
        assert!(matches!(player.mode, Mode::Driving(0)), "the player starts in the car at the spawn");
        let car_before = player.position(&cw);

        // 1. A street 1.5 to 3 km away, the camera 40 m over it, driving: the player stands
        //    on the street, on foot, facing the camera's way; the car stays where it was.
        let (x, z) = world.city.roads.iter().filter(|r| !r.name.trim().is_empty())
            .flat_map(|r| r.points64.windows(2).map(|w| ((w[0][0] + w[1][0]) / 2.0, (w[0][1] + w[1][1]) / 2.0)))
            .find(|&(x, z)| (1500.0..3000.0).contains(&(x - sx).hypot(z - sz)))
            .expect("a named street 1.5-3 km from the spawn");
        cw.load_blocking(DVec3::new(x, world.elevation.ground(x, z), z), pworld::LOAD_RADIUS_M);
        let street_y = cw.arrival_y(x, z);
        let feet = crate::fly::landing(&mut cw, DVec3::new(x, street_y + 40.0, z)).expect("lands on the street");
        eprintln!("teleport street: ({x:.1}, {z:.1}) street {street_y:.2} landed {feet:.2}");
        assert!((feet.y - street_y).abs() < 0.3, "the street, not a roof or a canopy: {feet:?} vs {street_y}");
        crate::fly::teleport(&mut player, &mut cw, feet, 1.0);
        assert_eq!(player.mode, Mode::OnFoot);
        assert!((player.yaw - 1.0).abs() < 1e-9 && player.lift.is_none());
        let settled = settle(&mut player, &mut cw);
        eprintln!("teleport street: settled {settled:.2}");
        assert!(player.character.grounded && (settled - feet).length() < 0.15, "stands where it landed: {settled:?}");
        let car_after = player.vehicles[0].pose(&cw).0;
        assert!((car_after - car_before).length() < 3.0, "the car stays behind: {car_before:?} -> {car_after:?}");

        // 2. A flat roof: the camera 300 m over the downtown grid lands on the first flat roof met;
        //    a camera inside that building (2 m over its floor) is refused.
        let mut roof = None;
        'scan: for i in -8..=8 {
            for j in -8..=8 {
                let (x, z) = (sx + 40.0 * f64::from(i), sz + 40.0 * f64::from(j));
                let ground = world.elevation.ground(x, z);
                if let Ok(feet) = crate::fly::landing(&mut cw, DVec3::new(x, ground + 300.0, z))
                    && feet.y > ground + 10.0
                    && cw.raycast(feet + DVec3::Y * 0.5, DVec3::NEG_Y, 1.0, pworld::layer::WORLD | pworld::layer::STREET, None).is_some_and(|h| h.normal.y > 0.99)
                {
                    roof = Some((feet, ground));
                    break 'scan;
                }
            }
        }
        let (feet, ground) = roof.expect("a flat roof 10 m up within 320 m of the spawn");
        eprintln!("teleport roof: landed {feet:.2}, ground {ground:.2}");
        crate::fly::teleport(&mut player, &mut cw, feet, 0.0);
        let settled = settle(&mut player, &mut cw);
        assert!(player.character.grounded && (settled - feet).length() < 0.15, "stays on the roof: {settled:?}");
        let floor_y = cw.arrival_y(feet.x, feet.z);
        let inside = crate::fly::landing(&mut cw, DVec3::new(feet.x, floor_y + 2.0, feet.z));
        eprintln!("teleport inside the building: {inside:?}");
        assert!(inside.is_err(), "never inside a building: {inside:?}");

        // 3. The bay, north of the spawn: the player swims at the surface; with the camera
        //    4 m underwater, at the camera's depth.
        let (x, z, floor, surface) = (1..200)
            .map(|k| (sx, sz - 50.0 * f64::from(k)))
            .find_map(|(x, z)| cw.ground.water_column(x, z).filter(|(f, s)| s - f > 8.0).map(|(f, s)| (x, z, f, s)))
            .expect("water 8 m deep within 10 km north of the spawn");
        let feet = crate::fly::landing(&mut cw, DVec3::new(x, surface + 30.0, z)).expect("lands in the sea");
        eprintln!("teleport sea: ({x:.1}, {z:.1}) floor {floor:.2} surface {surface:.2} landed {feet:.2}");
        assert!((feet.y - (surface - crate::fly::SWIM_FEET_M)).abs() < 1e-9);
        crate::fly::teleport(&mut player, &mut cw, feet, 0.0);
        for _ in 0..60 {
            player.fixed_step(&mut cw, &StepInput::default());
        }
        assert!(player.is_swimming(&cw), "swims where it landed: {:?}", player.character.feet());
        let deep = crate::fly::landing(&mut cw, DVec3::new(x, surface - 4.0, z)).expect("lands underwater");
        assert!((deep.y - (surface - 4.0 - f64::from(crate::bench::EYE_HEIGHT_M))).abs() < 1e-6, "{deep:?}");

        // 4. The pause map's pin: 25 m off a street, the player stands on that street (or the
        //    nearest other walkable road), on its surface; out in the bay, the player swims.
        let walkable = |r: &eo_data::Road| !r.tunnel && !matches!(r.highway.as_str(), "motorway" | "motorway_link" | "trunk" | "trunk_link");
        let (road, p, _) = crate::fly::nearest_road(&world.city, sx + 600.0, sz, walkable).expect("a road near downtown");
        let pin = p + glam::DVec2::new(0.0, 25.0);
        let feet = crate::fly::map_landing(&mut cw, &world.city, pin.x, pin.y).expect("a map pin by a street lands");
        let (_, on, off) = crate::fly::nearest_road(&world.city, feet.x, feet.z, walkable).unwrap();
        eprintln!("teleport map pin: {} at {p:.1?}, pin {pin:.1?}, landed {feet:.2}, {off:.2} m off {on:.1?}", road.name);
        assert!(off < 0.5 && (feet.y - cw.arrival_y(feet.x, feet.z)).abs() < 0.3, "on the street's surface: {feet:?}");
        crate::fly::teleport(&mut player, &mut cw, feet, 0.0);
        let settled = settle(&mut player, &mut cw);
        assert!(player.character.grounded && (settled - feet).length() < 0.15, "stands where it landed: {settled:?}");
        let (x, z, surface) = (1..400)
            .map(|k| (sx, sz - 50.0 * f64::from(k)))
            .find_map(|(x, z)| {
                let far = crate::fly::nearest_road(&world.city, x, z, walkable).is_none_or(|(_, _, d)| d > 200.0);
                cw.ground.water_column(x, z).filter(|(f, s)| far && s - f > 8.0).map(|(_, s)| (x, z, s))
            })
            .expect("deep water 200 m from any road north of the spawn");
        let feet = crate::fly::map_landing(&mut cw, &world.city, x, z).expect("a map pin in the bay lands");
        eprintln!("teleport map pin in the bay: ({x:.1}, {z:.1}) landed {feet:.2}");
        assert!((feet - DVec3::new(x, surface - crate::fly::SWIM_FEET_M, z)).length() < 1e-9, "swims at the pin: {feet:?}");
    }

    /// The map's places (map_pois.rs `places`) on `--play`'s world: the landmarks it
    /// built and nothing it did not, and a teleport to each place (the map's own,
    /// `fly::map_landing`) stands the player on foot by it.
    #[test]
    fn every_map_place_of_the_play_world_is_built_there_and_lands() {
        let _guard = house_tests::world_lock();
        let (mut args, _) = parse(&["--play".into()]).unwrap();
        args.models = false;
        args.agents = false;
        args.kit = false;
        let world = load_world(&args).unwrap();
        let (mut cw, _) = collision_world(&world, 2, args.landmark_access).unwrap();
        let pins = crate::map_pois::places(&world, &args);
        let names: Vec<&str> = pins.iter().map(|p| p.name.as_str()).collect();
        eprintln!("map pins: {names:?}");
        for want in ["Golden Gate Bridge", "Bay Bridge (west span)", "Transamerica Pyramid", "Salesforce Tower", "Coit Tower", "Sutro Tower", "San Francisco City Hall", "Ferry Building", "Mission Dolores Park"] {
            assert!(names.contains(&want), "{want} is built in --play and pinned: {names:?}");
        }
        assert!(pins.iter().all(|p| p.kind == eo_ui::pins::PlaceKind::Landmark), "no fuel station here; the stations are the map's own marks");
        // Every pin is where its landmark stands: inside the box the renderer drew it in, or on its record;
        // its teleport aims at a street beside that box (or at its viewpoint: Coit Tower's is outside it too).
        let boxes = &world.landmarks.as_ref().expect("landmarks").boxes;
        for p in &pins {
            if let Some((id, lo, hi)) = boxes.iter().find(|(id, ..)| eo_landmarks::LandmarksJs::get().registry.get(id).is_some_and(|r| r.name == p.name)) {
                let inside = |q: [f32; 2]| (lo[0]..=hi[0]).contains(&q[0]) && (lo[2]..=hi[2]).contains(&q[1]);
                assert!(inside(p.at), "{id}: {:?} in {lo:?}..{hi:?}", p.at);
                assert!(!inside(p.go), "{id}: its teleport {:?} lands beside it, not on it", p.go);
            }
        }
        for p in &pins {
            let landed = crate::fly::map_landing(&mut cw, &world.city, f64::from(p.go[0]), f64::from(p.go[1]));
            eprintln!("map pin {}: at {:?} go {:?} -> {landed:.2?}", p.name, p.at, p.go);
            let feet = landed.unwrap_or_else(|why| panic!("{}: can't land at {:?}: {why}", p.name, p.go));
            assert!((feet.x - f64::from(p.go[0])).hypot(feet.z - f64::from(p.go[1])) <= crate::fly::MAP_SNAP_M + 0.5, "{}: lands by its spot", p.name);
            assert!((feet.x - f64::from(p.at[0])).hypot(feet.z - f64::from(p.at[1])) < 1500.0, "{}: lands by the place", p.name);
            // on its feet at street level: not swimming under a bridge, nor on a roof, a tower's deck or a
            // cable (over the ground, or over the water where the street stands on fill or a pier).
            let water = cw.ground.water_column(feet.x, feet.z).filter(|(floor, surface)| surface - floor > crate::fly::SWIM_DEPTH_M);
            assert!(water.is_none_or(|(_, surface)| feet.y > surface), "{}: lands on its feet, not swimming ({water:?})", p.name);
            let over = feet.y - water.map_or(f64::MIN, |(_, surface)| surface).max(cw.ground.ground_y(feet.x, feet.z));
            eprintln!("  {:.0} m from the place, {over:.2} m over the ground or water", (feet.x - f64::from(p.at[0])).hypot(feet.z - f64::from(p.at[1])));
            assert!(over.abs() < 3.0, "{}: stands at street level, not {over:.1} m over the ground or water", p.name);
        }
    }
}

#[cfg(test)]
mod play_defaults_tests {
    use super::*;

    #[test]
    fn play_installs_the_reported_lawn_and_traced_scenery_switches() {
        crate::switch_census::isolated_test("play::play_defaults_tests::play_installs_the_reported_lawn_and_traced_scenery_switches", || {
            use eo_render::{lawn_blades, rt_scene};
            let names = ["lawn-mask-threads", "rt-canopy", "rt-underground", "rt-emissive-bounce"];
            for enabled in [true, false, true] {
                let mut line = raw(&["--play", "--no-settings-apply"]);
                for name in names {
                    for on in [!enabled, enabled] {
                        line.push(if on { format!("--{name}") } else { format!("--no-{name}") });
                    }
                }
                let (args, _, _) = prepare_play(&line).unwrap();
                let report = crate::switch_census::activation::values(&args, &line);
                let actual = [lawn_blades::lawn_mask_threads(), rt_scene::rt_canopy(),
                    rt_scene::rt_underground(), rt_scene::rt_emissive_bounce()];
                for (name, value) in names.into_iter().zip(actual) {
                    assert_eq!(value, enabled, "{name}");
                    assert_eq!(report[name], value, "{name}");
                }
            }
        });
    }

    fn raw(flags: &[&str]) -> Vec<String> {
        flags.iter().map(|s| (*s).to_string()).collect()
    }

    /// Against a wall, a rail or in a crowd the lens comes within a hand's width of a head: at half a
    /// metre it cut it open and showed the eyes from behind.
    #[test]
    fn the_players_lens_cuts_nothing_open() {
        let view = CameraView { eye: DVec3::ZERO, forward: DVec3::X, fov_deg: 50.0, body_visible: true, roll: 0.0 };
        let near = f64::from(to_camera(&view, 16.0 / 9.0, 4200.0).near);
        // (the corner of the picture lies further off than its middle)
        let corner = near * (1.0 + (25f64.to_radians().tan()).powi(2) * (1.0 + (16f64 / 9.0).powi(2))).sqrt();
        assert!(corner < eo_player::camera::on_foot::MIN_DISTANCE, "{corner}");
    }

    #[test]
    fn play_material_prefetch_is_opt_in_and_reversible() {
        let enabled = |v: &[&str]| parse_full(&raw(v)).unwrap().1.prefetch_materials;
        assert!(!enabled(&["--play"]));
        assert!(!enabled(&["--play", "--quality", "high"]));
        assert!(enabled(&["--play", "--play-prefetch-materials"]));
        assert!(!enabled(&["--play", "--play-prefetch-materials", "--no-play-prefetch-materials"]));
        assert!(enabled(&["--play", "--no-play-prefetch-materials", "--play-prefetch-materials"]));
        assert!(parse_full(&raw(&["--play", "--bench", "--play-prefetch-materials"])).is_err());
    }

    /// Play and the play-look bench include the chase camera. Only the car needs its instruments.
    #[test]
    fn camera_feel_switches_reach_the_player_options() {
        use eo_player::camera::feel::FeelSwitches;
        let o = |v: &[&str]| parse_full(&raw(v)).unwrap().1.camera_feel;
        for line in [&["--play"][..], &["--play", "--play-look"], &["--play", "--bench", "--play-look"]] {
            let (args, opts, _) = parse_full(&raw(line)).unwrap();
            assert!(!args.game.play_hud && opts.camera_feel.on, "{line:?}");
        }
        for line in [&["--play", "--bench"][..], &["--play", "--no-play-look"], &["--play", "--no-measured-defaults"], &["--play", "--no-play-hud", "--no-camera-feel"]] {
            let (args, opts, _) = parse_full(&raw(line)).unwrap();
            assert!(!args.game.play_hud, "{line:?}");
            assert_eq!(opts.camera_feel, FeelSwitches::default(), "{line:?}");
        }
        assert!(!o(&["--play", "--no-camera-shake"]).shaking());
        let play = FeelSwitches { on: true, no_shake: true };
        assert_eq!(o(&["--play"]), play, "play drives with the weighted camera, unshaken");
        assert_eq!(o(&["--play", "--no-play-look"]), FeelSwitches::default());
        assert_eq!(o(&["--play", "--bench"]), FeelSwitches::default(), "a bench is as before");
        assert_eq!(o(&["--play", "--camera-feel"]), FeelSwitches { on: true, no_shake: false });
        assert!(o(&["--play", "--camera-feel"]).shaking());
        assert_eq!(o(&["--play", "--camera-feel", "--no-camera-shake"]), FeelSwitches { on: true, no_shake: true });
        assert!(!o(&["--play", "--no-camera-shake", "--camera-feel"]).shaking(), "the comfort switch holds in either order");
        assert!(o(&["--play", "--camera-feel", "--no-camera-shake", "--camera-shake"]).shaking());
        assert!(!o(&["--play", "--camera-feel", "--no-camera-feel"]).on);
        assert!(!o(&["--play", "--no-camera-feel", "--camera-shake"]).shaking(), "the shake comes only with --camera-feel");
    }

    /// `--one-cascade` (the free camera's bench only, main.rs) is refused in play, its bench included.
    #[test]
    fn play_refuses_the_one_cascade_switch() {
        for line in [&["--play", "--one-cascade", "0"][..], &["--play", "--bench", "--one-cascade", "1"]] {
            let e = parse_full(&raw(line)).err().unwrap_or_else(|| panic!("{line:?} must be refused")).to_string();
            assert!(e.contains("--one-cascade"), "{line:?} refused for another reason: {e}");
        }
    }

    /// `--no-dolores-palm-records` (eo-landmarks `vegetation.rs` and eo-render
    /// `vegetation_models.rs` read it) parses in every mode, and changes nothing the parsers keep.
    #[test]
    fn the_dolores_palm_records_switch_parses_in_every_mode() {
        let flag = eo_landmarks::vegetation::DOLORES_PALM_RECORDS_SWITCH;
        assert!(crate::parse_args_from(&raw(&[flag])).is_ok(), "free camera refuses {flag}");
        assert!(crate::parse_args_from(&raw(&["--play-look", flag])).is_ok(), "--play-look refuses {flag}");
        assert!(parse_full(&raw(&["--play", flag])).is_ok(), "--play refuses {flag}");
        assert!(parse_full(&raw(&["--play", "--bench", flag])).is_ok(), "--play --bench refuses {flag}");
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", flag])).is_ok(), "--connect refuses {flag}");
        let (a, ..) = parse_full(&raw(&["--play", flag])).unwrap();
        let (b, ..) = parse_full(&raw(&["--play"])).unwrap();
        assert_eq!(format!("{a:?}"), format!("{b:?}"), "{flag} is read by its crates, not the parser");
    }

    #[test]
    fn chinatown_gate_piers_clear_the_surveyed_grant_carriageway() {
        let city = eo_street::StreetCity::load_with(None).unwrap();
        let street = city.segments.iter().find(|s| s.key.as_deref() == Some("sf-street-1041351160:0")).unwrap();
        let [_, a, b] = street.points.as_slice() else { panic!("missing Grant bend") };
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let signed = |[x, _, z]: [f32; 3]| (dx * (z as f64 - a[1]) - dz * (x as f64 - a[0])) / dx.hypot(dz);
        let gate = eo_landmarks::dragon_gate::collision(&|_, _| 0.);
        assert_eq!(gate.barrier.len(), 32);
        for tri in gate.barrier {
            let offsets = tri.map(signed);
            assert!(offsets.iter().all(|s| *s > street.width / 2.) || offsets.iter().all(|s| *s < -street.width / 2.), "{offsets:?}");
        }
    }

    #[test]
    fn survey_models_leaf_geometry_survives_play_defaults() {
        let flags = ["--play", "--leaf-geometry", "--photoreal-trees", "--natural-leaves", "--tree-impostors", "--geometry-impostors"];
        let args = parse_full(&raw(&flags)).unwrap().0;
        assert!(args.props && args.props2.leaf_geometry_enabled());
        assert!(args.props2.tree_impostors && args.props2.photoreal_impostors && args.props2.geometry_impostors);
        let near_only = parse_full(&raw(&[&flags[..], &["--no-geometry-impostors"]].concat())).unwrap().0;
        assert!(!near_only.props2.geometry_impostors && near_only.props2.leaf_geometry_enabled());
        let off = parse_full(&raw(&[&flags[..], &["--no-leaf-geometry"]].concat())).unwrap().0;
        assert!(!off.props2.leaf_geometry_enabled());
        assert!(off.props2.natural_leaves && off.props2.photoreal_trees);
    }

    #[test]
    fn play_look_trees_are_on_by_default_and_each_turns_off() {
        let p = parse_full(&raw(&["--play"])).unwrap().0.props2;
        assert!(p.leaf_geometry_enabled() && p.leaf_shapes && p.botanical_box && p.box_growth);
        assert!(p.tree_impostors && p.photoreal_impostors && p.geometry_impostors && p.plane_crowns);
        // the walk/drive bench times the player's frame only with `--play-look`
        let bench = parse_full(&raw(&["--play", "--bench"])).unwrap().0.props2;
        assert!(!bench.photoreal_trees && !bench.leaf_shapes && !bench.tree_impostors);
        assert!(parse_full(&raw(&["--play", "--bench", "--play-look"])).unwrap().0.props2.leaf_shapes);
        let off = parse_full(&raw(&["--play", "--no-leaf-shapes", "--no-plane-crowns"])).unwrap().0.props2;
        assert!(!off.leaf_shapes && !off.plane_crowns && off.leaf_geometry_enabled());
        let plain = parse_full(&raw(&["--play", "--no-photoreal-trees"])).unwrap().0.props2;
        assert!(!plain.photoreal_trees && !plain.photoreal_impostors && !plain.leaf_geometry_enabled());
    }

    /// `--shop-luminance` and `--lit-windows` (the night's windows): not in the play look; asked
    /// for with `--play` they compile in, the shop rooms' rule beside the play look's hybrid
    /// rooms alone; the last of a switch and its `--no-` wins.
    #[test]
    fn the_night_window_switches_are_off_in_play_until_asked() {
        let _table = eo_ui::light_switches::TableGuard::all_off(); // (the table's tiers: quality.rs `light_switch_tests`)
        let feats = |flags: &[&str]| {
            let a = parse_full(&raw(flags)).unwrap().0;
            let f = eo_render::look::ShaderFeatures::of(&a.look, false, false, false);
            (a.look.shop_luminance, a.look.lit_windows, f.shop_luminance, f.lit_windows)
        };
        assert_eq!(feats(&["--play"]), (false, false, false, false), "not in the play look");
        assert_eq!(feats(&["--play", "--shop-luminance", "--lit-windows"]), (true, true, true, true), "asked: in, beside the play look's hybrid rooms");
        assert_eq!(feats(&["--play", "--shop-luminance", "--no-hybrid-rooms"]), (true, false, false, false), "the shop rooms' rule has no code without the hybrid rooms");
        assert_eq!(feats(&["--play", "--lit-windows", "--shop-luminance", "--no-lit-windows", "--no-shop-luminance"]), (false, false, false, false), "the last wins");
    }

    #[test]
    fn natural_grass_is_opt_in_across_play_and_captures() {
        for (flags, enabled) in [
            (&[][..], false),
            (&["--natural-grass"], true),
            (&["--natural-grass", "--no-natural-grass"], false),
            (&["--no-natural-grass", "--natural-grass"], true),
        ] {
            let args = |prefix: &[&str]| raw(&[prefix, flags].concat());
            let play = parse_full(&args(&["--play"])).unwrap().0;
            let capture = crate::parse_args_from(&args(&["--play-look"])).unwrap();
            let plain = crate::parse_args_from(&args(&[])).unwrap();
            for a in [&play, &capture, &plain] {
                assert_eq!(a.look.natural_grass, enabled, "{flags:?}");
                if enabled {
                    assert_ne!(a.look.nature & eo_render::look::NATURE_TURF, 0);
                }
            }
            crate::net::parse_connect_for_test(&args(&["--connect", "local"])).unwrap();
        }
        let plain = crate::parse_args_from(&[]).unwrap();
        let off = crate::parse_args_from(&raw(&["--natural-grass", "--no-natural-grass"])).unwrap();
        assert_eq!(plain.look.nature, off.look.nature);
    }

    #[test]
    fn clump_sward_is_default_in_play_and_opt_in_in_plain_captures() {
        // On by default in `--play` and `--play-look`; strictly off in plain/medium unless asked.
        for (flags, play_on, plain_on) in [
            (&[][..], true, false),
            (&["--clump-sward"], true, true),
            (&["--no-clump-sward"], false, false),
            (&["--clump-sward", "--no-clump-sward"], false, false),
            (&["--no-clump-sward", "--clump-sward"], true, true),
        ] {
            let args = |prefix: &[&str]| raw(&[prefix, flags].concat());
            let play = parse_full(&args(&["--play"])).unwrap().0;
            let capture = crate::parse_args_from(&args(&["--play-look"])).unwrap();
            let plain = crate::parse_args_from(&args(&[])).unwrap();
            for a in [&play, &capture] {
                assert_eq!(a.look.clump_sward, play_on, "play/play-look {flags:?}");
                if play_on {
                    assert_ne!(a.look.nature & eo_render::look::NATURE_TURF, 0);
                }
            }
            assert_eq!(plain.look.clump_sward, plain_on, "plain {flags:?}");
            if plain_on {
                assert_ne!(plain.look.nature & eo_render::look::NATURE_TURF, 0);
            }
            crate::net::parse_connect_for_test(&args(&["--connect", "local"])).unwrap();
        }
        // `--no-turf` disables `--clump-sward` in play and plain captures alike.
        assert!(!parse_full(&raw(&["--play", "--no-turf"])).unwrap().0.look.clump_sward);
        assert!(!crate::parse_args_from(&raw(&["--play-look", "--no-turf"])).unwrap().look.clump_sward);
        let plain = crate::parse_args_from(&[]).unwrap();
        let off = crate::parse_args_from(&raw(&["--clump-sward", "--no-clump-sward"])).unwrap();
        assert_eq!(plain.look.nature, off.look.nature);
    }

    #[test]
    fn chinatown_switch_parses_in_local_play_and_capture() {
        crate::parse_args_from(&raw(&["--play-look", "--no-chinatown"])).unwrap();
        parse_full(&raw(&["--play", "--no-chinatown"])).unwrap();
        // A network client must see the solid gate the server simulates.
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--no-chinatown"])).is_err());
    }

    #[test]
    fn neutral_sun_key_switch_parses_in_each_mode() {
        for (flags, expected) in [
            (vec![], false),
            (vec!["--neutral-sun-key"], true),
            (vec!["--neutral-sun-key", "--no-neutral-sun-key"], false),
            (vec!["--no-neutral-sun-key", "--neutral-sun-key"], true),
        ] {
            let mut shots = vec!["--play-look"];
            shots.extend(&flags);
            assert_eq!(crate::parse_args_from(&raw(&shots)).unwrap().look.neutral_sun_key, expected);
            let mut play = vec!["--play"];
            play.extend(&flags);
            assert_eq!(parse_full(&raw(&play)).unwrap().0.look.neutral_sun_key, expected);
            let mut connect = vec!["--connect", "local"];
            connect.extend(&flags);
            assert_eq!(crate::net::parse_args_for_test(&raw(&connect)).unwrap().look.neutral_sun_key, expected);
        }
    }

    #[test]
    fn palace_switches_parse_for_play_captures_and_connections() {
        for flag in ["--no-palace-of-fine-arts", "--no-palace-cache", "--palace-cinematic", "--no-palace-cinematic", "--palace-garden", "--no-palace-garden", "--palace-event-hall", "--no-palace-event-hall", "--no-palace-approach", "--palace-verge", "--no-palace-verge", "--palace-lawn-layers", "--no-palace-lawn-layers", "--palace-turf-cover", "--no-palace-turf-cover", "--cinematic-surfaces", "--no-cinematic-surfaces"] {
            crate::parse_args_from(&raw(&[flag])).unwrap();
            crate::parse_args_from(&raw(&["--play-look", flag])).unwrap();
            parse_full(&raw(&["--play", flag])).unwrap();
            crate::net::parse_connect_for_test(&raw(&["--connect", "local", flag])).unwrap();
        }
    }

    #[test]
    fn palace_barriers_replace_only_the_drawn_footprints() {
        use eo_landmarks::palace;
        let paths = eo_data::DataPaths::discover().unwrap();
        let city = eo_data::City::load(&paths).unwrap();
        let mut buildings = BuildingSet::from_city(&city, 0.0);
        let count = |b: &BuildingSet| b.by_tile.values().map(Vec::len).sum::<usize>();
        let all = count(&buildings);
        open_palace_arches(&mut buildings, &city.buildings, &[]);
        assert_eq!(count(&buildings), all);

        let elevation = eo_data::ElevationGrid::load(&paths).unwrap();
        let mut set = eo_landmarks::LandmarkSet::default();
        set.add_palace(&|x, z| elevation.ground(x, z));
        open_palace_arches(&mut buildings, &city.buildings, &set.promenade_surfaces);
        assert_eq!(count(&buildings), all - palace::CLAIMS.len());
        for &i in buildings.by_tile.values().flatten() {
            let id = city.buildings[i as usize].id.trim_start_matches("sf-building-");
            assert!(!palace::CLAIMS.contains(&id), "solid footprint under the arches of {id}");
        }

        remove_palace_prisms(&mut buildings, &city.buildings, true);
        assert_eq!(count(&buildings), all - palace::CLAIMS.len() - 1);
        assert!(!buildings.by_tile.values().flatten().any(|&i| {
            city.buildings[i as usize].id.trim_start_matches("sf-building-") == palace::HALL_RECORD
        }), "the generic exhibition hall prism blocks the open doorway");
    }

    /// The map's marks' switches (map_pois.rs: `--no-map-pois` every mark, `--no-map-places`
    /// only the places built by hand) parse in every mode, and neither changes the run's world.
    #[test]
    fn the_map_marks_switches_parse_in_every_mode() {
        for flag in ["--map-pois", "--no-map-pois", "--map-places", "--no-map-places", "--map-rail-lines", "--no-map-rail-lines", "--map-station-icons", "--no-map-station-icons", "--map-layers", "--no-map-layers", "--map-hide-lines", "--no-map-hide-lines", "--map-declutter", "--no-map-declutter", "--map-walk-time", "--no-map-walk-time", "--map-palette", "--no-map-palette", "--map-palette-harbor", "--map-palette-signal", "--map-palette-glass"] {
            assert!(crate::parse_args_from(&raw(&[flag])).is_ok(), "free camera refuses {flag}");
            assert!(crate::parse_args_from(&raw(&["--play-look", flag])).is_ok(), "--play-look refuses {flag}");
            assert!(parse_full(&raw(&["--play", flag])).is_ok(), "--play refuses {flag}");
            assert!(parse_full(&raw(&["--play", "--bench", flag])).is_ok(), "--play --bench refuses {flag}");
            assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", flag])).is_ok(), "--connect refuses {flag}");
            let (a, ..) = parse_full(&raw(&["--play", flag])).unwrap();
            let (b, ..) = parse_full(&raw(&["--play"])).unwrap();
            assert_eq!(format!("{a:?}"), format!("{b:?}"), "{flag} changes nothing of the run but the map");
        }
    }

    /// `--no-park-far-dedupe` (props/lidar_trees.rs, read there) parses with `--play`.
    #[test]
    fn play_takes_the_park_far_dedupe_switch() {
        let name = crate::props::lidar_trees::PARK_FAR_DEDUPE_SWITCH;
        for line in [&["--play", name][..], &["--play", "--bench", name]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
        }
    }

    /// (`--palm-leaf-light`, opt-in; read by eo-look `light_truth`) the switch and its `--no-`
    /// parse in every mode and change nothing of the run's arguments (the shader alone reads it).
    #[test]
    fn the_palm_leaf_light_switch_parses_in_every_mode() {
        for flag in ["--palm-leaf-light", "--no-palm-leaf-light"] {
            assert!(crate::parse_args_from(&raw(&[flag])).is_ok(), "free camera refuses {flag}");
            assert!(crate::parse_args_from(&raw(&["--play-look", flag])).is_ok(), "--play-look refuses {flag}");
            assert!(parse_full(&raw(&["--play", flag])).is_ok(), "--play refuses {flag}");
            assert!(parse_full(&raw(&["--play", "--bench", flag])).is_ok(), "--play --bench refuses {flag}");
            assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", flag])).is_ok(), "--connect refuses {flag}");
            let (a, ..) = parse_full(&raw(&["--play", flag])).unwrap();
            let (b, ..) = parse_full(&raw(&["--play"])).unwrap();
            assert_eq!(format!("{a:?}"), format!("{b:?}"), "{flag} changes nothing of the run's arguments");
        }
    }

    /// `--pane-reflectance` / `--no-pane-reflectance` (eo-render `rooms::RoomFixes`) parse with `--play`.
    #[test]
    fn play_takes_the_pane_reflectance_switch() {
        for line in [&["--play", "--no-pane-reflectance"][..], &["--play", "--no-pane-reflectance", "--pane-reflectance"], &["--play", "--bench", "--no-pane-reflectance"]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
        }
    }

    /// `--window-daylight` (eo-render `rooms::RoomFixes`) parses with `--play`; opt-in, not in the play look.
    #[test]
    fn play_takes_the_window_daylight_switch() {
        for line in [&["--play", "--window-daylight"][..], &["--play", "--window-daylight", "--no-window-daylight"], &["--play", "--bench", "--window-daylight"]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
        }
        assert!(!play_look_switches().iter().any(|s| s.contains("window-daylight")), "opt-in, not part of the play look");
    }

    /// `--real-windows` (eo-render `rooms::real_windows`) parses with `--play`; opt-in, not in the play look.
    #[test]
    fn play_takes_the_real_windows_switch() {
        for line in [&["--play", "--real-windows"][..], &["--play", "--real-windows", "--no-real-windows"], &["--play", "--bench", "--real-windows"]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
        }
        assert!(!play_look_switches().iter().any(|s| s.contains("real-windows")), "opt-in, not part of the play look");
    }

    /// `--traced-windows` (eo-render `rt_reflect::traced_windows_from_args`) parses with `--play`.
    #[test]
    fn play_takes_the_traced_windows_switch() {
        for line in [&["--play", "--traced-windows"][..], &["--play", "--traced-windows", "--no-traced-windows"], &["--play", "--bench", "--no-traced-windows"]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
        }
        assert!(!play_look_switches().iter().any(|s| s.contains("traced-windows")), "opt-in, not part of the play look");
    }

    /// `--rt-scene-match` (eo-render `rt_match`) parses with `--play`, and is not part of the play look.
    #[test]
    fn play_takes_the_scene_match_switch() {
        for line in [&["--play", "--rt-scene-match"][..], &["--play", "--rt-scene-match", "--no-rt-scene-match"], &["--play", "--bench", "--play-look", "--rt-shadows", "--rt-scene-match"]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
        }
        assert!(!play_look_switches().iter().any(|s| s.contains("scene-match")), "opt-in, not part of the play look");
    }

    /// `--glass-reproject` / `--no-glass-reproject` (eo-render `rt_reflect::glass_reproject_from_args`) parse with `--play`.
    #[test]
    fn play_takes_the_glass_reproject_switch() {
        for line in [&["--play", "--no-glass-reproject"][..], &["--play", "--no-glass-reproject", "--glass-reproject"], &["--play", "--bench", "--no-glass-reproject"]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
        }
        for flag in ["--adaptive-glass", "--no-adaptive-glass"] {
            assert!(parse_full(&raw(&["--play", "--glass-reproject", flag])).is_ok(), "{flag}");
        }
    }

    /// `--sky-transport` and `--shadow-grain` (models.rs reads them from the command line) parse
    /// with `--play` in both forms, and are not part of the play look.
    #[test]
    fn play_takes_the_sky_transport_and_shadow_grain_switches() {
        for form in ["--sky-transport", "--no-sky-transport", "--shadow-grain", "--no-shadow-grain"] {
            assert!(parse_full(&raw(&["--play", form])).is_ok(), "{form}");
            assert!(parse_full(&raw(&["--play", "--bench", form])).is_ok(), "{form} with --bench");
            assert!(!play_look_switches().iter().any(|s| s == form), "{form} is opt-in, not part of the play look");
        }
    }

    /// `--night-sky` (models.rs reads it from the command line) parses with `--play` in both
    /// forms, and is not part of the play look.
    #[test]
    fn play_takes_the_night_sky_switch() {
        for form in ["--night-sky", "--no-night-sky"] {
            assert!(parse_full(&raw(&["--play", form])).is_ok(), "{form}");
            assert!(parse_full(&raw(&["--play", "--bench", form])).is_ok(), "{form} with --bench");
            assert!(!play_look_switches().iter().any(|s| s == form), "{form} is opt-in, not part of the play look");
        }
    }

    /// `--car-rt` / `--car-rt-maps` are promoted in `--play` and `--play-look` via `PlayGlobals`
    /// (probe-only maps, zero fragment ray queries) with `--no-car-rt` / `--no-car-rt-maps` kill
    /// switches, while staying opt-in in plain main.rs, quality tiers, and `--connect`.
    #[test]
    fn the_car_rt_maps_switch_parses_in_every_mode_and_stays_opt_in() {
        use eo_render::agents::{car_rt_maps, set_car_rt_maps};
        set_car_rt_maps(false);
        let look = crate::parse_args_from(&raw(&["--play-look"])).unwrap();
        let g = look.play_globals.as_ref().expect("--play-look populates play_globals");
        assert_eq!((g.car_rt, g.car_rt_maps), (Some(true), Some(true)), "on in the play look");
        assert!(play_look_switches().iter().any(|s| s == "--no-car-rt-maps"), "kill switch registered");
        let look_off = crate::parse_args_from(&raw(&["--play-look", "--no-car-rt"])).unwrap();
        let g_off = look_off.play_globals.as_ref().unwrap();
        assert_eq!((g_off.car_rt, g_off.car_rt_maps), (Some(false), Some(false)), "--no-car-rt disables both");
        let look_no_maps = crate::parse_args_from(&raw(&["--play-look", "--no-car-rt-maps"])).unwrap();
        let g_nm = look_no_maps.play_globals.as_ref().unwrap();
        assert_eq!((g_nm.car_rt, g_nm.car_rt_maps), (Some(true), Some(false)), "--no-car-rt-maps keeps --car-rt");
        let (_, _, gp) = parse_full(&raw(&["--play", "--car-rt-maps"])).unwrap();
        assert_eq!(gp.car_rt_maps, Some(true), "--play");
        let (_, _, gp_off) = parse_full(&raw(&["--play", "--car-rt-maps", "--no-car-rt-maps"])).unwrap();
        assert_eq!(gp_off.car_rt_maps, Some(false), "--play: the last form wins");
        set_car_rt_maps(false);
        crate::parse_args_from(&raw(&["--quality", "hyper"])).unwrap();
        assert!(!car_rt_maps(), "tiers stay opt-in");
        crate::parse_args_from(&raw(&["--car-rt-maps"])).unwrap();
        assert!(car_rt_maps(), "main");
        crate::parse_args_from(&raw(&["--car-rt-maps", "--no-car-rt-maps"])).unwrap();
        assert!(!car_rt_maps(), "main: the last form wins");
        crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--car-rt-maps"])).unwrap();
        assert!(car_rt_maps(), "--connect");
        crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--car-rt-maps", "--no-car-rt-maps"])).unwrap();
        assert!(!car_rt_maps(), "--connect: the last form wins");
    }

    #[test]
    fn planet_play_switches_keep_the_city_default() {
        let read = |line: &[&str]| parse_full(&raw(line)).unwrap().1.planet;
        assert!(!read(&["--play"]).on);
        let live = read(&["--play","--planet","--planet-at","0,180,90","--no-planet-cache","--planet-package","local.json"]);
        assert!(live.on && live.no_cache && live.package.is_some() && !live.lumen);
        assert!(!live.clusters);
        assert!(read(&["--play", "--planet", "--no-planet-clusters", "--planet-clusters"]).clusters);
        assert!(!read(&["--play", "--planet", "--planet-clusters", "--no-planet-clusters"]).clusters);
        assert!(!read(&["--play", "--planet-clusters"]).on);
        assert!(read(&["--play","--planet","--no-planet-lumen","--planet-lumen"]).lumen);
        assert!(!read(&["--play","--planet","--planet-lumen","--no-planet-lumen"]).lumen);
        assert!(!live.surface_detail);
        assert!(!read(&["--play", "--planet", "--planet-ground-albedo"]).surface_detail);
        assert!(!read(&["--play", "--planet", "--planet-roof-laps"]).surface_detail);
        assert!(!read(&["--play", "--planet", "--no-planet-roof-laps"]).surface_detail);
        let trace = read(&["--play", "--planet", "--planet-trace-finishes"]);
        assert!(!trace.surface_detail && !trace.parking && !trace.footways && !trace.cover);
        assert!(read(&["--play", "--planet", "--planet-cover", "--no-planet-trace-finishes"]).cover);
        assert!(read(&["--play", "--planet", "--planet-surface-detail", "--no-planet-ground-albedo"]).surface_detail);
        assert!(read(&["--play","--planet","--no-planet-surface-detail","--planet-surface-detail"]).surface_detail);
        assert!(!read(&["--play","--planet","--planet-surface-detail","--no-planet-surface-detail"]).surface_detail);
        assert!(!live.furniture);
        assert!(read(&["--play","--planet","--no-planet-furniture","--planet-furniture"]).furniture);
        assert!(!read(&["--play","--planet"]).trees, "--planet-trees is off by default");
        assert!(read(&["--play","--planet","--no-planet-trees","--planet-trees"]).trees);
        assert!(!read(&["--play","--planet","--planet-trees","--no-planet-trees"]).trees);
        assert!(!read(&["--play","--planet","--planet-furniture","--no-planet-furniture"]).furniture);
        assert!(!live.cover);
        assert!(read(&["--play","--planet","--no-planet-cover","--planet-cover"]).cover);
        assert!(!read(&["--play","--planet","--planet-cover","--no-planet-cover"]).cover);
        let area = read(&["--play","--planet","--planet-cover","--no-planet-footways"]);
        assert!(area.cover && !area.footways);
        assert!(!area.parking);
        let lots = read(&["--play","--planet","--no-planet-parking","--planet-parking"]);
        assert!(lots.parking && !lots.cover && !lots.footways && !lots.surface_detail);
        assert!(!read(&["--play","--planet","--planet-parking","--no-planet-parking"]).parking);
        assert!(!live.turf);
        let mut args = vec!["--play", "--planet", "--planet-surface-detail", "--planet-footways",
            "--planet-cover", "--no-planet-turf", "--planet-turf"];
        assert!(read(&args).surveyed_turf());
        for off in ["--no-planet-turf", "--no-planet-footways", "--no-planet-cover", "--no-planet-surface-detail"] {
            args.push(off);
            assert!(!read(&args).surveyed_turf(), "{off}");
            args.pop();
        }
        assert!(!live.footways);
        assert!(read(&["--play","--planet","--no-planet-footways","--planet-footways"]).footways);
        assert!(!read(&["--play","--planet","--planet-footways","--no-planet-footways"]).footways);
        assert_eq!(live.start.unwrap().lon(),-180.);
        assert!(read(&["--play","--no-planet","--planet"]).off);
        assert!(!live.enabled(false));
        assert!(!read(&["--play","--no-planet","--planet"]).enabled(true));
        assert!(read(&["--play","--no-planet-package","--planet-package","local.region"]).package_off);
        assert!(parse_full(&raw(&["--play","--planet-at","91,0,0"])).is_err());
    }

    #[test]
    fn play_takes_the_fly_mode_kill_switch() {
        for line in [&["--play", "--no-fly-mode"][..], &["--play", "--bench", "--no-fly-mode"]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
        }
        assert!(!play_look_switches().iter().any(|s| s.contains("fly-mode")), "a control, not part of the play look");
    }

    #[test]
    fn play_takes_the_drawn_solid_collision_switches() {
        // (eo-player solids.rs) each kill switch parses in play, its bench and the capture modes
        for flag in eo_player::solids::SWITCHES.iter().chain(&["--no-street-near-ring"]) {
            for line in [&["--play", flag][..], &["--play", "--bench", flag]] {
                assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
            }
            assert!(crate::parse_args_from(&raw(&["--bench", "--play-look", flag])).is_ok(), "--bench --play-look {flag}");
        }
    }

    /// The switches a launch script will pass, in `EO_LAUNCH_LINE`: an unknown one ends the game after its whole build.
    #[test]
    #[ignore = "needs EO_LAUNCH_LINE"]
    fn the_launch_line_is_read_to_its_end() {
        let line = std::env::var("EO_LAUNCH_LINE").expect("EO_LAUNCH_LINE");
        let words: Vec<String> = line.split_whitespace().filter(|w| !w.starts_with("EO_")).map(String::from).collect();
        parse_full(&words).unwrap_or_else(|e| panic!("{} words: {e:#}", words.len()));
        println!("{} words read", words.len());
    }

    #[test]
    fn launch_payload_selects_the_chassis_and_rejects_an_overloaded_car() {
        let (_, loaded) = parse(&raw(&["--play", "--vehicle", "sedan", "--occupants-kg", "80",
            "--cargo-kg", "50", "--physics-location", "start.json"])).unwrap();
        assert_eq!(loaded.vehicle.model, VehicleModel::Sedan);
        let spec = loaded.vehicle.spec();
        assert!((spec.mass_kg - spec.curb_mass_kg - 130.0).abs() < 1e-6);
        assert_eq!(loaded.physics_location.as_deref(), Some(std::path::Path::new("start.json")));
        assert!(parse(&raw(&["--play", "--vehicle", "sedan", "--occupants-kg", "80", "--cargo-kg", "371"])).is_err());
        let (_, van) = parse(&raw(&["--play", "--vehicle", "van", "--occupants-kg", "80", "--cargo-kg", "371"])).unwrap();
        assert_eq!(van.vehicle.model, VehicleModel::DeliveryVan);
        assert!(van.vehicle.spec().mass_kg > spec.mass_kg);
    }

    #[test]
    fn explicit_clock_weather_and_population_survive_a_quality_choice() {
        for hour in ["--time", "--time-of-day"] {
            let (args, _) = parse(&raw(&["--play", hour, "16.5", "--weather", "marine",
                "--weather-seed", "17", "--resident-seed", "4", "--agent-density", "3",
                "--quality", "high"])).unwrap();
            assert_eq!(args.quality, crate::quality::Quality::High);
            assert_eq!(args.time_of_day, 16.5);
            assert_eq!(args.look.sky.weather, eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Marine));
            assert_eq!(args.look.sky.seed, 17);
            assert_eq!(args.npc.resident_seed, 4);
            assert_eq!(args.agent_density, 3);
        }
    }

    #[test]
    fn ride_bicycle_is_opt_in_and_uses_the_selected_frame_paint() {
        let (args, _) = parse(&raw(&["--play"])).unwrap();
        assert!(!args.bicycle);
        let (args, opts) = parse(&raw(&["--play", "--ride-bicycle", "--bicycle-color", "red"])).unwrap();
        assert!(args.bicycle);
        assert_eq!(opts.bicycle_paint, eo_agents::hex_packed("#b7463d"));
        assert!(!parse(&raw(&["--play", "--no-bicycle", "--ride-bicycle"])).unwrap().0.bicycle);
        assert!(!parse(&raw(&["--play", "--ride-bicycle", "--no-ride-bicycle"])).unwrap().0.bicycle);
        assert!(parse(&raw(&["--ride-bicycle", "--play", "--bicycle-color", "unknown"])).is_err());
    }

    #[test]
    fn local_water_defaults_and_overrides() {
        let (_, opts) = parse(&raw(&["--play"])).unwrap();
        assert_eq!(opts.swim, eo_player::swim::SwimOptions::local_play());
        let (_, preview) = parse(&raw(&["--play", "--water-bubbles"])).unwrap();
        assert_eq!(preview.swim, opts.swim);
        assert_eq!(preview.real_tide, opts.real_tide);
        assert!(opts.real_tide && opts.swim.current && opts.swim.rigid_bodies && opts.swim.motion);
        let (_, off) = parse(&raw(&["--play", "--no-water-physics"])).unwrap();
        assert_eq!(off.swim, Default::default());
        assert!(!off.real_tide);
        let (_, mixed) = parse(&raw(&["--play", "--no-swim-waves", "--no-real-tide", "--no-water-forces", "--swim-waves"])).unwrap();
        assert!(mixed.swim.waves && mixed.swim.surge && !mixed.swim.rigid_bodies && !mixed.real_tide);
    }

    #[test]
    fn play_bench_requires_each_requested_route_to_run_once() {
        for (extra, expected) in [
            (vec!["--segments", "car_access,misspelled"], "misspelled"),
            (vec!["--segments", ""], "unknown play route"),
            (vec!["--segments", "drive_player,"], "unknown play route"),
            (vec!["--segments", "swim_cove, swim_cove"], "duplicate play route"),
            (vec!["--segments", "boat_board", "--segments", "boat_access"], "once"),
            (vec!["--frames", "0"], "positive"),
        ] {
            let args = [&["--play", "--bench"][..], &extra].concat();
            let err = parse_full(&raw(&args)).err().expect("invalid play benchmark accepted");
            assert!(err.to_string().contains(expected), "{args:?} gave {err}");
        }
        let routes = "car_access,keyboard_drive, boat_board,bicycle_mount,swim_cove,swim_kelp,swim_surf,swim_channel,swim_reef,jump_demo_buffer,jump_demo_coyote,jump_taps";
        let (_, o, _) = parse_full(&raw(&["--play", "--bench", "--segments", routes])).unwrap();
        assert_eq!(o.segments.unwrap(), routes.split(',').map(str::trim).collect::<Vec<_>>());
    }

    #[test]
    fn boat_switches_select_the_fleet_and_movement_before_checking_the_helm() {
        for mode in ["--play", "--play-look", "--ui", "--connect"] {
            let inspect = |extra: &str| {
                let line = raw(&[mode, extra]);
                let a = match mode {
                    "--play" => parse_full(&line).unwrap().0,
                    "--ui" => crate::ui::parse_args(&line).unwrap(),
                    "--connect" => crate::net::parse_args_for_test(&raw(&[mode, "local", extra])).unwrap(),
                    _ => crate::parse_args_from(&line).unwrap(),
                };
                (a.props2.boats, a.props2.features)
            };
            let (boats, features) = inspect("--boats");
            let motion = eo_render::props::F_AFLOAT;
            assert!(boats && features & motion != 0);
            assert_eq!(inspect("--no-boat-motion"), (true, features & !motion));
            assert_eq!(inspect("--boat-motion"), (true, features));
            assert_eq!(inspect("--no-boats"), (false, features));
        }
        for off in ["--no-boats", "--no-boat-motion", "--no-floating-docks", "--no-props"] {
            let err = parse_full(&raw(&["--play", "--drive-boat", off])).err().unwrap();
            assert!(err.to_string().contains("requires water, boats and boat motion"), "{off} {err}");
        }
        let (_, opts, _) = parse_full(&raw(&["--play", "--no-floating-docks", "--floating-docks", "--drive-boat"])).unwrap();
        assert!(opts.boat_drive);
    }

    #[test]
    fn boat_start_requires_local_play_and_visible_boat_motion() {
        let (_, options, _) = parse_full(&raw(&["--play", "--drive-boat"])).unwrap();
        assert!(options.boat_drive);
        for flag in ["--bench", "--drive-golden-gate", "--no-boat-motion", "--no-boats"] {
            assert!(parse_full(&raw(&["--play", "--drive-boat", flag])).is_err(), "{flag}");
        }
    }

    #[test]
    fn walkable_boats_are_in_play_and_the_off_switch_wins() {
        for (flags, expected) in [
            (&["--play"][..], true),
            (&["--play", "--bench"][..], false),
            (&["--play", "--boat-interiors"][..], true),
            (&["--play", "--vehicle-entry"][..], true),
            (&["--play", "--no-boat-interiors", "--vehicle-entry"][..], false),
            (&["--play", "--no-boat-interiors", "--boat-interiors"][..], false),
            (&["--play", "--boat-interiors", "--no-boat-interiors"][..], false),
        ] {
            assert_eq!(parse(&raw(flags)).unwrap().0.boat_interiors, expected);
        }
    }

    #[test]
    fn dog_physics_is_on_by_default_in_play_with_kill_switch() {
        assert!(parse_full(&raw(&["--play"])).unwrap().1.dog_physics);
        assert!(!parse_full(&raw(&["--play", "--no-dog-physics"])).unwrap().1.dog_physics);
        assert!(parse_full(&raw(&["--play", "--no-dog-physics", "--dog-physics"])).unwrap().1.dog_physics);
        assert!(crate::parse_args_from(&raw(&["--no-dog-physics"])).is_ok());
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--no-dog-physics"])).is_ok());
    }

    #[test]
    fn starter_parking_is_explicit_and_last_switch_wins() {
        let parses = |a: &[&str]| parse_full(&raw(a)).unwrap().1.clear_starter_parking;
        assert!(!parses(&["--play"]));
        assert!(parses(&["--play", "--clear-starter-parking"]));
        assert!(!parses(&["--play", "--clear-starter-parking", "--no-clear-starter-parking"]));
        assert!(parses(&["--play", "--no-clear-starter-parking", "--clear-starter-parking"]));
    }

    #[test]
    fn takeover_is_available_in_play_independently_of_walker_contacts() {
        let opts = parse_full(&raw(&["--play"])).unwrap().1;
        assert!(opts.car_theft && !opts.npc_interact);
        assert!(!parse_full(&raw(&["--play", "--npc-interact", "--no-car-theft"])).unwrap().1.car_theft);
        assert!(parse_full(&raw(&["--play", "--no-car-theft", "--car-theft"])).unwrap().1.car_theft);
    }

    #[test]
    fn npc_interact_is_off_in_play_until_asked_for() {
        for line in [&["--play"][..], &["--play", "--bench"], &["--play", "--quality", "hyper"], &["--play", "--npc-life"]] {
            assert!(!parse_full(&raw(line)).unwrap().1.npc_interact, "{line:?}");
        }
        let o = parse_full(&raw(&["--play", "--npc-interact"])).unwrap().1;
        assert!(o.npc_interact && o.pedestrian_physics, "it brings the pedestrian physics");
        let o = parse_full(&raw(&["--play", "--npc-interact", "--no-pedestrian-physics"])).unwrap().1;
        assert!(o.npc_interact && !o.pedestrian_physics, "a later --no-pedestrian-physics wins");
        assert!(!parse_full(&raw(&["--play", "--npc-interact", "--no-npc-interact"])).unwrap().1.npc_interact);
        assert!(!play_look_switches().iter().any(|s| s.contains("npc-interact")), "not part of the play look");
        assert!(crate::parse_args_from(&raw(&["--npc-interact"])).is_ok() && crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--npc-interact"])).is_ok());
    }

    #[test]
    fn the_kit_look_switches_parse_in_every_mode() {
        // `--stucco-variety` and `--wall-palette-v2` were refused by --play and --connect. The
        // `--no-` forms of the opt-ins and the `--` forms of the defaults (`--stucco-storey-heights`,
        // `--real-doors`, `--front-walk-floor`, `--row-front-floor`, `--front-yards`) set the
        // process-wide switches to their default, so the other tests in this binary are
        // undisturbed; the other forms take the same arm (main.rs kit_look_switch).
        for f in ["--no-stucco-variety", "--no-wall-palette-v2", "--stucco-storey-heights", "--real-doors", "--front-walk-floor", "--row-front-floor", "--front-yards", "--no-street-dress"] {
            assert!(crate::parse_args_from(&raw(&[f])).is_ok(), "free camera {f}");
            assert!(parse_full(&raw(&["--play", f])).is_ok(), "--play {f}");
            assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", f])).is_ok(), "--connect {f}");
        }
        assert!(crate::kit_look_switch("--stucco-variety") && crate::kit_look_switch("--no-stucco-variety"));
        assert!(!eo_kit::archetypes::stucco_row::variety() && !crate::kit_look_switch("--stucco-varieties"));
        assert!(crate::kit_look_switch("--real-doors") && eo_kit::elevation::real_doors(), "on by default");
        assert!(eo_kit::archetypes::stucco_row::storey_heights(), "on by default");
        assert!(eo_street::grounding::front_walk_floor() && eo_kit::pipeline::row_front_floor() && eo_street::grounding::front_yards(), "on by default");
    }

    #[test]
    fn kit_relief_parses_in_every_mode_and_is_off_by_default() {
        // `--kit-relief` (eo-kit relief.rs) goes through kit_look_switch like the stucco switches;
        // the `--no-` form keeps the process-wide switch at its default (off) for the other tests.
        assert!(!eo_kit::relief::enabled(), "off by default");
        for f in ["--no-kit-relief"] {
            assert!(crate::parse_args_from(&raw(&[f])).is_ok(), "free camera {f}");
            assert!(crate::parse_args_from(&raw(&["--play-look", f])).is_ok(), "--play-look {f}");
            assert!(crate::parse_args_from(&raw(&["--bench", "--play-look", f])).is_ok(), "--bench --play-look {f}");
            assert!(crate::parse_args_from(&raw(&["--scene-cards", "--play-look", f])).is_ok(), "--scene-cards {f}");
            assert!(parse_full(&raw(&["--play", f])).is_ok(), "--play {f}");
            assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", f])).is_ok(), "--connect {f}");
        }
        assert!(crate::kit_look_switch("--kit-relief") && crate::kit_look_switch("--no-kit-relief"));
        assert!(!eo_kit::relief::enabled() && eo_kit::relief::cache_tag().is_empty());
    }

    #[test]
    fn npc_hero_is_on_in_play_and_resident_seed_is_independent() {
        use crate::quality::{NPC_HERO_MASK, NPC_HERO_PROBE, NPC_LIFE_SIM_MASK, NPC_PORTRAIT_DOF, NPC_SSS};
        // Play enables the hero renderer with the default seed and optional portrait focus.
        for line in [&["--play"][..], &["--play", "--bench", "--play-look"], &["--play", "--quality", "hyper"]] {
            let a = parse_full(&raw(line)).unwrap().0;
            assert_eq!(a.npc.mask(), NPC_HERO_MASK, "{line:?}");
            assert!(a.npc.resident_seed == 42, "{line:?}");
        }
        // `--play --bench` without `--play-look` stays untouched (no hero).
        let pb = parse_full(&raw(&["--play", "--bench"])).unwrap().0;
        assert!(!pb.npc.any_hero() && pb.npc.resident_seed == 42, "--play --bench without --play-look");
        // `--no-npc-hero` cleanly disables the hero renderer in `--play`.
        assert!(!parse_full(&raw(&["--play", "--no-npc-hero"])).unwrap().0.npc.any_hero());
        assert!(!parse_full(&raw(&["--play", "--npc-hero", "--no-npc-hero"])).unwrap().0.npc.any_hero());
        // Granular kill switches disable individual hero features while keeping the rest on.
        assert_eq!(parse_full(&raw(&["--play", "--no-people-sss"])).unwrap().0.npc.mask(), NPC_HERO_MASK & !NPC_SSS);
        assert_eq!(parse_full(&raw(&["--play", "--no-hero-probe"])).unwrap().0.npc.mask(), NPC_HERO_MASK & !NPC_HERO_PROBE);
        // `--npc-life` combines with `--play`'s default `--npc-hero`.
        let a = parse_full(&raw(&["--play", "--npc-life"])).unwrap().0;
        assert_eq!(a.npc.mask(), NPC_HERO_MASK | NPC_LIFE_SIM_MASK);
        let a = parse_full(&raw(&["--play", "--npc-hero", "--npc-life"])).unwrap().0;
        assert_eq!(a.npc.mask(), NPC_HERO_MASK | NPC_LIFE_SIM_MASK);
        let a = parse_full(&raw(&["--play", "--resident-seed", "3", "--npc-hero"])).unwrap().0;
        assert_eq!((a.npc.mask(), a.npc.resident_seed), (NPC_HERO_MASK, 3));
        // (round 3, `--play-round3`) the residents come with the play look, beside the hero renderer
        let a = parse_full(&raw(&["--play", "--play-round3", "--resident-seed", "3", "--npc-hero"])).unwrap().0;
        assert_eq!((a.npc.mask(), a.npc.resident_seed), (NPC_HERO_MASK | NPC_LIFE_SIM_MASK, 3));
        let a = parse_full(&raw(&["--play", "--play-look", "--npc-hero"])).unwrap().0;
        assert_eq!(a.npc.mask(), NPC_HERO_MASK, "the hero does not bring the portrait focus");
        let a = parse_full(&raw(&["--play", "--play-look", "--portrait-dof"])).unwrap().0;
        assert_eq!(a.npc.mask(), NPC_HERO_MASK | NPC_PORTRAIT_DOF, "--portrait-dof opts in alongside --play's hero");
        let a = parse_full(&raw(&["--play", "--npc-hero", "--portrait-dof"])).unwrap().0;
        assert_eq!(a.npc.mask(), NPC_HERO_MASK | NPC_PORTRAIT_DOF);
        assert!(
            !play_look_switches().iter().any(|s| {
                s.contains("resident-seed") || s.contains("portrait-dof")
            }),
            "resident-seed and portrait-dof are not part of the play look"
        );
        assert!(crate::parse_args_from(&raw(&["--npc-hero", "--resident-seed", "3"])).is_ok());
        let online = crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--npc-hero", "--resident-seed", "7"]));
        assert!(online.is_ok(), "--connect accepts them");
    }

    #[test]
    fn the_reviewed_switches_are_on_in_the_play_look_each_with_its_kill_switch() {
        // (the blind review of 2026-12-05) on in plain play and the play look; each `--no-` form
        // turns its own switch off and leaves the others on.
        type Get = fn(&Args, &PlayGlobals) -> bool;
        let set: [(&str, Get); 10] = [
            ("arbor2", |a, _| a.props2.arbor2),
            ("leaf-fall", |a, _| a.props2.leaf_fall),
            ("palm-leaflets", |a, _| a.palm_leaflets),
            ("tree-crowns", |_, g| g.tree_crowns == Some(true)),
            ("cinematic-shaders", |a, _| a.look.cinematic_shaders),
            ("night-light", |_, g| g.night_light == Some(true)),
            ("window-glass", |_, g| g.window_glass == Some(true)),
            ("rt-refine", |a, _| a.look.rt_refine),
            ("kit-relief", |_, g| g.kit_relief == Some(true)),
            ("supermarket", |a, _| a.supermarket),
        ];
        for line in [&["--play"][..], &["--play", "--bench", "--play-look"], &["--play", "--quality", "hyper"]] {
            let (a, _, g) = parse_full(&raw(line)).unwrap();
            for (name, on) in &set {
                assert!(on(&a, &g), "--{name} in {line:?}");
            }
        }
        for (name, on) in &set {
            let off = format!("--no-{name}");
            let (a, _, g) = parse_full(&raw(&["--play", &off])).unwrap();
            assert!(!on(&a, &g), "{off}");
            for (other, on) in &set {
                if other != name {
                    assert!(on(&a, &g), "{off} leaves --{other} on");
                }
            }
            let (a, _, g) = parse_full(&raw(&["--play", &off, &format!("--{name}")])).unwrap();
            assert!(on(&a, &g), "the last word wins for --{name}");
            assert!(play_look_switches().contains(&format!("--{name}")) && play_look_switches().contains(&off), "--{name}");
        }
    }

    #[test]
    fn the_market_and_rt_refine_are_on_in_play_and_its_shading_stays_opt_in() {
        // (`--supermarket`, `--rt-refine`: on in plain play and the play look since the blind review
        // of 2026-12-05; `--interior-pbr` still off in plain play, the play look and every tier)
        for line in [&["--play"][..], &["--play", "--bench", "--play-look"], &["--play", "--quality", "hyper"], &["--play", "--quality", "low"]] {
            let a = parse_full(&raw(line)).unwrap().0;
            assert!(a.supermarket && !a.look.interior_pbr && a.look.rt_refine, "{line:?}");
        }
        // a bench without `--play-look` has no play look
        let a = parse_full(&raw(&["--play", "--bench"])).unwrap().0;
        assert!(!a.supermarket && !a.look.interior_pbr && !a.look.rt_refine);
        let a = parse_full(&raw(&["--play", "--no-supermarket", "--no-rt-refine"])).unwrap().0;
        assert!(!a.supermarket && !a.look.rt_refine, "each has its kill switch");
        let a = parse_full(&raw(&["--play", "--supermarket", "--interior-pbr", "--rt-gi", "--rt-refine"])).unwrap().0;
        assert!(a.supermarket && a.look.interior_pbr && a.look.rt_refine && a.look.lighting.rt_gi);
        let a = parse_full(&raw(&["--play", "--supermarket", "--interior-pbr", "--rt-refine", "--no-supermarket", "--no-interior-pbr", "--no-rt-refine"])).unwrap().0;
        assert!(!a.supermarket && !a.look.interior_pbr && !a.look.rt_refine, "the last word wins");
        for s in ["--supermarket", "--no-supermarket", "--rt-refine", "--no-rt-refine"] {
            assert!(play_look_switches().iter().any(|f| f == s), "{s} is part of the play look");
        }
        assert!(!play_look_switches().iter().any(|f| f.contains("interior-pbr")), "--interior-pbr is not part of the play look");
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--supermarket", "--interior-pbr", "--rt-refine"])).is_ok(), "--connect accepts them");
    }

    #[test]
    fn audio_cues_are_off_in_play_and_every_tier_until_asked_for() {
        for line in [&["--play"][..], &["--play", "--bench"], &["--play", "--bench", "--play-look"], &["--play", "--quality", "hyper"], &["--play", "--quality", "low"], &["--play", "--npc-life", "--supermarket"]] {
            assert!(!parse_full(&raw(line)).unwrap().0.audio_cues, "{line:?}");
        }
        assert!(parse_full(&raw(&["--play", "--audio-cues", "--quality", "hyper"])).unwrap().0.audio_cues, "a tier does not undo it");
        assert!(!parse_full(&raw(&["--play", "--audio-cues", "--no-audio-cues"])).unwrap().0.audio_cues, "the last word wins");
        assert!(!play_look_switches().iter().any(|s| s.contains("audio-cues")), "--audio-cues is not part of the play look");
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--audio-cues"])).is_ok(), "--connect accepts it");
        assert!(crate::parse_args_from(&raw(&["--audio-cues"])).is_ok_and(|a| a.audio_cues));
    }

    #[test]
    fn cloud_lab_is_opt_in_and_the_last_switch_wins() {
        for mode in ["--play", "--play-look"] {
            let enabled = |flags: &[&str]| {
                let mut line = vec![mode];
                line.extend_from_slice(flags);
                let args = raw(&line);
                if mode == "--play" {
                    parse_full(&args).unwrap().0.look.sky.cloud_lab
                } else {
                    crate::parse_args_from(&args).unwrap().look.sky.cloud_lab
                }
            };
            assert!(!enabled(&[]));
            assert!(enabled(&["--cloud-lab"]));
            assert!(!enabled(&["--cloud-lab", "--no-cloud-lab"]));
            assert!(enabled(&["--no-cloud-lab", "--cloud-lab"]));
        }
    }

    #[test]
    fn cloud_sculpt_is_on_by_default_across_modes_and_tiers_with_kill_switch() {
        for line in [&["--play"][..], &["--play", "--bench"], &["--play", "--bench", "--play-look"], &["--play", "--quality", "hyper"], &["--play", "--quality", "low"], &["--play", "--volumetric-clouds"]] {
            assert!(parse_full(&raw(line)).unwrap().0.look.sky.cloud_sculpt, "{line:?}");
        }
        assert!(crate::parse_args_from(&raw(&[])).is_ok_and(|a| a.look.sky.cloud_sculpt), "bare default mode enables cloud_sculpt");
        assert!(!parse_full(&raw(&["--play", "--no-cloud-sculpt", "--quality", "hyper"])).unwrap().0.look.sky.cloud_sculpt, "a tier does not undo --no-cloud-sculpt");
        assert!(!parse_full(&raw(&["--play", "--cloud-sculpt", "--no-cloud-sculpt"])).unwrap().0.look.sky.cloud_sculpt, "the last word wins");
        assert!(parse_full(&raw(&["--play", "--no-cloud-sculpt", "--cloud-sculpt"])).unwrap().0.look.sky.cloud_sculpt, "the last word wins");
        assert!(!crate::parse_args_from(&raw(&["--no-sky"])).unwrap().look.sky.cloud_sculpt, "--no-sky turns cloud_sculpt off");
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--no-cloud-sculpt"])).is_ok(), "--connect accepts it");
        assert!(crate::parse_args_from(&raw(&["--no-cloud-sculpt"])).is_ok_and(|a| !a.look.sky.cloud_sculpt));
    }

    #[test]
    fn spectral_sky_is_on_by_default_across_modes_and_tiers_with_kill_switch() {
        for line in [&["--play"][..], &["--play", "--bench"], &["--play", "--bench", "--play-look"], &["--play", "--quality", "hyper"], &["--play", "--quality", "low"], &["--play", "--phys-sky"]] {
            assert!(parse_full(&raw(line)).unwrap().0.look.sky.spectral_sky, "{line:?}");
        }
        assert!(crate::parse_args_from(&raw(&[])).is_ok_and(|a| a.look.sky.spectral_sky), "bare default mode enables spectral_sky");
        assert!(!parse_full(&raw(&["--play", "--no-spectral-sky", "--quality", "hyper"])).unwrap().0.look.sky.spectral_sky, "a tier does not undo --no-spectral-sky");
        assert!(!parse_full(&raw(&["--play", "--spectral-sky", "--no-spectral-sky"])).unwrap().0.look.sky.spectral_sky, "the last word wins");
        assert!(parse_full(&raw(&["--play", "--no-spectral-sky", "--spectral-sky"])).unwrap().0.look.sky.spectral_sky, "the last word wins");
        assert!(!crate::parse_args_from(&raw(&["--no-sky"])).unwrap().look.sky.spectral_sky, "--no-sky turns spectral_sky off");
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--no-spectral-sky"])).is_ok(), "--connect accepts it");
        assert!(crate::parse_args_from(&raw(&["--no-spectral-sky"])).is_ok_and(|a| !a.look.sky.spectral_sky));
    }

    #[test]
    fn npc_life_is_off_in_play_and_every_tier_until_asked_for() {
        use crate::quality::{NPC_HERO_MASK, NPC_LIFE_SIM_MASK, NpcLifeOptions};
        assert_eq!(parse_full(&raw(&["--play", "--bench"])).unwrap().0.npc, NpcLifeOptions::OFF);
        for line in [&["--play"][..], &["--play", "--bench", "--play-look"], &["--play", "--quality", "hyper"], &["--play", "--quality", "low"], &["--play", "--play-round3", "--no-npc-life"]] {
            let npc = parse_full(&raw(line)).unwrap().0.npc;
            assert!(!npc.any_sim() && !npc.props && !npc.dogs(), "residents off on {line:?}");
            assert_eq!(npc.mask(), NPC_HERO_MASK, "hero on by default in play {line:?}");
        }
        assert_eq!(parse_full(&raw(&["--play", "--no-npc-hero"])).unwrap().0.npc, NpcLifeOptions::OFF);
        // (the blind review's round 3) on in the play look with `--play-round3`, alongside the hero renderer
        for line in [&["--play", "--play-round3"][..], &["--play", "--bench", "--play-look", "--play-round3"], &["--play", "--quality", "hyper", "--play-round3"]] {
            let npc = parse_full(&raw(line)).unwrap().0.npc;
            assert_eq!(npc.mask(), NPC_LIFE_SIM_MASK | NPC_HERO_MASK, "{line:?}");
            assert!(npc.dogs(), "{line:?}");
        }
        assert_eq!(parse_full(&raw(&["--play", "--play-round3", "--no-npc-hero"])).unwrap().0.npc, NpcLifeOptions::life(true));
        let on = parse_full(&raw(&["--play", "--npc-life"])).unwrap().0.npc;
        assert_eq!(on.mask(), NPC_LIFE_SIM_MASK | NPC_HERO_MASK);
        assert!(on.routines && on.vehicles && on.social && on.props && on.any_sim());
        let off_life = parse_full(&raw(&["--play", "--npc-life", "--no-npc-life"])).unwrap().0.npc;
        assert!(!off_life.any_sim() && off_life.mask() == NPC_HERO_MASK);
        assert_eq!(parse_full(&raw(&["--play", "--npc-life", "--no-npc-life", "--no-npc-hero"])).unwrap().0.npc, NpcLifeOptions::OFF);
        assert!(play_look_switches().iter().any(|s| s == "--play-round3"), "--npc-life is part of round 3 in the play look");
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--npc-life"])).is_ok(), "--connect accepts it");
    }

    #[test]
    fn the_underwater_environment_parts_are_opt_in_in_play() {
        use eo_render::ocean_life::{ENV_BED_RIPPLES, ENV_PIER_PILES};
        assert_eq!(parse_full(&raw(&["--play"])).unwrap().0.look.habitat_env, 0);
        // (the blind review's round 3) the pier piles alone come with `--play-round3`
        assert_eq!(parse_full(&raw(&["--play", "--play-round3"])).unwrap().0.look.habitat_env, ENV_PIER_PILES);
        assert_eq!(parse_full(&raw(&["--play", "--play-round3", "--no-pier-piles"])).unwrap().0.look.habitat_env, 0);
        let (a, _, _) = parse_full(&raw(&["--play", "--dive-site", "kelp", "--pier-piles", "--bed-ripples"])).unwrap();
        assert_eq!(a.look.habitat_env, ENV_PIER_PILES | ENV_BED_RIPPLES);
        assert!(a.look.ocean_life, "the parts draw with the habitats");
        assert!(play_look_switches().iter().any(|s| s == "--no-pier-piles"), "part of the play look");
        assert!(!play_look_switches().iter().any(|s| s.contains("bed-ripples")), "the other parts are not");
    }

    #[test]
    fn bike_separators_are_opt_in_and_last_switch_wins() {
        for (args, expected) in [
            (vec!["--play", "--streetscape"], None),
            (vec!["--play", "--bike-separators"], Some(true)),
            (vec!["--play", "--bike-separators", "--no-bike-separators"], Some(false)),
        ] {
            let (_, _, flags) = parse_full(&raw(&args)).unwrap();
            assert_eq!(flags.bike_separators, expected);
        }
    }

    #[test]
    fn surveyed_frontages_are_opt_in_and_last_switch_wins() {
        for (args, expected) in [
            (vec!["--play", "--streetscape"], None),
            (vec!["--play", "--streetscape", "--surveyed-frontages"], Some(true)),
            (vec!["--play", "--streetscape", "--surveyed-frontages", "--no-surveyed-frontages"], Some(false)),
        ] {
            let (_, _, flags) = parse_full(&raw(&args)).unwrap();
            assert_eq!(flags.surveyed_frontages, expected);
        }
    }

    #[test]
    fn interactive_play_enables_full_metal_safe_aaa_stack() {
        let (a, o, g) = parse_full(&raw(&["--play"])).unwrap();
        assert_eq!(a.quality, crate::quality::Quality::High);
        assert!(a.kit_detail);
        assert!(a.look.lighting.smooth_time);
        assert!(a.look.look.is_cinematic());
        assert!(a.structures.is_some_and(|s| s.tunnels));
        assert!(a.look.sky.volumetric_clouds && a.look.sky.weather_fx);
        assert!(a.look.ocean_life && a.look.ocean_reef && a.look.coastal_habitat && a.cove_detail && a.underwater_habitats);
        assert!(a.beaver_house && a.house_finishes && a.house_patina && a.house_furniture && a.house_photo);
        assert!(!o.beaver_spawn, "plain --play should keep the downtown spawn while loading the house in the city");
        assert!(a.look.dome_env && a.look.ao_albedo && a.look.occluder_light && a.look.sun_bounce && a.look.screen_gi && a.look.soft_shadows);
        assert!(a.look.sun_bounce_reach, "the sun bounce reaches a wide street's far front");
        assert!(!parse_full(&raw(&["--play", "--no-sun-bounce-reach"])).unwrap().0.look.sun_bounce_reach, "--no-sun-bounce-reach keeps the 32 m gather");
        assert!(a.look.sky.wet_surfaces && a.look.sky.screen_reflect && a.look.sky.wet_relief && a.look.sky.lamp_streaks);
        assert_eq!((a.look.car_materials, a.look.car_contact, a.look.car_reflections, a.look.car_finish), (1, 1, 1, 1));
        assert_eq!((a.look.car_lamps, a.look.car_wet), (0, 0), "car-lamps/car-wet remain opt-in for Apple Metal compiler safety");
        assert!(!a.look.structure_weather && !a.look.car_signals && a.look.injury_fx, "Phase 4A switches remain opt-in with injury_fx enabled by default");
        assert_eq!(g.streetscape, None, "--streetscape remains opt-in");
        assert_eq!(g.aged_signs, None, "--aged-signs remains opt-in until visual-gate review");
        assert_eq!(g.optics_pbr, None, "--optics-pbr remains opt-in until visual-gate review");
        assert_eq!(a.look.sky.cam_bits & eo_render::cine_post::CAM_BIT_ANAMORPHIC, 0, "--anamorphic-lens remains opt-in until visual-gate review");
        assert!(a.look.hyper_tonemap, "--hyper-tonemap is on by default in --play / --play-look");
        assert_eq!(g.auto_merge_gaps, None);
        assert_eq!(g.procedural_signs, None);
        assert_eq!(g.streetscape_traffic_laws, None);
        assert_eq!(g.sidewalk_blend, None, "--sidewalk-blend remains opt-in");
        assert_eq!(g.driveway_cuts, None, "--driveway-cuts remains opt-in");
        assert_eq!(g.real_paving, None, "--real-paving remains opt-in");
        assert_eq!(g.switchback_streets, None, "--switchback-streets remains opt-in");
        assert!(!o.smooth_curb_step, "--smooth-curb-step remains opt-in");
        assert!(o.real_time_clock, "play's world clock runs on the real frame time by default");
        assert!(!parse_full(&raw(&["--play", "--no-real-time-clock"])).unwrap().1.real_time_clock, "--no-real-time-clock restores 1/60 s a frame");
        assert!(parse_full(&raw(&["--play", "--no-real-time-clock", "--real-time-clock"])).unwrap().1.real_time_clock, "last switch wins");
        assert_eq!(g.traffic_incidents, None, "--traffic-incidents remains opt-in");
        assert_eq!(g.traffic_emergencies, None, "--traffic-emergencies remains opt-in");
        assert_eq!(g.injury_fx, None);
        let (a_on, o_on, g_on) = parse_full(&raw(&["--play", "--streetscape", "--streetscape-look", "--smooth-curb-step", "--sidewalk-blend", "--driveway-cuts", "--real-paving", "--switchback-streets", "--structure-weather", "--car-signals", "--traffic-incidents", "--traffic-emergencies", "--no-injury-fx"])).unwrap();
        assert!(a_on.look.structure_weather && a_on.look.car_signals && !a_on.look.injury_fx);
        assert!(o_on.smooth_curb_step);
        assert_eq!(g_on.streetscape, Some(true));
        assert_eq!(g_on.aged_signs, Some(true), "--streetscape + --streetscape-look auto-enables --aged-signs");
        assert_eq!(g_on.sidewalk_blend, Some(true));
        assert_eq!(g_on.driveway_cuts, Some(true));
        assert_eq!(g_on.real_paving, Some(true));
        assert_eq!(g_on.switchback_streets, Some(true));
        assert_eq!(g_on.traffic_incidents, Some(true));
        assert_eq!(g_on.traffic_emergencies, Some(true));
        assert_eq!(g_on.injury_fx, Some(false), "--no-injury-fx must update both Track 1 agents and Track 4 look");
        let (a_off, o_off, g_off) = parse_full(&raw(&["--play", "--streetscape", "--no-streetscape", "--no-auto-merge", "--no-procedural-signs", "--no-streetscape-traffic-laws", "--smooth-curb-step", "--no-smooth-curb-step", "--sidewalk-blend", "--no-sidewalk-blend", "--driveway-cuts", "--no-driveway-cuts", "--real-paving", "--no-real-paving", "--switchback-streets", "--no-switchback-streets", "--structure-weather", "--no-structure-weather", "--car-signals", "--no-car-signals", "--traffic-incidents", "--no-traffic-incidents", "--traffic-emergencies", "--no-traffic-emergencies", "--no-injury-fx", "--injury-fx"])).unwrap();
        assert!(!a_off.look.structure_weather && !a_off.look.car_signals && a_off.look.injury_fx);
        assert!(!o_off.smooth_curb_step);
        assert_eq!(g_off.streetscape, Some(false));
        assert_eq!(g_off.aged_signs, None);
        assert_eq!(parse_full(&raw(&["--play", "--no-aged-signs"])).unwrap().2.aged_signs, Some(false));
        assert_eq!(parse_full(&raw(&["--play", "--optics-pbr"])).unwrap().2.optics_pbr, Some(true));
        assert_eq!(parse_full(&raw(&["--play", "--optics-pbr", "--no-optics-pbr"])).unwrap().2.optics_pbr, Some(false));
        assert_ne!(parse_full(&raw(&["--play", "--anamorphic-lens"])).unwrap().0.look.sky.cam_bits & eo_render::cine_post::CAM_BIT_ANAMORPHIC, 0);
        assert_eq!(parse_full(&raw(&["--play", "--anamorphic-lens", "--no-anamorphic-lens"])).unwrap().0.look.sky.cam_bits & eo_render::cine_post::CAM_BIT_ANAMORPHIC, 0);
        assert!(!parse_full(&raw(&["--play", "--no-hyper-tonemap"])).unwrap().0.look.hyper_tonemap);
        assert!(parse_full(&raw(&["--play", "--no-hyper-tonemap", "--hyper-tonemap"])).unwrap().0.look.hyper_tonemap);
        assert_eq!(parse_full(&raw(&["--play", "--streetscape", "--no-aged-signs"])).unwrap().2.aged_signs, Some(false));
        assert_eq!(parse_full(&raw(&["--play", "--aged-signs"])).unwrap().2.aged_signs, Some(true));
        assert_eq!(g_off.auto_merge_gaps, Some(false));
        assert_eq!(g_off.procedural_signs, Some(false));
        assert_eq!(g_off.streetscape_traffic_laws, Some(false));
        assert_eq!(g_off.sidewalk_blend, Some(false));
        assert_eq!(g_off.driveway_cuts, Some(false));
        assert_eq!(g_off.real_paving, Some(false));
        assert_eq!(g_off.switchback_streets, Some(false));
        assert_eq!(g_off.traffic_incidents, Some(false));
        assert_eq!(g_off.traffic_emergencies, Some(false));
        assert_eq!(g_off.injury_fx, Some(true), "--injury-fx must re-enable both Track 1 agents and Track 4 look");
        // Verify main.rs parse_args_from unifies --no-injury-fx / --injury-fx across agents and look.
        let main_off = crate::parse_args_from(&raw(&["--no-injury-fx"])).unwrap();
        assert!(!main_off.look.injury_fx && !crate::agents::injury_fx());
        let main_on = crate::parse_args_from(&raw(&["--injury-fx"])).unwrap();
        assert!(main_on.look.injury_fx && crate::agents::injury_fx());
        assert!(a.look.sky.night_photometry && a.look.sky.lamp_bounce && a.look.sky.urban_sky && a.look.sky.office_floors && a.look.sky.luminaires && a.props2.luminaires);
        assert_ne!(a.look.nature & eo_render::look::NATURE_FOLIAGE, 0);
        assert_ne!(a.look.nature & eo_render::look::NATURE_LAWN_ALBEDO, 0);
        assert_ne!(a.look.nature & eo_render::look::NATURE_LAWN_PATTERN, 0, "--lawn-pattern is the play look's");
        assert_ne!(a.look.nature & eo_render::look::NATURE_LAWN_TONE, 0, "--lawn-tone is the play look's");
        assert_ne!(a.look.nature & eo_render::look::NATURE_LAWN_KEEP, 0, "--lawn-keep is the play look's");
        assert_eq!(g.mown_grass, Some(true), "--mown-grass is the play look's");
        assert!(a.look.sky.cine_camera);
        assert_ne!(a.look.sky.cam_bits & eo_render::cine_post::CAM_BIT_TONE, 0);
        assert!(g.play_street_defaults && g.play_facade_defaults);
        assert_eq!(g.yard_detail, Some(true));
        assert!(a.props2.tree_keep && a.props2.tree_sizes && a.props2.tree_species);
        assert!(a.props2.inventory_trees, "play includes surveyed trees");
        let (on, _, _) = parse_full(&raw(&["--play", "--inventory-trees"])).unwrap();
        assert!(on.props2.inventory_trees, "--inventory-trees in play");
        let (group, _, _) = parse_full(&raw(&["--play", "--street-trees"])).unwrap();
        assert!(group.props2.inventory_trees, "street trees include the inventory");
        assert!(!a.props2.tree_walk_room && !group.props2.tree_walk_room, "--tree-walk-room is opt-in, not the play look's nor the group's");
        let (on, _, _) = parse_full(&raw(&["--play", "--tree-walk-room"])).unwrap();
        assert!(on.props2.tree_walk_room, "--tree-walk-room in play");
        assert!(a.props2.arbor && a.props2.leaf_pbr);
        assert!(a.props2.tree_impostors, "the far trees as impostors in the play look");
        assert_eq!(g.road_wear, Some(true));
        assert_eq!(g.pavement_age, Some(true));
        assert_eq!(g.street_tapers, Some(true));
        assert_eq!(g.bikeways, Some(true));
        assert_eq!(g.bike_lane_green, Some(true));
        assert_eq!(g.white_posts, None, "--white-posts is opt-in, not the play look's");
        assert_eq!(g.matte_lane_paint, None, "--matte-lane-paint is opt-in, not the play look's");
        let (_, _, g_paint) = parse_full(&raw(&["--play", "--white-posts", "--matte-lane-paint"])).unwrap();
        assert_eq!((g_paint.white_posts, g_paint.matte_lane_paint), (Some(true), Some(true)));
        let (_, _, g_paint) = parse_full(&raw(&["--play", "--white-posts", "--no-white-posts", "--matte-lane-paint", "--no-matte-lane-paint"])).unwrap();
        assert_eq!((g_paint.white_posts, g_paint.matte_lane_paint), (Some(false), Some(false)), "the last switch wins");
        assert_eq!(g.survey_parking, Some(true));
        assert_eq!(g.midblock_crossings, Some(true));
        // (set by `PlayGlobals::apply`, not by parsing: the process-wide switch stays off here)
        assert!(!eo_props::eztree::tree_crowns_enabled(), "parsing leaves --tree-crowns' process switch alone");
        assert_eq!(g.tree_crowns, Some(true), "--tree-crowns is the play look's (the blind review of 2026-12-05)");
        assert_eq!(g.crowd, Some(true));
        assert_eq!(g.people_shading, Some(true));
        assert_eq!(g.people_capsules, Some(true));
        assert_eq!(g.car_panels, Some(true));
        assert_eq!(g.car_density, Some(true));
        assert_eq!(g.traffic_street_plan, Some(true));
    }

    #[test]
    fn bridge_inspection_switches_work_in_play_and_capture() {
        for flag in crate::ROAD_REVIEW_SWITCHES {
            let (_, play, _) = parse_full(&raw(&["--play", "--drive-golden-gate", flag])).unwrap();
            assert!(play.gate_drive);
            crate::parse_args_from(&raw(&[flag])).unwrap();
        }
    }

    #[test]
    fn play_kill_switches_and_quality_override_defaults() {
        let (a, o, g) = parse_full(&raw(&[
            "--play",
            "--quality", "medium",
            "--no-structures",
            "--no-weather-fx",
            "--no-sea-ease",
            "--no-volumetric-clouds",
            "--no-beaver-house",
            "--no-crowd",
            "--no-cine-camera",
            "--no-soft-shadows",
            "--no-wet-surfaces",
            "--no-car-finish",
            "--no-foliage-light",
            "--no-yard-detail",
            "--no-tree-keep",
            "--no-tree-sizes",
            "--no-tree-species",
            "--no-inventory-trees",
            "--no-arbor",
            "--no-leaf-pbr",
            "--no-tree-impostors",
            "--no-road-wear",
            "--no-pavement-age",
            "--no-street-tapers",
            "--no-bikeways",
            "--no-bike-lane-green",
            "--no-white-posts",
            "--no-matte-lane-paint",
            "--no-survey-parking",
            "--no-midblock-crossings",
        ])).unwrap();
        assert_eq!(a.quality, crate::quality::Quality::Medium);
        assert!(a.structures.is_none());
        assert!(!a.look.sky.weather_fx && !a.look.sky.volumetric_clouds);
        assert!(!a.beaver_house && !a.house_photo && !o.beaver_spawn);
        assert!(!a.look.soft_shadows && !a.look.sky.wet_surfaces && !a.look.sky.wet_relief);
        assert_eq!(a.look.car_finish, 0);
        assert_eq!(a.look.nature & eo_render::look::NATURE_FOLIAGE, 0);
        assert!(!a.look.sky.cine_camera);
        assert_eq!(g.yard_detail, Some(false));
        assert!(!a.props2.tree_keep && !a.props2.tree_sizes && !a.props2.tree_species);
        assert!(!a.props2.inventory_trees && !a.props2.tree_walk_room);
        assert!(!a.props2.arbor && !a.props2.leaf_pbr);
        assert!(!a.props2.tree_impostors);
        assert_eq!(g.road_wear, Some(false));
        assert_eq!(g.pavement_age, Some(false));
        assert_eq!(g.street_tapers, Some(false));
        assert_eq!(g.bikeways, Some(false));
        assert_eq!(g.bike_lane_green, Some(false));
        assert_eq!(g.white_posts, Some(false));
        assert_eq!(g.matte_lane_paint, Some(false));
        assert_eq!(g.survey_parking, Some(false));
        assert_eq!(g.midblock_crossings, Some(false));
        assert_eq!(g.crowd, Some(false));
        assert_eq!(g.people_groups, Some(false));
    }

    /// (`--market-brick`, eo-street `special_paving`) Market Street's surveyed brick footways:
    /// on in the play look, `--no-market-brick` turns them off, and the play look's line names both forms.
    #[test]
    fn market_brick_is_a_play_default_with_its_kill_switch() {
        assert_eq!(parse_full(&raw(&["--play"])).unwrap().2.market_brick, Some(true));
        assert_eq!(parse_full(&raw(&["--play", "--no-market-brick"])).unwrap().2.market_brick, Some(false));
        let names = play_look_switches();
        assert!(names.iter().any(|n| n == "--market-brick") && names.iter().any(|n| n == "--no-market-brick"));
    }

    /// (`--one-ground`, `--street-relief`; S16) opt-in: not the play look's, each form parses
    /// in play; the street geometry switches parse.
    #[test]
    fn one_ground_and_street_relief_are_opt_in() {
        let names = play_look_switches();
        for f in ["--one-ground", "--no-one-ground", "--street-relief", "--no-street-relief"] {
            assert!(!names.iter().any(|n| n == f), "{f} is not the play look's");
        }
        for f in ["--road-seams", "--walk-yield-strict", "--junction-ground", "--wall-coping", "--street-ground", "--street-islands", "--cut-slopes", "--street-relief", "--no-street-relief", "--one-ground", "--no-one-ground"] {
            assert!(parse_full(&raw(&["--play", f])).is_ok(), "{f}");
        }
        assert!(!crate::street_geometry_switch("road-seams") && !crate::street_geometry_switch("--no-road-seam"));
        // the terrain surface's switches (the 2 m relief beside the streets) parse in play too
        for &f in eo_landmarks::features::GG3_SWITCHES {
            assert!(parse_full(&raw(&["--play", f])).is_ok(), "{f}");
        }
    }

    #[test]
    fn lawn_pattern_is_a_play_default_with_its_kill_switch() {
        let on = parse_full(&raw(&["--play"])).unwrap().0.look.nature;
        let off = parse_full(&raw(&["--play", "--no-lawn-pattern"])).unwrap().0.look.nature;
        assert_ne!(on & eo_render::look::NATURE_LAWN_PATTERN, 0);
        assert_eq!(off & eo_render::look::NATURE_LAWN_PATTERN, 0, "--no-lawn-pattern turns it off");
        assert_eq!(on & !eo_render::look::NATURE_LAWN_PATTERN, off, "and nothing else");
        // the play look's line (eo-app --play-look) accepts both forms
        let names = play_look_switches();
        assert!(names.iter().any(|n| n == "--lawn-pattern") && names.iter().any(|n| n == "--no-lawn-pattern"));
        // outside the play look it is opt-in, as the other nature bits
        let (a, _, _) = parse_full(&raw(&["--play", "--bench", "--lawn-pattern"])).unwrap();
        assert_ne!(a.look.nature & eo_render::look::NATURE_LAWN_PATTERN, 0);
    }

    #[test]
    fn lawn_tone_and_keep_are_play_defaults_with_their_kill_switches() {
        let on = parse_full(&raw(&["--play"])).unwrap().0.look.nature;
        for (flag, bit) in [("--no-lawn-tone", eo_render::look::NATURE_LAWN_TONE), ("--no-lawn-keep", eo_render::look::NATURE_LAWN_KEEP)] {
            assert_ne!(on & bit, 0, "{flag}: on in the play look");
            let off = parse_full(&raw(&["--play", flag])).unwrap().0.look.nature;
            assert_eq!(off, on & !bit, "{flag} turns its bit off and nothing else");
            let names = play_look_switches();
            assert!(names.iter().any(|n| n == flag) && names.iter().any(|n| *n == flag.replacen("--no-", "--", 1)));
        }
    }

    /// The vegetation programme's wave-1 switches: on in `--play` and `--play-look`, each `--no-`
    /// form turns its own off and nothing else, `--veg-baseline` turns every one off, and the play
    /// look's switch list names both forms.
    #[test]
    fn the_vegetation_programme_switches_are_play_defaults_with_their_kill_switches() {
        let on = parse_full(&raw(&["--play"])).unwrap().0.props2.veg;
        let names = play_look_switches();
        for (yes, no, f) in crate::props::VegSwitches::SWITCHES {
            let mut v = on;
            assert!(*f(&mut v), "{yes}: on in the play look");
            let off = parse_full(&raw(&["--play", no])).unwrap().0.props2.veg;
            let mut want = on;
            *f(&mut want) = false;
            assert_eq!(off, want, "{no} turns its own off and nothing else");
            assert!(names.iter().any(|n| n == yes) && names.iter().any(|n| n == no), "{yes} / {no} in the play look's list");
        }
        let base = parse_full(&raw(&["--play", "--veg-baseline"])).unwrap().0.props2.veg;
        assert!(base.baseline && base.resolved().cook_flags() == eo_props::arbor::CookFlags::OFF && base.resolved().render_bits() == 0);
        assert_eq!(parse_full(&raw(&["--play", "--leaf-diag", "4"])).unwrap().0.props2.veg.leaf_diag, 4);
        assert!(parse_full(&raw(&["--play", "--leaf-diag", "9"])).is_err());
    }

    #[test]
    fn mown_grass_is_a_play_default_with_its_kill_switch() {
        assert_eq!(parse_full(&raw(&["--play"])).unwrap().2.mown_grass, Some(true));
        assert_eq!(parse_full(&raw(&["--play", "--no-mown-grass"])).unwrap().2.mown_grass, Some(false), "--no-mown-grass turns it off");
        assert_eq!(parse_full(&raw(&["--play", "--no-mown-grass", "--mown-grass"])).unwrap().2.mown_grass, Some(true), "the last word wins");
        let names = play_look_switches();
        assert!(names.iter().any(|n| n == "--mown-grass") && names.iter().any(|n| n == "--no-mown-grass"));
        // outside the play look it is left to the command line (eo_landmarks::ground_cover::mown_grass)
        assert_eq!(parse_full(&raw(&["--play", "--bench"])).unwrap().2.mown_grass, None);
    }

    #[test]
    fn cars_fold_in_play_each_part_with_its_kill_switch() {
        // (read from the line alone: the process's own switches stay as the tests beside this find them)
        let of = |line: &[&str]| {
            let mut g = PlayGlobals::default();
            play_look_defaults(&raw(line), &mut base_args(), &mut g);
            (g.car_damage, g.crash_crumple)
        };
        let (on, off) = (Some(true), Some(false));
        assert_eq!(of(&["--play"]), (on, on));
        assert_eq!(of(&["--play", "--no-crash-crumple"]), (on, off), "dents, from a car that stops as a box");
        // nothing folds without the record the dents are kept in
        for line in [&["--no-car-damage"][..], &["--no-car-damage", "--crash-crumple"], &["--no-car-full"], &["--car-full", "--no-car-damage"]] {
            assert_eq!(of(line), (off, off), "{line:?}");
        }
        assert_eq!(of(&["--no-car-full", "--car-damage"]), (on, on), "the last word wins");
        assert_eq!(of(&["--no-crash-crumple", "--crash-crumple"]), (on, on), "the last word wins");
        let names = play_look_switches();
        for name in ["--car-damage", "--no-car-damage", "--crash-crumple", "--no-crash-crumple"] {
            assert!(names.iter().any(|n| n == name), "{name}");
        }
        // a bench without the play look leaves both to its line
        let (_, _, g) = parse_full(&raw(&["--play", "--bench"])).unwrap();
        assert_eq!((g.car_damage, g.crash_crumple), (None, None));
    }

    #[test]
    fn the_cabins_light_is_a_play_default_with_a_kill_switch() {
        let of = |line: &[&str]| {
            let mut g = PlayGlobals::default();
            play_look_defaults(&raw(line), &mut base_args(), &mut g);
            g.car_day_glass
        };
        assert_eq!(of(&["--play"]), Some(true));
        assert_eq!(of(&["--play", "--no-car-day-glass"]), Some(false));
        assert_eq!(parse_full(&raw(&["--play", "--bench"])).unwrap().2.car_day_glass, None);
    }

    #[test]
    fn car_surfaces_are_a_play_default_with_a_kill_switch() {
        let of = |line: &[&str]| {
            let mut g = PlayGlobals::default();
            play_look_defaults(&raw(line), &mut base_args(), &mut g);
            g.car_surfaces
        };
        assert_eq!(of(&["--play"]), Some(true));
        assert_eq!(of(&["--play", "--no-car-surfaces"]), Some(false));
        assert_eq!(of(&["--no-car-surfaces", "--car-surfaces"]), Some(true), "the last word wins");
        let names = play_look_switches();
        assert!(["--car-surfaces", "--no-car-surfaces"].iter().all(|name| names.iter().any(|n| n == name)));
        assert_eq!(parse_full(&raw(&["--play", "--bench"])).unwrap().2.car_surfaces, None);
    }

    #[test]
    fn all_drivers_and_parked_knock_are_play_defaults_with_kill_switches() {
        let of = |line: &[&str]| {
            let mut g = PlayGlobals::default();
            play_look_defaults(&raw(line), &mut base_args(), &mut g);
            (g.all_drivers, g.parked_knock)
        };
        assert_eq!(of(&["--play"]), (Some(true), Some(true)));
        assert_eq!(of(&["--play", "--no-all-drivers", "--no-parked-knock"]), (Some(false), Some(false)));
        let names = play_look_switches();
        for name in ["--all-drivers", "--no-all-drivers", "--parked-knock", "--no-parked-knock"] {
            assert!(names.iter().any(|n| n == name), "{name}");
        }
        // off by default, so no play-look entry; both forms parse
        assert!(!names.iter().any(|n| n == "--parked-occupants"));
        parse_full(&raw(&["--play", "--parked-occupants", "--no-parked-occupants"])).unwrap();
        let (_, _, g) = parse_full(&raw(&["--play", "--bench"])).unwrap();
        assert_eq!((g.all_drivers, g.parked_knock), (None, None));
    }

    #[test]
    fn car_stickers_are_a_play_default_with_their_kill_switch() {
        // (read from the line alone, as above)
        let of = |line: &[&str]| {
            let mut g = PlayGlobals::default();
            play_look_defaults(&raw(line), &mut base_args(), &mut g);
            g.car_decals
        };
        assert_eq!(of(&["--play"]), Some(true));
        for line in [&["--no-car-decals"][..], &["--no-car-full"], &["--car-full", "--no-car-decals"]] {
            assert_eq!(of(line), Some(false), "{line:?}");
        }
        assert_eq!(of(&["--no-car-decals", "--car-decals"]), Some(true), "the last word wins");
        let names = play_look_switches();
        assert!(["--car-decals", "--no-car-decals"].iter().all(|name| names.iter().any(|n| n == name)));
        // a bench without the play look leaves them to its line
        assert_eq!(parse_full(&raw(&["--play", "--bench"])).unwrap().2.car_decals, None);
    }

    #[test]
    fn struck_joints_are_a_play_default_with_their_kill_switch() {
        // (read from the line alone, as above)
        let of = |line: &[&str]| {
            let mut g = PlayGlobals::default();
            play_look_defaults(&raw(line), &mut base_args(), &mut g);
            g.struck_joints
        };
        assert_eq!(of(&["--play"]), Some(true));
        assert_eq!(of(&["--play", "--no-struck-joints"]), Some(false));
        assert_eq!(of(&["--no-struck-joints", "--struck-joints"]), Some(true), "the last word wins");
        let names = play_look_switches();
        assert!(names.iter().any(|n| n == "--struck-joints") && names.iter().any(|n| n == "--no-struck-joints"));
        assert_eq!(parse_full(&raw(&["--play", "--bench"])).unwrap().2.struck_joints, None);
    }

    #[test]
    fn traffic_street_plan_is_a_play_default_with_its_kill_switch() {
        assert_eq!(parse_full(&raw(&["--play"])).unwrap().2.traffic_street_plan, Some(true));
        assert_eq!(parse_full(&raw(&["--play", "--no-traffic-street-plan"])).unwrap().2.traffic_street_plan, Some(false));
        assert_eq!(parse_full(&raw(&["--play", "--no-traffic-street-plan", "--traffic-street-plan"])).unwrap().2.traffic_street_plan, Some(true));
        let mut a = base_args();
        let mut g = PlayGlobals::default();
        play_look_defaults(&raw(&[]), &mut a, &mut g);
        assert_eq!(g.traffic_street_plan, Some(true));
        let mut g_off = PlayGlobals::default();
        play_look_defaults(&raw(&["--no-traffic-street-plan"]), &mut a, &mut g_off);
        assert_eq!(g_off.traffic_street_plan, Some(false));
        let names = play_look_switches();
        assert!(names.iter().any(|n| n == "--traffic-street-plan") && names.iter().any(|n| n == "--no-traffic-street-plan"));
        // Non-play-look bench keeps default off (None) unless explicitly requested.
        assert_eq!(parse_full(&raw(&["--play", "--bench"])).unwrap().2.traffic_street_plan, None);
        assert_eq!(parse_full(&raw(&["--play", "--bench", "--traffic-street-plan"])).unwrap().2.traffic_street_plan, Some(true));
    }

    #[test]
    fn explicit_beaver_house_moves_spawn_to_house() {
        let (a, o, _) = parse_full(&raw(&["--play", "--beaver-house"])).unwrap();
        assert!(a.beaver_house && o.beaver_spawn);
    }

    #[test]
    fn traced_play_keeps_the_city_and_tier_when_scaling_under_load() {
        use crate::quality::Quality;
        use eo_render::drs::{DrsConfig, DrsController};
        for (tier, floor) in [(Quality::High, "0.75"), (Quality::Hyper, "0.85")] {
            let mut line = raw(&[
                "--play", "--quality", tier.name(), "--advanced-pbr", "--rt-shadows", "--path-trace",
                "--rt-reflect", "--adaptive-glass", "--glass-reproject", "--msaa", "1", "--tsr",
                "--render-scale", "1", "--dynamic-res", "60", "--drs-min", floor,
            ]);
            let (mut a, _, _) = parse_full(&line).unwrap();
            crate::ui::apply_play_settings(&eo_ui::settings::Settings::default(), &line, &mut a);
            assert_eq!(a.quality, tier);
            assert!(a.structures.is_some() && a.look.hybrid_rooms && a.look.glass_rt);
            assert!(a.look.rt_shadows && a.look.lighting.path_trace && a.look.lighting.rt_reflect);
            assert_eq!(a.look.pbr.0, eo_render::brdf::PbrFeatures::ALL);
            let sky = a.look.sky;
            assert!(sky.tsr && sky.taa && sky.drs_target_fps == 60.);
            let mut drs = DrsController::new(DrsConfig {
                target_fps: sky.drs_target_fps,
                min_scale: sky.drs_min_scale,
                ..Default::default()
            });
            assert_eq!(drs.active_dims((1920, 1080)), (1920, 1080));
            for _ in 0..120 {
                drs.observe_gpu_ms(35.);
            }
            assert_eq!(drs.current_scale(), floor.parse::<f32>().unwrap());
            line.push("--no-dynamic-res".into());
            let (fixed, _, _) = parse_full(&line).unwrap();
            assert_eq!(fixed.look.sky.drs_target_fps, 0.);
            assert!(fixed.look.lighting.path_trace && fixed.look.glass_rt);
        }
    }

    #[test]
    fn play_bench_keeps_default_medium_tier() {
        let (a, o, g) = parse_full(&raw(&["--play", "--bench"])).unwrap();
        assert!(o.bench);
        assert_eq!(a.quality, crate::quality::Quality::Medium);
        assert!(!a.kit_detail);
        assert!(a.structures.is_none());
        assert!(!a.beaver_house && !a.look.ocean_life && !a.look.dome_env && !a.look.sky.cine_camera);
        assert!(!g.play_street_defaults && !g.play_facade_defaults);
        assert_eq!(g.yard_detail, None);
        assert!(!a.props2.tree_keep && !a.props2.tree_sizes && !a.props2.tree_species && !a.props2.inventory_trees);
        assert!(!a.props2.arbor && !a.props2.leaf_pbr && !a.props2.tree_impostors);
        assert_eq!(g.road_wear, None);
        assert_eq!(g.pavement_age, None);
        assert_eq!(g.street_tapers, None);
        assert_eq!(g.bikeways, None);
        assert_eq!(g.bike_lane_green, None);
        assert_eq!(g.white_posts, None);
        assert_eq!(g.matte_lane_paint, None);
        assert_eq!(g.survey_parking, None);
        assert_eq!(g.midblock_crossings, None);
        assert_eq!(g.crowd, None);
    }

    #[test]
    fn canonical_feature_groups_override_play_defaults() {
        let (a, _, g) = parse_full(&raw(&[
            "--play",
            "--no-street-survey",
            "--no-street-trees",
            "--no-water-detail",
            "--no-underwater-habitats",
            "--no-signals",
            "--no-phys-sky",
            "--no-screen-gi",
            "--no-night-photometry",
            "--no-street-pbr",
        ]))
        .unwrap();
        assert_eq!(g.street_tapers, Some(false));
        assert_eq!(g.bikeways, Some(false));
        assert_eq!(g.survey_parking, Some(false));
        assert_eq!(g.midblock_crossings, Some(false));
        assert!(!a.props2.tree_keep && !a.props2.tree_sizes && !a.props2.tree_species && !a.props2.tree_basins);
        assert!(!a.props2.inventory_trees, "--no-street-trees takes the inventory's trees too");
        assert!(!a.props2.tree_walk_room, "--no-street-trees takes the walk room too");
        assert_eq!(a.look.water_features & eo_render::water::FEAT_WIND, 0);
        assert_ne!(a.look.water_parts_off & eo_water::switches::LEAN, 0);
        assert!(!a.underwater_habitats && !a.look.ocean_life && !a.cove_detail && !a.look.water_optics);
        assert!(!a.props2.signal_light && !a.props2.signal_models && !a.props2.signal_poles);
        assert!(!a.look.sky.phys_sky && !a.look.sky.ap_lut && !a.look.sky.atmosphere);
        assert!(!a.look.screen_gi && !a.look.dome_env && !a.look.sun_bounce && !a.look.occluder_light);
        assert!(!a.look.sky.night_photometry && !a.look.sky.luminaires && !a.props2.luminaires);
        assert!(!g.play_street_defaults && g.road_wear == Some(false) && g.pavement_age == Some(false));
    }

    #[test]
    fn weather_cycle_and_sf_clock_helpers_work() {
        let h = window::sf_clock_hour_now();
        assert!((0.0..24.0).contains(&h), "clock hour {h} out of 0..24");
        let mut m = window::WEATHER_CYCLE[0];
        for i in 0..window::WEATHER_CYCLE.len() {
            assert_eq!(m, window::WEATHER_CYCLE[i]);
            assert!(!window::weather_label(m).is_empty());
            m = window::next_weather(m);
        }
        assert_eq!(m, window::WEATHER_CYCLE[0]);
    }

    #[test]
    fn golden_gate_park_is_part_of_the_play_map_with_its_kill_switches() {
        // (owner, 2026-12-08) the park is a place in the map: every one of its 28 switches is on in
        // `--play` and `--play-look`, at every tier; a bench without the play look leaves it off.
        for line in [
            &["--play"][..],
            &["--play", "--bench", "--play-look"][..],
            &["--play", "--quality", "hyper"][..],
            &["--play", "--quality", "low"][..],
        ] {
            let (a, _, _) = parse_full(&raw(line)).unwrap();
            assert!(!a.capture_park, "{line:?}");
            assert!(a.park_layer_flags().iter().all(|(_, on)| *on), "{line:?} must draw the whole park");
        }
        let (bench, _, _) = parse_full(&raw(&["--play", "--bench"])).unwrap();
        assert!(bench.park_layer_flags().iter().all(|(_, on)| !*on), "a bench without the play look keeps the park off");
        let names = play_look_switches();
        for (off, _) in bench.park_layer_flags() {
            let on = format!("--{}", &off["--no-".len()..]);
            assert!(names.iter().any(|n| n == off) && names.iter().any(|n| *n == on), "{on} is a play-look switch");
        }
        assert!(names.iter().any(|n| n == "--no-golden-gate-park-all"));

        // `--golden-gate-park-all` names the default, so the frame is the same.
        let (base_a, _, base_g) = parse_full(&raw(&["--play"])).unwrap();
        let (all_a, _, all_g) = parse_full(&raw(&["--play", "--golden-gate-park-all"])).unwrap();
        assert_eq!(all_a.park_layer_flags(), base_a.park_layer_flags());
        assert_eq!(format!("{:?}", all_a.look), format!("{:?}", base_a.look));
        assert_eq!(format!("{:?}", all_a.props2), format!("{:?}", base_a.props2));
        assert_eq!(all_g, base_g);

        // Parity between `--play` and `--play-look`, with and without the park.
        for extra in [&[][..], &["--no-golden-gate-park-all"][..]] {
            let play = parse_full(&raw(&[&["--play"][..], extra].concat())).unwrap().0;
            let look = crate::parse_args_from(&raw(&[&["--play-look"][..], extra].concat())).unwrap();
            assert_eq!(play.park_layer_flags(), look.park_layer_flags(), "{extra:?}");
            assert_eq!(crate::bench::shots::look_digest(&play), crate::bench::shots::look_digest(&look), "{extra:?}");
        }

        // Any one `--no-park-*` or `--no-golden-gate-park` clears only that layer.
        for (i, (off_flag, _)) in base_a.park_layer_flags().iter().enumerate() {
            let (overridden, _, _) = parse_full(&raw(&["--play", off_flag])).unwrap();
            for (j, (name, on)) in overridden.park_layer_flags().iter().enumerate() {
                assert_eq!(*on, i != j, "--play {off_flag}: expected {name} = {}", i != j);
            }
        }

        // `--no-golden-gate-park-all` clears all 28; the last form wins.
        let (cleared, _, cleared_g) = parse_full(&raw(&["--play", "--no-golden-gate-park-all"])).unwrap();
        assert!(cleared.park_layer_flags().iter().all(|(_, on)| !*on));
        assert_eq!(cleared_g, base_g);
        assert_eq!(format!("{:?}", cleared.look), format!("{:?}", base_a.look));
        let (again, _, _) = parse_full(&raw(&["--play", "--no-golden-gate-park-all", "--park-birds"])).unwrap();
        for (name, on) in again.park_layer_flags() {
            assert_eq!(on, name == "--no-park-birds", "{name}");
        }
    }

    #[test]
    fn play_accepts_volumetrics_switches_and_weather_marine() {
        let raw = |args: &[&str]| args.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
        let (on, _, _) = parse_full(&raw(&["--play", "--weather", "marine"])).unwrap();
        assert_eq!(on.look.sky.weather, eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Marine));
        assert!(on.look.sky.fog && on.look.sky.shafts && on.look.sky.god_rays && on.look.sky.marine_fog);

        let (off, _, _) = parse_full(&raw(&[
            "--play", "--no-fog", "--no-shafts", "--no-god-rays", "--no-marine-fog",
        ]))
        .unwrap();
        assert!(!off.look.sky.fog && !off.look.sky.shafts && !off.look.sky.god_rays && !off.look.sky.marine_fog);

        let (re_on, _, _) = parse_full(&raw(&[
            "--play", "--no-fog", "--fog", "--no-shafts", "--shafts",
            "--no-god-rays", "--god-rays", "--no-marine-fog", "--marine-fog",
        ]))
        .unwrap();
        assert!(re_on.look.sky.fog && re_on.look.sky.shafts && re_on.look.sky.god_rays && re_on.look.sky.marine_fog);
    }

    #[test]
    fn lounge_camera_lowers_gently_without_clipping_slopes() {
        struct Hill;
        impl eo_player::GroundProvider for Hill {
            fn ground_y(&self, _x: f64, z: f64) -> f64 {
                z * 0.25
            }
        }
        let cw = CollisionWorld::new(Arc::new(Hill), Arc::new(eo_player::BuildingSet::empty()), 1);
        let base = CameraView {
            eye: DVec3::new(0.0, 1.85, 0.0),
            forward: DVec3::Z,
            fov_deg: 55.0,
            body_visible: true,
            roll: 0.0,
        };

        // Zero drop leaves camera unchanged
        let mut v0 = base;
        apply_lounge_camera(&mut v0, &cw, 0.0);
        assert!((v0.eye.y - base.eye.y).abs() < 1e-9);

        // Flat ground lowers smoothly by full drop_m
        let mut v1 = base;
        apply_lounge_camera(&mut v1, &cw, 0.72);
        assert!((v1.eye.y - (base.eye.y - 0.72)).abs() < 1e-9);

        // Uphill lens clamps cleanly at ground_y + 0.38 m so camera never clips terrain
        let mut v2 = CameraView { eye: DVec3::new(0.0, 2.20, 8.0), ..base }; // ground_y(0, 8) = 2.0
        apply_lounge_camera(&mut v2, &cw, 0.72);
        assert!(v2.eye.y >= 2.0 + 0.38 - 1e-9 || (v2.eye.y - 2.20).abs() < 1e-9);
        assert!(v2.eye.y <= 2.20);

        // `--no-lounge` / `--lounge` kill switch defaults on and obeys last-flag-wins across modes
        assert!(parse_full(&raw(&["--play"])).unwrap().0.lounge_motions);
        assert!(!parse_full(&raw(&["--play", "--no-lounge"])).unwrap().0.lounge_motions);
        assert!(parse_full(&raw(&["--play", "--no-lounge", "--lounge"])).unwrap().0.lounge_motions);
        assert!(crate::parse_args_from(&raw(&["--play-look"])).unwrap().lounge_motions);
        assert!(!crate::parse_args_from(&raw(&["--play-look", "--no-lounge"])).unwrap().lounge_motions);
    }

    #[test]
    fn a_car_material_opt_out_survives_installed_workshop_defaults() {
        crate::switch_census::isolated_test("play::play_defaults_tests::a_car_material_opt_out_survives_installed_workshop_defaults", || {
            let start = |flags: &[&str]| {
                let mut line = raw(&["--play", "--vehicle", "sedan"]);
                line.extend(raw(flags));
                enable_local_finishes(&mut line);
                enable_vehicle_workshop(&mut line, || true);
                let (args, _, _) = parse_full(&line).unwrap();
                (args.look.car_materials, args.game.vehicle_materials, args.game.vehicle_workshop)
            };
            for flags in [&["--no-car-materials"][..], &["--car-materials", "--no-car-materials"]] {
                assert_eq!(start(flags), (0, false, false));
            }
            assert_eq!(start(&["--no-car-materials", "--car-materials"]), start(&[]));
            assert_eq!(start(&[]), (1, true, true));
            assert_eq!(start(&["--no-car-materials", "--vehicle-paint", "metallic-cobalt"]), (1, true, false));
        });
    }

    #[test]
    fn automotive_desktop_startup_enables_materials_and_honors_opt_out() {
        let mut args = startup_args(vec![], || true);
        enable_local_finishes(&mut args);
        apply_coupe_tier(&mut args);
        assert!(parse_game(&args).unwrap().vehicle_materials);
        for extra in ["--no-vehicle-materials","--bench","--connect","--no-render"] {
            let mut flags = vec!["--play".to_string(),extra.to_string()];
            let prior=flags.clone();
            enable_local_finishes(&mut flags);
            assert_eq!(flags,prior);
        }
    }

    #[test]
    fn automotive_custom_finishes_keep_other_parts_on_a_sedan() {
        for choice in [
            raw(&["--vehicle-paint", "metallic-cobalt"]),
            raw(&["--vehicle-instance", "VehicleSeatInsert=seat-sand"]),
            raw(&["--vehicle-materials"]),
        ] {
            let mut args = raw(&["--play", "--vehicle", "sedan", "--no-caliper-pbr"]);
            args.extend(choice);
            enable_local_finishes(&mut args);
            let (app, play, _) = parse_full(&args).unwrap();
            assert!(play.vehicle.model == VehicleModel::Sedan);
            assert!(app.game.vehicle_materials && app.look.wheel_finish && app.look.rotor_pbr);
            assert!(!app.look.caliper_pbr);
        }
    }

    #[test]
    fn automotive_wheels_follow_local_finishes_and_respect_explicit_choices() {
        for (flags, expected) in [
            (vec![], true),
            (raw(&["--no-wheel-finish"]), false),
            (raw(&["--no-wheel-finish", "--wheel-finish"]), true),
            (raw(&["--no-vehicle-materials"]), false),
        ] {
            let mut launch = raw(&["--play"]);
            launch.extend(flags);
            let mut args = startup_args(launch, || true);
            enable_local_finishes(&mut args);
            apply_coupe_tier(&mut args);
            assert_eq!(parse_full(&args).unwrap().0.look.wheel_finish, expected);
        }
        let bench = crate::parse_args_from(&raw(&["--vehicle-materials", "--wheel-finish"])).unwrap();
        assert!(bench.look.wheel_finish);
        let mut desktop = startup_args(vec![], || true);
        enable_local_finishes(&mut desktop);
        assert!(parse_full(&desktop).unwrap().0.look.rotor_pbr);
        desktop.push("--no-rotor-pbr".into());
        let look = parse_full(&desktop).unwrap().0.look;
        assert!(!look.rotor_pbr && look.wheel_finish && look.caliper_pbr);
        let mut opt_out = startup_args(raw(&["--play", "--no-caliper-pbr"]), || true);
        enable_local_finishes(&mut opt_out);
        let look = parse_full(&opt_out).unwrap().0.look;
        assert!(!look.caliper_pbr && look.rotor_pbr && look.wheel_finish);
        assert!(crate::parse_args_from(&raw(&["--vehicle-materials", "--caliper-pbr"])).unwrap().look.caliper_pbr);
        assert!(!crate::parse_args_from(&raw(&["--vehicle-materials"])).unwrap().look.wheel_finish);
    }

    #[test]
    fn automotive_workshop_startup_selects_only_an_active_local_export() {
        for active in [false, true] {
            let mut args = startup_args(vec![], || true);
            enable_local_finishes(&mut args);
            enable_vehicle_workshop(&mut args, || active);
            apply_coupe_tier(&mut args);
            let (a, opts, _) = parse_full(&args).unwrap();
            assert_eq!(opts.vehicle.model, VehicleModel::LocalCoupe);
            assert!(a.game.vehicle_materials);
            assert_eq!(a.game.vehicle_workshop, active);
            if active {
                assert!(a.look.rt_contact && !a.look.glass_rt);
                assert!(args.iter().any(|s| s == "--car-rt"));
                args.push("--glass-rt".into());
                let (a, _, _) = parse_full(&args).unwrap();
                assert!(a.look.glass_rt);
            }
        }
        for flag in ["--bench", "--connect", "--no-external", "--no-vehicle-materials", "--no-vehicle-workshop"] {
            let mut args = raw(&["--play", flag]);
            let initial = args.clone();
            enable_vehicle_workshop(&mut args, || panic!("must not consult private exports"));
            assert_eq!(args, initial);
        }
    }

    #[test]
    fn local_coupe_auto_start_opens_in_the_finished_car() {
        for flags in [&[][..], &["--play"]] {
            let args = startup_args(raw(flags), || true);
            let (a, opts, _) = parse_full(&args).unwrap();
            assert!(args.iter().any(|s| s == "--play"));
            assert_eq!(opts.vehicle.model, VehicleModel::LocalCoupe);
            assert!(opts.gate_drive && !opts.bench && a.agents && a.landmarks);
            assert!(a.vehicle_entry && a.vehicle_occupants && opts.coupe_panels);
            assert!(opts.coupe_textures && opts.coupe_optics && a.look.coupe_reflections);
            assert!(a.look.coupe_metallic && a.look.coupe_lens_glass);
            assert!(a.car_detail >= 1 && a.look.car_finish > 0);
            assert_eq!(startup_args(raw(flags), || false), raw(flags));
        }
    }

    #[test]
    fn local_coupe_high_tier_preserves_the_car_and_explicit_choices() {
        let mut args = startup_args(raw(&[]), || true);
        apply_coupe_tier(&mut args);
        let (a, o, g) = parse_full(&args).unwrap();
        assert_eq!(o.vehicle.model, VehicleModel::LocalCoupe);
        assert!(o.gate_drive && o.coupe_optics && o.coupe_textures && o.coupe_panels);
        assert!(a.look.coupe_metallic && a.look.coupe_lens_glass && a.look.coupe_reflections);
        assert!(a.look.car_finish > 0 && a.look.car_materials > 0 && g.car_panels == Some(true));
        assert!(a.play_globals.is_none());
        for flags in [&["--play", "--quality", "medium"][..], &["--play", "--play-look"],
            &["--play", "--vehicle", "sedan"], &["--play", "--bench"], &["--play", "--connect", "local"]] {
            let mut args = startup_args(raw(flags), || true);
            let before = args.clone();
            apply_coupe_tier(&mut args);
            assert_eq!(args, before);
        }
    }

    #[test]
    fn local_coupe_metallic_is_independent_of_reflection_filtering() {
        for (flag, metallic, reflections) in [
            ("--no-coupe-metallic", false, true),
            ("--no-coupe-reflections", true, false),
        ] {
            let args = startup_args(raw(&["--play", flag]), || true);
            let (a, opts, _) = parse_full(&args).unwrap();
            assert_eq!(a.look.coupe_metallic, metallic);
            assert_eq!(a.look.coupe_reflections, reflections);
            assert!(opts.coupe_textures && opts.coupe_optics);
        }
        let (a, _, _) = parse_full(&raw(&["--play", "--vehicle", "sedan"])).unwrap();
        assert!(!a.look.coupe_metallic && !a.look.coupe_lens_glass);
        let args = startup_args(raw(&["--play", "--no-coupe-lens-glass"]), || true);
        let (a, opts, _) = parse_full(&args).unwrap();
        assert!(!a.look.coupe_lens_glass && a.look.coupe_metallic && opts.coupe_optics);
    }

    #[test]
    fn local_coupe_auto_start_respects_location_and_material_overrides() {
        let args = startup_args(raw(&["--play", "--spawn", "10,20", "--no-coupe-optics",
            "--no-coupe-reflections", "--no-coupe-textures", "--car-detail", "2"]), || true);
        let (a, opts, _) = parse_full(&args).unwrap();
        assert_eq!(opts.vehicle.model, VehicleModel::LocalCoupe);
        assert!(!opts.gate_drive && opts.spawn == Some([10., 20., 0.]));
        assert!(!opts.coupe_optics && !opts.coupe_textures && !a.look.coupe_reflections);
        assert_eq!(a.car_detail, 2);
    }

    #[test]
    fn local_coupe_auto_start_does_not_probe_assets_for_other_modes() {
        for flags in [
            &["--ui"][..], &["--connect", "localhost"], &["--bench", "--play"],
            &["--play", "--vehicle", "van"], &["--play", "--no-local-coupe"],
            &["--play", "--no-external"], &["--play", "--no-agents"],
            &["--play", "--tap-script", "1"], &["--play", "--ride-bicycle"],
            &["--play", "--physics-location", "garage"], &["--play", "--drive-boat"],
        ] {
            assert_eq!(startup_args(raw(flags), || panic!("probed for {flags:?}")), raw(flags));
        }
    }

    #[test]
    fn virtual_shadow_maps_in_play_and_bench() {
        let requested = |flags: &[&str]| parse_full(&raw(flags)).unwrap().0.look.virtual_shadow_maps;
        assert!(!requested(&["--play"]));
        assert!(requested(&["--play", "--virtual-shadow-maps"]));
        assert!(!requested(&["--play", "--bench", "--virtual-shadow-maps", "--no-virtual-shadow-maps"]));
        let compact = |flags: &[&str]| parse_full(&raw(flags)).unwrap().0.look.vsm_compact_receivers;
        assert!(compact(&["--play", "--virtual-shadow-maps", "--vsm-compact-receivers"]));
        assert!(!compact(&["--play", "--bench", "--vsm-compact-receivers", "--no-vsm-compact-receivers"]));
    }

    #[test]
    fn stable_car_shadows_switch_works_in_play() {
        assert!(parse_full(&raw(&["--play"])).unwrap().0.look.stable_car_shadows);
        assert!(!parse_full(&raw(&["--play", "--no-stable-car-shadows"])).unwrap().0.look.stable_car_shadows);
        assert!(parse_full(&raw(&["--play", "--no-stable-car-shadows", "--stable-car-shadows"])).unwrap().0.look.stable_car_shadows);
        assert!(!parse_full(&raw(&["--play", "--bench", "--no-stable-car-shadows"])).unwrap().0.look.stable_car_shadows);
    }

    #[test]
    fn subway_switches_parse_in_every_mode_and_stay_opt_in() {
        assert!(!eo_landmarks::features::subway() && !eo_landmarks::features::subway_art());
        for &flag in crate::SUBWAY_SWITCHES {
            assert!(crate::parse_args_from(&raw(&[flag])).is_ok(), "free camera refuses {flag}");
            assert!(crate::parse_args_from(&raw(&["--play-look", flag])).is_ok(), "--play-look refuses {flag}");
            assert!(parse_full(&raw(&["--play", flag])).is_ok(), "--play refuses {flag}");
            assert!(parse_full(&raw(&["--play", "--bench", flag])).is_ok(), "--play --bench refuses {flag}");
            assert!(parse_full(&raw(&["--play", "--bench", "--play-look", flag])).is_ok(), "--play --bench --play-look refuses {flag}");
            assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", flag])).is_ok(), "--connect refuses {flag}");
        }
        // Combined interactive launch line parses cleanly across modes.
        assert!(parse_full(&raw(&["--play", "--subway", "--subway-art", "--no-station-textures", "--no-running-escalators", "--no-lift-interior", "--no-well-daylight"])).is_ok());
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--subway", "--subway-art", "--embarcadero"])).is_ok());
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--subway", "--spawn-subway"])).is_ok());
        // (owner, 2026-12-08) the stations are places in the map: `--subway` and `--subway-art` are
        // on in the play look (`--play`, `--play-look`, every tier), each with its `--no-` form;
        // `--play-round3` no longer names them. The station's own parts keep their own defaults
        // (on with the station), so they are not play-look switches.
        for s in ["station-textures", "running-escalators", "lift-interior", "well-daylight"] {
            assert!(!play_look_switches().iter().any(|f| f.contains(s)), "{s} must not be part of play_look_defaults");
        }
        for line in [&["--play"][..], &["--play", "--play-look"], &["--play", "--quality", "hyper"], &["--play", "--quality", "low"], &["--play", "--no-play-round3"]] {
            let (_, _, g) = parse_full(&raw(line)).unwrap();
            assert!(g.subway == Some(true) && g.subway_art == Some(true), "{line:?} must draw the stations and their art");
        }
        let (_, _, g) = parse_full(&raw(&["--play", "--no-subway"])).unwrap();
        assert!(g.subway == Some(false) && g.subway_art == Some(true), "--no-subway clears the stations alone");
        let (_, _, g) = parse_full(&raw(&["--play", "--no-subway-art"])).unwrap();
        assert!(g.subway == Some(true) && g.subway_art == Some(false), "--no-subway-art keeps the blockout");
        let (_, _, g) = parse_full(&raw(&["--play", "--bench"])).unwrap();
        assert!(g.subway.is_none() && g.subway_art.is_none(), "a bench without the play look leaves the stations as they were");
        let look = crate::parse_args_from(&raw(&["--play-look"])).unwrap();
        assert!(look.play_globals.as_ref().is_some_and(|g| g.subway == Some(true) && g.subway_art == Some(true)), "--play-look draws the stations too");
        // The stations' light is the one round 3 reviewed (`--play-look --subway --subway-art` on the
        // literal line): interior volumes, station patina and station GI, each with its kill switch.
        let lit = |a: &crate::Args| (a.look.interior_volumes, a.look.station_patina, a.look.station_gi);
        let reviewed = crate::parse_args_from(&raw(&["--play-look", "--subway", "--subway-art"])).unwrap();
        assert_eq!(lit(&reviewed), (true, true, true), "the reviewed line lights the stations");
        assert_eq!(lit(&look), lit(&reviewed), "--play-look lights the stations as the reviewed line did");
        for line in [&["--play"][..], &["--play", "--quality", "hyper"], &["--play", "--quality", "low"]] {
            assert_eq!(lit(&parse_full(&raw(line)).unwrap().0), (true, true, true), "{line:?}");
        }
        assert_eq!(lit(&parse_full(&raw(&["--play", "--no-station-patina"])).unwrap().0), (true, false, false), "the GI follows the patina");
        assert_eq!(lit(&parse_full(&raw(&["--play", "--no-station-gi"])).unwrap().0), (true, true, false));
        assert_eq!(lit(&parse_full(&raw(&["--play", "--no-interior-volumes"])).unwrap().0), (false, true, true));
        assert_eq!(lit(&parse_full(&raw(&["--play", "--no-subway"])).unwrap().0), lit(&parse_full(&raw(&["--play", "--bench"])).unwrap().0), "without the stations their light stays as the tier set it");
        // The process-wide switches read from the literal line stay off unless named: the play
        // look turns the stations on through `PlayGlobals::apply`, before the world loads.
        for line in [&["--play"][..], &["--play", "--bench"], &["--play", "--quality", "low"], &["--play", "--quality", "medium"], &["--play", "--quality", "high"], &["--play", "--quality", "hyper"]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
            let f = crate::SubwayFlags::from_args(&raw(line));
            assert!(!f.subway && !f.subway_art, "{line:?} leaves the literal subway switches unset");
        }
        assert!(!eo_landmarks::features::subway() && !eo_landmarks::features::subway_art());
    }

    #[test]
    fn daily_walk_launch_defaults_and_overrides() {
        for flags in [&["--play"][..], &["--play", "--embarcadero"], &["--play", "--no-play-look"],
                      &["--play", "--quality", "hyper"], &["--play", "--bench", "--play-look"]] {
            let mut args = startup_args(raw(flags), || false);
            apply_population_default(&mut args);
            let (a, o, _) = parse_full(&args).unwrap();
            assert!(a.npc.daily && a.npc.any_sim() && a.npc.social && a.npc.vehicles && a.water_life);
            assert!(a.vehicle_occupants && a.vehicle_entry && o.npc_interact && o.pedestrian_physics);
        }
        for flags in [&[][..], &["--play-look"], &["--bench", "--play-look"]] {
            let mut args = raw(flags);
            apply_population_default(&mut args);
            let a = crate::parse_args_from(&args).unwrap();
            assert!(a.npc.daily && a.npc.any_sim() && a.vehicle_occupants && a.water_life);
        }
        let mut online = raw(&["--connect", "local"]);
        apply_population_default(&mut online);
        let connected = crate::net::parse_args_for_test(&online).unwrap();
        assert!(connected.npc.daily && connected.water_life && connected.vehicle_occupants);
        assert!(!connected.vehicle_entry);
        let mut disabled = raw(&["--play", "--no-water-life", "--no-vehicle-occupants"]);
        apply_population_default(&mut disabled);
        let (a, _, _) = parse_full(&disabled).unwrap();
        assert!(a.npc.daily && !a.water_life && !a.vehicle_occupants);
        for flags in [&["--play", "--no-npc-daily"][..], &["--play", "--bench"]] {
            let mut args = raw(flags);
            apply_population_default(&mut args);
            let (a, o, _) = parse_full(&args).unwrap();
            assert!(!a.npc.daily && !a.npc.any_sim() && !o.npc_interact);
        }
    }

    #[test]
    fn daily_walk_enables_interactions_without_changing_other_presets() {
        let args = |flags:&[&str]| parse_full(&flags.iter().map(|s|s.to_string()).collect::<Vec<_>>()).unwrap();
        let (a,o,_) = args(&["--play","--npc-daily"]);
        assert!(a.npc.daily && a.npc.routines && a.npc.social && a.npc.vehicles && a.vehicle_occupants);
        assert!(a.vehicle_entry && o.npc_interact && o.pedestrian_physics);
        let (off,_,_) = args(&["--play","--npc-daily","--no-npc-daily"]);
        let (base,_,_) = args(&["--play"]);
        assert!(!off.npc.daily);
        assert_eq!(off.npc.mask(),base.npc.mask());
        let (a,o,_) = args(&["--play","--npc-daily","--no-npc-interact","--no-vehicle-occupants"]);
        assert!(!o.npc_interact && !a.vehicle_occupants);
    }

    #[test]
    fn embarcadero_spawn_flag_is_opt_in_and_keeps_default_downtown_spawn() {
        // Omitting spawn flags leaves default downtown spawn untouched, even with `--subway --subway-art`.
        for line in [&["--play"][..], &["--play", "--subway"], &["--play", "--subway", "--subway-art"]] {
            let (_, o, _) = parse_full(&raw(line)).unwrap();
            assert!(!o.subway_spawn && o.spawn.is_none(), "{line:?}");
        }
        assert!(parse_full(&raw(&["--play", "--subway", "--embarcadero"])).unwrap().1.subway_spawn);
        assert!(parse_full(&raw(&["--play", "--subway", "--spawn-subway"])).unwrap().1.subway_spawn);
        assert!(!parse_full(&raw(&["--play", "--embarcadero", "--no-embarcadero"])).unwrap().1.subway_spawn);
        assert!(!parse_full(&raw(&["--play", "--spawn-subway", "--no-spawn-subway"])).unwrap().1.subway_spawn);
        assert_eq!(parse_full(&raw(&["--play", "--spawn", "1988.5,-1636.0"])).unwrap().1.spawn, Some([1988.5, -1636.0, 0.0]));
        assert_eq!(parse_full(&raw(&["--play", "--spawn", "1988.5,-1636.0,2.1"])).unwrap().1.spawn, Some([1988.5, -1636.0, 2.1]));
        assert!(parse_full(&raw(&["--play", "--spawn", "1988.5"])).is_err());
        assert!(parse_full(&raw(&["--play", "--spawn", "1,2,3,4"])).is_err());
    }

    /// End-to-end physics check on Embarcadero Station: stairwell openings cut the collision
    /// ground, walking from `embarcadero_spawn` descends onto the concourse (entering the
    /// underground eye-camera region), street-well escalators carry a standing player up, and
    /// Embarcadero's elevator boards and rides between levels.
    #[test]
    fn embarcadero_subway_play_collision_escalators_and_elevator_work() {
        let paths = eo_data::DataPaths::discover().expect("city data");
        let elevation = Arc::new(eo_data::ElevationGrid::load(&paths).expect("elevation"));
        let city = eo_data::City::load(&paths).expect("city");
        let lift_const = eo_assets::placement::PlacementConstants::load().expect("placement").construction_lift_m;

        let dims = eo_landmarks::subway::dimensions().expect("subway dims");
        let station = eo_landmarks::subway::station(crate::station::STATION).expect("Embarcadero station");
        let built = eo_landmarks::subway_deck::build(station, dims, &|x, z| elevation.sample(x, z).unwrap_or(0.0)).expect("Embarcadero deck");
        let (spawn_feet, spawn_yaw) = embarcadero_spawn(&elevation).expect("Embarcadero spawn");

        let concourse_y = built.level_y[&-1];
        assert!(!built.openings.is_empty(), "Embarcadero must open street stairwells");
        assert!(!built.deck.conveyors.is_empty(), "Embarcadero must expose running escalator conveyors");
        assert!(!built.deck.lifts.is_empty(), "Embarcadero must expose station elevator lifts");

        // Build CollisionWorld directly from Embarcadero's AccessSet without mutating global SUBWAY state.
        let decks = eo_net::game::decks_of(&eo_landmarks::access::AccessSet { decks: vec![built.deck.clone()] });
        let ground: Arc<dyn GroundProvider> = Arc::new(ElevationGround(elevation.clone()));
        let buildings = Arc::new(BuildingSet::from_city(&city, lift_const).with_decks(decks));
        let mut cw = CollisionWorld::new(ground, buildings, 1);
        cw.load_blocking(spawn_feet, pworld::LOAD_RADIUS_M);

        // 1. Every stairwell opening cuts the collision heightfield so a downward ray reaches the flight below street level.
        let well = built
            .wells
            .iter()
            .min_by(|a, b| {
                let d = |w: &eo_landmarks::subway_well::Well| (w.p[0] - built.deck.deck_camera.0[0]).hypot(w.p[1] - built.deck.deck_camera.0[2]);
                d(a).total_cmp(&d(b))
            })
            .unwrap();
        let mid_s = (well.s_top + well.s_foot) * 0.5;
        let [ox, oz] = well.xz(mid_s.min(well.open - 0.5), well.half * 0.5);
        let hit = cw
            .raycast(DVec3::new(ox, well.top_y + 1.0, oz), DVec3::NEG_Y, 20.0, pworld::layer::WORLD | pworld::layer::STREET, None)
            .expect("ray down the stairwell must hit the flight");
        assert!(hit.point.y < well.top_y - 0.5, "stairwell opening must cut collision ground (hit y={:.2}, street y={:.2})", hit.point.y, well.top_y);

        // 2. Spawning at `embarcadero_spawn` and walking straight forward enters the stairwell and reaches the concourse.
        let mut p = Player::new(DVec3::new(spawn_feet.x, cw.arrival_y(spawn_feet.x, spawn_feet.z), spawn_feet.z), spawn_yaw);
        for _ in 0..30 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        let mut entered_underground = false;
        let mut min_y = p.character.feet().y;
        for _ in 0..1200 {
            p.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
            let f = p.character.feet();
            min_y = min_y.min(f.y);
            if cw.is_underground(f.x, f.z, f.y) {
                entered_underground = true;
            }
            assert!(f.y > concourse_y - 0.5, "player fell below concourse floor: {f:?} (concourse_y={concourse_y:.2})");
            if (f.y - concourse_y).abs() < 0.25 {
                break;
            }
        }
        let f = p.character.feet();
        assert!(entered_underground, "walking down from embarcadero_spawn must enter cw.is_underground");
        assert!((f.y - concourse_y).abs() < 0.35, "walking down from embarcadero_spawn should reach concourse y={concourse_y:.2}, got {f:?} (min_y={min_y:.2})");

        // 2b. Underground concourse defaults to interior third-person with tightened boom & ceiling clamp.
        let conc_ceil = concourse_y + 3.15;
        let mut cam_view = p.camera_with_bounds(&cw, 1.0 / 60.0, 16.0 / 9.0, true, Some(conc_ceil));
        for _ in 0..90 {
            cam_view = p.camera_with_bounds(&cw, 1.0 / 60.0, 16.0 / 9.0, true, Some(conc_ceil));
        }
        assert!(cam_view.body_visible, "Embarcadero concourse should default to third-person (body_visible=true)");
        assert!(cam_view.fov_deg >= 54.0, "interior third-person should widen FOV, got {:.1}", cam_view.fov_deg);
        let cam_dist = (cam_view.eye - f).length();
        assert!(cam_dist <= 3.0, "interior boom should stay compact (<= 3.0 m), got {cam_dist:.2} m");
        assert!(
            cam_view.eye.y <= conc_ceil - eo_player::camera::on_foot::CEILING_CLEARANCE_M + 1e-5,
            "concourse camera eye y={:.2} must stay below ceiling soffit {:.2}",
            cam_view.eye.y,
            conc_ceil - eo_player::camera::on_foot::CEILING_CLEARANCE_M
        );
        // Pitching steeply down underground must never push the lens through the concourse ceiling.
        p.pitch = 0.85;
        for _ in 0..60 {
            let steep = p.camera_with_bounds(&cw, 1.0 / 60.0, 16.0 / 9.0, true, Some(conc_ceil));
            assert!(
                steep.eye.y <= conc_ceil - eo_player::camera::on_foot::CEILING_CLEARANCE_M + 1e-5,
                "steep pitch underground clipped ceiling: y={:.2}",
                steep.eye.y
            );
        }
        p.pitch = 0.0;

        // 3. Standing still on a real Embarcadero street-well escalator conveyor carries the player up toward the street.
        let conv = built.deck.conveyors.first().expect("street-well escalator conveyor");
        let mid_esc_s = (conv.s_top + conv.s_foot) * 0.5;
        let esc_x = conv.p[0] + conv.u[0] * mid_esc_s - conv.u[1] * conv.x;
        let esc_z = conv.p[1] + conv.u[1] * mid_esc_s + conv.u[0] * conv.x;
        let esc_y = (conv.top_y - (mid_esc_s - conv.s_top).max(0.0) * conv.tan).max(conv.floor_y);
        let mut rider = Player::new(DVec3::new(esc_x, esc_y + 0.05, esc_z), 0.0);
        cw.load_blocking(rider.character.feet(), pworld::LOAD_RADIUS_M);
        for _ in 0..20 {
            rider.fixed_step(&mut cw, &StepInput::default());
        }
        let y_before = rider.character.feet().y;
        for _ in 0..240 {
            rider.fixed_step(&mut cw, &StepInput::default());
        }
        let y_after = rider.character.feet().y;
        assert!(y_after - y_before > 0.7, "Embarcadero escalator must carry a standing player upward (before={y_before:.2}, after={y_after:.2})");

        // 4. Embarcadero station elevators (3-stop Atrium + 2-stop Street) use true interactive
        //    free-walk controls: calling from outside brings the cab & opens doors WITHOUT pushing
        //    the player, walking in with WASD enters the cab with bounded 3rd-person camera,
        //    choosing a floor (`1..=3` or `E`) rides smoothly while keeping free WASD, and arrival
        //    opens doors WITHOUT forced ejection.
        let roster = crate::subway_life::build_roster_from_station(&built, dims);
        let subway_life = crate::subway_life::SubwayLife::from_parts(roster, Vec::new(), &mut cw);
        let shafts = cw.buildings.decks.shafts().to_vec();
        assert!(shafts.len() >= 2, "Embarcadero must expose both Atrium (3-stop) and Street (2-stop) shafts");

        // 4a. 3-stop Atrium elevator: call from Concourse (stop 0) while cab starts at Muni (stop 1),
        //     board freely with WASD, ride to BART (floor 3), return to Concourse (floor 1), walk out.
        let atrium = &shafts[0];
        assert_eq!(atrium.stops.len(), 3, "Atrium shaft must serve Concourse, Muni, BART");
        let conc_stop = &atrium.stops[0];
        let bart_stop = &atrium.stops[2];
        cw.load_blocking(conc_stop.feet, pworld::LOAD_RADIUS_M);
        let inward_yaw = conc_stop.yaw + std::f64::consts::PI;
        let mut lifter = Player::new(conc_stop.feet + DVec3::Y * 0.05, inward_yaw);
        for _ in 0..20 {
            lifter.fixed_step(&mut cw, &StepInput::default());
        }
        assert!(
            matches!(lifter.lift_hud(&cw), Some(eo_player::lift::LiftHud::Call { shaft: 0, stop: 0 })),
            "standing at Embarcadero Concourse lift stop must offer Call Elevator prompt, got {:?}",
            lifter.lift_hud(&cw)
        );
        let before_call = lifter.character.feet();
        lifter.fixed_step(&mut cw, &StepInput { interact: true, ..Default::default() });
        assert!(lifter.lift.is_none(), "Embarcadero station lift must never force legacy LiftRide");
        // Wait for cab to travel up from Muni, settle, and open doors at Concourse with zero push-forward!
        for _ in 0..700 {
            lifter.fixed_step(&mut cw, &StepInput::default());
            assert!(
                (lifter.character.feet() - before_call).length() < 0.03,
                "calling Embarcadero elevator must not push player forward"
            );
            if lifter.lift_shafts[0].stop == 0 && lifter.lift_shafts[0].phase == eo_player::lift::ShaftPhase::Open {
                break;
            }
        }
        assert_eq!(lifter.lift_shafts[0].stop, 0);
        assert_eq!(lifter.lift_shafts[0].phase, eo_player::lift::ShaftPhase::Open);
        assert!(!lifter.in_lift_cab(&cw));

        // Walk voluntarily inside the cab with WASD!
        lifter.yaw = inward_yaw;
        for _ in 0..115 {
            lifter.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        }
        assert!(lifter.in_lift_cab(&cw), "walking through open Embarcadero doors must enter cab");
        assert!(lifter.lift_car(&cw).is_some(), "occupied Embarcadero cab must publish lift_car pose");
        assert!(matches!(lifter.lift_hud(&cw), Some(eo_player::lift::LiftHud::SelectFloor { current_stop: 0, .. })));

        // Choose BART (floor 3) via direct digit key, pan camera 360° & walk during 10.54 m descent!
        lifter.fixed_step(&mut cw, &StepInput { lift_floor: 3, ..Default::default() });
        let mut inside_cab_samples = 0usize;
        let mut prev_rel_y: Option<f64> = None;
        for step_i in 0..2400 {
            let moving = lifter.lift_shafts[0].phase == eo_player::lift::ShaftPhase::Moving;
            let step_input = if moving {
                StepInput { move_x: if (step_i / 45) % 2 == 0 { 0.6 } else { -0.6 }, ..Default::default() }
            } else {
                StepInput::default()
            };
            lifter.fixed_step(&mut cw, &step_input);
            let feet = lifter.character.feet();
            let underground = cw.is_underground(feet.x, feet.z, feet.y);
            let ceil = subway_life.ceiling_y_at(feet);
            if let Some((_, car)) = lifter.lift_car(&cw) {
                let enc = eo_player::camera::CameraEnclosure::lift_car(car);
                let in_cab = enc.contains_feet(feet);
                if in_cab && moving {
                    lifter.yaw += 0.05;
                    lifter.pitch = 0.65 * (step_i as f64 * 0.03).sin();
                } else {
                    lifter.pitch = 0.0;
                }
                let view = lifter.camera_with_bounds(&cw, 1.0 / 60.0, 16.0 / 9.0, underground, ceil);
                if in_cab {
                    inside_cab_samples += 1;
                    let local = enc.to_local(view.eye);
                    let (x_lim, z_back, z_front, y_min, y_max) = enc.inner_bounds();
                    assert!(
                        local.x.abs() <= x_lim + 1e-4
                            && local.y >= y_min - 1e-4 && local.y <= y_max + 1e-4
                            && local.z >= z_back - 1e-4,
                        "Embarcadero elevator camera clipped cab side/back/roof at step {step_i}: local={local:?}, limits=(x<=±{x_lim:.3}, y=[{y_min:.3},{y_max:.3}], z>={z_back:.3})"
                    );
                    if car.doors < 0.65 {
                        assert!(
                            local.z <= z_front + 1e-4,
                            "Embarcadero elevator camera clipped closed front doors at step {step_i}: local_z={:.3} > {z_front:.3}",
                            local.z
                        );
                    }
                    if let Some(c) = ceil {
                        assert!(c > feet.y + 1.8, "lift core ceiling {c:.2} dipped too close to feet {:.2}", feet.y);
                    }
                    if moving {
                        let rel_y = view.eye.y - feet.y;
                        if let Some(py) = prev_rel_y {
                            assert!(
                                (rel_y - py).abs() < 0.12,
                                "Embarcadero lift vertical eye jump at step {step_i}: rel_dy={:.4} m",
                                rel_y - py
                            );
                        }
                        prev_rel_y = Some(rel_y);
                    } else {
                        prev_rel_y = None;
                    }
                }
            }
            if lifter.lift_shafts[0].stop == 2 && lifter.lift_shafts[0].phase == eo_player::lift::ShaftPhase::Open {
                break;
            }
        }
        assert!(inside_cab_samples >= 60, "expected >= 60 inside-cab camera samples, got {inside_cab_samples}");
        assert!(lifter.in_lift_cab(&cw), "arrival at BART must not force-eject player from cab");
        assert!(
            (lifter.character.feet().y - bart_stop.feet.y).abs() < 0.15,
            "lift should deliver player to BART y={:.2}, got {:.2}",
            bart_stop.feet.y,
            lifter.character.feet().y
        );

        // Ride back up to Concourse (floor 1), walk freely out onto Concourse, confirm 3rd-person settles smoothly.
        lifter.fixed_step(&mut cw, &StepInput { lift_floor: 1, ..Default::default() });
        for _ in 0..1600 {
            lifter.fixed_step(&mut cw, &StepInput::default());
            if lifter.lift_shafts[0].stop == 0 && lifter.lift_shafts[0].phase == eo_player::lift::ShaftPhase::Open {
                break;
            }
        }
        assert_eq!(lifter.lift_shafts[0].stop, 0);
        assert!(lifter.in_lift_cab(&cw), "return arrival at Concourse must not force-eject player");
        lifter.yaw = conc_stop.yaw;
        lifter.pitch = 0.0;
        for _ in 0..140 {
            lifter.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        }
        assert!(!lifter.in_lift_cab(&cw), "player should walk freely out of Embarcadero Atrium elevator");
        let mut exit_view = lifter.camera_with_bounds(&cw, 1.0 / 60.0, 16.0 / 9.0, cw.is_underground(lifter.character.feet().x, lifter.character.feet().z, lifter.character.feet().y), subway_life.ceiling_y_at(lifter.character.feet()));
        for _ in 0..90 {
            let f = lifter.character.feet();
            exit_view = lifter.camera_with_bounds(&cw, 1.0 / 60.0, 16.0 / 9.0, cw.is_underground(f.x, f.z, f.y), subway_life.ceiling_y_at(f));
        }
        assert!(
            exit_view.body_visible,
            "Embarcadero landing after lift exit should remain in third-person (feet={:?}, eye={:?}, dist={:.3}, yaw={:.2}, dest_yaw={:.2}, underground={})",
            lifter.character.feet(),
            exit_view.eye,
            (exit_view.eye - (lifter.character.feet() + DVec3::Y * eo_player::camera::on_foot::PIVOT_HEIGHT)).length(),
            lifter.yaw,
            conc_stop.yaw,
            cw.is_underground(lifter.character.feet().x, lifter.character.feet().z, lifter.character.feet().y)
        );

        // 4b. 2-stop Street<->Concourse glass elevator: open doors at Concourse, walk in, quick-ride E to Market St, walk out.
        let street_shaft = &shafts[1];
        assert_eq!(street_shaft.stops.len(), 2, "Street shaft must serve Market Street and Concourse");
        let st_conc = &street_shaft.stops[1];
        let st_mkt = &street_shaft.stops[0];
        cw.load_blocking(st_conc.feet, pworld::LOAD_RADIUS_M);
        let mut st_rider = Player::new(st_conc.feet + DVec3::Y * 0.05, st_conc.yaw + std::f64::consts::PI);
        for _ in 0..20 {
            st_rider.fixed_step(&mut cw, &StepInput::default());
        }
        st_rider.fixed_step(&mut cw, &StepInput { interact: true, ..Default::default() });
        for _ in 0..140 {
            st_rider.fixed_step(&mut cw, &StepInput::default());
            if st_rider.lift_shafts[1].phase == eo_player::lift::ShaftPhase::Open {
                break;
            }
        }
        assert_eq!(st_rider.lift_shafts[1].phase, eo_player::lift::ShaftPhase::Open);
        for _ in 0..115 {
            st_rider.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        }
        assert!(st_rider.in_lift_cab(&cw), "walking into Street elevator at Concourse must enter cab");
        assert_eq!(
            compute_hud_prompt(&st_rider, &cw, Some(&subway_life), None, false, false),
            Some(("E".into(), "Ride to Market Street".into()))
        );
        st_rider.fixed_step(&mut cw, &StepInput { interact: true, ..Default::default() });
        for _ in 0..900 {
            st_rider.fixed_step(&mut cw, &StepInput::default());
            if st_rider.lift_shafts[1].stop == 0 && st_rider.lift_shafts[1].phase == eo_player::lift::ShaftPhase::Open {
                break;
            }
        }
        assert!((st_rider.character.feet().y - st_mkt.feet.y).abs() < 0.15, "Street elevator should reach Market Street");
        assert!(st_rider.in_lift_cab(&cw), "Street elevator must not force-eject on Market Street");
        st_rider.yaw = st_mkt.yaw;
        for _ in 0..140 {
            st_rider.fixed_step(&mut cw, &StepInput { move_y: 1.0, ..Default::default() });
        }
        assert!(!st_rider.in_lift_cab(&cw), "player should walk freely out onto Market Street");
    }

    #[test]
    fn context_vehicle_prompts_follow_reach_and_mount_priority() {
        struct Flat;
        impl GroundProvider for Flat {
            fn ground_y(&self, _: f64, _: f64) -> f64 { 0.0 }
        }
        let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::new(Vec::new(), 0.0)), 1);
        let mut player = Player::new(DVec3::ZERO, 0.0);
        for _ in 0..10 {
            player.fixed_step(&mut cw, &StepInput::default());
        }
        assert_eq!(vehicle_prompt(&player, &cw, || None, |_| true), None);
        player.spawn_vehicle(&mut cw, -2.0, 0.0, 0.0);
        assert_eq!(vehicle_prompt(&player, &cw, || None, |_| true), Some("Enter car"));
        assert_eq!(vehicle_prompt(&player, &cw, || None, |_| false), None);
        assert_eq!(vehicle_prompt(&player, &cw, || Some("Take car"), |_| true), Some("Take car"));
        crate::bicycle::spawn_beside(&mut player, &mut cw, 0).unwrap();
        assert_eq!(vehicle_prompt(&player, &cw, || Some("Take car"), |_| true), Some("Mount bicycle"));
        player.character.teleport_feet(DVec3::X * 20.0);
        assert_eq!(vehicle_prompt(&player, &cw, || None, |_| true), None);
    }

    #[test]
    fn elevator_and_subway_hud_prompts_populate_with_priority() {
        let dims = eo_landmarks::subway::dimensions().expect("subway dims");
        let station = eo_landmarks::subway::station(crate::station::STATION).expect("Embarcadero station");
        let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 0.0).expect("Embarcadero deck");
        let decks = eo_net::game::decks_of(&eo_landmarks::access::AccessSet { decks: vec![built.deck.clone()] });
        struct FlatGround(f64);
        impl GroundProvider for FlatGround {
            fn ground_y(&self, _x: f64, _z: f64) -> f64 {
                self.0
            }
        }
        let ground: Arc<dyn GroundProvider> = Arc::new(FlatGround(0.0));
        let buildings = Arc::new(BuildingSet::new(Vec::new(), 0.0).with_decks(decks));
        let mut cw = CollisionWorld::new(ground, buildings, 1);

        let roster = crate::subway_life::build_roster_from_station(&built, dims);
        let tvm = roster.concourse.fare_lines[0].tvms[0].clone();
        let y = roster.concourse.level_y;
        let mut subway_life = crate::subway_life::SubwayLife::from_parts(roster, Vec::new(), &mut cw);

        // 1. Standing at an Embarcadero elevator stop populates `ui.hud.prompt` with Call Elevator.
        let shaft = cw.buildings.decks.shafts().first().expect("Embarcadero shaft").clone();
        let stop = &shaft.stops[shaft.initial_stop];
        let mut lifter = Player::new(stop.feet + DVec3::Y * 0.05, stop.yaw);
        for _ in 0..10 {
            lifter.fixed_step(&mut cw, &StepInput::default());
        }
        let elev_prompt = compute_hud_prompt(&lifter, &cw, Some(&subway_life), None, false, false)
            .expect("elevator HUD prompt must populate at lift stop");
        assert_eq!(elev_prompt, ("E".into(), "Call Elevator".into()));

        // Verify 3-stop Atrium & 2-stop Street floor-select HUD prompt formatting!
        let three_stop_hud = format_lift_hud_prompt(&eo_player::lift::LiftHud::SelectFloor {
            shaft: 0,
            current_stop: 0,
            stops: vec!["concourse".into(), "light rail platform".into(), "regional rail platform".into()],
        });
        assert_eq!(three_stop_hud, ("1-3".into(), "1 Concourse  2 Muni  3 BART  (E: ride)".into()));
        let two_stop_hud = format_lift_hud_prompt(&eo_player::lift::LiftHud::SelectFloor {
            shaft: 1,
            current_stop: 1,
            stops: vec!["Market Street".into(), "concourse".into()],
        });
        assert_eq!(two_stop_hud, ("E".into(), "Ride to Market Street".into()));

        // Photo and fly mode suppress HUD prompts cleanly.
        assert!(compute_hud_prompt(&lifter, &cw, Some(&subway_life), None, true, false).is_none());
        assert!(compute_hud_prompt(&lifter, &cw, Some(&subway_life), None, false, true).is_none());

        // 2. Standing in front of a Clipper TVM populates the SubwayLife buy-ticket HUD prompt.
        let tvm_feet = DVec3::new(
            tvm.center[0] + tvm.front_dir[0] * (tvm.depth * 0.5 + 0.8),
            y,
            tvm.center[1] + tvm.front_dir[1] * (tvm.depth * 0.5 + 0.8),
        );
        let buyer = Player::new(tvm_feet, 0.0);
        let _ = subway_life.step(1.0 / 60.0, tvm_feet, true, false, &mut cw);
        let tvm_prompt = compute_hud_prompt(&buyer, &cw, Some(&subway_life), None, false, false)
            .expect("TVM HUD prompt must populate");
        assert_eq!(tvm_prompt, ("E".into(), "Buy BART / Clipper Ticket".into()));

        // 3. Standing near a platform bench edge shows the lower-priority W/S sit hint,
        //    while Elevator prompts still take strict top priority.
        if let Some(bench) = subway_life.concourse().benches.first().cloned() {
            let bench_feet = DVec3::new(
                bench.center[0] + bench.v_axis[0] * 0.90,
                bench.floor_y,
                bench.center[1] + bench.v_axis[1] * 0.90,
            );
            let toward_yaw = (-bench.v_axis[0]).atan2(-bench.v_axis[1]);
            let sitter = Player::new(bench_feet, toward_yaw);
            let _ = subway_life.step(1.0 / 60.0, bench_feet, true, false, &mut cw);
            let _ = subway_life.step_bench_sit(
                1.0 / 60.0,
                crate::subway_life::BenchSitInput {
                    feet: bench_feet,
                    look_yaw: toward_yaw,
                    facing_yaw: toward_yaw,
                    move_y: 0.0,
                    eligible: true,
                    ..Default::default()
                },
            );
            let bench_prompt = compute_hud_prompt(&sitter, &cw, Some(&subway_life), None, false, false)
                .expect("bench sit hint must populate");
            assert_eq!(bench_prompt, ("W/S".into(), "Hold W or S to Sit on Bench".into()));
            // Elevator prompt at lift stop still takes top priority over bench hint!
            let elev_over_bench = compute_hud_prompt(&lifter, &cw, Some(&subway_life), None, false, false)
                .expect("elevator priority preserved");
            assert_eq!(elev_over_bench, ("E".into(), "Call Elevator".into()));
        }
    }

    #[test]
    fn npc_living_controls_default_off_parity_and_active_dispatch_priority() {
        use winit::keyboard::KeyCode;

        struct FlatGround;
        impl GroundProvider for FlatGround {
            fn ground_y(&self, _x: f64, _z: f64) -> f64 {
                0.0
            }
        }
        let ground: Arc<dyn GroundProvider> = Arc::new(FlatGround);
        let buildings = Arc::new(BuildingSet::new(Vec::new(), 0.0));
        let cw = CollisionWorld::new(ground, buildings, 1);
        let player = Player::new(DVec3::ZERO, 0.0);

        // 1. Strict default OFF parity: HUD prompt returns None, sprint-bump does not fire,
        //    and KeyF / KeyG / KeyT / KeyX do not dispatch any NPC/story actions.
        let off_ctx = NpcHudContext {
            behavior: false,
            stories: false,
            near_occupied_car: true,
            near_storefront: true,
            near_npc: true,
            toast: Some("Shoved pedestrian"),
        };
        assert!(compute_hud_prompt(&player, &cw, None, Some(&off_ctx), false, false).is_none());

        let mut live_state = NpcLiveState::default();
        assert!(live_state.check_sprint_bump(false, true, 5.2, Some((42, Vec3::ZERO, 0.5)), 10.0).is_none());
        assert!(resolve_occupied_carjack_target(false, true, false, false, false, false, Some((7, 2.0))).is_none());
        for (code, shift) in [
            (KeyCode::KeyT, false),
            (KeyCode::KeyG, false),
            (KeyCode::KeyG, true),
            (KeyCode::KeyX, false),
        ] {
            assert!(
                resolve_npc_key_action(code, shift, true, false, false, false, false, false, Some(1), Some(1), Some(2)).is_none(),
                "OFF parity failed for {code:?} shift={shift}"
            );
        }

        // 2. Active ON dispatch: KeyT, KeyG, Shift+G, KeyX (store vs brandish), KeyF (carjack vs player car).
        assert_eq!(
            resolve_npc_key_action(KeyCode::KeyT, false, true, false, false, false, true, false, Some(11), None, None),
            Some(NpcKeyAction::Greet(11))
        );
        assert_eq!(
            resolve_npc_key_action(KeyCode::KeyG, false, true, false, false, false, true, true, Some(11), Some(12), None),
            Some(NpcKeyAction::Shove(12))
        );
        assert_eq!(
            resolve_npc_key_action(KeyCode::KeyG, true, true, false, false, false, true, true, Some(11), Some(12), None),
            Some(NpcKeyAction::Strike(12))
        );
        assert_eq!(
            resolve_npc_key_action(KeyCode::KeyX, false, true, false, false, false, true, true, None, None, Some(55)),
            Some(NpcKeyAction::RobStore(55))
        );
        assert_eq!(
            resolve_npc_key_action(KeyCode::KeyX, false, true, false, false, false, true, true, None, None, None),
            Some(NpcKeyAction::BrandishWeapon)
        );
        // Photo mode, fly mode, or vehicle boarding suppress NPC keys cleanly.
        assert!(resolve_npc_key_action(KeyCode::KeyG, false, true, true, false, false, true, true, Some(1), Some(1), None).is_none());
        assert!(resolve_npc_key_action(KeyCode::KeyG, false, true, false, true, false, true, true, Some(1), Some(1), None).is_none());
        assert!(resolve_npc_key_action(KeyCode::KeyG, false, true, false, false, true, true, true, Some(1), Some(1), None).is_none());

        // KeyF occupied carjack respects range (3.8 m) and yields to player's own vehicle.
        assert_eq!(
            resolve_occupied_carjack_target(true, true, false, false, false, false, Some((9, 3.5))),
            Some(9)
        );
        assert!(resolve_occupied_carjack_target(true, true, false, false, false, true, Some((9, 2.0))).is_none());
        assert!(resolve_occupied_carjack_target(true, true, false, false, false, false, Some((9, 4.1))).is_none());

        // 3. Active HUD prompt priority: toast > carjack > storefront+NPC > storefront > NPC.
        let mut ctx = NpcHudContext {
            behavior: true,
            stories: true,
            near_occupied_car: true,
            near_storefront: true,
            near_npc: true,
            toast: Some("Carjack attempt"),
        };
        assert_eq!(
            compute_hud_prompt(&player, &cw, None, Some(&ctx), false, false),
            Some(("!".into(), "Carjack attempt".into()))
        );
        ctx.toast = None;
        assert_eq!(
            compute_hud_prompt(&player, &cw, None, Some(&ctx), false, false),
            Some(("F".into(), "Carjack Vehicle".into()))
        );
        ctx.near_occupied_car = false;
        assert_eq!(
            compute_hud_prompt(&player, &cw, None, Some(&ctx), false, false),
            Some(("T/G/X".into(), "Talk · Shove · Rob Store".into()))
        );
        ctx.near_npc = false;
        assert_eq!(
            compute_hud_prompt(&player, &cw, None, Some(&ctx), false, false),
            Some(("X".into(), "Rob Store".into()))
        );
        ctx.near_storefront = false;
        ctx.near_npc = true;
        assert_eq!(
            compute_hud_prompt(&player, &cw, None, Some(&ctx), false, false),
            Some(("T / G".into(), "Talk · Shove".into()))
        );
        ctx.stories = false;
        assert_eq!(
            compute_hud_prompt(&player, &cw, None, Some(&ctx), false, false),
            Some(("T".into(), "Talk".into()))
        );

        // 4. Elevator and Subway prompts strictly outrank NPC living prompts.
        let dims = eo_landmarks::subway::dimensions().expect("subway dims");
        let station = eo_landmarks::subway::station(crate::station::STATION).expect("Embarcadero station");
        let built = eo_landmarks::subway_deck::build(station, dims, &|_, _| 0.0).expect("Embarcadero deck");
        let decks = eo_net::game::decks_of(&eo_landmarks::access::AccessSet { decks: vec![built.deck.clone()] });
        let mut sub_cw = CollisionWorld::new(Arc::new(FlatGround), Arc::new(BuildingSet::new(Vec::new(), 0.0).with_decks(decks)), 1);
        let roster = crate::subway_life::build_roster_from_station(&built, dims);
        let tvm = roster.concourse.fare_lines[0].tvms[0].clone();
        let sub_y = roster.concourse.level_y;
        let mut subway_life = crate::subway_life::SubwayLife::from_parts(roster, Vec::new(), &mut sub_cw);

        let full_npc = NpcHudContext {
            behavior: true,
            stories: true,
            near_occupied_car: true,
            near_storefront: true,
            near_npc: true,
            toast: Some("Shoved pedestrian"),
        };
        let shaft = sub_cw.buildings.decks.shafts().first().expect("shaft").clone();
        let stop = &shaft.stops[shaft.initial_stop];
        let mut lifter = Player::new(stop.feet + DVec3::Y * 0.05, stop.yaw);
        for _ in 0..10 {
            lifter.fixed_step(&mut sub_cw, &StepInput::default());
        }
        assert_eq!(
            compute_hud_prompt(&lifter, &sub_cw, Some(&subway_life), Some(&full_npc), false, false),
            Some(("E".into(), "Call Elevator".into()))
        );
        let tvm_feet = DVec3::new(
            tvm.center[0] + tvm.front_dir[0] * (tvm.depth * 0.5 + 0.8),
            sub_y,
            tvm.center[1] + tvm.front_dir[1] * (tvm.depth * 0.5 + 0.8),
        );
        let buyer = Player::new(tvm_feet, 0.0);
        let _ = subway_life.step(1.0 / 60.0, tvm_feet, true, false, &mut sub_cw);
        assert_eq!(
            compute_hud_prompt(&buyer, &sub_cw, Some(&subway_life), Some(&full_npc), false, false),
            Some(("E".into(), "Buy BART / Clipper Ticket".into()))
        );

        // 5. Sprint-bump cooldown gating (speed >= 3.2 m/s, dist <= 0.85 m, per-NPC 1.2 s cooldown) & 2.5 s toast expiry.
        assert!(live_state.check_sprint_bump(true, true, 3.1, Some((42, Vec3::ZERO, 0.5)), 10.0).is_none());
        assert!(live_state.check_sprint_bump(true, true, 4.0, Some((42, Vec3::ZERO, 0.90)), 10.0).is_none());
        assert_eq!(live_state.check_sprint_bump(true, true, 3.2, Some((42, Vec3::ZERO, 0.85)), 10.0), Some(42));
        // Same NPC within 1.2 s cooldown -> suppressed; different NPC -> fires immediately.
        assert!(live_state.check_sprint_bump(true, true, 4.5, Some((42, Vec3::ZERO, 0.40)), 11.1).is_none());
        assert_eq!(live_state.check_sprint_bump(true, true, 4.5, Some((43, Vec3::ZERO, 0.40)), 11.1), Some(43));
        // Original NPC after 1.2 s cooldown -> fires again.
        assert_eq!(live_state.check_sprint_bump(true, true, 4.5, Some((42, Vec3::ZERO, 0.40)), 11.25), Some(42));

        live_state.show_toast("Shoved pedestrian", 20.0);
        assert_eq!(live_state.active_toast(21.5), Some("Shoved pedestrian"));
        assert!(live_state.active_toast(22.6).is_none());
    }
}
