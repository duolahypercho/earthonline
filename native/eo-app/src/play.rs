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
//! standard player body comes from the pedestrian pool. Use
//! `--test-character ID` to select one of the demo avatars.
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

mod trace;
mod boarding_bench;
mod bicycle_bench;
mod handling_bench;
mod vehicle_scenes;
mod swim_bench; // the scripted swims (`--segments swim_cove,swim_kelp,swim_surf,swim_channel,swim_reef`)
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

use eo_player::vehicle::{VehicleConfig, VehicleModel};

struct PlayOpts {
    vehicle: VehicleConfig,
    contact_physics: bool,
    pedestrian_physics: bool,
    /// (`--npc-interact`; off by default, not in the play look) the on-foot player bumps
    /// and shoves walkers (with the pedestrian physics it turns on) and takes a stopped
    /// simulated car with F.
    npc_interact: bool,
    physics_location: Option<std::path::PathBuf>,
    gate_drive: bool,
    boat_drive: bool,
    bicycle_paint: u32,
    record_physics: bool,
    replay_physics: Option<std::path::PathBuf>,
    dive: Option<String>,
    beaver_spawn: bool,
    interior_eye: bool,
    car_door_animation: bool,
    bench: bool,
    /// Frames per path (default: walk 7200, drive 3600).
    frames: Option<usize>,
    segments: Option<Vec<String>>,
    render: bool,
    collision_threads: usize,
    /// The swimming switches (`--swim-waves`, `--swim-current`, `--swim-surge`, `--swim-entry`; eo-player swim.rs).
    swim: eo_player::swim::SwimOptions,
    /// Explicit frame interval for a play capture. Each route supplies its usual shots by default.
    capture_every: Option<usize>,
}

/// The play look's process-wide switches (statics and the one environment
/// variable the world builders read), set by `play_look_defaults` and applied
/// once before any worker thread starts: by `intercept` for `--play`, by
/// main.rs for `--play-look` (`Args::play_globals`).
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct PlayGlobals {
    play_street_defaults: bool,
    play_facade_defaults: bool,
    yard_detail: Option<bool>,
    species_lod: Option<bool>,
    road_wear: Option<bool>,
    pavement_age: Option<bool>,
    street_tapers: Option<bool>,
    bikeways: Option<bool>,
    bike_lane_green: Option<bool>,
    survey_parking: Option<bool>,
    midblock_crossings: Option<bool>,
    streetscape: Option<bool>,
    market_brick: Option<bool>,
    rocketbox_motions: Option<bool>,
    palm_detail: Option<bool>,
    mown_grass: Option<bool>,
    car_density: Option<bool>,
    car_panels: Option<bool>,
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
    people_contact: Option<bool>,
    people_capsules: Option<bool>,
    people_lamps: Option<bool>,
    people_motion: Option<bool>,
    people_idles: Option<bool>,
    people_gait: Option<bool>,
    // (the blind review of 2026-12-05) switches read by their own crates
    kit_relief: Option<bool>,
    night_light: Option<bool>,
    window_glass: Option<bool>,
    tree_crowns: Option<bool>,
    // (its third round) the underground stations, a world switch, and their baked art
    subway: Option<bool>,
    subway_art: Option<bool>,
}

impl PlayGlobals {
    pub fn apply(&self) {
        use std::sync::atomic::Ordering::Relaxed;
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
        if let Some(v) = self.survey_parking { eo_street::options::set_survey_parking(v); }
        if let Some(v) = self.midblock_crossings { eo_street::options::set_midblock(v); }
        if let Some(v) = self.streetscape { eo_street::options::set_streetscape(v); }
        if let Some(v) = self.market_brick { eo_street::options::set_market_brick(v); }
        if let Some(v) = self.rocketbox_motions { eo_agents::motion::set_enabled(v); }
        if let Some(v) = self.palm_detail { eo_landmarks::features::set_palm_detail(v); }
        if let Some(v) = self.mown_grass { eo_landmarks::ground_cover::set_mown_grass(v); }
        if let Some(v) = self.car_density { crate::agents::set_car_density(v); }
        if let Some(v) = self.car_panels { eo_render::agents::set_car_panels(v); }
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
        if let Some(v) = self.people_contact { eo_render::agents::set_people_contact(v); }
        if let Some(v) = self.people_capsules { eo_render::agents::set_people_capsules(v); }
        if let Some(v) = self.people_lamps { eo_render::agents::set_people_lamps(v); }
        if let Some(v) = self.people_motion { eo_agents::motion::set_steady_heads(v); }
        if let Some(v) = self.people_idles { eo_agents::motion::set_more_idles(v); }
        if let Some(v) = self.people_gait { eo_agents::motion::set_realistic_gait(v); }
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
    }
}

/// The hook main.rs calls: None unless `--play` is on the command line.
pub fn intercept(process_start: Instant) -> Option<Result<()>> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if !raw.iter().any(|a| a == "--play") {
        return None;
    }
    Some(parse_full(&raw).and_then(|(mut args, opts, globals)| {
        let settings_apply = !opts.bench && !raw.iter().any(|a| a == "--no-settings-apply");
        globals.apply();
        if settings_apply {
            if let Some(p) = eo_ui::settings::default_path() {
                let stored = eo_ui::settings::Settings::load(&p);
                crate::ui::apply_play_settings(&stored, &raw, &mut args);
            }
        }
        crate::props::ground_plants::apply(&args);
        eo_kit::typology::set_detail(args.kit_detail);
        eo_render::rt_scene::set_wanted(args.look.lighting.rt_gi || args.look.lighting.rt_reflect || args.look.glass_rt || args.look.rt_shadows);
        eo_render::shade_fix::set_from_args(&raw); // (`--shade-fix`) before any pipeline or the traced library
        eo_render::hybrid_rooms::set_enabled(args.look.hybrid_rooms);
        eo_render::light_balance::set_enabled(eo_render::light_balance::in_args(&raw)); // (`--light-balance`)
        if opts.bench { bench(&args, &opts, process_start) } else { window::run(&args, &opts, &raw, settings_apply, process_start) }
    }))
}

/// main.rs's defaults (`parse_args`), field by field: `Args` has no Default.
fn base_args() -> Args {
    Args {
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
        no_indirect_count: false,
        no_count_emulation: false,
        bounded_draws: false,
        vsync: true,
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
        agent_density: 1,
        bicycle: false,
        vehicle_occupants: false,
        vehicle_entry: false,
        rocketbox: true, // people
        fleet_v4: false, // `--fleet-v4`
        lounge_motions: true, // `--no-lounge` turns off
        test_character: None,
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
        player_contact: false, // set by net.rs (`--connect`)
        landmark_access: true,
        car_detail: 0, // `--car-detail` (quality::Switches)
        play_globals: None, // set below for `--play` and `--play-look`
        npc: crate::quality::NpcLifeOptions::OFF, // `--npc-life`, `--npc-hero`, `--player-dna` (off, also in the play look)
        pigeons: false, // `--pigeons` (off; on in the play look since the blind review of 2026-12-05)
        animal_sounds: true, // `--no-animal-sounds`
        player_dna: None, // `--player-dna`
        supermarket: false, // `--supermarket` (off; on in the play look)
        audio_cues: false, // `--audio-cues` (off, also in the play look)
    }
}

/// Whether `on` is active in `raw`: the last occurrence of `on` or `off` wins; neither uses `default`.
fn flag_default(raw: &[String], on: &str, off: &str, default: bool) -> bool {
    raw.iter().rev().find(|a| *a == on || *a == off).map_or(default, |a| a == on)
}

/// Like `flag_default`, where either an individual sub-flag or its canonical group switch may override `default`.
fn group_flag_default(raw: &[String], on: &str, off: &str, g_on: &str, g_off: &str, default: bool) -> bool {
    raw.iter()
        .rev()
        .find(|a| *a == on || *a == off || *a == g_on || *a == g_off)
        .map_or(default, |a| a == on || a == g_on)
}

#[cfg(test)]
fn parse(raw: &[String]) -> Result<(Args, PlayOpts)> {
    parse_full(raw).map(|(a, o, _)| (a, o))
}

fn parse_full(raw: &[String]) -> Result<(Args, PlayOpts, PlayGlobals)> {
    let mut a = base_args();
    a.bicycle = raw.iter().any(|s| s == "--ride-bicycle")
        && !raw.iter().any(|s| matches!(s.as_str(), "--no-bicycle" | "--no-ride-bicycle"));
    a.boat_interiors = raw.iter().any(|s| s == "--boat-interiors")
        && !raw.iter().any(|s| s == "--no-boat-interiors");
    let mut g = PlayGlobals::default();
    let mut test_character = crate::test_characters::Options::default();
    let mut o = PlayOpts { vehicle: VehicleConfig { model: VehicleModel::Sedan, ..Default::default() }, contact_physics: true, pedestrian_physics: false, npc_interact: false, physics_location: None, gate_drive: false, boat_drive: false, bicycle_paint: eo_agents::hex_packed("#187d7b"), record_physics: false, replay_physics: None, dive: None, beaver_spawn: false, interior_eye: true, car_door_animation: false, bench: false, frames: None, segments: None, render: true, collision_threads: 2, swim: Default::default(), capture_every: None };
    let interactive_play = raw.iter().any(|s| s == "--play") && !raw.iter().any(|s| s == "--bench");
    // The play look: interactive play always, `--play --bench` only when `--play-look` asks
    // (so the walk/drive bench can time the frame the player sees).
    let look_defaults = interactive_play || raw.iter().any(|s| s == "--play-look");
    let mut tier = crate::quality::Switches::default(); // `--quality` and the lighting switches
    if look_defaults {
        play_tier(&mut tier)?;
    }
    let (mut screen_gi, mut wet_surfaces, mut signals) = (None::<bool>, None::<bool>, None::<bool>);
    let mut it = raw.iter();
    while let Some(s) = it.next() {
        if let Some(n) = tier.take(s, it.as_slice().first().map(String::as_str))? {
            it.by_ref().take(n).for_each(drop); // the value it took, if any
            continue;
        }
        if let Some(n) = crate::devlog::consume_cli_flag(s, it.as_slice().first().map(String::as_str)) {
            it.by_ref().take(n).for_each(drop);
            continue;
        }
        if let Some(n) = crate::perf_log::consume_cli_flag(s, it.as_slice().first().map(String::as_str)) {
            it.by_ref().take(n).for_each(drop);
            continue;
        }
        let mut val = || it.next().cloned().ok_or_else(|| anyhow!("{s} needs a value"));
        match s.as_str() {
            "--play" | "--play-look" | "--ui" | "--no-settings-apply" => {}
            "--vehicle" => o.vehicle.model = VehicleModel::parse(&val()?)?,
            "--cargo-kg" => o.vehicle.cargo_kg = val()?.parse()?,
            "--occupants-kg" => o.vehicle.occupants_kg = val()?.parse()?,
            "--drive-golden-gate" => o.gate_drive = true,
            "--ride-bicycle" | "--no-ride-bicycle" | "--no-bicycle" => {}
            "--bicycle-color" => o.bicycle_paint = eo_agents::bicycle::paint(&val()?)?,
            "--drive-boat" => o.boat_drive = true,
            "--walk-scoring" => a.look.cc0 |= eo_render::cc0::RUN_WALK_SCORING,
            "--no-walk-scoring" => a.look.cc0 &= !eo_render::cc0::RUN_WALK_SCORING,
            "--palm-leaflets" => a.palm_leaflets = true,
            "--no-palm-leaflets" => a.palm_leaflets = false,
            "--boat-interiors" | "--no-boat-interiors" => {}
            "--physics-location" => o.physics_location = Some(val()?.into()),
            "--pedestrian-physics" => o.pedestrian_physics = true,
            "--no-pedestrian-physics" => o.pedestrian_physics = false,
            // (`--npc-interact`; off by default) bumps, shoves and car theft; with the pedestrian
            // physics (a later `--no-pedestrian-physics` still wins).
            "--npc-interact" => {
                o.npc_interact = true;
                o.pedestrian_physics = true;
            }
            "--no-npc-interact" => o.npc_interact = false,
            "--contact-physics" => o.contact_physics = true,
            "--no-contact-physics" => o.contact_physics = false,
            "--record-physics" => o.record_physics = true,
            "--replay-physics" => o.replay_physics = Some(val()?.into()),
            "--vehicle-occupants" | "--no-vehicle-occupants" => a.vehicle_occupants = s == "--vehicle-occupants",
            "--vehicle-entry" | "--no-vehicle-entry" => a.vehicle_entry = s == "--vehicle-entry",
            "--car-door-animation" => o.car_door_animation = true,
            "--no-car-door-animation" => o.car_door_animation = false,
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
            "--segments" => o.segments = Some(val()?.split(',').map(|s| s.trim().to_string()).collect()),
            "--no-render" => o.render = false,
            "--collision-threads" => o.collision_threads = val()?.parse::<usize>()?.max(1),
            "--blender-camera" => a.look.blender_camera = true,
            "--no-blender-camera" => a.look.blender_camera = false,
            "--stable-car-shadows" | "--no-stable-car-shadows" => a.look.stable_car_shadows = s == "--stable-car-shadows",
            "--dive-site" => o.dive = Some(val()?.to_string()),
            // the swimmer (eo-player swim.rs): each off by default, its `--no-` form wins when last
            "--swim-waves" | "--no-swim-waves" => o.swim.waves = s == "--swim-waves",
            "--swim-current" | "--no-swim-current" => o.swim.current = s == "--swim-current",
            "--swim-surge" | "--no-swim-surge" => o.swim.surge = s == "--swim-surge",
            "--swim-entry" | "--no-swim-entry" => o.swim.entry = s == "--swim-entry",
            "--swim-rocks" | "--no-swim-rocks" => o.swim.rocks = s == "--swim-rocks",
            "--capture-every" => o.capture_every = Some(val()?.parse::<usize>()?.max(1)),
            "--floating-docks" => a.floating_docks = true,
            "--no-floating-docks" => a.floating_docks = false,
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
            "--out" => a.out_dir = Some(val()?.into()),
            "--cache" => a.cache_dir = Some(val()?.into()),
            "--no-cache" => a.no_cache = true,
            "--no-kit" => a.kit = false,
            "--no-models" => a.models = false,
            "--no-streets" => a.streets = false,
            "--no-pavement-repairs" => {} // main selects the geometry before loading the world
            "--no-osm-way-tags" => {} // main turns the OSM road table off before loading the world
            "--no-agents" => a.agents = false, // agents
            "--no-audio" | "--audio-null" => {} // read by audio::AudioRuntime::start
            "--no-photo-mode" => {} // read by photo.rs (`--no-dof` is handled by quality::Switches + photo.rs)
            "--no-fly-mode" | "--no-map-teleport" => {} // read by fly.rs
            "--no-rocketbox" => a.rocketbox = false, // people
            "--fleet-v4" | "--no-fleet-v4" => a.fleet_v4 = s == "--fleet-v4", // the fleet-v4 car bodies (off by default)
            "--lounge" | "--no-lounge" => a.lounge_motions = s == "--lounge", // ground-lounging loops & controls (on by default)
            "--no-rocketbox-motions" => g.rocketbox_motions = Some(false),
            "--no-props" => a.props = false, // props
            // canonical group 21: walkable landmark decks (`--landmark-access` / `--no-landmark-access`)
            "--landmark-access" => a.landmark_access = true,
            "--no-landmark-access" => a.landmark_access = false,
            // canonical group 14: traffic signals & furniture (`--signals` / `--no-signals`)
            "--signals" | "--no-signals" => {
                let on = s == "--signals";
                signals = Some(on);
                a.props2.set_signals(on);
                a.look.sky.signal_spill = on;
                eo_render::props::set_signal_chroma(on);
                eo_render::props::set_signal_unlit(on);
                eo_render::props::set_signal_hold_all(on);
                eo_render::props::set_signal_unlit_look(on);
                eo_render::props::set_signal_bounce(on);
            }
            s if a.props2.parse_flag(s) => {}
            "--no-thread-priority" => a.perf.thread_priority = false, // hitch
            "--no-submit-pacing" => a.perf.submit_pacing = false,
            "--no-occlusion" => a.perf.occlusion = false,           // occlusion
            "--no-view-detail" => a.perf.view_detail.enabled = false,
            "--agent-density" => a.agent_density = val()?.parse::<u32>()?.clamp(1, 64),
            // read by main's `groundscale_flags`.
            "--ground-scale" | "--height-scale" | "--people-scale" | "--vehicle-scale" => {
                val()?;
            }
            "--low-camera" | "--default-camera" => {}
            s if crate::ROAD_REVIEW_SWITCHES.contains(&s) => {}
            // canonical groups 18 & 26: rear yards and distant tree crowns (applied in `roofs_flags` / `PlayGlobals`),
            // plus `--species-lod` (applied in `roofs_flags`).
            "--yard-detail" | "--no-yard-detail" => g.yard_detail = Some(s == "--yard-detail"),
            "--tree-crowns" | "--no-tree-crowns" | "--species-lod" | "--no-species-lod" => {}
            s if eo_landmarks::suspension::SWITCHES.contains(&s) => {} // eo_landmarks::suspension::features
            s if eo_landmarks::vegetation::GRASS2_SWITCHES.contains(&s) || eo_landmarks::vegetation::GRASS3_SWITCHES.contains(&s) => {} // read by its crate (the grass passes)
            "--no-aerial-ground" => {} // read by eo-render (aerial_ground.rs)
            "--no-deck-ground" => {} // read by eo-data (decks.rs)
            "--no-real-stature" => {} // read by eo-data (stature.rs)
            "--no-hill-outcrops" => {} // read by eo-landmarks (rocks/hills.rs)
            "--no-dolores-park" | "--no-dolores-landmarks" | "--no-dolores-foliage" | "--no-lawn-blades" | "--no-dolores-life" | "--dolores-optics" | "--no-dolores-optics" => {} // read by their crates (Mission Dolores Park 1:1)
            "--no-city-canopy-trees" => {} // read by props/vegetation.rs (park_tree_canopy_ok)
            "--no-lidar-trees" => {} // read by props/lidar_trees.rs
            s if eo_render::shade_fix::SWITCHES.contains(&s) => {} // read by its crate (`--shade-fix`)
            "--no-tree-variety" => {} // read by props/lidar_trees.rs
            "--no-city-relief" => {} // read by eo-render (terrain_detail.rs `cooked`)
            "--no-mountain-collision" => eo_render::farshore::set_close_detail_on(false), // also read by eo-player (world_ground.rs)
            "--no-hillside-grounding" => {} // read by eo-street (grounding.rs)
            "--no-city-planting" => {} // read by props/vegetation.rs
            "--no-ground-cover" => {} // read by eo-landmarks/src/vegetation.rs
            s if s == crate::props::vegetation::CITY_LITHOLOGY_SWITCH => {} // read by props/vegetation.rs (the city's bedrock map)
            s if s == eo_landmarks::vegetation::CITY_GRASS_SWITCH => {} // read by its crate (the city's annual grassland)
            "--no-external" => {} // main's `external_flag`
            "--cc0-4k" | "--no-cc0-4k" => {} // main's `cc0_res_flags`
            "--cc0-res" => {
                val()?;
            }
            // Canonical feature groups & test-locked overrides
            "--soft-shadows" | "--no-soft-shadows" => a.look.soft_shadows = s == "--soft-shadows",
            "--screen-gi" | "--no-screen-gi" => screen_gi = Some(s == "--screen-gi"),
            "--sun-bounce-reach" | "--no-sun-bounce-reach" => a.look.sun_bounce_reach = s == "--sun-bounce-reach",
            "--no-vol-sky-state" | "--no-measured-aerosol" | "--no-wb-high-sun" => {} // eo-look daylight crate switches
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
            "--structure-weather" => a.look.structure_weather = true,
            "--no-structure-weather" => a.look.structure_weather = false,
            "--car-signals" => a.look.car_signals = true,
            "--no-car-signals" => a.look.car_signals = false,
            // the shop rooms' people by the hour: opt-in, not a play-look default until it passes its gate
            "--shop-patrons" | "--no-shop-patrons" => a.look.shop_patrons = s == "--shop-patrons",
            // the cinematic grade's retuned keys: opt-in, not a play-look default until it passes its gate
            "--grade-retune" | "--no-grade-retune" => a.look.grade_retune = s == "--grade-retune",
            // the air and the lens: opt-in, not a play-look default until it passes its gate
            "--air-lens" | "--no-air-lens" => a.look.air_lens = s == "--air-lens",
            // Phase 5/6 cinematic photoreal shaders: opt-in, not a play-look default until it passes its gate
            "--cinematic-shaders" | "--no-cinematic-shaders" => a.look.cinematic_shaders = s == "--cinematic-shaders",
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
            "--cine-camera" | "--no-cine-camera" => {
                let on = s == "--cine-camera";
                a.look.sky.cine_camera = on;
                a.look.sky.cam_bits = if on { eo_render::cine_post::CAM_BITS_ALL } else { 0 };
            }
            "--mown-grass" => g.mown_grass = Some(true),
            "--no-mown-grass" => g.mown_grass = Some(false),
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
            "--camera-hue" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_HUE,
            "--no-camera-hue" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_HUE,
            // (`--npc-life`; off by default, not part of the play look) resident NPC life.
            "--npc-life" | "--no-npc-life" => a.npc = a.npc.relife(s == "--npc-life"),
            "--npc-dogs" | "--no-npc-dogs" => a.npc.no_dogs = s == "--no-npc-dogs",
            "--pigeons" | "--no-pigeons" => a.pigeons = s == "--pigeons", // (off by default, on in the play look)
            "--animal-sounds" | "--no-animal-sounds" => a.animal_sounds = s == "--animal-sounds", // (on with the animals)
            // (`--supermarket`; off by default, on in the play look) the walkable Bay Market.
            "--supermarket" | "--no-supermarket" => a.supermarket = s == "--supermarket",
            // (`--audio-cues`; off by default, not part of the play look) the procedural sound cues.
            "--audio-cues" | "--no-audio-cues" => a.audio_cues = s == "--audio-cues",
            // (`--rt-contact`; off by default, not part of the play look) traced contact grounding.
            "--rt-contact" | "--no-rt-contact" => a.look.rt_contact = s == "--rt-contact",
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
            "--streetscape-look" | "--no-streetscape-look" => {}
            "--facade-glass" | "--no-facade-glass" | "--far-facades" | "--no-far-facades" => {}
            "--far-city" | "--no-far-city" => {} // read by eo_render::facade::far_city_from_args (and the far plane below)
            "--night-light" | "--no-night-light" => {} // (the night-light track; off by default) read by eo_sky::night::night_light
            "--traffic-street-plan" | "--no-traffic-street-plan" => g.traffic_street_plan = Some(s == "--traffic-street-plan"),
            "--no-traffic-passing" | "--no-traffic-model-footprints"
            | "--no-traffic-recycle-spread" | "--no-traffic-lane-openings"
            | "--traffic-bend-braking" | "--no-traffic-bend-braking" => {}
            "--photo-meter" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_METER,
            "--no-photo-meter" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_METER,
            "--camera-chroma" => a.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_CHROMA,
            "--no-camera-chroma" => a.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_CHROMA,
            "--crowd" => g.crowd = Some(true),
            "--no-crowd" => g.crowd = Some(false),
            "--people-shading" => g.people_shading = Some(true),
            "--no-people-shading" => g.people_shading = Some(false),
            "--people-bounce" => g.people_bounce = Some(true),
            "--no-people-bounce" => g.people_bounce = Some(false),
            "--people-contact" => g.people_contact = Some(true),
            "--no-people-contact" => g.people_contact = Some(false),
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
            // (`--car-rt`; off in the play look too) traced reflections on the near cars (main.rs)
            "--car-rt" | "--no-car-rt" => eo_render::agents::set_car_rt(s == "--car-rt"),
            "--people-idles" => g.people_idles = Some(true),
            "--no-people-idles" => g.people_idles = Some(false),
            "--people-gait" => g.people_gait = Some(true),
            "--no-people-gait" => g.people_gait = Some(false),
            "--facade-glass" | "--no-facade-glass" | "--far-facades" | "--no-far-facades" | "--facade-weather" | "--no-facade-weather"
            | "--canyon-glass" | "--no-canyon-glass" | "--far-relief" | "--no-far-relief" | "--facade-patina" | "--no-facade-patina" | "--drip-grime" | "--no-drip-grime"
            | "--window-depth" | "--no-window-depth" | "--room-atlas" | "--no-room-atlas"
            | "--street-pbr" | "--no-street-pbr" | "--street-wear" | "--no-street-wear" | "--street-glare" | "--no-street-glare"
            | "--road-wear" | "--no-road-wear" | "--pavement-age" | "--no-pavement-age" | "--street-tapers" | "--no-street-tapers" | "--bikeways" | "--no-bikeways" | "--survey-parking" | "--no-survey-parking" | "--midblock-crossings" | "--no-midblock-crossings" | "--lot-surface" | "--no-lot-surface" | "--lot-oil" | "--no-lot-oil" | "--lot-cars" | "--no-lot-cars" | "--garage-structures" | "--no-garage-structures" | "--garage-excavation" | "--no-garage-excavation" | "--garage-lights" | "--no-garage-lights" | "--garage-deck-fill" | "--no-garage-deck-fill" | "--garage-enclosure" | "--no-garage-enclosure" | "--garage-deck-finish" | "--no-garage-deck-finish" | "--garage-floor" | "--no-garage-floor" | "--garage-floor-decals" | "--no-garage-floor-decals" | "--garage-patina" | "--no-garage-patina" | "--garage-arrows" | "--no-garage-arrows" | "--garage-pillars" | "--no-garage-pillars" | "--garage-bays" | "--no-garage-bays" | "--garage-recorded-levels" | "--no-garage-recorded-levels" | "--garage-cores" | "--no-garage-cores" | "--garage-ceiling" | "--no-garage-ceiling" | "--kerb-stalls" | "--no-kerb-stalls"
            | "--street-aggregate" | "--no-street-aggregate" | "--plaza-setts" | "--no-plaza-setts" | "--walk-relief" | "--no-walk-relief" | "--matte-wheel-paths" | "--no-matte-wheel-paths" | "--aged-aggregate" | "--no-aged-aggregate" => {}
            // the CC0 set A uses: opt-in, not in the play look (models.rs, eo-landmarks rocks::scan read them)
            s if eo_render::cc0::SET_A_FLAGS.contains(&s) => {}
            // eo-render water.rs reads `--no-sea-ease` from the command line itself
            s if s == eo_render::water::SEA_EASE_SWITCH => {}
            // the underwater environment's opt-in parts (read by apply_cove_look)
            s if eo_render::ocean_life::is_env_switch(s) => {}
            // the underwater light and effects (eo-render water.rs reads them)
            s if eo_render::water::UNDERWATER_FX_SWITCHES.contains(&s) || eo_render::water::UNDERWATER_FX_OPT_IN.contains(&s) => {}
            // a switch the play look reads with no arm above (`--reef-canopy-light` was refused):
            // play_look_defaults reads it from `raw`.
            flag if play_look_switches().iter().any(|n| n == flag) => {}
            // `--stucco-variety`, `--wall-palette-v2` (main.rs `kit_look_switch`)
            flag if crate::kit_look_switch(flag) => {}
            // (`--light-balance`, eo-render light_balance.rs) read from `raw` in `intercept`
            flag if eo_render::light_balance::is_switch(flag) => {}
            // (`--window-glass`; off by default, not in the play look) read by eo_render::hybrid_rooms::window_glass_from_args
            "--window-glass" | "--no-window-glass" => {}
            flag if test_character.parse(flag, &mut val)? => {}
            other => anyhow::bail!("--play: unknown argument {other} (see native/eo-app/src/play.rs)"),
        }
    }
    tier.apply(&mut a);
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
    if let Some(name) = &o.dive {
        anyhow::ensure!(crate::ocean_habitat::STARTS.iter().any(|s| s.0 == name), "unknown swim site {name}; choose bay, black-point, pacific, channel, east-bay, south-bay, shelf, reef or kelp");
        anyhow::ensure!(a.look.ocean_life && a.look.water, "playable dive sites require --underwater-habitats and water");
    }
    if o.boat_drive {
        anyhow::ensure!(!o.bench && o.dive.is_none() && o.physics_location.is_none() && !o.gate_drive && !o.beaver_spawn,
            "--drive-boat selects the interactive starting location");
        anyhow::ensure!(a.look.water && a.props && a.props2.boats && a.props2.features & eo_render::props::F_AFLOAT != 0,
            "--drive-boat requires water, boats and boat motion");
    }
    if a.bicycle {
        anyhow::ensure!(o.bench || a.agents && o.render, "--ride-bicycle needs the agent renderer in interactive play");
        anyhow::ensure!(o.dive.is_none() && !o.gate_drive && !o.boat_drive && o.physics_location.is_none(),
            "--ride-bicycle starts beside the bicycle on land");
    }
    a.boat_interiors |= a.vehicle_entry && !raw.iter().any(|s| s == "--no-boat-interiors");
    a.test_character = test_character.selection(a.agents)?;
    if o.car_door_animation {
        let selected = a.test_character.as_ref().filter(|selected| selected.preview.is_none());
        let has_clips = eo_agents::test_characters::catalogue()?.into_iter().any(|(id, clips)| {
            selected.is_some_and(|selected| selected.id == id)
                && ["car-enter", "car-exit"].iter().all(|name| clips.iter().any(|clip| clip == name))
        });
        anyhow::ensure!(has_clips && o.render, "--car-door-animation needs a demo avatar with both car clips and live rendering");
    }
    anyhow::ensure!(o.bench || (!o.record_physics && o.replay_physics.is_none()), "physics route recording and replay require --play --bench");
    anyhow::ensure!(o.physics_location.is_none() || (!o.bench && o.dive.is_none()), "--physics-location selects the interactive starting location");
    if o.record_physics {
        anyhow::ensure!(o.segments.as_ref().is_none_or(|ss| ss.iter().all(|s| trace::supported_route(s))),
            "--record-physics supports walk_player, drive_player and keyboard_drive");
    }
    o.vehicle.validated()?;
    Ok((a, o, g))
}

/// `--play`'s tier before the switches are read: High, with the grade-separated
/// roads and tunnels; any explicit `--quality`, `--no-structures` or
/// `--no-tunnels` later on the line overrides it. Shared with main.rs for
/// `--play-look`.
pub fn play_tier(tier: &mut crate::quality::Switches) -> Result<()> {
    tier.take("--quality", Some("high"))?;
    tier.take("--structures", None)?;
    tier.take("--tunnels", None)?;
    Ok(())
}

/// The play look over `a` (after `tier.apply` and `apply_cove_look`): every
/// merged feature `--play` promotes to a default, each with its
/// `--no-<feature>` kill switch read from `raw`. Shared with main.rs, so
/// `--shots`, `--scene-cards`, `--clip` and `--bench` with `--play-look` draw
/// exactly the frame the player sees.
pub fn play_look_defaults(raw: &[String], a: &mut Args, g: &mut PlayGlobals) {
    play_look_defaults_with(a, g, &mut |on, off, group| match group {
        Some((g_on, g_off)) => group_flag_default(raw, on, off, g_on, g_off, true),
        None => flag_default(raw, on, off, true),
    });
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

fn play_look_defaults_with(
    a: &mut Args,
    g: &mut PlayGlobals,
    query: &mut dyn FnMut(&str, &str, Option<(&str, &str)>) -> bool,
) {
    // Promote every merged Metal-safe AAA feature group into the default playable game mode
    // while preserving every canonical group switch and granular `--no-<feature>` kill switch.
    // 1. Diveable SF coastal habitats, kelp reefs, rocky intertidal & underwater optics (`--underwater-habitats`)
    let uh = query("--underwater-habitats", "--no-underwater-habitats", None);
    let ocean = query("--ocean-life", "--no-ocean-life", Some(("--underwater-habitats", "--no-underwater-habitats")));
    let reef = ocean && query("--ocean-reef", "--no-ocean-reef", Some(("--underwater-habitats", "--no-underwater-habitats")));
    let coastal = reef && query("--coastal-habitat", "--no-coastal-habitat", Some(("--underwater-habitats", "--no-underwater-habitats")));
    let rocky = coastal && query("--rocky-reef", "--no-rocky-reef", Some(("--underwater-habitats", "--no-underwater-habitats")));
    let water_optics = query("--water-optics", "--no-water-optics", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.underwater_habitats = uh;
    a.look.ocean_life = ocean;
    a.look.ocean_reef = reef;
    a.look.dive_detail = query("--dive-detail", "--no-dive-detail", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.look.coastal_habitat = coastal;
    a.look.reef_materials = rocky && query("--reef-materials", "--no-reef-materials", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.look.dive_daylight = coastal && query("--dive-daylight", "--no-dive-daylight", Some(("--underwater-habitats", "--no-underwater-habitats"))) && water_optics;
    a.look.reef_kelp = rocky && query("--reef-kelp", "--no-reef-kelp", Some(("--underwater-habitats", "--no-underwater-habitats")));
    a.look.reef_canopy_light = rocky && query("--reef-canopy-light", "--no-reef-canopy-light", Some(("--underwater-habitats", "--no-underwater-habitats"))) && water_optics;
    a.look.reef_rocks = rocky && query("--reef-rocks", "--no-reef-rocks", Some(("--underwater-habitats", "--no-underwater-habitats")));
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
    a.look.water_optics = water_optics;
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
    // 3. Street PBR, rear yards, surveyed street trees & surveyed streets
    g.play_street_defaults = query("--street-pbr", "--no-street-pbr", None);
    g.play_facade_defaults = a.look.aaa_buildings != 0;
    g.yard_detail = Some(query("--yard-detail", "--no-yard-detail", None));
    a.props2.tree_keep = query("--tree-keep", "--no-tree-keep", Some(("--street-trees", "--no-street-trees")));
    a.props2.tree_sizes = query("--tree-sizes", "--no-tree-sizes", Some(("--street-trees", "--no-street-trees")));
    a.props2.tree_species = query("--tree-species", "--no-tree-species", Some(("--street-trees", "--no-street-trees")));
    g.road_wear = Some(query("--road-wear", "--no-road-wear", Some(("--street-pbr", "--no-street-pbr"))));
    g.pavement_age = Some(query("--pavement-age", "--no-pavement-age", Some(("--street-pbr", "--no-street-pbr"))));
    g.street_tapers = Some(query("--street-tapers", "--no-street-tapers", Some(("--street-survey", "--no-street-survey"))));
    g.bikeways = Some(query("--bikeways", "--no-bikeways", Some(("--street-survey", "--no-street-survey"))));
    // the bike lane's green at the standards' colour (eo-street `bikeway::srgb_bytes`; with `--bikeways`)
    g.bike_lane_green = Some(query("--bike-lane-green", "--no-bike-lane-green", None));
    g.survey_parking = Some(query("--survey-parking", "--no-survey-parking", Some(("--street-survey", "--no-street-survey"))));
    g.midblock_crossings = Some(query("--midblock-crossings", "--no-midblock-crossings", Some(("--street-survey", "--no-street-survey"))));
    // Market Street's footways in the surveyed red brick herringbone (eo-street `special_paving`, HALS CA-164)
    g.market_brick = Some(query("--market-brick", "--no-market-brick", None));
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
    a.props2.leaf_fall = query("--leaf-fall", "--no-leaf-fall", None);
    a.palm_leaflets = query("--palm-leaflets", "--no-palm-leaflets", None);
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
    a.look.sky.sky_ground_light = query("--sky-ground-light", "--no-sky-ground-light", None);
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
    g.car_panels = Some(query("--car-panels", "--no-car-panels", Some(("--car-finish", "--no-car-finish"))));
    g.car_density = Some(query("--car-density", "--no-car-density", Some(("--car-finish", "--no-car-finish"))));
    g.traffic_street_plan = Some(query("--traffic-street-plan", "--no-traffic-street-plan", None));
    if a.look.car_lamps > 0 || a.look.car_wet > 0 {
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
    // V8. The street's ground plants (eo-props `ground_plants`; the owner's word of 2026-11-29:
    // default in the game): every part on, each `--no-<part>` turning its part off and
    // `--no-ground-plants` all of them.
    let all = query("--ground-plants", "--no-ground-plants", None);
    a.props2.ground_plants = 0;
    for (on, off, bit) in eo_props::ground_plants::PARTS {
        if query(on, off, None) && all {
            a.props2.ground_plants |= bit;
        }
    }
    // 10. Camera model under cinematic look (tone, white balance, lens halation, flare, print)
    a.look.sky.cine_camera = a.look.look.is_cinematic() && query("--cine-camera", "--no-cine-camera", None);
    if a.look.sky.cine_camera {
        let mut cb = 0u32;
        for (on, off, bit) in [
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
        ] {
            if query(on, off, None) {
                cb |= bit;
            }
        }
        // (`--camera-chroma`: opt-in until a blind panel judges it) kept as the line set it
        a.look.sky.cam_bits = cb | (a.look.sky.cam_bits & eo_render::cine_post::CAM_BIT_CHROMA);
    } else {
        a.look.sky.cam_bits = 0;
    }
    // 10b. Pillar 5 camera & post-processing polish (on in --play / --play-look; every switch individually toggleable)
    a.look.sky.taa_polish = query("--taa-polish", "--no-taa-polish", None);
    a.look.sky.rcas = query("--rcas", "--no-rcas", None);
    a.look.sky.auto_exposure_v2 = query("--auto-exposure-v2", "--no-auto-exposure-v2", None);
    a.look.sky.dof = query("--dof", "--no-dof", None);
    a.look.sky.motion_blur = query("--motion-blur", "--no-motion-blur", None);
    a.look.sky.bloom_karis = query("--bloom-karis", "--no-bloom-karis", None);
    // 10c. Hardware RT glass reflections and Stage 2 Hybrid 3D rooms
    // (on in --play / --play-look; off in plain/tier runs; every switch individually toggleable).
    let glass_rt = query("--glass-rt", "--no-glass-rt", None);
    a.look.glass_rt = glass_rt;
    if glass_rt {
        if query("--rt-reflect", "--no-rt-reflect", None) {
            a.look.lighting.rt_reflect = true;
        }
        a.look.unified_reflect = true;
        a.look.window_sunlight = true;
    }
    // (`--rt-shadows`: out of the play look since 2026-12-03, opt-in as in every tier: it
    // cut straight-edged sunlit blocks into the leaf shadows on the road, PR #49's street
    // regression; the tier's own switch, `quality.rs`, still turns it on.)
    let hybrid_rooms = query("--hybrid-rooms", "--no-hybrid-rooms", None);
    a.look.hybrid_rooms = hybrid_rooms;
    if hybrid_rooms {
        a.look.window_sunlight = true;
    }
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
    // 12. (the blind review's third round, 2026-12-05) the residents (4-0-1 where they show),
    // the pigeons (0-1-4), the pier piles (1-0-4), the underground stations (5-0 on both street
    // poses) and their baked art (5-0 on both platforms). The residents' parts alone: the hero
    // renderer's switches and `--no-npc-dogs` stay as they were given.
    let life = query("--npc-life", "--no-npc-life", None);
    (a.npc.routines, a.npc.vehicles, a.npc.social, a.npc.props) = (life, life, life, life);
    a.pigeons = query("--pigeons", "--no-pigeons", None);
    let piles = eo_render::ocean_life::ENV_PIER_PILES;
    if query("--pier-piles", "--no-pier-piles", None) {
        a.look.habitat_env |= piles;
    } else {
        a.look.habitat_env &= !piles;
    }
    g.subway = Some(query("--subway", "--no-subway", None));
    g.subway_art = Some(query("--subway-art", "--no-subway-art", None));
}

fn load_world(args: &Args) -> Result<World> {
    crate::load_world_with_footways(args, true)
}

/// The collision world over the loaded city: every footprint as its JS prism
/// (lifted by the construction lift the renderer uses), standing on the drawn
/// street surface (eo-street: carpet, carriageway, kerbs, sidewalks) when the
/// streets are loaded, else on the elevation grid.
fn collision_world(
    world: &World,
    threads: usize,
    access: bool,
) -> Result<(CollisionWorld, Option<crate::house::Door>)> {
    let lift = eo_assets::placement::PlacementConstants::load()?.construction_lift_m;
    let mut buildings = BuildingSet::from_city(&world.city, lift);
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
        Arc::new(
            eo_player::WorldGround::with_farshore(ground, elevation, world.farshore.clone())
                .with_detail_or_cached_relief()
                .with_outcrops(outcrops),
        )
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
    let ground = crate::ocean_habitat::swim_ground(world, ground);
    let mut collision = CollisionWorld::new(ground, Arc::new(buildings.with_decks(decks)), threads);
    // (the door's leaf is cut from the scene's vertices: once the renderer has taken them, as
    // in the play bench's routes, there is no door to open and the doorway keeps its collision)
    let door = world.house.as_ref().filter(|_| !world.scene_released).map(|house| {
        crate::house::Door::new(house, &world.scene, world.house_vertex_base, &mut collision)
    }).transpose()?;
    Ok((collision, door))
}

/// The park, furnished rooms and boat decks can use the character’s eye height.
fn player_view(player: &mut Player, cw: &CollisionWorld, world: &World, eye_camera: bool, dt: f64, aspect: f64) -> CameraView {
    let view = player.camera(cw, dt, aspect);
    let feet = player.character.feet();
    // an interior: the park, the house, a station under the ground (`--subway`) or a lift's car, seen from the eye
    let at_eye = world.park.as_ref().is_some_and(|p| p.contains(feet.x, feet.z))
        || (eye_camera && (world.house.as_ref().is_some_and(|h| h.contains_feet(feet)) || cw.is_underground(feet.x, feet.z, feet.y) || player.lift.is_some() || player.aboard_boat(cw).is_some()));
    if player.mode == Mode::OnFoot && at_eye {
        let crouch_drop = 2. * (eo_player::tuning::capsule::CENTER_FROM_FEET_M - player.character.half_extent_y());
        CameraView {
            eye: feet + DVec3::Y * (f64::from(crate::bench::EYE_HEIGHT_M) - crouch_drop),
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

/// The player's view as the renderer's camera.
fn to_camera(v: &CameraView, aspect: f32, far: f32) -> Camera {
    let f = v.forward.normalize_or(DVec3::Z);
    let yaw = f.x.atan2(-f.z) as f32;
    let pitch = f.y.clamp(-1.0, 1.0).asin() as f32;
    Camera { fov_y_deg: v.fov_deg as f32, far, roll: v.roll as f32, ..Camera::new(Vec3::new(v.eye.x as f32, v.eye.y as f32, v.eye.z as f32), yaw, pitch, aspect) }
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
        models.pump(g.ctx, g.renderer, world, cam.eye)?;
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
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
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
    let mut agents_rt = gpu_state.as_ref().map(|_| crate::agents::AgentRuntime::start(&world, args, [walk.path[0][0], walk.path[0][1], 0.0]));
    // the street props (furniture, trees, signals, signs, overhead, parked cars) in --play too.
    let mut props_rt = gpu_state.as_ref().map(|_| crate::props::PropsRuntime::start(&world, args));
    let mut visual = crate::agents::PlayerVisual::default();
    let mut reports = vec![];
    let mut verdicts = vec![];
    let replay = opts.replay_physics.as_deref().map(trace::Trace::load).transpose()?;
    let layout = trace::Layout::of(&world, args);
    if let Some(want) = replay.as_ref().and_then(|r| r.layout) {
        anyhow::ensure!(layout.matches_recording(want), "physics trace world differs: expected {want:?}, loaded {layout:?}");
    }
    if let (Some(r), Some(segments)) = (&replay, &opts.segments) {
        anyhow::ensure!(segments.len() == 1 && segments[0] == r.route, "--segments must match the recorded route {}", r.route);
    }
    for name in ["walk_player", "drive_player", "keyboard_drive", "car_access", "pedestrian_crossing", "boat_access", "boat_board", "fishing_board", "fishing_helm", "sail_helm", "npc_driver", "cabins_empty", "cabins_one", "cabins_eight", "bicycle_mount", "bicycle_ride", "van_kerb", "fishing_dock", "npc_turn"] {
        if replay.as_ref().is_some_and(|r| r.route != name) { continue; }
        let keyboard_drive = name == "keyboard_drive";
        let mut handling = handling_bench::HandlingRun::default();
        let parked_van = name == "van_kerb";
        let dock_to_helm = name == "fishing_dock";
        let npc_turn = name == "npc_turn";
        let access_path = name == "car_access" || parked_van;
        let crossing = name == "pedestrian_crossing";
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
        } else if replay.is_none() && (fixed_view || keyboard_drive) {
            continue;
        }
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
        let frames = replay.as_ref().map(|r| r.frames.len()).or(opts.frames).unwrap_or(if keyboard_drive { 390 } else if crossing { 180 } else if access_path { ACCESS_FRAMES } else if dock_to_helm { 420 } else if boat_access || npc_turn { 150 } else if npc_driver { 90 } else if bicycle_ride { bicycle_bench::FRAMES } else if bicycle_mount { 220 } else if driving { 3600 } else { 7200 });
        let cabin_timer = cabin_count.and_then(|_| boarding_bench::CabinTimer::new(&gpu_state.as_ref()?.0, frames));
        let path = from_arc(&path, (steep_s - lead).max(0.0));
        let (mut cw, _door) = collision_world(&world, opts.collision_threads, args.landmark_access)?;
        cw.lockstep = recording.is_some() || replay.is_some();
        let mut start = DVec3::new(path[0][0], world.elevation.ground(path[0][0], path[0][1]), path[0][1]);
        let config = if parked_van { VehicleConfig { model: VehicleModel::DeliveryVan, ..opts.vehicle } } else { opts.vehicle };
        let yaw0 = if parked_van {
            let berth = vehicle_scenes::van_kerb(&world, start, config)?;
            start = berth.0;
            berth.1
        } else { (path[1][0] - path[0][0]).atan2(path[1][1] - path[0][1]) };
        let t_spawn = Instant::now();
        cw.load_blocking(start, pworld::LOAD_RADIUS_M);
        let spawn_load_ms = t_spawn.elapsed().as_secs_f64() * 1e3;
        start.y = cw.arrival_y(start.x, start.z);
        let mut player = Player::new(start, yaw0);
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
        } else if access_path {
            let at = player.vehicles[0].datum(&cw) + DVec3::Y * 0.8;
            let eye = at + glam::DQuat::from_rotation_y(yaw0) * DVec3::new(4.5, 1.05, 1.8);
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
                    models.pump(ctx, renderer, &world, first.eye)?;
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
                if args.test_character.is_some() {
                    anyhow::ensure!(rt.lib.as_ref().is_some_and(|lib| lib.test_player.is_some()),
                        "requested test character failed to load: {:?}", rt.errors);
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
                StepInput { vehicle_toggle: i == ACCESS_ENTER || i == ACCESS_EXIT, handbrake: true, ..Default::default() }
            } else if driving {
                drive_pilot.input(&player, &cw)
            } else {
                walk_pilot.input(&mut player, &cw)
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
                rt.sync_local_bodies(&mut traffic, &mut people, &player, &mut cw, opts.contact_physics, opts.pedestrian_physics, props_rt.as_ref());
            }
            if (access_path || boat_access) && args.vehicle_entry {
                let lib = agents_rt.as_ref().and_then(|rt| rt.lib.as_deref());
                car_access.advance_all(&mut player, &mut cw, lib, &visual, input, dt);
            } else if access_path && opts.car_door_animation {
                let lib = agents_rt.as_ref().and_then(|rt| rt.lib.as_deref());
                car_access.advance(&mut player, &mut cw, lib, input, dt);
            } else {
                player.advance(&mut cw, &input, dt);
            }
            if keyboard_drive { handling.sample(&player, &cw, yaw0, i, previous_speed); }
            peak_walker_bodies = peak_walker_bodies.max(cw.walking_bodies.len());
            if access_path {
                got_in |= matches!(player.mode, Mode::Driving(_));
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
            let view = player_view(&mut player, &cw, &world, args.house_finishes && args.house_furniture && opts.interior_eye, dt, aspect as f64);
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
                } else if fixed_view { first.clone() } else { to_camera(&view, aspect, args.far) };
                models.set_camera(cam.eye);
                models.pump(ctx, renderer, &world, cam.eye)?;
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
                        rt.publish_physical_poses(&cw);
                        rt.set_traffic_obstacle(&player,&cw);
                    }
                    let transfer = rt.lib.as_ref().and_then(|lib| lib.test_player.as_ref())
                        .and_then(|body| car_access.frame(&player, &cw, body));
                    if let Some(frame) = &transfer {
                        let stage = usize::from(i >= ACCESS_EXIT);
                        max_door[stage] = max_door[stage].max(frame.door);
                    }
                    let boarding = car_access.boarding.as_ref().and_then(|entry| entry.frame(&player, &cw));
                    if let Some((_, fraction)) = boarding.and_then(|f| f.door) {
                        let stage = usize::from(i >= ACCESS_EXIT);
                        max_door[stage] = max_door[stage].max(fraction);
                    }
                    let body_visible = !npc_driver && (access_path || bicycle_mount || crossing || view.body_visible || boat_access && (args.vehicle_occupants || player.mode == Mode::OnFoot));
                    rt.set_player_entry(&mut visual, &player, &cw, body_visible, dt, transfer.as_ref(), boarding.as_ref());
                    if bicycle_ride && player.bicycle_rider().is_some_and(|r| r.mount_fraction >= 1.0) {
                        ride.contacts(rt.lib.as_deref().context("bicycle_ride needs the rider library")?, &rt.extras, &rt.test_rows)?;
                    }
                    rt.driver_eye = Some(cam.eye);
                    rt.pump(ctx, renderer, [pos.x, pos.z, player.yaw], dt);
                }
                renderer.update(&ctx.queue, &cam);
                let mut enc = ctx.device.create_command_encoder(&Default::default());
                let (attach, resolve) = match &targets.msaa {
                    Some(m) => (m, Some(&*tv)),
                    None => (&*tv, None),
                };
                renderer.encode(&mut enc, attach, resolve, &targets.depth, cabin_timer.as_ref().and_then(|t| t.queries(i)));
                subs.push(eo_render::pace::submit(&ctx.queue, [enc.finish()])); // counted
                if args.capture && opts.capture_every.map_or_else(|| {
                    (access_path && matches!(i, 0 | 67 | 225 | 299 | 440)) || (crossing && matches!(i, 0 | 37 | 66 | 150))
                        || (boat_access && matches!(i, 15 | 60 | 120)) || (npc_driver && i == 60)
                        || (bicycle_ride && bicycle_bench::keyframe(i)) || (name == "bicycle_mount" && matches!(i, 0 | 34 | 85 | 181 | 214)) || (!fixed_view && matches!(i, 0 | 180))
                }, |interval| i % interval == 0) {
                    let stem = if name == "car_access" { "car-access" } else { name };
                    let path = capture_dir.join(format!("{stem}-{i:03}.png"));
                    if opts.capture_every.is_some() {
                        crate::bench::write_capture(ctx, color, &path)?;
                    } else {
                        crate::bench::capture(ctx, renderer, color, attach, resolve, &targets.depth, &cam, &path)?;
                    }
                    println!("wrote {}", path.display());
                }
            }
            frame_cpu_ms.push(t0.elapsed().as_secs_f64() * 1e3 + charged_ms);
            if cabin_count.is_some() && let Some((ctx, ..)) = &gpu_state {
                ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
                complete_frame_ms.push(t0.elapsed().as_secs_f64() * 1e3 + charged_ms);
            }
            if !access_path && ((driving && drive_pilot.done()) || (!driving && walk_pilot.done())) {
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
            anyhow::ensure!(!(opts.car_door_animation || args.vehicle_entry) || max_door.iter().all(|&fraction| fraction > 0.9),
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
        let gpu_samples = cabin_timer.as_ref().map(|t| t.samples(&gpu_state.as_ref().unwrap().0, warmup)).transpose()?;
        verdicts.push((name, pass_med && pass_max && under_ground == 0));
        if let Some(trace) = recording { trace.save(&capture_dir)?; }
        reports.push(json!({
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
            "frames_four_wheels_down": four_wheels,
            "peak_physical_walkers": peak_walker_bodies,
            "walker_vehicle_impacts": cw.walking_bodies.vehicle_impacts,
            "brake_hold_drift_m": crossing_stop.map(|_| brake_hold_drift),
            // hitch
            "player_step_on_cpu_ms": summary(&on_cpu),
            "player_step_off_cpu_ms": summary(&off_cpu),
            "longest_step": { "frame": worst, "wall_ms": player_ms.get(worst), "ran_ms": player_ran.get(worst), "fixed_step_ms": step_ms.get(worst), "collision_pump_ms": pump_ms.get(worst), "camera_ms": camera_ms.get(worst) },
            "thread_priority": eo_render::hitch::thread_priority(),
        }));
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
    }
    anyhow::ensure!(reports.iter().all(|r| r["frames_feet_under_ground"].as_u64() == Some(0)),
        "character penetrated the route floor, see {}", out.display());
    Ok(())
}

mod window {
    use super::*;
    use std::collections::HashSet;
    use winit::application::ApplicationHandler;
    use winit::dpi::PhysicalSize;
    use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, EventLoop};
    use winit::keyboard::{KeyCode, PhysicalKey};
    use winit::window::{CursorGrabMode, Window, WindowId};

    struct Gfx {
        window: Arc<Window>,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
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
    }

    struct App {
        contact_physics: bool,
        pedestrian_physics: bool,
        npc_interact: bool,
        interior_eye: bool,
        car_door_animation: bool,
        car_access: crate::car_access::CarAccess,
        world: World,
        args: Args,
        cli_raw: Vec<String>,
        settings_apply: bool,
        paused: bool,
        ui_input: eo_ui::Input,
        ui_mouse_down: bool,
        last_time_pref: (Option<f64>, Option<bool>),
        last_weather_pref: Option<String>,
        gfx: Option<Gfx>,
        /// photo mode (P), None with `--no-photo-mode`.
        photo: Option<crate::photo::PhotoMode>,
        /// fly mode (O), None with `--no-fly-mode`.
        fly: Option<crate::fly::FlyMode>,
        cw: CollisionWorld,
        traffic_bodies: eo_player::traffic::TrafficBodies,
        people_bodies: eo_player::people_contact::PeopleBodies,
        door: Option<crate::house::Door>,
        /// (`--supermarket`) the market's sliding doors (they open for the player and the walkers near them).
        supermarket_doors: Option<crate::supermarket::SlidingDoors>,
        player: Player,
        start_boat: Option<usize>,
        map: ActionMap,
        raw: RawInput,
        interact_requested: bool,
        vehicle_toggle_requested: bool,
        looking: bool,
        last: Instant,
        location_notice: Option<(Instant, String)>,
        fps_frames: u32,
        fps_t: Instant,
        player_ms_max: f64,
        player_ms_sum: f64,
        process_start: Instant,
        /// What the swimmer's `--swim-*` switches read from the drawn world (swim_water.rs).
        swim_feed: swim_water::SwimWaterFeed,
    }

    pub fn run(args: &Args, opts: &PlayOpts, cli_raw: &[String], settings_apply: bool, process_start: Instant) -> Result<()> {
        let saved = opts.physics_location.as_deref().map(trace::Location::load).transpose()?;
        let mut resolved = args.clone();
        if let Some(loc) = &saved { loc.apply_world(&mut resolved)?; }
        let args = &resolved;
        let world = load_world(args)?;
        let (mut cw, door) = collision_world(&world, opts.collision_threads, args.landmark_access)?;
        let supermarket_doors = match (&world.supermarket, world.supermarket_handles) {
            (Some(sm), Some(handles)) => Some(crate::supermarket::SlidingDoors::new(sm, &world.scene, handles, &mut cw)?),
            _ => None,
        };
        let s = crate::bench::spawn(); // the spawn on the scaled plan
        let mut feet = DVec3::new(s[0] as f64, world.elevation.ground(s[0] as f64, s[1] as f64), s[1] as f64);
        let mut yaw = 0.0;
        if world.park.is_some() { (feet, yaw) = crate::park::lakeshore(&world); }
        let start_boat = if opts.boat_drive {
            anyhow::ensure!(args.props && args.props2.boats && args.look.water && args.props2.features & eo_render::props::F_AFLOAT != 0,
                "--drive-boat requires water, boats and boat motion");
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
        let player = if let Some(location) = &saved {
            location.restore(&mut cw)?
        } else {
            cw.load_blocking(feet, pworld::LOAD_RADIUS_M);
            if opts.dive.is_none() && !opts.gate_drive && start_boat.is_none() { feet.y = cw.arrival_y(feet.x, feet.z); }
            let mut player = Player::new(feet, yaw);
            player.spawn_config = opts.vehicle;
            player.swim_options = opts.swim;
            if opts.dive.as_deref() == Some("kelp") { player.pitch = -12_f64.to_radians(); }
            if args.bicycle {
                crate::bicycle::spawn_beside(&mut player, &mut cw, opts.bicycle_paint)?;
            }
            if opts.gate_drive {
                let car = player.spawn_vehicle_below(&mut cw, feet, yaw);
                player.enter_vehicle(car);
            } else if opts.dive.is_none() && start_boat.is_none() {
                player.spawn_vehicle(&mut cw, feet.x - yaw.cos() * 4.0, feet.z + yaw.sin() * 4.0, yaw);
            }
            player
        };
        let event_loop = EventLoop::new()?;
        let swim_feed = swim_water::SwimWaterFeed::new(opts.swim, &world);
        let mut app = App {
            contact_physics: opts.contact_physics,
            pedestrian_physics: opts.pedestrian_physics,
            npc_interact: opts.npc_interact,
            interior_eye: args.house_finishes && args.house_furniture && opts.interior_eye,
            car_door_animation: opts.car_door_animation,
            car_access: Default::default(),
            world,
            args: args.clone(),
            cli_raw: cli_raw.to_vec(),
            settings_apply,
            paused: false,
            ui_input: eo_ui::Input::default(),
            ui_mouse_down: false,
            last_time_pref: (None, None),
            last_weather_pref: None,
            gfx: None,
            photo: crate::photo::enabled().then(|| crate::photo::PhotoMode::new(false, args.time_of_day)),
            fly: crate::fly::enabled().then(crate::fly::FlyMode::default),
            cw,
            traffic_bodies: Default::default(),
            people_bodies: Default::default(),
            door,
            supermarket_doors,
            player,
            start_boat,
            map: ActionMap::default(),
            raw: RawInput::default(),
            interact_requested: false,
            vehicle_toggle_requested: false,
            looking: false,
            last: Instant::now(),
            location_notice: None,
            fps_frames: 0,
            fps_t: Instant::now(),
            player_ms_max: 0.0,
            player_ms_sum: 0.0,
            process_start,
            swim_feed,
        };
        event_loop.run_app(&mut app)?;
        Ok(())
    }

    impl App {
        fn init(&mut self, el: &ActiveEventLoop) -> Result<()> {
            let attrs = Window::default_attributes().with_title("Earth Online native - play").with_inner_size(PhysicalSize::new(self.args.width, self.args.height));
            let window = Arc::new(el.create_window(attrs)?);
            let opts = GpuOptions { indirect_validation: self.args.indirect_validation, force_no_indirect_count: self.args.no_indirect_count, force_no_count_emulation: self.args.no_count_emulation, bounded_draws: self.args.bounded_draws, ..Default::default() };
            let instance = GpuContext::create_instance(&opts);
            let surface = instance.create_surface(window.clone())?;
            let ctx = GpuContext::new(instance, Some(&surface), opts)?;
            let size = window.inner_size();
            let caps = surface.get_capabilities(&ctx.adapter);
            let format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
            let mut config = surface.get_default_config(&ctx.adapter, size.width.max(1), size.height.max(1)).ok_or_else(|| anyhow!("surface unsupported by adapter"))?;
            config.format = format;
            if caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
                config.usage |= wgpu::TextureUsages::COPY_SRC;
            }
            let plain = format.remove_srgb_suffix();
            if plain != format {
                config.view_formats = vec![plain];
            }
            config.present_mode = if self.args.vsync { wgpu::PresentMode::AutoVsync } else { wgpu::PresentMode::AutoNoVsync };
            surface.configure(&ctx.device, &config);
            let (renderer, base) = make_renderer(&ctx, &mut self.world, &self.args, format, false)?;
            crate::perf_log::log_config("play", &ctx, &self.args, &renderer);
            crate::perf_log::log_window("init", config.width, config.height, window.scale_factor(), self.args.msaa, config.present_mode);
            let perf = crate::perf_log::LivePerfTracker::new(&ctx);
            let targets = Targets::new(&ctx.device, config.width, config.height, format, self.args.msaa);
            let p = self.player.position(&self.cw);
            let models = ModelRuntime::start(&mut self.world, &self.args, base, Vec3::new(p.x as f32, p.y as f32, p.z as f32), self.process_start);
            let mut agents = crate::agents::AgentRuntime::start(&self.world, &self.args, [p.x, p.z, self.player.yaw]); // agents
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
            let fade = crate::fade::Fade::new(&ctx.device, format);
            self.gfx = Some(Gfx { window, surface, config, ctx, renderer, targets, models, agents, visual: Default::default(), audio, props, pacer, ui: None, fade, perf, devlogs_seq: 0 });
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
            Ok(())
        }

        fn ensure_ui(&mut self) {
            let Some(g) = self.gfx.as_mut() else { return };
            if g.ui.is_some() {
                return;
            }
            let land = eo_data::LandCover::load(&self.world.paths).ok();
            let path = self.settings_apply.then(eo_ui::settings::default_path).flatten();
            let mut u = eo_ui::Ui::new(
                &g.ctx.device,
                &g.ctx.queue,
                Some(&self.world.paths.repo_root),
                path,
                Some(eo_ui::MapInputs {
                    city: &self.world.city,
                    land: land.as_ref(),
                    tunnels: self.args.structures.is_some_and(|o| o.tunnels),
                    backdrop_centre: crate::bench::spawn(),
                }),
            );
            u.play_defaults = true;
            u.map_teleport = crate::fly::map_teleport_enabled(); // the pause map's pin and teleport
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
            u.capture_startup();
            crate::devlog::apply_stored_setting(&mut u);
            self.last_time_pref = (u.settings.features.time_of_day, u.settings.features.live_sf_time);
            self.last_weather_pref = u.settings.features.weather.clone();
            u.set_screen(eo_ui::Screen::Hud);
            g.ui = Some(u);
        }

        fn open_pause(&mut self) {
            self.paused = true;
            self.set_looking(false);
            self.raw.direction_pressed = false;
            self.raw.held.clear();
            self.interact_requested = false;
            self.vehicle_toggle_requested = false;
            self.player.clear_vehicle_toggle();
            self.ui_input = eo_ui::Input::default();
            self.ui_mouse_down = false;
            self.ensure_ui();
            if let Some(u) = self.gfx.as_mut().and_then(|g| g.ui.as_mut()) {
                u.photo = None;
                u.set_screen(eo_ui::Screen::Pause);
            }
            eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "pause opened");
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
            if eo_render::devlog::enabled() && self.gfx.as_ref().is_some_and(|g| g.ui.is_none()) {
                self.ensure_ui();
            }
            let now = Instant::now();
            let dt = (now - self.last).as_secs_f64().min(0.1);
            self.last = now;
            let aspect = self.gfx.as_ref().map(|g| g.config.width as f64 / g.config.height.max(1) as f64).unwrap_or(16.0 / 9.0);
            // Player: input, fixed steps, collision streaming, camera.
            let t0 = Instant::now();
            let photo_on = self.photo.as_ref().is_some_and(|p| p.on);
            // photo mode and Pause menu freeze the player's input and the local world.
            let frozen = photo_on || self.paused;
            // fly mode: the world runs on, the player gets no input (the keys and mouse fly the camera).
            let fly_on = self.fly.as_ref().is_some_and(|f| f.on);
            let wdt = if frozen { 0.0 } else { dt };
            if !frozen {
                let frame = if fly_on { Default::default() } else { self.map.resolve(&mut self.raw, dt, false) };
                let interact = std::mem::take(&mut self.interact_requested)
                    || frame.tapped(eo_player::input::Action::Interact);
                if let Some(door) = &mut self.door {
                    let feet = self.player.position(&self.cw);
                    // (the door waits while the demo avatar gets in or out of the car)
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
                self.player.look(frame.look_yaw, frame.look_pitch);
                // the interact tap (a quick one between redraws too) also rides a landmark lift from its stop
                // (photo mode takes no input: no ride starts in it, and one under way waits).
                let mut input = StepInput { interact, ..StepInput::from_frame(&frame) };
                if fly_on && matches!(self.player.mode, Mode::Driving(_)) {
                    // (fly mode) the car left behind holds on its brakes.
                    input.brake = 1.0;
                    input.handbrake = true;
                }
                // F (VehicleToggle): with --car-door-animation a quick tap between redraws too; the
                // demo avatar's animated entry or exit when it can start (car_access.rs), else F as before.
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
                if let Some(g) = &mut self.gfx {
                    g.agents.fit_player_vehicles(&mut g.visual, &mut self.player, &mut self.cw);
                    g.agents.sync_local_bodies(&mut self.traffic_bodies, &mut self.people_bodies, &self.player, &mut self.cw, self.contact_physics, self.pedestrian_physics, Some(&g.props));
                    // (`--npc-interact`) F on foot with none of the player's own cars at hand takes a stopped simulated car.
                    if self.npc_interact
                        && !self.car_access.is_active()
                        && input.vehicle_toggle
                        && self.player.mode == Mode::OnFoot
                        && self.player.nearby_bicycle(&self.cw).is_none()
                        && self.player.nearby_vehicle(&self.cw).is_none()
                        && self.player.aboard_boat(&self.cw).is_none()
                        && self.player.nearby_boat(&self.cw).is_none()
                        && g.agents.try_steal_nearby_vehicle(&mut self.player, &mut self.cw, &mut g.visual, &self.traffic_bodies, self.args.vehicle_entry.then_some(&mut self.car_access))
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
                if self.start_boat.is_none() {
                    if self.args.vehicle_entry && let Some(g) = &self.gfx {
                        self.car_access.advance_all(&mut self.player, &mut self.cw, g.agents.lib.as_deref(), &g.visual, input, dt);
                    } else if self.car_door_animation {
                        let library = self.gfx.as_ref().and_then(|g| g.agents.lib.as_deref());
                        self.car_access.advance(&mut self.player, &mut self.cw, library, input, dt);
                    } else {
                        self.player.advance(&mut self.cw, &input, dt);
                    }
                }
            }
            if let Some(g) = &mut self.gfx {
                g.agents.publish_physical_poses(&self.cw);
                if self.npc_interact {
                    let p = self.player.position(&self.cw);
                    g.agents.drain_player_bumps(&mut self.cw, p); // (`--npc-interact`) the walkers bumped, to the residents
                }
            }
            let pos = self.player.position(&self.cw);
            self.cw.pump(pos);
            let boarding = self.car_access.boarding.as_ref().and_then(|entry| entry.frame(&self.player, &self.cw));
            let mut view = player_view(&mut self.player, &self.cw, &self.world, self.interior_eye && boarding.is_none(), wdt, aspect);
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
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            self.player_ms_max = self.player_ms_max.max(ms);
            self.player_ms_sum += ms;
            let Some(g) = self.gfx.as_mut() else { return };
            let mut fg = g.perf.frame_begin(&g.ctx.device);
            if !photo_on && !fly_on && self.player.mode == Mode::OnFoot {
                apply_lounge_camera(&mut view, &self.cw, g.visual.camera_drop_m());
            }
            let mut cam = to_camera(&view, aspect as f32, self.args.far);
            if self.player.aboard_boat(&self.cw).is_some() {
                cam.near = 0.075;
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
            if let (Some(fl), true) = (self.fly.as_mut(), fly_on) {
                let mouse = [std::mem::take(&mut self.raw.mouse_dx), std::mem::take(&mut self.raw.mouse_dy)];
                if !self.paused {
                    fl.step(&self.raw.held, mouse, dt, &self.map.settings);
                }
                cam = fl.camera(aspect as f32, self.args.far);
                view.body_visible = true; // the player is left standing in the world
            }
            crate::ocean_habitat::dive_lens(&self.world, &mut cam);
            let t_acq = Instant::now();
            let (acquired, _) = g.pacer.around(&g.ctx.device, &g.ctx.queue, || g.surface.get_current_texture());
            g.perf.note_present_wait(&mut fg, t_acq.elapsed().as_secs_f64() * 1e3);
            let surf = match acquired {
                wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
                _ => {
                    g.surface.configure(&g.ctx.device, &g.config);
                    return;
                }
            };
            let tv = surf.texture.create_view(&Default::default());
            g.models.set_camera(cam.eye);
            if let Err(e) = g.models.pump(&g.ctx, &g.renderer, &self.world, cam.eye) {
                eprintln!("model streaming: {e:#}");
            }
            if let Some(h) = self.cw.harbour.as_ref() {
                g.props.set_boat_physics(h.poses(&self.cw.physics), |i| h.is_unmoored(i));
            }
            eo_render::hitch::timed(eo_render::hitch::Phase::PropsPump, || {
                g.props.pump(&g.ctx, &g.renderer, &mut g.models.uploads, cam.eye, Some(g.agents.sim_time), wdt);
            });
            g.props.set_occupied_stalls(g.agents.occupied_stalls()); // (`--npc-life`; empty without it)
            g.agents.parked = eo_render::hitch::timed(eo_render::hitch::Phase::ParkedAgents, || {
                g.props.parked_agents(g.agents.lib.as_deref(), cam.eye).to_vec()
            });
            let transfer = g.agents.lib.as_ref().and_then(|lib| lib.test_player.as_ref())
                .and_then(|body| self.car_access.frame(&self.player, &self.cw, body));
            g.agents.set_player_entry(&mut g.visual, &self.player, &self.cw, view.body_visible, wdt, transfer.as_ref(), boarding.as_ref()); // agents
            g.agents.set_traffic_obstacle(&self.player, &self.cw);
            let direction = cam.forward();
            g.agents.driver_eye = Some(cam.eye);
            // the simulation's focus: the player, or in fly mode the camera (as the fly-through's), so the
            // city is alive where the camera flies.
            let focus = if fly_on { crate::agents::AgentRuntime::focus_of(cam.eye, direction) } else { [pos.x, pos.z, f64::from(direction.x.atan2(direction.z))] };
            eo_render::hitch::timed(eo_render::hitch::Phase::Agents, || {
                g.agents.pump(&g.ctx, &g.renderer, focus, wdt);
            });
            g.agents.fit_player_vehicles(&mut g.visual, &mut self.player, &mut self.cw);
            if let Some(ocean) = g.renderer.ocean_life.get() {
                // (`--fish-flight`) the fish give way to the swimmer's body, not the camera behind it.
                let feet = self.player.position(&self.cw);
                ocean.set_body(self.player.is_swimming(&self.cw).then(|| glam::Vec3::new(feet.x as f32, feet.y as f32 + 0.9, feet.z as f32)));
            }
            // a lift's car on a ride, or closing after it (lifts.rs)
            if let Some(cars) = &self.world.lift_cars
                && let Ok(mut cars) = cars.lock()
            {
                for (at, v) in cars.update(self.player.lift_car(&self.cw), dt) {
                    g.renderer.write_vertices(&g.ctx.queue, at, &v);
                }
            }
            eo_render::hitch::timed(eo_render::hitch::Phase::CameraUpdate, || {
                g.renderer.update(&g.ctx.queue, &cam);
            });
            let mut enc = g.ctx.device.create_command_encoder(&Default::default());
            let (attach, resolve) = match &g.targets.msaa {
                Some(m) => (m, Some(&tv)),
                None => (&tv, None),
            };
            {
                let ts = g.perf.gpu_ts_begin(&g.renderer, &fg);
                eo_render::hitch::timed(eo_render::hitch::Phase::Encode, || {
                    g.renderer.encode(&mut enc, attach, resolve, &g.targets.depth, ts);
                });
            }
            g.perf.gpu_ts_resolve(&mut enc, &g.renderer);
            if !photo_on && !fly_on && !self.paused {
                g.fade.draw(&mut enc, &tv, self.player.lift_fade()); // a landmark lift ride (photo and fly mode's free cameras are not faded)
            }
            let plain_format = g.config.format.remove_srgb_suffix();
            let use_plain = g.config.view_formats.contains(&plain_format);
            let ui_format = if use_plain { plain_format } else { g.config.format };
            let mut ui_event = None;
            let mut ui_cues = 0u32;
            if self.paused {
                if let Some(ui) = g.ui.as_mut() {
                    let ui_view = if use_plain {
                        surf.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(plain_format), ..Default::default() })
                    } else {
                        surf.texture.create_view(&Default::default())
                    };
                    ui.photo = None;
                    ui.hud_chrome = true;
                    ui.hud.player = [pos.x as f32, pos.z as f32];
                    ui.hud.heading = self.player.yaw as f32;
                    ui.set_time(self.process_start.elapsed().as_secs_f64());
                    crate::devlog::sync_ui(ui, &mut g.devlogs_seq);
                    let input = std::mem::take(&mut self.ui_input);
                    ui.set_scene_preview(ui.pause_tab == eo_ui::PauseTab::Settings);
                    ui_event = ui.prepare(&g.ctx.device, &g.ctx.queue, &mut enc, g.config.width, g.config.height, &input);
                    self.ui_input.mouse = input.mouse;
                    ui.update_backdrop_from_texture(&g.ctx.device, &g.ctx.queue, &mut enc, &surf.texture, None);
                    ui.draw(&g.ctx.device, &mut enc, &ui_view, ui_format, None);
                    ui_cues = ui.take_cues();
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
                        }
                    }
                }
            } else if let (Some(ph), true) = (self.photo.as_ref(), photo_on) {
                // the photo panel over the picture (never in a saved photo).
                let ui = g.ui.get_or_insert_with(|| {
                    let mut u = eo_ui::Ui::new(&g.ctx.device, &g.ctx.queue, Some(&self.world.paths.repo_root), None, None);
                    u.set_screen(eo_ui::Screen::Hud);
                    u
                });
                ui.set_screen(eo_ui::Screen::Hud);
                ui.photo = Some(ph.panel(aspect));
                ui.set_time(self.process_start.elapsed().as_secs_f64());
                let ui_view = if use_plain {
                    surf.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(plain_format), ..Default::default() })
                } else {
                    surf.texture.create_view(&Default::default())
                };
                let _ = ui.prepare(&g.ctx.device, &g.ctx.queue, &mut enc, g.config.width, g.config.height, &eo_ui::Input::default());
                ui.update_backdrop_from_texture(&g.ctx.device, &g.ctx.queue, &mut enc, &surf.texture, None);
                ui.draw(&g.ctx.device, &mut enc, &ui_view, ui_format, None);
            } else if eo_render::devlog::enabled() {
                // Live DevLogs HUD drawer over gameplay (no other HUD chrome).
                if let Some(ui) = g.ui.as_mut() {
                    ui.set_screen(eo_ui::Screen::Hud);
                    ui.photo = None;
                    ui.hud_chrome = false;
                    ui.set_time(self.process_start.elapsed().as_secs_f64());
                    crate::devlog::sync_ui(ui, &mut g.devlogs_seq);
                    let ui_view = if use_plain {
                        surf.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(plain_format), ..Default::default() })
                    } else {
                        surf.texture.create_view(&Default::default())
                    };
                    let _ = ui.prepare(&g.ctx.device, &g.ctx.queue, &mut enc, g.config.width, g.config.height, &eo_ui::Input::default());
                    ui.draw(&g.ctx.device, &mut enc, &ui_view, ui_format, None);
                }
            }
            // (fly mode) the city heard from the flying camera, as in the fly-through.
            let mut audio_in = if fly_on {
                crate::audio::FrameIn::camera(&cam, dt, &mut g.agents, &g.renderer, &self.world.elevation)
            } else {
                crate::audio::FrameIn::player(&view, dt, &self.player, &self.cw, &mut g.agents, &g.renderer, &self.world.elevation)
            };
            if self.paused {
                audio_in.menu = eo_audio::city::Menu::Paused;
                audio_in.ui = ui_cues;
            }
            audio_in.radio_audible = !frozen && !self.car_access.is_active() && matches!(self.player.mode, Mode::Driving(_));
            g.audio.frame(audio_in); // audio
            let cb = eo_render::hitch::timed(eo_render::hitch::Phase::Finish, || enc.finish());
            eo_render::hitch::timed(eo_render::hitch::Phase::Submit, || {
                eo_render::pace::submit(&g.ctx.queue, [cb]); // counted
            });
            g.window.pre_present_notify();
            g.ctx.queue.present(surf);
            g.perf.frame_end(&g.renderer, cam.eye, fg);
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
                let fly_speed = self.fly.as_ref().filter(|_| fly_on).map(|f| f.speed_now(&self.raw.held));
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
                // a landmark lift's stop: the prompt leads the title (the play window has no HUD; none in photo or fly mode).
                let prompt = self.player.lift_prompt(&self.cw).map(|p| crate::fade::prompt_text(&p)).or_else(|| self.player.lift_choice(&self.cw).map(|(o, n)| crate::fade::choice_text(&o, &n))).filter(|_| !photo_on && !fly_on).map(|t| format!("E: {t} - ")).unwrap_or_default();
                let keys = if fly_on {
                    "O or Esc: back to the player, T: teleport here, W A S D: fly, E/Space and Q: up and down, Shift/Ctrl: faster/slower, wheel: cruising speed, [/]: time, \\: live SF time, K: weather"
                } else if self.fly.is_some() {
                    "F: car, V: new car, L: lounge, E: lift, P: photo, O: fly, F8: location, F9: devlogs, [/]: time, \\: live SF time, K: weather, Esc: pause/settings"
                } else {
                    "F: car, V: new car, L: lounge, E: lift, P: photo, F8: location, F9: devlogs, [/]: time, \\: live SF time, K: weather, Esc: pause/settings"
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
                let keys = keys.replacen("F: car", vehicle_hint, 1);
                g.window.set_title(&format!(
                    "{saved}{prompt}Earth Online - {hh:02}:{mm:02} {wx_label} - {:.0} fps - {mode} {:.1} m/s - player {:.2} ms avg / {:.2} max - {keys}{door_hint}{bed_hint}{radio_hint}",
                    self.fps_frames as f64 / el_s,
                    speed,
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
            } else {
                let aspect = g.config.width as f64 / g.config.height.max(1) as f64;
                // the game's view (in the house, the eye camera) and its hour (slept or not).
                let view = player_view(&mut self.player, &self.cw, &self.world, self.interior_eye, 0.0, aspect);
                let cam = to_camera(&view, aspect as f32, self.args.far);
                ph.game_hour = g.renderer.look.time_of_day();
                ph.enter(&cam, crate::photo::anchor_of(self.player.position(&self.cw)));
                self.raw.direction_pressed = false;
                self.raw.held.clear();
                self.interact_requested = false;
                self.vehicle_toggle_requested = false;
            }
        }

        /// O: enter or leave fly mode (the free camera leaves from, and returns to, the player's view).
        fn toggle_fly(&mut self) {
            let (Some(fl), Some(g)) = (self.fly.as_mut(), self.gfx.as_ref()) else { return };
            if fl.on {
                fl.leave();
            } else {
                let aspect = g.config.width as f64 / g.config.height.max(1) as f64;
                let view = player_view(&mut self.player, &self.cw, &self.world, self.interior_eye, 0.0, aspect);
                fl.enter(&to_camera(&view, aspect as f32, self.args.far));
            }
            // nothing held carries across: the flight's keys never move the player, nor the player's the camera.
            self.raw.direction_pressed = false;
            self.raw.held.clear();
            self.raw.mouse_dx = 0.0;
            self.raw.mouse_dy = 0.0;
            self.interact_requested = false;
            self.vehicle_toggle_requested = false;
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

    pub(super) const WEATHER_CYCLE: [eo_render::sky::WeatherMode; 12] = [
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
                    el.exit();
                }
            }
        }

        fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
            match event {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::Resized(s) => {
                    if let Some(g) = self.gfx.as_mut() {
                        if s.width > 0 && s.height > 0 {
                            g.config.width = s.width;
                            g.config.height = s.height;
                            g.surface.configure(&g.ctx.device, &g.config);
                            g.targets = Targets::new(&g.ctx.device, s.width, s.height, g.config.format, self.args.msaa);
                            crate::perf_log::log_window("resize", s.width, s.height, g.window.scale_factor(), self.args.msaa, g.config.present_mode);
                        }
                    }
                }
                WindowEvent::Focused(false) => {
                    self.raw.direction_pressed = false;
                    self.raw.held = HashSet::new();
                    self.interact_requested = false;
                    self.vehicle_toggle_requested = false;
                    self.player.clear_vehicle_toggle();
                    self.set_looking(false);
                }
                WindowEvent::CursorMoved { position, .. } if self.paused => {
                    let p = [position.x as f32, position.y as f32];
                    if self.ui_mouse_down {
                        if let Some(old) = self.ui_input.mouse {
                            self.ui_input.drag[0] += p[0] - old[0];
                            self.ui_input.drag[1] += p[1] - old[1];
                        }
                        self.ui_input.held = true;
                    }
                    self.ui_input.mouse = Some(p);
                }
                WindowEvent::MouseInput { state, button, .. } => {
                    if self.paused {
                        if button == MouseButton::Left {
                            self.ui_mouse_down = state == ElementState::Pressed;
                            if self.ui_mouse_down {
                                self.ui_input.click = true;
                            } else {
                                self.ui_input.release = true; // (the pause map's click-to-mark)
                            }
                        }
                        return;
                    }
                    if state == ElementState::Pressed && !self.looking {
                        self.set_looking(true);
                        return;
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
                        let name = format!("{code:?}");
                        if self.paused {
                            if event.state == ElementState::Pressed {
                                let shift = self.raw.held.contains("ShiftLeft") || self.raw.held.contains("ShiftRight");
                                if !event.repeat && crate::devlog::handle_hotkey(code, shift, self.gfx.as_mut().and_then(|g| g.ui.as_mut())) {
                                    return;
                                }
                                self.ui_input.keys |= match code {
                                    KeyCode::ArrowUp => eo_ui::key::UP,
                                    KeyCode::ArrowDown => eo_ui::key::DOWN,
                                    KeyCode::ArrowLeft => eo_ui::key::LEFT,
                                    KeyCode::ArrowRight => eo_ui::key::RIGHT,
                                    KeyCode::Enter | KeyCode::Space => eo_ui::key::ENTER,
                                    KeyCode::Escape => eo_ui::key::ESCAPE,
                                    KeyCode::Tab if shift => eo_ui::key::SHIFT_TAB,
                                    KeyCode::Tab => eo_ui::key::TAB,
                                    KeyCode::KeyR => eo_ui::key::RESET,
                                    _ => 0,
                                };
                                self.raw.held.insert(name);
                            } else {
                                self.raw.held.remove(&name);
                            }
                            return;
                        }
                        match event.state {
                            ElementState::Pressed => {
                                let shift = self.raw.held.contains("ShiftLeft") || self.raw.held.contains("ShiftRight");
                                if !event.repeat && crate::devlog::handle_hotkey(code, shift, self.gfx.as_mut().and_then(|g| g.ui.as_mut())) {
                                    return;
                                }
                                let photo_on = self.photo.as_ref().is_some_and(|p| p.on);
                                if self.fly.as_ref().is_some_and(|f| f.on) {
                                    // fly mode: O or Esc lands back on the player; the clock and weather keys
                                    // work as on foot; every other key flies the camera or does nothing.
                                    if (code == crate::fly::TOGGLE || code == KeyCode::Escape) && !event.repeat {
                                        self.toggle_fly();
                                        return;
                                    }
                                    if code == crate::fly::TELEPORT && !event.repeat {
                                        self.teleport_here();
                                        return;
                                    }
                                    if !matches!(code, KeyCode::BracketLeft | KeyCode::BracketRight | KeyCode::Backslash | KeyCode::KeyK) {
                                        self.raw.held.insert(name);
                                        return;
                                    }
                                }
                                if (code == crate::photo::TOGGLE && !event.repeat && self.photo.is_some()) || (code == KeyCode::Escape && photo_on) {
                                    self.toggle_photo();
                                    return;
                                }
                                if photo_on && self.photo.as_mut().is_some_and(|p| p.key(code)) {
                                    return;
                                }
                                // (in photo mode O is the photo camera's orbit, taken above)
                                if code == crate::fly::TOGGLE && !event.repeat && self.fly.is_some() {
                                    self.toggle_fly();
                                    return;
                                }
                                if code == KeyCode::F8 && !event.repeat && !photo_on {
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
                                if code == KeyCode::KeyE && !event.repeat && !photo_on {
                                    self.interact_requested = true;
                                }
                                // (in photo mode F belongs to the photo panel: no car)
                                if code == KeyCode::KeyF && !event.repeat && !photo_on {
                                    self.vehicle_toggle_requested = true;
                                }
                                if code == KeyCode::Escape && !event.repeat {
                                    self.open_pause();
                                    return;
                                }
                                // (photo mode holds the player and the hour: no sleeping; nor while getting in or out of the car)
                                if code == KeyCode::KeyR && !event.repeat && self.player.mode == Mode::OnFoot && !photo_on && !self.car_access.is_active() {
                                    if let (Some(house), Some(g)) = (&self.world.house, &self.gfx) {
                                        if house.by_bed(self.player.character.feet()) {
                                            g.renderer.look.set_time_of_day(7.0);
                                            self.player.character.teleport_feet(house.wake_position());
                                        }
                                    }
                                }
                                if code == KeyCode::KeyV && !event.repeat && !photo_on {
                                    self.spawn_car_ahead();
                                }
                                // Lounging & emotes on foot: L cycles relaxed ground lounging poses
                                // (lie back -> side elbow -> stomach -> lean-back sit -> stand up);
                                // Digit5..Digit8 pick each lounging pose directly; Digit1..Digit4 play
                                // wave/point/crouch/selfie; Digit0 stands back up.
                                if !photo_on
                                    && !event.repeat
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
                                if code == KeyCode::KeyM && !event.repeat && !photo_on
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
                                    if code == KeyCode::Backslash && !event.repeat {
                                        g.renderer.look.set_time_of_day(sf_clock_hour_now());
                                        return;
                                    }
                                    if code == KeyCode::KeyK && !event.repeat {
                                        let mut sky = g.renderer.look.sky.options();
                                        sky.weather = next_weather(sky.weather);
                                        g.renderer.look.set_sky_options(sky);
                                        return;
                                    }
                                }
                                if code == KeyCode::KeyR {
                                    if photo_on { return; }
                                    self.raw.direction_pressed |= !event.repeat;
                                }
                                self.raw.held.insert(name);
                            }
                            ElementState::Released => {
                                self.raw.held.remove(&name);
                            }
                        }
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
                    } else if let Some(fl) = self.fly.as_mut().filter(|f| f.on) {
                        fl.wheel(match delta {
                            winit::event::MouseScrollDelta::LineDelta(_, y) => y as f64,
                            winit::event::MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                        });
                    }
                }
                WindowEvent::RedrawRequested => self.redraw(el),
                _ => {}
            }
        }

        fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
            if let DeviceEvent::MouseMotion { delta } = event {
                if self.looking {
                    self.raw.mouse_dx += delta.0;
                    self.raw.mouse_dy += delta.1;
                }
            }
        }

        fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
            if let Some(g) = &self.gfx {
                g.window.request_redraw();
            }
        }
    }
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
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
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
        assert_eq!(misses, 0, "{misses}/{samples} drawn terrain centres lack support");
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

    /// `--play` accepts the underwater light-and-effects switches (eo-render reads them).
    #[test]
    fn play_accepts_the_underwater_effect_switches() {
        for name in eo_render::water::UNDERWATER_FX_SWITCHES.iter().chain(eo_render::water::UNDERWATER_FX_OPT_IN) {
            assert!(parse(&[name.to_string()]).is_ok(), "{name}");
        }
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
            let light = house.porch_light(table.layers.len());
            let shade = table.names.iter().position(|n| n == "21-beaver/opal-porch-lamp");
            assert_eq!(light.is_some(), enabled);
            assert_eq!(shade.is_some(), enabled);
            if let (Some(field), Some(id)) = (light, shade) {
                let [r,g,b,_] = table.gpu[id].emissive;
                assert!(r > g && g > b && b > 1.);
                assert!(world.scene.objects.iter().any(|o| o.material == id as u32));
                let slot = field[1][3] as usize;
                if let Some(wall) = house.wall_daylight_layer {
                    assert_eq!(table.layers.len() + wall + 1, slot);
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
                let layer = (table.layers.len()+slot) as i32;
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
            let bound = |o: &eo_render::scene::GpuObject| {
                (table.gpu[o.material as usize].layer as usize) - table.layers.len()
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
                let i = usize::try_from(mat.layer).unwrap().checked_sub(table.layers.len()).unwrap();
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
}

#[cfg(test)]
mod play_defaults_tests {
    use super::*;

    fn raw(flags: &[&str]) -> Vec<String> {
        flags.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn play_takes_the_fly_mode_kill_switch() {
        for line in [&["--play", "--no-fly-mode"][..], &["--play", "--bench", "--no-fly-mode"]] {
            assert!(parse_full(&raw(line)).is_ok(), "{line:?}");
        }
        assert!(!play_look_switches().iter().any(|s| s.contains("fly-mode")), "a control, not part of the play look");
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
    fn boat_start_requires_local_play_and_visible_boat_motion() {
        let (_, options, _) = parse_full(&raw(&["--play", "--drive-boat"])).unwrap();
        assert!(options.boat_drive);
        for flag in ["--bench", "--drive-golden-gate", "--no-boat-motion", "--no-boats"] {
            assert!(parse_full(&raw(&["--play", "--drive-boat", flag])).is_err(), "{flag}");
        }
    }

    #[test]
    fn walkable_boats_are_opt_in_and_the_off_switch_wins() {
        for (flags, expected) in [
            (&["--play"][..], false),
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
    fn npc_hero_and_player_dna_are_off_in_play_and_every_tier_until_asked_for() {
        use crate::quality::{NPC_HERO_MASK, NPC_LIFE_SIM_MASK, NPC_PLAYER_DNA_MASK, NPC_PORTRAIT_DOF};
        for line in [&["--play"][..], &["--play", "--bench"], &["--play", "--bench", "--play-look"], &["--play", "--quality", "hyper"], &["--play", "--npc-life"], &["--play", "--play-look", "--portrait-dof"]] {
            let a = parse_full(&raw(line)).unwrap().0;
            assert!(!a.npc.any_hero() && a.player_dna.is_none(), "{line:?}");
        }
        let a = parse_full(&raw(&["--play", "--npc-hero", "--npc-life"])).unwrap().0;
        assert_eq!(a.npc.mask(), NPC_HERO_MASK | NPC_LIFE_SIM_MASK);
        // (the residents come with the play look, beside the hero renderer)
        let a = parse_full(&raw(&["--play", "--player-dna", "3", "--npc-hero"])).unwrap().0;
        assert_eq!((a.npc.mask(), a.player_dna.as_deref()), (NPC_HERO_MASK | NPC_PLAYER_DNA_MASK | NPC_LIFE_SIM_MASK, Some("3")));
        assert!(!parse_full(&raw(&["--play", "--npc-hero", "--no-npc-hero"])).unwrap().0.npc.any_hero());
        let a = parse_full(&raw(&["--play", "--play-look", "--npc-hero"])).unwrap().0;
        assert_eq!(a.npc.mask(), NPC_HERO_MASK | NPC_LIFE_SIM_MASK, "the hero does not bring the portrait focus");
        let a = parse_full(&raw(&["--play", "--npc-hero", "--portrait-dof", "--no-npc-life"])).unwrap().0;
        assert_eq!(a.npc.mask(), NPC_HERO_MASK | NPC_PORTRAIT_DOF);
        assert!(!play_look_switches().iter().any(|s| s.contains("npc-hero") || s.contains("player-dna") || s.contains("portrait-dof")), "not part of the play look");
        assert!(crate::parse_args_from(&raw(&["--npc-hero", "--player-dna"])).is_ok());
        let online = crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--npc-hero", "--player-dna", "7"]));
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
    fn npc_life_is_on_in_play_and_off_in_a_bench_until_asked_for() {
        use crate::quality::NpcLifeOptions;
        for line in [&["--play", "--bench"][..], &["--play", "--no-npc-life"], &["--play", "--quality", "hyper", "--no-npc-life"]] {
            assert_eq!(parse_full(&raw(line)).unwrap().0.npc, NpcLifeOptions::OFF, "{line:?}");
        }
        // (the blind review of 2026-12-05) on in the play look
        for line in [&["--play"][..], &["--play", "--bench", "--play-look"], &["--play", "--quality", "hyper"], &["--play", "--quality", "low"]] {
            assert_eq!(parse_full(&raw(line)).unwrap().0.npc, NpcLifeOptions::life(true), "{line:?}");
        }
        let on = parse_full(&raw(&["--play", "--npc-life"])).unwrap().0.npc;
        assert_eq!(on, NpcLifeOptions::life(true));
        assert!(on.routines && on.vehicles && on.social && on.props && on.any_sim());
        assert_eq!(parse_full(&raw(&["--play", "--npc-life", "--no-npc-life"])).unwrap().0.npc, NpcLifeOptions::OFF);
        assert!(play_look_switches().iter().any(|s| s == "--no-npc-life"), "--npc-life is part of the play look");
        assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", "--npc-life"])).is_ok(), "--connect accepts it");
    }

    #[test]
    fn the_underwater_environment_parts_are_opt_in_in_play() {
        use eo_render::ocean_life::{ENV_BED_RIPPLES, ENV_PIER_PILES};
        // (the blind review of 2026-12-05) the pier piles alone are on in the play look
        assert_eq!(parse_full(&raw(&["--play"])).unwrap().0.look.habitat_env, ENV_PIER_PILES);
        assert_eq!(parse_full(&raw(&["--play", "--no-pier-piles"])).unwrap().0.look.habitat_env, 0);
        assert_eq!(parse_full(&raw(&["--play", "--bench"])).unwrap().0.look.habitat_env, 0);
        let (a, _, _) = parse_full(&raw(&["--play", "--dive-site", "kelp", "--pier-piles", "--bed-ripples"])).unwrap();
        assert_eq!(a.look.habitat_env, ENV_PIER_PILES | ENV_BED_RIPPLES);
        assert!(a.look.ocean_life, "the parts draw with the habitats");
        assert!(play_look_switches().iter().any(|s| s == "--no-pier-piles"), "part of the play look");
        assert!(!play_look_switches().iter().any(|s| s.contains("bed-ripples")), "the other parts are not");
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
        assert_eq!(g.traffic_incidents, None, "--traffic-incidents remains opt-in");
        assert_eq!(g.traffic_emergencies, None, "--traffic-emergencies remains opt-in");
        assert_eq!(g.injury_fx, None);
        let (a_on, _, g_on) = parse_full(&raw(&["--play", "--streetscape", "--streetscape-look", "--structure-weather", "--car-signals", "--traffic-incidents", "--traffic-emergencies", "--no-injury-fx"])).unwrap();
        assert!(a_on.look.structure_weather && a_on.look.car_signals && !a_on.look.injury_fx);
        assert_eq!(g_on.streetscape, Some(true));
        assert_eq!(g_on.traffic_incidents, Some(true));
        assert_eq!(g_on.traffic_emergencies, Some(true));
        assert_eq!(g_on.injury_fx, Some(false), "--no-injury-fx must update both Track 1 agents and Track 4 look");
        let (a_off, _, g_off) = parse_full(&raw(&["--play", "--streetscape", "--no-streetscape", "--structure-weather", "--no-structure-weather", "--car-signals", "--no-car-signals", "--traffic-incidents", "--no-traffic-incidents", "--traffic-emergencies", "--no-traffic-emergencies", "--no-injury-fx", "--injury-fx"])).unwrap();
        assert!(!a_off.look.structure_weather && !a_off.look.car_signals && a_off.look.injury_fx);
        assert_eq!(g_off.streetscape, Some(false));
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
        assert!(a.props2.arbor && a.props2.leaf_pbr);
        assert!(a.props2.tree_impostors, "the far trees as impostors in the play look");
        assert_eq!(g.road_wear, Some(true));
        assert_eq!(g.pavement_age, Some(true));
        assert_eq!(g.street_tapers, Some(true));
        assert_eq!(g.bikeways, Some(true));
        assert_eq!(g.bike_lane_green, Some(true));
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
            "--no-arbor",
            "--no-leaf-pbr",
            "--no-tree-impostors",
            "--no-road-wear",
            "--no-pavement-age",
            "--no-street-tapers",
            "--no-bikeways",
            "--no-bike-lane-green",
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
        assert!(!a.props2.arbor && !a.props2.leaf_pbr);
        assert!(!a.props2.tree_impostors);
        assert_eq!(g.road_wear, Some(false));
        assert_eq!(g.pavement_age, Some(false));
        assert_eq!(g.street_tapers, Some(false));
        assert_eq!(g.bikeways, Some(false));
        assert_eq!(g.bike_lane_green, Some(false));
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
    fn play_bench_keeps_default_medium_tier() {
        let (a, o, g) = parse_full(&raw(&["--play", "--bench"])).unwrap();
        assert!(o.bench);
        assert_eq!(a.quality, crate::quality::Quality::Medium);
        assert!(!a.kit_detail);
        assert!(a.structures.is_none());
        assert!(!a.beaver_house && !a.look.ocean_life && !a.look.dome_env && !a.look.sky.cine_camera);
        assert!(!g.play_street_defaults && !g.play_facade_defaults);
        assert_eq!(g.yard_detail, None);
        assert!(!a.props2.tree_keep && !a.props2.tree_sizes && !a.props2.tree_species);
        assert!(!a.props2.arbor && !a.props2.leaf_pbr && !a.props2.tree_impostors);
        assert_eq!(g.road_wear, None);
        assert_eq!(g.pavement_age, None);
        assert_eq!(g.street_tapers, None);
        assert_eq!(g.bikeways, None);
        assert_eq!(g.bike_lane_green, None);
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
    fn golden_gate_park_all_play_look_and_overrides() {
        // Default `--play`, `--play --bench`, and `--play-look` stay 100% unchanged (all 27 park switches off).
        for line in [
            &["--play"][..],
            &["--play", "--bench"][..],
            &["--play", "--bench", "--play-look"][..],
            &["--play", "--quality", "hyper"][..],
        ] {
            let (a, _, _) = parse_full(&raw(line)).unwrap();
            assert!(!a.capture_park, "{line:?}");
            assert!(
                a.park_layer_flags().iter().all(|(_, on)| !*on),
                "park layers must remain off by default in {line:?}"
            );
        }
        assert!(
            !play_look_switches()
                .iter()
                .any(|s| s.contains("golden-gate-park") || s.starts_with("--park-") || s.starts_with("--no-park-")),
            "Golden Gate Park switches must stay opt-in outside play_look_switches"
        );

        // `--play --golden-gate-park-all` turns on all 27 park layers while keeping the play look intact.
        let (base_a, _, base_g) = parse_full(&raw(&["--play"])).unwrap();
        let (all_a, _, all_g) = parse_full(&raw(&["--play", "--golden-gate-park-all"])).unwrap();
        assert!(!all_a.capture_park);
        assert!(all_a.park_layer_flags().iter().all(|(_, on)| *on));
        assert_eq!(format!("{:?}", all_a.look), format!("{:?}", base_a.look));
        assert_eq!(format!("{:?}", all_a.props2), format!("{:?}", base_a.props2));
        assert_eq!(all_g, base_g);

        // Parity between `--play --golden-gate-park-all` and `--play-look --golden-gate-park-all`.
        let main_all = crate::parse_args_from(&raw(&["--play-look", "--golden-gate-park-all"])).unwrap();
        assert_eq!(all_a.park_layer_flags(), main_all.park_layer_flags());
        assert_eq!(
            crate::bench::shots::look_digest(&all_a),
            crate::bench::shots::look_digest(&main_all)
        );

        // Any later `--no-park-*` or `--no-golden-gate-park` override clears only that layer.
        for (i, (off_flag, _)) in all_a.park_layer_flags().iter().enumerate() {
            let (overridden, _, _) = parse_full(&raw(&["--play", "--golden-gate-park-all", off_flag])).unwrap();
            for (j, (name, on)) in overridden.park_layer_flags().iter().enumerate() {
                assert_eq!(*on, i != j, "--play --golden-gate-park-all {off_flag}: expected {name} = {}", i != j);
            }
        }

        // `--no-golden-gate-park-all` restores plain `--play` completely.
        let (cleared, _, cleared_g) = parse_full(&raw(&["--play", "--golden-gate-park-all", "--no-golden-gate-park-all"])).unwrap();
        assert!(cleared.park_layer_flags().iter().all(|(_, on)| !*on));
        assert_eq!(cleared_g, base_g);
        assert_eq!(
            crate::bench::shots::look_digest(&cleared),
            crate::bench::shots::look_digest(&base_a)
        );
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
    fn stable_car_shadows_switch_works_in_play() {
        assert!(parse_full(&raw(&["--play"])).unwrap().0.look.stable_car_shadows);
        assert!(!parse_full(&raw(&["--play", "--no-stable-car-shadows"])).unwrap().0.look.stable_car_shadows);
        assert!(parse_full(&raw(&["--play", "--no-stable-car-shadows", "--stable-car-shadows"])).unwrap().0.look.stable_car_shadows);
        assert!(!parse_full(&raw(&["--play", "--bench", "--no-stable-car-shadows"])).unwrap().0.look.stable_car_shadows);
    }
}
