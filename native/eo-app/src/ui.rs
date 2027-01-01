//! The interface (`eo-ui`) in the app, behind its own flags so the default
//! paths and `--bench` are untouched:
//!
//!   eo-app --ui                      windowed: title, boot progress, HUD over the fly-through, pause
//!   eo-app --capture-ui SCREEN       offscreen 1920x1080 PNG, no window:
//!                                    title | loading | pause | settings | hud | map | all,
//!                                    and (not in all) settings-hyper | settings-world | pause-settings
//!                                    | photo | photo-look
//!                                    (photo: photo mode's panel over a frame through its
//!                                    pipeline, the Camera page with focus peaking on; photo-look:
//!                                    its Look page, monochrome through its contrast filter; with
//!                                    `--no-photo-mode`, the HUD frame it replaces)
//!   eo-app --ui-bench                HUD on over the street walk, plus each full-screen
//!                                    menu; prints the UI's own cost with PASS/FAIL
//!
//! Also read: --out DIR, --frames N, --warmup N, --no-cache, --cache DIR,
//! --no-models, --no-kit, --no-shadows, `--quality` and every switch it sets
//! (quality.rs; the rest keep the app's defaults).
//!
//! The settings screen drives the window (`--ui` only; the captures and the
//! bench never read the player's file). At start the stored "Lighting and
//! detail" tier, "Sun shadows" off and "Grade-separated roads" apply as if
//! `--quality TIER`, `--no-shadows` and `--structures [--tunnels]` were written
//! first on the line, so every switch given on the line wins (the last
//! `--quality`, a feature's own switch wherever it stands, the last of
//! `--structures` / `--no-structures`). A fresh install's record changes
//! nothing. A change in the menu reaches the running renderer where the
//! feature allows (`live_look`); the rest waits for a restart, as the rows'
//! notes say. `--no-settings-apply` leaves the renderer and the world as the
//! line alone sets them (the frame before the settings drove it).

use crate::models::{ModelRuntime, make_renderer};
use crate::{Args, World, load_world};
use anyhow::{Result, anyhow};
use eo_render::camera::Camera;
use eo_render::{GpuContext, GpuOptions, QUERIES_PER_FRAME, Renderer, Targets, read_mapped, wgpu};
use eo_ui::{Event, HudMode, HudState, Input, PauseTab, Screen, TitleView, Ui, Weapon, WeaponKind};
use glam::Vec3;
use std::path::PathBuf;
use std::time::Instant;

/// The HUD's own budget and the full-screen menus' (owner's numbers).
pub const HUD_BUDGET_MS: f64 = 0.3;
pub const MENU_BUDGET_MS: f64 = 1.0;
const W: u32 = 1920;
const H: u32 = 1080;
const EYE_M: f32 = 1.7;

const ALL_NATURE_BITS: u32 = eo_render::look::NATURE_FOLIAGE
    | eo_render::look::NATURE_LOD_FADE
    | eo_render::look::NATURE_TURF
    | eo_render::look::NATURE_PALM
    | eo_render::look::NATURE_HILLS
    | eo_render::look::NATURE_COVER
    | eo_render::look::NATURE_BARE
    | eo_render::look::NATURE_PALM_VARIETY
    | eo_render::look::NATURE_CROWN
    | eo_render::look::NATURE_FAR_PALMS
    | eo_render::look::NATURE_PROP_FAR
    | eo_render::look::NATURE_HILL_RELIEF
    | eo_render::look::NATURE_LEAF_SHADE
    | eo_render::look::NATURE_WET_FOLIAGE
    | eo_render::look::NATURE_LAWN_ALBEDO;

const ALL_CAM_BITS: u32 = eo_render::cine_post::CAM_BIT_TONE
    | eo_render::cine_post::CAM_BIT_WB
    | eo_render::cine_post::CAM_BIT_HALATION
    | eo_render::cine_post::CAM_BIT_SHARPEN
    | eo_render::cine_post::CAM_BIT_FLARE
    | eo_render::cine_post::CAM_BIT_RESOLVE
    | eo_render::cine_post::CAM_BIT_PRINT;

#[derive(Clone, Debug)]
pub enum Mode {
    Window,
    Capture(Vec<String>),
    Bench,
}

pub struct Flags {
    pub mode: Mode,
    args: Args,
    /// The command line, to expand the settings over again when they change.
    raw: Vec<String>,
    /// Whether the stored settings drive the renderer and the world (`settings_apply`).
    apply: bool,
}

pub(crate) fn sf_clock_hour_now() -> f64 {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(eo_render::look::DEFAULT_HOUR * 3600.0);
    ((secs / 3600.0) + eo_look::sun::UTC_OFFSET_HOURS).rem_euclid(24.0)
}

pub(crate) fn parse_weather_mode(v: &str) -> Result<eo_render::sky::WeatherMode> {
    Ok(match v {
        "schedule" | "auto" => eo_render::sky::WeatherMode::Schedule,
        k => eo_render::sky::WeatherMode::Preset(
            eo_sky::Kind::parse(k).ok_or_else(|| {
                anyhow!("--weather clear|marine|overcast|fog|drizzle|light-rain|sun-rain|rain|heavy-rain|storm|damp|schedule, not {k}")
            })?,
        ),
    })
}

fn cli_has_any(raw: &[String], flags: &[&str]) -> bool {
    raw.iter().any(|a| flags.contains(&a.as_str()))
}

/// What the stored settings set, as the switches they stand for, written
/// before the line's own (so the line's win): the tier, and the roads.
fn stored_switches(s: &eo_ui::settings::Settings) -> Vec<(&'static str, Option<&str>)> {
    let mut v = vec![("--quality", Some(s.performance.lighting.as_str()))];
    match s.world.structures.as_str() {
        "on" => v.push(("--structures", None)),
        "tunnels" => v.extend([("--structures", None), ("--tunnels", None)]),
        _ => {}
    }
    v
}

/// Compute effective TAAU/SSAA internal render scale from `Settings` (`resolution_scale`
/// and `internal_resolution` / `player.resolution` cap) for a target output height.
pub(crate) fn effective_render_scale(s: &eo_ui::settings::Settings, out_h: u32) -> f32 {
    let mut scale = (s.performance.resolution_scale as f32).clamp(0.5, 2.0);
    let cap_h: Option<u32> = match s.player.resolution.as_str() {
        "1280x720" => Some(720),
        "1920x1080" => Some(1080),
        "2560x1440" => Some(1440),
        _ => match s.performance.internal_resolution.as_str() {
            "1080p" => Some(1080),
            "1440p" => Some(1440),
            _ => None,
        },
    };
    if let Some(ch) = cap_h {
        if out_h > 0 {
            scale *= (ch as f32 / out_h as f32).min(1.0);
        }
    }
    let clamped = scale.clamp(0.5, 2.0);
    if (clamped - 1.0).abs() < 0.001 { 1.0 } else { clamped }
}

fn parse_dynamic_res_fps(v: &str) -> f32 {
    match v {
        "60" => 60.0,
        "90" => 90.0,
        "100" => 100.0,
        "120" => 120.0,
        _ => 0.0,
    }
}

/// Apply stored `earth-online.features.v1` overrides and performance live toggles
/// (`shadows`, `reflections`, `postEffects`, `resolutionScale`, `internalResolution`,
/// `antialiasing`, `dynamicRes`) onto `args` without overriding any explicit CLI flag
/// present in `raw`.
///
/// When `apply_globals` is true (startup before worker threads launch), also updates
/// process-level feature switches (`models`, `facade`, `eo_street`, `agents`, etc.).
pub(crate) fn apply_feature_overrides(
    s: &eo_ui::settings::Settings,
    raw: &[String],
    args: &mut Args,
    apply_globals: bool,
) {
    apply_feature_overrides_with(s, raw, args, apply_globals, false);
}

pub(crate) fn apply_feature_overrides_with(
    s: &eo_ui::settings::Settings,
    raw: &[String],
    args: &mut Args,
    apply_globals: bool,
    play_defaults: bool,
) {
    if !cli_has_any(raw, &["--quality"]) {
        if s.performance.reflections == "off" && !cli_has_any(raw, &["--no-ssr", "--no-sky"]) {
            args.look.sky.ssr = false;
        }
        if s.performance.post_effects == "off" && !cli_has_any(raw, &["--bloom", "--no-bloom", "--shafts", "--no-shafts", "--no-sky"]) {
            args.look.sky.bloom = false;
            args.look.sky.shafts = false;
        }
    }
    if !cli_has_any(raw, &["--render-scale", "--taau", "--no-taau", "--ssaa", "--no-ssaa", "--no-sky"])
        && (s.performance.preset_name() == "custom"
            || !s.features.is_empty()
            || (!cli_has_any(raw, &["--quality"])
                && (s.performance.resolution_scale - 1.0).abs() > 1e-4))
    {
        args.look.sky.render_scale = effective_render_scale(s, args.height);
    }
    if !cli_has_any(raw, &["--metalfx", "--no-metalfx", "--tsr", "--no-tsr", "--taa", "--no-taa", "--cmaa2", "--no-cmaa2", "--no-sky"]) {
        match s.performance.antialiasing.as_str() {
            "off" => {
                args.look.sky.taa = false;
                args.look.sky.tsr = false;
                args.look.sky.cmaa2 = false;
                args.look.sky.metalfx = false;
            }
            "cmaa2" => {
                args.look.sky.taa = false;
                args.look.sky.tsr = false;
                args.look.sky.cmaa2 = true;
                args.look.sky.metalfx = false;
            }
            "metalfx" => {
                args.look.sky.taa = true;
                args.look.sky.tsr = false;
                args.look.sky.cmaa2 = false;
                args.look.sky.metalfx = true;
            }
            "tsr" => {
                if s.features.preset.is_some() || !cli_has_any(raw, &["--quality"]) {
                    args.look.sky.taa = true;
                    args.look.sky.tsr = true;
                    args.look.sky.cmaa2 = false;
                    args.look.sky.metalfx = false;
                }
            }
            "taa" => {
                if s.features.preset.is_some()
                    || (!play_defaults
                        && !cli_has_any(raw, &["--quality"])
                        && s.performance.lighting == "medium")
                {
                    args.look.sky.taa = true;
                    args.look.sky.tsr = false;
                    args.look.sky.cmaa2 = false;
                    args.look.sky.metalfx = false;
                }
            }
            _ => {}
        }
    }
    if !cli_has_any(raw, &["--dynamic-res", "--no-dynamic-res", "--no-sky"]) {
        let fps = parse_dynamic_res_fps(&s.performance.dynamic_res);
        if fps > 0.0 || s.features.preset.is_some() || args.look.sky.drs_target_fps > 0.0 {
            args.look.sky.drs_target_fps = fps;
        }
    }
    let mut play_settings;
    let f = if play_defaults {
        play_settings = s.clone();
        play_settings.keep_play_map();
        &play_settings.features
    } else {
        &s.features
    };
    if f.is_empty() {
        return;
    }
    // (eo-ui light_switches) the critic-gated lighting switches: a stored toggle, or the stored
    // preset's membership from the table, as each one's default; the line's `--X` / `--no-X`
    // (`LightChoice::given`, from `quality::Switches`) still wins.
    for (i, sw) in eo_ui::light_switches::LIGHT_SWITCHES.iter().enumerate() {
        if let Some(v) = f.light_value(sw.key) {
            args.light.defaults = args.light.defaults.with(i, v);
        }
    }
    crate::quality::settle_light(args);
    if !cli_has_any(raw, &["--time-of-day", "--time"]) {
        if f.live_sf_time == Some(true) {
            args.time_of_day = sf_clock_hour_now();
        } else if let Some(h) = f.time_of_day {
            args.time_of_day = h;
        }
    }
    if !cli_has_any(raw, &["--weather"]) {
        if let Some(w) = f.weather.as_deref() {
            if let Ok(mode) = parse_weather_mode(w) {
                args.look.sky.weather = mode;
            }
        }
    }
    if let Some(v) = f.soft_shadows {
        if !cli_has_any(raw, &["--soft-shadows", "--no-soft-shadows", "--cascade-blend", "--no-cascade-blend", "--far-shadows", "--no-far-shadows"]) {
            args.look.soft_shadows = v;
            if v {
                args.look.shadow_slope_bias = true;
                args.look.lighting.cascade_blend = true;
                if args.look.lighting.far_shadows == 0 {
                    args.look.lighting.far_shadows = 1;
                }
            } else {
                args.look.lighting.cascade_blend = false;
                args.look.lighting.far_shadows = 0;
            }
        }
    }
    if let Some(v) = f.screen_gi {
        if !cli_has_any(raw, &["--screen-gi", "--no-screen-gi", "--ao-albedo", "--no-ao-albedo", "--sun-bounce", "--no-sun-bounce", "--occluder-light", "--no-occluder-light", "--dome-env", "--no-dome-env"]) {
            args.look.screen_gi = v;
            args.look.ao_albedo = v;
            args.look.dome_env = v;
            if v {
                args.look.ao = true;
                if args.look.lighting.ambient_volume == 0 {
                    args.look.lighting.ambient_volume = 1;
                    args.look.lighting.ground_bounce = true;
                }
                args.look.occluder_light = true;
                if args.look.lighting.far_shadows > 0 {
                    args.look.sun_bounce = true;
                }
            } else {
                args.look.occluder_light = false;
                args.look.sun_bounce = false;
            }
        }
    }
    if let Some(v) = f.volumetric_clouds {
        if !cli_has_any(raw, &["--volumetric-clouds", "--no-volumetric-clouds"]) {
            args.look.sky.volumetric_clouds = v;
        }
    }
    if let Some(v) = f.weather_fx {
        if !cli_has_any(raw, &["--weather-fx", "--no-weather-fx"]) {
            args.look.sky.weather_fx = v;
        }
    }
    if let Some(v) = f.wet_surfaces {
        if !cli_has_any(raw, &["--wet-surfaces", "--no-wet-surfaces", "--screen-reflect", "--no-screen-reflect", "--wet-relief", "--no-wet-relief", "--lamp-streaks", "--no-lamp-streaks"]) {
            args.look.sky.wet_surfaces = v;
            args.look.sky.screen_reflect = v;
            args.look.sky.wet_relief = v;
            args.look.sky.lamp_streaks = v;
        }
    }
    if let Some(v) = f.night_photometry {
        if !cli_has_any(
            raw,
            &[
                "--night-photometry", "--no-night-photometry", "--lamp-bounce", "--no-lamp-bounce",
                "--urban-sky", "--no-urban-sky", "--office-floors", "--no-office-floors",
                "--room-depth", "--no-room-depth", "--lamp-units", "--no-lamp-units",
                "--luminaires", "--no-luminaires", "--rear-lamps", "--no-rear-lamps",
                "--signal-spill", "--no-signal-spill", "--lit-rooms", "--no-lit-rooms",
                "--wire-light", "--no-wire-light",
            ],
        ) {
            args.look.sky.night_photometry = v;
            args.look.sky.lamp_bounce = v;
            args.look.sky.urban_sky = v;
            args.look.sky.office_floors = v;
            args.look.sky.room_depth = v;
            args.look.sky.lamp_units = v;
            args.look.sky.luminaires = v;
            args.props2.luminaires = v;
            args.look.sky.rear_lamps = v;
            if !cli_has_any(raw, &["--signals", "--no-signals"]) {
                args.look.sky.signal_spill = v;
            }
            args.look.sky.lit_rooms = v;
            args.look.sky.wire_light = v;
            if v {
                if args.look.lighting.light_shadows == 0 {
                    args.look.lighting.light_shadows = 1;
                }
                if args.look.lighting.lit_fog == 0 && !cli_has_any(raw, &["--lit-fog", "--no-lit-fog"]) {
                    args.look.lighting.lit_fog = 1;
                }
                if args.look.sky.shop_light == 0 {
                    args.look.sky.shop_light = 1;
                }
            } else {
                args.look.sky.shop_light = 0;
                if !cli_has_any(raw, &["--lit-fog", "--no-lit-fog"]) {
                    args.look.lighting.lit_fog = 0;
                }
            }
        }
    }
    if let Some(v) = f.phys_sky {
        if !cli_has_any(raw, &["--phys-sky", "--no-phys-sky", "--no-ap-lut"]) {
            args.look.sky.phys_sky = v;
            args.look.sky.ap_lut = v;
        }
    }
    if let Some(v) = f.bridge_detail {
        if apply_globals && !cli_has_any(raw, &["--bridge-detail", "--no-bridge-detail"]) {
            crate::set_bridge_detail(v);
        }
    }
    if let Some(v) = f.aaa_buildings {
        if !cli_has_any(raw, &["--aaa-buildings", "--no-aaa-buildings", "--kit-detail", "--no-kit-detail", "--facade-clutter", "--no-facade-clutter"]) {
            let mut launch = crate::quality::Switches::default();
            launch.overlay_launch(raw);
            let layers = launch.building_layers(if v { eo_render::look::AAA_ALL } else { 0 });
            args.look.aaa_buildings = layers;
            args.look.sky.aaa_aerial = layers & eo_render::look::AAA_AERIAL != 0;
            if v {
                args.kit_detail = true;
                if args.facade_clutter == 0 {
                    args.facade_clutter = 1;
                }
            } else {
                args.kit_detail = false;
                args.facade_clutter = 0;
            }
            if apply_globals {
                if let Some(globals) = &mut args.play_globals {
                    globals.set_facade_defaults(v);
                }
                eo_render::facade::set_play_defaults(v);
            }
        }
    }
    if let Some(v) = f.street_pbr {
        if !cli_has_any(raw, &["--street-pbr", "--no-street-pbr", "--road-wear", "--no-road-wear", "--pavement-age", "--no-pavement-age"]) {
            if apply_globals {
                crate::models::set_play_street_defaults(v);
                crate::models::set_play_road_wear(v);
                crate::models::set_play_pavement_age(v);
            }
            if !cli_has_any(raw, &["--grime", "--no-grime"]) {
                if v && args.look.grime == 0 {
                    args.look.grime = 1;
                } else if !v {
                    args.look.grime = 0;
                }
            }
        }
    }
    if let Some(v) = f.street_survey {
        if !cli_has_any(raw, &["--street-survey", "--no-street-survey", "--bikeways", "--no-bikeways", "--street-tapers", "--no-street-tapers", "--survey-parking", "--no-survey-parking", "--midblock-crossings", "--no-midblock-crossings"]) {
            if apply_globals {
                eo_street::options::set_tapers(v);
                eo_street::options::set_bikeways(v);
                eo_street::options::set_survey_parking(v);
                eo_street::options::set_midblock(v);
            }
        }
    }
    if let Some(v) = f.signals_furniture {
        if !cli_has_any(raw, &["--signals", "--no-signals", "--no-props", "--no-props2"]) {
            // A stored group sits below individual command-line overrides.
            let parsed = args.props2;
            args.props2.set_signals(v);
            if cli_has_any(raw, &["--signal-light", "--no-signal-light"]) {
                args.props2.signal_light = parsed.signal_light;
            }
            if cli_has_any(raw, &["--wall-meter-model", "--no-wall-meter-model"]) {
                args.props2.wall_meter_model = parsed.wall_meter_model;
            }
            if !cli_has_any(raw, &["--surveyed-furniture", "--no-surveyed-furniture"]) {
                args.props2.surveyed_furniture = v;
            }
            if !cli_has_any(raw, &["--stand-ins", "--no-stand-ins"]) {
                args.props2.stand_ins = v;
            }
            if !cli_has_any(raw, &["--signal-spill", "--no-signal-spill", "--night-photometry", "--no-night-photometry"]) {
                args.look.sky.signal_spill = v;
            }
        }
    }
    if let Some(level) = f.beaver_house.as_deref() {
        if !cli_has_any(raw, &["--beaver-house", "--no-beaver-house", "--house-finishes", "--no-house-finishes", "--house-patina", "--no-house-patina", "--house-furniture", "--no-house-furniture", "--house-photo", "--no-house-photo", "--house-fitted-dining", "--no-house-fitted-dining"]) {
            args.beaver_house = level != "off";
            args.house_finishes = matches!(level, "furnished" | "photo" | "fitted");
            args.house_patina = matches!(level, "furnished" | "photo" | "fitted");
            args.house_furniture = matches!(level, "furnished" | "photo" | "fitted");
            args.house_photo = matches!(level, "photo" | "fitted");
            args.house_fitted_dining = level == "fitted";
        }
    }
    if let Some(v) = f.foliage_light {
        if !cli_has_any(raw, &["--foliage-light", "--no-foliage-light"]) {
            // Play has chosen its parts already (the lawn's among them): on keeps them.
            if !v || !play_defaults || args.look.nature == 0 {
                args.look.nature = if v { ALL_NATURE_BITS } else { 0 };
            }
            if apply_globals {
                eo_landmarks::features::set_palm_detail(v);
            }
        }
    }
    if let Some(v) = f.street_trees {
        // A saved choice overrides the launcher's defaults. Explicit switches still win.
        let raw = &raw[crate::measured::inserted_count(raw)..];
        if !cli_has_any(raw, &["--street-trees", "--no-street-trees", "--tree-keep", "--no-tree-keep", "--tree-sizes", "--no-tree-sizes", "--tree-species", "--no-tree-species", "--tree-basins", "--no-tree-basins"]) {
            args.props2.tree_keep = v;
            args.props2.tree_sizes = v;
            args.props2.tree_species = v;
            args.props2.tree_basins = v;
        }
        // Disabling the group suppresses its implicit inventory and walk clearance.
        if !v && !cli_has_any(raw, &["--street-trees", "--no-street-trees", "--inventory-trees", "--no-inventory-trees"]) {
            args.props2.inventory_trees = false;
        }
        if !v && !cli_has_any(raw, &["--street-trees", "--no-street-trees", "--tree-walk-room", "--no-tree-walk-room"]) {
            args.props2.tree_walk_room = false;
        }
    }
    if let Some(v) = f.yard_detail {
        if apply_globals && !cli_has_any(raw, &["--yard-detail", "--no-yard-detail"]) {
            eo_props::yards::set_enabled(v);
        }
    }
    if let Some(v) = f.water_detail {
        if !cli_has_any(raw, &["--water-detail", "--no-water-detail", "--water-wind-texture", "--no-water-wind-texture", "--water-lean", "--no-water-lean", "--floating-docks", "--no-floating-docks"]) {
            if v {
                args.look.water_features |= eo_render::water::FEAT_WIND;
                args.look.water_parts_off = 0;
                args.floating_docks = true;
            } else {
                args.look.water_features &= !eo_render::water::FEAT_WIND;
                args.look.water_parts_off = eo_water::switches::LEAN;
                args.floating_docks = false;
            }
        }
    }
    if let Some(v) = f.underwater_habitats {
        if !cli_has_any(raw, &["--underwater-habitats", "--no-underwater-habitats", "--ocean-life", "--no-ocean-life", "--cove-detail", "--no-cove-detail", "--water-optics", "--no-water-optics"]) {
            args.look.ocean_life = v;
            args.look.ocean_reef = v;
            args.look.dive_detail = v;
            args.look.coastal_habitat = v;
            args.look.reef_materials = v;
            args.look.dive_daylight = v;
            args.look.reef_kelp = v;
            args.look.reef_canopy_light = v;
            args.look.reef_rocks = v;
            args.cove_detail = v;
            args.look.cove_detail = v;
            args.look.cove_canopy = v;
            args.look.cove_sediment = v;
            args.look.cove_daylight = v;
            args.cove_pile_contact = v;
            args.black_point_intertidal = v;
            args.black_point_rockweed = v;
            args.underwater_habitats = v;
            args.look.water_optics = v;
            args.look.dive_exposure = v;
        }
    }
    if let Some(v) = f.landmark_access {
        if !cli_has_any(raw, &["--landmark-access", "--no-landmark-access"]) {
            args.landmark_access = v;
        }
    }
    if let Some(v) = f.crowd_detail {
        if apply_globals && !cli_has_any(raw, &["--crowd", "--no-crowd"]) {
            use std::sync::atomic::Ordering::Relaxed;
            crate::agents::CROWD.store(v, Relaxed);
            crate::agents::PEOPLE_GROUPS.store(v, Relaxed);
            crate::agents::PEOPLE_CROSSWALKS.store(v, Relaxed);
            crate::agents::PEOPLE_WINDOWS.store(v, Relaxed);
            crate::agents::PEOPLE_STAGGER.store(v, Relaxed);
            crate::agents::PEOPLE_EVENING.store(v, Relaxed);
            eo_agents::feed::set_personal_space(v);
            eo_render::agents::set_people_shading(v);
            eo_render::agents::set_people_bounce(v);
            if !cli_has_any(raw, &["--people-capsules", "--no-people-capsules"]) {
                eo_render::agents::set_people_capsules(v);
            }
            eo_render::agents::set_people_lamps(v);
            eo_agents::motion::set_steady_heads(v);
            eo_agents::motion::set_more_idles(v);
            if !cli_has_any(raw, &["--people-gait", "--no-people-gait"]) {
                eo_agents::motion::set_realistic_gait(v);
            }
            if !cli_has_any(raw, &["--npc-hero-gait", "--no-npc-hero-gait"]) {
                eo_agents::npc_gait::set_enabled(v);
            }
        }
    }
    if let Some(v) = f.car_finish {
        if !cli_has_any(raw, &["--car-finish", "--no-car-finish", "--car-materials", "--no-car-materials", "--car-contact", "--no-car-contact", "--car-reflections", "--no-car-reflections", "--car-density", "--no-car-density", "--car-panels", "--no-car-panels"]) {
            let b = u8::from(v);
            args.look.car_materials = b;
            args.look.car_contact = b;
            args.look.car_reflections = b;
            args.look.car_finish = b;
            if apply_globals {
                crate::agents::set_car_density(v);
                eo_render::agents::set_car_panels(v);
            }
        }
    }
    if let Some(v) = f.cine_camera {
        if !cli_has_any(raw, &["--cine-camera", "--no-cine-camera", "--look", "--no-look", "--photo-finish", "--no-photo-finish"]) {
            if v {
                args.look.look = eo_render::look::LookProfile::Cinematic;
                args.look.sky.cinematic = true;
                args.look.sky.cine_camera = true;
                let keep_opt_in = args.look.sky.cam_bits
                    & (eo_render::cine_post::CAM_BIT_ANAMORPHIC
                        | eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE
                        | eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER
                        | eo_render::cine_post::CAM_BIT_ADAPT_GLARE);
                // Play has chosen its camera's parts already (the photo meter, the sunlit meter,
                // the shade balance): on keeps them, this older and shorter list would drop them.
                if !play_defaults || args.look.sky.cam_bits & ALL_CAM_BITS == 0 {
                    args.look.sky.cam_bits = ALL_CAM_BITS | keep_opt_in;
                }
                if args.look.photo_finish == 0 {
                    args.look.photo_finish = 1;
                }
            } else {
                args.look.sky.cine_camera = false;
                args.look.sky.cam_bits = 0;
            }
        }
    }
    if let Some(v) = f.dof {
        if !cli_has_any(raw, &["--dof", "--no-dof", "--no-sky"]) {
            args.look.sky.dof = v;
        }
    }
    if let Some(v) = f.motion_blur {
        if !cli_has_any(raw, &["--motion-blur", "--no-motion-blur", "--no-sky"]) {
            args.look.sky.motion_blur = v;
        }
    }
    if let Some(v) = f.rt_gi {
        if !cli_has_any(raw, &["--rt-gi", "--no-rt-gi"]) {
            args.look.lighting.rt_gi = v;
        }
    }
    if let Some(v) = f.rt_reflect {
        if !cli_has_any(raw, &["--rt-reflect", "--no-rt-reflect"]) {
            args.look.lighting.rt_reflect = v;
        }
    }
    if let Some(v) = f.far_facades {
        if apply_globals && !cli_has_any(raw, &["--far-facades", "--no-far-facades"]) {
            eo_render::facade::set_far_facades(v);
        }
    }
    if let Some(v) = f.tree_crowns {
        if apply_globals && !cli_has_any(raw, &["--tree-crowns", "--no-tree-crowns"]) {
            eo_props::eztree::crown::set_tree_crowns_enabled(v);
        }
    }
    if let Some(v) = f.car_wet_lamps {
        if !cli_has_any(raw, &["--car-lamps", "--no-car-lamps", "--car-wet", "--no-car-wet"]) {
            let b = u8::from(v);
            args.look.car_lamps = b;
            args.look.car_wet = b;
            if v {
                args.look.car_materials = 1;
                args.look.car_contact = 1;
            }
        }
    }
    crate::flags::apply_layer_limits(raw, &mut args.look);
}

fn apply_play_tier(sw: &crate::quality::Switches, a: &mut Args) {
    // A saved graphics tier selects neither the startup map nor its actors.
    let npc = a.npc;
    let actor = a.metahuman_actor.take();
    let crowd = a.metahuman_crowd.take();
    let fit = a.metahuman_fit.take();
    let interiors = (a.look.interior_volumes, a.look.station_patina, a.look.station_gi);
    sw.apply(a);
    a.npc = npc;
    a.metahuman_actor = actor;
    a.metahuman_crowd = crowd;
    a.metahuman_fit = fit;
    (a.look.interior_volumes, a.look.station_patina, a.look.station_gi) = interiors;
}

/// Apply saved graphics options without replacing the map selected at startup.
/// The menu's "Head Motion" and "Seat Field of View" in the live rows `car/cockpit.*` the
/// driver's view reads. Untouched sliders write nothing, so the file's values stand.
fn sync_comfort(s: &eo_ui::settings::Settings) {
    static LAST: std::sync::Mutex<(f64, f64)> = std::sync::Mutex::new((100.0, 55.0));
    let now = (s.player.head_motion_pct, s.player.seat_fov_deg);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last == now {
        return;
    }
    *last = now;
    let set = || -> anyhow::Result<bool> {
        let mut store = crate::scoped_settings::store()?;
        let mut next = store.layer().clone();
        let world = next.at.entry("world".into()).or_default();
        world.values.insert("car/cockpit.head_strength".into(), serde_json::from_value(serde_json::json!(now.0 / 100.0))?);
        world.values.insert("car/cockpit.fov_deg".into(), serde_json::from_value(serde_json::json!(now.1))?);
        store.set_layer(next)
    };
    if let Err(e) = set() {
        eprintln!("comfort settings: {e:#}");
    }
}

pub(crate) fn apply_play_settings(s: &eo_ui::settings::Settings, raw: &[String], args: &mut Args) {
    sync_comfort(s);
    crate::display::apply_settings(args, raw, &s.player);
    let has_saved_preset = s.features.preset.is_some();
    if (has_saved_preset || s.performance.lighting != eo_ui::settings::DEFAULT_LIGHTING_LEVEL)
        && !cli_has_any(raw, &["--quality"])
    {
        let mut sw = crate::quality::Switches::default();
        if sw.take("--quality", Some(s.performance.lighting.as_str())).is_ok() {
            let saved_structures = args.structures;
            let saved_cam_bits = args.look.sky.cam_bits;
            let saved_rt = (
                args.look.glass_rt,
                args.look.rt_shadows,
                args.look.hybrid_rooms,
                args.look.lighting.rt_reflect,
                args.look.rt_refine,
                args.look.unified_reflect,
                args.look.window_sunlight,
            );
            sw.overlay_launch(raw);
            apply_play_tier(&sw, args);
            args.structures = saved_structures;
            args.look.sky.cam_bits = saved_cam_bits;
            (
                args.look.glass_rt,
                args.look.rt_shadows,
                args.look.hybrid_rooms,
                args.look.lighting.rt_reflect,
                args.look.rt_refine,
                args.look.unified_reflect,
                args.look.window_sunlight,
            ) = saved_rt;
        }
    }
    if s.performance.shadows == "off" && !cli_has_any(raw, &["--no-shadows"]) {
        args.look.shadows = false;
    }
    apply_feature_overrides_with(s, raw, args, true, true);
}

/// Apply live-mutable settings changes to a running renderer (used by both `--ui`
/// and `--play` Pause -> Settings). Updates shadows, sky quality, SSR, bloom/shafts,
/// volumetric clouds, weather FX, weather mode, time of day, water detail and look.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_live_settings(
    raw: &[String],
    start: &Args,
    s: &eo_ui::settings::Settings,
    renderer: &mut Renderer,
    device: &wgpu::Device,
    play_defaults: bool,
    last_time_pref: &mut (Option<f64>, Option<bool>),
    last_weather_pref: &mut Option<String>,
) {
    sync_comfort(s);
    let mut wanted = if play_defaults {
        let mut a = start.clone();
        let has_saved_preset = s.features.preset.is_some();
        if (has_saved_preset || s.performance.lighting != eo_ui::settings::DEFAULT_LIGHTING_LEVEL)
            && !cli_has_any(raw, &["--quality"])
        {
            let mut sw = crate::quality::Switches::default();
            if sw.take("--quality", Some(s.performance.lighting.as_str())).is_ok() {
                let saved_structures = a.structures;
                let saved_sky = a.look.sky;
                let saved_nature = a.look.nature;
                let saved_cars = (a.look.car_materials, a.look.car_contact, a.look.car_reflections, a.look.car_finish, a.look.car_lamps, a.look.car_wet);
                let saved_rt = (
                    a.look.glass_rt,
                    a.look.rt_shadows,
                    a.look.hybrid_rooms,
                    a.look.lighting.rt_reflect,
                    a.look.rt_refine,
                    a.look.unified_reflect,
                    a.look.window_sunlight,
                );
                sw.overlay_launch(raw);
                apply_play_tier(&sw, &mut a);
                a.structures = saved_structures;
                // Keep live-runtime sky weather and play-mode extras intact when stepping tier.
                a.look.sky.weather = saved_sky.weather;
                a.look.sky.volumetric_clouds = saved_sky.volumetric_clouds;
                a.look.sky.weather_fx = saved_sky.weather_fx;
                a.look.sky.cloud_sculpt = saved_sky.cloud_sculpt;
                a.look.sky.cloud_lab = saved_sky.cloud_lab;
                a.look.sky.spectral_sky = saved_sky.spectral_sky;
                a.look.sky.cine_camera = saved_sky.cine_camera;
                a.look.sky.cam_bits = saved_sky.cam_bits;
                a.look.sky.render_scale = saved_sky.render_scale;
                a.look.sky.drs_target_fps = saved_sky.drs_target_fps;
                a.look.sky.drs_min_scale = saved_sky.drs_min_scale;
                a.look.sky.cmaa2 = saved_sky.cmaa2;
                a.look.sky.metalfx = saved_sky.metalfx;
                a.look.nature = saved_nature;
                (a.look.car_materials, a.look.car_contact, a.look.car_reflections, a.look.car_finish, a.look.car_lamps, a.look.car_wet) = saved_cars;
                (
                    a.look.glass_rt,
                    a.look.rt_shadows,
                    a.look.hybrid_rooms,
                    a.look.lighting.rt_reflect,
                    a.look.rt_refine,
                    a.look.unified_reflect,
                    a.look.window_sunlight,
                ) = saved_rt;
            }
        }
        if s.performance.shadows == "off" && !cli_has_any(raw, &["--no-shadows"]) {
            a.look.shadows = false;
        }
        apply_feature_overrides_with(s, raw, &mut a, false, true);
        a
    } else {
        match Flags::parse_with(raw, Some(s)) {
            Ok(f) => f.args,
            Err(e) => {
                eprintln!("settings: not applied: {e:#}");
                return;
            }
        }
    };

    if !cli_has_any(raw, &["--render-scale", "--taau", "--no-taau", "--ssaa", "--no-ssaa", "--no-sky"]) {
        wanted.look.sky.render_scale = effective_render_scale(s, renderer.look.out_size().1);
    }

    // Preserve live weather hotkey (`K`) unless the weather preference in Settings changed.
    let cur_weather_pref = s.features.weather.clone();
    if cur_weather_pref == *last_weather_pref && cur_weather_pref.is_none() {
        wanted.look.sky.weather = renderer.look.sky.options().weather;
    } else {
        *last_weather_pref = cur_weather_pref;
    }

    if wanted.look.sky.metalfx && !eo_render::metalfx::supports_device(device) {
        wanted.look.sky.metalfx = false;
        wanted.look.sky.tsr = true;
        wanted.look.sky.taa = true;
    }

    let look = live_look_on_device(&start.look, &wanted.look, device.features());
    if format!("{look:?}") != format!("{:?}", renderer.look.options) {
        renderer.look.set_options(device, look);
        renderer.set_drs_config(eo_render::drs::DrsConfig {
            target_fps: look.sky.drs_target_fps,
            min_scale: look.sky.drs_min_scale,
            ..Default::default()
        });
    }

    // Live time of day updates (without clobbering `[` / `]` hotkeys on unrelated edits).
    let cur_time_pref = (s.features.time_of_day, s.features.live_sf_time);
    if cur_time_pref != *last_time_pref && !cli_has_any(raw, &["--time-of-day", "--time"]) {
        *last_time_pref = cur_time_pref;
        let hour = if s.features.live_sf_time == Some(true) {
            sf_clock_hour_now()
        } else {
            s.features.time_of_day.unwrap_or(start.time_of_day)
        };
        renderer.look.set_time_of_day(hour);
    }
}

/// Whether the `--ui` parser takes `name` (no stored settings read): `--switch-census`.
pub(crate) fn census_parse(name: &str) -> Result<()> {
    Flags::parse_with(&["--ui".to_string(), name.to_string()], None).map(|_| ())
}

pub(crate) fn census_start(raw: &[String]) -> Result<(Args, crate::switch_census::activation::Choices)> {
    let flags = Flags::parse_with(raw, Some(&Default::default()))?;
    let views = [
        ("ui-bench".into(), matches!(flags.mode, Mode::Bench)),
        ("capture-ui".into(), matches!(flags.mode, Mode::Capture(_))),
        ("ui".into(), matches!(flags.mode, Mode::Window)),
        ("settings-apply".into(), flags.apply),
    ];
    let choices = crate::switch_census::activation::Choices::new(&flags.args, raw, views.into_iter().collect(), &[]);
    Ok((flags.args, choices))
}

impl Flags {
    /// The UI flags if any are present (then the app's own parser is not run).
    pub fn from_env() -> Option<Result<Flags>> {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        let has = |f: &str| raw.iter().any(|a| a == f);
        if !(has("--ui") || has("--capture-ui") || has("--ui-bench")) {
            return None;
        }
        Some(Self::parse(&crate::measured::world_args(raw)))
    }

    /// The line, and in the `--ui` window the player's stored settings under it.
    fn parse(raw: &[String]) -> Result<Flags> {
        let flags = Self::parse_with(raw, None)?;
        if !flags.apply {
            return Ok(flags);
        }
        let stored = eo_ui::settings::default_path().map(|p| eo_ui::settings::Settings::load(&p)).unwrap_or_default();
        Self::parse_with(raw, Some(&stored))
    }

    /// Only the `--ui` window applies the stored settings (the captures and
    /// the bench never read them), and not with `--no-settings-apply`.
    fn settings_apply(mode: &Mode, raw: &[String]) -> bool {
        matches!(mode, Mode::Window) && !raw.iter().any(|a| a == "--no-settings-apply")
    }

    /// The line with `stored` (the settings screen's record) applied under it:
    /// its tier, "Sun shadows" and roads as switches written before the line's.
    fn parse_with(raw: &[String], stored: Option<&eo_ui::settings::Settings>) -> Result<Flags> {
        let mut args = default_args();
        args.geometry = crate::cluster_scene::Geometry::from_args(raw, false);
        let mut mode = Mode::Window;
        let mut tier = crate::quality::Switches::default(); // `--quality` and the lighting switches
        if let Some(s) = stored {
            for (flag, value) in stored_switches(s) {
                if let Err(e) = tier.take(flag, value) {
                    eprintln!("settings: {flag} {} from the settings file not applied: {e:#}", value.unwrap_or(""));
                }
            }
            if s.performance.shadows == "off" {
                args.look.shadows = false; // "Sun shadows" off: `--no-shadows`
            }
        }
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
            if let Some(n) = args.game.take(s, it.as_slice().first().map(String::as_str))? {
                it.by_ref().take(n).for_each(drop); // (game_lane.rs) the game lane's switches
                continue;
            }
            let mut val = || it.next().cloned().ok_or_else(|| anyhow!("{s} needs a value"));
            match s.as_str() {
                "--ui" => {}
                // (`--capture-ui hud-play`) read from the raw line by `HudBackdrop::from_env`
                "--hud-backdrop" | "--hud-geo" | "--hud-drive" | "--hud-route" => drop(val()?),
                "--switch-report" => {} // main.rs prints the `switch report:` line (switch_census.rs)
                "--ui-bench" => mode = Mode::Bench,
                "--capture-ui" => {
                    let v = val()?;
                    let list = if v == "all" { ["title", "loading", "pause", "settings", "hud", "hud-drive", "map"].iter().map(|s| s.to_string()).collect() } else { v.split(',').map(|s| s.trim().to_string()).collect() };
                    mode = Mode::Capture(list);
                }
                "--out" => args.out_dir = Some(val()?.into()),
                "--width" => args.width = val()?.parse()?,
                "--height" => args.height = val()?.parse()?,
                "--frames" => args.frames = val()?.parse()?,
                "--warmup" => args.warmup = val()?.parse()?,
                "--cache" => args.cache_dir = Some(val()?.into()),
                "--no-cache" => args.no_cache = true,
                "--no-street-world-cache" => args.no_street_world_cache = true,
                "--no-shop-light-cache" => args.shop_light_cache = false,
                "--no-structures-cache" => args.no_structures_cache = true,
                "--no-lawn-blades-cache" => args.no_lawn_blades_cache = true,
                "--no-models" => args.models = false,
                "--no-kit" => args.kit = false,
                "--no-shadows" => args.look.shadows = false,
                "--stable-car-shadows" | "--no-stable-car-shadows" => args.look.stable_car_shadows = s == "--stable-car-shadows",
                "--virtual-shadow-maps" | "--no-virtual-shadow-maps" => args.look.virtual_shadow_maps = s == "--virtual-shadow-maps",
                "--rail-lighting" | "--no-rail-lighting" => args.look.rail_lighting = s == "--rail-lighting",
                "--rail-finish" | "--no-rail-finish" => args.look.rail_finish = s == "--rail-finish",
                "--liquid-physics" | "--no-liquid-physics" => args.look.liquid_physics = s == "--liquid-physics",
                "--water-profiles" | "--no-water-profiles" => args.look.water_profiles = s == "--water-profiles",
                "--water-life" | "--no-water-life" => args.water_life = s == "--water-life",
                "--beach-life" | "--no-beach-life" => args.beach_life = s == "--beach-life",
                "--clear-water" | "--no-clear-water" => args.look.clear_water = s == "--clear-water",
                "--natural-grass" | "--no-natural-grass" => args.look.natural_grass = s == "--natural-grass",
                "--water-waves" | "--no-water-waves" => args.look.water_waves = s == "--water-waves",
                "--wave-optics" | "--no-wave-optics" => args.look.wave_optics = s == "--wave-optics",
                "--liquid-micro" | "--no-liquid-micro" => args.look.liquid_micro = s == "--liquid-micro",
                s if crate::environment_options::water_surface(s, &mut args.look.water_features, false) => {}
                "--water-gi" => args.look.water_features |= eo_render::water::FEAT_WATER_GI,
                "--no-water-gi" => args.look.water_features &= !eo_render::water::FEAT_WATER_GI,
                "--water-bubbles" => args.look.water_features |= eo_render::water::FEAT_BUBBLES,
                "--no-water-bubbles" => args.look.water_features &= !eo_render::water::FEAT_BUBBLES,
                "--water-ppr" => args.look.water_features |= eo_render::water::FEAT_PPR,
                "--no-water-ppr" => args.look.water_features &= !eo_render::water::FEAT_PPR,
                "--aerial-ocean" => args.look.water_features |= eo_render::water::FEAT_AERIAL_OCEAN,
                "--no-aerial-ocean" => args.look.water_features &= !eo_render::water::FEAT_AERIAL_OCEAN,
                "--no-settings-apply" => {} // read by `settings_apply`
                "--time-of-day" | "--time" => args.time_of_day = val()?.parse()?,
                "--no-sky" | "--no-cc0" | "--no-farshore" => {} // shared look and terrain readers
                "--weather" => args.look.sky.weather = parse_weather_mode(&val()?)?,
                "--sky-quality" => {
                    args.look.sky.quality = match val()?.as_str() {
                        "low" => 0,
                        "high" => 2,
                        _ => 1,
                    };
                }
                "--ocean-life" | "--no-ocean-life" | "--ocean-reef" | "--no-ocean-reef"
                | "--dive-detail" | "--no-dive-detail" | "--coastal-habitat" | "--no-coastal-habitat" | "--rocky-reef" | "--no-rocky-reef"
            | "--reef-materials" | "--no-reef-materials" | "--dive-daylight" | "--no-dive-daylight" | "--no-reef-kelp" | "--no-reef-canopy-light" | "--no-reef-rocks" => {}
                "--water-optics" => args.look.water_optics = true,
                "--cove-detail" => args.cove_detail = true,
                "--cove-canopy" => { args.cove_detail = true; args.look.cove_canopy = true; }
                "--no-cove-canopy" => args.look.cove_canopy = false,
                "--cove-sediment" => { args.cove_detail = true; args.look.cove_sediment = true; }
                "--no-cove-sediment" => args.look.cove_sediment = false,
                "--cove-daylight" => { args.cove_detail = true; args.look.cove_daylight = true; }
                "--no-cove-daylight" => args.look.cove_daylight = false,
                "--cove-pile-contact" => args.cove_detail = true,
                "--no-cove-pile-contact" => {} // resolved with the bay preview settings
                "--black-point-intertidal" => { args.cove_detail = true; args.black_point_intertidal = true; }
                "--no-black-point-intertidal" => args.black_point_intertidal = false,
                "--black-point-rockweed" => { args.cove_detail = true; args.black_point_intertidal = true; args.black_point_rockweed = true; }
                "--no-black-point-rockweed" => args.black_point_rockweed = false,
                "--no-cove-detail" => args.cove_detail = false,
                "--floating-docks" => args.floating_docks = true,
                "--no-floating-docks" => args.floating_docks = false,
                "--citywide-lakes" => args.citywide_lakes = true,
                "--no-citywide-lakes" => args.citywide_lakes = false,
                "--underwater-habitats" => args.underwater_habitats = true,
                "--no-underwater-habitats" => args.underwater_habitats = false,
                "--no-water-optics" => args.look.water_optics = false,
                "--fair-cumulus" => args.look.sky.fair_cumulus = true,
                "--no-fair-cumulus" => args.look.sky.fair_cumulus = false,
                "--sky-ground-light" => args.look.sky.sky_ground_light = true,
                "--no-sky-ground-light" => args.look.sky.sky_ground_light = false,
                "--haze-medium" => args.look.sky.haze_medium = true,
                "--no-haze-medium" => args.look.sky.haze_medium = false,
                "--far-haze" | "--no-far-haze" => args.look.far_haze = s == "--far-haze",
                "--far-filter" | "--no-far-filter" => args.look.far_filter = s == "--far-filter",
                "--pane-grid" | "--no-pane-grid" => args.look.pane_grid = s == "--pane-grid",
                "--bounce-color" | "--no-bounce-color" => args.look.bounce_color = s == "--bounce-color",
                "--rt-leaf-shadows" | "--no-rt-leaf-shadows" => args.look.rt_leaf_shadows = s == "--rt-leaf-shadows",
                "--rt-wind-leaf-shadows" | "--no-rt-wind-leaf-shadows" => args.look.rt_wind_leaf_shadows = s == "--rt-wind-leaf-shadows",
                "--foliage-velocity" | "--no-foliage-velocity" => args.look.foliage_velocity = s == "--foliage-velocity",
                "--deck-sun" => args.look.sky.deck_sun = true,
                "--no-deck-sun" => args.look.sky.deck_sun = false,
                "--ground-light" => args.look.sky.ground_light = true,
                "--no-ground-light" => args.look.sky.ground_light = false,
                "--cloud-fringe" => args.look.sky.cloud_fringe = true,
                "--no-cloud-fringe" => args.look.sky.cloud_fringe = false,
                "--cloud-sculpt" => args.look.sky.cloud_sculpt = true,
                "--no-cloud-sculpt" => args.look.sky.cloud_sculpt = false,
                "--cloud-lab" => args.look.sky.cloud_lab = true,
                "--no-cloud-lab" => args.look.sky.cloud_lab = false,
                "--spectral-sky" => args.look.sky.spectral_sky = true,
                "--no-spectral-sky" => args.look.sky.spectral_sky = false,
                "--photo-tonemap" => args.look.photo_tonemap = true,
                "--no-photo-tonemap" => args.look.photo_tonemap = false,
                "--hyper-tonemap" => args.look.hyper_tonemap = true,
                "--no-hyper-tonemap" => args.look.hyper_tonemap = false,
                "--natural-grade" | "--no-natural-grade" => args.look.natural_grade = s == "--natural-grade",
                "--neutral-sun-key" | "--no-neutral-sun-key" => args.look.neutral_sun_key = s == "--neutral-sun-key",
                "--scene-tonemap" | "--no-scene-tonemap" => args.look.scene_tonemap = s == "--scene-tonemap",
                "--lawn-mix" | "--no-lawn-mix" => {}
                "--lawn-kinds" | "--no-lawn-kinds" => {}
                "--lawn-photoreal" | "--no-lawn-photoreal" => {}
                "--clump-sward" | "--no-clump-sward" => args.look.clump_sward = s == "--clump-sward",
                "--foliage-photoreal" | "--no-foliage-photoreal" => {}
                "--corridor-grass" | "--no-corridor-grass" => {}
                "--vlog-street-assets" | "--no-vlog-street-assets" => {}
                "--street-props-4k" | "--no-street-props-4k" => {}
                "--frontage-paths" | "--no-frontage-paths" => {}
                "--real-switchbacks" | "--no-real-switchbacks" => {}
                "--optics-pbr" | "--no-optics-pbr" => {}
                "--volumetric-clouds" => args.look.sky.volumetric_clouds = true,
                "--no-volumetric-clouds" => args.look.sky.volumetric_clouds = false,
                "--weather-fx" => args.look.sky.weather_fx = true,
                "--no-weather-fx" => args.look.sky.weather_fx = false,
                "--soft-shadows" | "--no-soft-shadows" => args.look.soft_shadows = s == "--soft-shadows",
                "--screen-gi" | "--no-screen-gi" => args.look.screen_gi = s == "--screen-gi",
                "--wet-surfaces" | "--no-wet-surfaces" => args.look.sky.wet_surfaces = s == "--wet-surfaces",
                "--night-photometry" | "--no-night-photometry" => args.look.sky.night_photometry = s == "--night-photometry",
                "--phys-sky" | "--no-phys-sky" => { args.look.sky.phys_sky = s == "--phys-sky"; args.look.sky.ap_lut = s == "--phys-sky"; }
                "--foliage-light" => args.look.nature |= eo_render::look::NATURE_FOLIAGE,
                "--no-foliage-light" => args.look.nature &= !eo_render::look::NATURE_FOLIAGE,
                "--water-detail" => { args.look.water_features |= eo_render::water::FEAT_WIND; args.look.water_parts_off = 0; args.floating_docks = true; }
                "--no-water-detail" => { args.look.water_features &= !eo_render::water::FEAT_WIND; args.look.water_parts_off = eo_water::switches::LEAN; args.floating_docks = false; }
                "--cine-camera" | "--no-cine-camera" => args.set_cine_camera(s == "--cine-camera"),
                "--anamorphic" | "--no-anamorphic" => args.look.anamorphic = s == "--anamorphic",
                "--cinematic-reflections" | "--no-cinematic-reflections" => args.look.cinematic_reflections = s == "--cinematic-reflections",
                "--camera-hue" => args.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_HUE,
                "--no-camera-hue" => args.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_HUE,
                "--anamorphic-lens" => args.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_ANAMORPHIC,
                "--no-anamorphic-lens" => args.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_ANAMORPHIC,
                "--adapt-glare" => args.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_ADAPT_GLARE,
                "--no-adapt-glare" => args.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_ADAPT_GLARE,
                "--shade-exposure" => args.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE,
                "--no-shade-exposure" => args.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_SHADE_EXPOSURE,
                "--daylight-shoulder" => args.look.sky.cam_bits |= eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER,
                "--no-daylight-shoulder" => args.look.sky.cam_bits &= !eo_render::cine_post::CAM_BIT_DAYLIGHT_SHOULDER,
                "--car-finish" => args.look.car_finish = 1,
                "--no-car-finish" => args.look.car_finish = 0,
                "--car-lamps" => args.look.car_lamps = 1,
                "--no-car-lamps" => args.look.car_lamps = 0,
                "--car-wet" => args.look.car_wet = 1,
                "--no-car-wet" => args.look.car_wet = 0,
                "--traffic-incidents" | "--no-traffic-incidents" => crate::agents::set_traffic_incidents(s == "--traffic-incidents"),
                "--traffic-emergencies" | "--no-traffic-emergencies" => crate::agents::set_traffic_emergencies(s == "--traffic-emergencies"),
                "--structure-weather" | "--no-structure-weather" => args.look.structure_weather = s == "--structure-weather",
                "--car-signals" | "--no-car-signals" => args.look.car_signals = s == "--car-signals",
                "--grade-retune" | "--no-grade-retune" => args.look.grade_retune = s == "--grade-retune",
                "--injury-fx" | "--no-injury-fx" => {
                    let on = s == "--injury-fx";
                    args.look.injury_fx = on;
                    crate::agents::set_injury_fx(on);
                }
                "--beaver-house" => args.beaver_house = true,
                "--no-beaver-house" => args.beaver_house = false,
                "--supermarket" | "--no-supermarket" => args.supermarket = s == "--supermarket", // (`--supermarket`) the walkable Bay Market
                "--gas-station" | "--no-gas-station" => args.gas_station = s == "--gas-station", // (`--gas-station`) the fuel station on 19th Avenue
                "--aged-signs" | "--no-aged-signs" => args.aged_signs = s == "--aged-signs", // (`--aged-signs`) coastal sign-aging shader switch
                "--site-driveways" | "--no-site-driveways" => args.site_driveways = s == "--site-driveways", // (`--site-driveways`) surveyed driveway cut switch
                "--audio-cues" | "--no-audio-cues" => args.audio_cues = s == "--audio-cues", // (`--audio-cues`) the procedural sound cues
                "--landmark-access" => args.landmark_access = true,
                "--dive-exposure" => args.look.dive_exposure = true,
                "--no-dive-exposure" => args.look.dive_exposure = false,
                "--bridge-detail" | "--no-bridge-detail"
                | "--street-pbr" | "--no-street-pbr"
                | "--street-survey" | "--no-street-survey"
                | "--streetscape" | "--no-streetscape"
                | "--streetscape-look" | "--no-streetscape-look"
                | "--smooth-curb-step" | "--no-smooth-curb-step"
                | "--camera-feel" | "--no-camera-feel" | "--camera-shake" | "--no-camera-shake"
                | "--sidewalk-blend" | "--no-sidewalk-blend"
                | "--driveway-cuts" | "--no-driveway-cuts"
                | "--real-paving" | "--no-real-paving"
                | "--crowd" | "--no-crowd"
                | "--people-gait" | "--no-people-gait"
                | "--hero-locomotion" | "--no-hero-locomotion"
                | "--npc-hero-gait" | "--no-npc-hero-gait"
                | "--far-facades" | "--no-far-facades" => {}
                "--no-vsync" => args.vsync = false,
                "--hdr" => args.hdr = true,
                "--no-hdr" => args.hdr = false,
                "--no-props" => args.props = false, // props in the UI's street
                "--no-landmark-access" => args.landmark_access = false, // the landmark decks
                "--no-audio" | "--audio-null" => {} // read by audio::AudioRuntime::start
                "--no-photo-mode" => {} // read by photo.rs (`--no-dof` is handled by quality::Switches + photo.rs)
                // World creation reads these launch-only switches from the same argument list.
                "--virtual-geometry" | "--no-virtual-geometry" | "--shared-geometry" | "--no-shared-geometry"
                | "--nanite-pages" | "--no-nanite-pages" | "--nanite-lod" | "--no-nanite-lod"
                | "--nanite-foliage" | "--no-nanite-foliage"
                | "--grove-trees" | "--no-grove-trees"
                | "--nanite-groves" | "--no-nanite-groves"
                | "--grove-transmission" | "--no-grove-transmission"
                | "--grove-ovate" | "--no-grove-ovate" | "--grove-voxels" | "--no-grove-voxels"
                | "--nanite-city" | "--no-nanite-city" => {}
                "--signals" | "--no-signals" => args.set_signals(s == "--signals"),
                s if args.props2.parse_flag(s) => {}
                s if eo_render::transport::is_switch(s) => {}
                // read by main's `groundscale_flags`.
                "--ground-scale" | "--height-scale" | "--people-scale" | "--vehicle-scale" => {
                    val()?;
                }
                "--low-camera" | "--default-camera" => {}
                "--no-real-stature" => {} // read by eo-data (stature.rs)
                s if crate::site_options::SWITCHES.contains(&s) => {}
                "--market-corridor-look" | "--no-market-corridor-look" => {}
                s if crate::agents::launch::VISUAL.contains(&s) => {}
                "--people-capsules" | "--no-people-capsules" => {}
                "--yard-detail" | "--no-yard-detail" | "--tree-crowns" | "--no-tree-crowns" | "--species-lod" | "--no-species-lod" => {} // main's `roofs_flags`
                "--lot-surface" | "--no-lot-surface" | "--lot-oil" | "--no-lot-oil" | "--lot-cars" | "--no-lot-cars" | "--garage-structures" | "--no-garage-structures" | "--garage-excavation" | "--no-garage-excavation" | "--garage-lights" | "--no-garage-lights" | "--garage-deck-fill" | "--no-garage-deck-fill" | "--garage-enclosure" | "--no-garage-enclosure" | "--garage-cinematic" | "--no-garage-cinematic" | "--garage-grime" | "--no-garage-grime" | "--ref-lookdev" | "--no-ref-lookdev" | "--garage-deck-finish" | "--no-garage-deck-finish" | "--garage-floor" | "--no-garage-floor" | "--garage-floor-decals" | "--no-garage-floor-decals" | "--garage-patina" | "--no-garage-patina" | "--garage-arrows" | "--no-garage-arrows" | "--garage-pillars" | "--no-garage-pillars" | "--garage-bays" | "--no-garage-bays" | "--garage-recorded-levels" | "--no-garage-recorded-levels" | "--garage-cores" | "--no-garage-cores" | "--garage-ceiling" | "--no-garage-ceiling" | "--kerb-stalls" | "--no-kerb-stalls" => {} // main: the car parks and garages
                s if crate::SUBWAY_SWITCHES.contains(&s) => {} // main: underground stations (opt-in, `subway_flags`)
                // the map's marks over its cartography (map_pois.rs), and only its places built by hand
                "--map-pois" | "--no-map-pois" | "--map-places" | "--no-map-places" | "--map-rail-lines" | "--no-map-rail-lines" | "--map-station-icons" | "--no-map-station-icons" | "--map-layers" | "--no-map-layers" | "--map-hide-lines" | "--no-map-hide-lines" | "--map-declutter" | "--no-map-declutter" | "--map-walk-time" | "--no-map-walk-time" | "--map-palette" | "--no-map-palette" | "--map-palette-harbor" | "--map-palette-signal" | "--map-palette-glass" => {}
                s if crate::environment_options::local(s) => {}
                s if eo_render::cc0::SET_A_FLAGS.contains(&s) => {} // the CC0 set A uses (models.rs, eo-landmarks rocks::scan)
                "--no-external" => {} // main's `external_flag`
                s if s == eo_data::tables::NO_LIVE_DATA_SWITCH => {} // eo-data tables.rs: every data table from the binary's built-in copy
                eo_landmarks::palace::SWITCH | eo_landmarks::palace::CACHE_SWITCH | eo_landmarks::palace::CINEMATIC | eo_landmarks::palace::NO_CINEMATIC
                | eo_landmarks::palace::GARDEN | eo_landmarks::palace::NO_GARDEN
                | eo_landmarks::palace::EVENT_HALL | eo_landmarks::palace::NO_EVENT_HALL | eo_landmarks::palace::NO_APPROACH
                | eo_landmarks::palace::VERGE | eo_landmarks::palace::NO_VERGE => {} // read by eo-landmarks
                eo_render::landmarks::PALACE_LAWN_LAYERS | eo_render::landmarks::NO_PALACE_LAWN_LAYERS => {} // read by eo-render
                eo_render::landmarks::PALACE_TURF_COVER | eo_render::landmarks::NO_PALACE_TURF_COVER => {} // read by eo-render
                eo_render::cine_post::SURFACES | eo_render::cine_post::NO_SURFACES => {} // read by eo-render
                "--no-dolores-park" | "--no-dolores-landmarks" | "--no-dolores-foliage" | "--no-lawn-blades" | "--no-dolores-life" | "--dolores-optics" | "--no-dolores-optics" => {} // Mission Dolores Park 1:1
                "--no-embarcadero-detail" => {} // The Embarcadero corridor 1:1 detail
                "--transit-stops" | "--no-transit-stops" | "--transit-stop-furniture" | "--no-transit-stop-furniture"
                | "--ferry-architecture" | "--no-ferry-architecture" | "--ferry-interior" | "--no-ferry-interior"
                | "--corridor-plaza-arch" | "--no-corridor-plaza-arch" | "--shop-depth" | "--no-shop-depth" => {}
                "--market-street-detail" | "--no-market-street-detail" | "--no-market-street-detail-cache" => {} // Market Street 1:1 corridor
                "--stockton-tunnel" | "--no-stockton-tunnel" => {} // Stockton Tunnel South Portal 1:1 corridor
                "--fillmore-geary-detail" | "--no-fillmore-geary-detail" | "--no-fillmore-geary-detail-cache" => {} // Fillmore St Bridge & Geary Blvd Underpass 1:1
                "--underpass-bridge-fix" | "--no-underpass-bridge-fix" => {} // grade-separated bridge/underpass geometry fix
                "--no-russian-hill-detail" | "--no-russian-hill-detail-cache" => {} // Russian Hill steep streetscape detail
                "--no-filbert-steps" | "--no-filbert-steps-cache" => {} // Filbert Street Steps 1:1
                "--corridor-life" | "--no-corridor-life" => {} // 4-corridor SF street life
                s if s == eo_landmarks::vegetation::DOLORES_PALM_RECORDS_SWITCH => {} // the Dolores palm rows as their records give them
                s if args.transit.parse(s, &mut val)? => {}
                s if crate::models::street_detail_switch(s) => {}
                "--lounge" | "--no-lounge" => args.lounge_motions = s == "--lounge",
                "--no-chinatown" => {} // eo-kit and the props setup read this once at startup
                "--rt-interior-emitters" | "--no-rt-interior-emitters" => {}
                flag if crate::kit_look_switch(flag) => {} // `--stucco-variety`, `--wall-palette-v2`
                flag if crate::street_geometry_switch(flag) => {} // `--no-road-seams`, `--no-street-ground`, `--one-ground`, ...
                s if eo_render::street_render::accepts(s) => {} // read by eo-render (street_render.rs)
                s if eo_render::virtual_texture::visible::accepts(s) => {} // read by eo-render (virtual_texture/visible.rs)
                s if eo_render::virtual_texture::resolved::accepts(s) => {} // read by eo-render (virtual_texture/resolved.rs)
                s if eo_render::lawn_blades::depth_first::accepts(s) => {} // read by eo-render (lawn_blades/depth_first.rs)
                s if eo_render::rest_order::accepts(s) => {} // read by eo-render (rest_order.rs)
                s if eo_render::city_solid::accepts(s) => {} // read by eo-render (city_solid.rs)
                s if eo_render::city_bins::accepts(s) => {} // read by eo-render (city_bins.rs)
                s if eo_render::city_counts::accepts(s) => {} // read by eo-render (city_counts.rs)
                s if crate::site_options::art_switch(s) => {}
                s if crate::flags::renderer_override(s, &mut args.look) => {}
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
            s if eo_landmarks::vegetation::PLANT_DETAIL_SWITCHES.contains(&s) => {} // read by PlantDetail
                s if eo_render::lamp_maps_rest::accepts(s) => {} // read by eo-render (lamp_maps_rest.rs)
                s if eo_render::rt_scene::room::accepts(s) => {} // read by eo-render (rt_scene/room.rs)
                s if eo_render::rt_leaf::every_tree::accepts(s) => {} // read by eo-render (rt_leaf/every_tree.rs)
                s if eo_render::mirrored_windows::SWITCHES.contains(&s) => {}
                s if eo_render::surface_optics::SWITCHES.contains(&s) => {}
                s if eo_render::pane_mirror::accepts(s) => {} // read by eo-render (pane_mirror.rs)
                s if eo_render::lumen_haze::accepts(s) => {} // read by eo-render (lumen_haze.rs)
                s if eo_render::sealed_rooms::accepts(s) => {} // read by eo-render (sealed_rooms.rs)
                s if eo_render::quiet_probe_faces::accepts(s) => {} // read by eo-render (quiet_probe_faces.rs)
                s if eo_render::bounce_by_ray::ROOM_SWITCHES.contains(&s) || eo_render::agx::SWITCHES.contains(&s) || eo_render::temporal_stability::accepts(s) || eo_render::sun_rule::accepts(s) => {} // read by eo-render (sun_rule.rs)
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
                "--one-lawn" | "--no-one-lawn" | "--light-field" | "--no-light-field"
                | "--dynamic-lighting" | "--no-dynamic-lighting" => {}
                "--rt-contact" | "--no-rt-contact" => args.look.rt_contact = s == "--rt-contact",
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
                s if crate::SURFACE_OVERRIDES.contains(&s) => {}
                s if eo_render::people_strands::accepts(s) => {} // read by eo-render (people_strands.rs)
                s if eo_render::pipeline_threads::loop_switch(s) => {}
                s if eo_render::pipeline_threads::ray_structure_switch(s) => {}
                s if eo_render::settled_uniforms::accepts(s) => {}
                s if eo_render::frame_order::accepts(s) => {}
                "--indirect-validation" | "--no-indirect-validation" => args.indirect_validation = s == "--indirect-validation",
                s if eo_render::pipeline_threads::archive_switch(s) => {}
                s if eo_render::pipeline_threads::command_buffer_switch(s) => {}
                s if eo_render::icb_draws::SWITCHES.contains(&s) || eo_render::icb_draws::RAY_SWITCHES.contains(&s) || eo_render::icb_draws::COLOUR_SWITCHES.contains(&s) => {} // read by eo-render (icb_draws.rs)
                "--cc0-4k" | "--no-cc0-4k" | "--rough-mips" | "--no-rough-mips" => {} // main's `cc0_res_flags`
                s if eo_render::pbr_pipeline::SWITCHES.contains(&s) => {} // read by its crate (Priorities 2-8)
                s if s == eo_render::pbr_pipeline::TEXTURE_POOL_MB_SWITCH => { val()?; }
                "--cc0-res" => {
                    val()?;
                }
                s if crate::flags::lumen::recognizes(s) => {}
                s if crate::flags::parse_switch(s).is_some() => {}
                s if eo_data::drive_next::is_flag(s) => {} // the DRIVE switches, read where used
                other => anyhow::bail!("unknown argument {other} with --ui (see native/eo-app/src/ui.rs)"),
            }
        }
        tier.apply(&mut args);
        crate::apply_cove_look(&mut args, raw);
        crate::apply_natural_grass(&mut args, raw);
        let apply = Self::settings_apply(&mode, raw);
        if let Some(s) = stored {
            apply_feature_overrides(s, raw, &mut args, false);
        }
        if matches!(mode, Mode::Window) {
            match stored {
                Some(s) => crate::display::apply_settings(&mut args, raw, &s.player),
                None => crate::display::apply_settings(&mut args, raw, &Default::default()),
            }
        }
        crate::play::apply_reef_layers(&mut args, |on, off, current| {
            crate::play::group_flag_default(raw, on, off, "--underwater-habitats", "--no-underwater-habitats", current)
        });
        crate::quality::apply_dynamic_lighting(raw, &mut args);
        crate::quality::apply_light_field(raw, &mut args);
        crate::flags::resolve_cli(raw, &mut args.look);
        crate::agents::launch::apply(&mut args, raw, false, crate::last_switch_in(raw, "people-capsules").unwrap_or(false));
        crate::bus_livery_needs(&mut args);
        args.lighting_launch = crate::flags::lumen::Launch::resolve(raw, &mut args.look);
        Ok(Flags { mode, args, raw: raw.to_vec(), apply })
    }
}

/// `Flags::parse_with`'s arguments without stored settings, for the switch registry's census
/// (switches.rs): the `--ui` window's parser.
#[cfg(test)]
pub(crate) fn parse_args(raw: &[String]) -> Result<Args> {
    Flags::parse_with(raw, None).map(|f| f.args)
}

/// What a running renderer takes of `wanted` (the settings' look, expanded as
/// at start), given the look it started with (`start`). At once: the sun's
/// shadows (on and off, the map size, the slope bias), the sky's stages and
/// quality, SSR, contact shadows, the cascade blend, lamp and headlight
/// shadows (their atlas follows the options each frame), the lit fog (its
/// volume too), the smooth clock and the photo finish (its pass is made the
/// first time). What is placed or cooked at start keeps its start value
/// until a restart: the weathering's decals (`grime`), the street life's
/// placement, the shop windows' placement (and, outside the look, the facade
/// clutter, the stand-ins and the roads). The far shadows, the ambient
/// volume and the probe grid are attached once, at start, at its level:
/// they go off at once, and come back only at that level (the ground bounce
/// with the volume). (Stage P1) A lighting feature that was off at start has
/// its shader code compiled out of the pipelines (eo-render
/// `look::ShaderFeatures`): the cascade blend, lamp and headlight shadows,
/// lit fog and the smooth clock come on only after a restart; started on, they
/// go off and on again at once.
pub(crate) fn live_look(start: &eo_render::look::LookOptions, wanted: &eo_render::look::LookOptions) -> eo_render::look::LookOptions {
    let mut l = *wanted;
    l.grime = start.grime;
    l.water_profiles = start.water_profiles;
    l.clear_water = start.clear_water;
    l.natural_grass = start.natural_grass;
    l.water_waves = start.water_waves;
    l.wave_optics = start.wave_optics;
    l.anamorphic = start.anamorphic;
    l.cinematic_reflections = start.cinematic_reflections;
    l.street_life = start.street_life;
    l.sky.shop_light = start.sky.shop_light;
    let attached = |s: u8, w: u8| if w == 0 { 0 } else { s };
    l.lighting.far_shadows = attached(start.lighting.far_shadows, wanted.lighting.far_shadows);
    l.lighting.ambient_volume = attached(start.lighting.ambient_volume, wanted.lighting.ambient_volume);
    l.lighting.probe_grid = attached(start.lighting.probe_grid, wanted.lighting.probe_grid);
    l.lighting.ground_bounce = start.lighting.ground_bounce && l.lighting.ambient_volume > 0;
    // (stage P1) a feature off at start has its shader code compiled out: it comes on after a restart.
    let aaa_buildings = start.aaa_buildings & wanted.aaa_buildings;
    let aaa_aerial = start.sky.aaa_aerial && wanted.sky.aaa_aerial;
    let unified_reflect = start.unified_reflect && wanted.unified_reflect;
    let window_sunlight = start.window_sunlight && wanted.window_sunlight;
    let street_pbr = start.street_pbr && wanted.street_pbr;
    let tsr = start.sky.tsr && wanted.sky.tsr;
    let cmaa2 = wanted.sky.cmaa2;
    let metalfx_compiled = start.sky.metalfx || (start.sky.tsr && start.sky.taa) || start.sky.taa_polish;
    let metalfx = metalfx_compiled && wanted.sky.metalfx;
    let aniso_16x = start.aniso_16x;
    let procedural_aa = start.procedural_aa && wanted.procedural_aa;
    let z_stabilize = start.z_stabilize && wanted.z_stabilize;
    let taa_polish = (start.sky.taa_polish || start.sky.metalfx) && wanted.sky.taa_polish;
    let rcas = start.sky.rcas && wanted.sky.rcas;
    let auto_exposure_v2 = start.sky.auto_exposure_v2 && wanted.sky.auto_exposure_v2;
    let dof = start.sky.dof && wanted.sky.dof;
    let motion_blur = start.sky.motion_blur && wanted.sky.motion_blur;
    let bloom_karis = start.sky.bloom_karis && wanted.sky.bloom_karis;
    let motion_vectors = (start.sky.motion_vectors || start.sky.metalfx) && wanted.sky.motion_vectors;
    let photo_tonemap = start.photo_tonemap && wanted.photo_tonemap;
    let hyper_tonemap = start.hyper_tonemap && wanted.hyper_tonemap;
    let drs_compiled = (start.sky.drs_target_fps > 0.0 || (start.sky.tsr && start.sky.taa) || start.sky.metalfx) && (start.sky.taa || start.sky.metalfx);
    let drs_target_fps = if drs_compiled { wanted.sky.drs_target_fps } else { 0.0 };
    let drs_min_scale = wanted.sky.drs_min_scale.clamp(0.5, 1.0);
    let ssaa_compiled = start.sky.render_scale > 1.001 || start.sky.taa_polish || (start.sky.tsr && start.sky.taa) || start.sky.cmaa2 || start.sky.metalfx;
    let taau_compiled = start.sky.render_scale < 0.999 || start.sky.taa_polish || (start.sky.tsr && start.sky.taa) || start.sky.drs_target_fps > 0.0 || start.sky.cmaa2 || start.sky.metalfx;
    let render_scale = if wanted.sky.render_scale > 1.001 {
        if ssaa_compiled { wanted.sky.render_scale.clamp(1.0, 2.0) } else { 1.0 }
    } else if wanted.sky.render_scale < 0.999 {
        if taau_compiled { wanted.sky.render_scale.clamp(0.5, 1.0) } else { 1.0 }
    } else {
        1.0
    };
    let mut out = eo_render::look::shader_features().limit(&l);
    // `aaa_buildings`, `street_pbr`, and Pillar 5 opt-in features are compile-time gated
    // (omitted from `ShaderFeatures::ALL` like `nature`), so gate them directly against
    // `start` (what the process compiled in at startup).
    out.aaa_buildings = aaa_buildings;
    out.sky.aaa_aerial = aaa_aerial;
    out.unified_reflect = unified_reflect;
    out.window_sunlight = window_sunlight;
    out.street_pbr = street_pbr;
    out.trace_authored = start.trace_authored;
    out.sky.tsr = tsr;
    out.sky.cmaa2 = cmaa2;
    out.sky.metalfx = metalfx;
    out.aniso_16x = aniso_16x;
    out.procedural_aa = procedural_aa;
    out.z_stabilize = z_stabilize;
    out.sky.taa_polish = taa_polish;
    out.sky.rcas = rcas;
    out.sky.auto_exposure_v2 = auto_exposure_v2;
    out.sky.dof = dof;
    out.sky.motion_blur = motion_blur;
    out.sky.bloom_karis = bloom_karis;
    out.sky.motion_vectors = motion_vectors;
    out.photo_tonemap = photo_tonemap;
    out.hyper_tonemap = hyper_tonemap;
    out.natural_grade = hyper_tonemap && start.natural_grade;
    out.scene_tonemap = hyper_tonemap && start.scene_tonemap;
    out.sky.drs_target_fps = drs_target_fps;
    out.sky.drs_min_scale = drs_min_scale;
    out.sky.render_scale = render_scale;
    out.lake_gusts = start.lake_gusts;
    out
}

fn live_look_on_device(
    start: &eo_render::look::LookOptions,
    wanted: &eo_render::look::LookOptions,
    device: wgpu::Features,
) -> eo_render::look::LookOptions {
    let mut look = live_look(start, wanted);
    if !device.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        // The software vehicle pass reads the GI request even without a
        // compiled ray shader. The other requests explain fallback in the
        // inspector. Keep launch opt-outs and subsequent user opt-outs.
        look.lighting.rt_gi = start.lighting.rt_gi && wanted.lighting.rt_gi;
        look.lighting.rt_reflect = start.lighting.rt_reflect && wanted.lighting.rt_reflect;
        look.lighting.pt_reference = start.lighting.pt_reference && wanted.lighting.pt_reference;
        look.glass_rt = start.glass_rt && wanted.glass_rt;
        look.rt_shadows = start.rt_shadows && wanted.rt_shadows;
        look.restir_di = start.restir_di && wanted.restir_di;
    }
    look
}

/// The app's defaults (`parse_args` in main.rs with no flags).
fn default_args() -> Args {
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
        width: W,
        height: H,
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
        vehicle_occupants: false,
        bicycle: false,
        vehicle_entry: false,
        people_motions: true,
        sf_patrol_sedan: false,
        fleet_v4: false, // `--fleet-v4`
        studio_cars: false,
        fleet_v5: false,
        sf_city_bus: false,
        walk_in_vehicles: false,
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
        play_globals: None,
        geometry: Default::default(),
        npc: crate::quality::NpcLifeOptions::OFF,
        pigeons: false,
        crows: false,
        animal_sounds: true,
        metahuman_actor: None,
        metahuman_fit: None,
        metahuman_crowd: None,
        supermarket: false,
        gas_station: false, // `--gas-station`
        aged_signs: true, // `--aged-signs` / `--no-aged-signs`
        site_driveways: true, // `--site-driveways` / `--no-site-driveways`
        audio_cues: false, // `--audio-cues`
        light: Default::default(), // the critic-gated lighting switches (quality::Switches, `apply_feature_overrides`)
    }
}

pub fn run(flags: Result<Flags>, process_start: Instant) -> Result<()> {
    let flags = flags?;
    eo_agents::motion::set_enabled(flags.args.people_motions);
    flags.args.lighting_launch.apply_auxiliary(&flags.raw, &flags.args.look);
    crate::configure_tree_volume(&flags.args);
    crate::props::ground_plants::apply(&flags.args); // the ground plants' parts, before anything is built
    eo_render::optics_pbr::set_from_args(&flags.raw);
    eo_render::pbr_pipeline::set_from_args(&flags.raw);
    eo_props::vlog_street_props::set_from_args(&flags.raw);
    eo_assets::street_props_4k::set_from_args(&flags.raw);
    eo_render::front_yard::set_frontage_paths_from_args(&flags.raw);
    eo_street::options::set_real_switchbacks_from_args(&flags.raw);
    match flags.mode.clone() {
        Mode::Window => window::run(&flags, process_start),
        Mode::Capture(list) => capture(&flags.args, &list, process_start),
        Mode::Bench => bench(&flags.args, process_start),
    }
}

fn out_dir(args: &Args) -> PathBuf {
    args.out_dir.clone().unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../bench-out"))
}

/// Direction of the Folsom Street segment nearest the spawn, oriented east
/// (the bench's `street_walk` heading).
fn folsom_heading(world: &World) -> Vec3 {
    let s = glam::Vec2::from(crate::bench::spawn());
    let mut best = (f32::MAX, glam::Vec2::new(1.0, -1.0));
    for r in world.city.roads.iter().filter(|r| r.name == "Folsom Street") {
        for w in r.points.windows(2) {
            let (a, b) = (glam::Vec2::from(w[0]), glam::Vec2::from(w[1]));
            let ab = b - a;
            let t = ((s - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let d = (a + ab * t).distance(s);
            if d < best.0 {
                best = (d, ab);
            }
        }
    }
    let mut dir = best.1.normalize_or(glam::Vec2::new(1.0, -1.0).normalize());
    if dir.x < 0.0 {
        dir = -dir;
    }
    Vec3::new(dir.x, 0.0, dir.y)
}

fn yaw_of(dir: Vec3) -> f32 {
    dir.x.atan2(-dir.z)
}

/// How fast a tread has to slide over the road, m/s, before the dial says so.
const SLIP_MPS: f64 = 1.5;

fn slip_warning(w: &eo_player::vehicle::WheelTelemetry, context_hud: bool) -> bool {
    w.on_ground && (w.slip_mps.abs() > SLIP_MPS || (context_hud && w.lateral_slide_mps.abs() > SLIP_MPS))
}

/// A pedal for the dial, 0 to 1 (reverse's throttle counts too), in steps of less than a pixel
/// of its arc.
fn pedal(v: f64) -> f32 {
    (v.abs().min(1.0) * 40.0).round() as f32 / 40.0
}

/// (`--car-hud`) The driven car for its own HUD set (`HudState::drive`); `None` off the switch
/// or on foot, and then the HUD is as before. `drawn` is the body the car is drawn as when that
/// is not its own (`Visual::override_body`); `dusk`: the light or the weather has the cars'
/// automatic head lamps on; `away`: the driver is getting in or out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_hud(
    on: bool,
    context_hud: bool,
    player: &eo_player::Player,
    cw: &eo_player::world::CollisionWorld,
    lib: Option<&eo_agents::library::Library>,
    drawn: Option<&str>,
    dusk: bool,
    away: bool,
) -> Option<eo_ui::DriveHud> {
    let eo_player::Mode::Driving(i) = player.mode else { return None };
    let v = player.vehicles.get(i).filter(|_| on)?;
    let body = drawn.unwrap_or(v.spec.config.model.body());
    let t = v.telemetry(cw);
    let rig = lib.and_then(|lib| eo_agents::vehicle_rig::of(lib, body));
    let dial = |name: &str| rig.as_ref().is_some_and(|rig| rig.points.dials.contains_key(name));
    let (dials, rev_dial) = (dial("speed"), dial("rpm"));
    mark_from_settings();
    // the gauges run on while the car is driven
    fluids(i, body, v.forward_speed(cw) as f32, t.engine_rpm as f32);
    let lamps = eo_player::car_lights::on().then(|| {
        use eo_player::car_lights::{Head, Turn, lit, of};
        use eo_ui::lamp;
        let l = of(i);
        let turn = match l.turn {
            _ if l.hazards => lamp::LEFT | lamp::RIGHT,
            Turn::Left => lamp::LEFT,
            Turn::Right => lamp::RIGHT,
            Turn::None => 0,
        };
        // the head lamps as the switch, or in "auto" the dusk, has them
        let head = match l.head {
            Head::High => lamp::HIGH,
            Head::Low => lamp::LOW,
            Head::Side => lamp::SIDE,
            Head::Auto if dusk => lamp::LOW,
            _ => 0,
        };
        let flash = if l.flashing() && lit(i) { lamp::FLASH } else { 0 };
        turn | head | flash
    });
    Some(eo_ui::DriveHud {
        // bit 32: the engine lamp (`--crash-drive`, car_hud.rs)
        lamps: lamps.unwrap_or(0) | if engine_fault(v) { 32 } else { 0 },
        // (the walker's yaw stays as it was at the door: the car's own nose)
        heading: (std::f64::consts::PI - v.yaw(cw)) as f32,
        away,
        dials,
        gear: t.gear,
        reverse: t.reverse,
        // in steps of less than a pixel of the ring, so a steady engine redraws nothing
        rpm: ((t.engine_rpm / 10.0).round() * 10.0) as f32,
        throttle: pedal(v.controls.throttle),
        brake: pedal(v.controls.brake),
        handbrake: v.controls.handbrake,
        slip: t.wheels.iter().any(|w| slip_warning(w, context_hud)),
        redline_rpm: eo_agents::cockpit::redline_rpm(body),
        dial_full_rpm: if rev_dial { eo_agents::cockpit::RPM_FULL } else { 0.0 },
    })
}

/// The rows `car/screen.open` and `.seconds`, read when the settings changed since `seen`.
fn screen_row(seen: &mut u64) -> Option<(f64, f64)> {
    let revision = eo_assets::material_live::scoped_revision();
    if std::mem::replace(seen, revision) == revision {
        return None;
    }
    let mut store = crate::scoped_settings::store().ok()?;
    store.set_drawn("car/screen");
    let here = eo_data::scoped::Here { ..crate::scoped_settings::in_city(&store) };
    let read = |name: &str, own: f64| store.resolve_number(&format!("car/screen.{name}"), &here, own).ok();
    Some((read("open", -1.0)?.round(), read("seconds", TOOL_SCREEN_S)?))
}

fn screen_of(n: f64) -> Option<Option<eo_ui::PauseTab>> {
    match n as i64 {
        0 => Some(None),
        1 => Some(Some(eo_ui::PauseTab::Map)),
        2 => Some(Some(eo_ui::PauseTab::Settings)),
        _ => None,
    }
}

/// How long a screen a tool opened stays when the request gives no time of its own.
const TOOL_SCREEN_S: f64 = 60.0;

/// What the play window is showing, by the name `earth_status` reports.
pub(crate) fn shown_screen(paused: bool, photo: bool, kiosk: bool, tab: Option<eo_ui::PauseTab>) -> &'static str {
    match (kiosk, photo, paused, tab) {
        (true, ..) => "kiosk",
        (_, true, ..) => "photo",
        (_, _, false, _) => "play",
        (.., Some(eo_ui::PauseTab::Map)) => "map",
        (.., Some(eo_ui::PauseTab::Settings)) => "settings",
        _ => "pause",
    }
}

/// What the play window does about its screen this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScreenDo {
    Open(eo_ui::PauseTab),
    /// Close whatever is shown (menu, photo mode, kiosk) and play on.
    Close,
}

/// Who opened the screen now shown, and when a tool's closes by itself.
struct Menus {
    value: f64,
    /// When the tool's screen closes; `None`: nothing open that a tool opened.
    until: Option<f64>,
}

impl Menus {
    /// `shown` as the frame starts ([`shown_screen`]), `row` when the settings changed,
    /// `close` when a tool asked for play again. A screen the player opened is never closed
    /// but on request.
    fn step(&mut self, now: f64, shown: &str, row: Option<(f64, f64)>, close: bool) -> Option<ScreenDo> {
        if shown == "play" {
            self.until = None;
        }
        let mut close = close;
        if let Some((value, seconds)) = row
            && std::mem::replace(&mut self.value, value) != value
        {
            match screen_of(value) {
                Some(None) => close = true,
                Some(Some(tab)) if shown == "play" => {
                    self.until = Some(now + seconds.clamp(1.0, 3600.0));
                    return Some(ScreenDo::Open(tab));
                }
                _ => {}
            }
        }
        if close || self.until.is_some_and(|at| now >= at) {
            self.until = None;
            return (shown != "play").then_some(ScreenDo::Close);
        }
        None
    }

    fn opened_by(&self, shown: &str) -> Option<&'static str> {
        (shown != "play").then_some(if self.until.is_some() { "tool" } else { "player" })
    }
}

/// A close asked for by a tool ([`ask_close`]), and the screen as last seen.
static CLOSE_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SCREEN_NOW: std::sync::Mutex<(&str, Option<&str>)> = std::sync::Mutex::new(("play", None));

/// A tool's request to close whatever screen is open, taken on the next frame even when the row
/// already read 0 (the live tool calls it when it accepts [`closes_a_screen`]).
pub(crate) fn ask_close() {
    CLOSE_ASKED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The screen shown and who opened it ("tool", "player", none in play), for `earth_status`.
pub(crate) fn screen_report() -> (&'static str, Option<&'static str>) {
    *SCREEN_NOW.lock().unwrap_or_else(|e| e.into_inner())
}

/// Once a frame from the play window, paused or not: `shown` is [`shown_screen`].
pub(crate) fn screen_step(shown: &'static str) -> Option<ScreenDo> {
    static MENUS: std::sync::Mutex<(u64, Menus)> = std::sync::Mutex::new((u64::MAX, Menus { value: -1.0, until: None }));
    static FROM: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let now = FROM.get_or_init(Instant::now).elapsed().as_secs_f64();
    let mut m = MENUS.lock().unwrap_or_else(|e| e.into_inner());
    let row = screen_row(&mut m.0);
    let close = CLOSE_ASKED.swap(false, std::sync::atomic::Ordering::Relaxed);
    let act = m.1.step(now, shown, row, close);
    let next = match act {
        Some(ScreenDo::Open(eo_ui::PauseTab::Map)) => "map",
        Some(ScreenDo::Open(_)) => "settings",
        Some(ScreenDo::Close) => "play",
        None => shown,
    };
    *SCREEN_NOW.lock().unwrap_or_else(|e| e.into_inner()) = (next, m.1.opened_by(next));
    act
}

/// Whether an edit only asks to close the screen (`car/screen.open` 0 at one scope): the one
/// edit a paused or frozen game must still take.
pub(crate) fn closes_a_screen(changes: &std::collections::BTreeMap<String, serde_json::Value>) -> bool {
    let mut edits = changes.iter();
    let (Some((scope, values)), None) = (edits.next(), edits.next()) else { return false };
    scope.starts_with("at.")
        && values.as_object().is_some_and(|o| o.len() == 1 && o.get("car/screen.open").and_then(serde_json::Value::as_f64) == Some(0.0))
}

/// The live rows `car/nav` (city metres): a place to drive to, for tools that cannot click the
/// map. Unset rows do nothing; a changed pair marks it.
fn mark_from_settings() {
    static LAST: std::sync::Mutex<(u64, Option<[f32; 2]>)> = std::sync::Mutex::new((u64::MAX, None));
    let revision = eo_assets::material_live::scoped_revision();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.0 == revision {
        return;
    }
    last.0 = revision;
    let Ok(mut store) = crate::scoped_settings::store() else { return };
    store.set_drawn("car/nav");
    let here = eo_data::scoped::Here { ..crate::scoped_settings::in_city(&store) };
    let read = |name: &str| store.resolve_number(&format!("car/nav.{name}"), &here, 1e9).ok().filter(|v| v.abs() < 1e8);
    let now = read("dest_x").zip(read("dest_z")).map(|(x, z)| [x as f32, z as f32]);
    if now != last.1 {
        last.1 = now;
        eo_ui::car_mark_request(now);
    }
}

/// What stands open on the car `i` (`--car-openings`), one bit each: FL, FR, RL, RR, the boot,
/// the bonnet; a van's sliding and rear doors count as its right rear and boot.
fn open_bits(i: usize) -> u8 {
    let store = eo_agents::occupants::openings::live();
    let Some(car) = store.cars.get(&i) else { return 0 };
    car.parts.iter().filter(|(_, s)| s.t > 0.02 || s.lying.is_some()).fold(0, |bits, (p, _)| bits | open_bit(&p.opening.id))
}

fn open_bit(id: &str) -> u8 {
    match id {
        "FL" | "F1" => 1,
        "FR" | "F2" => 2,
        "RL" | "R1" => 4,
        "RR" | "R2" | "Slide" => 8,
        "Trunk" | "RearL" | "RearR" => 16,
        "Bonnet" => 32,
        _ => 0,
    }
}

/// Whether the car's engine lamp is on: a crash has taken enough of its power.
fn engine_fault(v: &eo_player::vehicle::Vehicle) -> bool {
    v.crash().is_some_and(|c| eo_player::steam::engine_fault(c.power))
}

/// The fuel and temperature gauges of the car `i`, moved on to now.
fn fluids(i: usize, body: &str, speed: f32, rpm: f32) -> [f32; 2] {
    static FROM: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    eo_agents::cockpit::fluids_of(i, body, speed, rpm, FROM.get_or_init(Instant::now).elapsed().as_secs_f64())
}

/// (`--car-hud`) The driven car's centre screen for this frame (`eo_ui::nav`), for the
/// renderer's spare agent slots; blank rows (the screen as before) off the switch, on foot or
/// without a map. `hour` is the city's clock.
pub(crate) fn car_screen_rows(
    on: bool,
    ui: Option<&eo_ui::Ui>,
    player: &eo_player::Player,
    cw: &eo_player::world::CollisionWorld,
    lib: Option<&eo_agents::library::Library>,
    drawn: Option<&str>,
    hour: f32,
) -> Vec<[f32; 4]> {
    let rows = || {
        let eo_player::Mode::Driving(i) = player.mode else { return None };
        let v = player.vehicles.get(i).filter(|_| on)?;
        let body = drawn.unwrap_or(v.spec.config.model.body());
        let (at, _) = v.pose(cw);
        let rig = lib.and_then(|lib| eo_agents::vehicle_rig::of(lib, body));
        let half = rig.as_ref().and_then(|rig| rig.points.screen).map_or([1.0, 0.46], |s| s.1);
        let heading = (std::f64::consts::PI - v.yaw(cw)) as f32;
        let mut rows = ui?.car_screen_rows([at.x as f32, at.z as f32], heading, hour, half[1] / half[0].max(1e-3));
        if rows.is_empty() {
            return None;
        }
        // the needles' readings and pivots (nav.rs rows 9 to 11)
        let shares = fluids(i, body, v.forward_speed(cw) as f32, v.telemetry(cw).engine_rpm as f32);
        let hand = if v.controls.handbrake { 1.0 } else { 0.0 };
        rows[9] = [shares[0], shares[1], hand, f32::from(open_bits(i)) + if engine_fault(v) { 64.0 } else { 0.0 }];
        for (row, dial) in [(10, "fuel"), (11, "temp")] {
            if let Some(p) = rig.as_ref().and_then(|rig| rig.points.dials.get(dial)) {
                rows[row] = [p.x, p.y, p.z, 1.0];
            }
        }
        Some(rows)
    };
    rows().filter(|r| !r.is_empty()).unwrap_or_else(|| vec![[0.0; 4]; eo_ui::nav::ROWS])
}

/// The HUD the captures and the bench show: on foot at the spawn, pistol
/// drawn, a cash change and the objective on screen (both are transient in
/// the JS: shown when they change).
fn demo_hud(player: [f32; 2], heading: f32) -> HudState {
    HudState {
        player,
        heading,
        health: 1.0,
        armour: 0.0,
        cash: 1250,
        wanted: 0,
        hour: 9.0,
        mode: HudMode::OnFoot,
        weapon: Some(Weapon { kind: WeaponKind::Pistol, magazine: 12, reserve: 48 }),
        objective: Some(("Explore freely".into(), "San Francisco".into())),
        prompt: None,
        interaction: Default::default(),
        clipper_badge: None,
        sky: eo_ui::theme::hud::SKY,
        drive: None,
    }
}

pub(crate) struct Offscreen {
    pub(crate) color: wgpu::Texture,
    scene: wgpu::TextureView,
    /// SDR blends over stored sRGB values. HDR blends in linear light.
    pub(crate) ui: wgpu::TextureView,
    pub(crate) ui_format: wgpu::TextureFormat,
}

pub(crate) fn offscreen(ctx: &GpuContext, w: u32, h: u32, hdr: bool) -> Offscreen {
    let format = crate::display::capture_format(hdr);
    let ui_format = format.remove_srgb_suffix();
    let color = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ui offscreen"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: crate::display::ui_views(format),
    });
    let scene = color.create_view(&Default::default());
    let ui = color.create_view(&wgpu::TextureViewDescriptor { format: Some(ui_format), ..Default::default() });
    Offscreen { color, scene, ui, ui_format }
}

/// (game_lane.rs test) The game lane's switches as the `--ui` line's parser reads them.
#[cfg(test)]
pub(crate) fn parse_game(raw: &[String]) -> Result<crate::game_lane::GameSwitches> {
    Flags::parse_with(raw, None).map(|f| f.args.game)
}

/// (`--capture-ui hud-play --hud-backdrop FRAME.png --hud-geo LAT,LON,HEADING_DEG,HOUR`) The HUD
/// over a frame already captured in the play look (a `--shots` or `--scene-cards` PNG of the
/// same size), at that frame's eye: the frame's pixels are kept wherever the HUD draws nothing.
/// `--hud-drive KPH,RPM,GEAR,FIRST_PERSON,LAMPS,HEALTH,ARMOUR[,REDLINE]`: driving, in a car
/// with an engine dial and a red line of REDLINE rpm (6000), instead of on foot.
struct HudBackdrop {
    drive: Option<[f32; 8]>,
    rgba: Vec<u8>,
    w: u32,
    h: u32,
    lat: f64,
    lon: f64,
    heading_deg: f64,
    hour: f64,
}

impl HudBackdrop {
    fn upload(&self, queue: &wgpu::Queue, target: &wgpu::Texture) {
        let linear;
        let (pixels, pixel_bytes) = if target.format() == crate::display::HDR_FORMAT {
            // The supplied PNG is SDR. Decode its RGB once and leave alpha linear.
            let mut bytes = Vec::with_capacity(self.rgba.len() * 2);
            for px in self.rgba.chunks_exact(4) {
                let [r, g, b] = eo_data::roof_colours::rgb8_linear([px[0], px[1], px[2]]);
                for v in [r, g, b, px[3] as f32 / 255.0] {
                    bytes.extend_from_slice(&eo_farshore::half::f16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            linear = bytes;
            (linear.as_slice(), 8)
        } else {
            (self.rgba.as_slice(), 4)
        };
        queue.write_texture(
            target.as_image_copy(),
            pixels,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.w * pixel_bytes), rows_per_image: Some(self.h) },
            wgpu::Extent3d { width: self.w, height: self.h, depth_or_array_layers: 1 },
        );
    }

    fn from_env() -> Result<Option<Self>> {
        let raw: Vec<String> = std::env::args().collect();
        let after = |f: &str| raw.iter().position(|s| s == f).and_then(|i| raw.get(i + 1)).cloned();
        let Some(path) = after("--hud-backdrop") else { return Ok(None) };
        let geo = after("--hud-geo").ok_or_else(|| anyhow!("--hud-backdrop needs --hud-geo LAT,LON,HEADING_DEG,HOUR"))?;
        let v: Vec<f64> = geo.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
        anyhow::ensure!(v.len() == 4, "--hud-geo LAT,LON,HEADING_DEG,HOUR");
        let drive = after("--hud-drive")
            .map(|v| -> Result<[f32; 8]> {
                let mut v: Vec<f32> = v.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>()?;
                if v.len() == 7 {
                    v.push(6000.0);
                }
                <[f32; 8]>::try_from(v).map_err(|_| anyhow!("--hud-drive KPH,RPM,GEAR,FIRST_PERSON,LAMPS,HEALTH,ARMOUR[,REDLINE]"))
            })
            .transpose()?;
        let (rgba, w, h) = read_png_rgba(std::path::Path::new(&path))?;
        Ok(Some(Self { drive, rgba, w, h, lat: v[0], lon: v[1], heading_deg: v[2], hour: v[3] }))
    }
}

/// An 8-bit RGB or RGBA PNG as packed RGBA rows, with its width and height.
pub(crate) fn read_png_rgba(path: &std::path::Path) -> Result<(Vec<u8>, u32, u32)> {
    let mut d = png::Decoder::new(std::io::BufReader::new(std::fs::File::open(path)?));
    d.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = d.read_info()?;
    let mut buf = vec![0; r.output_buffer_size().ok_or_else(|| anyhow!("{}: too large", path.display()))?];
    let info = r.next_frame(&mut buf)?;
    let px = (info.width * info.height) as usize;
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf[..px * 4].to_vec(),
        png::ColorType::Rgb => buf[..px * 3].chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect(),
        other => anyhow::bail!("{}: colour type {other:?}", path.display()),
    };
    Ok((rgba, info.width, info.height))
}

fn clear(enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
    clear_ts(enc, view, None);
}

fn clear_ts(enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, ts: Option<(&wgpu::QuerySet, u32)>) {
    let _ = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("ui clear"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: ts.map(|(q, i)| wgpu::RenderPassTimestampWrites { query_set: q, beginning_of_pass_write_index: Some(i), end_of_pass_write_index: None }),
        occlusion_query_set: None,
        multiview_mask: None,
    });
}

/// (play's `--tap-script`) Save the presented surface with the same preview and HDR data as a shot.
pub(crate) fn save_surface_png(ctx: &GpuContext, tex: &wgpu::Texture, format: wgpu::TextureFormat, path: &std::path::Path) -> Result<()> {
    anyhow::ensure!(tex.usage().contains(wgpu::TextureUsages::COPY_SRC), "the surface cannot be copied");
    anyhow::ensure!(matches!(format.remove_srgb_suffix(), wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm | crate::display::HDR_FORMAT), "surface format {format:?}");
    crate::bench::write_capture(ctx, tex, path)
}

/// Stream around `cam` until everything it wants is resident (or `timeout_s`).
fn settle(ctx: &GpuContext, renderer: &Renderer, world: &World, models: &mut ModelRuntime, cam: &Camera, timeout_s: f64) -> Result<()> {
    let t = Instant::now();
    models.set_camera(cam.eye);
    loop {
        models.pump(ctx, renderer, world, &cam)?;
        renderer.update(&ctx.queue, cam);
        ctx.queue.submit([]);
        let _ = ctx.device.poll(wgpu::PollType::Poll);
        if models.settled() || t.elapsed().as_secs_f64() > timeout_s {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    Ok(())
}

/// The 3D side for the HUD paths: the world, its renderer and streaming.
struct Street {
    world: World,
    renderer: Renderer,
    targets: Targets,
    models: ModelRuntime,
    start: Vec3,
    heading: Vec3,
    /// the street props (no parked cars: the UI paths run no agents).
    props: crate::props::PropsRuntime,
}

impl Street {
    fn new(ctx: &GpuContext, args: &Args, w: u32, h: u32, process_start: Instant) -> Result<Street> {
        let mut world = load_world(args)?;
        let format = crate::display::capture_format(args.hdr);
        let (renderer, bases) = make_renderer(ctx, &mut world, args, format, false)?;
        let targets = Targets::new(&ctx.device, w, h, format, 1);
        let heading = folsom_heading(&world);
        let start = Vec3::new(crate::bench::spawn()[0], 0.0, crate::bench::spawn()[1]);
        let models = ModelRuntime::start(&mut world, args, bases, start, process_start);
        let props = crate::props::PropsRuntime::start(&world, args);
        Ok(Street { world, renderer, targets, models, start, heading, props })
    }

    /// the props around `eye` resident (and their uploads written).
    fn settle_props(&mut self, ctx: &GpuContext, eye: Vec3, timeout_s: f64) -> Result<()> {
        let t = Instant::now();
        while !self.props.settled() && t.elapsed().as_secs_f64() < timeout_s {
            self.props.pump(ctx, &self.renderer, &mut self.models.uploads, eye, None, 0.0);
            self.models.pump_at(ctx, &self.renderer, &self.world, eye)?;
            ctx.queue.submit([]);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Ok(())
    }
    fn camera(&self, along_m: f32, turn: f32, far: f32, aspect: f32) -> Camera {
        let p = self.start + self.heading * along_m;
        let g = self.world.elevation.ground(p.x as f64, p.z as f64) as f32;
        Camera { far, ..Camera::new(Vec3::new(p.x, g + EYE_M, p.z), yaw_of(self.heading) + turn, 0.0, aspect) }
    }
}

/// Aerial golden-hour skyline camera overlooking San Francisco Financial District,
/// Transamerica Pyramid, Salesforce Tower, Bay and Golden Gate Bridge (`ref_title_screen` 1:1).
fn title_skyline_camera(world: &World, far: f32, aspect: f32) -> Camera {
    let gf = eo_data::geo::GeoFrame::of_city(&world.city.meta);
    let [ex, ez] = gf.plan_xz(37.7848, -122.3878);
    let [tx, tz] = gf.plan_xz(37.7944, -122.4090);
    let ey = gf.game_y(245.0, None) as f32;
    let ty = gf.game_y(58.0, None) as f32;
    let d = Vec3::new((tx - ex) as f32, ty - ey, (tz - ez) as f32);
    let horiz = d.x.hypot(d.z).max(1.0);
    let yaw = d.x.atan2(-d.z);
    let pitch = (d.y / horiz).atan();
    Camera { far: far.max(12000.0), fov_y_deg: 44.0, ..Camera::new(Vec3::new(ex as f32, ey, ez as f32), yaw, pitch, aspect) }
}

/// Centerline street-canyon camera along a named San Francisco avenue near `(lat, lon)`
/// facing west (`west_facing = true`) or east, used for Settings preview & Driving HUD.
fn avenue_canyon_camera(world: &World, road_name: &str, lat: f64, lon: f64, eye_above_m: f32, pitch_rad: f32, far: f32, aspect: f32) -> Camera {
    let gf = eo_data::geo::GeoFrame::of_city(&world.city.meta);
    let [tx, tz] = gf.plan_xz(lat, lon);
    let target = glam::Vec2::new(tx as f32, tz as f32);
    let mut best = (f32::MAX, target, glam::Vec2::new(-1.0, 0.0));
    for r in world.city.roads.iter().filter(|r| r.name == road_name) {
        for w in r.points.windows(2) {
            let (a, b) = (glam::Vec2::from(w[0]), glam::Vec2::from(w[1]));
            let ab = b - a;
            let len2 = ab.length_squared();
            if len2 < 1.0 {
                continue;
            }
            let t = ((target - a).dot(ab) / len2).clamp(0.0, 1.0);
            let p = a + ab * t;
            let d = p.distance(target);
            if d < best.0 {
                let mut dir = ab.normalize();
                if dir.x > 0.0 {
                    dir = -dir;
                }
                best = (d, p, dir);
            }
        }
    }
    let p = best.1;
    let dir = Vec3::new(best.2.x, 0.0, best.2.y);
    let g = world.elevation.ground(p.x as f64, p.y as f64) as f32;
    Camera { far, ..Camera::new(Vec3::new(p.x, g + eye_above_m, p.y), yaw_of(dir), pitch_rad, aspect) }
}

fn gpu() -> Result<GpuContext> {
    let opts = GpuOptions::default();
    GpuContext::new(GpuContext::create_instance(&opts), None, opts)
}

pub(crate) fn make_ui(ctx: &GpuContext, city: &eo_data::City, land: Option<&eo_data::LandCover>, paths: &eo_data::DataPaths, settings: Option<PathBuf>, tunnels: bool) -> Ui {
    let t = Instant::now();
    let pois = crate::map_pois::build(paths, city);
    let ui = Ui::new(&ctx.device, &ctx.queue, Some(&paths.repo_root), settings, Some(eo_ui::MapInputs { city, land, tunnels, pois: Some(&pois), backdrop_centre: crate::bench::spawn() }));
    eprintln!("ui: ready in {:.0} ms (map mesh {:.0} ms)", t.elapsed().as_secs_f64() * 1e3, ui.map_mesh_ms().unwrap_or(0.0));
    ui
}

/// Run `n` frames of the UI at `t0 + i * dt` (map images render, motion
/// settles), then draw one more over `view`.
fn ui_frames(ctx: &GpuContext, ui: &mut Ui, t0: f64, n: usize, w: u32, h: u32) {
    for i in 0..n {
        ui.set_time(t0 + i as f64 / 60.0);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        ui.prepare(&ctx.device, &ctx.queue, &mut enc, w, h, &Input::default());
        ctx.queue.submit([enc.finish()]);
    }
}

fn capture(args: &Args, list: &[String], process_start: Instant) -> Result<()> {
    let ctx = gpu()?;
    let dir = out_dir(args);
    std::fs::create_dir_all(&dir)?;
    let (cw, ch) = (args.width.max(320), args.height.max(240));
    let off = offscreen(&ctx, cw, ch, args.hdr);
    // (`hud-play --hud-backdrop`) the frame given is the 3D: no world to load for it
    let backdrop_given = std::env::args().any(|a| a == "--hud-backdrop");
    let want_3d = list.iter().any(|s| {
        s.starts_with("title")
            || s == "loading"
            || s.starts_with("settings")
            || (s.starts_with("hud") && !(matches!(s.as_str(), "hud-play" | "hud-district") && backdrop_given))
            || s.starts_with("photo")
            || (s.starts_with("pause") && !(s == "pause" && backdrop_given))
            || s.starts_with("map")
            || s.starts_with("clipper")
    });
    // The world (for real 3D golden-hour Title skyline, Settings canyon preview, HUD, Photo, and frosted Pause).
    let mut street = if want_3d { Some(Street::new(&ctx, args, cw, ch, process_start)?) } else { None };
    let mut last_cam_kind: Option<&str> = None;
    let paths = eo_data::DataPaths::discover()?;
    let city_own;
    let city: &eo_data::City = match &street {
        Some(s) => &s.world.city,
        None => {
            city_own = eo_data::City::load(&paths)?;
            &city_own
        }
    };
    let city_meta = city.meta.clone();
    let land = eo_data::LandCover::load(&paths).ok();
    // Captures never touch the player's settings file.
    let mut ui = make_ui(&ctx, city, land.as_ref(), &paths, None, args.structures.is_some_and(|o| o.tunnels));
    ui.set_context_hud(args.game.context_hud);
    crate::display::capture_ui(&mut ui, args.hdr);
    if let Some(s) = &street {
        ui.set_map_places(crate::map_pois::places_for_run(&s.world, args)); // the places built this run (`--no-map-places`)
    }
    let gf = eo_data::geo::GeoFrame::of_city(&city_meta);
    let heading = street.as_ref().map(|s| yaw_of(s.heading)).unwrap_or(1.2);
    // the map's layers as the run starts them: each map screen starts from these (the
    // player's choice otherwise holds across the screens of one capture)
    let map_layers_start = ui.map_layers();
    let backdrop = HudBackdrop::from_env()?;
    if let Some(b) = &backdrop {
        anyhow::ensure!((b.w, b.h) == (cw, ch), "--hud-backdrop is {}x{}, the capture {cw}x{ch}", b.w, b.h);
    }
    for name in list {
        let t0 = 100.0;
        ui.set_time(t0);
        ui.hud = demo_hud(crate::bench::spawn(), heading);
        ui.settings = eo_ui::settings::Settings::default(); // every screen at defaults
        ui.play_defaults = false;
        ui.clear_backdrop();
        ui.close_clipper_kiosk();
        ui.set_player_settings_tab(eo_ui::PlayerSettingsTab::Graphics);

        // Choose which 3D camera + golden-hour lighting backs this screen capture.
        let mut cam_kind: Option<&str> = None;
        let mut cam_hour: f64 = args.time_of_day;
        match name.as_str() {
            "title" => {
                ui.set_screen(Screen::Title);
                ui.set_title_view(TitleView::Main);
                ui.set_live_scene_bg(true);
                ui.set_screen_age(3.2);
                cam_kind = Some("skyline");
                cam_hour = 17.55;
            }
            "title-exit" => {
                ui.set_screen(Screen::Title);
                ui.set_title_view(TitleView::Exit);
                ui.set_live_scene_bg(true);
                ui.set_screen_age(3.2);
                cam_kind = Some("skyline");
                cam_hour = 17.55;
            }
            "loading" => {
                ui.set_screen(Screen::Title);
                ui.set_screen(Screen::Loading);
                ui.set_live_scene_bg(true);
                ui.loading = eo_ui::Loading { progress: 0.46, phase: "Building the city".into(), detail: "Streaming buildings around San Francisco.".into() };
                ui.set_screen_age(4.0);
                cam_kind = Some("skyline");
                cam_hour = 17.55;
            }
            "settings"
            | "settings-graphics"
            | "settings-display"
            | "settings-audio"
            | "settings-controls"
            | "settings-interface"
            | "settings-low"
            | "settings-hyper"
            | "settings-max"
            | "settings-lighting"
            | "settings-world"
            | "settings-nature"
            | "settings-life"
            | "settings-experimental" => {
                let preset = match name.as_str() {
                    "settings-low" => "low",
                    "settings-hyper" | "settings-max" => "hyper",
                    _ => "high",
                };
                ui.settings.apply_feature_preset(preset);
                if args.look.sky.metalfx && eo_render::metalfx::supports_device(&ctx.device) {
                    ui.settings.performance.antialiasing = "metalfx".into();
                }
                ui.capture_startup();
                if let Some(snap) = ui.startup.as_mut() {
                    snap.metalfx_supported = eo_render::metalfx::supports_device(&ctx.device);
                }
                let tab = match name.as_str() {
                    "settings-display" => eo_ui::PlayerSettingsTab::Display,
                    "settings-audio" => eo_ui::PlayerSettingsTab::Audio,
                    "settings-controls" => eo_ui::PlayerSettingsTab::Controls,
                    "settings-interface" => eo_ui::PlayerSettingsTab::Interface,
                    _ => eo_ui::PlayerSettingsTab::Graphics,
                };
                ui.set_screen(Screen::Title);
                ui.set_title_view(TitleView::Settings);
                ui.set_player_settings_tab(tab);
                ui.set_live_scene_bg(true);
                ui.set_scene_preview(true);
                ui.set_scroll(0.0);
                ui.set_screen_age(3.2);
                cam_kind = Some("canyon");
                cam_hour = 17.45;
            }
            "pause-settings"
            | "pause-settings-graphics"
            | "pause-settings-display"
            | "pause-settings-audio"
            | "pause-settings-controls"
            | "pause-settings-interface"
            | "pause-settings-lighting"
            | "pause-settings-world"
            | "pause-settings-nature"
            | "pause-settings-life"
            | "pause-settings-experimental" => {
                ui.settings.apply_feature_preset("high");
                if args.look.sky.metalfx && eo_render::metalfx::supports_device(&ctx.device) {
                    ui.settings.performance.antialiasing = "metalfx".into();
                }
                ui.capture_startup();
                if let Some(snap) = ui.startup.as_mut() {
                    snap.metalfx_supported = eo_render::metalfx::supports_device(&ctx.device);
                }
                let tab = match name.as_str() {
                    "pause-settings-display" => eo_ui::PlayerSettingsTab::Display,
                    "pause-settings-audio" => eo_ui::PlayerSettingsTab::Audio,
                    "pause-settings-controls" => eo_ui::PlayerSettingsTab::Controls,
                    "pause-settings-interface" => eo_ui::PlayerSettingsTab::Interface,
                    _ => eo_ui::PlayerSettingsTab::Graphics,
                };
                ui.set_screen(Screen::Pause);
                ui.set_pause_tab(PauseTab::Settings);
                ui.set_player_settings_tab(tab);
                ui.set_scene_preview(true);
                ui.set_scroll(0.0);
                ui.set_screen_age(1.0);
                cam_kind = Some("canyon");
                cam_hour = 17.45;
            }
            "pause" => {
                ui.capture_startup();
                ui.set_screen(Screen::Pause);
                ui.set_pause_tab(PauseTab::Map);
                ui.set_pause_map_view(None);
                // Place beacon near Financial District (Bush & Montgomery) matching `ref_pause_map`.
                let [px, pz] = gf.plan_xz(37.7909, -122.4014);
                ui.hud.player = [px as f32, pz as f32];
                ui.hud.heading = 0.65;
                ui.set_screen_age(1.0);
            }
            "pause-journal" | "pause-inventory" | "pause-garage" | "pause-quit" => {
                ui.capture_startup();
                let tab = match name.as_str() {
                    "pause-journal" => PauseTab::Journal,
                    "pause-inventory" => PauseTab::Inventory,
                    "pause-garage" => PauseTab::Garage,
                    _ => PauseTab::Quit,
                };
                ui.set_screen(Screen::Pause);
                ui.set_pause_tab(tab);
                ui.set_screen_age(1.0);
                cam_kind = Some("canyon");
                cam_hour = 17.45;
            }
            "map" | "map-pin" | "map-places" | "map-place" | "map-lines" | "map-no-stations" | "map-no-landmarks" | "map-no-parking" | "map-fuel" => {
                ui.capture_startup();
                ui.set_map_layers(map_layers_start);
                ui.set_screen(Screen::Pause);
                ui.set_pause_tab(PauseTab::Map);
                let [px, pz] = gf.plan_xz(37.7909, -122.4014);
                ui.hud.player = [px as f32, pz as f32];
                ui.hud.heading = 0.65;
                ui.set_pause_map_view(Some((px as f32, pz as f32, eo_ui::theme::pause::LOCATE_SCALE)));
                if name == "map-pin" {
                    // `--play`'s map: a pin marked at Kearny & Sutter, its card and the teleport hint.
                    ui.map_teleport = true;
                    let [kx, kz] = gf.plan_xz(37.7898, -122.4036);
                    ui.set_map_pin(Some([kx as f32, kz as f32]));
                } else if name == "map-places" {
                    // `--play`'s map as the pause menu opens it: the whole city and its place pins, nothing marked.
                    ui.map_teleport = true;
                    ui.set_map_pin(None);
                    ui.set_pause_map_view(None);
                } else if let Some(layer) = name.strip_prefix("map-no-").or((name == "map-lines").then_some("lines")) {
                    // `map-places` with one layer of marks toggled from how it starts: the transit
                    // lines shown, or one of the others hidden (the layer toggles, `--no-map-layers`).
                    use eo_ui::map::MapLayer;
                    ui.map_teleport = true;
                    ui.set_map_pin(None);
                    ui.set_pause_map_view(None);
                    let start = ui.map_layers();
                    ui.set_map_layers(match layer {
                        "lines" => start.with(MapLayer::Lines, true),
                        "stations" => start.with(MapLayer::Stations, false),
                        "landmarks" => start.with(MapLayer::Landmarks, false),
                        _ => start.with(MapLayer::Parking, false),
                    });
                } else if name == "map-fuel" {
                    // The fuel station's pin as `--gas-station` will add it (map_pois.rs `fuel_station`; the
                    // site is not on this branch yet): pinned with this run's places, marked, its card.
                    ui.map_teleport = true;
                    if let Some(pin) = street.as_ref().and_then(|s| crate::map_pois::fuel_station_pin(&s.world.city)) {
                        let mut pins = ui.map_places().to_vec();
                        pins.push(pin);
                        let i = pins.len() - 1;
                        let at = pins[i].at;
                        ui.set_map_places(pins);
                        ui.set_pause_map_view(Some((at[0] + 180.0, at[1] - 120.0, eo_ui::theme::pause::LOCATE_SCALE)));
                        ui.select_map_place(i);
                    }
                } else if name == "map-place" {
                    // `--play`'s map: a place clicked (the Ferry Building, else the first place), its card.
                    ui.map_teleport = true;
                    let pins = ui.map_places();
                    let pick = pins.iter().position(|p| p.name == "Ferry Building").or((!pins.is_empty()).then_some(0));
                    if let Some(i) = pick {
                        let at = pins[i].at;
                        ui.set_pause_map_view(Some((at[0] + 180.0, at[1] - 120.0, eo_ui::theme::pause::LOCATE_SCALE)));
                        ui.select_map_place(i);
                    }
                }
                ui.set_screen_age(1.0);
            }
            "hud" | "hud-drive" | "hud-prompt" | "hud-devlogs" | "hud-clipper" => {
                ui.capture_startup();
                ui.set_screen(Screen::Hud);
                if name == "hud-drive" {
                    // 42 MPH (~67.6 km/h) driving west down Bush Street / Financial District at 4:35 PM!
                    ui.hud.mode = HudMode::Drive { speed_kph: 67.6, first_person: false };
                    ui.hud.drive = eo_data::drive_next::on("car-hud").then(|| eo_ui::DriveHud {
                        dials: true, gear: 3, rpm: 2400.0, redline_rpm: eo_agents::cockpit::redline_rpm("sedan"),
                        dial_full_rpm: eo_agents::cockpit::RPM_FULL, heading: ui.hud.heading, ..Default::default()
                    });
                    ui.hud.hour = 16.58;
                    cam_kind = Some("drive");
                    cam_hour = 16.58;
                } else if name == "hud-prompt" {
                    ui.hud.mode = HudMode::OnFoot;
                    ui.hud.health = 0.82;
                    ui.hud.armour = 0.65;
                    ui.hud.wanted = 2;
                    ui.hud.prompt = Some((ui.settings.player.interaction_key().into(), "Enter".into()));
                    if eo_data::drive_next::on("interaction-hints") {
                        ui.hud.interaction.anchor = Some([0.45, 0.56]);
                        ui.hud.interaction.dots.push([0.68, 0.48]);
                    }
                    cam_kind = Some("street");
                } else if name == "hud-clipper" {
                    ui.hud.mode = HudMode::OnFoot;
                    ui.hud.clipper_badge = Some("CLIPPER  $17.60".into());
                    ui.hud.prompt = Some((ui.settings.player.interaction_key().into(), "Use Clipper Ticket Machine".into()));
                    cam_kind = Some("street");
                } else if name == "hud-devlogs" {
                    ui.hud.mode = HudMode::OnFoot;
                    ui.settings.player.devlogs = true;
                    eo_render::devlog::set_enabled(true);
                    crate::devlog::seed_capture_preview_if_empty();
                    cam_kind = Some("street");
                } else {
                    ui.hud.mode = HudMode::OnFoot;
                    cam_kind = Some("street");
                }
                ui.set_screen_age(0.0);
            }
            "hud-play" | "hud-district" => {
                // What `--play` draws on foot with no prompt at hand, for a player who never set
                // the interface, wired by play's own `game_lane::apply_play_hud`: off, main's HUD
                // (it draws on every frame of play: the station life is on; visibility "full",
                // with the radar); with `--play-hud`, the minimal HUD on its halo.
                ui.capture_startup();
                ui.set_screen(Screen::Hud);
                ui.hud = HudState { player: ui.hud.player, heading: ui.hud.heading, hour: cam_hour as f32, ..HudState::default() };
                ui.settings.player = Default::default();
                crate::game_lane::apply_play_hud(&mut ui, args.game.play_hud);
                if let Some(b) = &backdrop {
                    // the frame's own eye and hour; no 3D drawn here (the frame is the 3D)
                    ui.hud.player = gf.plan_xz(b.lat, b.lon).map(|v| v as f32);
                    ui.hud.heading = b.heading_deg.to_radians() as f32;
                    ui.hud.hour = b.hour as f32;
                    if let Some([speed_kph, rpm, gear, first, lamps, health, armour, redline_rpm]) = b.drive {
                        ui.hud.mode = HudMode::Drive { speed_kph, first_person: first > 0.5 };
                        (ui.hud.health, ui.hud.armour) = (health, armour);
                        let heading = ui.hud.heading;
                        ui.hud.drive = Some(eo_ui::DriveHud { away: false, dials: true, gear: gear.max(0.0) as u8, reverse: gear < 0.0, rpm, throttle: 0.0, brake: 0.0, handbrake: false, slip: false, redline_rpm, dial_full_rpm: eo_agents::cockpit::RPM_FULL, lamps: lamps as u8, heading });
                    }
                } else {
                    cam_kind = Some("street");
                }
                ui.set_screen_age(0.0);
            }
            "clipper" | "clipper-tap" | "clipper-ready" => {
                ui.capture_startup();
                ui.set_screen(Screen::Hud);
                ui.hud.mode = HudMode::OnFoot;
                if name == "clipper" {
                    ui.open_clipper_kiosk(0, false, "Embarcadero Station");
                } else {
                    ui.open_clipper_kiosk(1760, true, "Embarcadero Station");
                }
                ui.set_screen_age(0.0);
                cam_kind = Some("canyon");
                cam_hour = 17.45;
            }
            "photo" | "photo-look" => {
                ui.capture_startup();
                ui.set_screen(Screen::Hud);
                ui.hud.mode = HudMode::OnFoot;
                ui.set_screen_age(0.0);
                cam_kind = Some("street");
            }
            other => anyhow::bail!("--capture-ui: unknown screen {other} (title, title-exit, loading, pause, pause-quit, settings, settings-graphics, settings-display, settings-audio, settings-controls, settings-interface, settings-low, settings-hyper, pause-settings, pause-settings-display, pause-settings-audio, pause-settings-controls, pause-settings-interface, hud, hud-drive, hud-prompt, hud-clipper, hud-devlogs, hud-play, hud-district, clipper, clipper-tap, clipper-ready, map, map-pin, map-places, map-place, map-lines, map-no-stations, map-no-landmarks, map-no-parking, map-fuel, photo, photo-look, all)"),
        }
        let mut capture_devlogs_seq = 0u64;
        if eo_render::devlog::enabled() {
            crate::devlog::seed_capture_preview_if_empty();
            crate::devlog::sync_ui(&mut ui, &mut capture_devlogs_seq);
        } else {
            ui.devlogs.visible = false;
            ui.devlogs.lines.clear();
        }
        if name == "hud-district" {
            // Start at the pause map's reference pose, then cross into the capture pose.
            let at = ui.hud.player;
            ui.hud.player = gf.plan_xz(37.7909, -122.4014).map(|v| v as f32);
            ui_frames(&ctx, &mut ui, t0 - 2.0, 1, cw, ch);
            ui_frames(&ctx, &mut ui, t0 - 1.5, 1, cw, ch);
            ui.hud.player = at;
            ui_frames(&ctx, &mut ui, t0 - 0.5, 1, cw, ch);
        }
        // Plan from the actual capture position, after sampling the previous district.
        if matches!(name.as_str(), "hud-play" | "hud-district") {
            // (`--hud-route LAT,LON`, with `--car-hud`) a marked place, so the way is drawn
            if let Some((lat, lon)) = std::env::args().skip_while(|a| a != "--hud-route").nth(1).and_then(|v| v.split_once(',').and_then(|(a, b)| Some((a.parse::<f64>().ok()?, b.parse::<f64>().ok()?)))) {
                eo_ui::car_mark_request(Some(gf.plan_xz(lat, lon).map(|v| v as f32)));
            }
        }
        if ui.screen == Screen::Pause {
            ui.hud.hour = cam_hour as f32;
            if name == "pause" && let Some(b) = &backdrop {
                ui.hud.hour = b.hour as f32;
                ui.hud.player = gf.plan_xz(b.lat, b.lon).map(|v| v as f32);
                ui.hud.heading = b.heading_deg.to_radians() as f32;
            }
        }
        let age_t0 = t0;
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        if let Some(kind) = cam_kind {
            let s = street.as_mut().unwrap();
            let aspect = cw as f32 / ch as f32;
            let mut cam = match kind {
                "skyline" => title_skyline_camera(&s.world, args.far, aspect),
                "canyon" => avenue_canyon_camera(&s.world, "California Street", 37.7928, -122.3992, 2.8, 0.06, args.far, aspect),
                "drive" => {
                    let c = avenue_canyon_camera(&s.world, "Bush Street", 37.7909, -122.4014, 2.4, 0.01, args.far, aspect);
                    ui.hud.player = [c.eye.x, c.eye.z];
                    ui.hud.heading = c.yaw;
                    c
                }
                _ => s.camera(0.0, 0.0, args.far, aspect),
            };
            s.renderer.look.set_time_of_day(cam_hour);
            // photo mode: a 50 mm lens looking down the street at f/2.8, focused 12 m out.
            let photo = (name.starts_with("photo") && crate::photo::enabled()).then(|| {
                let mut m = crate::photo::PhotoMode::new(false, cam_hour);
                m.enter(&cam, cam.eye.as_dvec3() + glam::DVec3::new(0.0, -0.27, 0.0));
                m.focal_mm = 50.0;
                m.focus = crate::photo::Focus::Manual;
                m.focus_m = 12.0;
                m.step(&crate::photo::Feed { held: &Default::default(), mouse: [0.0, 0.0], dt: 10.0, aspect: cw as f64 / ch as f64, anchor: m.anchor, cw: None });
                if name == "photo-look" {
                    m.grade = eo_render::photo_mode::Grade::Monochrome;
                    m.grain = m.grade.look().grain;
                    m.set_tab(1);
                    m.select_row(3);
                } else {
                    m.peaking = true;
                    m.select_row(7);
                }
                m
            });
            if let Some(m) = &photo {
                cam = m.camera(cw as f64 / ch as f64, args.far);
                s.renderer.photo_mode.set(Some(eo_render::photo_mode::PhotoParams { accumulate: eo_render::photo_mode::SHOT_FRAMES, animate_grain: false, ..m.params() }));
                ui.photo = Some(m.panel(cw as f64 / ch as f64));
            }
            if last_cam_kind != Some(kind) || photo.is_some() {
                settle(&ctx, &s.renderer, &s.world, &mut s.models, &cam, 600.0)?;
                s.settle_props(&ctx, cam.eye, 600.0)?;
                if photo.is_none() {
                    last_cam_kind = Some(kind);
                }
            }
            for _ in 0..if photo.is_some() { 64 } else { 2 } {
                s.renderer.update(&ctx.queue, &cam);
                let mut e = ctx.device.create_command_encoder(&Default::default());
                s.renderer.encode(&mut e, &off.scene, None, &s.targets.depth, None);
                ctx.queue.submit([e.finish()]);
            }
            s.renderer.photo_mode.set(None);
            // As in hud-play, let the driver's instruments finish coming in. One jump
            // in time cannot do that because the HUD limits the fade per frame.
            let driving = name == "hud-drive" && ui.hud.drive.is_some();
            ui_frames(&ctx, &mut ui, age_t0, if driving { 30 } else { 3 }, cw, ch);
            if name == "clipper-tap" {
                ui.clipper_kiosk_mut().set_preview_state(0.62, false);
            } else if name == "clipper-ready" {
                ui.clipper_kiosk_mut().set_preview_state(1.0, true);
            }
            let cap_input = if name == "clipper-tap" {
                Input { keys: eo_ui::key::HOLD_CONFIRM, ..Default::default() }
            } else {
                Input::default()
            };
            let t_draw = if name.starts_with("hud") || name.starts_with("photo") { age_t0 + 0.6 } else { age_t0 + 3.0 / 60.0 };
            ui.set_time(t_draw);
            ui.prepare(&ctx.device, &ctx.queue, &mut enc, cw, ch, &cap_input);
            if ui.needs_backdrop_blur() {
                ui.update_backdrop_from_texture(&ctx.device, &ctx.queue, &mut enc, &off.color, Some(&off.ui));
            }
        } else if let (Some(b), true) = (&backdrop, matches!(name.as_str(), "hud-play" | "hud-district")) {
            b.upload(&ctx.queue, &off.color);
            // (half a second: a driven car's instruments come in)
            ui_frames(&ctx, &mut ui, age_t0, if b.drive.is_some() { 30 } else { 3 }, cw, ch);
            ui.set_time(age_t0 + 0.6);
            ui.prepare(&ctx.device, &ctx.queue, &mut enc, cw, ch, &Input::default());
            // (`--car-hud`) the frame under the instruments' glass, read as the window reads it
            if ui.needs_backdrop_blur() {
                ui.update_backdrop_from_texture(&ctx.device, &ctx.queue, &mut enc, &off.color, None);
            }
        } else {
            ui_frames(&ctx, &mut ui, age_t0, 3, cw, ch);
            clear(&mut enc, &off.ui);
            ui.set_time(age_t0 + 3.0 / 60.0);
            ui.prepare(&ctx.device, &ctx.queue, &mut enc, cw, ch, &Input::default());
        }
        ui.draw(&ctx.device, &mut enc, &off.ui, off.ui_format, None);
        ctx.queue.submit([enc.finish()]);
        ui.photo = None;
        ui.close_clipper_kiosk();
        let path = dir.join(format!("capture-ui-{name}.png"));
        crate::bench::write_capture(&ctx, &off.color, &path)?;
        println!("wrote {}", path.display());
        if name == "hud-play" {
            // where `contrast::measure_text` (or rounds' measure-text.py) reads the clock
            let r = ui.hud_readout();
            println!("hud clock box: {:?} halo frames {} radar frames {}", r.clock_box, r.frames_with_clock_halo, r.frames_with_radar);
        }
    }
    for (k, f) in ui.fonts() {
        println!("font {k}: {} -> {} {:?}", f.css_family, f.file.display(), f.variations);
    }
    Ok(())
}

fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((p / 100.0 * (s.len() - 1) as f64).round() as usize).min(s.len() - 1)]
}

struct Sample {
    prepare_ms: Vec<f64>,
    encode_ms: Vec<f64>,
    gpu_ui_ms: Vec<f64>,
    gpu_panes_ms: Vec<f64>,
    frame_ms: Vec<f64>,
}

/// (`--ui-bench`) Measure the HUD's glass without its blur, to tell the two costs apart: a
/// pass's begin stamp is no use for that where the GPU runs passes side by side (Apple's).
static SKIP_BLUR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn verdict(v: f64, budget: f64) -> &'static str {
    if v <= budget { "PASS" } else { "FAIL" }
}

/// Timestamped frames: optional 3D street, then the UI pass.
#[allow(clippy::too_many_arguments)]
fn measure(
    ctx: &GpuContext,
    ui: &mut Ui,
    off: &Offscreen,
    mut street: Option<&mut Street>,
    frames: usize,
    warmup: usize,
    far: f32,
    step: &mut dyn FnMut(&mut Ui, usize, &mut Input),
) -> Result<(Sample, eo_ui::UiStats, eo_ui::UiStats)> {
    let per = QUERIES_PER_FRAME + 4;
    // One query set holds at most 4096 queries.
    let frames = frames.min(4096 / per as usize - warmup);
    let total = frames + warmup;
    let qs = ctx.timestamps.then(|| ctx.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("ui ts"), ty: wgpu::QueryType::Timestamp, count: per * total as u32 }));
    let mut s = Sample { prepare_ms: vec![], encode_ms: vec![], gpu_ui_ms: vec![], gpu_panes_ms: vec![], frame_ms: vec![] };
    let mut panes_timed = Vec::with_capacity(total);
    let (width, height) = (off.color.width(), off.color.height());
    let mut cpu3d = vec![];
    let mut subs: Vec<wgpu::SubmissionIndex> = vec![];
    let mut stats_after_warmup = ui.stats;
    for i in 0..total {
        if i == warmup {
            stats_after_warmup = ui.stats;
        }
        if i >= 2 {
            ctx.device.poll(wgpu::PollType::Wait { submission_index: Some(subs[i - 2].clone()), timeout: None }).map_err(|e| anyhow!("{e}"))?;
        }
        let mut input = Input::default();
        step(ui, i, &mut input);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        let t0 = Instant::now();
        if let Some(st) = street.as_deref_mut() {
            let along = 1.4 / 60.0 * i as f32;
            let turn = std::f32::consts::TAU * i as f32 / total as f32;
            let cam = st.camera(along, turn, far, W as f32 / H as f32);
            st.props.pump(ctx, &st.renderer, &mut st.models.uploads, cam.eye, None, 1.0 / 60.0);
            let _ = st.models.uploads.pump(&st.renderer, &ctx.queue);
            st.renderer.update(&ctx.queue, &cam);
            st.renderer.encode(&mut enc, &off.scene, None, &st.targets.depth, qs.as_ref().map(|q| (q, per * i as u32)));
        } else {
            clear_ts(&mut enc, &off.ui, qs.as_ref().map(|q| (q, per * i as u32)));
        }
        let t1 = Instant::now();
        ui.prepare(&ctx.device, &ctx.queue, &mut enc, width, height, &input);
        // the frame under the HUD's glass, read as the window reads it
        panes_timed.push(ui.screen == Screen::Hud && !SKIP_BLUR.load(std::sync::atomic::Ordering::Relaxed)
            && ui.update_backdrop_timed(&ctx.device, &ctx.queue, &mut enc, &off.color, None,
                qs.as_ref().map(|q| (q, per * i as u32 + QUERIES_PER_FRAME + 2))));
        let t2 = Instant::now();
        ui.draw(&ctx.device, &mut enc, &off.ui, off.ui_format, qs.as_ref().map(|q| (q, per * i as u32 + QUERIES_PER_FRAME)));
        let t3 = Instant::now();
        subs.push(ctx.queue.submit([enc.finish()]));
        if i >= warmup {
            cpu3d.push((t1 - t0).as_secs_f64() * 1e3);
            s.prepare_ms.push((t2 - t1).as_secs_f64() * 1e3);
            s.encode_ms.push((t3 - t2).as_secs_f64() * 1e3);
        }
    }
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("{e}"))?;
    let stats_end = ui.stats;
    if let Some(q) = &qs {
        let n = per * total as u32;
        let resolve = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n as u64 * 8, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: n as u64 * 8, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(q, 0..n, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, n as u64 * 8);
        ctx.queue.submit([enc.finish()]);
        let bytes = read_mapped(ctx, &read)?;
        let ts: Vec<u64> = bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let period = ctx.queue.get_timestamp_period() as f64;
        let ms = |a: u64, b: u64| b.wrapping_sub(a) as f64 * period / 1e6;
        for (k, i) in (warmup..total).enumerate() {
            let b = (per as usize) * i;
            // From the end of the 3D draw pass (or the start of the clear) to
            // the end of the UI pass: the UI pass and any map image renders.
            let ui_end = ts[b + QUERIES_PER_FRAME as usize + 1];
            // the renderer's frame ends with its last query (post end), not query 3.
            let end3d = b + eo_render::look::Q_POST as usize + 1; // post is the last pass executed, not the last slot
            let ui_gpu = if street.is_some() { ms(ts[end3d], ui_end) } else { ms(ts[b], ui_end) };
            s.gpu_ui_ms.push(ui_gpu);
            if panes_timed[i] {
                // This interval is already part of ui_gpu above.
                let p = b + QUERIES_PER_FRAME as usize + 2;
                s.gpu_panes_ms.push(ms(ts[p], ts[p + 1]));
            }
            let gpu3d = if street.is_some() { ms(ts[b], ts[end3d]) } else { 0.0 };
            s.frame_ms.push(cpu3d[k] + s.prepare_ms[k] + s.encode_ms[k] + gpu3d + ui_gpu);
        }
    }
    Ok((s, stats_after_warmup, stats_end))
}

fn report(name: &str, s: &Sample, a: eo_ui::UiStats, b: eo_ui::UiStats, budget: f64, frame: bool) -> (String, bool, serde_json::Value) {
    let ui_total: Vec<f64> = (0..s.prepare_ms.len()).map(|k| s.prepare_ms[k] + s.encode_ms[k] + s.gpu_ui_ms.get(k).copied().unwrap_or(0.0)).collect();
    let med = pct(&ui_total, 50.0);
    let p95 = pct(&ui_total, 95.0);
    let pass = med <= budget;
    let frames = (b.frames - a.frames).max(1);
    let line = format!(
        "[ui {name}] UI cost (CPU prepare + CPU encode + GPU pass) median {med:.3} ms [{}] p95 {p95:.3} max {:.3} (budget {budget} ms)\n    split median: CPU prepare {:.3}, CPU encode {:.3}, GPU UI pass {:.3}; rebuilds {} / {} frames, glyph runs shaped {}, glyphs rasterised {}, map renders {}; {} vertices, {} draw calls{}",
        verdict(med, budget),
        pct(&ui_total, 100.0),
        pct(&s.prepare_ms, 50.0),
        pct(&s.encode_ms, 50.0),
        pct(&s.gpu_ui_ms, 50.0),
        b.rebuilds - a.rebuilds,
        frames,
        b.shaped_runs - a.shaped_runs,
        b.rasterised_glyphs - a.rasterised_glyphs,
        b.map_renders - a.map_renders,
        b.vertices,
        b.draw_calls,
        if frame { format!("\n    whole frame with the HUD (3D CPU+GPU + UI CPU+GPU, summed): median {:.3} ms, p95 {:.3} ms", pct(&s.frame_ms, 50.0), pct(&s.frame_ms, 95.0)) } else { String::new() }
    );
    let json = serde_json::json!({
        "name": name, "budget_ms": budget, "verdict": verdict(med, budget),
        "ui_total_ms": { "median": med, "p95": p95, "max": pct(&ui_total, 100.0) },
        "cpu_prepare_ms_median": pct(&s.prepare_ms, 50.0), "cpu_encode_ms_median": pct(&s.encode_ms, 50.0), "gpu_ui_pass_ms_median": pct(&s.gpu_ui_ms, 50.0),
        "gpu_panes_ms_median": (!s.gpu_panes_ms.is_empty()).then(|| pct(&s.gpu_panes_ms, 50.0)),
        "rebuilds": b.rebuilds - a.rebuilds, "frames": frames, "shaped_runs": b.shaped_runs - a.shaped_runs, "map_renders": b.map_renders - a.map_renders,
        "vertices": b.vertices, "draw_calls": b.draw_calls,
        "frame_with_hud_ms": if frame { serde_json::json!({ "median": pct(&s.frame_ms, 50.0), "p95": pct(&s.frame_ms, 95.0) }) } else { serde_json::Value::Null },
    });
    (line, pass, json)
}

fn bench(args: &Args, process_start: Instant) -> Result<()> {
    let ctx = gpu()?;
    if !ctx.timestamps {
        eprintln!("warning: no timestamp queries on this adapter; GPU UI cost cannot be measured");
    }
    let off = offscreen(&ctx, W, H, args.hdr);
    let mut street = Street::new(&ctx, args, W, H, process_start)?;
    let paths = eo_data::DataPaths::discover()?;
    let land = eo_data::LandCover::load(&paths).ok();
    let mut ui = make_ui(&ctx, &street.world.city, land.as_ref(), &paths, None, args.structures.is_some_and(|o| o.tunnels));
    ui.set_context_hud(args.game.context_hud);
    crate::display::capture_ui(&mut ui, args.hdr);
    let heading = yaw_of(street.heading);
    ui.hud = demo_hud(crate::bench::spawn(), heading);
    if args.game.play_hud {
        // (`--play-hud`) the HUD play draws: minimal, no weapon (the game has none)
        ui.hud = HudState { player: ui.hud.player, heading, ..HudState::default() };
        ui.settings.player = Default::default(); // a player who never set the interface
        crate::game_lane::apply_play_hud(&mut ui, true);
    }
    ui.warm(&ctx.device, off.ui_format);
    let cam = street.camera(0.0, 0.0, args.far, W as f32 / H as f32);
    settle(&ctx, &street.renderer, &street.world, &mut street.models, &cam, 600.0)?;
    street.settle_props(&ctx, cam.eye, 600.0)?;
    let (frames, warmup) = (args.frames, args.warmup);
    let mut lines = vec![];
    let mut results = vec![];
    let mut all_pass = true;
    let start_xz = [street.start.x, street.start.z];
    let dir = street.heading;
    let total = (frames + warmup) as f32;

    // 1. HUD over the street walk: the player walks and turns a full circle,
    //    so the radar, its north pip and the street plate change every frame.
    ui.set_screen(Screen::Hud);
    let clock = Instant::now();
    let mut step = |ui: &mut Ui, i: usize, _in: &mut Input| {
        let along = 1.4 / 60.0 * i as f32;
        ui.hud.player = [start_xz[0] + dir.x * along, start_xz[1] + dir.z * along];
        ui.hud.heading = heading + std::f32::consts::TAU * i as f32 / total;
        ui.set_time(clock.elapsed().as_secs_f64());
    };
    let (s, a, b) = measure(&ctx, &mut ui, &off, Some(&mut street), frames, warmup, args.far, &mut step)?;
    let (l, p, j) = report("hud_street_walk", &s, a, b, HUD_BUDGET_MS, true);
    lines.push(l);
    all_pass &= p;
    results.push(j);

    // 1b. (`--car-hud`) The first-person driving HUD over the same walk at a car's pace: the map turning and
    //     the speed and revs changing every frame.
    let on_foot = ui.hud.clone();
    let mut step = |ui: &mut Ui, i: usize, _in: &mut Input| {
        let along = 12.0 / 60.0 * i as f32;
        ui.hud.player = [start_xz[0] + dir.x * along, start_xz[1] + dir.z * along];
        ui.hud.heading = heading + std::f32::consts::TAU * i as f32 / total;
        ui.hud.mode = HudMode::Drive { speed_kph: 30.0 + (i % 60) as f32, first_person: true };
        let rpm = 900.0 + (i % 90) as f32 * 60.0;
        ui.hud.drive = Some(eo_ui::DriveHud { dials: true, gear: 2, rpm, redline_rpm: 6000.0, dial_full_rpm: eo_agents::cockpit::RPM_FULL, lamps: eo_ui::lamp::LOW | eo_ui::lamp::LEFT, heading: ui.hud.heading, ..Default::default() });
        ui.set_time(clock.elapsed().as_secs_f64());
    };
    let (s, a, b) = measure(&ctx, &mut ui, &off, Some(&mut street), frames, warmup, args.far, &mut step)?;
    let (l, p, j) = report("hud_driving", &s, a, b, HUD_BUDGET_MS, true);
    lines.push(l);
    all_pass &= p;
    results.push(j);
    // the same drive without the glass's blur, then at 1440p without the street behind it:
    // with no HUD (the frame's own clear), without the blur and whole (reported, not gated)
    let big = offscreen(&ctx, 2560, 1440, args.hdr);
    for (name, over_street, blur, shown) in [("hud_driving_no_blur", true, false, true), ("hud_off_1440p", false, false, false), ("hud_driving_no_blur_1440p", false, false, true), ("hud_driving_1440p", false, true, true)] {
        SKIP_BLUR.store(!blur, std::sync::atomic::Ordering::Relaxed);
        let before = ui.settings.player.hud_visibility.clone();
        if !shown {
            ui.settings.player.hud_visibility = "off".into();
        }
        let (s, a, b) = if over_street {
            measure(&ctx, &mut ui, &off, Some(&mut street), frames, warmup, args.far, &mut step)?
        } else {
            measure(&ctx, &mut ui, &big, None, frames, warmup, args.far, &mut step)?
        };
        ui.settings.player.hud_visibility = before;
        let (l, _, j) = report(name, &s, a, b, HUD_BUDGET_MS, over_street);
        lines.push(l);
        results.push(j);
    }
    SKIP_BLUR.store(false, std::sync::atomic::Ordering::Relaxed);
    ui.hud = on_foot;

    // 2. HUD with nothing changing (player standing, no chips moving).
    let still_t = clock.elapsed().as_secs_f64() + 30.0;
    let mut step = |ui: &mut Ui, _i: usize, _in: &mut Input| {
        ui.set_time(still_t);
    };
    let (s, a, b) = measure(&ctx, &mut ui, &off, Some(&mut street), frames, warmup, args.far, &mut step)?;
    let (l, p, j) = report("hud_unchanged", &s, a, b, HUD_BUDGET_MS, true);
    lines.push(l);
    all_pass &= p;
    results.push(j);

    // 3. Full-screen menus (UI only: they cover the frame).
    let menus: [(&str, Screen, Option<TitleView>, Option<PauseTab>, bool); 5] = [
        ("title_animating", Screen::Title, Some(TitleView::Main), None, false),
        ("title_settings", Screen::Title, Some(TitleView::Settings), None, false),
        ("pause_map", Screen::Pause, None, Some(PauseTab::Map), false),
        ("pause_settings", Screen::Pause, None, Some(PauseTab::Settings), false),
        ("pause_map_panning", Screen::Pause, None, Some(PauseTab::Map), true),
    ];
    for (name, screen, tv, pt, pan) in menus {
        // The menu clock starts where this segment's frames start, so the
        // screen's opening motion is over after its own duration.
        ui.set_time(clock.elapsed().as_secs_f64());
        ui.set_screen(screen);
        if let Some(v) = tv {
            ui.set_title_view(v);
        }
        if let Some(t) = pt {
            ui.set_pause_tab(t);
        }
        let base = clock.elapsed().as_secs_f64();
        let mut step = |ui: &mut Ui, i: usize, input: &mut Input| {
            ui.set_time(base + i as f64 / 60.0);
            if pan {
                // A steady drag across the pane: the map image re-renders every frame.
                input.held = true;
                input.drag = [2.0, 1.0];
                input.mouse = Some([600.0, 500.0]);
            }
        };
        let (s, a, b) = measure(&ctx, &mut ui, &off, None, frames, warmup, args.far, &mut step)?;
        let (l, p, j) = report(name, &s, a, b, MENU_BUDGET_MS, false);
        lines.push(l);
        // Panning is reported against the menu budget but is a different case
        // (a map redraw per frame); it does not gate the PASS line.
        if !pan {
            all_pass &= p;
        }
        results.push(j);
        ui.set_screen(Screen::Hud);
    }

    // 4. Interactive BART / Clipper Ticket Kiosk overlay (animated NFC waves + radial progress arc).
    {
        ui.set_time(clock.elapsed().as_secs_f64());
        ui.set_screen(Screen::Hud);
        ui.open_clipper_kiosk(1760, true, "Embarcadero Station");
        let base = clock.elapsed().as_secs_f64();
        let mut step = |ui: &mut Ui, i: usize, input: &mut Input| {
            ui.set_time(base + i as f64 / 60.0);
            if !ui.is_clipper_kiosk_open() {
                ui.open_clipper_kiosk(1760, true, "Embarcadero Station");
            }
            // Oscillate holding on the blue NFC disc so progress arc & wave ripples exercise full draw path.
            if (i / 30) % 2 == 0 {
                input.keys |= eo_ui::key::HOLD_CONFIRM;
            }
        };
        let (s, a, b) = measure(&ctx, &mut ui, &off, None, frames, warmup, args.far, &mut step)?;
        let (l, p, j) = report("clipper_kiosk", &s, a, b, MENU_BUDGET_MS, false);
        lines.push(l);
        all_pass &= p;
        results.push(j);
        ui.close_clipper_kiosk();
    }
    for l in &lines {
        println!("{l}");
    }
    let summary = if all_pass { "PASS" } else { "FAIL" };
    println!("ui budget: {summary} (HUD median <= {HUD_BUDGET_MS} ms; full-screen menus median <= {MENU_BUDGET_MS} ms; panning reported, not gated)");
    let dir = out_dir(args);
    std::fs::create_dir_all(&dir)?;
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
    let path = dir.join(format!("bench-ui-{stamp}.json"));
    let out = serde_json::json!({
        "adapter": ctx.info.name, "width": W, "height": H,
        "definition": "UI cost = CPU (Ui::prepare: input, rebuild when changed, uploads, map image renders recorded) + CPU (Ui::draw: pass encode) + GPU (UI render pass timestamps). Map image render passes are recorded in prepare but their GPU time is outside the UI pass timestamps; the panning row shows that case's CPU side.",
        "segments": results, "verdict": summary,
    });
    std::fs::write(&path, serde_json::to_string_pretty(&out)?)?;
    println!("wrote {}", path.display());
    Ok(())
}

/// `--ui`: a window with the title, boot progress, the fly-through with the
/// HUD and the pause menu. Not run by the bench, the captures or the tests.
mod window {
    use super::*;
    use std::sync::Arc;
    use winit::application::ApplicationHandler;
    use winit::dpi::PhysicalSize;
    use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, EventLoop};
    use winit::keyboard::{KeyCode, PhysicalKey};
    use winit::window::{CursorGrabMode, Window, WindowId};

    struct Gfx {
        window: Arc<Window>,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        display: crate::display::Display,
        ctx: GpuContext,
        renderer: Renderer,
        targets: Targets,
        models: ModelRuntime,
        ui: Ui,
        props: crate::props::PropsRuntime,
        audio: crate::audio::AudioRuntime, // the menus' sounds and the city under the HUD
        perf: crate::perf_log::LivePerfTracker,
        devlogs_seq: u64,
    }

    struct App {
        world: World,
        args: Args,
        /// The command line and whether the stored settings apply (`Flags`), to
        /// expand a change in the menu as the start did (`apply_settings`).
        raw: Vec<String>,
        settings_apply: bool,
        last_time_pref: (Option<f64>, Option<bool>),
        last_weather_pref: Option<String>,
        gfx: Option<Gfx>,
        cam: Camera,
        keys: std::collections::HashSet<KeyCode>,
        input: Input,
        mouse_down: bool,
        last: Instant,
        clock: Instant,
        process_start: Instant,
        loading_since: Option<Instant>,
    }

    pub fn run(flags: &Flags, process_start: Instant) -> Result<()> {
        let args = &flags.args;
        if flags.apply {
            if let Some(p) = eo_ui::settings::default_path() {
                let stored = eo_ui::settings::Settings::load(&p);
                // Apply startup-only process globals from stored features before workers spawn.
                let mut scratch = args.clone();
                apply_feature_overrides(&stored, &flags.raw, &mut scratch, true);
            }
            let s = args.structures.as_ref().map(|s| if s.tunnels { "on, with tunnels" } else { "on" }).unwrap_or("off");
            eprintln!("settings: quality {}, sun shadows {}, grade-separated roads {s} (the settings file under the line's switches; --no-settings-apply ignores it)", args.quality.name(), if args.look.shadows { "on" } else { "off" });
        }
        eo_kit::typology::set_detail(args.kit_detail);
        eo_street::options::set_urban_curb_edges(args.urban_curb_edges);
        let world = load_world(args)?;
        let spawn = crate::bench::spawn();
        let ground = world.elevation.ground(spawn[0] as f64, spawn[1] as f64) as f32;
        let cam = Camera::new(Vec3::new(spawn[0], ground + EYE_M, spawn[1]), 0.8, 0.0, args.width as f32 / args.height as f32);
        let event_loop = EventLoop::new()?;
        let mut app = App {
            world,
            args: args.clone(),
            raw: flags.raw.clone(),
            settings_apply: flags.apply,
            last_time_pref: (None, None),
            last_weather_pref: None,
            gfx: None,
            cam,
            keys: Default::default(),
            input: Input::default(),
            mouse_down: false,
            last: Instant::now(),
            clock: Instant::now(),
            process_start,
            loading_since: None,
        };
        event_loop.run_app(&mut app)?;
        Ok(())
    }

    /// A change in the settings screen on the running renderer: the record
    /// expanded under the line as at start, then what a running renderer takes
    /// of it (`apply_live_settings`: shadows, sky, time of day, weather, water,
    /// reflections, look); the rest waits for a restart, as the rows' badges say.
    #[allow(clippy::too_many_arguments)]
    fn apply_settings(
        raw: &[String],
        start: &Args,
        s: &eo_ui::settings::Settings,
        renderer: &mut Renderer,
        device: &wgpu::Device,
        last_time_pref: &mut (Option<f64>, Option<bool>),
        last_weather_pref: &mut Option<String>,
    ) {
        apply_live_settings(raw, start, s, renderer, device, false, last_time_pref, last_weather_pref);
    }

    impl App {
        fn init(&mut self, el: &ActiveEventLoop) -> Result<()> {
            let attrs = Window::default_attributes().with_title("Earth Online").with_inner_size(PhysicalSize::new(W, H));
            let window = Arc::new(el.create_window(attrs)?);
            let opts = GpuOptions::default();
            let instance = GpuContext::create_instance(&opts);
            let surface = instance.create_surface(window.clone())?;
            let ctx = GpuContext::new(instance, Some(&surface), opts)?;
            let size = window.inner_size();
            let (config, display) = crate::display::Display::configure(&ctx, &surface, size, &self.args, crate::display::Overlay::Backdrop)?;
            let format = config.format;
            let (renderer, base) = make_renderer(&ctx, &mut self.world, &self.args, format, false)?;
            crate::perf_log::log_config("ui", &ctx, &self.args, &renderer);
            crate::perf_log::log_window("init", config.width, config.height, window.scale_factor(), 1, config.present_mode);
            let mut perf = crate::perf_log::LivePerfTracker::new(&ctx);
            perf.set_drs_active(renderer.look.drs_active());
            let targets = Targets::new(&ctx.device, config.width, config.height, format, 1);
            let models = ModelRuntime::start(&mut self.world, &self.args, base, self.cam.eye, self.process_start);
            let land = eo_data::LandCover::load(&self.world.paths).ok();
            let pois = crate::map_pois::build(&self.world.paths, &self.world.city);
            let mut ui = Ui::new(
                &ctx.device,
                &ctx.queue,
                Some(&self.world.paths.repo_root),
                self.settings_apply.then(eo_ui::settings::default_path).flatten(),
                Some(eo_ui::MapInputs { city: &self.world.city, tunnels: self.args.structures.is_some_and(|o| o.tunnels), land: land.as_ref(), pois: Some(&pois), backdrop_centre: crate::bench::spawn() }),
            );
            ui.set_context_hud(self.args.game.context_hud);
            ui.set_map_places(crate::map_pois::places_for_run(&self.world, &self.args)); // the places built this run (`--no-map-places`)
            let mut snap = eo_ui::settings::StartupSnapshot::from_settings(&ui.settings, ui.play_defaults);
            let sf = eo_render::look::shader_features();
            snap.tsr_compiled = sf.tsr;
            snap.drs_compiled = sf.drs;
            snap.ssaa_compiled = sf.ssaa;
            snap.metalfx_compiled = sf.metalfx || sf.tsr || sf.taa_polish;
            snap.metalfx_supported = eo_render::metalfx::supports_device(&ctx.device);
            ui.set_startup_snapshot(snap);
            crate::devlog::apply_stored_setting(&mut ui);
            self.last_time_pref = (ui.settings.features.time_of_day, ui.settings.features.live_sf_time);
            self.last_weather_pref = ui.settings.features.weather.clone();
            let props = crate::props::PropsRuntime::start(&self.world, &self.args);
            let mut audio = crate::audio::AudioRuntime::start(&self.world, eo_audio::Output::Device, &self.args); // audio
            audio.set_volume(&ui.settings);
            self.gfx = Some(Gfx { window, surface, config, display, ctx, renderer, targets, models, ui, props, audio, perf, devlogs_seq: 0 });
            eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "ui window ready screen=Title");
            Ok(())
        }

        fn grab(&self, on: bool) {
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
            let now = Instant::now();
            let dt = (now - self.last).as_secs_f32().min(0.1);
            self.last = now;
            let Some(g) = self.gfx.as_mut() else { return };
            let screen = g.ui.screen;
            if screen == Screen::Hud {
                let k = |c| self.keys.contains(&c);
                let mut speed = 6.0;
                if k(KeyCode::ShiftLeft) {
                    speed *= 4.0;
                }
                let (f, r) = (self.cam.forward(), self.cam.right());
                let mut m = Vec3::ZERO;
                if k(KeyCode::KeyW) {
                    m += f;
                }
                if k(KeyCode::KeyS) {
                    m -= f;
                }
                if k(KeyCode::KeyD) {
                    m += r;
                }
                if k(KeyCode::KeyA) {
                    m -= r;
                }
                m.y = 0.0;
                self.cam.eye += m.normalize_or_zero() * speed * dt;
                let g0 = self.world.elevation.ground(self.cam.eye.x as f64, self.cam.eye.z as f64) as f32;
                self.cam.eye.y = g0 + EYE_M;
            }
            g.ui.hud.player = [self.cam.eye.x, self.cam.eye.z];
            g.ui.hud.heading = self.cam.yaw;
            if let Some(since) = self.loading_since {
                let total = self.world.authored.buildings.len().max(1);
                let p = g.models.stats.resident as f32 / total as f32;
                g.ui.loading.progress = 0.1 + 0.9 * p.min(1.0);
                g.ui.loading.phase = "Building the city".into();
                g.ui.loading.detail = format!("{} of {} hand-built buildings resident.", g.models.stats.resident, total);
                if g.models.settled() || since.elapsed().as_secs_f32() > 20.0 {
                    self.loading_since = None;
                    g.ui.set_screen(Screen::Hud);
                }
            }
            let mut fg = g.perf.frame_begin(&g.ctx.device);
            if let Some(gpu_ms) = g.perf.take_last_gpu_ms() {
                g.renderer.observe_drs_gpu_ms(gpu_ms);
            }
            g.display.update(&g.ctx, &g.surface, &mut g.renderer, Some(&mut g.ui));
            let t_acq = Instant::now();
            let frame = match g.surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
                _ => {
                    g.surface.configure(&g.ctx.device, &g.config);
                    return;
                }
            };
            g.perf.note_present_wait(&mut fg, t_acq.elapsed().as_secs_f64() * 1e3);
            let view = frame.texture.create_view(&Default::default());
            let plain_format = g.config.format.remove_srgb_suffix();
            let ui_view = if g.config.view_formats.contains(&plain_format) {
                frame.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(plain_format), ..Default::default() })
            } else {
                frame.texture.create_view(&Default::default())
            };
            let ui_format = if g.config.view_formats.contains(&plain_format) { plain_format } else { g.config.format };
            let mut enc = g.ctx.device.create_command_encoder(&Default::default());
            let aspect = g.config.width as f32 / g.config.height.max(1) as f32;
            let render_cam = match g.ui.screen {
                Screen::Title if g.ui.title_view == TitleView::Settings => {
                    g.ui.set_live_scene_bg(true);
                    g.ui.set_scene_preview(true);
                    Some(avenue_canyon_camera(&self.world, "California Street", 37.7928, -122.3992, 2.8, 0.06, self.args.far, aspect))
                }
                Screen::Title | Screen::Loading => {
                    g.ui.set_live_scene_bg(true);
                    Some(title_skyline_camera(&self.world, self.args.far, aspect))
                }
                Screen::Hud | Screen::Pause => {
                    g.ui.set_live_scene_bg(false);
                    if g.ui.screen == Screen::Pause && g.ui.pause_tab == PauseTab::Settings {
                        g.ui.set_scene_preview(true);
                    }
                    Some(self.cam.clone())
                }
            };
            let mut eye_for_perf = self.cam.eye;
            if let Some(rcam) = render_cam {
                eye_for_perf = rcam.eye;
                g.models.set_camera(rcam.eye);
                let _ = g.models.pump(&g.ctx, &g.renderer, &self.world, &rcam);
                eo_render::hitch::timed(eo_render::hitch::Phase::PropsPump, || {
                    g.props.pump(&g.ctx, &g.renderer, &mut g.models.uploads, rcam.eye, None, dt as f64);
                });
                eo_render::hitch::timed(eo_render::hitch::Phase::CameraUpdate, || {
                    g.renderer.update(&g.ctx.queue, &rcam);
                });
                {
                    let ts = g.perf.gpu_ts_begin(&g.renderer, &fg);
                    eo_render::hitch::timed(eo_render::hitch::Phase::Encode, || {
                        g.renderer.encode(&mut enc, &view, None, &g.targets.depth, ts);
                    });
                }
                g.perf.gpu_ts_resolve(&mut enc, &g.renderer);
            }
            g.ui.set_time(self.clock.elapsed().as_secs_f64());
            crate::devlog::sync_ui(&mut g.ui, &mut g.devlogs_seq);
            let input = std::mem::take(&mut self.input);
            let event = g.ui.prepare(&g.ctx.device, &g.ctx.queue, &mut enc, g.config.width, g.config.height, &input);
            if g.ui.needs_backdrop_blur() && !(g.ui.screen == Screen::Pause && g.ui.pause_tab == PauseTab::Map) {
                g.ui.update_backdrop_from_texture(&g.ctx.device, &g.ctx.queue, &mut enc, &frame.texture, None);
            }
            g.ui.draw(&g.ctx.device, &mut enc, &ui_view, ui_format, None);
            if event == Some(Event::SettingsChanged) {
                crate::devlog::sync_from_ui_setting(g.ui.settings.player.devlogs);
                eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "settings changed devlogs={}", g.ui.settings.player.devlogs);
                g.audio.set_volume(&g.ui.settings); // audio
                if self.settings_apply {
                    apply_settings(
                        &self.raw,
                        &self.args,
                        &g.ui.settings,
                        &mut g.renderer,
                        &g.ctx.device,
                        &mut self.last_time_pref,
                        &mut self.last_weather_pref,
                    );
                    g.perf.set_drs_active(g.renderer.look.drs_active());
                }
            }
            let cues = g.ui.take_cues(); // audio
            g.audio.frame(crate::audio::FrameIn::interface(&self.cam, dt as f64, &g.renderer, &self.world.elevation, g.ui.screen, cues)); // audio
            let cb = eo_render::hitch::timed(eo_render::hitch::Phase::Finish, || enc.finish());
            eo_render::hitch::timed(eo_render::hitch::Phase::Submit, || {
                g.ctx.queue.submit([cb]);
            });
            g.window.pre_present_notify();
            g.perf.record_render_work(&g.renderer, &fg);
            g.ctx.queue.present(frame);
            g.perf.frame_end(&g.renderer, eye_for_perf, fg);
            self.input.mouse = input.mouse;
            match event {
                Some(Event::StartGame { .. }) => {
                    eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "screen -> Loading");
                    self.loading_since = Some(Instant::now());
                }
                Some(Event::Exit) => el.exit(),
                Some(Event::Resume) => {
                    eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "screen -> Hud (resumed)");
                    g.ui.set_screen(Screen::Hud);
                    g.ui.release_pause_map();
                    self.grab(true);
                }
                Some(Event::QuitToTitle) => {
                    eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "screen -> Title");
                    g.ui.set_screen(Screen::Title);
                    g.ui.release_pause_map();
                }
                _ => {}
            }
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
                            g.targets = Targets::new(&g.ctx.device, s.width, s.height, g.config.format, 1);
                            self.cam.aspect = s.width as f32 / s.height as f32;
                            crate::perf_log::log_window("resize", s.width, s.height, g.window.scale_factor(), 1, g.config.present_mode);
                        }
                    }
                }
                WindowEvent::CursorMoved { position, .. } => {
                    let p = [position.x as f32, position.y as f32];
                    if self.mouse_down {
                        if let Some(old) = self.input.mouse {
                            self.input.drag[0] += p[0] - old[0];
                            self.input.drag[1] += p[1] - old[1];
                        }
                        self.input.held = true;
                    }
                    self.input.mouse = Some(p);
                }
                WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                    self.mouse_down = state == ElementState::Pressed;
                    if self.mouse_down {
                        self.input.click = true;
                    }
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    self.input.wheel += match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => (p.y / 40.0) as f32,
                    };
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    let PhysicalKey::Code(code) = event.physical_key else { return };
                    if event.state == ElementState::Released {
                        self.keys.remove(&code);
                        return;
                    }
                    self.keys.insert(code);
                    let shift = self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight);
                    if !event.repeat && crate::devlog::handle_hotkey(code, shift, self.gfx.as_mut().map(|g| &mut g.ui)) {
                        return;
                    }
                    let screen = self.gfx.as_ref().map(|g| g.ui.screen);
                    if code == KeyCode::Escape && screen == Some(Screen::Hud) {
                        if let Some(g) = self.gfx.as_mut() {
                            g.ui.set_screen(Screen::Pause);
                            eo_render::devlog_msg!(eo_render::devlog::Channel::Ui, eo_render::devlog::Level::Info, "screen -> Pause");
                        }
                        self.grab(false);
                        return;
                    }
                    self.input.keys |= match code {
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
                }
                WindowEvent::RedrawRequested => self.redraw(el),
                _ => {}
            }
        }

        fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
            if let DeviceEvent::MouseMotion { delta } = event {
                if self.gfx.as_ref().is_some_and(|g| g.ui.screen == Screen::Hud) {
                    let s = self.gfx.as_ref().map(|g| g.ui.settings.input.clone()).unwrap_or_default();
                    // MOUSE_LOOK_BASE (rad/px) times the player's sensitivity.
                    self.cam.yaw += delta.0 as f32 * 0.00235 * s.look_x as f32;
                    let inv = if s.invert_y { -1.0 } else { 1.0 };
                    self.cam.pitch = (self.cam.pitch - delta.1 as f32 * 0.002 * s.look_y as f32 * inv).clamp(-1.4, 1.4);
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
mod tests {
    use super::*;
    use crate::quality::Quality;
    use eo_render::look::LookOptions;
    use eo_structures::StructureOptions;
    use eo_ui::settings::Settings;

    fn line(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn slip_warning_follows_grounded_tyres_in_both_directions() {
        for sign in [-1.0, 1.0] {
            let mut wheel = eo_player::vehicle::WheelTelemetry { on_ground: true, ..Default::default() };
            assert!(!slip_warning(&wheel, true));
            wheel.lateral_slide_mps = 3.0 * sign;
            assert!(slip_warning(&wheel, true));
            assert!(!slip_warning(&wheel, false));
            wheel.slip_mps = 3.0 * sign;
            assert!(slip_warning(&wheel, false));
            wheel.on_ground = false;
            assert!(!slip_warning(&wheel, true));
        }
    }

    fn args(v: &[&str], stored: Option<&Settings>) -> Args {
        Flags::parse_with(&line(v), stored).unwrap_or_else(|e| panic!("{v:?}: {e:#}")).args
    }

    /// `--no-live-data` (eo-data `tables`, read by that crate) parses with `--ui`.
    #[test]
    fn only_closing_a_screen_is_taken_while_paused() {
        let patch = |v: serde_json::Value| serde_json::from_value::<std::collections::BTreeMap<String, serde_json::Value>>(v).unwrap();
        assert!(closes_a_screen(&patch(serde_json::json!({"at.world": {"car/screen.open": 0}}))));
        assert!(!closes_a_screen(&patch(serde_json::json!({"at.world": {"car/screen.open": 1}}))));
        assert!(!closes_a_screen(&patch(serde_json::json!({"at.world": {"car/screen.open": 0, "car/lamps.head": 3}}))));
        assert!(!closes_a_screen(&patch(serde_json::json!({"hour": 3.0}))));
        assert!(!closes_a_screen(&patch(serde_json::json!({"at.world": {"car/screen.open": 0}, "hour": 3.0}))));
    }

    #[test]
    fn a_tools_screen_closes_itself_and_a_players_never() {
        let mut m = Menus { value: -1.0, until: None };
        // the tool opens the map for the default time
        assert_eq!(m.step(0.0, "play", Some((1.0, TOOL_SCREEN_S)), false), Some(ScreenDo::Open(eo_ui::PauseTab::Map)));
        assert_eq!(m.opened_by("map"), Some("tool"));
        assert_eq!(m.step(TOOL_SCREEN_S - 0.1, "map", None, false), None);
        assert_eq!(m.step(TOOL_SCREEN_S, "map", None, false), Some(ScreenDo::Close));
        // the player opens one: hours pass and it stays
        assert_eq!(m.step(100.0, "play", None, false), None);
        assert_eq!(m.step(101.0, "map", None, false), None);
        assert_eq!(m.opened_by("map"), Some("player"));
        assert_eq!(m.step(100_000.0, "map", None, false), None);
        assert_eq!(m.step(100_001.0, "photo", None, false), None);
        // a tool's own time, and the player closing early frees the next one
        assert_eq!(m.step(200.0, "play", Some((0.0, 60.0)), false), None);
        assert_eq!(m.step(201.0, "play", Some((2.0, 5.0)), false), Some(ScreenDo::Open(eo_ui::PauseTab::Settings)));
        assert_eq!(m.step(202.0, "play", None, false), None);
        assert_eq!(m.step(300.0, "settings", None, false), None, "the player's, not the tool's");
    }

    #[test]
    fn every_screen_closes_on_request_while_frozen() {
        for shown in ["map", "settings", "pause", "photo", "kiosk"] {
            let mut m = Menus { value: 0.0, until: None };
            // the request works though the row already reads 0 (the player opened the screen)
            assert_eq!(m.step(1.0, shown, None, true), Some(ScreenDo::Close), "{shown}");
            assert_eq!(m.step(2.0, "play", None, false), None);
        }
        for (value, tab) in [(1.0, eo_ui::PauseTab::Map), (2.0, eo_ui::PauseTab::Settings)] {
            let mut m = Menus { value: 0.0, until: None };
            assert_eq!(m.step(0.0, "play", Some((value, 60.0)), false), Some(ScreenDo::Open(tab)));
            let shown = shown_screen(true, false, false, Some(tab));
            assert_eq!(m.step(1.0, shown, Some((0.0, 60.0)), false), Some(ScreenDo::Close));
        }
        assert_eq!(shown_screen(true, true, false, None), "photo");
        assert_eq!(shown_screen(false, false, false, None), "play");
    }

    #[test]
    fn the_live_data_kill_switch_parses() {
        assert!(Flags::parse_with(&line(&[eo_data::tables::NO_LIVE_DATA_SWITCH]), None).is_ok());
    }

    #[test]
    fn lumen_software_gi_survives_pause_settings_without_enabling_ray_pipelines() {
        use eo_render::look::{ShaderFeatures, with_shader_features};
        let mut off = args(&["--ui", "--rt-gi", "--no-rt-gi"], None).look;
        off.lighting.ambient_volume = 1;
        assert!(!off.lighting.rt_gi);
        off.lighting.pt_reference = false;
        off.lighting.rt_reflect = false;
        off.glass_rt = false;
        off.rt_shadows = false;
        off.restir_di = false;
        let compiled = ShaderFeatures::of(&off, false, false, false);
        let mut on = off;
        on.lighting.rt_gi = true;
        on.lighting.pt_reference = true;
        on.lighting.rt_reflect = true;
        on.glass_rt = true;
        on.rt_shadows = true;
        on.restir_di = true;
        let requested = |l: &LookOptions| [
            l.lighting.rt_gi, l.lighting.pt_reference, l.lighting.rt_reflect, l.glass_rt, l.rt_shadows, l.restir_di,
        ];
        let mut edited = on;
        edited.shadows = !on.shadows;
        with_shader_features(compiled, || {
            let device = wgpu::Features::empty();
            let live = live_look_on_device(&on, &edited, device);
            assert_eq!(live.shadows, edited.shadows);
            assert_eq!(live.lighting.ambient_volume, 1);
            assert_eq!(requested(&live), [true; 6]);
            let shaders = eo_render::look::shader_features();
            assert_eq!([shaders.rt_gi, shaders.pt_reference, shaders.rt_reflect, shaders.glass_rt, shaders.rt_shadows, shaders.restir_di], [false; 6]);
            for (launch, wanted) in [(&off, &on), (&on, &off)] {
                assert_eq!(requested(&live_look_on_device(launch, wanted, device)), [false; 6]);
            }
            edited.lighting.ambient_volume = 0;
            assert_eq!(live_look_on_device(&on, &edited, device).lighting.ambient_volume, 0);
            let capable = live_look_on_device(&on, &on, wgpu::Features::EXPERIMENTAL_RAY_QUERY);
            assert!(!capable.lighting.rt_gi, "a query-capable device still needs compiled GI");
        });
    }

    fn check_launch_switch(enable: &str, disable: &str, enabled: fn(&LookOptions) -> bool) {
        let on = args(&["--ui", "--quality", "high", "--cine-camera", enable], None).look;
        let off = args(&["--ui", "--quality", "high", "--cine-camera", enable, disable], None).look;
        assert!(enabled(&on) && !enabled(&off));
        for (start, wanted) in [(on, off), (off, on)] {
            let features = eo_render::look::ShaderFeatures::of(&start, false, false, false);
            let live = eo_render::look::with_shader_features(features, || live_look(&start, &wanted));
            assert_eq!(enabled(&live), enabled(&start));
        }
    }

    #[test]
    fn anamorphic_follows_the_launch_switch_across_live_settings() {
        check_launch_switch("--anamorphic", "--no-anamorphic", |l| l.anamorphic);
    }

    #[test]
    fn cinematic_reflections_follow_the_launch_switch_across_live_settings() {
        check_launch_switch("--cinematic-reflections", "--no-cinematic-reflections", |l| l.cinematic_reflections);
    }

    #[test]
    fn water_profiles_follow_the_launch_switch() {
        assert!(args(&["--water-profiles"], None).look.water_profiles);
        assert!(!args(&["--water-profiles", "--no-water-profiles"], None).look.water_profiles);
    }

    #[test]
    fn clear_water_follows_the_launch_switch() {
        assert!(args(&["--clear-water"], None).look.clear_water);
        assert!(!args(&["--clear-water", "--no-clear-water"], None).look.clear_water);
    }

    #[test]
    fn water_waves_follow_the_launch_switch() {
        assert!(args(&["--water-waves"], None).look.water_waves);
        assert!(!args(&["--water-waves", "--no-water-waves"], None).look.water_waves);
    }

    #[test]
    fn palace_switches_parse_in_the_ui() {
        for flag in ["--no-palace-of-fine-arts", "--no-palace-cache", "--palace-cinematic", "--no-palace-cinematic", "--palace-garden", "--no-palace-garden", "--palace-event-hall", "--no-palace-event-hall", "--no-palace-approach", "--palace-verge", "--no-palace-verge", "--palace-lawn-layers", "--no-palace-lawn-layers", "--palace-turf-cover", "--no-palace-turf-cover", "--cinematic-surfaces", "--no-cinematic-surfaces"] {
            Flags::parse_with(&line(&[flag]), None).unwrap();
        }
    }

    /// `Args` has no PartialEq; its Debug form names every field and value.
    fn same(a: &Args, b: &Args) -> bool {
        format!("{a:?}") == format!("{b:?}")
    }

    fn dbg(l: &LookOptions) -> String {
        format!("{l:?}")
    }

    /// A stored record: the default's, with these three rows.
    fn stored(tier: &str, shadows: &str, roads: &str) -> Settings {
        let mut s = Settings::default();
        s.performance.lighting = tier.into();
        s.performance.shadows = shadows.into();
        s.world.structures = roads.into();
        s
    }

    #[test]
    fn a_fresh_install_changes_nothing() {
        let d = Settings::default();
        for v in [&["--ui"][..], &["--ui", "--no-kit"], &["--ui", "--quality", "high"]] {
            assert!(same(&args(v, Some(&d)), &args(v, None)), "{v:?}");
        }
        assert_eq!(args(&["--ui"], Some(&d)).quality, Quality::Medium);
    }

    #[test]
    fn the_stored_tier_expands_as_quality_does() {
        for q in Quality::ALL {
            let a = args(&["--ui"], Some(&stored(q.name(), "on", "off")));
            assert_eq!(a.quality, q);
            assert!(same(&a, &args(&["--ui", "--quality", q.name()], None)), "{q:?}");
        }
        // each preset: its tier, its render scale when < 1.0, its AA override over CLI `medium`,
        // and Low's "Sun shadows" off as `--no-shadows`.
        for p in eo_ui::settings::presets() {
            let mut s = Settings::default();
            s.performance.apply_preset(p.key);
            let mut want: Vec<String> = vec!["--ui".into(), "--quality".into(), p.fields.lighting.clone()];
            if p.fields.shadows == "off" {
                want.push("--no-shadows".into());
            }
            if (p.fields.resolution_scale - 1.0).abs() > 1e-4 {
                want.push("--render-scale".into());
                want.push(format!("{:.2}", p.fields.resolution_scale));
            }
            if p.fields.lighting == "medium" && p.fields.antialiasing == "tsr" {
                want.push("--tsr".into());
            }
            let refs: Vec<&str> = want.iter().map(String::as_str).collect();
            assert!(same(&args(&["--ui"], Some(&s)), &args(&refs, None)), "{}", p.key);
        }
        let off = args(&["--ui"], Some(&stored("medium", "off", "off")));
        assert!(!off.look.shadows);
        assert!(same(&off, &args(&["--ui", "--no-shadows"], None)));
        assert!(args(&["--ui"], Some(&stored("medium", "on", "off"))).look.shadows);
    }

    #[test]
    fn a_switch_on_the_line_wins_over_the_stored_settings() {
        let hyper = stored("hyper", "on", "tunnels");
        // the line's `--quality`, wherever it stands.
        assert_eq!(args(&["--ui", "--quality", "low"], Some(&hyper)).quality, Quality::Low);
        assert!(same(&args(&["--quality", "medium", "--ui"], Some(&stored("hyper", "on", "off"))), &args(&["--ui"], None)));
        // a feature's own switch over the stored tier; the rest of the tier stays.
        for v in [&["--ui", "--no-grime", "--far-shadows", "1"][..], &["--no-grime", "--ui", "--far-shadows", "1"]] {
            let a = args(v, Some(&hyper));
            assert_eq!((a.quality, a.look.grime, a.look.lighting.far_shadows, a.look.lighting.lit_fog, a.facade_clutter), (Quality::Hyper, 0, 1, 2, 2), "{v:?}");
        }
        assert_eq!(args(&["--ui", "--no-facade-clutter"], Some(&hyper)).facade_clutter, 0);
        // the roads: the line's last word.
        assert_eq!(args(&["--ui", "--no-structures"], Some(&hyper)).structures, None);
        assert_eq!(args(&["--ui", "--no-tunnels"], Some(&hyper)).structures, Some(StructureOptions { tunnels: false }));
        assert_eq!(args(&["--ui", "--structures", "--tunnels"], Some(&stored("medium", "on", "off"))).structures, Some(StructureOptions { tunnels: true }));
    }

    #[test]
    fn the_roads_row_is_the_world_switches_and_nothing_else() {
        for (roads, want) in [("off", None), ("on", Some(false)), ("tunnels", Some(true))] {
            let a = args(&["--ui"], Some(&stored("medium", "on", roads)));
            assert_eq!(a.structures.as_ref().map(|s| s.tunnels), want, "{roads}");
            let mut b = a.clone();
            b.structures = None;
            assert!(same(&b, &args(&["--ui"], None)), "{roads}: nothing else moves");
        }
        // no tier sets the roads.
        for q in Quality::ALL {
            assert_eq!(args(&["--ui"], Some(&stored(q.name(), "on", "off"))).structures, None);
        }
    }

    #[test]
    fn only_the_window_reads_the_settings_file() {
        let apply = |v: &[&str]| Flags::parse_with(&line(v), None).unwrap().apply;
        assert!(apply(&["--ui"]));
        assert!(!apply(&["--ui", "--no-settings-apply"]));
        assert!(!apply(&["--capture-ui", "settings"]));
        assert!(!apply(&["--ui", "--capture-ui", "all"]));
        assert!(!apply(&["--ui-bench"]));
    }

    #[test]
    fn a_change_in_the_menu_applies_live_where_the_feature_allows() {
        let look = |q: &str| args(&["--ui", "--quality", q], None).look;
        // the same options: nothing moves.
        for q in Quality::ALL {
            assert_eq!(dbg(&live_look(&look(q.name()), &look(q.name()))), dbg(&look(q.name())), "{q:?}");
        }
        let (m, hi, h) = (look("medium"), look("high"), look("hyper"));
        // started at medium, Hyper real chosen: the live features take hyper's values ...
        let l = live_look(&m, &h);
        assert_eq!((l.shadow_map, l.sky.quality, l.shadow_slope_bias, l.photo_finish), (h.shadow_map, h.sky.quality, true, 2));
        let g = l.lighting;
        assert_eq!((g.cascade_blend, g.light_shadows, g.light_shadow_moving, g.headlight_shadows, g.lit_fog, g.smooth_time), (true, 3, true, 8, 2, true));
        // ... what is placed at start waits (medium's own: its grime, since medium is the street look), and what is attached at start stays off.
        assert_eq!((l.grime, l.street_life, l.sky.shop_light), (m.grime, 0, 0));
        assert_eq!(m.grime, 1);
        assert_eq!((g.far_shadows, g.ambient_volume, g.probe_grid, g.ground_bounce), (0, 0, 0, false));
        // started at hyper, medium chosen: medium's frame but for what is placed/created at start; the attached go off.
        let l = live_look(&h, &m);
        assert_eq!((l.grime, l.street_life, l.sky.shop_light, l.aniso_16x), (2, 2, 2, true));
        let mut rest = l;
        (rest.grime, rest.street_life, rest.sky.shop_light, rest.aniso_16x) = (m.grime, m.street_life, m.sky.shop_light, m.aniso_16x);
        assert_eq!(dbg(&rest), dbg(&m));
        // started at high, Hyper real chosen: the attached keep the level they were attached at
        // (the probe grid is hyper's alone, stage T2: not attached at high, it stays off).
        let g = live_look(&hi, &h).lighting;
        assert_eq!((g.far_shadows, g.ambient_volume, g.probe_grid, g.ground_bounce), (1, 1, 0, true));
        let g = live_look(&look("high"), &look("high")).lighting;
        assert_eq!(g.probe_grid, 0);
        // "Sun shadows" off and on again at once.
        let off = args(&["--ui"], Some(&stored("high", "off", "off"))).look;
        assert!(!live_look(&hi, &off).shadows);
        assert!(live_look(&off, &hi).shadows);
    }

    #[test]
    fn signal_controls_keep_the_same_hardware_across_launchers_and_saved_settings() {
        crate::switch_census::isolated_test(
            "ui::tests::signal_controls_keep_the_same_hardware_across_launchers_and_saved_settings",
            verify_signal_controls,
        );
    }

    fn verify_signal_controls() {
        use eo_render::props;
        let hardware = |a: &Args, on: bool| {
            let p = &a.props2;
            for selected in [p.signal_models, p.signal_poles, p.arm_rise, p.arm_name_signs,
                p.push_buttons, p.cabinet_model, p.pull_boxes, p.sign_models, p.sign_channels] {
                assert_eq!(selected, on);
            }
        };
        for (flag, on) in [("--no-signals", false), ("--signals", true)] {
            let mut saved = Settings::default();
            saved.features.signals_furniture = Some(!on);
            let menu = args(&["--ui", flag], Some(&saved));
            hardware(&menu, on);
            assert_eq!(menu.look.sky.signal_spill, on);
            hardware(&crate::parse_args_from(&line(&["--play-look", flag])).unwrap(), on);
            hardware(&crate::net::parse_args_for_test(&line(&["--connect", "local", flag])).unwrap(), on);
            let mut play = crate::play::parse_play_for_test(&line(&["--play", flag])).unwrap();
            apply_play_settings(&saved, &line(&["--play", flag]), &mut play);
            hardware(&play, on);
            let saved_only = args(&["--ui"], Some(&saved));
            hardware(&saved_only, !on);
            assert_eq!(saved_only.look.sky.signal_spill, !on);
            saved_only.install_signals();
            let _other = crate::parse_args_from(&line(&["--play-look", flag])).unwrap();
            assert_eq!(eo_props::signal_models::active().is_some(), !on);
            for value in [props::signal_chroma(), props::signal_unlit(), props::signal_hold_all(),
                props::signal_unlit_look(), props::signal_bounce(), props::signal_light()] {
                assert_eq!(value, !on, "another parser changed the installed optics");
            }
        }
        let mut saved = Settings::default();
        saved.features.signals_furniture = Some(true);
        let line_overrides = args(&["--ui", "--no-signal-light", "--no-signal-spill",
            "--no-wall-meter-model", "--no-surveyed-furniture"], Some(&saved));
        hardware(&line_overrides, true);
        line_overrides.install_signals();
        assert!(eo_props::signal_models::active().is_some() && !props::signal_light());
        assert!(!line_overrides.props2.signal_light && !line_overrides.look.sky.signal_spill);
        assert!(!line_overrides.props2.wall_meter_model && !line_overrides.props2.surveyed_furniture);
        let old = args(&["--ui", "--no-props2"], Some(&saved));
        assert!(!old.props2.signal_models && !old.props2.signal_poles && !old.props2.sign_models);
    }

    #[test]
    fn feature_settings_expand_under_cli_flags_and_never_affect_fresh_play() {
        // Max Cinematic preset turns on photoreal groups + tunnels, never Metal-caution flags.
        let mut s = Settings::default();
        s.apply_feature_preset("maxCinematic");
        s.features.time_of_day = Some(17.5);
        s.features.weather = Some("rain".into());
        let a = args(&["--ui"], Some(&s));
        assert_eq!(a.quality, Quality::Hyper);
        assert_eq!(a.structures, Some(StructureOptions { tunnels: true }));
        assert_eq!(a.time_of_day, 17.5);
        assert_eq!(a.look.sky.weather, eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Rain));
        assert!(a.look.soft_shadows && a.look.screen_gi && a.look.sky.volumetric_clouds && a.look.sky.weather_fx);
        assert!(a.look.sky.wet_surfaces && a.look.sky.night_photometry && a.look.sky.cine_camera);
        assert!(a.beaver_house && a.house_photo && a.underwater_habitats && a.landmark_access);
        assert!(!a.look.lighting.rt_gi && !a.look.lighting.rt_reflect && a.look.car_lamps == 0 && a.look.car_wet == 0);

        // Explicit CLI flags always beat stored feature settings.
        let overridden = args(&["--ui", "--time-of-day", "8", "--weather", "fog", "--no-volumetric-clouds", "--no-structures"], Some(&s));
        assert_eq!(overridden.time_of_day, 8.0);
        assert_eq!(overridden.look.sky.weather, eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Fog));
        assert!(!overridden.look.sky.volumetric_clouds);
        assert_eq!(overridden.structures, None);

        // Fresh default settings never downgrade interactive `--play` args.
        let mut play_args = args(&["--ui", "--quality", "high", "--structures", "--tunnels"], None);
        let before = format!("{play_args:?}");
        apply_play_settings(&Settings::default(), &line(&["--play"]), &mut play_args);
        assert_eq!(format!("{play_args:?}"), before);
    }

    #[test]
    fn saved_street_trees_disable_inserted_walk_room_but_preserve_explicit_choices() {
        crate::switch_census::isolated_test("ui::tests::saved_street_trees_disable_inserted_walk_room_but_preserve_explicit_choices", || {
            for preset in [None, Some("low"), Some("medium"), Some("high"), Some("hyper"), Some("maxCinematic")] {
                let mut saved = Settings::default();
                if let Some(tier) = preset {
                    saved.apply_feature_preset(tier);
                }
                saved.features.street_trees = Some(false);
                let trees = |words: &[&str], in_play: bool| {
                    let raw = crate::measured::completed(&line(words)).unwrap();
                    let mut args = crate::play::parse_play_for_test(&raw).unwrap();
                    if in_play {
                        apply_play_settings(&saved, &raw, &mut args);
                    } else {
                        apply_feature_overrides(&saved, &raw, &mut args, true);
                    }
                    let p = args.props2;
                    (p.tree_keep, p.inventory_trees, p.tree_walk_room)
                };
                // A settings preview respects a stored override below the explicit switches.
                let walk_room = |words: &[&str]| trees(words, false).2;
                assert!(!walk_room(&["--play"]));
                assert!(walk_room(&["--play", "--tree-walk-room"]));
                assert!(walk_room(&["--play", "--street-trees"]));
                assert!(!walk_room(&["--play", "--street-trees", "--no-tree-walk-room"]));
                assert_eq!(trees(&["--play"], false), (false, false, false), "{preset:?}");
                // Older presets wrote false without a player choice. They cannot change the play map.
                let play = |words: &[&str]| trees(words, true);
                assert_eq!(play(&["--play"]), (true, true, true), "{preset:?}");
                assert_eq!(play(&["--play", "--no-street-trees"]), (false, false, false), "{preset:?}");
                assert_eq!(play(&["--play", "--no-tree-walk-room"]), (true, true, false), "{preset:?}");
                assert_eq!(play(&["--play", "--no-tree-walk-room", "--tree-walk-room"]), (true, true, true));
                assert_eq!(saved.features.street_trees, Some(false));
            }
        });
    }

    #[test]
    fn saved_graphics_keep_explicit_building_layers_and_quality_choices() {
        use eo_render::look::*;
        crate::switch_census::isolated_test("ui::tests::saved_graphics_keep_explicit_building_layers_and_quality_choices", || {
            let mut saved = Settings::default();
            saved.apply_feature_preset("maxCinematic");
            let play = |settings: &Settings, flags: &[&str]| {
                let mut raw = line(&["--play"]);
                raw.extend(line(flags));
                let mut a = crate::play::parse_play_for_test(&raw).unwrap();
                apply_play_settings(settings, &raw, &mut a);
                a
            };
            let plain = play(&saved, &["--no-aaa-buildings", "--no-kit-detail", "--no-facade-clutter", "--no-rt-gi"]);
            assert_eq!(plain.quality, Quality::Hyper);
            assert_eq!(plain.look.aaa_buildings, 0);
            assert!(!plain.kit_detail && plain.facade_clutter == 0 && !plain.look.lighting.rt_gi);
            saved.features.aaa_buildings = Some(true);
            for (off, bit) in [
                ("--no-skyline-aerial", AAA_AERIAL), ("--no-skyline-bounce", AAA_BOUNCE),
                ("--no-skyline-brdf", AAA_BRDF), ("--no-skyline-detail", AAA_DETAIL),
                ("--no-skyline-field", AAA_SKYLINE_FIELD), ("--no-building-clouds", AAA_CLOUD_REFL),
                ("--no-night-indigo", AAA_NIGHT_INDIGO), ("--no-leaf-tint", AAA_LEAF_TINT),
                ("--no-leaf-sky-wrap", AAA_LEAF_SKY_WRAP),
            ] {
                for a in [play(&saved, &[off]), args(&["--ui", off], Some(&saved))] {
                    assert_eq!(a.look.aaa_buildings, AAA_ALL & !bit, "{off}");
                    assert_eq!(a.look.sky.aaa_aerial, bit != AAA_AERIAL, "{off}");
                }
            }
            saved.features.aaa_buildings = Some(false);
            let a = play(&saved, &["--skyline-brdf", "--no-shade-fill", "--leaf-palette"]);
            assert_eq!(a.look.aaa_buildings, AAA_BRDF | AAA_NIGHT_INDIGO | AAA_LEAF_PALETTE);
            assert!(!a.look.sky.aaa_aerial && !a.kit_detail && a.facade_clutter == 0);
        });
    }

    #[test]
    fn metahuman_crowd_survives_saved_play_settings() {
        let mut saved = Settings::default();
        saved.apply_feature_preset("maxCinematic");
        let raw = line(&["--play", "--resident-seed", "17", "--metahuman-crowd", "local",
                        "--metahuman-actor", "cast", "--metahuman-fit", "fit"]);
        let mut play = crate::play::parse_play_for_test(&raw).unwrap();
        let original = play.clone();
        apply_play_settings(&saved, &raw, &mut play);
        assert_eq!(play.quality, Quality::Hyper);
        assert_eq!(play.metahuman_crowd, Some(crate::quality::ActorSource::Directory("local".into())));
        assert_eq!(play.metahuman_actor, original.metahuman_actor);
        assert_eq!(play.metahuman_fit, original.metahuman_fit);
        assert_eq!(play.npc, original.npc);
    }

    #[test]
    fn metahuman_actor_survives_saved_play_settings() {
        let mut saved = Settings::default();
        saved.apply_feature_preset("maxCinematic");
        for (flags, enabled) in [
            (vec!["--play", "--metahuman-actor", "cast"], true),
            (vec!["--play", "--no-metahuman-actor", "--metahuman-actor", "cast"], true),
            (vec!["--play", "--metahuman-actor", "cast", "--no-metahuman-actor"], false),
        ] {
            let raw = line(&flags);
            let mut play = crate::play::parse_play_for_test(&raw).unwrap();
            let initial = play.npc;
            apply_play_settings(&saved, &raw, &mut play);
            assert_eq!(play.quality, Quality::Hyper);
            assert_eq!(play.npc, initial);
            assert_eq!(play.metahuman_actor, enabled.then(|| crate::quality::ActorSource::Directory("cast".into())));
            assert_eq!(play.npc.resident_seed, 42);
        }
    }

    #[test]
    fn chinatown_switch_parses_in_ui() {
        args(&["--ui", "--no-chinatown"], None);
    }

    #[test]
    fn scene_tonemap_in_the_ui_respects_the_last_switch() {
        assert!(args(&["--ui", "--scene-tonemap"], None).look.scene_tonemap);
        assert!(!args(&["--ui", "--scene-tonemap", "--no-scene-tonemap"], None).look.scene_tonemap);
    }

    #[test]
    fn neutral_sun_key_in_the_ui_respects_the_last_switch() {
        assert!(!args(&["--ui"], None).look.neutral_sun_key);
        assert!(args(&["--ui", "--neutral-sun-key"], None).look.neutral_sun_key);
        assert!(!args(&["--ui", "--neutral-sun-key", "--no-neutral-sun-key"], None).look.neutral_sun_key);
        assert!(args(&["--ui", "--no-neutral-sun-key", "--neutral-sun-key"], None).look.neutral_sun_key);
    }

    #[test]
    fn natural_grade_in_the_ui_respects_the_last_switch() {
        assert!(args(&["--ui", "--natural-grade"], None).look.natural_grade);
        assert!(!args(&["--ui", "--natural-grade", "--no-natural-grade"], None).look.natural_grade);
    }

    #[test]
    fn the_kit_look_switches_parse_with_ui() {
        // `--stucco-variety` / `--wall-palette-v2` / `--stucco-storey-heights` / `--real-doors` /
        // `--front-walk-floor` / `--row-front-floor` / `--front-yards` (main.rs kit_look_switch);
        // these forms leave the process-wide switches at their default for the other tests
        let base = args(&["--ui"], None);
        assert!(same(&args(&["--ui", "--no-stucco-variety", "--no-wall-palette-v2", "--stucco-storey-heights", "--real-doors", "--front-walk-floor", "--row-front-floor", "--front-yards"], None), &base));
    }

    /// (`--grade-retune`) the `--ui` line takes it and its `--no-` form; off by default.
    #[test]
    fn the_ui_line_takes_the_grade_retune() {
        assert!(!args(&["--ui"], None).look.grade_retune);
        assert!(args(&["--ui", "--grade-retune"], None).look.grade_retune);
        assert!(!args(&["--ui", "--grade-retune", "--no-grade-retune"], None).look.grade_retune);
    }

    #[test]
    fn night_photometry_toggle_off_resets_lit_fog_and_ui_takes_volumetrics_switches() {
        let mut s = Settings::default();
        s.performance.lighting = "high".into();
        s.features.night_photometry = Some(false);
        let off = args(&["--ui"], Some(&s));
        assert!(!off.look.sky.night_photometry);
        assert_eq!(off.look.sky.shop_light, 0);
        assert_eq!(off.look.lighting.lit_fog, 0, "toggling night_photometry OFF must reset lit_fog");
        // Explicit CLI `--lit-fog` still beats stored toggle OFF.
        let cli_wins = args(&["--ui", "--lit-fog", "2"], Some(&s));
        assert_eq!(cli_wins.look.lighting.lit_fog, 2);
        // `--ui` accepts `--weather marine` and all volumetric switches.
        let marine = args(&["--ui", "--weather", "marine", "--god-rays", "--marine-fog", "--fog", "--shafts"], None);
        assert_eq!(marine.look.sky.weather, eo_render::sky::WeatherMode::Preset(eo_sky::Kind::Marine));
        assert!(marine.look.sky.god_rays && marine.look.sky.marine_fog && marine.look.sky.fog && marine.look.sky.shafts);
    }

    #[test]
    fn pillar_5_ui_render_scale_dof_and_motion_blur_wire_live() {
        // Dragging Render Scale on a fresh install applies immediately without touching medium defaults when at 100%.
        let mut s = Settings::default();
        s.performance.lighting = "high".into();
        s.performance.resolution_scale = 0.75;
        let scaled = args(&["--ui"], Some(&s));
        assert!((scaled.look.sky.render_scale - 0.75).abs() < 1e-6);
        assert!(scaled.look.sky.dof && scaled.look.sky.motion_blur);

        // Explicit CLI `--no-taau` / `--render-scale` beats stored slider.
        let cli_native = args(&["--ui", "--no-taau"], Some(&s));
        assert!((cli_native.look.sky.render_scale - 1.0).abs() < 1e-6);
        let cli_65 = args(&["--ui", "--render-scale", "0.65"], Some(&s));
        assert!((cli_65.look.sky.render_scale - 0.65).abs() < 1e-6);

        // Stored DoF & Motion Blur toggles override tier, while explicit CLI beats stored toggles.
        s.features.dof = Some(false);
        s.features.motion_blur = Some(false);
        let toggled = args(&["--ui"], Some(&s));
        assert!(!toggled.look.sky.dof && !toggled.look.sky.motion_blur);
        let cli_dof = args(&["--ui", "--dof", "--motion-blur"], Some(&s));
        assert!(cli_dof.look.sky.dof && cli_dof.look.sky.motion_blur);

        // `internal_resolution` / `player.resolution` caps scale cleanly relative to output height.
        let mut cap = Settings::default();
        cap.player.resolution = "1280x720".into();
        assert!((effective_render_scale(&cap, 1080) - (720.0 / 1080.0)).abs() < 1e-4);
        assert!((effective_render_scale(&cap, 720) - 1.0).abs() < 1e-6);

        // `live_look` allows live Render Scale, DoF & Motion Blur updates when started on `high`,
        // while keeping `medium` startups at 1.0 / OFF (compiled out).
        let hi = args(&["--ui", "--quality", "high"], None).look;
        let med = args(&["--ui", "--quality", "medium"], None).look;
        let live_hi = live_look(&hi, &toggled.look);
        assert!((live_hi.sky.render_scale - 0.75).abs() < 1e-6);
        assert!(!live_hi.sky.dof && !live_hi.sky.motion_blur);
        let live_med = live_look(&med, &scaled.look);
        assert!((live_med.sky.render_scale - 1.0).abs() < 1e-6);
        assert!(!live_med.sky.dof && !live_med.sky.motion_blur);
        assert!(!live_med.sky.tsr && live_med.sky.drs_target_fps == 0.0);

        // Settings Anti-Aliasing (`tsr`/`taa`/`off`) & Dynamic Resolution (`off`/`60`..`120`) wire cleanly with CLI precedence.
        let mut aa = Settings::default();
        aa.performance.lighting = "high".into();
        aa.features.preset = Some("custom".into());
        aa.performance.antialiasing = "taa".into();
        let aa_taa = args(&["--ui"], Some(&aa));
        assert!(aa_taa.look.sky.taa && !aa_taa.look.sky.tsr);
        aa.performance.antialiasing = "off".into();
        let aa_off = args(&["--ui"], Some(&aa));
        assert!(!aa_off.look.sky.taa && !aa_off.look.sky.tsr);
        aa.performance.antialiasing = "tsr".into();
        aa.performance.dynamic_res = "90".into();
        let aa_tsr_drs = args(&["--ui"], Some(&aa));
        assert!(aa_tsr_drs.look.sky.taa && aa_tsr_drs.look.sky.tsr);
        assert!((aa_tsr_drs.look.sky.drs_target_fps - 90.0).abs() < 1e-6);
        // Explicit CLI `--no-tsr` & `--no-dynamic-res` beat stored Settings.
        let cli_off = args(&["--ui", "--no-tsr", "--no-dynamic-res"], Some(&aa));
        assert!(!cli_off.look.sky.tsr && cli_off.look.sky.drs_target_fps == 0.0);
        // `live_look` toggles TSR and DRS live when started on `high` (TSR pre-compiles DRS) while keeping `medium` compiled-out.
        assert!(!live_look(&hi, &aa_taa.look).sky.tsr && live_look(&hi, &aa_taa.look).sky.taa);
        assert!(live_look(&hi, &aa_tsr_drs.look).sky.tsr && (live_look(&hi, &aa_tsr_drs.look).sky.drs_target_fps - 90.0).abs() < 1e-6);
        assert_eq!(live_look(&med, &aa_tsr_drs.look).sky.drs_target_fps, 0.0, "medium does not pre-compile DRS");
        let drs_start = args(&["--ui", "--quality", "high", "--dynamic-res", "60"], None).look;
        assert!((live_look(&drs_start, &aa_tsr_drs.look).sky.drs_target_fps - 90.0).abs() < 1e-6);
        assert_eq!(live_look(&drs_start, &hi).sky.drs_target_fps, 0.0);

        // Built-in `low` (65%) and `medium` (85%) UI presets must actually apply their Render Scale and TSR at startup!
        let mut low_preset = Settings::default();
        low_preset.performance.apply_preset("low");
        let low_args = args(&["--ui"], Some(&low_preset));
        assert!((low_args.look.sky.render_scale - 0.65).abs() < 1e-4, "Low preset must apply 65% scale, got {}", low_args.look.sky.render_scale);
        assert!(low_args.look.sky.tsr && low_args.look.sky.taa, "Low preset must use TSR");
        let mut med_preset = Settings::default();
        med_preset.performance.apply_preset("medium");
        let med_preset_args = args(&["--ui"], Some(&med_preset));
        assert!((med_preset_args.look.sky.render_scale - 0.85).abs() < 1e-4, "Medium preset must apply 85% scale, got {}", med_preset_args.look.sky.render_scale);
        assert!(med_preset_args.look.sky.tsr && med_preset_args.look.sky.taa, "Medium UI preset must use TSR");

        // CMAA2 + sub-100% spatial render scale works both at startup and live without clamping back to 1.0.
        let mut cmaa_lo = Settings::default();
        cmaa_lo.performance.lighting = "high".into();
        cmaa_lo.features.preset = Some("custom".into());
        cmaa_lo.performance.antialiasing = "cmaa2".into();
        cmaa_lo.performance.resolution_scale = 0.75;
        let cmaa_lo_args = args(&["--ui"], Some(&cmaa_lo));
        assert!(cmaa_lo_args.look.sky.cmaa2 && !cmaa_lo_args.look.sky.taa && (cmaa_lo_args.look.sky.render_scale - 0.75).abs() < 1e-4);
        assert!((live_look(&cmaa_lo_args.look, &cmaa_lo_args.look).sky.render_scale - 0.75).abs() < 1e-4);

        // Settings Anti-Aliasing `cmaa2` and SSAA Render Scale > 100% wire cleanly with CLI precedence & live_look rules.
        let mut cmaa_s = Settings::default();
        cmaa_s.performance.lighting = "high".into();
        cmaa_s.features.preset = Some("custom".into());
        cmaa_s.performance.antialiasing = "cmaa2".into();
        cmaa_s.performance.resolution_scale = 1.5;
        let cmaa_args = args(&["--ui"], Some(&cmaa_s));
        assert!(!cmaa_args.look.sky.taa && !cmaa_args.look.sky.tsr && cmaa_args.look.sky.cmaa2);
        assert!((cmaa_args.look.sky.render_scale - 1.5).abs() < 1e-6);
        assert!((effective_render_scale(&cmaa_s, 1080) - 1.5).abs() < 1e-6);
        // Explicit CLI `--no-cmaa2` and `--no-ssaa` beat stored Settings.
        let cli_override = args(&["--ui", "--no-cmaa2", "--no-ssaa"], Some(&cmaa_s));
        assert!(!cli_override.look.sky.cmaa2 && (cli_override.look.sky.render_scale - 1.0).abs() < 1e-6);
        // `live_look`: CMAA2 is ALWAYS live (even when started on `medium`); SSAA > 1.0 is live on `high` / `--cmaa2` / `--ssaa` startups, clamped to 1.0 on `medium`.
        let live_med_cmaa = live_look(&med, &cmaa_args.look);
        assert!(live_med_cmaa.sky.cmaa2 && !live_med_cmaa.sky.taa && !live_med_cmaa.sky.tsr);
        assert!((live_med_cmaa.sky.render_scale - 1.0).abs() < 1e-6, "SSAA stays 1.0 when started on medium");
        let live_hi_cmaa = live_look(&hi, &cmaa_args.look);
        assert!(live_hi_cmaa.sky.cmaa2 && (live_hi_cmaa.sky.render_scale - 1.5).abs() < 1e-6);

        // Settings Anti-Aliasing `metalfx` wires cleanly with CLI precedence & `live_look` rules.
        let mut mfx_s = Settings::default();
        mfx_s.performance.lighting = "high".into();
        mfx_s.features.preset = Some("custom".into());
        mfx_s.performance.antialiasing = "metalfx".into();
        let mfx_args = args(&["--ui"], Some(&mfx_s));
        assert!(mfx_args.look.sky.metalfx && mfx_args.look.sky.taa && !mfx_args.look.sky.tsr && !mfx_args.look.sky.cmaa2);
        let cli_no_mfx = args(&["--ui", "--no-metalfx"], Some(&mfx_s));
        assert!(!cli_no_mfx.look.sky.metalfx);
        // `live_look`: live when started on `high` (TSR/taa_polish compiled) or `--metalfx`, off when started on `medium`.
        assert!(live_look(&hi, &mfx_args.look).sky.metalfx);
        assert!(!live_look(&med, &mfx_args.look).sky.metalfx);
        assert!(live_look(&mfx_args.look, &mfx_args.look).sky.metalfx);
    }

    /// (`--stable-car-shadows`) on by default in `--ui`; `--no-stable-car-shadows` restores off.
    #[test]
    fn the_ui_line_takes_stable_car_shadows() {
        assert!(args(&["--ui"], None).look.stable_car_shadows);
        assert!(!args(&["--ui", "--no-stable-car-shadows"], None).look.stable_car_shadows);
        assert!(args(&["--ui", "--no-stable-car-shadows", "--stable-car-shadows"], None).look.stable_car_shadows);
    }

    /// The map's marks' switches (map_pois.rs) parse in `--ui`, `--ui-bench` and
    /// `--capture-ui` and change nothing of the run but the map's marks.
    #[test]
    fn the_ui_line_takes_the_map_marks_switches() {
        let base = args(&["--ui"], None);
        for flag in ["--map-pois", "--no-map-pois", "--map-places", "--no-map-places", "--map-rail-lines", "--no-map-rail-lines", "--map-station-icons", "--no-map-station-icons", "--map-layers", "--no-map-layers", "--map-hide-lines", "--no-map-hide-lines", "--map-declutter", "--no-map-declutter", "--map-walk-time", "--no-map-walk-time", "--map-palette", "--no-map-palette", "--map-palette-harbor", "--map-palette-signal", "--map-palette-glass"] {
            assert!(same(&args(&["--ui", flag], None), &base), "--ui {flag}: the map's marks only");
            assert!(Flags::parse_with(&line(&["--ui-bench", flag]), None).is_ok(), "--ui-bench {flag}");
            assert!(Flags::parse_with(&line(&["--capture-ui", "map-places", flag]), None).is_ok(), "--capture-ui map-places {flag}");
        }
    }

    /// (`--latch-taps`, `--play-hud`) The game-lane switches parse on the UI lines into
    /// `Args::game` only (game_lane.rs), each off unless given; the minimal HUD is a mode the
    /// interface screen offers.
    #[test]
    fn game_lane_switches_are_off_unless_given() {
        let base = args(&["--ui"], None);
        assert_eq!(base.game, crate::game_lane::GameSwitches::default());
        for flag in ["--latch-taps", "--no-latch-taps", "--play-hud", "--no-play-hud"] {
            let mut a = args(&["--ui", flag], None);
            a.game = base.game;
            assert!(same(&a, &base), "--ui {flag} changes only Args::game");
            assert!(Flags::parse_with(&line(&["--capture-ui", "hud-play", flag]), None).is_ok(), "--capture-ui hud-play {flag}");
        }
        assert!(args(&["--ui", "--play-hud"], None).game.play_hud);
        assert!(!args(&["--ui", "--play-hud", "--no-play-hud"], None).game.play_hud);
        assert!(args(&["--ui", "--no-latch-taps", "--latch-taps"], None).game.latch_taps);
        assert!(!args(&["--ui", "--play-hud"], None).game.latch_taps);
        assert_eq!(eo_ui::settings::PLAY_HUD_VISIBILITY, "minimal");
        assert!(eo_ui::settings::HUD_VISIBILITY_MODES.contains(&eo_ui::settings::PLAY_HUD_VISIBILITY));
    }

    /// All subway switches parse in `--ui`, `--ui-bench`, and `--capture-ui` without
    /// changing default args or enabling `--subway` / `--subway-art` by default. The one
    /// arg `--subway` does change is its interior lighting (quality.rs: `--interior-volumes`,
    /// `--station-patina` and `--station-gi` follow `--subway` unless given), so those fields
    /// are compared apart.
    #[test]
    fn the_ui_line_takes_the_subway_switches() {
        let base = args(&["--ui"], None);
        let d = Settings::default();
        let but_volumes = |mut a: Args| {
            a.look.interior_volumes = base.look.interior_volumes;
            a.look.station_patina = base.look.station_patina;
            a.look.station_gi = base.look.station_gi;
            a
        };
        for &flag in crate::SUBWAY_SWITCHES {
            assert!(same(&but_volumes(args(&["--ui", flag], None)), &base), "--ui {flag}");
            assert!(same(&but_volumes(args(&["--ui", flag], Some(&d))), &base), "--ui {flag} with defaults");
            assert!(Flags::parse_with(&line(&["--ui-bench", flag]), None).is_ok(), "--ui-bench {flag}");
            assert!(Flags::parse_with(&line(&["--capture-ui", "hud", flag]), None).is_ok(), "--capture-ui hud {flag}");
        }
        assert!(same(&but_volumes(args(&["--ui", "--subway", "--subway-art", "--no-station-textures", "--no-running-escalators", "--no-lift-interior", "--no-well-daylight"], None)), &base));
        assert!(args(&["--ui", "--subway"], None).look.interior_volumes, "--subway brings its interior lighting");
        assert!(!args(&["--ui", "--subway", "--no-interior-volumes"], None).look.interior_volumes);
        assert!(!base.look.station_patina && !base.look.station_gi, "the station's patina and GI are off without --subway");
        let sub = args(&["--ui", "--subway"], None);
        assert!(sub.look.station_patina && sub.look.station_gi, "--subway brings the station's patina and GI");
        assert!(!args(&["--ui", "--subway", "--no-station-patina", "--no-station-gi"], None).look.station_patina);
        assert!(!eo_landmarks::features::subway() && !eo_landmarks::features::subway_art());
    }
}
