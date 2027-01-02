//! Launch choices and observations. The offline census calls the same mode
//! parsers as startup. Only the running engine can report an observed effect.
use crate::{Args, flags, game_lane, last_switch_in, measured, switches};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;

mod buildings;
mod camera;
mod frame;
mod parameters;
pub(crate) use parameters::{Choices, Parameters};
mod renderer;
mod roads;
mod runtime;
mod scenery;
pub(crate) use runtime::{attach, record};

pub(crate) type Values = BTreeMap<String, bool>;

/// Some experiments store a preference before the cook or shader
/// can use it. A shared off switch can still have a second, working reader.
fn inactive_controls() -> &'static BTreeMap<&'static str, &'static str> {
    static CONTROLS: std::sync::OnceLock<BTreeMap<&str, &str>> = std::sync::OnceLock::new();
    CONTROLS.get_or_init(|| switches::SWITCHES.iter()
        .filter(|row| row.status == switches::Status::Inert)
        .filter(|row| !switches::rows_named(row.off).any(|other| other.status == switches::Status::Live))
        .filter_map(|row| row.on.strip_prefix("--"))
        .map(|name| (name, "No active vegetation effect in this build"))
        .chain(["bank-grade", "bluff-soil", "ground-steps"].into_iter()
            .map(|name| (name, "The ground switch has no geometry or material reader in this build")))
        .chain([("far-lamp-photometry", "The former distance law is retired. The far lamp shader never reads this switch.")])
        .collect())
}

fn process_options() -> Vec<(&'static str, bool)> {
    let (sheds, roofs) = eo_kit::sheds_roofs::enabled();
    let mut values = vec![
        ("pipeline-threads", eo_render::pipeline_threads::pipeline_threads()),
        ("ped-posts-from-signals", eo_props::furniture::ped_posts_from_signals()),
        ("standpipes-from-facades", eo_props::furniture::standpipes_from_facades()),
        ("victorian-detail", eo_kit::archetypes::victorian_ornament::enabled()),
        ("victorian-fronts", eo_kit::archetypes::victorian_row::fronts()),
        ("victorian-post-fix", eo_kit::archetypes::victorian_row::post_fix()),
        ("victorian-clad-basement", eo_kit::archetypes::victorian_row::clad_basement()),
        ("facade-orders", eo_kit::facade_orders::enabled()),
        ("tower-records", eo_kit::typology::records()),
        ("tower-variety", eo_kit::archetypes::downtown_tower::variety()),
        ("shed-walls", sheds), ("tower-roofs", roofs),
        ("evening-shops", eo_sky::shops::evening()),
        ("shop-signs-lit", eo_sky::shops::signs_lit()),
        ("night-balance", eo_landmarks::night_balance::on()),
        ("cable-fittings", eo_landmarks::golden_gate::cable_fittings()),
        ("house-paints", eo_kit::wall_paint::house_paints()),
        ("wall-palette-v2", eo_kit::wall_paint::palette_v2()),
        ("stucco-front-profile", eo_kit::front_profile::enabled()),
        ("stucco-variety", eo_kit::archetypes::stucco_row::variety()),
        ("stucco-storey-heights", eo_kit::archetypes::stucco_row::storey_heights()),
        ("full-bay-openings", eo_kit::archetypes::stucco_row::full_bay_openings()),
        ("bevel-free-edges", eo_kit::free_edges::enabled()),
        ("real-doors", eo_kit::elevation::real_doors()),
        ("smooth-doors", eo_kit::elevation::smooth_doors()),
        ("front-walk-floor", eo_street::grounding::front_walk_floor()),
        ("row-front-floor", eo_kit::pipeline::row_front_floor()),
        ("front-yards", eo_street::grounding::front_yards()),
        ("ground-level", eo_render::ground_level::on()),
        ("plan-yard-ground", eo_props::yards::plan_ground()),
        ("low-frontage-floor", eo_render::low_frontage::on()),
        ("pcg-city-infill", eo_kit::pcg::city_infill_enabled()),
        ("pcg-opening-trim", eo_kit::pcg::pcg_opening_trim_enabled()),
        ("street-dress", eo_street::street_dress::street_dress()),
        ("walk-in-shops", crate::shops::on()),
        ("front-fittings", eo_kit::fittings::enabled()),
        ("house-plans", eo_render::enterable::house_plans()),
        ("house-interior-detail", eo_render::enterable::house_interior_detail()),
        ("house-cycles-pbr", eo_render::enterable::house_cycles_pbr()),
        ("enterable-houses", eo_render::kit::enterable_houses()),
        ("doelger-blueprint", eo_kit::house_plans::doelger_blueprint()),
        ("skirt-normals", eo_render::scene::skirt_normals()),
        ("skirt-panels", eo_render::cc0::skirt_panels()),
        ("train-boarding", eo_player::train_cab::on()),
        ("wire-gauge", eo_props::overhead::wire_gauge()),
        ("wire-junctions", eo_props::overhead::wire_junctions()),
        ("sign-legends", eo_props::overhead::sign_legends()),
        ("even-sign-strokes", eo_props::sign_atlas::art::even_strokes()),
        ("muni-livery", eo_render::agents::muni_livery()),
        ("prop-inventory", eo_props::inventory::capture_inventory()),
        ("record-heights", eo_landmarks::features::record_heights()),
    ];
    values.extend(crate::agents::street_options());
    values.extend(crate::car_full::switches().map(|(name, _, read)| (name, read())));
    values.extend(crate::STREET_GEOMETRY_SWITCHES.iter().map(|&(name, _, get)| (name, get())));
    values
}

/// The census visits both forms of every switch. Record the actual startup
/// state once before the sweep, so each profile starts from the same values.
pub(super) fn cold_options() -> &'static [(&'static str, bool)] {
    static COLD: std::sync::OnceLock<Vec<(&str, bool)>> = std::sync::OnceLock::new();
    COLD.get_or_init(process_options)
}

pub(crate) fn values(args: &Args, raw: &[String]) -> Values {
    let mut result = flags::launch_options(&args.look);
    // A launch request permits lookup. A particular table or optional pack
    // can still use an environment override or the built-in fallback.
    result.insert("live-data".into(), !raw.iter().any(|s| s == eo_data::tables::NO_LIVE_DATA_SWITCH));
    result.insert("external".into(), !raw.iter().any(|s| s == "--no-external"));
    result.extend(crate::agents::launch::values(args, raw).map(|(name, on)| (name.to_owned(), on)));
    result.extend(crate::site_options::values().map(|(name, on)| (name.to_owned(), on)));
    result.extend(crate::site_options::street::values().map(|(name, on)| (name.to_owned(), on)));
    result.extend(eo_structures::road_options_in(raw).into_iter()
        .chain(eo_landmarks::bay_bridge::road_options_in(raw))
        .chain(eo_landmarks::golden_gate::road_options_in(raw))
        .map(|(name, enabled)| (name.to_owned(), enabled)));
    let rooms = eo_render::rooms::RoomFixes::at_launch(raw);
    result.extend([
        ("room-frames", rooms.frames), ("room-dim", rooms.dim),
        ("room-blind-runs", rooms.blind_runs), ("room-lit-runs", rooms.lit_runs),
        ("pane-transmittance", rooms.pane_tv), ("pane-reflectance", rooms.pane_reflectance),
        ("room-atlas", rooms.atlas), ("real-windows", rooms.real_windows),
        ("window-daylight", rooms.window_daylight), ("steady-rooms", rooms.steady),
        ("room-pixels", eo_render::room_pixels::asked(raw)),
        ("even-slats", eo_render::room_pixels::slats_asked(raw)),
        ("window-habits", eo_render::window_habits::on_in(raw)),
        ("covering-relief", eo_render::window_habits::relief_in(raw)),
        ("coated-aluminium", eo_render::finish::coated_in(raw.iter().cloned())),
        ("area-paint", eo_render::weathering::area_paint_in(raw)),
        ("yard-detail", eo_props::yards::enabled()),
        ("grove-trees", crate::grove_trees_requested(args, raw)),
    ].map(|(name, on)| (name.to_owned(), on)));
    if let Some(globals) = &args.play_globals {
        globals.launch_options(&mut result);
    }
    result.extend(crate::site_options::parking::values(raw).map(|(k, v)| (k.to_owned(), v)));
    for (i, switch) in eo_ui::light_switches::LIGHT_SWITCHES.iter().enumerate() {
        result.insert(switch.flag.to_owned(), args.light.effective().has(i));
    }
    let lumen = args.lighting_launch.lumen;
    result.insert("lumen".to_owned(), lumen.group_enabled());
    result.extend(lumen.members().map(|(name, enabled)| (name.to_owned(), enabled)));
    for (name, read) in flags::APP_OPTIONS {
        result.entry((*name).to_owned()).or_insert_with(|| read(args));
    }
    for row in switches::SWITCHES {
        if let Some(value) = row.probe.and_then(|read| read(args, raw)) {
            let name = row.on.strip_prefix("--").or_else(|| row.off.strip_prefix("--no-"));
            if let Some(name) = name {
                result.insert(name.to_owned(), value);
            }
        }
    }
    for &(name, _) in game_lane::GAME_SWITCHES {
        result.insert(name.to_owned(), args.game.get(name).expect("registered game setting"));
    }
    for row in eo_data::drive_next::SWITCHES {
        let on = crate::drive_switches::resolve(raw, row.name);
        result.insert(row.name.to_owned(), on);
    }
    let all_driving = eo_data::drive_next::SWITCHES.iter().all(|row| result[row.name]);
    result.insert("drive-next".into(), all_driving);
    result.extend(eo_render::natural_sky::launch_options(raw)
        .chain(eo_render::water::underwater_options(raw))
        .chain(eo_render::far_wear::launch_options(raw))
        .chain(eo_render::surface_wear::launch_options(raw))
        .chain(eo_render::bay_water::launch_options(raw))
        .chain(eo_render::transport::launch_options(raw))
        .chain(eo_render::motion_blur::launch_options(raw))
        .chain(eo_player::car_fx::launch_options(raw))
        .map(|(name, on)| (name.to_owned(), on)));
    // These command-line readers use the last explicit form. Their shared
    // pairs also supply the names used to build the shader or asset variant.
    use eo_render::{restir_di::penumbra, sun_rule, temporal_stability as temporal};
    result.insert("agx".into(), eo_render::agx::choose(raw));
    for (name, value) in process_options() {
        // Some owners apply the final play choices after parsing the command
        // line. The process state supplies only choices not already resolved.
        result.entry(name.to_owned()).or_insert(value);
    }
    // The renderer fills its material bit only after it has found a house.
    // A launch query can establish eligibility before the scene is loaded.
    let enterable = result["enterable-houses"];
    let house = args.streets && crate::uses_kit_library(args) && crate::detailed_houses(enterable);
    result.insert("house-cycles-pbr".into(), house && eo_render::enterable::house_cycles_pbr());
    let aprons = last_switch_in(raw, "garage-aprons") == Some(true);
    result.insert("garage-aprons".to_owned(), aprons);
    if aprons {
        result.insert("street-dress".to_owned(), true);
    }
    result.insert("cafe-life".to_owned(), crate::shops::life_in(raw));
    for [on, off] in [
        ["--far-city", "--no-far-city"], ["--city-clusters", "--no-city-clusters"],
        ["--cluster-models", "--no-cluster-models"],
        temporal::EDGES, temporal::COVERAGE, temporal::MOTION_COVERAGE, temporal::INDIRECT,
        sun_rule::DAYLIGHT_SWITCHES, eo_render::bounce_by_ray::ROOM_SWITCHES, eo_render::gi_contact::SWITCHES,
        eo_render::animal_coats::SWITCHES, eo_render::carried_history::SWITCHES,
        eo_render::cloud_form::SWITCHES, eo_render::edge_history::SWITCHES,
        eo_render::history_sharp::SWITCHES, eo_render::lamp_air::SWITCHES,
        eo_render::lens_detail::SWITCHES, eo_render::lit_rain::SWITCHES,
        eo_render::people_surface::SWITCHES, eo_render::plain_stucco::SWITCHES,
        eo_render::plate_blur::SWITCHES, eo_render::rain_beads::SWITCHES,
        eo_render::still_water::SWITCHES, eo_render::surf::SWITCHES,
        eo_render::true_sources::SWITCHES, eo_render::true_streaks::SWITCHES,
        eo_render::water_line::SWITCHES, penumbra::TOP_SWITCHES,
        eo_render::landmarks::FLOOD_SWITCHES,
        eo_render::rt_gi::ADAPTIVE_PROBES_SWITCHES, eo_render::rt_gi::HIT_REGIONS_SWITCHES,
        eo_render::rt_reflect::WAVES_SWITCHES, eo_render::rt_reflect::HIT_CACHE_SWITCHES,
        ["--hair-break", "--no-hair-break"], ["--people-city-light", "--no-people-city-light"],
        ["--tower-heights", "--no-tower-heights"], ["--platform-riders", "--no-platform-riders"],
        sun_rule::FOOTPRINT_SWITCHES, sun_rule::ONE_ANSWER_SWITCHES, sun_rule::CLIPMAP_SWITCHES,
        eo_agents::alive::SWITCHES, eo_agents::people_variety::SWITCHES,
        eo_agents::unique::SWITCHES, eo_agents::props::UMBRELLA_HOLD_SWITCHES,
        eo_render::lawn_blades::depth_first::SWITCHES,
        eo_render::agents_dents_rays::SWITCHES,
    ].into_iter().chain(eo_render::long_reflections::SWITCHES.as_chunks::<2>().0.iter().copied())
        .chain(eo_render::ray_guards::SWITCHES.as_chunks::<2>().0.iter().copied())
        .chain(eo_render::far_cars::SWITCHES.as_chunks::<2>().0.iter().copied())
    {
        result.insert(on[2..].to_owned(), eo_render::facade::last_switch(raw, on, off));
    }
    result.extend(renderer::options(raw));
    let set_a = eo_render::cc0::set_a_from_args(raw);
    for (name, bit) in eo_render::cc0::SET_A_SWITCHES {
        result.insert(name.to_owned(), set_a & bit != 0);
    }
    // Motion coverage uses the edge coverage pass and its stable resolve.
    if !result["stable-edges"] {
        result.insert("edge-coverage".into(), false);
    }
    if !result["edge-coverage"] {
        result.insert("motion-coverage".into(), false);
    }
    // This must follow the component switches. The interior bundle supplies
    // defaults for its members, and each explicit opt-out takes precedence.
    for &(_, name, _) in eo_render::room_base::MEMBERS {
        let selected = eo_render::room_base::part(raw, &format!("--{name}"), &format!("--no-{name}"));
        result.insert(name.to_owned(), selected);
    }
    let plants = eo_landmarks::vegetation::PlantDetail::from_args(raw);
    use eo_render::brdf::PbrFeatures as Pbr;
    let materials = args.look.pbr;
    for &(name, mask) in crate::quality::PBR_SWITCHES {
        result.insert(name.to_owned(), materials.0 & mask == mask);
    }
    result.insert("pbr-lighting".into(), materials.has(Pbr::LIGHTING));
    result.insert("pbr-maps".into(), materials.maps());
    result.insert("pbr-compression".into(), materials.maps() && !materials.has(Pbr::SKIP_COMPRESSION));
    // The play profile builds the pipeline mask before the renderer starts.
    // A raw-line parse alone loses every implicit material and geometry bit.
    let pbr = args.play_globals.as_ref().and_then(|g| g.material_mask())
        .unwrap_or_else(|| eo_render::pbr_pipeline::mask_from_args(raw));
    for (on, _, bit) in eo_render::pbr_pipeline::SWITCH_BITS {
        result.insert(on[2..].to_owned(), pbr & bit != 0);
    }
    let vt_cache = !args.no_cache && result.get("virtual-texturing") == Some(&true)
        && pbr & eo_render::pbr_pipeline::BIT_REBUILD_VT == 0;
    result.insert("virtual-texturing-cache".to_owned(), vt_cache);
    for (i, name) in eo_render::ocean_life::ENV_SWITCHES.iter().enumerate() {
        result.insert((*name).to_owned(), args.look.habitat_env & (1 << i) != 0);
    }
    use eo_render::water;
    let wind = args.look.water_features & water::FEAT_WIND != 0;
    let sky = &args.look.sky;
    let farshore = !raw.iter().any(|s| s == "--no-farshore");
    let cover = farshore && args.look.nature & eo_render::look::NATURE_HILLS != 0;
    let flora = eo_landmarks::flora::Flora::from_args(raw);
    let lighting = &args.look.lighting;
    let parts = crate::environment_options::water_parts(raw, args.look.water_parts_off);
    result.extend(crate::environment_options::options(raw, parts).map(|(k, v)| (k.to_owned(), v)));
    let lean = parts & eo_water::switches::LEAN != 0;
    let facade = args.play_globals.as_ref().map_or_else(
        || args.look.aaa_buildings != 0 && !raw.iter().any(|s| matches!(s.as_str(),
            "--play" | "--connect" | "--ui" | "--ui-bench" | "--capture-ui")),
        |g| g.facade_defaults(),
    );
    let mirrors = eo_render::rt_reflect::mirror::launched_in(raw);
    let (layers, turf) = eo_render::landmarks::lawn_options(raw);
    let station = crate::SubwayFlags::from_args(raw);
    let subway = *result.entry("subway".into()).or_insert(station.subway);
    let art = *result.entry("subway-art".into()).or_insert(station.subway_art);
    result.extend(crate::trains::launch_options(raw, subway)
        .chain(crate::map_pois::launch_options(raw)).map(|(name, on)| (name.to_owned(), on)));
    let material_res = crate::cc0_resolution(raw).ok().flatten().unwrap_or(eo_assets::cc0::MATERIAL_RES);
    use crate::quality::{NPC_HERO_MASK, NPC_LIFE_SIM_MASK};
    let hero = args.npc.hero_features();
    let npc_mask = args.npc.mask();
    // Select the same output as the window, radio and benchmark. A player
    // route benchmark has no mixer. Recording is a separate host override.
    use eo_audio::Output;
    let output = if args.bench && raw.iter().any(|s| s == "--play") {
        Output::Off
    } else {
        Output::select(if args.bench { Output::Null } else { Output::Device }, raw, false)
    };
    // These describe what startup selects before the device limits and
    // scene size are known. The runtime separately reports pages in use.
    let shared = args.multiply == 1 && args.geometry == crate::cluster_scene::Geometry::Virtual
        && last_switch_in(raw, "shared-geometry") != Some(false);
    let pages = shared && last_switch_in(raw, "nanite-pages") == Some(true);
    let lod = pages && last_switch_in(raw, "nanite-lod") == Some(true);
    for (name, on) in [
        ("audio", output != Output::Off), ("audio-null", output == Output::Null),
        ("station-textures", subway && art && !raw.iter().any(|s| s == "--no-station-textures")),
        ("running-escalators", subway && station.running_escalators),
        ("lift-interior", subway && station.lift_interior),
        ("well-daylight", subway && station.well_daylight),
        ("rail-tunnel-filter", !args.transit.show_tunnel_rails),
        ("ferry-photo-frontage", !args.transit.prior_frontage),
        ("car-detail", args.car_detail > 0),
        ("bus-livery", args.transit.livery.is_some()),
        ("bus-sign", args.transit.route.is_some()),
        ("measured-defaults", last_switch_in(raw, "measured-defaults") == Some(true)),
        ("car-full", last_switch_in(raw, "car-full") == Some(true)),
        ("car-sharp-reflections", mirrors),
        ("car-rt-maps-in-view", eo_render::agents::car_maps_in_view_in(raw).unwrap_or(mirrors)),
        ("car-rt-maps-sealed", eo_render::agents::car_maps_sealed_in(raw)),
        ("wheel-blur", eo_render::wheel_blur::launched_in(raw, facade)),
        ("wheel-disc", eo_render::wheel_blur::disc_in(raw)),
        ("window-depth", last_switch_in(raw, "window-depth").unwrap_or(facade)),
        ("pane-leaf-depth", eo_render::pane_mirror::depth_asked(raw)),
        ("pane-past-stand-ins", last_switch_in(raw, "pane-past-stand-ins") != Some(false)),
        ("glass-detail", eo_render::rt_reflect::glass_detail_in(raw)),
        ("glass-reproject", eo_render::rt_reflect::glass_reproject_in(raw)),
        ("scene-light-capture", eo_render::scene_light::in_args(raw)),
        ("lumen-hit-cache", eo_render::rt_gi::hit_cache_in(raw)),
        ("order-ray-structures", last_switch_in(raw, "order-ray-structures") != Some(false)),
        ("rt-map-hold", args.look.rt_shadows && last_switch_in(raw, "rt-map-hold") == Some(true)),
        ("rt-interior-emitters", args.look.rt_local_lights && last_switch_in(raw, "rt-interior-emitters") == Some(true)),
        ("shared-geometry", shared),
        ("nanite-pages", pages),
        ("nanite-lod", lod),
        ("nanite-city", lod && last_switch_in(raw, "nanite-city") == Some(true)),
        ("nanite-displacement", crate::cluster_scene::displacement_requested(args, raw)),
        ("nanite-foliage", crate::cluster_scene::foliage_requested(args, raw)),
        ("cc0-4k", material_res == eo_assets::cc0::MATERIAL_RES_4K),
        ("sward-light", eo_render::lawn_blades::sward::light::asked(raw)),
        ("palace-cinematic", eo_landmarks::palace::cinematic_args(raw.iter().cloned())),
        ("palace-garden", eo_landmarks::palace::garden_args(raw)),
        ("palace-lawn-layers", layers), ("palace-turf-cover", turf),
        ("aerial-ocean", args.look.water_features & water::FEAT_AERIAL_OCEAN != 0),
        ("water-gi", args.look.water_features & water::FEAT_WATER_GI != 0),
        ("water-ppr", args.look.water_features & water::FEAT_PPR != 0),
        ("water-bubbles", args.look.water_features & water::FEAT_BUBBLES != 0),
        ("water-glint", args.look.water_features & water::FEAT_GLINT != 0),
        ("basin-chop", args.look.water_features & water::FEAT_BASIN != 0),
        ("dry-hulls", args.look.water_features & water::FEAT_HULLS != 0),
        ("water-foam-lit", args.look.water_features & water::FEAT_FOAM_LIT != 0),
        ("water-foam-lace", args.look.water_features & water::FEAT_FOAM_LACE != 0),
        ("rocky-reef", args.look.reef_kelp || args.look.reef_materials || args.look.reef_canopy_light || args.look.reef_rocks),
        ("water-reprojection", water::water_reprojection_in(raw)),
        ("one-lawn", eo_render::one_lawn::asked(raw)),
        ("sky", !raw.iter().any(|s| s == "--no-sky")),
        ("cc0", args.look.cc0 != 0),
        ("farshore", farshore),
        ("aerial-ground", !raw.iter().any(|s| s == "--no-aerial-ground")),
        ("city-relief", !raw.iter().any(|s| s == "--no-city-relief")),
        ("chert-ground", flora.chert),
        ("serpentinite", flora.serpentinite),
        ("hill-cover", cover),
        ("far-canopy", cover && eo_render::farshore::far_canopy::from_args(raw)),
        ("measured-canopy", crate::props::lidar_trees::canopy_asked(raw)),
        ("water-wind-texture", wind), ("water-detail", wind && lean),
        ("underwater-habitats", args.underwater_habitats),
        ("canopy-shade", args.look.canopy_light && eo_look::light_truth::LightTruth::from_args(raw).canopy_shade),
        ("hill-relief", farshore && args.look.nature & eo_render::look::NATURE_HILL_RELIEF != 0),
        ("shade-fill", args.look.aaa_buildings & eo_render::look::AAA_SHADE_FILL != 0),
        ("walk-scoring", args.look.cc0 & eo_render::cc0::RUN_WALK_SCORING != 0),
        ("cluster-geometry", args.geometry == crate::cluster_scene::Geometry::Clustered),
        ("virtual-geometry", args.geometry == crate::cluster_scene::Geometry::Virtual),
        ("ride-bicycle", args.bicycle),
        ("ssaa", sky.render_scale > 1.0), ("taau", sky.render_scale < 1.0),
        ("dynamic-res", sky.drs_target_fps > 0.0),
        ("ground-transport", last_switch_in(raw, "ground-transport") == Some(true)
            && lighting.ground_bounce_on() && args.light.effective().has(eo_ui::light_switches::SKY_TRANSPORT)),
        ("realtime-pt", lighting.path_trace && lighting.pt_restir_di && lighting.sharc
            && lighting.restir_gi && lighting.pt_specular),
        ("gutter-pan", last_switch_in(raw, "gutter-pan") == Some(true)),
        ("vehicle-entry", args.vehicle_entry), ("vehicle-occupants", args.vehicle_occupants),
        ("people-motions", args.people_motions), ("water-life", args.water_life),
        ("npc-life", npc_mask & NPC_LIFE_SIM_MASK == NPC_LIFE_SIM_MASK),
        ("npc-hero", npc_mask & NPC_HERO_MASK == NPC_HERO_MASK),
        ("npc-dogs", args.npc.dogs()), ("npc-carry-grip", args.npc.carry_grip),
        ("people-live-pose", hero.live_pose), ("people-hd-head", hero.hd_head),
        ("people-morphs", hero.morphs), ("people-sss", hero.sss),
        ("people-eyes", hero.eyes), ("people-hair-hq", hero.hair_hq),
        ("people-wrinkles", hero.wrinkles), ("people-fur", hero.fur),
        ("people-inset-shadows", hero.inset_shadows), ("people-eye-chart", hero.eye_chart),
        ("people-wardrobe", hero.people_wardrobe), ("hero-probe", hero.hero_probe),
        ("strand-hair", hero.strand_hair), ("strand-depth-order", hero.strand_depth_order),
        ("npc-daily", args.npc.daily), ("npc-behavior", args.npc.behavior),
        ("npc-live-motion", args.npc.live_motion), ("npc-llm-mind", args.npc.llm_mind),
        ("npc-voice", args.npc.voice), ("npc-realism", args.npc.realism),
        ("npc-stories", args.npc.stories), ("npc-raw-dialogue", args.npc.raw_dialogue),
        ("npc-living", args.npc.behavior && args.npc.live_motion && args.npc.voice
            && args.npc.realism && args.npc.stories),
        ("portrait-dof", hero.portrait_dof),
        ("people-portrait", hero.people_portrait), ("resident-variants", args.npc.resident_variants),
        ("human-proportions", args.npc.human_proportions), ("portrait-sculpt", args.npc.portrait_sculpt),
        ("portrait-tint", args.npc.portrait_tint),
        ("portrait-hair", args.npc.portrait_hair.unwrap_or(args.npc.portrait_hair_all == Some(true))),
        ("portrait-hair-all", args.npc.portrait_hair_all == Some(true) && args.npc.portrait_hair != Some(false)),
        ("metahumans", args.metahuman_actor.is_some() || args.metahuman_crowd.is_some()),
        ("metahuman-crowd", args.metahuman_crowd.is_some()), ("metahuman-actor", args.metahuman_actor.is_some()),
        ("metahuman-fit", args.metahuman_fit.is_some()),
        ("agents", args.agents), ("structures", args.structures.is_some()),
        ("arbor", args.props2.arbor), ("arbor2", args.props2.arbor && args.props2.arbor2),
        ("overhead", args.props2.overhead), ("wires", args.props2.wires),
        ("props2", args.props && !raw.iter().any(|s| s == "--no-props2")),
        ("signals", args.props && args.props2.signal_models && args.props2.signal_poles),
        ("floating-docks", args.docks_enabled()),
        ("boats", args.boats_enabled()),
        ("boat-motion", args.moving_boats()),
        ("boat-interiors", args.boat_interiors && args.moving_boats()),
        ("wire-gauge", args.props2.wires && eo_props::overhead::wire_gauge()),
        ("wire-junctions", args.props2.wires && eo_props::overhead::wire_junctions()),
        ("arbor-fit", args.props2.arbor && args.props2.arbor2 && args.props2.arbor_fit),
        ("fern-pinnae", plants.fern_pinnae),
        ("ivy-albedo", plants.ivy_albedo),
        ("verge-bark", plants.verge_bark),
        ("world-defaults", last_switch_in(raw, "world-defaults") == Some(true)),
        ("interior-light", eo_render::room_base::requested(raw)),
        // This flag selects the enhanced treatment. Individual material
        // settings already work without it.
        ("surface-optics", last_switch_in(raw, "surface-optics") == Some(true)),
        ("mirrored-windows", eo_render::mirrored_windows::asked(raw)),
        ("stable-light-list", eo_render::light_list::selected(raw.iter())),
    ] {
        result.insert(name.to_owned(), on);
    }
    let street_pbr = last_switch_in(raw, "street-pbr").unwrap_or_else(|| {
        args.look.street_pbr || args.play_globals.as_ref().is_some_and(|g| g.street_defaults())
            || crate::streetscape_look_auto_in(raw) || last_switch_in(raw, "pavement-distress").unwrap_or(false)
    });
    result.insert("street-pbr".into(), street_pbr);
    let survey = ["street-tapers", "bikeways", "survey-parking", "midblock-crossings"]
        .into_iter().all(|key| result.get(key) == Some(&true));
    result.insert("street-survey".into(), survey);
    for key in ["road-wear", "pavement-age"] {
        let default = street_pbr || result.get(key) == Some(&true);
        result.insert(key.into(), last_switch_in(raw, key).unwrap_or(default));
    }
    result.insert("pavement-repairs".into(), !raw.iter().any(|s| s == "--no-pavement-repairs"));
    result.insert("pavement-distress".into(), street_pbr && last_switch_in(raw, "pavement-distress") == Some(true));
    for key in ["sf-street-profiles", "slab-pours", "lane-wear", "walk-chroma", "brick-tone"] {
        result.insert(key.into(), last_switch_in(raw, key) == Some(true));
    }
    let bits = crate::models::street_detail_bits(raw, street_pbr);
    for (name, mask) in crate::models::STREET_DETAILS {
        result.insert(name.into(), bits & mask != 0);
    }
    crate::agents::launch::traffic(args, raw, &mut result);
    scenery::apply(args, raw, &mut result);
    frame::apply(args, raw, &mut result);
    result.extend(crate::diagnostics::choices(raw));
    camera::apply(args, raw, &mut result);
    scenery::ground(args, raw, &mut result);
    buildings::apply(args, raw, facade, &mut result);
    roads::apply(args, raw, &mut result);
    for &name in inactive_controls().keys() {
        result.insert(name.to_owned(), false);
    }
    result
}

pub(super) fn profile(start: &[String]) -> Result<Value> {
    for &(name, on) in cold_options() {
        if let Some((_, set, read)) = crate::car_full::switches().find(|s| s.0 == name) {
            if read() != on {
                set(on);
            }
            continue;
        }
        let flag = if on { format!("--{name}") } else { format!("--no-{name}") };
        match name {
            "wire-gauge" => eo_props::overhead::set_wire_gauge(on),
            "pipeline-threads" => eo_render::pipeline_threads::set_pipeline_threads(on),
            "ped-posts-from-signals" => eo_props::furniture::set_ped_posts_from_signals(on),
            "standpipes-from-facades" => eo_props::furniture::set_standpipes_from_facades(on),
            "wire-junctions" => eo_props::overhead::set_wire_junctions(on),
            "prop-inventory" => eo_props::inventory::set_capture_inventory(on),
            "record-heights" => eo_landmarks::features::set_record_heights(on),
            "sign-legends" | "even-sign-strokes" | "muni-livery" => assert!(crate::site_options::art_switch(&flag)),
            _ => anyhow::ensure!(crate::street_geometry_switch(&flag) || crate::kit_look_switch(&flag) || crate::agents::life_switch(&flag)
                || eo_player::train_cab::accepts(&flag), "no reset for {name}"),
        }
    }
    let line = measured::launch_line(start, || false).unwrap_or_else(|| start.to_vec());
    let mut raw = measured::world_args(line);
    let (args, choices) = match start.first().map(String::as_str) {
        Some("--play") => crate::play::census_start(&mut raw),
        Some("--ui" | "--ui-bench") => crate::ui::census_start(&raw),
        Some("--connect") => crate::net::census_start(&raw),
        _ => crate::parse_args_from(&raw).map(|a| {
            let choices = Choices::new(&a, &raw, Values::new(), &[]);
            (a, choices)
        }),
    }.with_context(|| format!("resolve fresh profile {start:?}"))?;
    // The real binary applies these before running the selected mode.
    // Each census profile must start with its own settings as well.
    crate::site_options::apply(&raw);
    crate::site_options::street::apply(&raw);
    // Wall bases follow the kit detail level selected when the world loads.
    eo_kit::typology::set_detail(args.kit_detail);
    let landmark_garage = eo_landmarks::stockton_tunnel_detail::enabled_in_args(raw.iter());
    crate::site_options::parking::apply(&raw, landmark_garage);
    if let Some(options) = &args.play_globals {
        options.apply_parking();
    }
    let yards = args.play_globals.as_ref().and_then(|g| g.yard_detail()).unwrap_or_else(||
        raw.iter().any(|s| s == "--yard-detail") && !raw.iter().any(|s| s == "--no-yard-detail"));
    eo_props::yards::set_enabled(yards);
    let mut resolved = values(&args, &raw);
    resolved.extend(choices.switches);
    let added = &raw[..raw.len() - start.len()];
    let mut result = json!({"arguments": start, "quality": args.quality.name(), "inserted": added, "resolved": resolved});
    if !choices.parameters.is_empty() {
        result["parameters"] = json!(choices.parameters);
    }
    Ok(result)
}

/// Parser acceptance includes compatibility switches. Keep the connected
/// client's authority and the optional portrait renderer visible to callers.
fn mode_requirements() -> Value {
    let mut rows = json!({});
    for (names, reason) in [
        (&["jump-assist"][..], "The server steps every jump without local assistance."),
        (&["npc-interact"][..], "The server retains control of traffic and walkers."),
        (&["dog-physics"][..], "Contacts with dogs use local play physics only."),
        (&["pigeons", "crows"][..], "The server does not simulate flocks."),
        (&["audio-cues", "animal-sounds"][..], "Connected play opens only the car radio."),
        (&["supermarket", "gas-station", "site-driveways"][..], "These venues and their entrances run in the local world only."),
        (&["npc-behavior", "npc-stories", "npc-raw-dialogue", "npc-voice", "npc-llm-mind"][..],
            "The client uses server snapshots without local decisions, dialogue or voice."),
        (&["npc-living"][..], "Only the motion and realism layers can run with connected portrait rendering."),
    ] {
        for name in names {
            rows[*name]["net"] = json!({"inactive_reason": reason});
        }
    }
    for name in ["npc-life", "vehicle-occupants"] {
        rows[name]["net"] = json!({"requires": ["npc-daily"]});
    }
    let portrait = ["people-live-pose", "people-hd-head", "people-hair-hq", "people-portrait"];
    for name in portrait.into_iter().chain([
        "npc-hero", "people-morphs", "people-sss", "people-eyes", "people-wrinkles", "people-fur",
        "hero-probe", "people-inset-shadows", "people-wardrobe", "people-eye-chart", "strand-hair",
        "strand-depth-order", "portrait-dof", "npc-carry-grip", "npc-live-motion", "npc-realism",
    ]) {
        rows[name]["net"] = json!({
            "requires": portrait.into_iter().filter(|&n| n != name).collect::<Vec<_>>(),
            "requires_any": ["metahuman-actor", "metahuman-crowd"],
        });
    }
    rows["far-canopy"]["main"] = json!({"requires": ["foliage-light"]});
    rows
}

pub(super) fn profiles() -> Result<Value> {
    // The tracked profiles model a new installation. An installed actor
    // pack belongs to the running game's report, never to the committed one.
    struct RestoreExternal(bool);
    impl Drop for RestoreExternal {
        fn drop(&mut self) {
            eo_data::external::set_default_enabled(self.0);
        }
    }
    let _restore = RestoreExternal(eo_data::external::default_enabled());
    eo_data::external::set_default_enabled(false);
    let mut profiles = BTreeMap::new();
    for (name, words) in [
        ("bare", ""), ("play", "--play"), ("title", "--ui"),
        ("capture", "--play-look"), ("connected", "--connect local"),
        ("shared", "--play --play-look --quality high --devlogs --no-audio"),
        ("trial", "--play --world-defaults"),
    ] {
        let start: Vec<_> = words.split_whitespace().map(String::from).collect();
        profiles.insert(name, profile(&start)?);
    }
    for tier in crate::quality::Quality::ALL {
        let start = ["--play".to_string(), "--quality".into(), tier.name().into()];
        profiles.insert(tier.name(), profile(&start)?);
    }
    let mut needs: BTreeMap<_, _> = measured::rows().filter(|(_, needs)| !needs.is_empty()).copied().collect();
    needs.insert("car-map-header", &["car-hud"]);
    needs.insert("edge-coverage", &["stable-edges"]);
    needs.insert("motion-coverage", &["edge-coverage"]);
    needs.insert("arbor2", &["arbor"]);
    needs.insert("arbor-fit", &["arbor", "arbor2"]);
    needs.insert("wire-gauge", &["wires"]);
    needs.insert("rt-screen-trace", &["rt-gi"]);
    needs.insert("rt-dynamic-lights", &["rt-local-lights"]);
    needs.insert("probe-defer", &["probe"]);
    needs.insert("street-near-ring", &["streets"]);
    needs.insert("kit-prisms", &["kit", "streets"]);
    needs.insert("kit-part-colliders", &["kit", "streets"]);
    needs.insert("landmark-colliders", &["landmarks"]);
    needs.insert("claimed-prism-swap", &["landmark-colliders"]);
    needs.insert("prop-colliders", &["props"]);
    needs.insert("player-contact", &["remote-bodies"]);
    needs.insert("facade-clutter", &["kit"]);
    needs.insert("house-finishes", &["beaver-house"]);
    for name in ["house-patina", "house-furniture", "house-glazing"] {
        needs.insert(name, &["house-finishes"]);
    }
    needs.insert("house-photo", &["house-furniture"]);
    needs.insert("house-photo-lod", &["house-photo"]);
    needs.insert("adaptive-glass", &["glass-rt"]);
    needs.insert("whole-panes", &["pane-grid"]);
    needs.insert("city-glass", &["city-classes"]);
    needs.insert("volume-classes", &["city-classes"]);
    needs.insert("tunnels", &["structures"]);
    for name in ["tunnel-lamps", "tunnel-portal-sky", "tunnel-mouth-lighting"] {
        needs.insert(name, &["tunnels"]);
    }
    needs.insert("physical-portal-sky", &["tunnel-portal-sky"]);
    needs.insert("coupe-panels", &["local-coupe"]);
    needs.insert("coupe-textures", &["local-coupe"]);
    needs.insert("render", &["bench"]);
    needs.insert("wire-junctions", &["wires"]);
    needs.insert("hot-reload", &["live-editor"]);
    for key in ["record-physics", "replay-physics", "one-cascade"] {
        needs.insert(key, &["bench"]);
    }
    needs.insert("play-round3", &["play-look"]);
    needs.insert("city-planting", &["naip-planting"]);
    needs.insert("props2", &["props"]);
    needs.insert("plant-pictures", &["props", "tree-impostors"]);
    needs.insert("park-tree-pictures", &["props2", "tree-impostors"]);
    needs.insert("tree-volume", &["props2"]);
    needs.insert("leaf-light", &["props2"]);
    needs.insert("natural-leaves", &["props"]);
    needs.insert("photoreal-trees", &["props2"]);
    needs.insert("photoreal-impostors", &["props2", "tree-impostors"]);
    for name in ["street-tree-pack", "leaf-geometry"] {
        needs.insert(name, &["photoreal-trees", "natural-leaves"]);
    }
    needs.insert("tree-forms", &["natural-leaves"]);
    needs.insert("full-crowns", &["tree-forms", "measured-leaves"]);
    needs.insert("nanite-groves", &["nanite-foliage", "grove-trees"]);
    needs.insert("grove-voxels", &["nanite-groves"]);
    needs.insert("grove-ovate", &["nanite-groves"]);
    needs.insert("grove-transmission", &["nanite-groves", "foliage-light"]);
    needs.insert("botanical-box", &["leaf-geometry"]);
    needs.insert("box-growth", &["botanical-box"]);
    needs.insert("leaf-shapes", &["leaf-geometry"]);
    needs.insert("leaf-relief", &["leaf-shapes"]);
    needs.insert("geometry-impostors", &["photoreal-impostors", "leaf-geometry"]);
    needs.insert("plane-crowns", &["photoreal-impostors"]);
    needs.insert("signals", &["props"]);
    needs.insert("virtual-texturing-cache", &["cache", "virtual-texturing"]);
    for name in ["cache-precision", "cache-visibility"] {
        needs.insert(name, &["radiance-cache"]);
    }
    for name in ["icb-ray-draws", "icb-colour-draws"] {
        needs.insert(name, &["icb-draws"]);
    }
    needs.insert("draw-ranges", &["gg3-perf"]);
    for name in ["ped-posts-from-signals", "standpipes-from-facades"] {
        needs.insert(name, &["props2"]);
    }
    for name in ["filbert-steps", "palace-of-fine-arts"] {
        needs.insert(name, &["landmarks", "landmarks2"]);
    }
    for name in ["fillmore-geary-detail", "russian-hill-detail"] {
        needs.insert(name, &["landmarks", "landmarks2", "streets"]);
    }
    needs.insert("hill-outcrops", &["landmarks", "landmarks2", "scan-rocks"]);
    needs.insert("filbert-steps-cache", &["cache", "filbert-steps"]);
    needs.insert("palace-cache", &["cache", "palace-of-fine-arts"]);
    needs.insert("outcrop-cache", &["cache", "hill-outcrops"]);
    needs.insert("russian-hill-detail-cache", &["cache", "russian-hill-detail"]);
    needs.insert("fillmore-geary-detail-cache", &["cache", "fillmore-geary-detail"]);
    for name in eo_landmarks::features::SHORE_GROUND_SWITCHES {
        needs.insert(name, &["gg2-ground"]);
    }
    for name in ["facet-normal-fix", "terrain-detail", "terrain-materials", "sand-detail2"] {
        needs.insert(name, &["gg3-ground"]);
    }
    needs.insert("camera-shake", &["camera-feel"]);
    for (on, _, _) in crate::play::CAMERA_LAYERS {
        needs.insert(&on[2..], &["look", "cine-camera"]);
    }
    for name in ["camera-chroma", "daylight-shoulder", "shade-exposure", "anamorphic-lens"] {
        needs.insert(name, &["look", "cine-camera"]);
    }
    needs.insert("lens-streaks", &["anamorphic", "lens-flare"]);
    needs.insert("sun-bounce", &["far-shadows"]);
    needs.insert("audio-null", &["audio"]);
    needs.insert("npc-dogs", &["npc-life"]);
    for name in ["camera-look", "scene-meter", "lamp-photocell"] {
        needs.insert(name, &["gg2-camera"]);
    }
    for name in ["cirrus2", "sky-day-fade", "photo-season", "live-calendar"] {
        needs.insert(name, &["gg3-sky"]);
    }
    for name in ["pbr-maps-cache", "street-world-cache", "lawn-blades-cache", "structures-cache", "cluster-cache"] {
        needs.insert(name, &["cache"]);
    }
    for name in ["check-max", "check-budget", "occlusion-check", "settle-pace", "photo-bench"] {
        needs.insert(name, &["bench"]);
    }
    needs.insert("slow-spots-ms", &["slow-spots"]);
    needs.insert("devlogs-hud", &["devlogs"]);
    for name in ["perf-hitch-ms", "perf-interval-ms"] {
        needs.insert(name, &["perf-log"]);
    }
    needs.insert("floating-docks", &["landmarks", "landmarks2"]);
    needs.insert("site-driveways", &["gas-station"]);
    for name in ["golden-gate-park", "park-conservatory"] {
        needs.insert(name, &["landmarks"]);
    }
    for name in ["park-materials", "park-habitat", "park-verge-life", "park-polo-hedge",
        "park-trails", "park-birds"] {
        needs.insert(name, &["golden-gate-park"]);
    }
    for name in ["park-ground-cover", "park-margins", "park-aerial-ground", "park-polo-track"] {
        needs.insert(name, &["park-materials"]);
    }
    needs.insert("park-bed-edges", &["park-materials", "park-conservatory"]);
    needs.insert("park-flower-detail", &["park-conservatory"]);
    needs.insert("park-canopy", &["golden-gate-park", "coastal-trees"]);
    needs.insert("park-far-dedupe", &["park-canopy", "lidar-trees"]);
    needs.insert("park-crown-views", &["park-canopy"]);
    needs.insert("park-trees", &["golden-gate-park", "landmarks2", "coastal-trees"]);
    needs.insert("park-cycle-alignment", &["park-polo-track", "streets"]);
    needs.insert("park-cycle-grade", &["park-polo-track", "park-cycle-verge", "streets"]);
    needs.insert("park-cycle-verge", &["park-margins"]);
    needs.insert("park-widths", &["golden-gate-park"]);
    needs.insert("park-upper-track", &["park-margins"]);
    needs.insert("park-upper-wear", &["park-upper-track"]);
    needs.insert("park-bank-relief", &["park-margins", "water"]);
    for name in ["park-bank-flowers", "park-lake-optics"] {
        needs.insert(name, &["golden-gate-park", "water"]);
    }
    needs.insert("dive-site", &["water"]);
    needs.insert("ocean-reef", &["ocean-life"]);
    needs.insert("coastal-habitat", &["ocean-reef"]);
    needs.insert("rocky-reef", &["coastal-habitat"]);
    needs.insert("dive-daylight", &["coastal-habitat", "water-optics"]);
    needs.insert("reef-canopy-light", &["rocky-reef", "water-optics"]);
    for name in ["reef-materials", "reef-kelp", "reef-rocks"] {
        needs.insert(name, &["rocky-reef"]);
    }
    needs.insert("start-underwater", &["water"]);
    needs.insert("boats", &["props", "floating-docks"]);
    for name in ["knoll-ground", "knoll-relief", "bluff-rock", "boulder-surf"] {
        needs.insert(name, &["flora2"]);
    }
    for name in ["coastal-trees", "ground-cover", "hill-rock"] {
        needs.insert(name, &["gg2-vegetation"]);
    }
    needs.insert("gg3-rock", &["gg3"]);
    needs.insert("scan-rocks", &["gg3-rock"]);
    for name in ["cliff-dressing", "surf-rocks", "scan-riprap", "rock-geology", "rock-variety"] {
        needs.insert(name, &["scan-rocks"]);
    }
    needs.insert("boat-motion", &["boats", "water"]);
    needs.insert("boat-interiors", &["boat-motion"]);
    needs.insert("drive-boat", &["boat-motion"]);
    needs.insert("trains", &["subway"]);
    needs.insert("station-textures", &["subway", "subway-art"]);
    for name in ["running-escalators", "lift-interior", "well-daylight"] {
        needs.insert(name, &["subway"]);
    }
    for (name, _) in crate::trains::launch_options(&[], true) {
        if name != "trains" {
            needs.insert(name, &["trains"]);
        }
    }
    needs.insert("rail-gestures", &["rail-riders"]);
    for (name, _) in crate::map_pois::launch_options(&[]) {
        if name != "map-pois" {
            needs.insert(name, &["map-pois"]);
        }
    }
    needs.insert("garage-lights", &["garage-structures"]);
    needs.insert("garage-excavation", &["garage-structures"]);
    needs.insert("garage-arrows", &["garage-deck-finish"]);
    needs.insert("garage-bays", &["garage-deck-finish", "garage-pillars"]);
    needs.insert("garage-enclosure", &["garage-deck-fill"]);
    needs.insert("sward-light", &["turf-sward"]);
    needs.insert("lawn-blades", &["turf"]);
    for name in ["hlod-districts", "hlod-lamps", "hlod-trees", "far-glass", "far-night"] {
        needs.insert(name, &["hlod"]);
    }
    for name in ["far-windows", "tower-panels"] {
        needs.insert(name, &["far-glass"]);
    }
    for name in ["tower-night", "tower-crowns"] {
        needs.insert(name, &["far-night"]);
    }
    for name in ["far-tree-density", "landmark-far-models", "far-paint", "far-fallback", "presidio-rule"] {
        needs.insert(name, &["gg2-far"]);
    }
    needs.insert("bridge-wire-sky", &["bridge-wires"]);
    for name in ["paint-weathering", "concrete2", "leg-cells", "gg-matte"] {
        needs.insert(name, &["bridge-finish"]);
    }
    for name in ["gg-fade", "gg-grime", "gg-underside"] {
        needs.insert(name, &["bridge-finish", "paint-weathering"]);
    }
    needs.insert("gg-concrete-age", &["bridge-finish", "concrete2"]);
    needs.insert("bay-linear-lenses", &["bay-lower-lighting"]);
    needs.insert("bay-upper-lamp-alignment", &["bridge-members"]);
    needs.insert("east-span-optics", &["east-span-lighting"]);
    needs.insert("golden-gate-lens-angles", &["golden-gate-lens-light"]);
    needs.insert("golden-gate-lens-light", &["golden-gate-surfaces", "golden-gate-lamp-housings"]);
    needs.insert("golden-gate-distant-lamps", &["distant-bridge-decks", "golden-gate-surfaces"]);
    needs.insert("golden-gate-road-landings", &["golden-gate-surfaces"]);
    needs.insert("golden-gate-toll-canopy", &["golden-gate-toll-lanes"]);
    needs.insert("golden-gate-toll-cushions", &["golden-gate-toll-canopy"]);
    needs.insert("golden-gate-deck-seals", &["golden-gate-pavement"]);
    needs.insert("golden-gate-exposed-aggregate", &["golden-gate-pavement"]);
    needs.insert("covering-relief", &["window-habits"]);
    needs.insert("yard-plants", &["yard-detail"]);
    needs.insert("plan-yard-ground", &["yard-detail"]);
    needs.insert("front-yards", &["front-walk-floor"]);
    needs.insert("ground-level", &["front-yards"]);
    needs.insert("pcg-opening-trim", &["pcg-city-infill"]);
    needs.insert("cafe-life", &["walk-in-shops"]);
    needs.insert("shared-geometry", &["virtual-geometry"]);
    needs.insert("nanite-pages", &["shared-geometry"]);
    needs.insert("nanite-lod", &["nanite-pages"]);
    needs.insert("nanite-city", &["nanite-lod"]);
    needs.insert("nanite-displacement", &["nanite-city", "uv0-maps"]);
    needs.insert("nanite-foliage", &["nanite-lod"]);
    needs.insert("rt-map-hold", &["rt-shadows"]);
    needs.insert("rt-interior-emitters", &["rt-local-lights"]);
    needs.insert("occluder-light", &["ambient-volume"]);
    needs.insert("ground-bounce", &["ambient-volume"]);
    needs.insert("ground-transport", &["ambient-volume", "ground-bounce", "sky-transport"]);
    needs.insert("house-cycles-pbr", &["enterable-houses", "house-interior-detail", "streets"]);
    needs.insert("pbr-compression", &["pbr-maps"]);
    needs.insert("walk-scoring", &["cc0"]);
    needs.insert("first-solve-warm", &["join-warm"]);
    for name in ["tunnel-curb-alignment", "tunnel-relief-cuts", "tunnel-rock-clearance",
                 "presidio-tunnel-finish", "stockton-side-lighting", "yerba-buena-section"] {
        needs.insert(name, &["tunnels"]);
    }
    needs.insert("yerba-buena-lighting", &["yerba-buena-section"]);
    needs.insert("yerba-buena-vault-finish", &["yerba-buena-lighting"]);
    needs.insert("golden-gate-pylon-silhouette", &["golden-gate-pylons"]);
    for flag in eo_render::street_render::SWITCHES {
        needs.insert(flag.strip_prefix("--no-").unwrap(), &["streets"]);
    }
    needs.insert("street-asphalt-detail", &["street-asphalt-4k", "cc0", "asphalt-cracks", "detail-layer"]);
    needs.insert("vt-paving-feedback", &["streets", "street-pbr", "virtual-texturing"]);
    needs.insert("hill-cover", &["farshore"]);
    needs.insert("hill-relief", &["farshore"]);
    needs.insert("far-canopy", &["hill-cover"]);
    needs.insert("chert-ground", &["flora"]);
    needs.insert("serpentinite", &["flora"]);
    for (name, _) in crate::models::STREET_DETAILS {
        needs.insert(name, &["street-pbr"]);
    }
    needs.insert("aged-aggregate", &["street-pbr", "street-aggregate"]);
    needs.insert("kit-wall-feet", &["kit-detail"]);
    for name in ["yard-objects", "yard-stairs", "yard-wood"] {
        needs.insert(name, &["yard-plants"]);
    }
    needs.insert("mirrored-windows", &["real-windows", "window-joinery", "window-habits", "source-lighting", "hybrid-rooms", "window-glass"]);
    needs.insert("cloud-lab", &["clouds", "volumetric-clouds", "cloud-sculpt"]);
    for &(_, name, parts) in eo_render::room_base::MEMBERS {
        needs.insert(name, parts);
    }
    needs.insert("resident-variants", &["human-proportions", "people-portrait", "metahuman-crowd"]);
    for name in ["npc-carry-grip", "people-wardrobe"] {
        needs.insert(name, &["people-live-pose"]);
    }
    needs.insert("people-inset-shadows", &["people-hd-head", "people-live-pose"]);
    needs.insert("people-eye-chart", &["people-hd-head", "people-live-pose", "people-eyes"]);
    for name in ["people-portrait", "strand-hair"] {
        needs.insert(name, &["people-hd-head", "people-live-pose", "people-hair-hq"]);
    }
    needs.insert("strand-depth-order", &["strand-hair"]);
    needs.insert("hair-break", &["people-variety"]);
    needs.insert("people-depth-contact", &["people-capsules"]);
    needs.insert("struck-joints", &["struck-people"]);
    needs.insert("deck-walkers", &["corridor-traffic", "landmarks"]);
    needs.insert("planet", &["fly-mode"]);
    for name in ["planet-at", "planet-cache", "planet-lumen", "planet-clusters", "planet-package",
        "planet-surface-detail"] {
        needs.insert(name, &["planet"]);
    }
    for name in ["planet-furniture", "planet-trees", "planet-roof-laps"] {
        needs.insert(name, &["planet-package"]);
    }
    for name in ["planet-footways", "planet-cover", "planet-parking"] {
        needs.insert(name, &["planet-package", "planet-surface-detail"]);
    }
    needs.insert("planet-turf", &["planet-cover", "planet-footways", "planet-surface-detail"]);
    needs.insert("planet-ground-albedo", &["planet-surface-detail"]);
    needs.insert("planet-trace-finishes", &["planet-surface-detail", "planet-lumen"]);
    let map_channels: Vec<_> = crate::quality::PBR_SWITCHES.iter()
        .filter(|(_, mask)| mask.is_power_of_two() && mask & eo_render::brdf::PbrFeatures::GLTF != 0)
        .map(|(name, _)| name).collect();
    Ok(json!({"profiles": profiles, "prerequisites": needs,
        "requires_any": {
            "metahumans": ["metahuman-actor", "metahuman-crowd"],
            "tree-forms": ["photoreal-trees", "photoreal-impostors"],
            "park-aaa-assets": ["golden-gate-park", "park-conservatory"],
            "park-birds": ["water", "park-conservatory"],
            "park-lake-optics": ["park-materials", "water-profiles", "water-waves"],
            "park-turf-fibres": ["park-upper-wear", "park-cycle-verge"],
            "park-widths": ["streets", "park-trails"],
            "portrait-dof": ["people-live-pose", "people-hd-head", "people-morphs", "people-sss",
                "people-eyes", "people-hair-hq", "people-wrinkles", "people-fur", "hero-probe"],
            "cluster-cache": ["cluster-geometry", "virtual-geometry", "cluster-hzb"],
            "pbr-maps": map_channels,
            "transport-fast": eo_render::transport::TRANSPORT_SWITCHES,
            "house-cycles-pbr": ["models", "kit", "beaver-house", "supermarket", "gas-station"]
        }, "excluded_by": {
            "start-underwater": ["dive-site", "bench"],
            "city-classes": ["bounded-draws"],
            "cache-visibility": ["rt-gi", "path-trace", "pt-restir-di"],
            "cache-precision": ["rt-gi", "pt-restir-di"],
            "close-camera": ["default-camera"], "low-camera": ["default-camera"],
            "slow-spots": ["bench"], "photo-bench": ["occlusion-check"],
            "check-max": ["occlusion-check"], "check-budget": ["occlusion-check"]
        },
        "inactive": inactive_controls(),
        "mode_requirements": mode_requirements(),
        "implied_by": {"street-dress": ["garage-aprons"]},
        "aliases": {"car-door-animation": "vehicle-entry", "embarcadero": "spawn-subway",
            "train-platform-light": "rail-lighting", "megalights": "restir-di"}}))
}

pub(super) fn summary(raw: &[String]) -> String {
    let inserted = raw.iter().position(|x| x == "--measured-defaults").unwrap_or_default();
    let user = &raw[inserted..];
    let quality = raw.windows(2).rev().find(|p| p[0] == "--quality").map_or("implicit", |p| p[1].as_str());
    let trial = last_switch_in(raw, "world-defaults") == Some(true);
    let disabled = user.iter().filter(|a| a.starts_with("--no-")).count();
    format!("quality {quality}, world trial {trial}, {inserted} launch defaults, {disabled} explicit disables")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn published_examples_parse_in_each_advertised_mode_without_the_users_files() {
        crate::switch_census::isolated_test("switch_census::activation::tests::published_examples_parse_in_each_advertised_mode_without_the_users_files", || {
            let mut exercised = std::collections::BTreeSet::new();
            for mode in ["", "--play", "--play-look", "--connect local", "--ui"] {
                let prefix: Vec<_> = mode.split_whitespace().map(String::from).collect();
                let help = crate::switch_census::launch_help(&prefix).unwrap();
                for (feature, row) in help["controls"].as_object().unwrap() {
                    let Some(sample) = row["argument"]["example"].as_array() else { continue };
                    let mut words: Vec<_> = sample.iter().map(|s| s.as_str().unwrap().to_owned()).collect();
                    assert_eq!(words.first().unwrap(), &format!("--{feature}"));
                    if feature == "settings-layer" {
                        words[1] = eo_data::native_dir().join(&words[1]).to_str().unwrap().to_owned();
                    }
                    if feature != "connect" {
                        words.splice(..0, prefix.iter().cloned());
                    }
                    let result = profile(&words).unwrap();
                    assert_eq!(result["arguments"], json!(words));
                    exercised.insert(feature.clone());
                }
            }
            for name in ["connect", "record-physics", "cc0-res", "cache", "settings-layer", "hud-geo",
                "scale-card-pin", "clip", "one-cascade", "hlod-radius", "collision-threads", "vehicle-scale"] {
                assert!(exercised.contains(name), "{name} has no tested launch");
            }
        });
    }

    #[test]
    fn room_and_tree_choices_reach_the_title_and_connected_renderers() {
        crate::switch_census::isolated_test("switch_census::activation::tests::room_and_tree_choices_reach_the_title_and_connected_renderers", || {
            for mode in ["--ui", "--connect local"] {
                let resolve = |options: &str| {
                    let raw = format!("{mode} {options}").split_whitespace().map(String::from).collect::<Vec<_>>();
                    profile(&raw).unwrap()["resolved"].clone()
                };
                let trees = resolve("--street-trees");
                assert_eq!(trees["street-trees"], true, "{mode}");
                assert_eq!(resolve("--street-trees --no-street-trees")["street-trees"], false);
                if mode == "--connect local" {
                    assert_eq!(resolve("--tree-shadow-detail")["tree-shadow-detail"], true);
                    assert_eq!(resolve("--tree-shadow-detail --no-tree-shadow-detail")["tree-shadow-detail"], false);
                }
                let selected = resolve("--interior-light");
                let excluded = resolve("--interior-light --no-light-field --no-rt-contact --no-prop-room-light --no-one-lawn");
                assert_eq!(selected["interior-light"], true, "{mode}");
                for name in ["light-field", "rt-contact", "prop-room-light", "one-lawn"] {
                    assert_eq!(selected[name], true, "{mode} {name}");
                    assert_eq!(excluded[name], false, "{mode} {name}");
                }
                assert_eq!(resolve("--no-interior-light")["interior-light"], false);
                let direct = resolve("--light-field --no-rt-gi --no-dynamic-lighting");
                assert_eq!(direct["light-field"], true);
                assert_eq!(direct["rt-gi"], false);
                assert_eq!(direct["dynamic-lighting"], false);
            }
        });
    }

    #[test]
    fn the_title_and_play_build_the_same_reef_with_the_same_layer_exclusions() {
        crate::switch_census::isolated_test("switch_census::activation::tests::the_title_and_play_build_the_same_reef_with_the_same_layer_exclusions", || {
            for mode in ["--ui", "--play"] {
                let resolve = |options: &str| {
                    let raw = format!("{mode} {options}").split_whitespace().map(String::from).collect::<Vec<_>>();
                    profile(&raw).unwrap()["resolved"].clone()
                };
                let reef = resolve("--no-underwater-habitats --ocean-life --ocean-reef --coastal-habitat --rocky-reef --reef-materials --water-optics --dive-daylight --dive-detail");
                for layer in ["ocean-life", "ocean-reef", "coastal-habitat", "rocky-reef", "reef-materials", "dive-daylight", "dive-detail"] {
                    assert_eq!(reef[layer], true, "{mode} {layer}");
                }
                let dry = resolve("--underwater-habitats --no-ocean-reef");
                assert_eq!(dry["ocean-life"], true, "{mode}");
                for layer in ["ocean-reef", "coastal-habitat", "rocky-reef", "reef-materials", "dive-daylight", "reef-kelp", "reef-rocks"] {
                    assert_eq!(dry[layer], false, "{mode} {layer}");
                }
                let shade = resolve("--underwater-habitats --no-water-optics --no-reef-kelp");
                assert_eq!(shade["rocky-reef"], true);
                assert_eq!(shade["dive-daylight"], false);
                assert_eq!(shade["reef-canopy-light"], false);
                assert_eq!(shade["reef-kelp"], false);
            }
        });
    }

    #[test]
    fn launch_overrides_separate_the_shared_look_and_tree_occlusion_layers() {
        crate::switch_census::isolated_test("switch_census::activation::tests::launch_overrides_separate_the_shared_look_and_tree_occlusion_layers", || {
            let resolve = |line: &str| {
                let raw = line.split_whitespace().map(String::from).collect::<Vec<_>>();
                profile(&raw).unwrap()
            };
            let line = "--play --play-look --quality high --no-play-look";
            let raw = line.split_whitespace().map(String::from).collect::<Vec<_>>();
            assert_eq!(measured::launch_line(&raw, || false), None);
            let plain = resolve(line);
            assert_eq!(plain["resolved"]["play-look"], false);
            // Vehicle and daily routine choices are independent of the renderer preset.
            let explicit = resolve("--play --quality high --no-play-look");
            assert_eq!(plain["inserted"], explicit["inserted"]);
            assert_eq!(plain["resolved"], explicit["resolved"]);
            assert_eq!(plain["resolved"]["measured-defaults"], false);
            let restored = resolve("--play --no-play-look --play-look");
            assert_eq!(restored["resolved"]["play-look"], true);
            assert_eq!(restored["resolved"]["measured-defaults"], true);
            assert_eq!(restored["inserted"], resolve("--play --play-look")["inserted"]);
            for start in ["--play --world-defaults", "--play-look --world-defaults"] {
                let disabled = resolve(&format!("{start} --no-canopy-shade"));
                assert_eq!(disabled["resolved"]["canopy-shade"], false);
                assert_eq!(disabled["resolved"]["canopy-light"], true);
                let shade = resolve(&format!("{start} --canopy-shade"));
                assert_eq!(shade["resolved"]["canopy-shade"], true);
                assert_eq!(shade["resolved"]["canopy-light"], true);
                let off = resolve(&format!("{start} --no-canopy-light --no-canopy-shade"));
                assert_eq!(off["resolved"]["canopy-light"], false);
                assert_eq!(off["resolved"]["canopy-shade"], false);
            }
        });
    }

    #[test]
    fn each_launch_builds_the_camera_mask_and_obeys_its_disable_switch() {
        crate::switch_census::isolated_test("switch_census::activation::tests::each_launch_builds_the_camera_mask_and_obeys_its_disable_switch", || {
            for mode in ["--ui", "--connect local", "", "--play --quality low", "--play --quality medium", "--play-look"] {
                for (disable, enabled) in [("", true), ("--no-cine-camera", false)] {
                    let args = format!("{mode} --look cinematic --cine-camera --anamorphic --lens-streaks {disable}");
                    let raw = args.split_whitespace().map(String::from).collect::<Vec<_>>();
                    let choices = &profile(&raw).unwrap()["resolved"];
                    for name in ["cine-camera", "lens-flare", "lens-streaks"] {
                        assert_eq!(choices[name], enabled, "{args} {name}");
                    }
                }
            }
        });
    }

    #[test]
    fn connected_detail_does_not_grant_local_control_of_walkers() {
        crate::switch_census::isolated_test("switch_census::activation::tests::connected_detail_does_not_grant_local_control_of_walkers", || {
            let select = |extra: &str| {
                let line = format!("--connect local --metahuman-crowd local --people-portrait --npc-hero --npc-carry-grip {extra}");
                profile(&line.split_whitespace().map(String::from).collect::<Vec<_>>()).unwrap()["resolved"].clone()
            };
            let detail = select("");
            assert_eq!(detail["npc-carry-grip"], true);
            assert_eq!(detail["npc-dogs"], false);
            assert_eq!(detail["npc-life"], false);
            for exclusion in ["--no-people-live-pose", "--no-people-portrait", "--no-npc-carry-grip"] {
                assert_eq!(select(exclusion)["npc-carry-grip"], false, "{exclusion}");
            }
            assert_eq!(select("--npc-daily --npc-life")["npc-dogs"], true);
            let gated = select("--npc-daily --npc-life --no-npc-dogs");
            assert_eq!(gated["npc-dogs"], false);
            assert_eq!(gated["npc-life"], true);
            assert_eq!(gated["vehicle-entry"], false);
        });
    }

    #[test]
    fn approved_street_and_plant_details_follow_fresh_play_and_individual_overrides() {
        crate::switch_census::isolated_test("switch_census::activation::tests::approved_street_and_plant_details_follow_fresh_play_and_individual_overrides", || {
            let details = [
                "wire-gauge", "wire-junctions", "tree-walk-room", "arbor-fit",
                "fern-pinnae", "ivy-albedo", "verge-bark",
            ];
            let presets = profiles().unwrap();
            for (mode, launch) in presets["profiles"].as_object().unwrap() {
                let enabled = matches!(mode.as_str(), "play" | "capture" | "shared" | "high" | "hyper" | "trial");
                for name in details {
                    assert_eq!(launch["resolved"][name], enabled, "{mode} {name}");
                }
            }
            let launch = measured::completed(&["--play".into()]).unwrap();
            let trees = crate::play::parse_play_for_test(&launch).unwrap().props2;
            let mut cook = trees.veg.cook_flags();
            cook.arbor2 = trees.arbor && trees.arbor2;
            cook.arbor_fit = cook.arbor2 && trees.arbor_fit;
            assert_eq!(cook.effective(), eo_props::arbor_attach::play_look_flags());
            for mode in ["--play", "--play-look"] {
                let choices = |extra: &str| {
                    let line = format!("{mode} {extra}");
                    let raw = line.split_whitespace().map(String::from).collect::<Vec<_>>();
                    profile(&raw).unwrap()["resolved"].clone()
                };
                let normal = choices("");
                let all = details.map(|name| format!("--{name}")).join(" ");
                assert_eq!(normal, choices(&all), "{mode} needs no extra switches");
                for name in details {
                    let mut expected = normal.clone();
                    expected[name] = json!(false);
                    assert_eq!(choices(&format!("--no-{name}")), expected, "{mode} --no-{name}");
                    assert_eq!(choices(&format!("--no-{name} --{name}")), normal, "{mode} --{name}");
                }
                let off = details.map(|name| format!("--no-{name}")).join(" ");
                let disabled = choices(&off);
                for name in details {
                    assert_eq!(disabled[name], false, "{mode} {name}");
                }
                assert_eq!(disabled["plant-detail"], false);
                // The world trial also selects the independent plant casting rule.
                let trial = choices("--world-defaults");
                assert_eq!(trial["plant-cast-rule"], true);
                let mut expected = trial;
                for name in details {
                    expected[name] = json!(false);
                }
                assert_eq!(expected["plant-detail"], true);
                assert_eq!(choices(&format!("--world-defaults {off}")), expected);
                expected["plant-cast-rule"] = json!(false);
                expected["plant-detail"] = json!(false);
                for last in ["--no-plant-cast-rule", "--no-plant-detail"] {
                    assert_eq!(choices(&format!("--world-defaults {off} {last}")), expected);
                }
                for (parent, children) in [
                    ("props2", &["wires", "wire-gauge", "wire-junctions"][..]),
                    ("street-trees", &["tree-walk-room"]),
                    ("arbor", &["arbor-fit"]),
                    ("arbor2", &["arbor-fit"]),
                    ("plant-detail", &["fern-pinnae", "ivy-albedo", "verge-bark"]),
                ] {
                    let without = choices(&format!("--no-{parent}"));
                    for &child in children {
                        assert_eq!(without[child], false, "{mode} --no-{parent} left {child} active");
                    }
                }
            }
        });
    }

    #[test]
    fn the_seven_trials_and_plant_disables_reach_each_client_renderer() {
        crate::switch_census::isolated_test("switch_census::activation::tests::the_seven_trials_and_plant_disables_reach_each_client_renderer", || {
            let plants = [
                "fern-pinnae", "ivy-albedo", "verge-bark", "bank-casters",
                "plant-cast-rule", "plant-bark", "shrub-leaves",
            ];
            let seven = [
                "wire-gauge", "wire-junctions", "tree-walk-room", "arbor-fit",
                "fern-pinnae", "ivy-albedo", "verge-bark",
            ];
            // Exercise each control on the original unexpanded baseline, including the group veto.
            for mode in ["--play --no-measured-defaults", "--play-look --no-measured-defaults", "--ui", "--connect local"] {
                let resolve = |extra: &str| {
                    let line = format!("{mode} {extra}");
                    let args = line.split_whitespace().map(String::from).collect::<Vec<_>>();
                    profile(&args).unwrap_or_else(|e| panic!("{line}: {e}"))["resolved"].clone()
                };
                let base = resolve("");
                for name in seven {
                    assert_eq!(base[name], false, "{mode} {name} before measured defaults");
                }
                let choices = seven.map(|name| format!("--{name}")).join(" ");
                let chosen = resolve(&format!("--arbor --arbor2 {choices}"));
                for name in seven {
                    assert_eq!(chosen[name], true, "{mode} {name}");
                }
                assert_eq!(chosen["plant-detail"], true);
                assert_eq!(resolve("--arbor-fit --arbor --no-arbor2")["arbor-fit"], false);
                let missing = resolve("--arbor-fit --arbor2 --no-arbor");
                assert_eq!(missing["arbor-fit"], false);
                assert_eq!(missing["arbor2"], false);
                for part in plants {
                    let isolated = resolve(&format!("--no-{part} --{part}"));
                    assert_eq!(isolated["plant-detail"], true, "{mode} {part}");
                    for name in plants {
                        assert_eq!(isolated[name], name == part, "{mode} {part} affected {name}");
                    }
                    for off in [
                        format!("--{part} --no-{part}"),
                        format!("--{part} --no-plant-detail"),
                        format!("--no-plant-detail --{part}"),
                    ] {
                        let disabled = resolve(&off);
                        assert_eq!(disabled["plant-detail"], false, "{mode} {off}");
                        for name in plants {
                            assert_eq!(disabled[name], false, "{mode} {off} left {name} active");
                        }
                    }
                }
                let separate = resolve("--plant-bark --shrub-leaves --no-plant-bark");
                assert_eq!(separate["plant-bark"], false);
                assert_eq!(separate["shrub-leaves"], true);
                assert_eq!(separate["plant-detail"], true);
            }
        });
    }

    #[test]
    fn the_report_distinguishes_connected_authority_from_selectable_render_layers() {
        crate::switch_census::isolated_test("switch_census::activation::tests::the_report_distinguishes_connected_authority_from_selectable_render_layers", || {
            let read = |line: &str| {
                let raw = line.split_whitespace().map(String::from).collect::<Vec<_>>();
                crate::switch_census::launch_help(&raw).unwrap()
            };
            let client = read("--connect local --jump-assist --npc-voice --animal-sounds --gas-station --no-external");
            for name in ["jump-assist", "npc-voice", "animal-sounds", "gas-station"] {
                assert_eq!(client["resolved"][name], false, "{name}");
                assert!(client["controls"][name]["inactive_reason"].as_str().is_some_and(|reason| !reason.is_empty()));
            }
            // Check each request alone. A preset could otherwise turn another
            // request back off and conceal a client-side simulation.
            for name in [
                "animal-sounds", "audio-cues", "crows", "gas-station", "jump-assist",
                "npc-behavior", "npc-living", "npc-llm-mind", "npc-raw-dialogue",
                "npc-stories", "npc-voice", "pigeons", "site-driveways", "supermarket",
            ] {
                let single = read(&format!("--connect local --{name}"));
                assert_eq!(single["resolved"][name], false, "{name}");
                assert!(single["controls"][name]["inactive_reason"]
                    .as_str()
                    .is_some_and(|reason| !reason.is_empty()), "{name}");
            }
            assert_eq!(client["controls"]["vehicle-occupants"]["requires"], json!(["npc-daily"]));
            assert_eq!(client["controls"]["people-portrait"]["requires_any"], json!(["metahuman-actor", "metahuman-crowd"]));
            let play = read("--play --world-defaults --no-street-dress");
            assert!(play["controls"]["jump-assist"].get("inactive_reason").is_none());
            assert_eq!(play["implied_by"]["street-dress"], json!(["garage-aprons"]));
            assert_eq!(play["resolved"]["street-dress"], true);
            let off = read("--play --world-defaults --no-garage-aprons --no-street-dress");
            assert_eq!(off["resolved"]["street-dress"], false);
        });
    }

    #[test]
    fn numeric_launch_readings_keep_native_limits_modes_and_user_data_separate() {
        crate::switch_census::isolated_test("switch_census::activation::tests::numeric_launch_readings_keep_native_limits_modes_and_user_data_separate", || {
            let inspect = |words: &str| {
                let line = words.split_whitespace().map(String::from).collect::<Vec<_>>();
                crate::switch_census::launch_help(&line).unwrap()
            };
            let walk = inspect("--play --bench --frames 11 --capture --capture-every 0 --collision-threads 0 --width 1440 --width 1920 --time 8 --time-of-day 14.5 --out private-path");
            let p = &walk["parameters"];
            assert_eq!(p["frames"], 11);
            assert_eq!(p["width"], 1920);
            assert_eq!(p["time"], 14.5);
            assert_eq!(p["time-of-day"], 14.5);
            assert_eq!(p["collision-threads"], 1);
            assert_eq!(p["capture-every"], 1);
            assert!(p.get("height").is_none() && p.get("out").is_none());
            assert!(!walk.to_string().contains("private-path"));
            let flight = inspect("--play-look --hlod-radius 2800 --hlod-threads 0 --hlod-pages 480 --hlod-max-pages 192 --hlod-upload-mb 3.5 --hlod-texel 0.5 --kit-threads 0 --stream-threads 0 --shadow-map 16384");
            let p = &flight["parameters"];
            for k in ["hlod-threads", "kit-threads", "stream-threads"] {
                assert_eq!(p[k], 1, "{k}");
            }
            assert_eq!(p["hlod-pages"], 480);
            assert_eq!(p["hlod-max-pages"], 192);
            assert_eq!(p["hlod-radius"], 2800.0);
            assert_eq!(p["hlod-upload-mb"], 3.5);
            assert_eq!(p["hlod-texel"], 0.5);
            assert_eq!(p["shadow-map"], 8192);
            let online = inspect("--connect local --name private-name --net-bench --seconds 7 --bots 3 --frames 80 --net-sim 80,20,2 --day-rate 3");
            let p = &online["parameters"];
            assert_eq!(p["bots"], 3);
            assert_eq!(p["seconds"], 7.0);
            assert_eq!(p["frames"], 80);
            assert_eq!(p["day-rate"], 3.0);
            assert_eq!(p["net-sim"], json!([80.0,20.0,2.0]));
            assert!(!online.to_string().contains("private-name"));
            assert!(p.get("connect").is_none());
            assert_eq!(inspect("--ui --width 1440 --height 900")["parameters"]["height"], 900);
            assert_eq!(inspect("--play")["parameters"].get("collision-threads"), None);
        });
    }

    #[test]
    fn streaming_and_profile_arguments_reach_the_native_builders() {
        crate::switch_census::isolated_test("switch_census::activation::tests::streaming_and_profile_arguments_reach_the_native_builders", || {
            let raw = "--stream-threads 3 --stream-radius 1300 --kit-threads 2 --upload-budget-mb 4 --kit-arena-vertices 123456 --kit-arena-indices 234567 --kit-arena-objects 45678 --kit-near-load 260 --kit-mid-load 880 --texture-pool-mb 768 --far 8000 --shadow-map 2048 --width 1440 --height 900 --msaa 4 --sky-quality high --world-time 640 --moon-day 11 --sun-year 2028 --render-scale 0.75 --drs-min 0.5"
                .split_whitespace().map(String::from).collect::<Vec<_>>();
            let args = crate::parse_args_from(&raw).unwrap();
            assert_eq!((args.stream_threads, args.kit_threads, args.upload_budget), (3, 2, 4 * 1024 * 1024));
            assert_eq!(args.stream_radius, 1300.0);
            assert_eq!((args.kit_vertices, args.kit_indices, args.kit_objects), (123456, 234567, 45678));
            assert_eq!((args.kit_radii.near_load, args.kit_radii.mid_load, args.kit_radii.mid_drop), (260.0, 880.0, 960.0));
            assert_eq!((args.width, args.height, args.msaa, args.look.shadow_map), (1440, 900, 4, 2048));
            assert_eq!(args.far, 8000.0);
            assert_eq!(args.look.sky.quality, 2);
            assert_eq!(args.look.sky.world_time_s, 640.0);
            assert_eq!(args.look.sky.moon_day, 11.0);
            assert_eq!(args.look.sky.render_scale, 0.75);
            assert_eq!(args.look.sky.drs_min_scale, 0.5);
            assert_eq!(eo_look::light_truth::LightTruth::from_args(&raw).sun_year, 2028);
            assert_eq!(eo_render::pbr_pipeline::pool_mb_from_args(&raw), 768);
        });
    }

    #[test]
    fn benchmark_arguments_set_the_matching_path_limits_and_capture_selection() {
        crate::switch_census::isolated_test("switch_census::activation::tests::benchmark_arguments_set_the_matching_path_limits_and_capture_selection", || {
            let parse = |line: &str| crate::parse_args_from(&line.split_whitespace().map(String::from).collect::<Vec<_>>());
            let args = parse("--bench --warmup 22 --frames 85 --drive-frames 128 --segments drive,sidewalk_walk --one-cascade 1 --view-predict-s 0.25 --view-hold-s 1.5 --view-margin-deg 7 --worst-frames 4 --multiply 2 --budget-ms 10").unwrap();
            assert_eq!((args.warmup, args.frames, args.drive_frames, args.multiply), (22, 85, 128, 2));
            assert_eq!(args.segments.unwrap(), ["drive", "sidewalk_walk"]);
            assert_eq!(args.perf.one_cascade, Some(1));
            assert_eq!(args.perf.worst_frames, 4);
            assert_eq!(args.budget_ms, Some(10.0));
            let detail = args.perf.view_detail;
            assert_eq!((detail.predict_s, detail.hold_s, detail.margin_deg), (0.25, 1.5, 7.0));
            assert!(parse("--bench --check-max --one-cascade 1").is_err());
            assert!(parse("--bench --one-cascade 4").is_err());
            assert!(parse("--bench --budget-ms 0").is_err());
            assert!(parse("--bench --frames 900 --warmup 200").is_err());
            for flag in ["--shots", "--clip", "--scene-cards", "--scale-card"] {
                let example = crate::switch_census::argument_example(flag);
                let words = example.map_or_else(|| vec![flag.to_string()], |v| v["example"].as_array().unwrap()
                    .iter().map(|s| s.as_str().unwrap().to_owned()).collect());
                let scene = crate::parse_args_from(&words).unwrap();
                assert!(scene.bench);
                assert_eq!(profile(&words).unwrap()["resolved"][&flag[2..]], true);
            }
        });
    }

    #[test]
    fn value_examples_use_complete_launches_and_keep_private_operands_out_of_help() {
        crate::switch_census::isolated_test("switch_census::activation::tests::value_examples_use_complete_launches_and_keep_private_operands_out_of_help", || {
            use crate::switch_census::argument_example;
            let check = |flag: &str, supported: &[&str]| {
                let example = argument_example(flag).expect(flag);
                assert_eq!(example["modes"], json!(supported), "{flag}");
                example["example"].as_array().unwrap().iter()
                    .map(|word| word.as_str().unwrap().to_owned()).collect::<Vec<_>>()
            };
            let modes = &["main", "main_play_look", "play", "net", "ui"];
            let connect = check("--connect", &["net"]);
            assert_eq!(connect, ["--connect", "local"]);
            assert_eq!(profile(&connect).unwrap()["resolved"]["connect"], true);
            for key in ["record-physics", "replay-physics"] {
                let flag = format!("--{key}");
                let mut line = vec!["--play".to_string()];
                line.extend(check(&flag, &["play"]));
                let result = profile(&line).unwrap();
                assert_eq!(result["resolved"][key], true);
                line.retain(|word| word != "--bench");
                assert!(profile(&line).is_err());
            }
            let light = check("--one-cascade", &["main", "main_play_look"]);
            assert_eq!(profile(&light).unwrap()["resolved"]["one-cascade"], true);
            let mut screen = vec!["--ui".to_owned()];
            screen.extend(check("--capture-ui", &["ui"]));
            let ui = profile(&screen).unwrap();
            assert_eq!(ui["resolved"]["capture-ui"], true);
            assert_eq!(ui["resolved"]["settings-apply"], false);
            check("--cache", modes);
            check("--texture-pool-mb", modes);
            let settings = check("--settings-layer", &["main", "main_play_look", "play", "net"]);
            let sample = eo_data::native_dir().join(&settings[1]);
            let contents = std::fs::read_to_string(sample).unwrap();
            assert_eq!(contents, eo_data::scoped::Layer::default().text().unwrap());
            let help = crate::switch_census::launch_help(&["--connect", "local", "--name", "private-test-name"].map(String::from)).unwrap();
            assert!(!help.to_string().contains("private-test-name"));
            assert!(help["controls"]["connect"]["on"].is_null());
            assert_eq!(help["controls"]["connect"]["argument"]["example"], json!(connect));
        });
    }

    #[test]
    fn capture_and_ground_requests_follow_native_readers_and_their_parent_controls() {
        crate::switch_census::isolated_test("switch_census::activation::tests::capture_and_ground_requests_follow_native_readers_and_their_parent_controls", || {
            let read = |words: &str| {
                let line = words.split_whitespace().map(String::from).collect::<Vec<_>>();
                profile(&line).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look"] {
                let defaults = read(mode);
                for key in ["photo-mode", "hillside-grounding", "osm-way-tags", "city-planting", "city-lithology",
                    "dolores-palm-records", "mountain-collision", "chinatown", "real-stature", "steer-slew",
                    "uv0-maps", "cladding-flood", "view-detail"] {
                    assert_eq!(defaults[key], true, "{mode} {key}");
                    assert_eq!(read(&format!("{mode} --no-{key}"))[key], false, "{mode} {key}");
                }
                for key in ["capture", "player-stance", "parked-occupants", "open-scrub", "switch-report"] {
                    assert_eq!(read(&format!("{mode} --{key}"))[key], true, "{mode} {key}");
                }
                assert_eq!(read(&format!("{mode} --no-naip-planting"))["city-planting"], false);
            }
            for key in ["scene-cards", "scale-card", "capture-lock", "sync-capture", "underpass-dressing"] {
                assert_eq!(read(&format!("--{key}"))[key], true, "{key}");
            }
            assert_eq!(read("--no-night-lift")["night-lift"], false);
            assert_eq!(read("--sensor-noise")["sensor-noise"], true);
            assert_eq!(read("--sensor-noise --no-sensor-noise")["sensor-noise"], false);
            assert!(profile(&["--connect", "local", "--no-osm-way-tags"].map(String::from)).is_err());
        });
    }

    #[test]
    fn group_actions_and_look_arguments_keep_order_and_effects() {
        crate::switch_census::isolated_test("switch_census::activation::tests::group_actions_and_look_arguments_keep_order_and_effects", || {
            let read = |words: &str| {
                let line = words.split_whitespace().map(String::from).collect::<Vec<_>>();
                profile(&line).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--ui", "--connect local", "--play-look", ""] {
                let active = read(&format!("{mode} --flags-off --flags-prefix cloud --flags on --look cinematic"));
                assert_eq!(active["flags-off"], true);
                assert_eq!(active["flags-on"], true);
                assert_eq!(active["flags-toggle"], false);
                assert_eq!(active["clouds"], true);
                assert_eq!(active["look"], true);
                let reduced = read(&format!("{mode} --flags=on --flags-prefix cloud --flags-toggle --look cinematic --no-look"));
                assert_eq!(reduced["clouds"], false);
                assert_eq!(reduced["flags-toggle"], true);
                assert_eq!(reduced["look"], false);
                assert_eq!(read(&format!("{mode} --no-flags"))["flags-off"], true);
                for (line, enabled) in [("--megalights --no-restir-di", false), ("--no-megalights --restir-di", true)] {
                    assert_eq!(read(&format!("{mode} {line}"))["restir-di"], enabled);
                }
            }
        });
    }

    #[test]
    fn app_entry_points_report_the_selected_window_settings_and_editor_permissions() {
        crate::switch_census::isolated_test("switch_census::activation::tests::app_entry_points_report_the_selected_window_settings_and_editor_permissions", || {
            let read = |words: &str| {
                let line = words.split_whitespace().map(String::from).collect::<Vec<_>>();
                profile(&line).unwrap()["resolved"].take()
            };
            let play = read("--play");
            assert_eq!(play["play"], true);
            assert_eq!(play["play-look"], true);
            assert_eq!(play["play-round3"], false);
            assert_eq!(play["live-editor"], cfg!(unix));
            assert_eq!(play["hot-reload"], cfg!(unix));
            assert_eq!(play["settings-apply"], true);
            let locked = read("--play --no-settings-apply --no-hot-reload");
            assert_eq!(locked["settings-apply"], false);
            assert_eq!(locked["hot-reload"], false);
            assert_eq!(locked["live-editor"], cfg!(unix));
            for mode in ["--play --bench", "--play --no-live-editor"] {
                let row = read(mode);
                assert_eq!(row["hot-reload"], false);
                assert_eq!(row["live-editor"], false);
            }
            assert_eq!(read("--play --bench")["settings-apply"], false);
            assert_eq!(read("--ui")["settings-apply"], true);
            assert_eq!(read("--ui --no-settings-apply")["settings-apply"], false);
            assert_eq!(read("--ui")["ui"], true);
            assert_eq!(read("--ui-bench")["ui"], false);
            assert_eq!(read("--connect local")["hud"], true);
            assert_eq!(read("--connect local --no-hud")["hud"], false);
            assert_eq!(read("--play --no-play-look --play-round3")["play-round3"], false);
            for mode in ["--play", "--play-look"] {
                let active = read(&format!("{mode} --play-round3"));
                assert_eq!(active["play-look"], true);
                assert_eq!(active["play-round3"], true);
                assert_eq!(active["pier-piles"], true);
                let killed = read(&format!("{mode} --play-round3 --no-play-round3"));
                assert_eq!(killed["play-round3"], false);
                assert_eq!(killed["pier-piles"], false);
            }
        });
    }

    #[test]
    fn sign_bus_and_atlas_choices_reach_the_art_builders_in_every_launch_mode() {
        crate::switch_census::isolated_test("switch_census::activation::tests::sign_bus_and_atlas_choices_reach_the_art_builders_in_every_launch_mode", || {
            let read = |words: &str| {
                let line = words.split_whitespace().map(String::from).collect::<Vec<_>>();
                profile(&line).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look", "--ui", "--connect local", ""] {
                for on in [false, true] {
                    let switches = if on {
                        "--no-muni-livery --muni-livery --no-sign-legends --sign-legends --no-even-sign-strokes --even-sign-strokes"
                    } else {
                        "--muni-livery --no-muni-livery --sign-legends --no-sign-legends --even-sign-strokes --no-even-sign-strokes --no-atlas2"
                    };
                    let active = read(&format!("{mode} {switches}"));
                    assert_eq!(eo_props::overhead::sign_legends(), on, "{mode}");
                    assert_eq!(eo_props::sign_atlas::art::even_strokes(), on, "{mode}");
                    assert_eq!(eo_render::agents::muni_livery(), on, "{mode}");
                    for key in ["even-sign-strokes", "sign-legends", "muni-livery", "atlas2"] {
                        assert_eq!(active[key], on, "{mode} {key}");
                    }
                }
                let clean = read(mode);
                assert_eq!(clean["muni-livery"], false);
                assert_eq!(clean["even-sign-strokes"], true);
                assert_eq!(clean["sign-legends"], true);
            }
            let proof = read("--play-look --prop-inventory --record-heights");
            for key in ["prop-inventory", "record-heights"] {
                assert_eq!(proof[key], true);
                assert_eq!(read("--play")[key], false);
            }
        });
    }

    #[test]
    fn native_launch_values_preserve_cove_dependencies_and_independent_lighting() {
        crate::switch_census::isolated_test("switch_census::activation::tests::native_launch_values_preserve_cove_dependencies_and_independent_lighting", || {
            for mode in ["--play", "--play-look"] {
                let read = |flags: &str| {
                    let line = format!("{mode} {flags}").split_whitespace().map(String::from).collect::<Vec<_>>();
                    profile(&line).unwrap()["resolved"].take()
                };
                let on = read("");
                let dry = read("--no-cove-detail");
                for key in ["cove-detail", "cove-pile-contact", "cove-sediment", "black-point-rockweed"] {
                    assert_eq!(on[key], true, "{mode} {key}");
                    assert_eq!(dry[key], false, "{mode} {key}");
                    assert_eq!(read(&format!("--no-{key}"))[key], false, "{mode} {key}");
                }
                let rocks = read("--no-black-point-intertidal");
                assert_eq!(rocks["black-point-rockweed"], false);
                assert_eq!(rocks["cove-pile-contact"], true);
                let simple = read("--no-dome-yield --no-models --no-cluster-models");
                for key in ["dome-yield", "models", "cluster-models"] {
                    assert_eq!(on[key], true, "{mode} {key}");
                    assert_eq!(simple[key], false, "{mode} {key}");
                }
                assert_eq!(simple["dome-env"], true);
                assert_eq!(read("--no-grass2")["meadow-cover"], false);
                assert_eq!(read("--no-grass2")["blade-shading"], false);
                assert_eq!(read("--no-blade-shading")["meadow-cover"], true);
            }
        });
    }

    #[test]
    fn lighting_groups_preserve_overrides_and_expose_the_actual_trace_requests() {
        crate::switch_census::isolated_test("switch_census::activation::tests::lighting_groups_preserve_overrides_and_expose_the_actual_trace_requests", || {
            for mode in ["--play", "--play-look", "--ui", "--connect local"] {
                let read = |flags: &str| {
                    let line: Vec<_> = format!("{mode} {flags}").split_whitespace().map(String::from).collect();
                    profile(&line).unwrap()["resolved"].take()
                };
                let active = read("--realtime-gi --rt-local-lights --rt-gi --rt-dynamic-lights --rt-screen-trace --train-platform-light");
                for key in ["realtime-gi", "unified-gi", "rt-gi", "rt-local-lights", "rt-dynamic-lights",
                    "rt-screen-trace", "rail-lighting"] {
                    assert_eq!(active[key], true, "{mode} {key}");
                }
                let reduced = read("--realtime-gi --no-unified-gi --no-rt-local-lights --rt-dynamic-lights --no-rt-gi --rt-screen-trace --rail-lighting --no-train-platform-light");
                assert_eq!(reduced["realtime-gi"], true);
                for key in ["unified-gi", "rt-gi", "rt-local-lights", "rt-dynamic-lights", "rt-screen-trace", "rail-lighting"] {
                    assert_eq!(reduced[key], false, "{mode} {key}");
                }
                let manual = read("--no-realtime-gi --unified-gi --no-train-platform-light --rail-lighting");
                assert_eq!(manual["realtime-gi"], false);
                assert_eq!(manual["unified-gi"], true);
                assert_eq!(manual["rail-lighting"], true);
                assert_eq!(read("--no-cinematic-surfaces --cinematic-surfaces")["cinematic-surfaces"], false);
            }
            for mode in ["--play", "--play-look"] {
                let read = |flags: &str| {
                    let line = format!("{mode} {flags}").split_whitespace().map(String::from).collect::<Vec<_>>();
                    profile(&line).unwrap()["resolved"].take()
                };
                let optics = read("--real-sun --true-dark --luminance-view --one-lux-scale --photoreal --no-light-balance --shade-fix");
                for key in ["real-sun", "true-dark", "luminance-view", "one-lux-scale", "shade-fix"] {
                    assert_eq!(optics[key], true, "{mode} {key}");
                }
                assert_eq!(optics["light-balance"], false);
                let restored = read("--no-real-sun --real-sun --no-true-dark --true-dark --no-luminance-view --no-one-lux-scale --no-shade-fix");
                for key in ["real-sun", "true-dark", "luminance-view", "one-lux-scale", "shade-fix"] {
                    assert_eq!(restored[key], false, "{mode} {key}");
                }
                assert_eq!(read("--far-lamp-photometry")["far-lamp-photometry"], false);
                assert_eq!(read("--visible-bounce --no-visible-bounce")["visible-bounce"], false);
                assert_eq!(read("--no-lamp-glow --lamp-glow")["lamp-glow"], true);
                assert_eq!(read("--no-prop-far-shadow")["prop-far-shadow"], false);
            }
        });
    }

    #[test]
    fn site_reports_preserve_landmark_dependencies_and_corridor_overrides() {
        crate::switch_census::isolated_test("switch_census::activation::tests::site_reports_preserve_landmark_dependencies_and_corridor_overrides", || {
            for mode in ["--play", "--play-look"] {
                let read = |flags: &[&str]| {
                    let mut args = vec![mode.to_owned()];
                    args.extend(flags.iter().map(|s| s.to_string()));
                    profile(&args).unwrap()["resolved"].take()
                };
                let defaults = read(&[]);
                let bare = read(&["--no-landmarks2"]);
                for name in ["palace-approach", "palace-event-hall", "dolores-landmarks", "dolores-park",
                    "dolores-life", "embarcadero-detail", "market-street-detail", "market-street-detail-cache"] {
                    assert_eq!(defaults[name], true, "{mode} {name}");
                    assert_eq!(bare[name], false, "{mode} {name}");
                    assert_eq!(read(&[&format!("--no-{name}")])[name], false, "{mode} {name}");
                }
                assert_eq!(read(&["--no-dolores-park"])["dolores-landmarks"], true);
                assert_eq!(read(&["--no-park-materials"])["dolores-life"], true);
                assert_eq!(defaults["palace-verge"], false);
                let approach = read(&["--palace-verge"]);
                for layer in ["palace-approach", "palace-cinematic", "palace-garden", "palace-verge"] {
                    assert_eq!(approach[layer], true, "{mode} {layer}");
                    assert_eq!(read(&[&format!("--no-{layer}"), "--palace-verge"])["palace-verge"], false);
                }
                for off in ["--no-cache", "--no-market-street-detail", "--no-streets"] {
                    assert_eq!(read(&[off])["market-street-detail-cache"], false);
                }
                assert_eq!(read(&["--no-market-street-detail", "--market-street-detail"])["market-street-detail"], true);
            }
            for start in ["--play", "--play-look", "--ui", "--connect local"] {
                for (flags, on) in [("--market-corridor-look --no-plaza-surveys", true),
                    ("--market-corridor-look --no-market-corridor-look", false), ("", false)] {
                    let args = format!("{start} {flags}").split_whitespace().map(String::from).collect::<Vec<_>>();
                    let result = profile(&args).unwrap();
                    assert_eq!(result["resolved"]["plaza-surveys"], !on);
                    assert_eq!(eo_landmarks::features::plaza_surveys(), !on);
                    assert_eq!(result["resolved"]["market-corridor-look"], on);
                    assert_eq!(eo_render::street_pbr::market_corridor_look(), on);
                }
            }
        });
    }

    #[test]
    fn home_finishes_require_a_loaded_model_and_keep_independent_glazing() {
        crate::switch_census::isolated_test("switch_census::activation::tests::home_finishes_require_a_loaded_model_and_keep_independent_glazing", || {
            let read = |words: &str| {
                let raw = words.split_whitespace().map(String::from).collect::<Vec<_>>();
                profile(&raw).unwrap()["resolved"].take()
            };
            let fitted = ["house-finishes", "house-furniture", "house-patina", "house-photo", "house-photo-lod", "house-glazing"];
            for mode in ["--play", "--play-look"] {
                let normal = read(mode);
                let empty = read(&format!("{mode} --no-beaver-house --house-photo-lod"));
                let unlit = read(&format!("{mode} --no-interior-lighting --no-house-glazing"));
                for k in fitted {
                    assert_eq!(normal[k], true, "{mode} {k}");
                    assert_eq!(empty[k], false, "{mode} {k}");
                    assert_eq!(unlit[k], k != "house-glazing", "{mode} {k}");
                }
                assert_eq!(unlit["interior-lighting"], false);
                let bare = read(&format!("{mode} --no-house-finishes"));
                for k in fitted {
                    assert_eq!(bare[k], false, "{mode} {k}");
                }
                let plain = read(&format!("{mode} --no-house-photo --house-photo-lod"));
                assert_eq!(plain["house-furniture"], true);
                assert_eq!(plain["house-glazing"], true);
                assert_eq!(plain["house-photo-lod"], false);
                assert_eq!(normal["interior-pbr"], true);
                assert_eq!(normal["kit-split-materials"], false);
                for name in ["interior-pbr", "kit", "streets", "kit-wall-datum", "house-photo-lod", "house-furniture", "window-glass"] {
                    assert_eq!(normal[name], true, "{mode} {name}");
                    assert_eq!(read(&format!("{mode} --no-{name}"))[name], false, "{mode} {name}");
                }
            }
            assert_eq!(read("--kit-split-materials")["kit-split-materials"], true);
            assert_eq!(read("--house-finishes")["house-finishes"], false);
            assert_eq!(read("--beaver-house --house-finishes")["house-finishes"], true);
        });
    }

    #[test]
    fn street_surfaces_bridge_parts_and_tunnel_lighting_follow_their_builders() {
        crate::switch_census::isolated_test("switch_census::activation::tests::street_surfaces_bridge_parts_and_tunnel_lighting_follow_their_builders", || {
            let raw = |s: &str| s.split_whitespace().map(String::from).collect::<Vec<_>>();
            let read = |s: &str| profile(&raw(s)).unwrap()["resolved"].take();
            for mode in ["--play", "--play-look"] {
                let plain = read(mode);
                for &flag in eo_render::street_render::SWITCHES {
                    let name = flag.strip_prefix("--no-").unwrap();
                    assert_eq!(plain[name], true, "{mode} {name}");
                    assert_eq!(read(&format!("{mode} {flag}"))[name], false, "{mode} {name}");
                }
                let direct = ["golden-gate-floorbeams", "bridge-deck-markings", "bridge-wire-joints",
                    "bay-bridge-pavement", "east-span-pavement", "civic-entrance", "coit-openings", "dome-cladding",
                    "stockton-side-lighting", "presidio-tunnel-finish", "tunnel-rock-clearance"];
                let all = direct.map(|s| format!("--{s}")).join(" ");
                let none = direct.map(|s| format!("--no-{s}")).join(" ");
                let enabled = read(&format!("{mode} {all}"));
                let disabled = read(&format!("{mode} {none} {all}"));
                for k in direct {
                    assert_eq!(enabled[k], true, "{mode} {k}");
                    assert_eq!(disabled[k], false, "{mode} {k}");
                }
                let vault = "--yerba-buena-section --yerba-buena-lighting --yerba-buena-vault-finish";
                let lit = read(&format!("{mode} {vault}"));
                assert_eq!(lit["yerba-buena-vault-finish"], true);
                for off in ["--no-tunnels", "--no-yerba-buena-section", "--no-yerba-buena-lighting"] {
                    let dark = read(&format!("{mode} {vault} {off}"));
                    assert_eq!(dark["yerba-buena-vault-finish"], false);
                }
                let surface = "--street-pbr --virtual-texturing --vt-paving-feedback --asphalt-cracks --detail-layer --street-asphalt-detail";
                let requested = read(&format!("{mode} {surface}"));
                assert_eq!(requested["street-asphalt-detail"], true);
                assert_eq!(requested["vt-paving-feedback"], true);
                for off in ["--no-asphalt-cracks", "--no-detail-layer", "--no-cc0", "--no-street-asphalt-4k"] {
                    assert_eq!(read(&format!("{mode} {surface} {off}"))["street-asphalt-detail"], false, "{mode} {off}");
                }
                for off in ["--no-street-pbr", "--no-virtual-texturing"] {
                    assert_eq!(read(&format!("{mode} {surface} {off}"))["vt-paving-feedback"], false, "{mode} {off}");
                }
                let tall = read(&format!("{mode} --golden-gate-pylon-silhouette --golden-gate-surfaces"));
                for k in ["golden-gate-pylon-silhouette", "golden-gate-pylons", "golden-gate-net"] {
                    assert_eq!(tall[k], true, "{mode} {k}");
                }
                let off = read(&format!("{mode} --no-tunnels --no-join-warm --no-deck-ground --no-underpass-bridge-fix --no-surveyed-junction --no-golden-gate-pylons --golden-gate-pylon-silhouette"));
                for k in ["tunnel-curb-alignment", "tunnel-relief-cuts", "first-solve-warm", "join-warm",
                          "deck-ground", "underpass-bridge-fix", "surveyed-junction", "golden-gate-pylon-silhouette"] {
                    assert_eq!(off[k], false, "{mode} {k}");
                }
                let first = read(&format!("{mode} --no-first-solve-warm"));
                assert_eq!(first["first-solve-warm"], false);
                assert_eq!(first["join-warm"], true);
                for (line, expected) in [("--no-driveway-groups --no-load-tile-hold", false), ("--driveway-groups --load-tile-hold", true)] {
                    let args = format!("{mode} {line}");
                    let got = read(&args);
                    crate::startup::apply_street_setup(&raw(&args));
                    assert_eq!(eo_street::grouped_fit(), expected);
                    assert_eq!(crate::startup::tile_hold(), expected);
                    assert_eq!(got["driveway-groups"], expected);
                    assert_eq!(got["load-tile-hold"], expected);
                }
                assert_eq!(read(mode), plain);
            }
        });
    }

    #[test]
    fn sky_scans_and_terrain_stay_disabled_after_presets_and_saved_settings() {
        crate::switch_census::isolated_test("switch_census::activation::tests::sky_scans_and_terrain_stay_disabled_after_presets_and_saved_settings", || {
            let read = |words: &str| {
                let raw = words.split_whitespace().map(String::from).collect::<Vec<_>>();
                profile(&raw).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look"] {
                let normal = read(mode);
                let names = ["sky", "clouds", "fog", "phys-sky", "cc0", "farshore", "aerial-ground",
                    "city-relief", "chert-ground", "serpentinite", "far-canopy"];
                for name in names {
                    assert_eq!(normal[name], true, "{mode} {name}");
                }
                let off = read(&format!("{mode} --quality hyper --no-cc0 --walk-scoring --no-sky --no-farshore --far-canopy --no-aerial-ground --no-city-relief --no-flora"));
                for name in names.into_iter().chain(["walk-scoring", "moon-stars", "cloud-sculpt", "spectral-sky"]) {
                    assert_eq!(off[name], false, "{mode} {name}");
                }
                let ground = read(&format!("{mode} --no-chert-ground"));
                assert_eq!(ground["chert-ground"], false);
                assert_eq!(ground["serpentinite"], true);
                let sky = read(&format!("{mode} --no-sky"));
                assert_eq!(sky["cc0"], true);
                assert_eq!(sky["farshore"], true);
                assert_eq!(sky["weather-fx"], normal["weather-fx"]);
                let hills = read(&format!("{mode} --no-hill-cover --far-canopy"));
                assert_eq!(hills["far-canopy"], false);
                assert_eq!(hills["farshore"], true);
                let land = read(&format!("{mode} --no-cc0 --no-serpentinite"));
                assert_eq!(land["sky"], true);
                assert_eq!(land["cc0"], false);
                assert_eq!(land["chert-ground"], true);
                assert_eq!(land["serpentinite"], false);
            }
            for mode in ["--ui", "--connect local"] {
                let normal = read(mode);
                let off = read(&format!("{mode} --no-cc0 --no-sky --no-farshore"));
                for name in ["sky", "cc0", "farshore", "clouds", "fog", "spectral-sky"] {
                    assert_eq!(off[name], false, "{mode} {name}");
                }
                assert_eq!(off["weather-fx"], normal["weather-fx"]);
            }
            let raw = "--play --no-sky --no-cc0 --weather marine".split_whitespace().map(String::from).collect::<Vec<_>>();
            let mut a = crate::play::parse_play_for_test(&raw).unwrap();
            let mut stored = eo_ui::settings::Settings::default();
            stored.apply_feature_preset("maxCinematic");
            let weather = a.look.sky.weather;
            assert!(a.look.sky.weather_fx);
            crate::ui::apply_play_settings(&stored, &raw, &mut a);
            assert_eq!(a.look.cc0, 0);
            assert!(a.look.sky.weather_fx);
            assert_eq!(a.look.sky.weather, weather);
            assert!(!a.look.sky.needs_volume() && !a.look.sky.phys_sky && !a.look.sky.taa);
            assert!(!a.look.sky.spectral_sky && !a.look.sky.cloud_sculpt);
        });
    }

    #[test]
    fn building_layers_use_the_same_masks_and_prerequisites_as_the_renderer() {
        crate::switch_census::isolated_test("switch_census::activation::tests::building_layers_use_the_same_masks_and_prerequisites_as_the_renderer", || {
            let read = |words: &str| {
                let raw = words.split_whitespace().map(String::from).collect::<Vec<_>>();
                profile(&raw).unwrap()["resolved"].take()
            };
            let base = read("--play");
            let full = read("--quality high");
            let medium = read("--quality medium");
            let layers = ["building-clouds", "skyline-aerial", "skyline-field", "skyline-brdf",
                "skyline-bounce", "skyline-detail", "night-indigo"];
            for name in layers.into_iter().chain(["facade-glass", "facade-patina", "facade-weather",
                "window-depth", "canyon-glass", "drip-grime", "facade-clutter"]) {
                assert_eq!(full[name], true, "high {name}");
                assert_eq!(medium[name], false, "medium {name}");
                for mode in ["--play", "--play-look"] {
                    assert_eq!(read(&format!("{mode} --no-{name}"))[name], false, "{name}");
                }
            }
            let partial = read("--play --aaa-buildings --no-building-clouds");
            assert_eq!(partial["aaa-buildings"], false);
            assert_eq!(partial["skyline-aerial"], true);
            assert_eq!(partial["building-clouds"], false);
            for mode in ["--play", "--play-look"] {
                let without = read(&format!("{mode} --no-structures --tunnels --tunnel-lamps --physical-portal-sky"));
                for name in ["tunnels", "tunnel-lamps", "physical-portal-sky"] {
                    assert_eq!(without[name], false, "{name}");
                }
                let dark = read(&format!("{mode} --structures --tunnels --no-tunnel-portal-sky --physical-portal-sky"));
                assert_eq!(dark["physical-portal-sky"], false);
                assert_eq!(dark["tunnel-lamps"], true);
                let glass = read(&format!("{mode} --no-city-classes --no-glass-rt --adaptive-glass --no-pane-grid --whole-panes"));
                for name in ["city-glass", "volume-classes", "adaptive-glass", "whole-panes", "pane-grid"] {
                    assert_eq!(glass[name], false, "{name}");
                }
                let windows = read(&format!("{mode} --real-windows --window-joinery --no-traced-windows"));
                assert_eq!(windows["pane-grid"], true);
                assert_eq!(windows["whole-panes"], true);
                assert_eq!(windows["traced-windows"], false);
                assert_eq!(read(&format!("{mode} --far-relief"))["far-relief"], true);
            }
            assert_eq!(base["far-facades"], false);
            assert_eq!(read("--play"), base);
        });
    }

    #[test]
    fn collision_and_presence_choices_follow_the_selected_world_and_launch_mode() {
        crate::switch_census::isolated_test("switch_census::activation::tests::collision_and_presence_choices_follow_the_selected_world_and_launch_mode", || {
            let read = |words: &str| {
                let line = words.split_whitespace().map(String::from).collect::<Vec<_>>();
                profile(&line).unwrap()["resolved"].take()
            };
            let play = read("--play");
            for name in ["claimed-prism-swap", "landmark-colliders", "kit-prisms", "kit-part-colliders",
                "street-near-ring", "prop-colliders", "real-time-clock", "live-data", "external"] {
                assert_eq!(play[name], true, "{name}");
                assert_eq!(read(&format!("--play --no-{name}"))[name], false, "{name}");
            }
            let no_models = read("--play --no-landmarks --no-kit --no-props");
            for name in ["landmark-colliders", "claimed-prism-swap", "kit-prisms", "kit-part-colliders", "prop-colliders"] {
                assert_eq!(no_models[name], false, "{name}");
            }
            assert_eq!(read("--play --no-landmark-colliders")["claimed-prism-swap"], false);
            assert_eq!(read("--play --no-claimed-prism-swap")["landmark-colliders"], true);
            assert_eq!(read("--play --no-kit-prisms")["kit-part-colliders"], true);
            assert_eq!(read("--play --bench --no-render")["render"], false);
            assert_eq!(read("--play --bench")["render"], true);
            let coupe = read("--play --vehicle local-coupe --no-coupe-panels");
            assert_eq!(coupe["local-coupe"], true);
            assert_eq!(coupe["coupe-panels"], false);
            assert_eq!(coupe["coupe-textures"], true);
            let sedan = read("--play --vehicle local-coupe --no-local-coupe");
            let bare = read("--play --vehicle local-coupe --no-coupe-textures");
            assert_eq!(bare["coupe-panels"], true);
            assert_eq!(bare["coupe-textures"], false);
            for name in ["local-coupe", "coupe-panels", "coupe-textures"] {
                assert_eq!(sedan[name], false, "{name}");
            }
            let connected = read("--connect local");
            let alone = read("--connect local --no-remote-bodies");
            for name in ["remote-bodies", "player-contact", "name-tags", "shared-sky"] {
                assert_eq!(connected[name], true, "{name}");
                assert_eq!(read(&format!("--connect local --no-{name}"))[name], false, "{name}");
            }
            assert_eq!(alone["player-contact"], false);
            assert_eq!(alone["name-tags"], true);
            assert_eq!(alone["shared-sky"], true);
            let capture = read("--connect local --net-bench --net-capture");
            assert_eq!(capture["net-capture"], true);
            assert_eq!(capture["net-bench"], false);
            assert_eq!(read("--play"), play);
        });
    }

    #[test]
    fn ground_and_frame_options_follow_the_model_builders_and_cache_roots() {
        crate::switch_census::isolated_test("switch_census::activation::tests::ground_and_frame_options_follow_the_model_builders_and_cache_roots", || {
            for mode in ["--play", "--play-look"] {
                let read = |line: &str| {
                    let raw: Vec<_> = std::iter::once(mode).chain(line.split_whitespace()).map(str::to_owned).collect();
                    profile(&raw).unwrap()["resolved"].take()
                };
                let start = read("");
                let no_cache = read("--no-cache --virtual-texturing-cache");
                let bare = read("--no-landmarks2");
                for (source, cache) in [("filbert-steps", "filbert-steps-cache"), ("russian-hill-detail", "russian-hill-detail-cache"),
                    ("fillmore-geary-detail", "fillmore-geary-detail-cache"), ("palace-of-fine-arts", "palace-cache"),
                    ("hill-outcrops", "outcrop-cache"), ("virtual-texturing", "virtual-texturing-cache")] {
                    assert_eq!(start[cache], true, "{mode} {cache}");
                    assert_eq!(no_cache[cache], false, "{mode} {cache}");
                    let rebuilt = read(&format!("--no-{cache}"));
                    assert_eq!(rebuilt[cache], false, "{mode} {cache}");
                    assert_eq!(rebuilt[source], true, "{mode} {source}");
                    assert_eq!(read(&format!("--no-{source}"))[cache], false, "{mode} {cache}");
                    if source != "virtual-texturing" {
                        assert_eq!(bare[source], false, "{mode} {source}");
                    }
                }
                let flat = read("--no-gg3-ground --no-gg2-ground");
                for name in ["facet-normal-fix", "terrain-materials", "terrain-detail", "sand-detail2",
                    "beach-sand-limit", "sand-albedo", "rocks", "riprap", "season-seam", "pier-lines"] {
                    assert_eq!(start[name], true, "{mode} {name}");
                    assert_eq!(flat[name], false, "{mode} {name}");
                    assert_eq!(read(&format!("--no-{name}"))[name], false, "{mode} {name}");
                }
                for name in ["ground-steps", "bank-grade", "bluff-soil"] {
                    assert_eq!(start[name], false);
                    assert!(inactive_controls().contains_key(name));
                }
                for name in ["ped-posts-from-signals", "standpipes-from-facades"] {
                    assert_eq!(read(&format!("--{name}"))[name], true);
                    assert_eq!(read(&format!("--{name} --no-{name}"))[name], false);
                    assert_eq!(read(&format!("--{name} --no-props"))[name], false);
                    assert_eq!(read("")[name], start[name]);
                }
                for name in ["icb-ray-draws", "icb-colour-draws"] {
                    assert_eq!(read(&format!("--icb-draws --{name}"))[name], true, "{mode} {name}");
                    assert_eq!(read(&format!("--{name} --no-icb-draws"))[name], false);
                }
                let compact = read("--no-rt-gi --radiance-cache --cache-precision --cache-visibility");
                let traced = read("--rt-gi --cache-precision --cache-visibility");
                for name in ["cache-precision", "cache-visibility"] {
                    assert_eq!(compact[name], true, "{mode} {name}");
                    assert_eq!(traced[name], false, "{mode} {name}");
                }
                assert_eq!(read("--no-gg3-perf")["draw-ranges"], false);
                assert_eq!(read("--no-underground-cull")["underground-cull"], false);
                assert_eq!(read(""), start);
            }
        });
    }

    #[test]
    fn diagnostic_reports_use_the_selected_mode_and_require_real_values() {
        crate::switch_census::isolated_test("switch_census::activation::tests::diagnostic_reports_use_the_selected_mode_and_require_real_values", || {
            let parse = |line: &str| {
                let raw: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
                profile(&raw).map(|mut report| report["resolved"].take())
            };
            let read = |line: &str| parse(line).unwrap();
            for mode in ["--play", "--play-look", "--ui"] {
                let start = read(mode);
                for key in ["devlogs", "devlogs-hud", "perf-log", "perf-interval-ms", "perf-hitch-ms"] {
                    assert_eq!(start[key], false, "{mode} {key}");
                }
                let debug = read(&format!("{mode} --devlogs"));
                for key in ["devlogs", "devlogs-hud", "perf-log"] {
                    assert_eq!(debug[key], true, "{mode} {key}");
                }
                let only_gpu = read(&format!("{mode} --devlogs-filter gpu,sim --no-devlogs-hud"));
                assert_eq!(only_gpu["devlogs"], true);
                assert_eq!(only_gpu["devlogs-filter"], true);
                assert_eq!(only_gpu["devlogs-hud"], false);
                assert_eq!(only_gpu["perf-log"], false);
                let measured = read(&format!("{mode} --perf-tags gpu,hitch --perf-interval-ms 100 --perf-hitch-ms 12.5"));
                for name in ["perf-log", "perf-tags", "perf-interval-ms", "perf-hitch-ms"] {
                    assert_eq!(measured[name], true, "{mode} {name}");
                }
                for args in ["--perf-hitch-ms 10", "--perf-tags none", "--devlogs --no-perf-log",
                    "--no-perf-log --devlogs-filter perf", "--perf-log --no-perf-log"] {
                    assert_eq!(read(&format!("{mode} {args}"))["perf-log"], false, "{args}");
                }
                for args in ["--perf-hitch-ms NaN", "--perf-interval-ms 99", "--perf-interval-ms", "--perf-tags --play",
                    "--devlogs-filter", "--slow-spots-ms -2", "--slow-spots-ms", "--perf-tags"] {
                    assert!(parse(&format!("{mode} {args}")).is_err(), "{mode} {args}");
                }
                assert_eq!(read(mode), start);
            }
            assert_eq!(read("--play --slow-spots-ms 12")["slow-spots-ms"], false);
            assert_eq!(read("--play --slow-spots --slow-spots-ms 12")["slow-spots-ms"], true);
            assert_eq!(read("--play --bench --slow-spots")["slow-spots"], false);
            assert_eq!(read("--play-look --photo-bench")["photo-bench"], false);
            assert_eq!(read("--play-look --bench --photo-bench")["photo-bench"], true);
            assert_eq!(read("--ui --ui-bench")["ui-bench"], true);
            assert_eq!(read("--ui-bench")["ui-bench"], true);
            assert_eq!(read("--connect local --net-bench")["net-bench"], true);
            assert_eq!(read("--connect local --net-bench --net-capture")["net-bench"], false);
        });
    }

    #[test]
    fn camera_choices_follow_the_shader_mask_calendar_and_player_view() {
        crate::switch_census::isolated_test("switch_census::activation::tests::camera_choices_follow_the_shader_mask_calendar_and_player_view", || {
            let read = |line: &str| {
                let raw: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
                profile(&raw).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look"] {
                let start = read(mode);
                let off = read(&format!("{mode} --no-cine-camera --lens-streaks"));
            let alternate = read(&format!("{mode} --camera-chroma --anamorphic-lens"));
            let plain = read(&format!("{mode} --camera-chroma --anamorphic-lens --no-cine-camera"));
            for key in ["camera-chroma", "anamorphic-lens"] {
                assert_eq!(alternate[key], true, "{mode} {key}");
                assert_eq!(plain[key], false, "{mode} {key}");
            }
                assert_eq!(off["lens-streaks"], false);
                for key in ["camera-tone", "white-balance", "lens-halation", "camera-sharpen", "lens-flare",
                    "camera-resolve", "camera-print", "camera-hue", "photo-meter", "wb-luma-weight",
                    "sunlit-meter", "shade-balance", "adapt-glare"] {
                    assert_eq!(start[key], true, "{mode} {key}");
                    assert_eq!(off[key], false, "{mode} {key}");
                    let suppressed = read(&format!("{mode} --no-{key}"));
                    assert_eq!(suppressed[key], false, "{mode} {key}");
                    assert_eq!(suppressed["cine-camera"], true);
                }
                let lenses = read(&format!("{mode} --anamorphic --lens-flare --lens-streaks"));
                assert_eq!(lenses["lens-streaks"], true);
                for key in ["lens-flare", "anamorphic"] {
                    let disabled = read(&format!("{mode} --lens-streaks --no-{key}"));
                    assert_eq!(disabled["lens-streaks"], false, "{mode} {key}");
                }
                let plain = read(&format!("{mode} --no-gg2-camera --no-gg3-sky"));
                for key in ["camera-look", "scene-meter", "lamp-photocell", "live-calendar", "sky-day-fade", "cirrus2", "photo-season"] {
                    assert_eq!(start[key], true, "{mode} {key}");
                    assert_eq!(plain[key], false, "{mode} {key}");
                    assert_eq!(read(&format!("{mode} --no-{key}"))[key], false, "{mode} {key}");
                }
                for key in ["one-camera", "camera-colour", "camera-curve", "post-mrt", "optics-pbr", "dolores-optics"] {
                    assert_eq!(read(&format!("{mode} --no-{key} --{key}"))[key], true, "{mode} {key}");
                    assert_eq!(read(&format!("{mode} --{key} --no-{key}"))[key], false, "{mode} {key}");
                }
                assert_eq!(read(&format!("{mode} --tunnel-portal-exposure"))["tunnel-portal-exposure"], true);
                let portals = read(&format!("{mode} --no-tunnel-portal-exposure --tunnel-portal-exposure"));
                assert_eq!(portals["tunnel-portal-exposure"], false);
                let high = read(&format!("{mode} --default-camera --low-camera"));
                assert_eq!(high["low-camera"], false);
                assert_eq!(high["default-camera"], true);
                assert_eq!(read(mode), start);
            }
            let drive = read("--play");
            assert_eq!(drive["camera-feel"], true);
            assert_eq!(drive["camera-shake"], false);
            assert_eq!(read("--play --camera-shake")["camera-shake"], true);
            assert_eq!(read("--play --no-camera-feel --camera-shake")["camera-shake"], false);
            assert_eq!(read("--play --default-camera --close-camera")["close-camera"], false);
            assert_eq!(read("--play --no-house-eye-camera")["house-eye-camera"], false);
            assert_eq!(read("--play --coupe-optics")["coupe-optics"], true);
            assert_eq!(read("--play --no-coupe-optics")["coupe-optics"], false);
            assert_eq!(drive, read("--play"));
        });
    }

    #[test]
    fn frame_and_cache_choices_follow_the_window_builders_and_bench_mode() {
        crate::switch_census::isolated_test("switch_census::activation::tests::frame_and_cache_choices_follow_the_window_builders_and_bench_mode", || {
            let read = |line: &str| {
                let raw: Vec<String> = line.split_whitespace().map(str::to_owned).collect();
                profile(&raw).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look"] {
                let start = read(mode);
                for key in ["cache", "occlusion", "submit-pacing", "thread-priority", "vsync",
                    "pbr-maps-cache", "street-world-cache", "structures-cache", "lawn-blades-cache",
                    "temporal-lod-fade", "scrub-bloom"] {
                    assert_eq!(start[key], true, "{mode} {key}");
                    assert_eq!(read(&format!("{mode} --no-{key}"))[key], false, "{mode} {key}");
                }
                let off = read(&format!("{mode} --no-cache --pbr-maps-cache --cluster-geometry --cluster-cache"));
                for key in ["pbr-maps-cache", "street-world-cache", "structures-cache", "lawn-blades-cache", "cluster-cache"] {
                    assert_eq!(off[key], false, "{mode} {key}");
                }
                let clustered = read(&format!("{mode} --cluster-geometry --cluster-cache"));
                assert_eq!(clustered["cluster-cache"], true);
                assert_eq!(read(&format!("{mode} --cluster-geometry --no-cluster-cache"))["cluster-cache"], false);
                assert_eq!(read(&format!("{mode} --check-max"))["check-max"], false);
                let run = read(&format!("{mode} --bench --check-max"));
                assert_eq!(run["check-max"], true);
                assert_eq!(run["settle-pace"], mode == "--play-look");
                assert_eq!(read(mode), start);
            }
            let normal = read("--play-look --bench --check-budget --check-max");
            assert_eq!(normal["check-budget"], true);
            let verify = read("--play-look --bench --check-budget --check-max --occlusion-check");
            assert_eq!(verify["occlusion-check"], true);
            assert_eq!(verify["check-budget"], false);
            assert_eq!(verify["check-max"], false);
            assert_eq!(read("--play-look --occlusion-check")["occlusion-check"], false);
            assert_eq!(read("--play-look --check-budget")["check-budget"], false);
            for key in ["indirect-count", "count-emulation", "upload-ring", "settle-pace", "pipeline-threads"] {
                assert_eq!(normal[key], true, "{key}");
                assert_eq!(read(&format!("--play-look --bench --no-{key}"))[key], false, "{key}");
                assert_eq!(read("--play-look --bench")[key], true, "{key} reset");
            }
        });
    }

    #[test]
    fn park_layers_follow_the_site_street_and_material_inputs_in_play_and_captures() {
        crate::switch_census::isolated_test("switch_census::activation::tests::park_layers_follow_the_site_street_and_material_inputs_in_play_and_captures", || {
            for mode in ["--play", "--play-look"] {
                let read = |flags: &[&str]| {
                    let mut args = vec![mode.to_owned()];
                    args.extend(flags.iter().map(|s| s.to_string()));
                    profile(&args).unwrap()["resolved"].take()
                };
                let start = read(&[]);
                assert_eq!(start["golden-gate-park-all"], true);
                assert_eq!(read(&["--no-park-lake-optics"])["golden-gate-park-all"], false);
                for name in ["park-cycle-grade", "park-cycle-alignment", "park-upper-wear", "park-lake-optics",
                    "park-turf-fibres", "park-flower-detail", "park-canopy", "park-far-dedupe", "park-widths", "park-trees",
                    "park-ground-cover", "park-habitat", "park-bank-flowers", "park-aaa-assets", "site-driveways"] {
                    assert_eq!(start[name], true, "{mode} {name}");
                    assert_eq!(read(&[&format!("--no-{name}")])[name], false, "{mode} {name}");
                }
                // The lake mesh also serves water waves, independently of park materials.
                for (flags, waves, lake) in [
                    (&["--no-park-materials"][..], true, true),
                    (&["--no-park-materials", "--no-water-waves"], false, false),
                    (&["--no-park-materials", "--no-park-lake-optics"], true, false),
                ] {
                    let plain = read(flags);
                    for name in ["park-materials", "park-ground-cover", "park-polo-track", "park-cycle-grade",
                        "park-cycle-alignment", "park-margins", "park-bank-relief", "park-bed-edges",
                        "park-aerial-ground", "park-upper-wear", "park-turf-fibres"] {
                        assert_eq!(plain[name], false, "{mode} {flags:?} {name}");
                    }
                    assert_eq!(plain["park-habitat"], true, "{mode} {flags:?}");
                    assert_eq!(plain["water-waves"], waves, "{mode} {flags:?}");
                    assert_eq!(plain["wave-optics"], waves, "{mode} {flags:?}");
                    assert_eq!(plain["park-lake-optics"], lake, "{mode} {flags:?}");
                }
                for source in ["--water-profiles", "--water-waves"] {
                    assert_eq!(read(&[source, "--no-park-materials"])["park-lake-optics"], true);
                    let disabled = read(&[source, "--no-park-lake-optics"]);
                    assert_eq!(disabled["park-lake-optics"], false);
                    assert_eq!(disabled[&source[2..]], true);
                }
                let dry = read(&["--no-water"]);
                for k in ["park-lake-optics", "park-bank-relief", "park-bank-flowers"] {
                    assert_eq!(dry[k], false, "{mode} {k}");
                }
                assert_eq!(dry["park-birds"], true, "conservatory garden");
                assert_eq!(read(&["--no-water","--no-park-conservatory"])["park-birds"], false);
                let garden = read(&["--no-golden-gate-park", "--park-conservatory"]);
                assert_eq!(garden["park-conservatory"], true);
                assert_eq!(garden["park-flower-detail"], true);
                for k in ["park-bed-edges", "park-margins", "park-lake-optics", "park-canopy",
                    "park-trails", "park-polo-hedge", "park-verge-life", "park-materials"] {
                    assert_eq!(garden[k], false, "{mode} {k}");
                }
                let bare = read(&["--no-landmarks"]);
                let first_layer = read(&["--no-landmarks2"]);
                assert_eq!(first_layer["park-trees"], false);
                assert_eq!(first_layer["golden-gate-park"], true);
                for k in ["golden-gate-park", "park-conservatory", "park-aaa-assets", "park-flower-detail"] {
                    assert_eq!(bare[k], false, "{mode} {k}");
                }
                let coast = read(&["--no-coastal-trees"]);
                for k in ["park-trees", "park-canopy", "park-crown-views", "park-far-dedupe"] {
                    assert_eq!(coast[k], false, "{mode} {k}");
                }
                let paths = read(&["--no-streets"]);
                assert_eq!(paths["park-cycle-alignment"], false);
                assert_eq!(paths["park-cycle-grade"], false);
                assert_eq!(paths["park-upper-track"], true);
                let lawn = read(&["--no-park-margins"]);
                assert_eq!(lawn["park-verge-life"], true);
                assert_eq!(lawn["park-cycle-grade"], false);
                assert_eq!(lawn["park-upper-wear"], false);
                assert_eq!(lawn["park-turf-fibres"], false);
                assert_eq!(read(&["--no-park-upper-wear"])["park-turf-fibres"], true);
                assert_eq!(read(&["--no-gas-station"])["site-driveways"], false);
                assert_eq!(read(&[]), start);
            }
        });
    }

    #[test]
    fn cast_discovery_requires_a_body_or_a_crowd_and_respects_the_off_switch() {
        crate::switch_census::isolated_test("switch_census::activation::tests::cast_discovery_requires_a_body_or_a_crowd_and_respects_the_off_switch", || {
            eo_data::external::set_default_enabled(false);
            for mode in ["--play", "--play-look"] {
                let read = |flags: &[&str]| {
                    let mut line = vec![mode.to_string()];
                    line.extend(flags.iter().map(|s| s.to_string()));
                    profile(&line).unwrap()["resolved"].take()
                };
                let auto = read(&["--metahumans"]);
                assert_eq!(auto["metahumans"], auto["metahuman-actor"] == true || auto["metahuman-crowd"] == true);
                for source in ["--metahuman-actor", "--metahuman-crowd"] {
                    let cast = read(&["--metahumans", source, "local"]);
                    assert_eq!(cast["metahumans"], true);
                    assert_eq!(cast[&source[2..]], true);
                    let off = read(&["--metahumans", source, "local", "--no-metahumans"]);
                    for key in ["metahumans", "metahuman-actor", "metahuman-crowd", "metahuman-fit"] {
                        assert_eq!(off[key], false, "{mode} {key}");
                    }
                }
            }
        });
    }

    #[test]
    fn a_named_dive_or_underwater_start_takes_precedence_over_the_park_camera() {
        crate::switch_census::isolated_test("switch_census::activation::tests::a_named_dive_or_underwater_start_takes_precedence_over_the_park_camera", || {
            use crate::window::{OpeningView, opening_view};
            let open = |flags: &[&str]| {
                let args: Vec<_> = flags.iter().map(|s| s.to_string()).collect();
                let resolved = profile(&args).unwrap()["resolved"].take();
                let raw = measured::launch_line(&args, || false).unwrap_or(args);
                let a = crate::parse_args_from(&raw).unwrap();
                (opening_view(&a, a.golden_gate_park && a.landmarks), resolved)
            };
            assert_eq!(open(&[]).0, OpeningView::Street);
            assert_eq!(open(&["--play-look"]).0, OpeningView::Lake);
            let (camera, report) = open(&["--play-look", "--start-underwater"]);
            assert_eq!(camera, OpeningView::Underwater);
            assert_eq!(report["start-underwater"], true);
            for flags in [
                ["--play-look", "--start-underwater", "--dive-site", "bay-surface"],
                ["--play-look", "--dive-site", "bay-surface", "--start-underwater"],
            ] {
                let (camera, report) = open(&flags);
                assert_eq!(camera, OpeningView::Site(eo_render::seabed::Habitat::Eelgrass));
                assert_eq!(report["start-underwater"], false);
                assert_eq!(report["dive-site"], true);
            }
            for flag in ["--no-water", "--bench"] {
                assert_eq!(open(&["--play-look", "--start-underwater", flag]).1["start-underwater"], false);
            }
            let swimmer = profile(&["--play", "--dive-site", "kelp"].map(String::from)).unwrap();
            assert_eq!(swimmer["resolved"]["dive-site"], true);
            assert_eq!(swimmer["resolved"]["start-underwater"], false);
        });
    }

    #[test]
    fn the_ground_transport_request_is_distinct_from_an_independent_volume() {
        crate::switch_census::isolated_test("switch_census::activation::tests::the_ground_transport_request_is_distinct_from_an_independent_volume", || {
            for mode in ["--play", "--play-look"] {
                let read = |flags: &[&str]| {
                    let mut args = vec![mode.to_owned(), "--ambient-volume".into()];
                    args.extend(flags.iter().map(|s| s.to_string()));
                    profile(&args).unwrap()["resolved"].take()
                };
                let volume = read(&[]);
                assert_eq!(volume["ground-bounce"], true);
                assert_eq!(volume["ground-transport"], false);
                let active = read(&["--ground-transport"]);
                assert_eq!(active["ground-transport"], true);
                assert_eq!(active["sky-transport"], true);
                let cancelled = read(&["--ground-transport", "--no-ground-transport"]);
                assert_eq!(cancelled, volume);
                for disabled in ["--no-sky-transport", "--no-ground-bounce", "--no-ambient-volume"] {
                    assert_eq!(read(&["--ground-transport", disabled])["ground-transport"], false, "{mode} {disabled}");
                }
                let parts = read(&["--sky-transport", "--ground-bounce", "--no-ground-transport"]);
                assert_eq!(parts["sky-transport"], true);
                assert_eq!(parts["ground-bounce"], true);
                assert_eq!(parts["ground-transport"], false);
            }
        });
    }

    #[test]
    fn the_street_pack_never_replaces_species_forms_in_either_cook() {
        crate::switch_census::isolated_test("switch_census::activation::tests::the_street_pack_never_replaces_species_forms_in_either_cook", || {
            use eo_props::survey_models::{collection, forms as species};
            for mode in ["--play", "--play-look"] {
                for (flag, pack, forms) in [("--tree-forms", true, true), ("--no-tree-forms", true, false),
                    ("--no-street-tree-pack", false, true), ("--no-natural-leaves", false, false)] {
                    let start = [mode, "--photoreal-trees", "--natural-leaves", "--street-tree-pack", flag].map(String::from);
                    let report = profile(&start).unwrap();
                    let mut raw = measured::launch_line(&start, || false).unwrap_or_else(|| start.to_vec());
                    let args = if mode == "--play" {
                        crate::play::census_start(&mut raw).unwrap().0
                    } else {
                        crate::parse_args_from(&raw).unwrap()
                    };
                    let cook = crate::survey_foliage(&args);
                    assert_eq!((cook.street_tree_pack, cook.tree_forms), (pack, forms), "{mode} {flag}");
                    assert_eq!(report["resolved"]["street-tree-pack"], pack);
                    assert_eq!(report["resolved"]["tree-forms"], forms);
                    crate::configure_survey_foliage(&args).unwrap();
                    assert_eq!(species::active(), forms);
                    assert_eq!(collection::active(), pack && collection::street_pack_installed().unwrap());
                }
            }
        });
    }

    #[test]
    fn connected_and_title_clients_apply_tree_and_reflection_overrides() {
        crate::switch_census::isolated_test("switch_census::activation::tests::connected_and_title_clients_apply_tree_and_reflection_overrides", || {
            for mode in ["--ui", "--connect local"] {
                for (flags, volume, optics, mirrors) in [
                    ("", false, false, false),
                    ("--tree-volume --surface-optics", true, true, true),
                    ("--tree-volume --no-tree-volume --surface-optics --no-surface-optics", false, false, false),
                    ("--no-tree-volume --tree-volume --no-mirrored-windows --surface-optics", true, true, false),
                    ("--no-props --tree-volume --mirrored-windows --no-surface-optics", false, false, true),
                ] {
                    let start: Vec<String> = mode.split_whitespace().chain(flags.split_whitespace()).map(String::from).collect();
                    let report = profile(&start).unwrap();
                    let raw = measured::launch_line(&start, || false).unwrap_or_else(|| start.clone());
                    let (args, _) = if mode == "--ui" {
                        crate::ui::census_start(&raw).unwrap()
                    } else {
                        crate::net::census_start(&raw).unwrap()
                    };
                    crate::configure_tree_volume(&args);
                    assert_eq!(eo_render::props_lib2::tree_volume::enabled(), volume, "{mode} {flags}");
                    assert_eq!(report["resolved"]["tree-volume"], volume, "{mode} {flags}");
                    assert_eq!(report["resolved"]["surface-optics"], optics, "{mode} {flags}");
                    assert_eq!(report["resolved"]["mirrored-windows"], mirrors, "{mode} {flags}");
                    assert_eq!(eo_render::mirrored_windows::asked(&raw), mirrors, "{mode} {flags}");
                }
            }
        });
    }

    #[test]
    fn tree_volume_and_surface_optics_report_the_selected_treatment() {
        crate::switch_census::isolated_test("switch_census::activation::tests::tree_volume_and_surface_optics_report_the_selected_treatment", || {
            for mode in ["--play", "--play-look"] {
                for (flags, volume, optics, mirrors) in [
                    ("", false, false, false),
                    ("--tree-volume --surface-optics", true, true, true),
                    ("--no-props --tree-volume --surface-optics --no-mirrored-windows", false, true, false),
                    ("--no-props2 --tree-volume --no-surface-optics --mirrored-windows", false, false, true),
                    ("--tree-volume --no-tree-volume --surface-optics --no-surface-optics", false, false, false),
                ] {
                    let start: Vec<String> = std::iter::once(mode).chain(flags.split_whitespace()).map(String::from).collect();
                    let report = profile(&start).unwrap();
                    let mut raw = measured::launch_line(&start, || false).unwrap_or_else(|| start.clone());
                    let args = if mode == "--play" {
                        crate::play::census_start(&mut raw).unwrap().0
                    } else {
                        crate::parse_args_from(&raw).unwrap()
                    };
                    crate::configure_survey_foliage(&args).unwrap();
                    let actual = eo_render::props_lib2::tree_volume::enabled();
                    assert_eq!(actual, volume, "{mode} {flags}");
                    assert_eq!(report["resolved"]["tree-volume"], actual, "{mode} {flags}");
                    assert_eq!(report["resolved"]["surface-optics"], optics, "{mode} {flags}");
                    assert_eq!(report["resolved"]["mirrored-windows"], mirrors, "{mode} {flags}");
                }
            }
        });
    }

    #[test]
    fn launch_foliage_matches_the_installed_survey_and_impostor_settings() {
        crate::switch_census::isolated_test("switch_census::activation::tests::launch_foliage_matches_the_installed_survey_and_impostor_settings", || {
            use eo_props::survey_models as models;
            use eo_render::{impostor_bake as bake, tree_impostors as trees};
            for mode in [vec!["--play"], vec![]] {
                for off in ["", "--no-props", "--no-props2", "--no-tree-impostors", "--no-photoreal-trees",
                    "--no-photoreal-impostors", "--no-natural-leaves", "--no-leaf-geometry",
                    "--no-leaf-shapes", "--no-measured-leaves", "--no-botanical-box"] {
                    let mut start: Vec<_> = mode.iter().map(|s| s.to_string()).collect();
                    if !off.is_empty() {
                        start.push(off.into());
                    }
                    let report = profile(&start).unwrap();
                    let mut raw = measured::launch_line(&start, || false).unwrap_or_else(|| start.clone());
                    let args = if mode.is_empty() {
                        crate::parse_args_from(&raw).unwrap()
                    } else {
                        crate::play::census_start(&mut raw).unwrap().0
                    };
                    crate::configure_survey_foliage(&args).unwrap();
                    for (key, actual) in [
                        ("tree-impostors", trees::requested()), ("tree-impostor-shadow", trees::shadows()),
                        ("full-far-crowns", trees::full_far()), ("tree-screen-size", trees::by_size()),
                        ("plant-pictures", trees::plant_pictures::enabled()), ("park-tree-pictures", trees::park_pictures::enabled()),
                        ("tree-volume", eo_render::props_lib2::tree_volume::enabled()),
                        ("leaf-light", eo_props::crown_light::enabled()),
                        ("natural-leaves", models::natural_leaves()), ("photoreal-trees", models::enabled()),
                        ("photoreal-impostors", bake::photoreal()), ("geometry-impostors", bake::geometry_impostors()),
                        ("plane-crowns", bake::plane_crowns()), ("leaf-geometry", models::leaf_geometry()),
                        ("botanical-box", models::botanical_box()), ("box-growth", models::box_growth()),
                        ("leaf-shapes", models::leaf_shapes::enabled()), ("leaf-relief", models::leaf_relief::enabled()),
                        ("tree-forms", models::forms::active()), ("measured-leaves", models::leaf_shapes::measured()),
                        ("full-crowns", models::leaf_shapes::full()), ("species-bark", models::stem::species_bark()),
                    ] {
                        assert_eq!(report["resolved"][key], actual, "{mode:?} {off} {key}");
                    }
                    if off == "--no-leaf-geometry" {
                        assert!(!models::leaf_shapes::enabled() && !models::leaf_relief::enabled() && !bake::geometry_impostors());
                    }
                    if off == "--no-tree-impostors" {
                        assert!(!trees::plant_pictures::enabled() && !trees::park_pictures::enabled() && !bake::photoreal());
                    }
                }
            }
        });
    }

    #[test]
    fn material_and_light_requests_explain_all_alternative_sources() {
        crate::switch_census::isolated_test("switch_census::activation::tests::material_and_light_requests_explain_all_alternative_sources", || {
            let line = |args: &[&str]| profile(&args.iter().map(|a| a.to_string()).collect::<Vec<_>>()).unwrap()["resolved"].clone();
            for mode in [vec!["--play"], vec![]] {
                let mut setup = mode.clone();
                setup.extend(["--enterable-houses", "--house-interior-detail", "--house-cycles-pbr"]);
                assert_eq!(line(&setup)["house-cycles-pbr"], true, "{mode:?}");
                for off in ["--no-enterable-houses", "--no-house-interior-detail", "--no-house-cycles-pbr", "--no-streets"] {
                    let mut stopped = setup.clone();
                    stopped.push(off);
                    assert_eq!(line(&stopped)["house-cycles-pbr"], false, "{mode:?} {off}");
                }
                assert_eq!(line(&setup)["house-cycles-pbr"], true, "previous modes must not carry over");
            }
            let preset = profiles().unwrap();
            for name in ["pbr-maps", "transport-fast"] {
                let channels = preset["requires_any"][name].as_array().unwrap();
                assert!(channels.len() > 1);
                let feature = format!("--{name}");
                assert_eq!(line(&[&feature])[name], false);
                for channel in channels {
                    let channel = format!("--{}", channel.as_str().unwrap());
                    assert_eq!(line(&[&feature, &channel])[name], true, "{name} {channel}");
                }
            }
            assert_eq!(line(&["--pbr-sheen", "--no-pbr-maps", "--pbr-compression"])["pbr-compression"], false);
            assert_eq!(line(&["--pbr-coat", "--no-pbr-compression"])["pbr-maps"], true);
            assert_eq!(line(&["--light-transport", "--no-transport-fast"])["transport-fast"], false);
        });
    }

    #[test]
    fn individual_window_controls_override_glass_and_room_defaults() {
        crate::switch_census::isolated_test("switch_census::activation::tests::individual_window_controls_override_glass_and_room_defaults", || {
            let controls = ["unified-reflect", "window-sunlight", "window-daylight"];
            for mode in ["--play", "--play-look"] {
                let launch = |flags: Vec<String>| {
                    let mut line = vec![mode.to_string()];
                    line.extend(flags);
                    profile(&line).unwrap()["resolved"].take()
                };
                let start = launch(vec![]);
                for name in controls {
                    let on = format!("--{name}");
                    let off = format!("--no-{name}");
                    let without = launch(vec![on.clone(), off.clone()]);
                    let restored = launch(vec![off, on]);
                    for key in controls.into_iter().chain(["real-windows", "glass-rt", "hybrid-rooms"]) {
                        assert_eq!(start[key], true, "{mode} {key}");
                        assert_eq!(without[key], key != name, "{mode} {name} changed {key}");
                        assert_eq!(restored[key], true, "{mode} {name} failed to restore {key}");
                    }
                }
            }
        });
    }

    #[test]
    fn a_stored_tree_choice_requires_a_reader_to_count_as_active() {
        crate::switch_census::isolated_test("switch_census::activation::tests::a_stored_tree_choice_requires_a_reader_to_count_as_active", || {
            let read = |flags: &str| {
                let raw: Vec<_> = "--play".split_whitespace().chain(flags.split_whitespace()).map(String::from).collect();
                profile(&raw).unwrap()["resolved"].take()
            };
            let disabled = ["crown-v2", "crown-bake", "leaf-cards2", "leaf-decorrelate", "leaf-near-casters",
                "leaf-shadow-hash", "leaf-crown-terms", "trunk-base", "basin-contact", "tree-taxa", "legacy-leaf-hue", "veg-baseline"];
            let start = read("");
            for name in disabled {
                assert!(inactive_controls().contains_key(name), "{name}");
                assert_eq!(start[name], false, "{name}");
                assert_eq!(read(&format!("--{name}"))[name], false, "{name}");
            }
            assert!(!inactive_controls().contains_key("tree-variety"));
            assert_eq!(start["tree-variety"], true);
            assert_eq!(read("--veg-baseline")["tree-variety"], true);
            assert_eq!(read("--no-tree-variety")["tree-variety"], false);
            assert_eq!(read("--no-tree-variety")["lidar-trees"], true);
        });
    }

    #[test]
    fn scenery_controls_disable_each_tree_source_and_follow_the_far_layer() {
        crate::switch_census::isolated_test("switch_census::activation::tests::scenery_controls_disable_each_tree_source_and_follow_the_far_layer", || {
            let read = |mode: &str, flags: &str| {
                let raw: Vec<_> = mode.split_whitespace().chain(flags.split_whitespace()).map(String::from).collect();
                profile(&raw).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look", "--ui"] {
                let coast = read(mode, "--no-coastal-trees");
                assert_eq!(coast["coastal-trees"], false, "{mode}");
                assert_eq!(coast["ground-cover"], true, "{mode}");
                let ground = read(mode, "--no-ground-cover");
                assert_eq!(ground["ground-cover"], false, "{mode}");
                assert_eq!(ground["coastal-trees"], true, "{mode}");
                let off = read(mode, "--no-gg2-vegetation --no-gg3");
                for name in ["coastal-trees", "ground-cover", "hill-rock", "gg3", "gg3-vegetation"] {
                    assert_eq!(off[name], false, "{mode} {name}");
                }
            }
            for mode in ["--play", "--play-look"] {
                let start = read(mode, "");
                let trees = ["hlod-trees", "far-tree-density", "coastal-trees", "city-canopy-trees", "lidar-trees"];
                for name in trees {
                    assert_eq!(start[name], true, "{mode} {name}");
                    let changed = read(mode, &format!("--no-{name}"));
                    for other in trees {
                        assert_eq!(changed[other], other != name, "{mode} {name} changed {other}");
                    }
                }
                let layer = ["hlod", "hlod-trees", "hlod-districts", "hlod-lamps", "far-glass", "far-windows",
                    "far-night", "tower-panels", "tower-night", "tower-crowns"];
                let disabled = read(mode, "--no-hlod");
                for name in layer {
                    assert_eq!(start[name], true, "{mode} {name}");
                    assert_eq!(disabled[name], false, "{mode} {name}");
                }
                let daylight = read(mode, "--no-far-night");
                let opaque = read(mode, "--no-far-glass");
                for name in ["tower-night", "tower-crowns"] {
                    assert_eq!(daylight[name], false);
                    assert_eq!(opaque[name], true);
                }
                for name in ["tower-panels", "far-windows"] {
                    assert_eq!(opaque[name], false);
                    assert_eq!(daylight[name], true);
                }
                assert_eq!(read(mode, "--no-tower-glass")["tower-panels"], false);
                let far = read(mode, "--no-gg2-far");
                for name in ["far-tree-density", "landmark-far-models", "far-paint", "far-fallback", "presidio-rule"] {
                    assert_eq!(far[name], false, "{mode} {name}");
                }
                for name in ["city-grass", "dolores-foliage", "tunnel-plant-clearance", "lawn-blades",
                    "sward-park-map", "lawn-mask-threads"] {
                    assert_eq!(start[name], true, "{mode} {name}");
                    assert_eq!(read(mode, &format!("--no-{name}"))[name], false, "{mode} {name}");
                }
                assert_eq!(read(mode, "--no-turf")["lawn-blades"], false);
                assert_eq!(read(mode, "--no-lawn-blades")["turf"], true);
                assert_eq!(read(mode, "--no-turf-sward --no-clump-sward")["sward-park-map"], false);
                assert_eq!(read(mode, "--no-lawn-mask-threads --lawn-mask-threads")["lawn-mask-threads"], true);
                assert_eq!(read(mode, ""), start);
            }
        });
    }

    #[test]
    fn regional_launch_needs_flight_and_a_selected_survey_for_mapped_details() {
        crate::switch_census::isolated_test("switch_census::activation::tests::regional_launch_needs_flight_and_a_selected_survey_for_mapped_details", || {
            let read = |line: &str| {
                let raw: Vec<_> = std::iter::once("--play").chain(line.split_whitespace()).map(String::from).collect();
                profile(&raw).unwrap()["resolved"].take()
            };
            let city = read("");
            assert_eq!(city["fly-mode"], true);
            assert_eq!(city["map-teleport"], true);
            assert_eq!(city["planet"], false);
            let route = "--planet --planet-at 0,179.99,100 --planet-package a.region --planet-package b.region --planet-surface-detail --planet-turf --planet-cover --planet-footways --planet-trees --planet-parking --planet-furniture --planet-clusters --planet-lumen --planet-ground-albedo --planet-trace-finishes --planet-roof-laps";
            let full = read(route);
            let active: Vec<_> = full.as_object().unwrap().iter().filter(|(k, _)| k.starts_with("planet")).collect();
            assert_eq!(active.len(), 16);
            for (name, value) in &active {
                assert_eq!(**value, true, "{name}");
            }
            for line in [format!("{route} --no-fly-mode"), format!("--no-planet {route}")] {
                let disabled = read(&line);
                for (name, _) in &active {
                    assert_eq!(disabled[name.as_str()], false, "{name} {line}");
                }
                assert_eq!(disabled["map-teleport"], true);
            }
            let plain = read(&format!("--no-planet-package {route} --no-map-teleport --no-planet-cache"));
            for key in ["planet-package", "planet-cache", "planet-trees", "planet-parking", "planet-turf", "planet-footways", "map-teleport"] {
                assert_eq!(plain[key], false, "{key}");
            }
            assert_eq!(plain["planet"], true);
            assert_eq!(plain["planet-surface-detail"], true);
            for off in ["planet-cover", "planet-footways", "planet-surface-detail", "planet-turf"] {
                assert_eq!(read(&format!("{route} --no-{off}"))["planet-turf"], false, "{off}");
            }
            assert_eq!(read(""), city);
        });
    }

    #[test]
    fn traffic_profile_keeps_lane_rules_and_contact_with_the_host() {
        crate::switch_census::isolated_test("switch_census::activation::tests::traffic_profile_keeps_lane_rules_and_contact_with_the_host", || {
            let read = |line: &str| {
                let raw: Vec<_> = line.split_whitespace().map(String::from).collect();
                profile(&raw).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look"] {
                let start = read(mode);
                for name in ["traffic-street-plan", "traffic-model-footprints", "traffic-passing",
                    "traffic-lane-openings", "traffic-recycle-spread", "corridor-traffic", "deck-walkers"] {
                    assert_eq!(start[name], true, "{mode} {name}");
                }
                for name in ["traffic-incidents", "traffic-emergencies", "traffic-bend-braking", "traffic-contact"] {
                    assert_eq!(start[name], false, "{mode} {name}");
                }
                let off = read(&format!("{mode} --no-traffic-lane-openings --no-traffic-recycle-spread --no-traffic-passing --no-traffic-model-footprints --no-corridor-traffic --traffic-incidents --traffic-emergencies --traffic-bend-braking"));
                for name in ["traffic-model-footprints", "traffic-passing", "traffic-lane-openings",
                    "traffic-recycle-spread", "corridor-traffic", "deck-walkers"] {
                    assert_eq!(off[name], false, "{mode} {name}");
                }
                for name in ["traffic-street-plan", "traffic-incidents", "traffic-emergencies", "traffic-bend-braking"] {
                    assert_eq!(off[name], true, "{mode} {name}");
                }
                let pedestrian = read(&format!("{mode} --no-deck-walkers --no-traffic-street-plan"));
                assert_eq!(pedestrian["corridor-traffic"], true);
                for name in ["deck-walkers", "traffic-model-footprints", "traffic-street-plan"] {
                    assert_eq!(pedestrian[name], false, "{mode} {name}");
                }
                assert_eq!(read(mode), start);
            }
            let net = read("--connect local --traffic-contact --traffic-street-plan --traffic-bend-braking");
            let remote = read("--connect 127.0.0.1:47800 --traffic-contact --traffic-street-plan --traffic-bend-braking");
            for name in ["traffic-contact", "traffic-street-plan", "traffic-passing", "traffic-bend-braking"] {
                assert_eq!(net[name], true, "{name}");
                assert_eq!(remote[name], false, "{name}");
            }
            assert_eq!(read("--connect local --traffic-contact --no-traffic-contact")["traffic-contact"], false);
        });
    }

    #[test]
    fn interpolation_overrides_follow_the_draw_clock_without_changing_the_player_step() {
        crate::switch_census::isolated_test("switch_census::activation::tests::interpolation_overrides_follow_the_draw_clock_without_changing_the_player_step", || {
            use std::sync::atomic::Ordering::Relaxed;
            for mode in ["--play", "--play-look"] {
                for (flags, agent, player, struck) in [
                    ("--no-motion-interp --player-interp --no-struck-people", false, true, false),
                    ("--no-player-interp --no-agent-interp --motion-interp", true, true, true),
                    ("--no-motion-interp --agent-interp", true, false, true),
                    ("--no-motion-interp", false, false, true),
                    ("", true, true, true),
                ] {
                    let words: Vec<_> = std::iter::once(mode).chain(flags.split_whitespace()).map(String::from).collect();
                    let report = profile(&words).unwrap();
                    assert_eq!(crate::agents::AGENT_INTERP.load(Relaxed), agent);
                    assert_eq!(crate::agents::PLAYER_INTERP.load(Relaxed), player);
                    assert_eq!(eo_player::people_contact::struck_people(), struck);
                    for (key, value) in [("motion-interp", agent && player), ("agent-interp", agent),
                        ("player-interp", player), ("struck-people", struck)] {
                        assert_eq!(report["resolved"][key], value, "{mode} {flags} {key}");
                    }
                }
            }
            let net = profile(&["--connect".into(), "local".into()]).unwrap();
            assert_eq!(net["resolved"]["motion-interp"], false);
        });
    }

    #[test]
    fn a_saved_crowd_preset_preserves_the_depth_contact_override() {
        crate::switch_census::isolated_test("switch_census::activation::tests::a_saved_crowd_preset_preserves_the_depth_contact_override", || {
            use eo_render::agents;
            for (preset, flag, expected) in [
                (true, "--no-people-capsules", false),
                (false, "--people-capsules", true),
                (true, "", true),
                (false, "", false),
            ] {
                let raw: Vec<_> = ["--play", "--people-depth-contact", flag].into_iter()
                    .filter(|s| !s.is_empty()).map(String::from).collect();
                let mut saved = eo_ui::settings::Settings::default();
                saved.features.crowd_detail = Some(preset);
                let mut args = crate::play::parse_play_for_test(&raw).unwrap();
                crate::ui::apply_play_settings(&saved, &raw, &mut args);
                assert_eq!(agents::people_capsules(), expected, "{preset} {flag}");
                assert_eq!(agents::people_depth_contact(), expected);
                let report = values(&args, &raw);
                for key in ["people-capsules", "people-depth-contact"] {
                    assert_eq!(report[key], expected, "{key} {preset} {flag}");
                }
            }
        });
    }

    #[test]
    fn crowd_render_choices_reach_the_shader_and_reset_between_launches() {
        crate::switch_census::isolated_test("switch_census::activation::tests::crowd_render_choices_reach_the_shader_and_reset_between_launches", || {
            use eo_render::agents;
            let read = |mode: &str, flags: &str| {
                let raw: Vec<_> = mode.split_whitespace().chain(flags.split_whitespace()).map(String::from).collect();
                profile(&raw).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look", "--connect local", "--ui"] {
                let before = read(mode, "");
                let blocked = read(mode, "--people-depth-contact --no-people-capsules");
                assert_eq!(blocked["people-depth-contact"], false);
                assert!(!agents::people_depth_contact() && !agents::people_capsules());
                let off = read(mode, "--npc-fade --no-npc-fade --no-people-contact --people-capsules --people-depth-contact --no-agent-occlusion --no-hero-motions-cache --no-agents-relaxed-math");
                assert!(!agents::people_contact() && !agents::npc_fade() && agents::people_depth_contact());
                assert!(!agents::relaxed_math() && !eo_agents::cmu_retarget::cache_enabled());
                assert_eq!(agents::draw_module_label(), agents::draw_module_label_for(false, eo_render::look::shader_features().cinematic));
                for name in ["people-contact", "npc-fade", "agent-occlusion", "hero-motions-cache", "agents-relaxed-math"] {
                    assert_eq!(off[name], false, "{mode} {name}");
                }
                assert_eq!(off["people-depth-contact"], true);
                let on = read(mode, "--no-npc-fade --npc-fade --people-contact --people-depth-contact --no-people-depth-contact");
                assert!(agents::people_contact() && agents::npc_fade() && !agents::people_depth_contact());
                for name in ["people-contact", "npc-fade", "agents-relaxed-math", "hero-motions-cache"] {
                    assert_eq!(on[name], true, "{mode} {name}");
                }
                assert_eq!(on["people-depth-contact"], false);
                assert_eq!(read(mode, ""), before);
            }
        });
    }

    #[test]
    fn launch_audio_distinguishes_a_silent_mix_from_disabled_audio() {
        crate::switch_census::isolated_test("switch_census::activation::tests::launch_audio_distinguishes_a_silent_mix_from_disabled_audio", || {
            let check = |line: &str, mixer: bool, null: bool| {
                let words: Vec<_> = line.split_whitespace().map(String::from).collect();
                let value = profile(&words).unwrap();
                assert_eq!(value["resolved"]["audio"], mixer, "{line}");
                assert_eq!(value["resolved"]["audio-null"], null, "{line}");
            };
            for mode in ["--play", "--play-look", "--ui", "--connect local"] {
                check(mode, true, false);
                check(&format!("{mode} --audio-null"), true, true);
                check(&format!("{mode} --no-audio --audio-null"), false, false);
                check(&format!("{mode} --audio-null --no-audio"), false, false);
            }
            check("--bench", true, true);
            check("--bench --no-audio", false, false);
            check("--play --bench", false, false);
        });
    }

    #[test]
    fn street_profiles_follow_the_builders_and_reset_each_inherited_choice() {
        crate::switch_census::isolated_test("switch_census::activation::tests::street_profiles_follow_the_builders_and_reset_each_inherited_choice", || {
            use eo_street::options as street;
            let read = |mode: &str, flags: &str| {
                let line: Vec<_> = mode.split_whitespace().chain(flags.split_whitespace()).map(String::from).collect();
                profile(&line).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look"] {
                let fresh = read(mode, "");
                let layout = read(mode, "--streetscape --street-survey --no-bikeways --street-pbr --no-road-wear --no-pavement-age --pavement-distress");
                assert!(street::streetscape());
                assert!(eo_kit::typology::wall_feet());
                assert!(eo_props::signal_poles::fit_name_blades());
                let plain = read(mode, "--streetscape --kit-wall-feet --no-kit-detail");
                assert_eq!(plain["kit-wall-feet"], false);
                assert!(!eo_kit::typology::wall_feet());
                for key in ["streetscape", "streetscape-look", "kit-wall-feet", "fit-name-blades", "sign-art-fallback",
                    "signal-corridor-finishes", "street-tapers", "survey-parking", "midblock-crossings", "pavement-distress"] {
                    assert_eq!(layout[key], true, "{mode} {key}");
                }
                for key in ["street-survey", "bikeways", "road-wear", "pavement-age"] {
                    assert_eq!(layout[key], false, "{mode} {key}");
                }
                let off = read(mode, "--streetscape --no-streetscape-look --no-kit-wall-feet --no-fit-name-blades --no-sign-art-fallback --no-signal-corridor-finishes --no-street-pbr --pavement-distress --no-pavement-repairs");
                assert!(street::streetscape());
                assert!(!eo_kit::typology::wall_feet());
                assert!(!eo_props::signal_poles::fit_name_blades());
                for key in ["streetscape-look", "kit-wall-feet", "fit-name-blades", "sign-art-fallback",
                    "signal-corridor-finishes", "pavement-distress", "street-pbr", "pavement-repairs"] {
                    assert_eq!(off[key], false, "{mode} {key}");
                }
                let on = read(mode, "--no-street-survey --street-survey --driveway-cuts --sidewalk-blend --no-auto-merge --no-streetscape-paint-over --no-far-walk-yield --sf-street-profiles --brick-tone --lane-wear --walk-chroma --slab-pours");
                assert!(street::driveway_cuts() && street::sidewalk_blend());
                assert!(!street::auto_merge_gaps() && !street::streetscape_paint_over() && !street::far_walk_yield());
                for key in ["street-survey", "driveway-cuts", "sidewalk-blend", "sf-street-profiles", "brick-tone",
                    "lane-wear", "walk-chroma", "slab-pours"] {
                    assert_eq!(on[key], true, "{mode} {key}");
                }
                let again = read(mode, "");
                for (key, _) in crate::site_options::street::values() {
                    assert_eq!(fresh[key], again[key], "{mode} {key}");
                }
            }
        });
    }

    #[test]
    fn bus_options_select_a_route_and_reset_when_the_next_world_has_none() {
        crate::switch_census::isolated_test("switch_census::activation::tests::bus_options_select_a_route_and_reset_when_the_next_world_has_none", || {
            let args = |line: &str| line.split_whitespace().map(String::from).collect::<Vec<_>>();
            for mode in ["--play", "--play-look", "--ui", "--connect local"] {
                let read = |extra: &str| profile(&args(&format!("{mode} {extra}"))).map(|mut p| p["resolved"].take());
                let on = read("--bus-sign-route 14 --bus-livery mixed --no-ferry-photo-frontage --no-rail-tunnel-filter").unwrap();
                for k in ["bus-sign", "bus-livery", "car-materials"] {
                    assert_eq!(on[k], true, "{mode} {k}");
                }
                assert_eq!(on["ferry-photo-frontage"], false);
                assert_eq!(on["rail-tunnel-filter"], false);
                for extra in ["--bus-sign --no-bus-sign --bus-livery mixed --no-bus-livery", ""] {
                    let off = read(extra).unwrap();
                    assert_eq!(off["rail-tunnel-filter"], true);
                    assert_eq!(off["ferry-photo-frontage"], true);
                    assert_eq!(off["bus-sign"], false);
                    assert_eq!(off["bus-livery"], false);
                }
                assert!(read("--bus-sign-route --no-bus-sign").is_err());
                assert!(read("--bus-livery missing-paint-scheme").is_err());
            }
            let options = crate::play::parse_args(&args("--play --bus-sign --bus-sign-route 14")).unwrap();
            assert_eq!(options.transit.route.as_deref(), Some("14"));
            for route in [None, Some("missing-route-for-test")] {
                eo_agents::bus_livery::set_chosen(Some(eo_agents::bus_livery::Choice::Mixed));
                eo_render::agents::set_bus_sign(Some([1; 20]));
                crate::TransitOptions { route: route.map(String::from), ..Default::default() }.install(&std::env::temp_dir());
                assert_eq!(eo_agents::bus_livery::chosen(), None);
                assert!(eo_landmarks::features::rail_tunnel_filter());
                assert!(eo_landmarks::features::ferry_photo_frontage());
                assert_eq!(eo_render::agents::bus_sign(), None);
            }
        });
    }

    #[test]
    fn rail_and_map_reports_follow_the_mode_and_available_service() {
        crate::switch_census::isolated_test("switch_census::activation::tests::rail_and_map_reports_follow_the_mode_and_available_service", || {
            let read = |mode: &str, extra: &str| {
                let line: Vec<_> = mode.split_whitespace().chain(extra.split_whitespace()).map(String::from).collect();
                profile(&line).unwrap()["resolved"].take()
            };
            let service = ["trains", "trains-cache", "train-patina", "rail-riders", "rail-gestures", "rail-terminal",
                "central-subway", "rail-entrances", "rail-cabin", "rail-destinations", "mission-stations",
                "rail-information", "rail-glazing"];
            for mode in ["--play", "--play-look", "--ui", "--connect local"] {
                let full = read(mode, "--subway --subway-art --map-palette-signal");
                let stations = read(mode, "--subway --subway-art --no-trains --rail-riders --rail-gestures");
                let no_art = read(mode, "--subway --no-subway-art --no-rail-riders --no-map-pois");
                for k in service {
                    assert_eq!(full[k], true, "{mode} {k}");
                    assert_eq!(stations[k], false, "{mode} {k}");
                }
                for k in ["running-escalators", "lift-interior", "well-daylight", "station-textures"] {
                    assert_eq!(stations[k], true, "{mode} {k}");
                }
                for k in ["map-pois", "map-rail-lines", "map-places", "map-station-icons", "map-layers",
                    "map-declutter", "map-walk-time", "map-hide-lines", "map-palette-signal"] {
                    assert_eq!(full[k], true, "{mode} {k}");
                    assert_eq!(no_art[k], false, "{mode} {k}");
                }
                assert_eq!(full["map-palette-harbor"], false);
                assert_eq!(no_art["rail-cabin"], true);
                for k in ["station-textures", "rail-riders", "rail-gestures"] {
                    assert_eq!(no_art[k], false, "{mode} {k}");
                }
                let off = read(mode, "--no-subway --trains --subway-art --no-map-rail-lines --map-palette-glass");
                for k in ["trains", "rail-cabin", "well-daylight", "station-textures", "map-rail-lines"] {
                    assert_eq!(off[k], false, "{mode} {k}");
                }
                assert_eq!(off["map-palette-glass"], true);
                assert_eq!(off["map-station-icons"], true);
            }
            for mode in ["--play", "--connect local"] {
                assert_eq!(read(mode, "--subway")["spawn-subway"], false);
                assert_eq!(read(mode, "--embarcadero")["spawn-subway"], true);
                assert_eq!(read(mode, "--spawn-subway --no-embarcadero")["spawn-subway"], false);
                assert_eq!(read(mode, "--drive-next")["drive-next"], true);
                let custom = read(mode, "--drive-next --no-car-hud");
                assert_eq!(custom["drive-next"], false);
                assert_eq!(custom["car-hud"], false);
                assert_eq!(custom["car-sound"], true);
            }
        });
    }

    #[test]
    fn coastal_controls_follow_local_terrain_and_the_shared_water_mask() {
        crate::switch_census::isolated_test("switch_census::activation::tests::coastal_controls_follow_local_terrain_and_the_shared_water_mask", || {
            let read = |mode: &str, extra: &str| {
                let line: Vec<_> = mode.split_whitespace().chain(extra.split_whitespace()).map(String::from).collect();
                profile(&line).map(|mut p| p["resolved"].take())
            };
            for mode in ["--play", "--play-look", "--ui", "--connect local"] {
                let p = read(mode, "--no-water-glint --no-dry-hulls --no-water-foam-lace --water-foam-lit --no-water-foam-lit").unwrap();
                for k in ["water-glint", "dry-hulls", "water-foam-lace", "water-foam-lit"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
                let p = read(mode, "--no-water-foam-lit --water-foam-lit --reflect-waves --no-reflect-waves --reflect-hit-cache").unwrap();
                assert_eq!(p["water-foam-lit"], true);
                assert_eq!(p["reflect-waves"], false);
                assert_eq!(p["reflect-hit-cache"], true);
                if mode == "--connect local" {
                    for flag in ["--no-basin-chop", "--no-sea-exact-height"] {
                        assert!(read(mode, flag).is_err(), "{mode} {flag}");
                    }
                    continue;
                }
                let p = read(mode, "--no-gg3-rock --no-flora2 --no-gg2-vegetation --no-sea-ease --no-sea-exact-height --no-basin-chop").unwrap();
                for k in ["scan-rocks", "rock-geology", "cliff-dressing", "surf-rocks", "scan-riprap",
                    "knoll-ground", "knoll-relief", "bluff-rock", "boulder-surf", "coastal-trees", "hill-rock",
                    "sea-ease", "sea-exact-height", "basin-chop"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
                let p = read(mode, "--no-surf-rocks --no-boulder-surf --no-hill-rock").unwrap();
                for k in ["bluff-rock", "scan-rocks", "coastal-trees", "sea-ease", "sea-exact-height"] {
                    assert_eq!(p[k], true, "{mode} {k}");
                }
                for k in ["surf-rocks", "boulder-surf", "hill-rock"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
            }
            let p = read("--play", "--no-rocky-reef").unwrap();
            assert_eq!(p["coastal-habitat"], true);
            for k in ["rocky-reef", "reef-kelp", "reef-rocks", "reef-materials", "reef-canopy-light"] {
                assert_eq!(p[k], false, "{k}");
            }
        });
    }

    #[test]
    fn garage_reports_follow_deck_geometry_and_local_exceptions() {
        crate::switch_census::isolated_test("switch_census::activation::tests::garage_reports_follow_deck_geometry_and_local_exceptions", || {
            let read = |mode: &str, extra: &str| {
                let line: Vec<_> = mode.split_whitespace().chain(extra.split_whitespace()).map(String::from).collect();
                profile(&line).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look"] {
                let base = read(mode, "");
                for k in ["lot-surface", "lot-cars", "lot-oil", "garage-structures", "garage-lights",
                          "garage-excavation", "garage-cores", "garage-ceiling", "garage-recorded-levels",
                          "garage-bays", "garage-arrows", "garage-grime", "garage-deck-finish"] {
                    assert_eq!(base[k], true, "{mode} {k}");
                }
                let p = read(mode, "--no-garage-pillars --garage-bays --no-garage-floor --no-garage-patina --no-garage-floor-decals");
                for k in ["garage-pillars", "garage-bays", "garage-floor", "garage-floor-decals", "garage-patina"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
                assert!(eo_kit::garages::deck_finish() && !eo_kit::garages::bays());
                assert!(!eo_render::cc0::garage_floor() && !eo_render::cc0_decals::garage_floor_decals());
                let p = read(mode, "--no-garage-deck-finish --garage-arrows --no-garage-deck-fill --no-garage-enclosure --no-garage-cinematic");
                for k in ["garage-arrows", "garage-bays", "garage-deck-fill", "garage-enclosure", "garage-cinematic"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
                assert!(eo_kit::garages::pillars() && !eo_kit::garages::aisle_arrows());
                let p = read(mode, "--no-garage-structures --garage-lights --no-stockton-tunnel --no-lot-oil --kerb-stalls --continuous-surfaces");
                for k in ["garage-structures", "garage-lights", "garage-excavation", "garage-ceiling", "lot-oil"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
                assert!(eo_street::options::kerb_stalls() && eo_kit::clutter::continuous_surfaces());
                let p = read(mode, "--no-garage-structures --stockton-tunnel");
                assert_eq!(p["garage-structures"], false);
                assert_eq!(p["garage-ceiling"], true);
                assert_eq!(p["garage-lights"], false);
                assert_eq!(read(mode, ""), base);
            }
        });
    }

    #[test]
    fn environment_controls_follow_the_native_passes_and_water_mask() {
        crate::switch_census::isolated_test("switch_census::activation::tests::environment_controls_follow_the_native_passes_and_water_mask", || {
            let read = |mode: &str, options: &str| {
                let raw: Vec<_> = mode.split_whitespace().chain(options.split_whitespace()).map(String::from).collect();
                profile(&raw).unwrap()["resolved"].take()
            };
            for mode in ["--play", "--play-look", "--ui", "--connect local"] {
                let p = read(mode, "--sky-fit --overcast-measured --overcast-sky-light --deck-law --spectral-air");
                for k in ["sky-fit", "overcast-measured", "overcast-sky-light", "deck-law", "spectral-air"] {
                    assert_eq!(p[k], true, "{mode} {k}");
                }
                let p = read(mode, "--no-bridges4 --no-gg2-daylight --no-gg3-colour");
                for k in ["bridge-wires", "bridge-curtain", "bridges3"] {
                    assert_eq!(p[k], true, "{mode} {k}");
                }
                for k in ["bridges4", "bridge-crest", "gg3-bridge", "paint-brdf2", "gg-aging", "gg-fade",
                    "ground-albedo", "cirrus", "measured-aerosol", "sun-spectrum2", "meter-highlights"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
                let p = read(mode, "--no-gg-grime --no-bridge-air --no-meter-highlights --sky-fit --no-sky-fit --overcast-sky-light --no-overcast-sky-light");
                for k in ["bridge-air", "gg-grime", "meter-highlights", "sky-fit", "overcast-sky-light"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
                for k in ["bridge-night", "bridge-arch2", "gg-underside", "gg-aging", "cirrus", "sun-spectrum2"] {
                    assert_eq!(p[k], true, "{mode} {k}");
                }
                let p = read(mode, "--no-bridge-detail");
                assert_eq!(p["leg-cells"], false, "{mode}");
                assert_eq!(p["bridge-finish"], true, "{mode}");
            }
            for mode in ["--play", "--play-look", "--ui"] {
                let p = read(mode, "--no-gg3 --no-water-current");
                for k in ["gg3-water", "gg3-colour", "gg3-bridge", "water-current", "wave-action", "bathymetry",
                    "water-body2", "ppr-dash", "paint-weathering", "meter-highlights"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
                for k in ["gg2-water", "beach-profiles", "wave-depth", "coastal-waves", "sediment", "bridge-finish"] {
                    assert_eq!(p[k], true, "{mode} {k}");
                }
                let p = read(mode, "--no-gg2-water --no-bridges2");
                for (flag, _) in eo_water::switches::SWITCHES {
                    let k = flag.trim_start_matches("--no-");
                    if k != "gg3" { assert_eq!(p[k], false, "{mode} {k}"); }
                }
                assert_eq!(p["bridge-wire-sky"], false);
                assert_eq!(p["gg3"], true);
            }
            for mode in ["--play", "--play-look"] {
                let p = read(mode, "--no-water-physics --water-physics --no-wake-feedback --no-wave-depth");
                assert_eq!(p["water-transport"], true);
                assert_eq!(p["wave-depth"], false);
                assert_eq!(p["wake-feedback"], false);
                assert_eq!(p["wave-action"], true);
                let p = read(mode, "--no-water-transport");
                for k in ["wave-depth", "wave-action", "wind-history", "coastal-waves", "coastal-flow",
                    "wake-feedback", "sediment", "water-transport"] {
                    assert_eq!(p[k], false, "{mode} {k}");
                }
            }
        });
    }

    #[test]
    fn nanite_displacement_override_preserves_city_and_parallax() {
        crate::switch_census::isolated_test("switch_census::activation::tests::nanite_displacement_override_preserves_city_and_parallax", || {
            for mode in ["--play", "--play-look"] {
                let mut flags = [mode, "--quality", "high", "--nanite-pages", "--nanite-lod", "--nanite-city",
                    "--uv0-maps", "--material-parallax"].map(String::from).to_vec();
                for (flag, expected) in [("", true), ("--no-nanite-displacement", false), ("--nanite-displacement", true)] {
                    if !flag.is_empty() {
                        flags.push(flag.into());
                    }
                    let p = profile(&flags).unwrap();
                    let resolved = &p["resolved"];
                    assert_eq!(resolved["nanite-displacement"], expected, "{mode} {flag}");
                    for key in ["nanite-pages", "nanite-lod", "nanite-city", "uv0-maps", "material-parallax"] {
                        assert_eq!(resolved[key], true, "{mode} {flag} changed {key}");
                    }
                }
                flags.push("--no-uv0-maps".into());
                assert_eq!(profile(&flags).unwrap()["resolved"]["nanite-displacement"], false);
            }
        });
    }

    #[test]
    fn launch_reports_follow_geometry_room_and_light_dependencies() {
        crate::switch_census::isolated_test("switch_census::activation::tests::launch_reports_follow_geometry_room_and_light_dependencies", || {
            for mode in ["--play", "--play-look"] {
                let flags = ["virtual-geometry", "shared-geometry", "nanite-pages", "nanite-lod",
                    "nanite-city", "nanite-foliage", "rt-shadows", "rt-local-lights", "rt-map-hold",
                    "rt-interior-emitters", "far-canopy", "measured-canopy", "one-lawn",
                    "glass-detail", "glass-reproject", "scene-light-capture", "water-reprojection",
                    "order-ray-structures", "pane-past-stand-ins"];
                for on in [true, false] {
                    let mut start = vec![String::from(mode)];
                    let keys = flags.into_iter().chain(eo_render::cc0::SET_A_SWITCHES.map(|(name, _)| name));
                    start.extend(keys.clone().map(|name| format!("--{}{name}", if on { "" } else { "no-" })));
                    let p = profile(&start).unwrap();
                    for key in keys {
                        assert_eq!(p["resolved"][key], on, "{mode} {key}");
                    }
                    if on {
                        start.extend(["--no-shared-geometry", "--no-rt-shadows", "--no-rt-local-lights"].map(String::from));
                        let p = profile(&start).unwrap();
                        for key in ["nanite-pages", "nanite-lod", "nanite-city", "nanite-foliage",
                            "rt-map-hold", "rt-interior-emitters"] {
                            assert_eq!(p["resolved"][key], false, "{mode} {key}");
                        }
                    }
                }
                let mut start = [mode, "--no-measured-defaults", "--interior-light"].map(String::from).to_vec();
                // Four other room effects use the same cells. Removing just
                // one consumer leaves the cache available to the others.
                let mut shared = start.clone();
                shared.push("--no-rooms-by-traced-light".into());
                let p = profile(&shared).unwrap();
                assert_eq!(p["resolved"]["rooms-by-traced-light"], false);
                assert_eq!(p["resolved"]["lumen-hit-cache"], true);
                start.extend(["--no-room-bounce-mean", "--no-room-cell-memory", "--no-room-sun-patch",
                    "--no-room-cell-blend"].map(String::from));
                for (extra, on) in [("", true), ("--no-rooms-by-traced-light", false),
                    ("--rooms-by-traced-light", true), ("--no-lumen-hit-cache", false),
                    ("--lumen-hit-cache", true)] {
                    if !extra.is_empty() {
                        start.push(extra.into());
                    }
                    assert_eq!(profile(&start).unwrap()["resolved"]["lumen-hit-cache"], on, "{mode} {extra}");
                }
            }
        });
    }

    #[test]
    fn building_reports_follow_the_planners_without_carrying_state_between_profiles() {
        crate::switch_census::isolated_test("switch_census::activation::tests::building_reports_follow_the_planners_without_carrying_state_between_profiles", || {
            let keys = ["stucco-variety", "stucco-storey-heights", "full-bay-openings", "bevel-free-edges",
                "real-doors", "smooth-doors", "front-walk-floor", "row-front-floor", "front-yards",
                "ground-level", "plan-yard-ground", "low-frontage-floor", "pcg-city-infill",
                "pcg-opening-trim", "street-dress", "walk-in-shops", "cafe-life", "front-fittings",
                "house-plans", "house-interior-detail", "doelger-blueprint", "skirt-normals", "skirt-panels",
                "yard-detail", "garage-aprons"];
            let baseline = profile(&["--play".into()]).unwrap();
            for mode in ["--play", "--play-look"] {
                for on in [true, false] {
                    let mut start = vec![String::from(mode)];
                    start.extend(keys.map(|name| format!("--{}{name}", if on { "" } else { "no-" })));
                    let p = profile(&start).unwrap();
                    for name in keys {
                        assert_eq!(p["resolved"][name], on, "{mode} {name}");
                    }
                    if on {
                        start.extend(["--no-yard-detail", "--no-pcg-city-infill", "--no-front-walk-floor",
                            "--no-street-dress"].map(String::from));
                        let p = profile(&start).unwrap();
                        for name in ["plan-yard-ground", "pcg-opening-trim", "front-yards", "ground-level"] {
                            assert_eq!(p["resolved"][name], false, "{mode} {name}");
                        }
                        assert_eq!(p["resolved"]["street-dress"], true, "aprons still need the cut");
                    }
                }
                let fresh = profile(&["--play".into()]).unwrap();
                for name in keys {
                    assert_eq!(fresh["resolved"][name], baseline["resolved"][name], "{mode} leaked {name}");
                }
            }
        });
    }

    #[test]
    fn resident_reports_follow_actor_inputs_and_camera_overrides() {
        crate::switch_census::isolated_test("switch_census::activation::tests::resident_reports_follow_actor_inputs_and_camera_overrides", || {
            let dependents = ["npc-carry-grip", "people-inset-shadows", "people-eye-chart", "people-wardrobe",
                "people-portrait", "strand-hair", "strand-depth-order"];
            for mode in ["--play", "--play-look"] {
                let mut start = [mode, "--npc-hero", "--npc-life", "--npc-living", "--no-npc-voice",
                    "--no-npc-llm-mind", "--shade-exposure", "--daylight-shoulder"].map(String::from).to_vec();
                start.extend(dependents.map(|name| format!("--{name}")));
                let on = profile(&start).unwrap();
                for name in dependents.into_iter().chain(["npc-life", "npc-hero", "npc-dogs", "people-live-pose",
                    "people-hd-head", "people-morphs", "people-sss", "people-eyes", "people-hair-hq",
                    "people-wrinkles", "people-fur", "hero-probe", "daylight-shoulder", "shade-exposure"]) {
                    assert_eq!(on["resolved"][name], true, "{mode} {name}");
                }
                start.extend(["--no-people-live-pose", "--no-npc-dogs", "--no-shade-exposure",
                    "--no-daylight-shoulder"].map(String::from));
                let off = profile(&start).unwrap();
                for name in dependents.into_iter().chain(["npc-hero", "people-live-pose", "npc-dogs",
                    "npc-voice", "npc-llm-mind", "shade-exposure", "daylight-shoulder"]) {
                    assert_eq!(off["resolved"][name], false, "{mode} {name}");
                }
                for name in ["npc-life", "people-sss", "people-eyes", "npc-stories"] {
                    assert_eq!(off["resolved"][name], true, "{mode} {name}");
                }
            }
        });
    }

    #[test]
    fn driving_profiles_match_the_controller_and_keep_explicit_overrides() {
        crate::switch_census::isolated_test("switch_census::activation::tests::driving_profiles_match_the_controller_and_keep_explicit_overrides", || {
            use eo_player::vehicle::settings::{self, Car};
            let keys = ["car-own-drive", "car-body-shape", "car-tyre-slip", "car-full", "car-lamp-master",
                "car-wheel-master", "car-wear", "car-glass-master", "car-paint-master", "car-fleet-finish",
                "car-live-look", "crash-drive", "crash-sound", "breakaway-props", "solid-traffic",
                "wheel-blur", "dented-car-rays", "car-sharp-reflections", "measured-defaults"];
            let read = |line: &str| {
                let words: Vec<_> = line.split_whitespace().map(String::from).collect();
                profile(&words).unwrap()["resolved"].clone()
            };
            for mode in ["--play", "--play-look", "--play --quality low", "--play --quality medium",
                         "--play --quality high", "--play --quality hyper"] {
                let row = read(mode);
                for k in keys { assert_eq!(row[k], true, "{mode} {k}"); }
                assert!(settings::of(Car::Van).own_drive && settings::of(Car::Van).tyre_slip);
                assert!(settings::of(Car::Sedan).crash_drive);
                assert!(eo_player::vehicle::body_shapes() && eo_player::moving_solids::solid_traffic());
                assert!(eo_player::breakaway::breakaway_props() && eo_player::impacts::crash_sound());
                assert!(eo_render::agents::car_glass_master() && eo_render::car_wear::car_wear());
                let off = read(&format!("{mode} --no-car-own-drive --no-car-tyre-slip --no-crash-drive --no-solid-traffic --no-breakaway-props --no-car-lamp-master --no-wheel-blur"));
                for k in ["car-own-drive", "car-tyre-slip", "crash-drive", "solid-traffic", "breakaway-props",
                          "car-lamp-master", "wheel-blur"] { assert_eq!(off[k], false, "{mode} {k}"); }
                assert_eq!(off["car-full"], true);
                assert!(!settings::of(Car::Van).own_drive && !settings::of(Car::Van).tyre_slip);
                assert!(!eo_player::breakaway::breakaway_props() && !eo_render::car_lamp_master::car_lamp_master());
            }
            let mixed = read("--play --car-wheel-master --no-car-full --car-glass-master");
            for k in ["car-wheel-master", "car-glass-master", "car-own-drive"] { assert_eq!(mixed[k], true, "{k}"); }
            for k in ["car-full", "car-wear", "car-live-look", "car-damage", "car-sharp-reflections"] {
                assert_eq!(mixed[k], false, "{k}");
            }
            let connected = read("--connect local");
            assert_eq!(connected["car-damage"], true);
            assert_eq!(connected["crash-crumple"], true);
            for k in ["car-own-drive", "car-full", "car-wear", "solid-traffic", "measured-defaults"] {
                assert_eq!(connected[k], false, "{k} leaked from play");
            }
            let bare = read("");
            for k in keys { assert_eq!(bare[k], false, "bare {k} leaked from play"); }
            assert_eq!(read("--play --no-measured-defaults")["car-own-drive"], false);
            assert_eq!(read("--play")["car-own-drive"], true);
        });
    }

    #[test]
    fn material_profiles_match_the_applied_pipeline_in_play_and_capture() {
        crate::switch_census::isolated_test("switch_census::activation::tests::material_profiles_match_the_applied_pipeline_in_play_and_capture", || {
            use eo_render::pbr_pipeline as pbr;
            for mode in ["--play", "--play-look"] {
                let check = |extra: &[&str]| {
                    let start: Vec<String> = std::iter::once(mode).chain(extra.iter().copied()).map(String::from).collect();
                    let report = profile(&start).unwrap();
                    let mut raw = measured::launch_line(&start, || false).unwrap_or_else(|| start.clone());
                    let args = if mode == "--play" {
                        crate::play::census_start(&mut raw).unwrap().0
                    } else {
                        crate::parse_args_from(&raw).unwrap()
                    };
                    args.play_globals.as_ref().expect("play look").apply();
                    for (on, _, bit) in pbr::SWITCH_BITS {
                        assert_eq!(report["resolved"][&on[2..]], pbr::mask() & bit != 0, "{start:?} {on}");
                    }
                    pbr::mask()
                };
                assert_eq!(check(&[]) & pbr::PLAY_DEFAULT_MASK, pbr::PLAY_DEFAULT_MASK);
                for (_, off, bit) in pbr::PLAY_DEFAULT_SWITCH_BITS {
                    assert_eq!(check(&[off]) & pbr::PLAY_DEFAULT_MASK, pbr::PLAY_DEFAULT_MASK & !bit, "{mode} {off}");
                }
                assert_ne!(check(&["--scan-colour"]) & pbr::BIT_SCAN_COLOUR, 0);
                assert_eq!(check(&[]) & pbr::BIT_SCAN_COLOUR, 0);
            }
        });
    }

    #[test]
    fn street_controls_select_the_same_shader_bits_in_play_and_capture() {
        crate::switch_census::isolated_test("switch_census::activation::tests::street_controls_select_the_same_shader_bits_in_play_and_capture", || {
            use crate::models::{STREET_DETAILS, street_detail_bits};
            use eo_render::look::{AGED_AGGREGATE, MATTE_WHEEL_PATHS, PLAZA_SETTS, STREET_AGGREGATE, STREET_GLARE, STREET_WEAR, WALK_RELIEF};
            let all = AGED_AGGREGATE | MATTE_WHEEL_PATHS | PLAZA_SETTS | STREET_AGGREGATE | WALK_RELIEF | STREET_GLARE | STREET_WEAR;
            assert_eq!(street_detail_bits(&[], true), all);
            assert_eq!(street_detail_bits(&[], false), 0);
            for mode in ["--play", "--play-look", "--ui", "--connect local"] {
                for (name, mask) in STREET_DETAILS {
                    let mut raw: Vec<_> = mode.split_whitespace().map(String::from).collect();
                    raw.extend(["--street-pbr".into(), format!("--no-{name}")]);
                    let off = profile(&raw).unwrap();
                    let lost = if mask == STREET_AGGREGATE { mask | AGED_AGGREGATE } else { mask };
                    assert_eq!(street_detail_bits(&raw, true), all & !lost, "{mode} {name}");
                    for (other, bit) in STREET_DETAILS {
                        assert_eq!(off["resolved"][other], bit & lost == 0, "{mode} {name} vs {other}");
                    }
                    raw.push(format!("--{name}"));
                    let enabled = profile(&raw).unwrap();
                    assert_eq!(street_detail_bits(&raw, true), all);
                    assert_eq!(enabled["resolved"][name], true);
                    raw.push("--no-street-pbr".into());
                    let parent = profile(&raw).unwrap();
                    for (other, _) in STREET_DETAILS {
                        assert_eq!(parent["resolved"][other], false, "{mode} {other}");
                    }
                }
            }
        });
    }

    #[test]
    fn row_house_controls_change_only_their_own_kit_rules() {
        crate::switch_census::isolated_test("switch_census::activation::tests::row_house_controls_change_only_their_own_kit_rules", || {
            use eo_kit::archetypes::victorian_row as row;
            for mode in [&[][..], &["--play"], &["--ui"], &["--play-look"], &["--connect", "local"]] {
                let mut raw: Vec<_> = mode.iter().map(|s| s.to_string()).collect();
                let plain = profile(&raw).unwrap();
                let names = ["victorian-post-fix", "victorian-clad-basement"];
                let baseline = eo_kit::rules_cache_tag();
                let initial = [row::post_fix(), row::clad_basement()];
                for (i, name) in names.iter().enumerate() {
                    assert_eq!(plain["resolved"][name], initial[i], "{mode:?} {name}");
                    let mut tags = Vec::new();
                    for enabled in [false, true, false] {
                        raw.push(if enabled { format!("--{name}") } else { format!("--no-{name}") });
                        let result = profile(&raw).unwrap();
                        let mut wanted = initial;
                        wanted[i] = enabled;
                        assert_eq!([row::post_fix(), row::clad_basement()], wanted, "{mode:?} {raw:?}");
                        for (field, value) in names.iter().zip(wanted) {
                            assert_eq!(result["resolved"][field], value, "{mode:?} {raw:?}");
                        }
                        tags.push(eo_kit::rules_cache_tag());
                    }
                    assert_ne!(tags[0], tags[1]);
                    assert_eq!(tags[0], tags[2]);
                    raw.truncate(mode.len());
                    profile(&raw).unwrap();
                    assert_eq!(eo_kit::rules_cache_tag(), baseline);
                }
            }
        });
    }

    #[test]
    fn site_switches_reach_the_native_builders_before_they_load_content() {
        crate::switch_census::isolated_test("switch_census::activation::tests::site_switches_reach_the_native_builders_before_they_load_content", || {
            for mode in ["--play", "--ui", "--play-look"] {
                let args = [mode, "--yard-detail", "--yard-lidar-trees"].map(String::from);
                let full = profile(&args).unwrap();
                for (name, enabled) in crate::site_options::values() {
                    assert!(enabled, "{mode} {name}");
                    assert_eq!(full["resolved"][name], true);
                }
                for &kill in crate::site_options::SWITCHES {
                    let Some(disabled) = kill.strip_prefix("--no-") else { continue };
                    let mut raw = args.to_vec();
                    raw.push(kill.to_owned());
                    let off = profile(&raw).unwrap();
                    for (name, value) in crate::site_options::values() {
                        let child = disabled == "yard-plants" && matches!(name, "yard-objects" | "yard-stairs" | "yard-wood");
                        assert_eq!(value, name != disabled && !child, "{mode} {kill} {name}");
                        assert_eq!(off["resolved"][name], value);
                    }
                }
                let plain = profile(&[mode.into(), "--no-yard-detail".into()]).unwrap();
                for name in ["yard-lidar-trees", "yard-plants", "yard-objects", "yard-stairs", "yard-wood"] {
                    assert_eq!(plain["resolved"][name], false, "{mode} {name}");
                }
                assert!(eo_render::ground2::on("green") && eo_render::ground2::on("hills"));
                assert!(eo_data::roof_colours::enabled());
            }
        });
    }

    #[test]
    fn road_reports_follow_the_builders_and_explicit_kills() {
        // Each process owns one immutable set of survey, road and lamp options.
        const TEST: &str = "switch_census::activation::tests::road_reports_follow_the_builders_and_explicit_kills";
        const KEY: &str = "EO_TEST_ROAD_CASE";
        let options: Vec<_> = eo_structures::road_options().into_iter()
            .chain(eo_landmarks::bay_bridge::road_options())
            .chain(eo_landmarks::golden_gate::road_options())
            .map(|(name, _)| name).collect();
        if let Ok(case) = std::env::var(KEY) {
            let raw: Vec<_> = std::env::args().skip_while(|s| s != "--").skip(1).collect();
            let args = crate::parse_args_from(&raw).unwrap();
            let report = values(&args, &raw);
            for (name, built) in eo_structures::road_options().into_iter()
                .chain(eo_landmarks::bay_bridge::road_options())
                .chain(eo_landmarks::golden_gate::road_options()) {
                assert_eq!(report[name], built, "{case} {name} differs from the builder");
            }
            if case == "parents" {
                for name in ["bay-linear-lenses", "bay-upper-lamp-alignment", "east-span-optics",
                             "golden-gate-lens-angles", "golden-gate-lens-light", "golden-gate-distant-lamps",
                             "golden-gate-road-landings", "golden-gate-toll-canopy", "golden-gate-toll-cushions",
                             "golden-gate-deck-seals", "golden-gate-exposed-aggregate"] {
                    assert!(!report[name], "{name} survived its prerequisite");
                }
                assert!(report["structure-edge-lines"]);
            } else {
                for &name in &options {
                    assert_eq!(report[name], case == "on", "{case} {name}");
                }
            }
            if case == "bare" {
                let choices: Vec<_> = options.iter().map(|name| format!("--{name}")).collect();
                let report = profile(&choices).unwrap();
                let reset = profile(&[]).unwrap();
                for name in &options {
                    assert_eq!(report["resolved"][*name], true, "offline query missed {name}");
                    if *name != "golden-gate-surfaces" && *name != "golden-gate-finish" {
                        assert_eq!(reset["resolved"][*name], false, "offline query retained {name}");
                    }
                    for flag in [format!("--{name}"), format!("--no-{name}")] {
                        assert!(eo_structures::cache::NAMED_ARGS.contains(&flag.as_str()), "missing from the road cache key {flag}");
                    }
                }
            }
            return;
        }
        assert_eq!(options.len(), 30);
        for case in ["bare", "on", "off", "parents"] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.env(KEY, case).env_remove("EO_GOLDEN_GATE_SURFACES")
                .args(["--exact", TEST, "--test-threads=1", "--"]);
            if case == "off" {
                cmd.args(options.iter().map(|name| format!("--no-{name}")));
            }
            if case != "bare" {
                cmd.args(options.iter().map(|name| format!("--{name}")));
            }
            if case == "parents" {
                cmd.args(["--no-bay-lower-lighting", "--no-bridge-members", "--no-east-span-lighting",
                          "--no-golden-gate-surfaces", "--no-golden-gate-toll-lanes", "--no-golden-gate-pavement"]);
            }
            let out = cmd.output().unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && text.contains("1 passed; 0 failed"),
                    "{case}: {text}\n{}", String::from_utf8_lossy(&out.stderr));
        }
    }

    #[test]
    fn surface_reports_follow_shader_inputs_and_explicit_kills() {
        crate::switch_census::isolated_test("switch_census::activation::tests::surface_reports_follow_shader_inputs_and_explicit_kills", || {
            let start = ["--play".to_string()];
            let play = profile(&start).unwrap();
            for &flag in crate::SURFACE_OVERRIDES {
                let Some(name) = flag.strip_prefix("--no-") else { continue };
                assert_eq!(play["resolved"][name], true, "{flag}");
                let off = profile(&["--play".into(), flag.into()]).unwrap();
                assert_eq!(off["resolved"][name], false, "{flag}");
            }
            let glass = ["--room-pixels", "--window-habits", "--covering-relief", "--real-windows",
                         "--coated-aluminium", "--steady-rooms"].map(String::from);
            let on = profile(&glass).unwrap();
            for name in ["room-pixels", "even-slats", "window-habits", "covering-relief",
                         "real-windows", "window-daylight", "coated-aluminium", "steady-rooms"] {
                assert_eq!(on["resolved"][name], true, "{name}");
            }
            let mut overrides = glass.to_vec();
            overrides.extend(["--no-even-slats", "--no-window-habits", "--no-pane-reflectance",
                              "--no-room-atlas", "--no-area-paint", "--area-paint"].map(String::from));
            let off = profile(&overrides).unwrap();
            for name in ["even-slats", "covering-relief", "pane-reflectance", "room-atlas", "area-paint"] {
                assert_eq!(off["resolved"][name], false, "{name}");
            }
            assert_eq!(off["resolved"]["room-pixels"], true);
        });
    }

    #[test]
    fn moored_boats_follow_docks_water_and_the_landmark_set() {
        crate::switch_census::isolated_test("switch_census::activation::tests::moored_boats_follow_docks_water_and_the_landmark_set", || {
            for (off, docks, fleet) in [("--no-landmarks", false, false), ("--no-landmarks2", false, false),
                ("--no-floating-docks", false, false), ("--no-boats", true, false),
                ("--no-boat-motion", true, true), ("--no-water", true, true)] {
                let sample = profile(&["--play-look", "--boat-interiors", off].map(String::from)).unwrap();
                let values = &sample["resolved"];
                assert_eq!(values["floating-docks"], docks, "{off}");
                assert_eq!(values["boats"], fleet, "{off}");
                assert_eq!(values["boat-motion"], false, "{off}");
                assert_eq!(values["boat-interiors"], false, "{off}");
            }
            for start in [&["--play"][..], &["--ui"], &["--connect", "local"]] {
                let mut args: Vec<_> = start.iter().map(|s| s.to_string()).collect();
                args.push("--no-floating-docks".into());
                let sample = profile(&args).unwrap();
                for name in ["floating-docks", "boats", "boat-motion", "boat-interiors"] {
                    assert_eq!(sample["resolved"][name], false, "{start:?} {name}");
                }
            }
        });
    }

    #[test]
    fn launch_names_follow_the_command_line_and_transport_bits() {
        crate::switch_census::isolated_test("switch_census::activation::tests::launch_names_follow_the_command_line_and_transport_bits", || {
            let park = profile(&["--capture-golden-gate-park".into()]).unwrap();
            assert_eq!(park["resolved"]["capture-golden-gate-park"], true);
            assert!(park["resolved"].get("capture-park").is_none());
            for mode in ["--play", "--play-look", "--ui"] {
                let bare = profile(&[mode.into()]).unwrap();
                assert_eq!(bare["resolved"]["lounge"], true);
                assert_eq!(bare["resolved"]["capture-golden-gate-park"], false);
                assert!(bare["resolved"].get("lounge-motions").is_none());
                for name in eo_render::transport::TRANSPORT_SWITCHES {
                    assert_eq!(bare["resolved"][name], false, "{mode} {name}");
                    let state = profile(&[mode.into(), "--no-lounge".into(), "--light-transport".into(),
                        format!("--no-{name}")]).unwrap();
                    assert_eq!(state["resolved"]["lounge"], false);
                    assert_eq!(state["resolved"]["light-transport"], false);
                    for member in eo_render::transport::TRANSPORT_SWITCHES {
                        assert_eq!(state["resolved"][member], member != name, "{mode} {member}");
                    }
                }
            }
        });
    }

    #[test]
    fn fresh_profiles_separate_mode_requests_from_resolved_controls() {
        crate::switch_census::isolated_test("switch_census::activation::tests::fresh_profiles_separate_mode_requests_from_resolved_controls", verify_profiles);
    }

    fn verify_profiles() {
        let _lock = crate::house_furnishings::house_plan_guard();
        for mode in ["--play", "--play-look", "--ui"] {
            for (off, props, signals) in [("--no-props2", false, false), ("--no-props", false, false),
                ("--no-signals", true, false), ("--no-signal-light", true, true)] {
                let parsed = profile(&[mode, off].map(String::from)).unwrap();
                assert_eq!(parsed["resolved"]["props2"], props, "{mode} {off}");
                assert_eq!(parsed["resolved"]["signals"], signals, "{mode} {off}");
                assert_eq!(parsed["resolved"]["signal-models"], off == "--no-props" || signals, "{mode} {off}");
            }
        }
        for (off, fleet) in [("--no-boats", false), ("--no-props", false), ("--no-boat-motion", true)] {
            let line = ["--play", "--boat-interiors", off].map(String::from);
            let parsed = profile(&line).unwrap();
            assert_eq!(parsed["resolved"]["boats"], fleet, "{off}");
            assert_eq!(parsed["resolved"]["boat-motion"], false, "{off}");
            assert_eq!(parsed["resolved"]["boat-interiors"], false, "{off}");
        }
        let launch = profiles().unwrap();
        let p = &launch["profiles"];
        for &(name, _) in measured::rows().filter(|(name, _)| measured::trial(name)) {
            assert_eq!(p["trial"]["resolved"][name], true, "{name} did not reach the world trial");
        }
        assert_eq!(p["bare"]["quality"], "medium");
        for (mode, row) in p.as_object().unwrap() {
            for &(name, _) in measured::WORLD {
                assert_eq!(row["resolved"][name], true, "{mode} {name}");
            }
        }
        for mode in ["", "--play", "--play-look", "--ui", "--connect local"] {
            let flags = format!("{mode} --no-water-waves --no-natural-grass --no-tree-tone --no-palm-leaf-albedo");
            let args: Vec<_> = flags.split_whitespace().map(String::from).collect();
            let off = profile(&args).unwrap();
            for &(name, _) in measured::WORLD {
                assert_eq!(off["resolved"][name], false, "{mode} {name}");
            }
        }
        assert_eq!(launch["prerequisites"]["car-map-header"], json!(["car-hud"]));
        assert_eq!(launch["prerequisites"]["edge-coverage"], json!(["stable-edges"]));
        assert_eq!(launch["prerequisites"]["motion-coverage"], json!(["edge-coverage"]));
        for mode in ["--play", "--play-look"] {
            for bits in 0..8 {
                let args = [
                    mode,
                    if bits & 1 != 0 { "--stable-edges" } else { "--no-stable-edges" },
                    if bits & 2 != 0 { "--edge-coverage" } else { "--no-edge-coverage" },
                    if bits & 4 != 0 { "--motion-coverage" } else { "--no-motion-coverage" },
                ];
                let selected = profile(&args.map(String::from)).unwrap();
                for (name, mask) in [("stable-edges", 1), ("edge-coverage", 3), ("motion-coverage", 7)] {
                    assert_eq!(selected["resolved"][name], bits & mask == mask, "{args:?} {name}");
                }
            }
        }
        for mode in ["play", "connected", "capture", "shared"] {
            assert_eq!(p[mode]["resolved"]["car-hud"], true, "{mode}");
            assert_eq!(p[mode]["resolved"]["car-map-header"], true, "{mode}");
            assert_eq!(p[mode]["resolved"]["agx"], true, "{mode}");
        }
        let footer = profile(&["--play".into(), "--no-car-map-header".into()]).unwrap();
        assert_eq!(footer["resolved"]["car-map-header"], false);
        assert_eq!(footer["resolved"]["car-hud"], true);
        for mode in ["play", "low", "medium", "high", "hyper", "trial"] {
            assert_eq!(p[mode]["resolved"]["npc-voice"], false, "{mode}");
            assert_eq!(p[mode]["resolved"]["npc-llm-mind"], false, "{mode}");
        }
        let controls = ["--play", "--no-agx", "--stable-edges", "--edge-coverage", "--motion-coverage", "--no-stable-edges"];
        let overrides = profile(&controls.map(String::from)).unwrap();
        for control in ["agx", "stable-edges", "edge-coverage", "motion-coverage"] {
            assert_eq!(overrides["resolved"][control], false, "{control}");
        }
        let start = ["--play", "--no-car-hud", "--no-vehicle-entry"].map(String::from);
        let off = profile(&start).unwrap();
        assert_eq!(off["resolved"]["car-hud"], false);
        assert_eq!(off["resolved"]["vehicle-entry"], false);
        assert_eq!(p["play"]["resolved"]["vehicle-entry"], true);
        for name in ["lawn-depth-first", "leaf-query-cards-only", "tree-nursery", "tree-collection", "veg-baseline"] {
            assert_eq!(p["trial"]["resolved"][name], false, "comparison tool {name} leaked into the trial");
            assert_eq!(p["play"]["resolved"][name], false, "comparison tool {name} leaked into play");
        }
        let ride = profile(&["--play", "--world-defaults", "--no-trains", "--no-car-damage",
            "--no-dive-meter", "--cc0-res", "2048", "--no-palace-garden"].map(String::from)).unwrap();
        for name in ["rail-riders", "muni-lrv4", "crash-crumple", "dive-meter",
            "cc0-4k", "palace-lawn-layers", "palace-turf-cover"] {
            assert_eq!(ride["resolved"][name], false, "{name}");
        }
        assert_eq!(p["medium"]["quality"], "medium");
        assert_eq!(p["hyper"]["quality"], "hyper");
        let trial = ["--play", "--wire-gauge", "--wire-junctions", "--tree-walk-room",
            "--arbor-fit", "--fern-pinnae", "--ivy-albedo", "--verge-bark"].map(String::from);
        let on = profile(&trial).unwrap();
        for switch in &trial[1..] {
            let name = &switch[2..];
            assert_eq!(on["resolved"][name], true, "{name}");
            let mut args = trial.to_vec();
            args.push(format!("--no-{name}"));
            assert_eq!(profile(&args).unwrap()["resolved"][name], false, "{name}");
        }
        let explicit = ["--play", "--world-defaults", "--no-lamp-optics", "--no-far-walls",
            "--no-bridge-chamfers", "--no-foam-lace", "--no-reef-life", "--no-fish-life",
            "--no-water-bubbles", "--no-swim-waves", "--no-gutter-pan", "--no-standing-water"].map(String::from);
        let disabled = profile(&explicit).unwrap();
        for flag in &explicit[2..] {
            let name = &flag[5..];
            assert_eq!(disabled["resolved"][name], false, "{name}");
            let mut words = explicit.to_vec();
            words.push(format!("--{name}"));
            assert_eq!(profile(&words).unwrap()["resolved"][name], true, "{name}");
        }
        let daily = ["--play", "--npc-living", "--no-npc-voice", "--no-npc-llm-mind"].map(String::from);
        let life = profile(&daily).unwrap();
        assert_eq!(life["resolved"]["npc-voice"], false);
        assert_eq!(life["resolved"]["npc-llm-mind"], false);
        assert_eq!(life["resolved"]["npc-daily"], true);
        assert_eq!(life["resolved"]["npc-stories"], true);
        assert_eq!(life["resolved"]["npc-living"], false, "one member of the bundle was explicitly disabled");
        let full = profile(&["--play", "--npc-living", "--npc-raw-dialogue", "--portrait-dof"].map(String::from)).unwrap();
        for name in ["npc-living", "npc-stories", "npc-raw-dialogue", "npc-voice", "portrait-dof"] {
            assert_eq!(full["resolved"][name], true, "{name}");
        }
        let custom = profile(&["--play", "--drive-boat", "--ride-bicycle", "--no-bicycle", "--player-focus",
            "--play-prefetch-materials", "--clear-starter-parking", "--smooth-curb-step", "--cluster-geometry",
            "--camera-chroma", "--anamorphic-lens", "--walk-scoring", "--shade-fill", "--realtime-pt",
            "--ground-transport", "--ambient-volume", "1", "--dynamic-res", "--ssaa", "--taau"].map(String::from)).unwrap();
        for name in ["drive-boat", "player-focus", "play-prefetch-materials", "clear-starter-parking",
            "smooth-curb-step", "cluster-geometry", "camera-chroma", "anamorphic-lens",
            "walk-scoring", "shade-fill", "realtime-pt", "ground-transport", "dynamic-res", "taau"] {
            assert_eq!(custom["resolved"][name], true, "{name}");
        }
        for name in ["ride-bicycle", "ssaa", "virtual-geometry", "drive-golden-gate"] {
            assert_eq!(custom["resolved"][name], false, "{name}");
        }
        // The light field replaces the volume unless its level is set explicitly.
        let traced = profile(&["--play", "--ground-transport", "--light-field"].map(String::from)).unwrap();
        assert_eq!(traced["resolved"]["ground-transport"], false);
        let volume = profile(&["--play", "--no-light-field", "--ground-transport"].map(String::from)).unwrap();
        assert_eq!(volume["resolved"]["ground-transport"], true);
        assert_eq!(p["play"]["resolved"]["metahuman-crowd"], false);
        let probe = ["--play", "--evening-shops", "--bridge-flow", "--train-boarding",
            "--no-head-bob", "--no-tower-roofs"].map(String::from);
        let first = profile(&["--play".to_string()]).unwrap();
        let other = profile(&probe).unwrap();
        for name in ["evening-shops", "bridge-flow", "train-boarding"] {
            assert_eq!(other["resolved"][name], true, "{name}");
        }
        assert_eq!(other["resolved"]["head-bob"], false);
        assert_eq!(other["resolved"]["tower-roofs"], false);
        assert_eq!(first, profile(&["--play".to_string()]).unwrap(), "choices leaked between launches");
        let selected = profile(&["--play", "--advanced-pbr", "--no-pbr-coat", "--pbr-lighting",
            "--no-pbr-compression", "--play-hud", "--latch-taps", "--workshop-cockpit",
            "--street-relief", "--no-street-ground"].map(String::from)).unwrap();
        for key in ["pbr-lighting", "pbr-iridescence", "pbr-maps", "latch-taps", "play-hud",
                    "workshop-cockpit", "street-relief"] {
            assert_eq!(selected["resolved"][key], true, "{key}");
        }
        for key in ["pbr-coat", "advanced-pbr", "gltf-materials", "pbr-compression", "street-ground"] {
            assert_eq!(selected["resolved"][key], false, "{key}");
        }
        assert_eq!(first, profile(&["--play".to_string()]).unwrap(), "street or material options leaked across starts");

        let lit = profile(&["--play", "--car-lamps", "--car-wet", "--ambient-volume", "1", "--probe-grid", "2"].map(String::from)).unwrap();
        let dark = profile(&["--play", "--no-car-lamps", "--no-car-wet", "--ambient-volume", "0", "--probe-grid", "0"].map(String::from)).unwrap();
        for key in ["car-lamps", "car-wet", "ambient-volume", "probe-grid"] {
            assert_eq!(lit["resolved"][key], true, "{key}");
            assert_eq!(dark["resolved"][key], false, "{key}");
        }

        let interior = ["--play", "--interior-light", "--no-room-sun-patch", "--no-blur-even",
            "--impact-sparks", "--tyre-smoke", "--no-tyre-smoke"].map(String::from);
        let selected = profile(&interior).unwrap();
        for (key, value) in [("room-sun-patch", false), ("room-air", true), ("blur-even", false),
            ("impact-sparks", true), ("tyre-smoke", false)] {
            assert_eq!(selected["resolved"][key], value, "{key}");
        }
    }
}
