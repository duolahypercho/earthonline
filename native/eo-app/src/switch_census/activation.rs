//! Launch choices and observations. The offline census calls the same mode
//! parsers as startup. Only the running engine can report an observed effect.
use crate::{Args, flags, game_lane, last_switch_in, measured, switches};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;

mod runtime;
pub(crate) use runtime::{attach, record};

pub(crate) type Values = BTreeMap<String, bool>;

fn process_options() -> Vec<(&'static str, bool)> {
    let (sheds, roofs) = eo_kit::sheds_roofs::enabled();
    let mut values = vec![
        ("victorian-detail", eo_kit::archetypes::victorian_ornament::enabled()),
        ("victorian-fronts", eo_kit::archetypes::victorian_row::fronts()),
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
        ("train-boarding", eo_player::train_cab::on()),
        ("wire-gauge", eo_props::overhead::wire_gauge()),
        ("wire-junctions", eo_props::overhead::wire_junctions()),
    ];
    values.extend(crate::agents::street_options());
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
    if let Some(globals) = &args.play_globals {
        globals.launch_options(&mut result);
    }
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
    for row in game_lane::SWITCHES {
        if let Some(value) = args.game.get(row.name) {
            result.insert(row.name.to_owned(), value);
        }
    }
    for row in eo_data::drive_next::SWITCHES {
        let on = crate::drive_switches::resolve(raw, row.name);
        result.insert(row.name.to_owned(), on);
    }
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
    use eo_render::{restir_di::penumbra, sun_rule};
    result.extend(process_options().into_iter().map(|(name, value)| (name.to_owned(), value)));
    for [on, off] in [
        ["--far-city", "--no-far-city"], ["--city-clusters", "--no-city-clusters"],
        ["--cluster-models", "--no-cluster-models"],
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
        ["--hair-break", "--no-hair-break"], ["--people-city-light", "--no-people-city-light"],
        ["--tower-heights", "--no-tower-heights"], ["--platform-riders", "--no-platform-riders"],
        sun_rule::FOOTPRINT_SWITCHES, sun_rule::ONE_ANSWER_SWITCHES, sun_rule::CLIPMAP_SWITCHES,
        eo_agents::alive::SWITCHES, eo_agents::people_variety::SWITCHES,
        eo_agents::unique::SWITCHES, eo_agents::props::UMBRELLA_HOLD_SWITCHES,
        eo_render::lawn_blades::depth_first::SWITCHES,
    ].into_iter().chain(eo_render::long_reflections::SWITCHES.as_chunks::<2>().0.iter().copied())
        .chain(eo_render::ray_guards::SWITCHES.as_chunks::<2>().0.iter().copied())
        .chain(eo_render::far_cars::SWITCHES.as_chunks::<2>().0.iter().copied())
    {
        result.insert(on[2..].to_owned(), eo_render::facade::last_switch(raw, on, off));
    }
    // This must follow the component switches. The interior bundle supplies
    // defaults for its members, and each explicit opt-out takes precedence.
    for &(_, name, _) in eo_render::room_base::MEMBERS {
        let selected = eo_render::room_base::part(raw, &format!("--{name}"), &format!("--no-{name}"));
        result.insert(name.to_owned(), selected);
    }
    let plants = eo_landmarks::vegetation::PlantDetail::from_args(raw);
    let pbr = eo_render::pbr_pipeline::mask_from_args(raw);
    for (on, _, bit) in eo_render::pbr_pipeline::SWITCH_BITS {
        result.insert(on[2..].to_owned(), pbr & bit != 0);
    }
    for (i, name) in eo_render::ocean_life::ENV_SWITCHES.iter().enumerate() {
        result.insert((*name).to_owned(), args.look.habitat_env & (1 << i) != 0);
    }
    use eo_render::water;
    let wind = args.look.water_features & water::FEAT_WIND != 0;
    let lean = args.look.water_parts_off & eo_water::switches::LEAN == 0;
    let facade = args.play_globals.as_ref().is_some_and(|g| g.facade_defaults());
    let (layers, turf) = eo_render::landmarks::lawn_options(raw);
    let trains = result.get("subway").copied().unwrap_or(false) && last_switch_in(raw, "trains") != Some(false);
    let material_res = crate::cc0_resolution(raw).ok().flatten().unwrap_or(eo_assets::cc0::MATERIAL_RES);
    for (name, on) in [
        ("trains", trains),
        ("muni-lrv4", trains && last_switch_in(raw, "muni-lrv4") == Some(true)),
        ("rail-riders", trains && last_switch_in(raw, "rail-riders") != Some(false)),
        ("window-depth", last_switch_in(raw, "window-depth").unwrap_or(facade)),
        ("pane-leaf-depth", eo_render::pane_mirror::depth_asked(raw)),
        ("cc0-4k", material_res == eo_assets::cc0::MATERIAL_RES_4K),
        ("roof-bitumen", eo_render::cc0::set_a_from_args(raw) & eo_render::cc0::SET_A_ROOF_BITUMEN != 0),
        ("palm-leaf-light", eo_look::light_truth::LightTruth::from_args(raw).palm_leaf_light),
        ("sward-light", eo_render::lawn_blades::sward::light::asked(raw)),
        ("palace-cinematic", eo_landmarks::palace::cinematic_args(raw.iter().cloned())),
        ("palace-garden", eo_landmarks::palace::garden_args(raw)),
        ("palace-lawn-layers", layers), ("palace-turf-cover", turf),
        ("aerial-ocean", args.look.water_features & water::FEAT_AERIAL_OCEAN != 0),
        ("water-gi", args.look.water_features & water::FEAT_WATER_GI != 0),
        ("water-ppr", args.look.water_features & water::FEAT_PPR != 0),
        ("water-bubbles", args.look.water_features & water::FEAT_BUBBLES != 0),
        ("water-wind-texture", wind), ("water-lean", lean), ("water-detail", wind && lean),
        ("underwater-habitats", args.underwater_habitats),
        ("canopy-shade", args.look.canopy_light),
        ("hill-relief", args.look.nature & eo_render::look::NATURE_HILL_RELIEF != 0),
        ("gutter-pan", last_switch_in(raw, "gutter-pan") == Some(true)),
        ("vehicle-entry", args.vehicle_entry), ("vehicle-occupants", args.vehicle_occupants),
        ("people-motions", args.people_motions), ("water-life", args.water_life),
        ("npc-daily", args.npc.daily), ("npc-behavior", args.npc.behavior),
        ("npc-live-motion", args.npc.live_motion), ("npc-llm-mind", args.npc.llm_mind),
        ("npc-voice", args.npc.voice), ("npc-realism", args.npc.realism),
        ("people-portrait", args.npc.people_portrait), ("resident-variants", args.npc.resident_variants),
        ("human-proportions", args.npc.human_proportions), ("portrait-sculpt", args.npc.portrait_sculpt),
        ("portrait-tint", args.npc.portrait_tint),
        ("portrait-hair", args.npc.portrait_hair.unwrap_or(args.npc.portrait_hair_all == Some(true))),
        ("portrait-hair-all", args.npc.portrait_hair_all == Some(true) && args.npc.portrait_hair != Some(false)),
        ("metahumans", args.metahuman_actor.is_some() || args.metahuman_crowd.is_some()),
        ("metahuman-crowd", args.metahuman_crowd.is_some()), ("metahuman-actor", args.metahuman_actor.is_some()),
        ("metahuman-fit", args.metahuman_fit.is_some()),
        ("agents", args.agents), ("structures", args.structures.is_some()),
        ("arbor", args.props2.arbor), ("arbor2", args.props2.arbor2),
        ("overhead", args.props2.overhead), ("wires", args.props2.wires),
        ("wire-gauge", args.props2.wires && eo_props::overhead::wire_gauge()),
        ("wire-junctions", args.props2.wires && eo_props::overhead::wire_junctions()),
        ("arbor-fit", args.props2.arbor && args.props2.arbor2 && args.props2.arbor_fit),
        ("fern-pinnae", plants.fern_pinnae),
        ("ivy-albedo", plants.ivy_albedo),
        ("verge-bark", plants.verge_bark),
        ("world-defaults", last_switch_in(raw, "world-defaults") == Some(true)),
        ("interior-light", eo_render::room_base::requested(raw)),
        ("mirrored-windows", eo_render::mirrored_windows::asked(raw)),
        ("stable-light-list", eo_render::light_list::selected(raw.iter())),
    ] {
        result.insert(name.to_owned(), on);
    }
    result
}

fn profile(start: &[String]) -> Result<Value> {
    for &(name, on) in cold_options() {
        let flag = if on { format!("--{name}") } else { format!("--no-{name}") };
        match name {
            "wire-gauge" => eo_props::overhead::set_wire_gauge(on),
            "wire-junctions" => eo_props::overhead::set_wire_junctions(on),
            _ => anyhow::ensure!(crate::kit_look_switch(&flag) || crate::agents::life_switch(&flag)
                || eo_player::train_cab::accepts(&flag), "no reset for {name}"),
        }
    }
    let mut raw = measured::launch_line(start, || false).unwrap_or_else(|| start.to_vec());
    let (args, play) = match start.first().map(String::as_str) {
        Some("--play") => crate::play::census_start(&mut raw),
        Some("--ui") => crate::ui::census_start(&raw).map(|a| (a, Values::new())),
        Some("--connect") => crate::net::census_start(&raw).map(|a| (a, Values::new())),
        _ => crate::parse_args_from(&raw).map(|a| (a, Values::new())),
    }.with_context(|| format!("resolve fresh profile {start:?}"))?;
    let mut resolved = values(&args, &raw);
    resolved.extend(play);
    let added = &raw[..raw.len() - start.len()];
    Ok(json!({"arguments": start, "quality": args.quality.name(), "inserted": added, "resolved": resolved}))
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
    needs.insert("arbor-fit", &["arbor", "arbor2"]);
    needs.insert("wire-gauge", &["wires"]);
    needs.insert("wire-junctions", &["wires"]);
    needs.insert("trains", &["subway"]);
    needs.insert("rail-riders", &["trains"]);
    needs.insert("muni-lrv4", &["trains"]);
    needs.insert("sward-light", &["turf-sward"]);
    needs.insert("mirrored-windows", &["real-windows", "window-joinery", "window-habits", "source-lighting", "hybrid-rooms", "window-glass"]);
    needs.insert("cloud-lab", &["clouds", "volumetric-clouds", "cloud-sculpt"]);
    for &(_, name, parts) in eo_render::room_base::MEMBERS {
        needs.insert(name, parts);
    }
    needs.insert("resident-variants", &["human-proportions", "people-portrait", "metahuman-crowd"]);
    needs.insert("hair-break", &["people-variety"]);
    Ok(json!({"profiles": profiles, "prerequisites": needs, "aliases": {"car-door-animation": "vehicle-entry"}}))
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
    fn fresh_profiles_separate_mode_requests_from_resolved_controls() {
        crate::switch_census::isolated_test("switch_census::activation::tests::fresh_profiles_separate_mode_requests_from_resolved_controls", verify_profiles);
    }

    fn verify_profiles() {
        let _lock = crate::house_furnishings::house_plan_guard();
        let launch = profiles().unwrap();
        let p = &launch["profiles"];
        for &(name, _) in measured::rows().filter(|(name, _)| measured::trial(name)) {
            assert_eq!(p["trial"]["resolved"][name], true, "{name} did not reach the world trial");
        }
        assert_eq!(p["bare"]["quality"], "medium");
        for mode in ["play", "connected", "capture", "shared"] {
            assert_eq!(p[mode]["resolved"]["car-hud"], true, "{mode}");
        }
        for mode in ["play", "low", "medium", "high", "hyper", "trial"] {
            assert_eq!(p[mode]["resolved"]["npc-voice"], false, "{mode}");
            assert_eq!(p[mode]["resolved"]["npc-llm-mind"], false, "{mode}");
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
        let interior = ["--play", "--interior-light", "--no-room-sun-patch", "--no-blur-even",
            "--impact-sparks", "--tyre-smoke", "--no-tyre-smoke"].map(String::from);
        let selected = profile(&interior).unwrap();
        for (key, value) in [("room-sun-patch", false), ("room-air", true), ("blur-even", false),
            ("impact-sparks", true), ("tyre-smoke", false)] {
            assert_eq!(selected["resolved"][key], value, "{key}");
        }
    }
}
