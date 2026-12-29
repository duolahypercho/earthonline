//! Launch choices and observations. The offline census calls the same mode
//! parsers as startup. Only the running engine can report an observed effect.
use crate::{Args, flags, game_lane, last_switch_in, measured, switches};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;

mod runtime;
pub(crate) use runtime::{attach, record};

type Values = BTreeMap<String, bool>;

pub(crate) fn values(args: &Args, raw: &[String]) -> Values {
    let mut result = flags::launch_options(&args.look);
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
        .chain(eo_render::far_wear::launch_options(raw))
        .chain(eo_render::surface_wear::launch_options(raw))
        .chain(eo_render::bay_water::launch_options(raw))
        .chain(eo_render::transport::launch_options(raw))
        .map(|(name, on)| (name.to_owned(), on)));
    let plants = eo_landmarks::vegetation::PlantDetail::from_args(raw);
    for (name, on) in [
        ("vehicle-entry", args.vehicle_entry), ("vehicle-occupants", args.vehicle_occupants),
        ("people-motions", args.people_motions), ("water-life", args.water_life),
        ("npc-daily", args.npc.daily), ("npc-behavior", args.npc.behavior),
        ("npc-live-motion", args.npc.live_motion), ("npc-llm-mind", args.npc.llm_mind),
        ("npc-voice", args.npc.voice), ("npc-realism", args.npc.realism),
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
    ] {
        result.insert(name.to_owned(), on);
    }
    result
}

fn profile(start: &[String]) -> Result<Value> {
    // Both wire settings are process-wide. The preceding census has already
    // tried both forms. Restore the cold launch state before each profile.
    eo_props::overhead::set_wire_gauge(false);
    eo_props::overhead::set_wire_junctions(false);
    let mut raw = measured::launch_line(start, || false).unwrap_or_else(|| start.to_vec());
    let args = match start.first().map(String::as_str) {
        Some("--play") => crate::play::census_start(&mut raw),
        Some("--ui") => crate::ui::census_start(&raw),
        Some("--connect") => crate::net::census_start(&raw),
        _ => crate::parse_args_from(&raw),
    }.with_context(|| format!("resolve fresh profile {start:?}"))?;
    let resolved = values(&args, &raw);
    let added = &raw[..raw.len() - start.len()];
    Ok(json!({"arguments": start, "quality": args.quality.name(), "inserted": added, "resolved": resolved}))
}

pub(super) fn profiles() -> Result<Value> {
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
    needs.insert("mirrored-windows", &["real-windows", "window-joinery", "window-habits", "source-lighting", "hybrid-rooms", "window-glass"]);
    needs.insert("cloud-lab", &["clouds", "volumetric-clouds", "cloud-sculpt"]);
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
        let _lock = crate::house_furnishings::house_plan_guard();
        let launch = profiles().unwrap();
        let p = &launch["profiles"];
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
            "--no-bridge-chamfers", "--no-foam-lace"].map(String::from);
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
    }
}
