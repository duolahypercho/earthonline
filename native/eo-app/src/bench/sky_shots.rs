//! The night, rain and fog bench paths and sky metadata summary.

use super::Segment;
use crate::Args;
use eo_render::Renderer;
use eo_render::sky::{SkyOptions, WeatherMode};
use eo_sky::Kind;
use eo_sky::clouds::{self, SkyState};

/// The same cameras as four standard paths, under the night, rain and fog
/// (and the water slice's promenade at night).
pub fn extra_segments(all: Vec<Segment>) -> Vec<Segment> {
    all.into_iter()
        .filter_map(|mut s| {
            s.name = match s.name {
                "kit_street" => "night_kit_street",
                "street_walk" => "rain_street_walk",
                "elevated_sweep" => "fog_elevated_sweep",
                "waterfront" => "night_waterfront",
                _ => return None,
            };
            s.description = format!("(sky) {} -- {}", look_of(s.name).map(|(h, w)| format!("{h} h, {w:?}")).unwrap_or_default(), s.description);
            Some(s)
        })
        .collect()
}

fn look_of(name: &str) -> Option<(f64, WeatherMode)> {
    Some(match name {
        "night_kit_street" => (21.0, WeatherMode::Preset(Kind::Clear)),
        "rain_street_walk" => (12.0, WeatherMode::Preset(Kind::Rain)),
        "fog_elevated_sweep" => (17.0, WeatherMode::Preset(Kind::Fog)),
        "night_waterfront" => (21.0, WeatherMode::Preset(Kind::Clear)),
        _ => return None,
    })
}

// The live calendar can pick a cloudless day. Allow both sides of a timing
// job to request the same fair sky without changing named weather paths.
fn path_look(name: &str, fair: bool) -> Option<(f64, WeatherMode, Option<SkyState>)> {
    if let Some((h, w)) = look_of(name) {
        return Some((h, w, None));
    }
    fair.then_some((13.0, WeatherMode::Preset(Kind::Clear), Some(SkyState::FairCumulus)))
}

/// Put a sky path's hour and weather in force; returns what to restore.
pub fn enter(r: &Renderer, args: &Args, name: &str) -> Option<(f64, SkyOptions, Option<SkyState>)> {
    let fair = eo_render::lab::toggle_bool("bench_fair_cumulus", false);
    let (h, w, sky) = path_look(name, fair)?;
    let saved = (r.look.time_of_day(), r.look.sky.options(), clouds::held_sky_state());
    r.look.set_time_of_day(h);
    // With `--no-sky` (the A/B baseline) only the hour moves: the renderer
    // before this slice had no weather.
    if args.look.sky != SkyOptions::off() {
        if sky.is_some() {
            clouds::set_sky_state(sky);
        }
        r.look.set_sky_options(SkyOptions { weather: w, ..args.look.sky });
    }
    Some(saved)
}

pub fn leave(r: &Renderer, saved: Option<(f64, SkyOptions, Option<SkyState>)>) {
    if let Some((h, o, sky)) = saved {
        clouds::set_sky_state(sky);
        r.look.set_time_of_day(h);
        r.look.set_sky_options(o);
    }
}

#[test]
fn cloud_lab_benchmark_sky_is_explicit_and_respects_weather_paths() {
    assert_eq!(path_look("kit_street", false), None);
    assert_eq!(path_look("kit_street", true), Some((13.0, WeatherMode::Preset(Kind::Clear), Some(SkyState::FairCumulus))));
    assert_eq!(path_look("rain_street_walk", true), Some((12.0, WeatherMode::Preset(Kind::Rain), None)));
}

pub fn describe(r: &Renderer) -> serde_json::Value {
    let w = r.look.sky.weather();
    let t = r.look.sky_terms();
    serde_json::json!({
        "options": format!("{:?}", r.look.sky.options().with_lab_overrides()),
        "weather": { "kind": w.kind.name(), "severity": w.severity, "rain_mm_h": w.rain_mm_h, "wetness": w.wetness, "puddle_fill": w.puddle_fill },
        "exposure_target": t.map(|t| t.exposure_target),
        // the exposure the last frame was drawn with (the target, metered and adapted)
        "drawn_exposure": r.look.sky.drawn_exposure(),
        "lamps": r.look.sky.lamp_count(),
        "waterside_cells": r.look.sky.waterside_count(),
        "sky_bytes": r.look.sky.bytes + r.look.sky.target_bytes(),
    })
}
