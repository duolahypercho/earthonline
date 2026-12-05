//! The night, rain and fog bench paths and sky metadata summary.

use super::Segment;
use crate::Args;
use eo_render::Renderer;
use eo_render::sky::{SkyOptions, WeatherMode};
use eo_sky::Kind;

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

/// Put a sky path's hour and weather in force; returns what to restore.
pub fn enter(r: &Renderer, args: &Args, name: &str) -> Option<(f64, SkyOptions)> {
    let (h, w) = look_of(name)?;
    let saved = (r.look.time_of_day(), r.look.sky.options());
    r.look.set_time_of_day(h);
    // With `--no-sky` (the A/B baseline) only the hour moves: the renderer
    // before this slice had no weather.
    if args.look.sky != SkyOptions::off() {
        r.look.set_sky_options(SkyOptions { weather: w, ..args.look.sky });
    }
    Some(saved)
}

pub fn leave(r: &Renderer, saved: Option<(f64, SkyOptions)>) {
    if let Some((h, o)) = saved {
        r.look.set_time_of_day(h);
        r.look.set_sky_options(o);
    }
}

pub fn describe(r: &Renderer) -> serde_json::Value {
    let w = r.look.sky.weather();
    let t = r.look.sky_terms();
    serde_json::json!({
        "options": format!("{:?}", r.look.sky.options()),
        "weather": { "kind": w.kind.name(), "severity": w.severity, "rain_mm_h": w.rain_mm_h, "wetness": w.wetness, "puddle_fill": w.puddle_fill },
        "exposure_target": t.map(|t| t.exposure_target),
        // the exposure the last frame was drawn with (the target, metered and adapted)
        "drawn_exposure": r.look.sky.drawn_exposure(),
        "lamps": r.look.sky.lamp_count(),
        "waterside_cells": r.look.sky.waterside_count(),
        "sky_bytes": r.look.sky.bytes + r.look.sky.target_bytes(),
    })
}
