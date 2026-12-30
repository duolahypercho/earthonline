//! Player settings, mirroring the JS settings objects field for field and
//! persisted to one JSON file under the user's config directory.
//!
//! The file holds each JS `localStorage` entry under its JS key, with the
//! same JSON the browser stores:
//!
//! ```json
//! {
//!   "earth-online.performance.v1": { "resolutionScale": 1, "shadows": "on", ..., "crowd": "medium", ..., "lighting": "medium" },
//!   "earth-online:input-settings:v1": { "lookX": 1, "lookY": 1, "aimMultiplier": 0.55, "invertY": false },
//!   "earthonline.audio.volume.v1": 0.6,
//!   "earthonline.audio.mix.v1": { "sfx": 1, "music": 1, "dialogue": 1 },
//!   "earth-online.world.v1": { "structures": "off" }
//! }
//! ```
//!
//! Sources: `src/render/performance-settings.js` (graphics: presets,
//! options, labels, `DEFAULT_PEOPLE_LEVEL = 'medium'`, normalisation),
//! `src/input/action-map.js` (look sensitivity), `src/audio/volume-settings.js`
//! (master volume and mix; the master and the sound-effects mix drive
//! eo-audio, the radio and dialogue levels are kept and persisted with nothing
//! to play yet). The defaults, ranges, labels and presets were copied from
//! those modules.
//!
//! Native additions, with no JS counterpart: the "Lighting and detail" row
//! (`lighting`: the `--quality` tiers of eo-app, `LIGHTING_LEVELS`) and its
//! "Hyper real" preset, and the world record (`earth-online.world.v1`: the
//! "Grade-separated roads" row, `--structures` / `--tunnels`), which no preset
//! touches. eo-app's `--ui` window applies them (eo-app `ui.rs`); the menus
//! here only keep them.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const PERFORMANCE_STORAGE_KEY: &str = "earth-online.performance.v1";
pub const INPUT_SETTINGS_STORAGE_KEY: &str = "earth-online:input-settings:v1";
pub const AUDIO_VOLUME_STORAGE_KEY: &str = "earthonline.audio.volume.v1";
pub const AUDIO_MIX_STORAGE_KEY: &str = "earthonline.audio.mix.v1";
/// The world record (native only): what the city is built with, not how it is drawn.
pub const WORLD_STORAGE_KEY: &str = "earth-online.world.v1";
/// The feature-group, preset, time-of-day and weather record (native only).
pub const FEATURES_STORAGE_KEY: &str = "earth-online.features.v1";
/// Player display, audio mix, controls and HUD preferences (native only).
pub const PLAYER_STORAGE_KEY: &str = "earth-online.player.v1";

pub const GRAPHICS_LEVELS: &[&str] = &["high", "medium", "low"];
pub const POST_EFFECT_LEVELS: &[&str] = &["high", "medium", "low", "off"];
pub const TOGGLE_LEVELS: &[&str] = &["on", "off"];
pub const ANTIALIAS_LEVELS: &[&str] = &["metalfx", "tsr", "taa", "cmaa2", "off"];
/// Anti-aliasing options shown on platforms / GPUs without native Apple MetalFX support.
pub const ANTIALIAS_LEVELS_NO_METALFX: &[&str] = &["tsr", "taa", "cmaa2", "off"];
pub const DYNAMIC_RES_LEVELS: &[&str] = &["off", "60", "90", "100", "120"];
pub const INTERNAL_RESOLUTION_LEVELS: &[&str] = &["native", "1440p", "1080p"];
/// The "Lighting and detail" row: eo-app's `--quality` tiers by their own
/// names, in the order the row steps through them.
pub const LIGHTING_LEVELS: &[&str] = &["low", "medium", "high", "hyper"];
/// `DEFAULT_PEOPLE_LEVEL`: the People row a fresh install starts with.
pub const DEFAULT_PEOPLE_LEVEL: &str = "medium";
/// The tier a fresh install starts with, and a record written before the row
/// existed that matches no preset: `medium`, the game's default frame (the
/// one every record drew before), inside the 10 ms frame budget.
pub const DEFAULT_LIGHTING_LEVEL: &str = "medium";
/// The "Grade-separated roads" row: off, `--structures`, `--structures --tunnels`.
pub const STRUCTURES_LEVELS: &[&str] = &["off", "on", "tunnels"];

/// `GRAPHICS_OPTIONS` with `GRAPHICS_OPTION_LABELS`, in the JS order, after
/// the native "Lighting and detail" row.
pub const GRAPHICS_OPTIONS: &[(&str, &str, &[&str])] = &[
    ("lighting", "Lighting and detail", LIGHTING_LEVELS),
    ("shadows", "Sun shadows", TOGGLE_LEVELS),
    ("reflections", "Screen-space reflections", TOGGLE_LEVELS),
    ("postEffects", "Post effects", POST_EFFECT_LEVELS),
    ("crowd", "People", GRAPHICS_LEVELS),
    ("vehicles", "Nearby cars", GRAPHICS_LEVELS),
    ("drawDistance", "View distance", GRAPHICS_LEVELS),
    ("antialiasing", "Anti-aliasing", ANTIALIAS_LEVELS),
    ("internalResolution", "Resolution cap", INTERNAL_RESOLUTION_LEVELS),
    ("dynamicRes", "Dynamic resolution", DYNAMIC_RES_LEVELS),
];

/// The world rows (native only): key, label, values. Not graphics: no preset
/// sets them and a preset's name does not depend on them.
pub const WORLD_OPTIONS: &[(&str, &str, &[&str])] = &[("structures", "Grade-separated roads", STRUCTURES_LEVELS)];

/// The note under a row, where the row needs one: what it changes and what
/// waits for a restart (eo-app `ui.rs` `live_look` keeps those at their start).
pub fn option_note(key: &str) -> Option<&'static str> {
    Some(match key {
        "lighting" => {
            "The game's quality tiers. Shadows, the sky and the camera finish change at once. City detail, weathering, street life, shop windows and any lighting beyond what was on at start take effect after restart."
        }
        "structures" => "Freeways, ramps, road bridges and, with tunnels, their bores: drawn and drivable. This changes the roads, not the graphics, so no preset sets it. Takes effect after restart.",
        _ => return None,
    })
}

/// One graphics preset (`GRAPHICS_PRESETS`).
pub struct Preset {
    pub key: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub fields: PerformanceSettings,
}

fn default_dynamic_res() -> String {
    "off".into()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PerformanceSettings {
    pub resolution_scale: f64,
    pub shadows: String,
    pub reflections: String,
    pub post_effects: String,
    pub crowd: String,
    pub vehicles: String,
    pub draw_distance: String,
    pub antialiasing: String,
    pub internal_resolution: String,
    #[serde(default = "default_dynamic_res")]
    pub dynamic_res: String,
    pub show_fps: bool,
    /// "Lighting and detail": the `--quality` tier (`LIGHTING_LEVELS`).
    pub lighting: String,
}

fn preset_fields(scale: f64, lighting: &str, v: [&str; 8]) -> PerformanceSettings {
    PerformanceSettings {
        resolution_scale: scale,
        shadows: v[0].into(),
        reflections: v[1].into(),
        post_effects: v[2].into(),
        crowd: v[3].into(),
        vehicles: v[4].into(),
        draw_distance: v[5].into(),
        antialiasing: v[6].into(),
        internal_resolution: v[7].into(),
        dynamic_res: "off".into(),
        show_fps: false,
        lighting: lighting.into(),
    }
}

/// The presets, most detailed first: the native "Hyper real", then the JS
/// High, Medium and Low (their rows as in the JS, each with the tier of its name).
pub fn presets() -> [Preset; 4] {
    [
        Preset {
            key: "hyper",
            label: "Hyper real",
            description: "High with the most detailed lighting and city: far shadows to the horizon, 48 shadowed lamps, finer ambient light, reflections and lit fog, more weathering and street life. For the fastest machines.",
            fields: preset_fields(1.0, "hyper", ["on", "on", "high", "high", "high", "high", "tsr", "native"]),
        },
        Preset {
            key: "high",
            label: "High",
            description: "Full city detail: sun shadows, unique nearby cars, a busy near-field street of people, long view.",
            fields: preset_fields(1.0, "high", ["on", "on", "high", "high", "high", "high", "tsr", "native"]),
        },
        Preset {
            key: "medium",
            label: "Medium",
            description: "Fewer unique cars and people, shorter view. Shadows stay on.",
            fields: preset_fields(0.85, "medium", ["on", "on", "medium", "medium", "medium", "medium", "tsr", "1440p"]),
        },
        Preset {
            key: "low",
            label: "Low",
            description: "Playable on weaker machines: no sun shadows, fewer cars and people, short view.",
            fields: preset_fields(0.65, "low", ["off", "off", "low", "low", "low", "low", "tsr", "1080p"]),
        },
    ]
}

/// The High preset's rows: what a stored record's missing or unreadable rows
/// take (`normalizePerformanceSettings`).
fn high_fields() -> PerformanceSettings {
    presets().into_iter().find(|p| p.key == "high").map(|p| p.fields).expect("the High preset")
}

pub const CUSTOM_DESCRIPTION: &str = "Custom mix. Presets fill every row; changing one row leaves the others as you set them.";

impl Default for PerformanceSettings {
    /// `DEFAULT_PERFORMANCE_SETTINGS`: High with People at `medium`,
    /// Anti-aliasing at `taa`, Dynamic resolution `off`, and (native)
    /// Lighting and detail at `DEFAULT_LIGHTING_LEVEL`.
    fn default() -> Self {
        let mut s = high_fields();
        s.crowd = DEFAULT_PEOPLE_LEVEL.into();
        s.antialiasing = "taa".into();
        s.dynamic_res = "off".into();
        s.show_fps = false;
        s.lighting = DEFAULT_LIGHTING_LEVEL.into();
        s
    }
}

impl PerformanceSettings {
    pub fn get(&self, key: &str) -> &str {
        match key {
            "lighting" => &self.lighting,
            "shadows" => &self.shadows,
            "reflections" => &self.reflections,
            "postEffects" => &self.post_effects,
            "crowd" => &self.crowd,
            "vehicles" => &self.vehicles,
            "drawDistance" => &self.draw_distance,
            "antialiasing" => &self.antialiasing,
            "internalResolution" => &self.internal_resolution,
            "dynamicRes" => &self.dynamic_res,
            _ => "",
        }
    }
    fn slot(&mut self, key: &str) -> Option<&mut String> {
        Some(match key {
            "lighting" => &mut self.lighting,
            "shadows" => &mut self.shadows,
            "reflections" => &mut self.reflections,
            "postEffects" => &mut self.post_effects,
            "crowd" => &mut self.crowd,
            "vehicles" => &mut self.vehicles,
            "drawDistance" => &mut self.draw_distance,
            "antialiasing" => &mut self.antialiasing,
            "internalResolution" => &mut self.internal_resolution,
            "dynamicRes" => &mut self.dynamic_res,
            _ => return None,
        })
    }
    /// `performancePresetName`: the preset every gameplay field matches, or "custom".
    pub fn preset_name(&self) -> &'static str {
        for p in presets() {
            let f = &p.fields;
            if f.resolution_scale == self.resolution_scale && GRAPHICS_OPTIONS.iter().all(|(k, _, _)| f.get(k) == self.get(k)) {
                return p.key;
            }
        }
        "custom"
    }
    /// `graphicsPresetFields` applied (keeps `showFps`).
    pub fn apply_preset(&mut self, key: &str) {
        if let Some(p) = presets().into_iter().find(|p| p.key == key) {
            let fps = self.show_fps;
            *self = p.fields;
            self.show_fps = fps;
        }
    }
    /// `cycleGraphicsOption`: the next value of one row.
    pub fn cycle(&mut self, key: &str) {
        let Some((_, _, list)) = GRAPHICS_OPTIONS.iter().find(|(k, _, _)| *k == key) else { return };
        let Some(slot) = self.slot(key) else { return };
        let i = list.iter().position(|v| v == slot).unwrap_or(0);
        *slot = list[(i + 1) % list.len()].to_string();
    }
    /// The Lighting and detail tier a record that has none (written before the
    /// row existed) or an unreadable one takes: the tier of the JS preset
    /// (High, Medium, Low) its other rows match, so a preset stays that preset;
    /// any other record `DEFAULT_LIGHTING_LEVEL`, the frame it drew before.
    pub fn implied_lighting(&self) -> &'static str {
        let legacy_aa = matches!(self.antialiasing.as_str(), "smaa" | "fxaa");
        for p in presets().into_iter().filter(|p| p.key != "hyper") {
            let f = &p.fields;
            let same = f.resolution_scale == self.resolution_scale
                && GRAPHICS_OPTIONS
                    .iter()
                    .filter(|(k, _, _)| *k != "lighting")
                    .all(|(k, _, _)| (legacy_aa && *k == "antialiasing") || f.get(k) == self.get(k));
            if same {
                if let Some(l) = LIGHTING_LEVELS.iter().find(|l| **l == f.lighting) {
                    return l;
                }
            }
        }
        DEFAULT_LIGHTING_LEVEL
    }
    /// `normalizePerformanceSettings` for a saved record (fields only); an
    /// unknown Lighting and detail tier takes `implied_lighting`, and legacy
    /// `"smaa"` / `"fxaa"` anti-aliasing values migrate cleanly to `"tsr"` / `"taa"`.
    pub fn normalize(mut self) -> Self {
        let base = high_fields();
        let pick = |v: &mut String, allowed: &[&str], fallback: &str| {
            if !allowed.contains(&v.as_str()) {
                *v = fallback.to_string();
            }
        };
        pick(&mut self.shadows, TOGGLE_LEVELS, &base.shadows);
        pick(&mut self.reflections, TOGGLE_LEVELS, &base.reflections);
        pick(&mut self.post_effects, POST_EFFECT_LEVELS, &base.post_effects);
        pick(&mut self.crowd, GRAPHICS_LEVELS, &base.crowd);
        pick(&mut self.vehicles, GRAPHICS_LEVELS, &base.vehicles);
        pick(&mut self.draw_distance, GRAPHICS_LEVELS, &base.draw_distance);
        pick(&mut self.internal_resolution, INTERNAL_RESOLUTION_LEVELS, &base.internal_resolution);
        pick(&mut self.dynamic_res, DYNAMIC_RES_LEVELS, "off");
        self.resolution_scale = if self.resolution_scale.is_finite() {
            (self.resolution_scale.clamp(0.5, 2.0) * 100.0).round() / 100.0
        } else {
            base.resolution_scale
        };
        if !LIGHTING_LEVELS.contains(&self.lighting.as_str()) {
            self.lighting = self.implied_lighting().into();
        }
        let tier_default_aa = "tsr";
        self.antialiasing = match self.antialiasing.as_str() {
            "metalfx" | "tsr" | "taa" | "cmaa2" | "off" => self.antialiasing,
            "smaa" => tier_default_aa.into(),
            "fxaa" => "taa".into(),
            _ => tier_default_aa.into(),
        };
        self
    }
}

/// The world record (`WORLD_STORAGE_KEY`): what eo-app's `--ui` builds the
/// city with at start. No preset touches it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorldSettings {
    /// "Grade-separated roads" (`STRUCTURES_LEVELS`): "off", "on"
    /// (`--structures`) or "tunnels" (`--structures --tunnels`).
    pub structures: String,
}

impl Default for WorldSettings {
    fn default() -> Self {
        Self { structures: "off".into() }
    }
}

impl WorldSettings {
    pub fn get(&self, key: &str) -> &str {
        match key {
            "structures" => &self.structures,
            _ => "",
        }
    }
    /// The next value of one world row.
    pub fn cycle(&mut self, key: &str) {
        let Some((_, _, list)) = WORLD_OPTIONS.iter().find(|(k, _, _)| *k == key) else { return };
        let slot = match key {
            "structures" => &mut self.structures,
            _ => return,
        };
        let i = list.iter().position(|v| v == slot).unwrap_or(0);
        *slot = list[(i + 1) % list.len()].to_string();
    }
    /// An unknown value is the default's (off).
    pub fn normalize(mut self) -> Self {
        if !STRUCTURES_LEVELS.contains(&self.structures.as_str()) {
            self.structures = Self::default().structures;
        }
        self
    }
}

/// `optionLabel` in src/ui/performance-settings.js.
pub fn option_label(value: &str) -> &str {
    match value {
        "on" => "On",
        "off" => "Off",
        "high" => "High",
        "medium" => "Medium",
        "low" => "Low",
        "metalfx" => "MetalFX",
        "tsr" => "TSR",
        "taa" => "TAA",
        "cmaa2" => "CMAA2",
        "60" => "60 fps",
        "90" => "90 fps",
        "100" => "100 fps",
        "120" => "120 fps",
        "native" => "Native",
        "hyper" => "Hyper real",
        "maxCinematic" => "Max Cinematic",
        "tunnels" => "On, with tunnels",
        "basic" => "Basic",
        "furnished" => "Furnished",
        "photo" => "Photo",
        "fitted" => "Fitted",
        "schedule" => "Dynamic schedule",
        "clear" => "Clear",
        "sun-rain" => "Sun & rain",
        "fog" => "Fog",
        "overcast" => "Overcast",
        "drizzle" => "Drizzle",
        "light-rain" => "Light rain",
        "rain" => "Rain",
        "heavy-rain" => "Heavy rain",
        "storm" => "Storm",
        "damp" => "Damp",
        other => other,
    }
}

/// `{ min, max, step }` of `INPUT_SETTINGS_RANGES`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub min: f64,
    pub max: f64,
    pub step: f64,
}

pub const LOOK_RANGE: Range = Range { min: 0.1, max: 3.0, step: 0.05 };
pub const AIM_RANGE: Range = Range { min: 0.2, max: 1.0, step: 0.05 };
/// `INPUT_SLIDERS` in the menus: key, label.
pub const INPUT_SLIDERS: &[(&str, &str)] = &[("lookX", "Look sensitivity X"), ("lookY", "Look sensitivity Y"), ("aimMultiplier", "Aim sensitivity")];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InputSettings {
    pub look_x: f64,
    pub look_y: f64,
    pub aim_multiplier: f64,
    pub invert_y: bool,
}

impl Default for InputSettings {
    fn default() -> Self {
        Self { look_x: 1.0, look_y: 1.0, aim_multiplier: 0.55, invert_y: false }
    }
}

impl InputSettings {
    pub fn normalize(mut self) -> Self {
        let d = Self::default();
        let c = |v: f64, r: Range, f: f64| if v.is_finite() { v.clamp(r.min, r.max) } else { f };
        self.look_x = c(self.look_x, LOOK_RANGE, d.look_x);
        self.look_y = c(self.look_y, LOOK_RANGE, d.look_y);
        self.aim_multiplier = c(self.aim_multiplier, AIM_RANGE, d.aim_multiplier);
        self
    }
    pub fn value(&self, key: &str) -> f64 {
        match key {
            "lookX" => self.look_x,
            "lookY" => self.look_y,
            _ => self.aim_multiplier,
        }
    }
    pub fn range(key: &str) -> Range {
        if key == "aimMultiplier" { AIM_RANGE } else { LOOK_RANGE }
    }
    /// One slider step up or down, snapped to the range's step like an `<input type=range>`.
    pub fn step(&mut self, key: &str, dir: f64) {
        let r = Self::range(key);
        let v = self.value(key) + dir * r.step;
        let snapped = (((v - r.min) / r.step).round() * r.step + r.min).clamp(r.min, r.max);
        let snapped = (snapped * 1e6).round() / 1e6;
        match key {
            "lookX" => self.look_x = snapped,
            "lookY" => self.look_y = snapped,
            _ => self.aim_multiplier = snapped,
        }
    }
}

pub const AUDIO_VOLUME_DEFAULT: f64 = 0.6;
pub const AUDIO_VOLUME_MAX: f64 = 1.0;
pub const AUDIO_VOLUME_STEP: f64 = 0.05;
/// `AUDIO_MIX_CATEGORIES`: key, label, note.
pub const AUDIO_MIX_CATEGORIES: &[(&str, &str, &str)] = &[
    ("sfx", "Sound effects", "Engines, gunfire, impacts, footsteps and the street."),
    ("music", "Radio", "Station music in vehicles."),
    ("dialogue", "Dialogue", "Voices on the street and the phone."),
];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioMix {
    pub sfx: f64,
    pub music: f64,
    pub dialogue: f64,
}

impl Default for AudioMix {
    fn default() -> Self {
        Self { sfx: 1.0, music: 1.0, dialogue: 1.0 }
    }
}

impl AudioMix {
    pub fn get(&self, key: &str) -> f64 {
        match key {
            "sfx" => self.sfx,
            "music" => self.music,
            _ => self.dialogue,
        }
    }
}

/// `formatAudioVolume`.
pub fn format_audio_volume(v: f64) -> String {
    let v = v.clamp(0.0, AUDIO_VOLUME_MAX);
    if v <= 0.0 { "Muted".into() } else { format!("{}%", (v * 100.0).round() as i64) }
}

/// Settings menu categories (pinned tab pills in Title Settings & Pause Settings).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SettingsCategory {
    #[default]
    Quality,
    Lighting,
    World,
    Nature,
    Life,
    AudioInput,
    Experimental,
}

impl SettingsCategory {
    pub const ALL: [SettingsCategory; 7] = [
        SettingsCategory::Quality,
        SettingsCategory::Lighting,
        SettingsCategory::World,
        SettingsCategory::Nature,
        SettingsCategory::Life,
        SettingsCategory::AudioInput,
        SettingsCategory::Experimental,
    ];

    /// Short pill label (fits on a single horizontal strip at 1920x1080 and 1280x720).
    pub fn pill_label(self) -> &'static str {
        match self {
            SettingsCategory::Quality => "Quality",
            SettingsCategory::Lighting => "Lighting",
            SettingsCategory::World => "World",
            SettingsCategory::Nature => "Nature",
            SettingsCategory::Life => "Life & Camera",
            SettingsCategory::AudioInput => "Audio & Input",
            SettingsCategory::Experimental => "Experimental",
        }
    }

    pub fn heading(self) -> &'static str {
        match self {
            SettingsCategory::Quality => "Presets & Quality",
            SettingsCategory::Lighting => "Lighting & Sky",
            SettingsCategory::World => "World & Streets",
            SettingsCategory::Nature => "Nature, Water & Yards",
            SettingsCategory::Life => "Life & Camera",
            SettingsCategory::AudioInput => "Audio & Controls",
            SettingsCategory::Experimental => "Experimental",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            SettingsCategory::Quality => "Quality tiers, live time of day, weather and core rendering options.",
            SettingsCategory::Lighting => "Shadows, indirect bounce, volumetric clouds, rain FX, reflections and night lighting.",
            SettingsCategory::World => "Freeways, bridges, buildings, physically shaded streets, signals and 21 Beaver Street.",
            SettingsCategory::Nature => "Foliage light, surveyed street trees, rear yards, bay water, coastal reefs and landmark decks.",
            SettingsCategory::Life => "Pedestrian crowds, vehicle paint and traffic, and the cinematic camera finish.",
            SettingsCategory::AudioInput => "City sound mix, look sensitivity and interface motion.",
            SettingsCategory::Experimental => "Hardware-dependent or unfinished toggles. Off in all presets; restart required.",
        }
    }
}

/// Whether changing a setting takes effect live or requires restarting the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplyMode {
    Live,
    LiveIfCompiled,
    Restart,
    Experimental,
}

impl ApplyMode {
    pub fn badge(self) -> &'static str {
        match self {
            ApplyMode::Live => "Live",
            ApplyMode::LiveIfCompiled => "Live*",
            ApplyMode::Restart => "Restart",
            ApplyMode::Experimental => "Caution · Restart",
        }
    }
    pub fn needs_restart(self) -> bool {
        matches!(self, ApplyMode::Restart | ApplyMode::Experimental)
    }
}

/// Metadata for one canonical feature-group toggle (`earth-online.features.v1`).
#[derive(Clone, Copy, Debug)]
pub struct FeatureSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub category: SettingsCategory,
    pub apply: ApplyMode,
    pub flag: &'static str,
    pub note: &'static str,
}

/// Canonical feature-group toggles aligned 1-to-1 with the consolidated CLI switches
/// (plus `world.structures` in the World tab covering `--structures` / `--tunnels`).
pub const FEATURE_SPECS: &[FeatureSpec] = &[
    // Lighting & Sky (7)
    FeatureSpec {
        key: "softShadows",
        label: "Soft sun shadows",
        category: SettingsCategory::Lighting,
        apply: ApplyMode::Restart,
        flag: "--soft-shadows",
        note: "Sun penumbra, cascade blending, far shadows and slope bias.",
    },
    FeatureSpec {
        key: "screenGi",
        label: "Screen GI & bounce",
        category: SettingsCategory::Lighting,
        apply: ApplyMode::Restart,
        flag: "--screen-gi",
        note: "Screen-space indirect light, sunlit wall bounce, albedo AO and ambient volume.",
    },
    FeatureSpec {
        key: "volumetricClouds",
        label: "Volumetric clouds",
        category: SettingsCategory::Lighting,
        apply: ApplyMode::Live,
        flag: "--volumetric-clouds",
        note: "Multi-layer volumetric cloudscape, cloud shadows and bay reflection dome.",
    },
    FeatureSpec {
        key: "weatherFx",
        label: "Rain & wind FX",
        category: SettingsCategory::Lighting,
        apply: ApplyMode::Live,
        flag: "--weather-fx",
        note: "Raindrop splashes, ripples, puddle pooling and wind-coupled foliage.",
    },
    FeatureSpec {
        key: "wetSurfaces",
        label: "Wet surfaces & reflections",
        category: SettingsCategory::Lighting,
        apply: ApplyMode::Restart,
        flag: "--wet-surfaces",
        note: "Porous wet streets, puddles, Hi-Z screen reflections and tail-lamp streaks.",
    },
    FeatureSpec {
        key: "nightPhotometry",
        label: "Night photometry & lights",
        category: SettingsCategory::Lighting,
        apply: ApplyMode::Restart,
        flag: "--night-photometry",
        note: "Lamp ground bounce, shadowed lamps, lit shops, rooms and urban skyglow.",
    },
    FeatureSpec {
        key: "physSky",
        label: "Physical atmosphere",
        category: SettingsCategory::Lighting,
        apply: ApplyMode::Restart,
        flag: "--phys-sky",
        note: "Spectral coastal atmosphere, aerial perspective LUT and cirrus sky.",
    },
    // World & Streets (6 + world.structures = 8 canonical groups)
    FeatureSpec {
        key: "bridgeDetail",
        label: "Bridge & landmark detail",
        category: SettingsCategory::World,
        apply: ApplyMode::Restart,
        flag: "--bridge-detail",
        note: "Golden Gate and Bay Bridge decks, pylons, cables, floorbeams and markings.",
    },
    FeatureSpec {
        key: "aaaBuildings",
        label: "Photoreal buildings & skyline",
        category: SettingsCategory::World,
        apply: ApplyMode::Restart,
        flag: "--aaa-buildings",
        note: "Dual-lobe facade BRDF, kit detail, facade clutter, glass depth and skyline bounce.",
    },
    FeatureSpec {
        key: "streetPbr",
        label: "Street PBR & weathering",
        category: SettingsCategory::World,
        apply: ApplyMode::Restart,
        flag: "--street-pbr",
        note: "Physically shaded asphalt, aggregate, tyre wear, pavement age, grime and litter.",
    },
    FeatureSpec {
        key: "streetSurvey",
        label: "Surveyed street geometry",
        category: SettingsCategory::World,
        apply: ApplyMode::Restart,
        flag: "--street-survey",
        note: "Surveyed bikeways, lane tapers, kerb parking, midblock crossings and cut slopes.",
    },
    FeatureSpec {
        key: "signalsFurniture",
        label: "Signals & street furniture",
        category: SettingsCategory::World,
        apply: ApplyMode::Restart,
        flag: "--signals",
        note: "Modelled signals, mast arms, SFMTA signs, lens spill and surveyed furniture.",
    },
    FeatureSpec {
        key: "beaverHouse",
        label: "21 Beaver St. house",
        category: SettingsCategory::World,
        apply: ApplyMode::Restart,
        flag: "--beaver-house",
        note: "Enterable Victorian house on Beaver Street with interior lighting and furnishings.",
    },
    // Nature, Water & Yards (6)
    FeatureSpec {
        key: "foliageLight",
        label: "Foliage & hillside nature",
        category: SettingsCategory::Nature,
        apply: ApplyMode::Restart,
        flag: "--foliage-light",
        note: "Subsurface leaf light, palm detail, turf canopy, hill relief and outcrops.",
    },
    FeatureSpec {
        key: "streetTrees",
        label: "Surveyed street trees",
        category: SettingsCategory::Nature,
        apply: ApplyMode::Restart,
        flag: "--street-trees",
        note: "City-surveyed tree locations, species, canopy sizes and footway soil basins.",
    },
    FeatureSpec {
        key: "yardDetail",
        label: "Rear yards & fences",
        category: SettingsCategory::Nature,
        apply: ApplyMode::Restart,
        flag: "--yard-detail",
        note: "Measured rear fences, gardens, back stairs and yard objects (when parcels exist).",
    },
    FeatureSpec {
        key: "waterDetail",
        label: "Bay water & wind detail",
        category: SettingsCategory::Nature,
        apply: ApplyMode::Live,
        flag: "--water-detail",
        note: "Wind gust patches, anisotropic chop, shore foam, moored boats and docks.",
    },
    FeatureSpec {
        key: "underwaterHabitats",
        label: "Coastal & underwater reefs",
        category: SettingsCategory::Nature,
        apply: ApplyMode::Restart,
        flag: "--underwater-habitats",
        note: "Diveable kelp reefs, rocky intertidal shores, cove detail and water optics.",
    },
    FeatureSpec {
        key: "landmarkAccess",
        label: "Walkable landmark decks",
        category: SettingsCategory::Nature,
        apply: ApplyMode::Restart,
        flag: "--landmark-access",
        note: "Walkable bridge sidewalks, tower viewing decks and landmark lifts.",
    },
    // Life & Camera (3)
    FeatureSpec {
        key: "crowdDetail",
        label: "Pedestrians & crowd life",
        category: SettingsCategory::Life,
        apply: ApplyMode::Restart,
        flag: "--crowd",
        note: "Walkers, crosswalk groups, personal space, clothing shading and idle motions.",
    },
    FeatureSpec {
        key: "carFinish",
        label: "Vehicle finish & traffic",
        category: SettingsCategory::Life,
        apply: ApplyMode::Restart,
        flag: "--car-finish",
        note: "Metallic paint, road film, contact occlusion, reflections and street traffic density.",
    },
    FeatureSpec {
        key: "cineCamera",
        label: "Cinematic camera & finish",
        category: SettingsCategory::Life,
        apply: ApplyMode::LiveIfCompiled,
        flag: "--cine-camera",
        note: "Filmic tone curve, white balance, lens halation, flare, bloom and photo finish.",
    },
    FeatureSpec {
        key: "dof",
        label: "Depth of field",
        category: SettingsCategory::Life,
        apply: ApplyMode::LiveIfCompiled,
        flag: "--dof",
        note: "Subtle thin-lens depth separation on close foreground objects and distant backgrounds.",
    },
    FeatureSpec {
        key: "motionBlur",
        label: "Motion blur",
        category: SettingsCategory::Life,
        apply: ApplyMode::LiveIfCompiled,
        flag: "--motion-blur",
        note: "Subtle per-pixel camera and vehicle motion blur (180° shutter, clamped); keeps the HUD sharp.",
    },
    // Experimental / Apple Metal caution (5)
    FeatureSpec {
        key: "rtGi",
        label: "Ray-traced GI",
        category: SettingsCategory::Experimental,
        apply: ApplyMode::Experimental,
        flag: "--rt-gi",
        note: "Metal caution: requires inline ray queries (EXPERIMENTAL_RAY_QUERY); heavy GPU cost.",
    },
    FeatureSpec {
        key: "rtReflect",
        label: "Ray-traced reflections",
        category: SettingsCategory::Experimental,
        apply: ApplyMode::Experimental,
        flag: "--rt-reflect",
        note: "Metal caution: hardware ray-traced specular pass; heavy GPU cost.",
    },
    FeatureSpec {
        key: "farFacades",
        label: "Far HLOD facades",
        category: SettingsCategory::Experimental,
        apply: ApplyMode::Experimental,
        flag: "--far-facades",
        note: "Metal caution: distant HLOD facade pass tuned for multi-draw indirect count.",
    },
    FeatureSpec {
        key: "treeCrowns",
        label: "Mid-range tree crowns",
        category: SettingsCategory::Experimental,
        apply: ApplyMode::Experimental,
        flag: "--tree-crowns",
        note: "On in play since the blind review of 2026-12-05; 70-200 m crown hulls once read as blobs.",
    },
    FeatureSpec {
        key: "carWetLamps",
        label: "Car lamps & wet cut",
        category: SettingsCategory::Experimental,
        apply: ApplyMode::Experimental,
        flag: "--car-lamps",
        note: "Apple Metal warning: may trigger MTLCompilerService abort when paired with tunnels.",
    },
];

pub const BEAVER_HOUSE_LEVELS: &[&str] = &["off", "basic", "furnished", "photo", "fitted"];

pub const WEATHER_MODES: &[&str] = &[
    "schedule",
    "clear",
    "sun-rain",
    "fog",
    "overcast",
    "drizzle",
    "light-rain",
    "rain",
    "heavy-rain",
    "storm",
    "damp",
];

/// Quick time-of-day chips: (label, fixed hour or None, live SF clock).
pub const TIME_CHIPS: &[(&str, Option<f64>, bool)] = &[
    ("Default", None, false),
    ("Dawn", Some(6.5), false),
    ("Noon", Some(12.0), false),
    ("Golden", Some(17.5), false),
    ("Dusk", Some(19.5), false),
    ("Night", Some(22.0), false),
    ("Live SF", None, true),
];

/// Player-facing quality presets shown in the upgraded Settings menu.
#[derive(Clone, Copy, Debug)]
pub struct FeaturePreset {
    pub key: &'static str,
    pub label: &'static str,
    pub perf_preset: &'static str,
    pub description: &'static str,
}

pub const FEATURE_PRESETS: [FeaturePreset; 5] = [
    FeaturePreset {
        key: "low",
        label: "Low",
        perf_preset: "low",
        description: "Fastest frame times: no sun shadows, light sky and minimal post effects.",
    },
    FeaturePreset {
        key: "medium",
        label: "Medium",
        perf_preset: "medium",
        description: "Default 10 ms street look: sun shadows, weathering, surveyed furniture and tree basins.",
    },
    FeaturePreset {
        key: "high",
        label: "High",
        perf_preset: "high",
        description: "Full photoreal city: AAA buildings, street PBR, volumetric clouds, water detail and cinematic camera.",
    },
    FeaturePreset {
        key: "hyper",
        label: "Hyper",
        perf_preset: "hyper",
        description: "4K shadows, 48 shadowed lamps, probe grid, soft shadows, screen GI, wet reflections and night photometry.",
    },
    FeaturePreset {
        key: "maxCinematic",
        label: "Max Cinematic",
        perf_preset: "hyper",
        description: "Everything photoreal on (Hyper + freeways, tunnels, bridges, yards, reefs, 21 Beaver St., crowds); Metal-caution toggles stay off.",
    },
];

/// Canonical feature-group overrides, preset choice, live time of day and weather
/// persisted under `earth-online.features.v1`. `None` inherits the mode's default
/// (`Medium` street look in `--ui`, Metal-safe AAA stack in interactive `--play`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct FeatureSettings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_of_day: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub live_sf_time: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weather: Option<String>,
    // Lighting & Sky
    #[serde(skip_serializing_if = "Option::is_none")]
    pub soft_shadows: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub screen_gi: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volumetric_clouds: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weather_fx: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wet_surfaces: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub night_photometry: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phys_sky: Option<bool>,
    // World & Streets
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bridge_detail: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aaa_buildings: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub street_pbr: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub street_survey: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signals_furniture: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beaver_house: Option<String>,
    // Nature, Water & Yards
    #[serde(skip_serializing_if = "Option::is_none")]
    pub foliage_light: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub street_trees: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yard_detail: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub water_detail: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub underwater_habitats: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub landmark_access: Option<bool>,
    // Life & Camera
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crowd_detail: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub car_finish: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cine_camera: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dof: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub motion_blur: Option<bool>,
    // Experimental / Metal caution
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rt_gi: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rt_reflect: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub far_facades: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tree_crowns: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub car_wet_lamps: Option<bool>,
    // The critic-gated lighting switches (light_switches.rs), by their keys: a toggle the
    // player set. A switch with none takes the preset's membership from the table.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub light_switches: std::collections::BTreeMap<String, bool>,
}

impl FeatureSettings {
    /// A lighting switch (light_switches.rs) as the player's toggle or, without one, the
    /// stored preset's membership from the table; None for any other key, or with no
    /// preset (the tier's then, `default_bool`).
    pub fn light_value(&self, key: &str) -> Option<bool> {
        let i = crate::light_switches::index_of_key(key)?;
        self.light_switches.get(key).copied().or_else(|| crate::light_switches::preset_set(self.preset.as_deref()?).map(|set| set.has(i)))
    }

    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub fn normalize(mut self) -> Self {
        if let Some(p) = &self.preset {
            let valid = FEATURE_PRESETS.iter().any(|x| x.key == p) || p == "custom";
            if !valid {
                self.preset = None;
            }
        }
        if let Some(h) = self.time_of_day {
            if h.is_finite() {
                let h = h.rem_euclid(24.0);
                self.time_of_day = Some((h * 4.0).round() / 4.0);
            } else {
                self.time_of_day = None;
            }
        }
        if self.live_sf_time == Some(true) {
            self.time_of_day = None;
        }
        if let Some(w) = &self.weather {
            if !WEATHER_MODES.contains(&w.as_str()) {
                self.weather = None;
            }
        }
        if let Some(h) = &self.beaver_house {
            if !BEAVER_HOUSE_LEVELS.contains(&h.as_str()) {
                self.beaver_house = None;
            }
        }
        self
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match key {
            "softShadows" => self.soft_shadows,
            "screenGi" => self.screen_gi,
            "volumetricClouds" => self.volumetric_clouds,
            "weatherFx" => self.weather_fx,
            "wetSurfaces" => self.wet_surfaces,
            "nightPhotometry" => self.night_photometry,
            "physSky" => self.phys_sky,
            "bridgeDetail" => self.bridge_detail,
            "aaaBuildings" => self.aaa_buildings,
            "streetPbr" => self.street_pbr,
            "streetSurvey" => self.street_survey,
            "signalsFurniture" => self.signals_furniture,
            "foliageLight" => self.foliage_light,
            "streetTrees" => self.street_trees,
            "yardDetail" => self.yard_detail,
            "waterDetail" => self.water_detail,
            "underwaterHabitats" => self.underwater_habitats,
            "landmarkAccess" => self.landmark_access,
            "crowdDetail" => self.crowd_detail,
            "carFinish" => self.car_finish,
            "cineCamera" => self.cine_camera,
            "dof" => self.dof,
            "motionBlur" => self.motion_blur,
            "rtGi" => self.rt_gi,
            "rtReflect" => self.rt_reflect,
            "farFacades" => self.far_facades,
            "treeCrowns" => self.tree_crowns,
            "carWetLamps" => self.car_wet_lamps,
            // (the lighting switches, light_switches.rs) the player's toggle
            key if crate::light_switches::index_of_key(key).is_some() => self.light_switches.get(key).copied(),
            _ => None,
        }
    }

    pub fn set_bool(&mut self, key: &str, v: Option<bool>) {
        let slot = match key {
            "softShadows" => &mut self.soft_shadows,
            "screenGi" => &mut self.screen_gi,
            "volumetricClouds" => &mut self.volumetric_clouds,
            "weatherFx" => &mut self.weather_fx,
            "wetSurfaces" => &mut self.wet_surfaces,
            "nightPhotometry" => &mut self.night_photometry,
            "physSky" => &mut self.phys_sky,
            "bridgeDetail" => &mut self.bridge_detail,
            "aaaBuildings" => &mut self.aaa_buildings,
            "streetPbr" => &mut self.street_pbr,
            "streetSurvey" => &mut self.street_survey,
            "signalsFurniture" => &mut self.signals_furniture,
            "foliageLight" => &mut self.foliage_light,
            "streetTrees" => &mut self.street_trees,
            "yardDetail" => &mut self.yard_detail,
            "waterDetail" => &mut self.water_detail,
            "underwaterHabitats" => &mut self.underwater_habitats,
            "landmarkAccess" => &mut self.landmark_access,
            "crowdDetail" => &mut self.crowd_detail,
            "carFinish" => &mut self.car_finish,
            "cineCamera" => &mut self.cine_camera,
            "dof" => &mut self.dof,
            "motionBlur" => &mut self.motion_blur,
            "rtGi" => &mut self.rt_gi,
            "rtReflect" => &mut self.rt_reflect,
            "farFacades" => &mut self.far_facades,
            "treeCrowns" => &mut self.tree_crowns,
            "carWetLamps" => &mut self.car_wet_lamps,
            // (the lighting switches, light_switches.rs) kept by key; None takes the preset's again
            key if crate::light_switches::index_of_key(key).is_some() => {
                match v {
                    Some(on) => self.light_switches.insert(key.to_string(), on),
                    None => self.light_switches.remove(key),
                };
                return;
            }
            _ => return,
        };
        *slot = v;
    }

    /// What a boolean feature defaults to when `None`, given the quality tier
    /// and whether interactive `--play` AAA defaults are active.
    pub fn default_bool(key: &str, tier: &str, play_defaults: bool) -> bool {
        if matches!(key, "rtGi" | "rtReflect" | "farFacades" | "carWetLamps") {
            return false;
        }
        // (`--tree-crowns`: on in the play look since the blind review of 2026-12-05, off elsewhere)
        if key == "treeCrowns" {
            return play_defaults;
        }
        // (the lighting switches, light_switches.rs) the tier's from the table; the play look
        // draws at its own tier unless a stored "Lighting and detail" tier replaces it (eo-app
        // ui.rs `apply_play_settings`).
        if let Some(i) = crate::light_switches::index_of_key(key) {
            let set = if play_defaults && tier == DEFAULT_LIGHTING_LEVEL { crate::light_switches::play_set() } else { crate::light_switches::tier_set(tier) };
            return set.has(i);
        }
        if play_defaults {
            return true;
        }
        let high_plus = matches!(tier, "high" | "hyper");
        let hyper = tier == "hyper";
        match key {
            "physSky" | "volumetricClouds" | "landmarkAccess" | "signalsFurniture" => true,
            "aaaBuildings" | "waterDetail" | "cineCamera" | "dof" | "motionBlur" => high_plus,
            "streetPbr" | "weatherFx" => high_plus,
            "softShadows" | "screenGi" | "wetSurfaces" | "nightPhotometry" | "foliageLight" | "crowdDetail" | "carFinish" => hyper,
            "bridgeDetail" | "streetSurvey" | "streetTrees" | "yardDetail" | "underwaterHabitats" => false,
            _ => false,
        }
    }

    pub fn effective_bool(&self, key: &str, tier: &str, play_defaults: bool) -> bool {
        // (a lighting switch with no toggle: the stored preset's membership, `light_value`)
        self.get_bool(key).or_else(|| self.light_value(key)).unwrap_or_else(|| Self::default_bool(key, tier, play_defaults))
    }

    pub fn effective_beaver_house(&self, play_defaults: bool) -> &str {
        if let Some(v) = self.beaver_house.as_deref() {
            v
        } else if play_defaults {
            "photo"
        } else {
            "off"
        }
    }

    /// Flip a boolean feature (or cycle `beaverHouse`) relative to its effective state.
    pub fn toggle(&mut self, key: &str, tier: &str, play_defaults: bool) {
        if key == "beaverHouse" {
            let cur = self.effective_beaver_house(play_defaults);
            let i = BEAVER_HOUSE_LEVELS.iter().position(|v| *v == cur).unwrap_or(0);
            self.beaver_house = Some(BEAVER_HOUSE_LEVELS[(i + 1) % BEAVER_HOUSE_LEVELS.len()].to_string());
        } else {
            let cur = self.effective_bool(key, tier, play_defaults);
            self.set_bool(key, Some(!cur));
        }
        self.preset = Some("custom".into());
    }

    /// Step weather forward (`dir >= 0`) or backward (`dir < 0`), wrapping through `Default`.
    pub fn cycle_weather(&mut self, dir: i32) {
        let total = WEATHER_MODES.len() + 1;
        let cur = match self.weather.as_deref() {
            None => 0usize,
            Some(w) => WEATHER_MODES.iter().position(|x| *x == w).map(|i| i + 1).unwrap_or(0),
        };
        let next = (cur as i32 + dir).rem_euclid(total as i32) as usize;
        self.weather = if next == 0 { None } else { Some(WEATHER_MODES[next - 1].to_string()) };
    }

    /// Step time of day by 0.5 h (`dir` = +1 or -1).
    pub fn step_time(&mut self, dir: f64) {
        self.live_sf_time = Some(false);
        let base = self.time_of_day.unwrap_or(12.0);
        let next = ((base + dir * 0.5).rem_euclid(24.0) * 2.0).round() / 2.0;
        self.time_of_day = Some(next.rem_euclid(24.0));
    }

    /// Set time of day from a slider fraction `0..=1` (00:00..23:30 in 0.5 h steps).
    pub fn set_time_frac(&mut self, frac: f64) {
        self.live_sf_time = Some(false);
        let h = ((frac.clamp(0.0, 1.0) * 23.5) * 2.0).round() / 2.0;
        self.time_of_day = Some(h.clamp(0.0, 23.5));
    }

    pub fn format_time(&self) -> String {
        if self.live_sf_time == Some(true) {
            return "Live SF clock".into();
        }
        match self.time_of_day {
            None => "Default (12:00 PM)".into(),
            Some(h) => format_hour_12(h),
        }
    }

    pub fn format_weather(&self) -> &str {
        match self.weather.as_deref() {
            None => "Default",
            Some(w) => option_label(w),
        }
    }

    /// Build the feature preset state for one of `FEATURE_PRESETS` (preserving
    /// live time of day and weather). Experimental Metal-caution flags always
    /// stay `false`.
    pub fn from_preset(key: &str, time_of_day: Option<f64>, live_sf_time: Option<bool>, weather: Option<String>) -> Self {
        let mut f = Self {
            preset: Some(key.to_string()),
            time_of_day,
            live_sf_time,
            weather,
            rt_gi: Some(false),
            rt_reflect: Some(false),
            far_facades: Some(false),
            tree_crowns: Some(false),
            car_wet_lamps: Some(false),
            ..Default::default()
        };
        let set_all = |f: &mut Self, keys: &[&str], v: bool| {
            for k in keys {
                f.set_bool(k, Some(v));
            }
        };
        let non_exp = [
            "softShadows", "screenGi", "volumetricClouds", "weatherFx", "wetSurfaces",
            "nightPhotometry", "physSky", "bridgeDetail", "aaaBuildings", "streetPbr",
            "streetSurvey", "signalsFurniture", "foliageLight", "streetTrees", "yardDetail",
            "waterDetail", "underwaterHabitats", "landmarkAccess", "crowdDetail",
            "carFinish", "cineCamera", "dof", "motionBlur",
        ];
        match key {
            "low" => {
                set_all(&mut f, &non_exp, false);
                set_all(&mut f, &["physSky", "landmarkAccess", "signalsFurniture"], true);
                f.beaver_house = Some("off".into());
            }
            "medium" => {
                set_all(&mut f, &non_exp, false);
                set_all(&mut f, &["physSky", "volumetricClouds", "landmarkAccess", "signalsFurniture"], true);
                f.beaver_house = Some("off".into());
            }
            "high" => {
                set_all(&mut f, &non_exp, false);
                set_all(
                    &mut f,
                    &[
                        "physSky", "volumetricClouds", "weatherFx", "aaaBuildings",
                        "streetPbr", "signalsFurniture", "waterDetail", "landmarkAccess", "cineCamera",
                        "dof", "motionBlur",
                    ],
                    true,
                );
                f.beaver_house = Some("off".into());
            }
            "hyper" => {
                set_all(&mut f, &non_exp, false);
                set_all(
                    &mut f,
                    &[
                        "softShadows", "screenGi", "volumetricClouds", "weatherFx", "wetSurfaces",
                        "nightPhotometry", "physSky", "aaaBuildings", "streetPbr",
                        "signalsFurniture", "foliageLight", "waterDetail", "landmarkAccess",
                        "crowdDetail", "carFinish", "cineCamera", "dof", "motionBlur",
                    ],
                    true,
                );
                f.beaver_house = Some("off".into());
            }
            "maxCinematic" => {
                set_all(&mut f, &non_exp, true);
                f.beaver_house = Some("photo".into());
            }
            _ => {}
        }
        f
    }
}

/// Format an hour `0..24` as `"5:30 PM"`.
pub fn format_hour_12(hour: f64) -> String {
    let h = hour.rem_euclid(24.0);
    let whole = h.floor() as i32;
    let mins = (((h - whole as f64) * 60.0).round() as i32).clamp(0, 59);
    let suffix = if whole >= 12 { "PM" } else { "AM" };
    let display = (whole + 11) % 12 + 1;
    format!("{display}:{mins:02} {suffix}")
}

/// Snapshot of restart-bound settings captured at process launch so the Settings
/// panel can show a live `Restart required to apply` badge only when needed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartupSnapshot {
    pub hdr_mode: String,
    pub lighting: String,
    pub structures: String,
    pub beaver_house: String,
    pub restart_flags: Vec<(&'static str, bool)>,
    pub compiled_flags: Vec<(&'static str, bool)>,
    pub tsr_compiled: bool,
    pub drs_compiled: bool,
    pub ssaa_compiled: bool,
    pub metalfx_compiled: bool,
    pub metalfx_supported: bool,
}

impl StartupSnapshot {
    pub fn from_settings(s: &Settings, play_defaults: bool) -> Self {
        let tier = s.performance.lighting.as_str();
        let restart_flags = FEATURE_SPECS
            .iter()
            .filter(|sp| sp.key != "beaverHouse" && sp.apply.needs_restart())
            .map(|sp| (sp.key, s.features.effective_bool(sp.key, tier, play_defaults)))
            // (the lighting switches, light_switches.rs: compiled into the shaders at start)
            .chain(crate::light_switches::LIGHT_SWITCHES.iter().map(|sw| (sw.key, s.features.effective_bool(sw.key, tier, play_defaults))))
            .collect();
        let compiled_flags = FEATURE_SPECS
            .iter()
            .filter(|sp| sp.apply == ApplyMode::LiveIfCompiled)
            .map(|sp| (sp.key, s.features.effective_bool(sp.key, tier, play_defaults)))
            .collect();
        let aa = s.effective_antialiasing(play_defaults);
        Self {
            hdr_mode: s.player.hdr_mode.clone(),
            lighting: s.performance.lighting.clone(),
            structures: s.world.structures.clone(),
            beaver_house: s.features.effective_beaver_house(play_defaults).to_string(),
            restart_flags,
            compiled_flags,
            tsr_compiled: aa == "tsr",
            drs_compiled: s.performance.dynamic_res != "off" || matches!(aa, "tsr" | "metalfx"),
            ssaa_compiled: s.performance.resolution_scale > 1.001
                || play_defaults
                || matches!(s.performance.lighting.as_str(), "high" | "hyper")
                || matches!(aa, "tsr" | "cmaa2" | "metalfx"),
            metalfx_compiled: matches!(aa, "metalfx" | "tsr")
                || play_defaults
                || matches!(s.performance.lighting.as_str(), "high" | "hyper"),
            metalfx_supported: cfg!(target_vendor = "apple"),
        }
    }
}

/// Player-facing top-level Settings tabs matching the streamlined PC game layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PlayerSettingsTab {
    #[default]
    Graphics,
    Display,
    Audio,
    Controls,
    Interface,
}

impl PlayerSettingsTab {
    pub const ALL: [PlayerSettingsTab; 5] = [
        PlayerSettingsTab::Graphics,
        PlayerSettingsTab::Display,
        PlayerSettingsTab::Audio,
        PlayerSettingsTab::Controls,
        PlayerSettingsTab::Interface,
    ];

    pub fn label(self) -> &'static str {
        match self {
            PlayerSettingsTab::Graphics => "Graphics",
            PlayerSettingsTab::Display => "Display",
            PlayerSettingsTab::Audio => "Audio",
            PlayerSettingsTab::Controls => "Controls",
            PlayerSettingsTab::Interface => "Interface",
        }
    }
}

pub const DISPLAY_MODES: &[&str] = &["fullscreen", "borderless", "windowed"];
pub const HDR_MODES: &[&str] = &["auto", "on", "off"];
const DEFAULT_HDR_MODE: &str = "auto";
/// Slider stops after Auto, from 1 to 16 times SDR white in half-white increments.
pub(crate) const HDR_PEAK_STEPS: f64 = 31.0;
pub const FPS_CAPS: &[&str] = &["30", "60", "120", "unlimited"];
pub const HUD_VISIBILITY_MODES: &[&str] = &["full", "minimal", "off"];
pub const PERF_READOUT_MODES: &[&str] = &["off", "fps", "detailed"];
pub const PLAYER_RESOLUTIONS: &[&str] = &["native", "2560x1440", "1920x1080", "1280x720"];
/// (eo-app `--play-hud`) The HUD's visibility in play for a player who never set it: the
/// compass, street and district line, clock and prompts; no radar plate and no health bar
/// (the game has no health yet).
pub const PLAY_HUD_VISIBILITY: &str = "minimal";

pub const QUALITY_TIERS: &[&str] = &["low", "medium", "high", "hyper"];
pub const DETAIL_TIERS: &[&str] = &["Low", "Medium", "High", "Ultra"];

/// Streamlined player-facing display, audio, control and interface preferences
/// stored under `PLAYER_STORAGE_KEY` (omitted when at defaults so legacy files stay unchanged).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct PlayerSettings {
    pub display_mode: String,
    pub resolution: String,
    pub vsync: bool,
    pub fps_cap: String,
    pub fov_deg: f64,
    pub brightness: f64,
    pub hdr_mode: String,
    /// Peak cap in multiples of SDR white. Zero follows the display.
    pub hdr_peak: f64,
    pub hdr_paper_white: f64,
    pub hdr_ui_brightness: f64,
    pub traffic_density: f64,
    pub ambience_vol: f64,
    pub vehicles_vol: f64,
    pub mute_unfocused: bool,
    pub spatial_audio: bool,
    pub drive_sensitivity: f64,
    /// (`--car-head-motion`) How much the driver's head moves, percent.
    pub head_motion_pct: f64,
    /// The vertical field of view from the driver's seat, degrees.
    pub seat_fov_deg: f64,
    pub sprint_toggle: bool,
    pub interact_with_f: bool,
    pub hud_visibility: String,
    pub show_minimap: bool,
    pub show_compass: bool,
    pub speed_mph: bool,
    pub show_prompts: bool,
    pub perf_readout: String,
    pub devlogs: bool,
}

impl Default for PlayerSettings {
    fn default() -> Self {
        Self {
            display_mode: "borderless".into(),
            resolution: "1920x1080".into(),
            vsync: true,
            fps_cap: "unlimited".into(),
            fov_deg: 75.0,
            brightness: 1.0,
            hdr_mode: DEFAULT_HDR_MODE.into(),
            hdr_peak: 0.0,
            hdr_paper_white: 1.0,
            hdr_ui_brightness: 1.0,
            traffic_density: 0.80,
            ambience_vol: 0.85,
            vehicles_vol: 0.80,
            mute_unfocused: false,
            spatial_audio: true,
            drive_sensitivity: 1.0,
            head_motion_pct: 100.0,
            seat_fov_deg: 55.0,
            sprint_toggle: false,
            interact_with_f: true,
            hud_visibility: "full".into(),
            show_minimap: true,
            show_compass: true,
            speed_mph: true,
            show_prompts: true,
            perf_readout: "off".into(),
            devlogs: false,
        }
    }
}

impl PlayerSettings {
    pub fn interaction_key(&self) -> &'static str {
        if self.interact_with_f { "F" } else { "E" }
    }


    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Display calibration alone should never switch a new player to the full HUD.
    pub fn is_default_except_hdr(&self) -> bool {
        *self == Self {
            hdr_mode: self.hdr_mode.clone(),
            hdr_peak: self.hdr_peak,
            hdr_paper_white: self.hdr_paper_white,
            hdr_ui_brightness: self.hdr_ui_brightness,
            ..Self::default()
        }
    }

    pub fn normalize(mut self) -> Self {
        if !DISPLAY_MODES.contains(&self.display_mode.as_str()) {
            self.display_mode = "borderless".into();
        }
        if !HDR_MODES.contains(&self.hdr_mode.as_str()) {
            self.hdr_mode = DEFAULT_HDR_MODE.into();
        }
        self.set_hdr_peak_step(self.hdr_peak_step());
        self.set_hdr_paper_white(self.hdr_paper_white);
        self.set_hdr_ui_brightness(self.hdr_ui_brightness);
        if !PLAYER_RESOLUTIONS.contains(&self.resolution.as_str()) {
            self.resolution = "1920x1080".into();
        }
        if !FPS_CAPS.contains(&self.fps_cap.as_str()) {
            self.fps_cap = "unlimited".into();
        }
        if !HUD_VISIBILITY_MODES.contains(&self.hud_visibility.as_str()) {
            self.hud_visibility = "full".into();
        }
        if !PERF_READOUT_MODES.contains(&self.perf_readout.as_str()) {
            self.perf_readout = "off".into();
        }
        self.fov_deg = if self.fov_deg.is_finite() { self.fov_deg.clamp(60.0, 105.0).round() } else { 75.0 };
        self.brightness = if self.brightness.is_finite() { (self.brightness.clamp(0.5, 1.5) * 20.0).round() / 20.0 } else { 1.0 };
        self.traffic_density = if self.traffic_density.is_finite() { (self.traffic_density.clamp(0.2, 1.0) * 20.0).round() / 20.0 } else { 0.80 };
        self.ambience_vol = if self.ambience_vol.is_finite() { (self.ambience_vol.clamp(0.0, 1.0) * 20.0).round() / 20.0 } else { 0.85 };
        self.vehicles_vol = if self.vehicles_vol.is_finite() { (self.vehicles_vol.clamp(0.0, 1.0) * 20.0).round() / 20.0 } else { 0.80 };
        self.head_motion_pct = if self.head_motion_pct.is_finite() { self.head_motion_pct.clamp(0.0, 100.0).round() } else { 100.0 };
        self.seat_fov_deg = if self.seat_fov_deg.is_finite() { self.seat_fov_deg.clamp(45.0, 85.0).round() } else { 55.0 };
        self.drive_sensitivity = if self.drive_sensitivity.is_finite() { (self.drive_sensitivity.clamp(0.2, 3.0) * 20.0).round() / 20.0 } else { 1.0 };
        self
    }

    pub(crate) fn hdr_peak_step(&self) -> f64 {
        if self.hdr_peak.is_finite() && self.hdr_peak >= 1.0 { self.hdr_peak * 2.0 - 1.0 } else { 0.0 }
    }

    pub(crate) fn set_hdr_peak_step(&mut self, step: f64) {
        let i = step.clamp(0.0, HDR_PEAK_STEPS).round();
        self.hdr_peak = if i > 0.0 { (i + 1.0) * 0.5 } else { 0.0 };
    }

    pub(crate) fn set_hdr_paper_white(&mut self, value: f64) {
        self.hdr_paper_white = if value.is_finite() { (value.clamp(0.5, 1.5) * 20.0).round() / 20.0 } else { 1.0 };
    }

    pub(crate) fn set_hdr_ui_brightness(&mut self, value: f64) {
        self.hdr_ui_brightness = if value.is_finite() { (value.clamp(0.5, 1.0) * 20.0).round() / 20.0 } else { 1.0 };
    }

    pub fn display_mode_label(&self) -> &'static str {
        match self.display_mode.as_str() {
            "fullscreen" => "Fullscreen",
            "windowed" => "Windowed",
            _ => "Borderless Window",
        }
    }

    pub fn resolution_label(&self) -> &'static str {
        match self.resolution.as_str() {
            "native" => "Native",
            "2560x1440" => "2560 x 1440",
            "1280x720" => "1280 x 720",
            _ => "1920 x 1080",
        }
    }

    pub fn fps_cap_label(&self) -> &'static str {
        match self.fps_cap.as_str() {
            "30" => "30 FPS",
            "60" => "60 FPS",
            "120" => "120 FPS",
            _ => "Unlimited",
        }
    }

    pub fn hud_visibility_label(&self) -> &'static str {
        match self.hud_visibility.as_str() {
            "minimal" => "Minimal",
            "off" => "Off",
            _ => "Full",
        }
    }

    pub fn perf_readout_label(&self) -> &'static str {
        match self.perf_readout.as_str() {
            "fps" => "FPS",
            "detailed" => "Detailed",
            _ => "Off",
        }
    }
}

/// Everything the menus edit.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub performance: PerformanceSettings,
    pub input: InputSettings,
    pub audio_volume: f64,
    pub audio_mix: AudioMix,
    /// The title's "Background motion" row. Session-only, as in the JS.
    pub background_motion: bool,
    /// The world rows (native only; `WORLD_STORAGE_KEY`).
    pub world: WorldSettings,
    /// Canonical feature-group toggles, preset, live time of day and weather (`FEATURES_STORAGE_KEY`).
    pub features: FeatureSettings,
    /// Streamlined player-facing display, audio, controls and HUD preferences (`PLAYER_STORAGE_KEY`).
    pub player: PlayerSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            performance: PerformanceSettings::default(),
            input: InputSettings::default(),
            audio_volume: AUDIO_VOLUME_DEFAULT,
            audio_mix: AudioMix::default(),
            background_motion: true,
            world: WorldSettings::default(),
            features: FeatureSettings::default(),
            player: PlayerSettings::default(),
        }
    }
}

impl Settings {
    /// In play the map comes from the world loader. Old graphics presets
    /// stored explicit off values even for places the player never disabled.
    pub fn keep_play_map(&mut self) {
        self.world.structures = "tunnels".into();
        for key in ["bridgeDetail", "streetSurvey", "signalsFurniture", "streetTrees",
                    "treeCrowns", "yardDetail", "underwaterHabitats", "landmarkAccess"] {
            self.features.set_bool(key, None);
        }
        if self.features.beaver_house.as_deref() != Some("fitted") {
            self.features.beaver_house = None;
        }
    }

    /// Apply one of the 5 upgraded presets (`low`, `medium`, `high`, `hyper`, `maxCinematic`).
    /// Preserves `show_fps`, live `time_of_day`, `live_sf_time`, and `weather`.
    pub fn apply_feature_preset(&mut self, key: &str) {
        let Some(p) = FEATURE_PRESETS.iter().find(|p| p.key == key) else { return };
        self.performance.apply_preset(p.perf_preset);
        if key == "maxCinematic" {
            self.world.structures = "tunnels".into();
        }
        self.features = FeatureSettings::from_preset(
            key,
            self.features.time_of_day,
            self.features.live_sf_time,
            self.features.weather.clone(),
        );
    }

    /// Active preset key shown in the upgraded Settings menu (`low`, `medium`,
    /// `high`, `hyper`, `maxCinematic`, or `custom`).
    pub fn active_feature_preset(&self) -> &str {
        if let Some(p) = self.features.preset.as_deref() {
            return p;
        }
        self.performance.preset_name()
    }

    /// Active anti-aliasing mode (`"metalfx"`, `"tsr"`, `"taa"`, `"cmaa2"`, or `"off"`). Returns
    /// `"tsr"` on a fresh install under `--play` (`play_defaults`) or `high`/`hyper` tiers until an
    /// explicit preset or custom override is stored.
    pub fn effective_antialiasing(&self, play_defaults: bool) -> &str {
        if self.features.preset.is_none()
            && self.performance.antialiasing == "taa"
            && (play_defaults || matches!(self.performance.lighting.as_str(), "low" | "high" | "hyper"))
        {
            "tsr"
        } else {
            &self.performance.antialiasing
        }
    }

    /// Hardware-aware effective anti-aliasing mode: maps `"metalfx"` cleanly to `"tsr"` on
    /// non-Apple / unsupported GPUs where MetalFX is omitted from the Display selector.
    pub fn effective_antialiasing_for(&self, play_defaults: bool, metalfx_supported: bool) -> &str {
        let mode = self.effective_antialiasing(play_defaults);
        if mode == "metalfx" && !metalfx_supported { "tsr" } else { mode }
    }

    /// True when any restart-bound setting differs from `startup`.
    pub fn needs_restart(&self, startup: &StartupSnapshot, play_defaults: bool) -> bool {
        if self.player.hdr_mode != startup.hdr_mode || self.performance.lighting != startup.lighting || self.world.structures != startup.structures {
            return true;
        }
        if self.features.effective_beaver_house(play_defaults) != startup.beaver_house {
            return true;
        }
        let eff_aa = self.effective_antialiasing_for(play_defaults, startup.metalfx_supported);
        if !startup.tsr_compiled && eff_aa == "tsr" {
            return true;
        }
        if !startup.metalfx_compiled && eff_aa == "metalfx" {
            return true;
        }
        if !startup.drs_compiled && self.performance.dynamic_res != "off" {
            return true;
        }
        if !startup.ssaa_compiled && self.performance.resolution_scale > 1.001 {
            return true;
        }
        let tier = self.performance.lighting.as_str();
        if startup
            .restart_flags
            .iter()
            .any(|&(k, was)| self.features.effective_bool(k, tier, play_defaults) != was)
        {
            return true;
        }
        startup
            .compiled_flags
            .iter()
            .any(|&(k, was)| !was && self.features.effective_bool(k, tier, play_defaults))
    }

    /// 0 = Low, 1 = Medium, 2 = High, 3 = Hyper, `None` = Custom.
    pub fn graphics_preset_index(&self) -> Option<usize> {
        match self.active_feature_preset() {
            "low" => Some(0),
            "medium" => Some(1),
            "high" => Some(2),
            "hyper" | "maxCinematic" => Some(3),
            _ => None,
        }
    }

    pub fn graphics_preset_label(&self) -> &'static str {
        match self.graphics_preset_index() {
            Some(0) => "LOW",
            Some(1) => "MEDIUM",
            Some(2) => "HIGH",
            Some(3) => "HYPER",
            _ => "CUSTOM",
        }
    }

    /// Step player Graphics Quality preset (`LOW | MEDIUM | HIGH | HYPER`) and tune
    /// all underlying quality dials + natural-lighting engine features automatically.
    pub fn step_graphics_preset(&mut self, dir: i32) {
        let cur = self.graphics_preset_index().unwrap_or(2) as i32;
        let next = (cur + dir).rem_euclid(QUALITY_TIERS.len() as i32) as usize;
        let key = QUALITY_TIERS[next];
        self.apply_feature_preset(key);
        self.player.traffic_density = match next {
            0 => 0.35,
            1 => 0.60,
            2 => 0.80,
            _ => 1.00,
        };
    }

    /// 0 = Low, 1 = Medium, 2 = High, 3 = Ultra.
    pub fn shadow_quality_level(&self, play_defaults: bool) -> usize {
        if self.performance.shadows == "off" {
            0
        } else if self.features.effective_bool("softShadows", &self.performance.lighting, play_defaults) {
            3
        } else if matches!(self.performance.lighting.as_str(), "high" | "hyper") {
            2
        } else {
            1
        }
    }

    pub fn step_shadow_quality(&mut self, dir: i32, play_defaults: bool) {
        let cur = self.shadow_quality_level(play_defaults) as i32;
        let next = (cur + dir).rem_euclid(4) as usize;
        match next {
            0 => {
                self.performance.shadows = "off".into();
                self.features.soft_shadows = Some(false);
            }
            1 => {
                self.performance.shadows = "on".into();
                self.features.soft_shadows = Some(false);
                if self.performance.lighting == "low" {
                    self.performance.lighting = "medium".into();
                }
            }
            2 => {
                self.performance.shadows = "on".into();
                self.features.soft_shadows = Some(false);
                if matches!(self.performance.lighting.as_str(), "low" | "medium") {
                    self.performance.lighting = "high".into();
                }
            }
            _ => {
                self.performance.shadows = "on".into();
                self.features.soft_shadows = Some(true);
            }
        }
        self.features.preset = Some("custom".into());
    }

    /// Reflections & Natural Lighting quality (0 = Low .. 3 = Ultra).
    pub fn lighting_quality_level(&self, play_defaults: bool) -> usize {
        let tier = self.performance.lighting.as_str();
        if self.performance.reflections == "off" {
            0
        } else if self.features.effective_bool("screenGi", tier, play_defaults)
            && self.features.effective_bool("wetSurfaces", tier, play_defaults)
        {
            3
        } else if self.features.effective_bool("volumetricClouds", tier, play_defaults)
            && self.features.effective_bool("waterDetail", tier, play_defaults)
        {
            2
        } else {
            1
        }
    }

    pub fn step_lighting_quality(&mut self, dir: i32, play_defaults: bool) {
        let cur = self.lighting_quality_level(play_defaults) as i32;
        let next = (cur + dir).rem_euclid(4) as usize;
        match next {
            0 => {
                self.performance.reflections = "off".into();
                self.features.volumetric_clouds = Some(false);
                self.features.water_detail = Some(false);
                self.features.screen_gi = Some(false);
                self.features.wet_surfaces = Some(false);
                self.features.night_photometry = Some(false);
            }
            1 => {
                self.performance.reflections = "on".into();
                self.features.volumetric_clouds = Some(true);
                self.features.water_detail = Some(false);
                self.features.screen_gi = Some(false);
                self.features.wet_surfaces = Some(false);
                self.features.night_photometry = Some(false);
            }
            2 => {
                self.performance.reflections = "on".into();
                self.features.volumetric_clouds = Some(true);
                self.features.water_detail = Some(true);
                self.features.screen_gi = Some(false);
                self.features.wet_surfaces = Some(false);
                self.features.night_photometry = Some(true);
            }
            _ => {
                self.performance.reflections = "on".into();
                self.features.volumetric_clouds = Some(true);
                self.features.water_detail = Some(true);
                self.features.screen_gi = Some(true);
                self.features.wet_surfaces = Some(true);
                self.features.night_photometry = Some(true);
            }
        }
        self.features.preset = Some("custom".into());
    }

    /// World & Building Detail quality (0 = Low .. 3 = Ultra).
    pub fn world_detail_level(&self, play_defaults: bool) -> usize {
        let tier = self.performance.lighting.as_str();
        let is_hyper_preset = self.features.preset.as_deref() == Some("hyper");
        let bridge = self.features.effective_bool("bridgeDetail", tier, play_defaults);
        let aaa = self.features.effective_bool("aaaBuildings", tier, play_defaults);
        let pbr = self.features.effective_bool("streetPbr", tier, play_defaults);
        if self.performance.draw_distance == "low" {
            0
        } else if (bridge && aaa && pbr)
            || ((is_hyper_preset || (tier == "hyper" && self.features.bridge_detail != Some(false))) && aaa && pbr)
        {
            3
        } else if aaa {
            2
        } else {
            1
        }
    }

    pub fn step_world_detail(&mut self, dir: i32, play_defaults: bool) {
        let cur = self.world_detail_level(play_defaults) as i32;
        let next = (cur + dir).rem_euclid(4) as usize;
        match next {
            0 => {
                self.performance.draw_distance = "low".into();
                self.features.aaa_buildings = Some(false);
                self.features.street_pbr = Some(false);
                self.features.bridge_detail = Some(false);
            }
            1 => {
                self.performance.draw_distance = "medium".into();
                self.features.aaa_buildings = Some(false);
                self.features.street_pbr = Some(true);
                self.features.bridge_detail = Some(false);
            }
            2 => {
                self.performance.draw_distance = "high".into();
                self.features.aaa_buildings = Some(true);
                self.features.street_pbr = Some(true);
                self.features.bridge_detail = Some(false);
            }
            _ => {
                self.performance.draw_distance = "high".into();
                self.features.aaa_buildings = Some(true);
                self.features.street_pbr = Some(true);
                self.features.bridge_detail = Some(true);
            }
        }
        self.features.preset = Some("custom".into());
    }

    /// Foliage & Street Trees quality (0 = Low .. 3 = Ultra).
    pub fn foliage_detail_level(&self, play_defaults: bool) -> usize {
        let tier = self.performance.lighting.as_str();
        let is_hyper_preset = self.features.preset.as_deref() == Some("hyper");
        let light = self.features.effective_bool("foliageLight", tier, play_defaults);
        let trees = self.features.effective_bool("streetTrees", tier, play_defaults);
        let yards = self.features.effective_bool("yardDetail", tier, play_defaults);
        if (light && trees && yards) || (light && (is_hyper_preset || (tier == "hyper" && self.features.street_trees != Some(false)))) {
            3
        } else if light || trees || (matches!(tier, "high" | "hyper") && self.performance.draw_distance == "high") {
            2
        } else if self.performance.draw_distance != "low" {
            1
        } else {
            0
        }
    }

    pub fn step_foliage_detail(&mut self, dir: i32, play_defaults: bool) {
        let cur = self.foliage_detail_level(play_defaults) as i32;
        let next = (cur + dir).rem_euclid(4) as usize;
        match next {
            0 => {
                self.features.foliage_light = Some(false);
                self.features.street_trees = Some(false);
                self.features.yard_detail = Some(false);
            }
            1 => {
                self.features.foliage_light = Some(false);
                self.features.street_trees = Some(false);
                self.features.yard_detail = Some(false);
                if self.performance.draw_distance == "low" {
                    self.performance.draw_distance = "medium".into();
                }
            }
            2 => {
                self.features.foliage_light = Some(true);
                self.features.street_trees = Some(false);
                self.features.yard_detail = Some(false);
            }
            _ => {
                self.features.foliage_light = Some(true);
                self.features.street_trees = Some(true);
                self.features.yard_detail = Some(true);
            }
        }
        self.features.preset = Some("custom".into());
    }

    /// Set Traffic & Crowd Density (`0.20..=1.00`), updating `crowd` and `vehicles`.
    pub fn set_traffic_density(&mut self, frac: f64) {
        let v = ((frac.clamp(0.20, 1.0) * 20.0).round() / 20.0).clamp(0.20, 1.0);
        self.player.traffic_density = v;
        let tier = if v < 0.45 {
            "low"
        } else if v < 0.75 {
            "medium"
        } else {
            "high"
        };
        self.performance.crowd = tier.into();
        self.performance.vehicles = tier.into();
        self.features.preset = Some("custom".into());
    }

    /// Sync Resolution selection to `internal_resolution`.
    pub fn step_resolution(&mut self, dir: i32) {
        let cur = PLAYER_RESOLUTIONS.iter().position(|v| *v == self.player.resolution).unwrap_or(2) as i32;
        let next = (cur + dir).rem_euclid(PLAYER_RESOLUTIONS.len() as i32) as usize;
        self.player.resolution = PLAYER_RESOLUTIONS[next].to_string();
        self.performance.internal_resolution = match self.player.resolution.as_str() {
            "native" => "native",
            "2560x1440" => "1440p",
            _ => "1080p",
        }
        .to_string();
    }

    /// Estimated GPU load `0.0..=1.0` from active preset, quality dials, resolution and density.
    pub fn gpu_load_estimate(&self, play_defaults: bool) -> f32 {
        let sh = self.shadow_quality_level(play_defaults) as f32 / 3.0;
        let lt = self.lighting_quality_level(play_defaults) as f32 / 3.0;
        let wd = self.world_detail_level(play_defaults) as f32 / 3.0;
        let fg = self.foliage_detail_level(play_defaults) as f32 / 3.0;
        let dens = self.player.traffic_density as f32;
        let scale = self.performance.resolution_scale as f32;
        let res_mul = match self.player.resolution.as_str() {
            "1280x720" => 0.78,
            "1920x1080" => 1.0,
            "2560x1440" => 1.15,
            _ => 1.12,
        };
        let base = 0.28 * sh + 0.30 * lt + 0.22 * wd + 0.12 * fg + 0.08 * dens;
        (base * (0.65 + 0.35 * scale) * res_mul).clamp(0.14, 0.98)
    }

    /// Reset all player settings cleanly to defaults.
    pub fn reset_defaults(&mut self) {
        *self = Self::default();
        self.apply_feature_preset("high");
    }
}

/// `%APPDATA%\Earth Online\settings.json` on Windows, else
/// `$XDG_CONFIG_HOME/earth-online/settings.json` (or `~/.config/...`).
/// `EO_UI_SETTINGS` overrides the path.
pub fn default_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("EO_UI_SETTINGS") {
        return Some(PathBuf::from(p));
    }
    if cfg!(windows) {
        if let Ok(appdata) = std::env::var("APPDATA") {
            return Some(PathBuf::from(appdata).join("Earth Online").join("settings.json"));
        }
    }
    if let Ok(x) = std::env::var("XDG_CONFIG_HOME") {
        return Some(PathBuf::from(x).join("earth-online").join("settings.json"));
    }
    std::env::var("HOME").ok().map(|h| PathBuf::from(h).join(".config").join("earth-online").join("settings.json"))
}

/// Where photo mode saves its pictures: `EO_PHOTOS_DIR`, else a `photos`
/// folder in the application-data folder the settings file lives in
/// (`%APPDATA%\Earth Online\photos` on Windows, else
/// `$XDG_CONFIG_HOME/earth-online/photos` or `~/.config/earth-online/photos`).
pub fn photos_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("EO_PHOTOS_DIR") {
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    if cfg!(windows) {
        if let Ok(appdata) = std::env::var("APPDATA") {
            return Some(PathBuf::from(appdata).join("Earth Online").join("photos"));
        }
    }
    if let Ok(x) = std::env::var("XDG_CONFIG_HOME") {
        return Some(PathBuf::from(x).join("earth-online").join("photos"));
    }
    std::env::var("HOME").ok().map(|h| PathBuf::from(h).join(".config").join("earth-online").join("photos"))
}

impl Settings {
    /// Read the file; a missing or unreadable file (or entry) gives the
    /// defaults, as a fresh browser profile does.
    pub fn load(path: &Path) -> Settings {
        let mut s = Settings::default();
        let Ok(text) = std::fs::read_to_string(path) else { return s };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return s };
        if let Some(p) = v.get(PERFORMANCE_STORAGE_KEY) {
            // Missing fields take the High preset's, as `normalizePerformanceSettings` does;
            // a record from before the Lighting and detail row takes `implied_lighting`.
            let mut merged = serde_json::to_value(high_fields()).unwrap_or_default();
            if let (Some(m), Some(src)) = (merged.as_object_mut(), p.as_object()) {
                for (k, val) in src {
                    m.insert(k.clone(), val.clone());
                }
            }
            if let Ok(mut perf) = serde_json::from_value::<PerformanceSettings>(merged) {
                if p.get("lighting").is_none() {
                    perf.lighting.clear();
                }
                s.performance = perf.normalize();
            }
        }
        if let Some(w) = v.get(WORLD_STORAGE_KEY) {
            let mut merged = serde_json::to_value(WorldSettings::default()).unwrap_or_default();
            if let (Some(m), Some(src)) = (merged.as_object_mut(), w.as_object()) {
                for (k, val) in src {
                    m.insert(k.clone(), val.clone());
                }
            }
            if let Ok(world) = serde_json::from_value::<WorldSettings>(merged) {
                s.world = world.normalize();
            }
        }
        if let Some(i) = v.get(INPUT_SETTINGS_STORAGE_KEY) {
            let mut merged = serde_json::to_value(InputSettings::default()).unwrap_or_default();
            if let (Some(m), Some(src)) = (merged.as_object_mut(), i.as_object()) {
                for (k, val) in src {
                    m.insert(k.clone(), val.clone());
                }
            }
            if let Ok(inp) = serde_json::from_value::<InputSettings>(merged) {
                s.input = inp.normalize();
            }
        }
        if let Some(vol) = v.get(AUDIO_VOLUME_STORAGE_KEY).and_then(|x| x.as_f64().or_else(|| x.as_str().and_then(|t| t.parse().ok()))) {
            s.audio_volume = vol.clamp(0.0, AUDIO_VOLUME_MAX);
        }
        if let Some(m) = v.get(AUDIO_MIX_STORAGE_KEY) {
            for (key, _, _) in AUDIO_MIX_CATEGORIES {
                if let Some(level) = m.get(*key).and_then(|x| x.as_f64()) {
                    let level = level.clamp(0.0, AUDIO_VOLUME_MAX);
                    match *key {
                        "sfx" => s.audio_mix.sfx = level,
                        "music" => s.audio_mix.music = level,
                        _ => s.audio_mix.dialogue = level,
                    }
                }
            }
        }
        if let Some(f) = v.get(FEATURES_STORAGE_KEY) {
            if let Ok(feat) = serde_json::from_value::<FeatureSettings>(f.clone()) {
                s.features = feat.normalize();
            }
        }
        if let Some(pl) = v.get(PLAYER_STORAGE_KEY) {
            if let Ok(player) = serde_json::from_value::<PlayerSettings>(pl.clone()) {
                s.player = player.normalize();
            }
        }
        s
    }

    pub fn to_json(&self) -> serde_json::Value {
        let mut obj = serde_json::json!({
            PERFORMANCE_STORAGE_KEY: self.performance,
            INPUT_SETTINGS_STORAGE_KEY: self.input,
            AUDIO_VOLUME_STORAGE_KEY: self.audio_volume,
            AUDIO_MIX_STORAGE_KEY: self.audio_mix,
            WORLD_STORAGE_KEY: self.world,
        });
        if !self.features.is_empty() {
            if let Some(map) = obj.as_object_mut() {
                map.insert(FEATURES_STORAGE_KEY.to_string(), serde_json::to_value(&self.features).unwrap_or_default());
            }
        }
        if !self.player.is_default() {
            if let Some(map) = obj.as_object_mut() {
                map.insert(PLAYER_STORAGE_KEY.to_string(), serde_json::to_value(&self.player).unwrap_or_default());
            }
        }
        obj
    }

    /// Write the file (through a temporary file and a rename).
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(&self.to_json()).unwrap_or_default())?;
        std::fs::rename(&tmp, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A settings file of its own under the system's temporary folder (removed first).
    fn temp_file(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("eo-ui-settings-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("settings.json")
    }

    fn write(path: &Path, v: &serde_json::Value) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, serde_json::to_string_pretty(v).unwrap()).unwrap();
    }

    fn done(path: &Path) {
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    fn preset(key: &str) -> PerformanceSettings {
        presets().into_iter().find(|p| p.key == key).unwrap().fields
    }

    /// A record as the JS (and this crate before the Lighting and detail row) wrote it.
    fn without_lighting(p: &PerformanceSettings) -> serde_json::Value {
        let mut v = serde_json::to_value(p).unwrap();
        v.as_object_mut().unwrap().remove("lighting");
        v
    }

    #[test]
    fn play_map_preserves_graphics_and_restores_places() {
        for preset in FEATURE_PRESETS {
            let mut s = Settings::default();
            s.apply_feature_preset(preset.key);
            let before = s.performance.lighting.clone();
            s.keep_play_map();
            assert_eq!(s.performance.lighting, before);
            assert_eq!(s.world.structures, "tunnels");
            assert_ne!(s.features.effective_beaver_house(true), "off");
            for key in ["streetTrees", "treeCrowns", "bridgeDetail", "streetSurvey",
                        "landmarkAccess", "signalsFurniture", "yardDetail", "underwaterHabitats"] {
                assert!(s.features.effective_bool(key, &before, true), "{key} on {before}");
            }
        }
    }

    #[test]
    fn the_js_presets_keep_their_rows_and_take_the_tier_of_their_name() {
        assert_eq!(presets().map(|p| p.key), ["hyper", "high", "medium", "low"]);
        let rows = |key: &str| {
            let f = preset(key);
            let r: Vec<String> = GRAPHICS_OPTIONS.iter().filter(|(k, _, _)| *k != "lighting").map(|(k, _, _)| f.get(k).to_string()).collect();
            (f.resolution_scale, r, f.lighting.clone(), f.show_fps)
        };
        let s = |v: [&str; 9]| v.map(String::from).to_vec();
        assert_eq!(rows("high"), (1.0, s(["on", "on", "high", "high", "high", "high", "tsr", "native", "off"]), "high".into(), false));
        assert_eq!(rows("medium"), (0.85, s(["on", "on", "medium", "medium", "medium", "medium", "tsr", "1440p", "off"]), "medium".into(), false));
        assert_eq!(rows("low"), (0.65, s(["off", "off", "low", "low", "low", "low", "tsr", "1080p", "off"]), "low".into(), false));
        // the row order of the JS after the native first row, followed by native dynamicRes.
        let keys: Vec<&str> = GRAPHICS_OPTIONS.iter().map(|(k, _, _)| *k).collect();
        assert_eq!(keys, ["lighting", "shadows", "reflections", "postEffects", "crowd", "vehicles", "drawDistance", "antialiasing", "internalResolution", "dynamicRes"]);
    }

    #[test]
    fn hyper_real_is_high_at_the_hyper_tier() {
        let hyper = preset("hyper");
        assert_eq!(hyper.lighting, "hyper");
        assert_eq!(PerformanceSettings { lighting: "high".into(), ..hyper.clone() }, preset("high"));
        // every preset is recognised as itself (the row alone tells Hyper real from High).
        for p in presets() {
            assert_eq!(p.fields.preset_name(), p.key);
        }
        let mut s = PerformanceSettings { show_fps: true, ..Default::default() };
        s.apply_preset("hyper");
        assert_eq!((s.preset_name(), s.show_fps), ("hyper", true), "the preset fills every row and keeps Show FPS");
        assert_eq!(s, PerformanceSettings { show_fps: true, ..hyper });
        s.cycle("lighting"); // hyper -> low: a custom mix
        assert_eq!((s.lighting.as_str(), s.preset_name()), ("low", "custom"));
        assert_eq!(option_label("hyper"), "Hyper real");
        assert!(presets()[0].description.len() > 40);
    }

    #[test]
    fn the_lighting_row_steps_through_the_tiers() {
        let mut s = PerformanceSettings::default();
        assert_eq!(s.lighting, "medium");
        let mut seen = vec![];
        for _ in 0..4 {
            s.cycle("lighting");
            seen.push(s.lighting.clone());
        }
        assert_eq!(seen, ["high", "hyper", "low", "medium"]);
        assert_eq!(LIGHTING_LEVELS, ["low", "medium", "high", "hyper"], "eo-app's --quality names, in order");
        assert!(option_note("lighting").unwrap().contains("after restart"));
    }

    #[test]
    fn a_fresh_install_draws_the_default_frame() {
        let s = Settings::default();
        assert_eq!(s.performance.lighting, DEFAULT_LIGHTING_LEVEL);
        assert_eq!(DEFAULT_LIGHTING_LEVEL, "medium");
        assert_eq!((s.performance.shadows.as_str(), s.world.structures.as_str()), ("on", "off"));
        // High with People at medium, AA at taa and DRS off: a custom mix.
        assert_eq!(
            s.performance,
            PerformanceSettings { crowd: "medium".into(), lighting: "medium".into(), antialiasing: "taa".into(), dynamic_res: "off".into(), ..preset("high") }
        );
        assert_eq!(s.performance.preset_name(), "custom");
        let path = temp_file("missing");
        assert_eq!(Settings::load(&path), Settings::default());
        write(&path, &json!("not an object"));
        assert_eq!(Settings::load(&path), Settings::default());
        done(&path);
    }

    #[test]
    fn the_stored_file_round_trips() {
        let path = temp_file("round-trip");
        for tier in LIGHTING_LEVELS {
            for roads in STRUCTURES_LEVELS {
                let mut s = Settings::default();
                s.performance.apply_preset("medium");
                s.performance.lighting = tier.to_string();
                s.performance.show_fps = true;
                s.world.structures = roads.to_string();
                s.audio_volume = 0.35;
                s.input.look_x = 1.5;
                s.audio_mix.music = 0.25;
                s.save(&path).unwrap();
                assert_eq!(Settings::load(&path), s, "{tier} {roads}");
                let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
                assert_eq!((v[PERFORMANCE_STORAGE_KEY]["lighting"].as_str(), v[WORLD_STORAGE_KEY]["structures"].as_str()), (Some(*tier), Some(*roads)));
                assert_eq!(v[PERFORMANCE_STORAGE_KEY]["crowd"].as_str(), Some("medium"), "the JS keys as before");
            }
        }
        for p in presets() {
            let mut s = Settings::default();
            s.performance.apply_preset(p.key);
            s.save(&path).unwrap();
            assert_eq!(Settings::load(&path).performance.preset_name(), p.key);
        }
        done(&path);
    }

    #[test]
    fn a_file_from_before_the_new_rows_stays_readable() {
        let path = temp_file("old");
        // a JS preset's record stays that preset, with the tier of its name.
        for key in ["high", "medium", "low"] {
            write(&path, &json!({ PERFORMANCE_STORAGE_KEY: without_lighting(&preset(key)), AUDIO_VOLUME_STORAGE_KEY: 0.4 }));
            let s = Settings::load(&path);
            assert_eq!(s.performance, preset(key), "{key}");
            assert_eq!(s.performance.preset_name(), key);
            assert_eq!((s.world.clone(), s.audio_volume), (WorldSettings::default(), 0.4), "no world record: off");
        }
        // the default mix and any other custom record: the default tier, the frame it drew before; its rows kept.
        let mut custom = Settings::default().performance;
        custom.vehicles = "low".into();
        custom.show_fps = true;
        for rec in [Settings::default().performance, custom] {
            write(&path, &json!({ PERFORMANCE_STORAGE_KEY: without_lighting(&rec) }));
            let s = Settings::load(&path);
            assert_eq!(s.performance, PerformanceSettings { lighting: DEFAULT_LIGHTING_LEVEL.into(), ..rec.clone() });
        }
        // missing rows take the High preset's (`normalizePerformanceSettings`), then the tier follows.
        write(&path, &json!({ PERFORMANCE_STORAGE_KEY: { "crowd": "high" } }));
        assert_eq!(Settings::load(&path).performance, preset("high"));
        write(&path, &json!({ PERFORMANCE_STORAGE_KEY: { "shadows": "off" } }));
        assert_eq!(Settings::load(&path).performance, PerformanceSettings { shadows: "off".into(), lighting: DEFAULT_LIGHTING_LEVEL.into(), ..preset("high") });
        // an unreadable tier or road value.
        let mut rec = serde_json::to_value(preset("low")).unwrap();
        rec["lighting"] = json!("ultra");
        write(&path, &json!({ PERFORMANCE_STORAGE_KEY: rec, WORLD_STORAGE_KEY: { "structures": "maybe" } }));
        let s = Settings::load(&path);
        assert_eq!((s.performance.lighting.as_str(), s.world.structures.as_str()), ("low", "off"));
        // a stored tier is kept even where it differs from the preset's.
        let mut rec = serde_json::to_value(preset("low")).unwrap();
        rec["lighting"] = json!("hyper");
        write(&path, &json!({ PERFORMANCE_STORAGE_KEY: rec }));
        assert_eq!(Settings::load(&path).performance.lighting, "hyper");
        done(&path);
    }

    #[test]
    fn the_world_row_is_not_graphics() {
        let mut s = Settings::default();
        let mut seen = vec![];
        for _ in 0..3 {
            s.world.cycle("structures");
            seen.push(s.world.structures.clone());
        }
        assert_eq!(seen, ["on", "tunnels", "off"]);
        s.world.structures = "tunnels".into();
        for p in presets() {
            s.performance.apply_preset(p.key);
            assert_eq!(s.world.structures, "tunnels", "no preset touches it");
            assert_eq!(s.performance.preset_name(), p.key, "and a preset's name does not depend on it");
        }
        assert!(!GRAPHICS_OPTIONS.iter().any(|(k, _, _)| *k == "structures"));
        assert_eq!(WORLD_OPTIONS.iter().map(|(k, _, l)| (*k, l.to_vec())).collect::<Vec<_>>(), [("structures", vec!["off", "on", "tunnels"])]);
        assert_eq!((option_label("off"), option_label("on"), option_label("tunnels")), ("Off", "On", "On, with tunnels"));
        assert!(option_note("structures").unwrap().contains("after restart"));
    }

    #[test]
    fn feature_settings_round_trip_and_preserve_legacy_files() {
        let path = temp_file("features-round-trip");
        // Fresh default writes no features block and reads back identical.
        let fresh = Settings::default();
        assert!(fresh.features.is_empty());
        fresh.save(&path).unwrap();
        let raw: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert!(raw.get(FEATURES_STORAGE_KEY).is_none());
        assert_eq!(Settings::load(&path), fresh);

        // Max Cinematic preset turns on every non-experimental group + hyper + tunnels,
        // while keeping all 5 Apple Metal caution toggles off.
        let mut s = Settings::default();
        s.apply_feature_preset("maxCinematic");
        s.features.time_of_day = Some(17.5);
        s.features.weather = Some("fog".into());
        assert_eq!(s.performance.lighting, "hyper");
        assert_eq!(s.world.structures, "tunnels");
        assert_eq!(s.active_feature_preset(), "maxCinematic");
        for spec in FEATURE_SPECS {
            if spec.category == SettingsCategory::Experimental {
                assert_eq!(s.features.get_bool(spec.key), Some(false), "{} must stay off in Max Cinematic", spec.key);
            } else if spec.key == "beaverHouse" {
                assert_eq!(s.features.beaver_house.as_deref(), Some("photo"));
            } else {
                assert_eq!(s.features.get_bool(spec.key), Some(true), "{} must be on in Max Cinematic", spec.key);
            }
        }
        s.save(&path).unwrap();
        assert_eq!(Settings::load(&path), s);

        // Invalid values normalize cleanly without losing valid fields.
        write(&path, &json!({
            FEATURES_STORAGE_KEY: {
                "preset": "nonsense",
                "timeOfDay": 27.2,
                "weather": "typhoon",
                "beaverHouse": "mansion",
                "softShadows": true
            }
        }));
        let loaded = Settings::load(&path);
        assert_eq!(loaded.features.preset, None);
        assert_eq!(loaded.features.time_of_day, Some(3.25));
        assert_eq!(loaded.features.weather, None);
        assert_eq!(loaded.features.beaver_house, None);
        assert_eq!(loaded.features.soft_shadows, Some(true));
        done(&path);
    }

    #[test]
    fn feature_toggles_and_restart_detection_work() {
        let mut s = Settings::default();
        let snap = StartupSnapshot::from_settings(&s, false);
        assert!(!s.needs_restart(&snap, false));

        // Live-only change does not flag restart.
        s.features.time_of_day = Some(18.0);
        s.features.weather = Some("rain".into());
        s.features.toggle("weatherFx", &s.performance.lighting, false);
        assert!(!s.needs_restart(&snap, false));

        // Restart-required feature flags restart until restored.
        s.features.toggle("aaaBuildings", &s.performance.lighting, false);
        assert!(s.needs_restart(&snap, false));
        s.features.toggle("aaaBuildings", &s.performance.lighting, false);
        assert!(!s.needs_restart(&snap, false));

        // Beaver house cycles through all 5 levels.
        let mut seen = vec![];
        for _ in 0..BEAVER_HOUSE_LEVELS.len() {
            s.features.toggle("beaverHouse", &s.performance.lighting, false);
            seen.push(s.features.beaver_house.clone().unwrap());
        }
        assert_eq!(seen, ["basic", "furnished", "photo", "fitted", "off"]);

        // Weather cycles cleanly in both directions.
        s.features.weather = None;
        s.features.cycle_weather(1);
        assert_eq!(s.features.weather.as_deref(), Some("schedule"));
        s.features.cycle_weather(-1);
        assert_eq!(s.features.weather, None);

        // Pillar 5: DoF and Motion Blur default off on low/medium, on in high/hyper/--play, and toggle cleanly.
        let mut p5 = Settings::default();
        assert!(!p5.features.effective_bool("dof", "medium", false));
        assert!(!p5.features.effective_bool("motionBlur", "medium", false));
        assert!(p5.features.effective_bool("dof", "high", false));
        assert!(p5.features.effective_bool("motionBlur", "high", false));
        assert!(p5.features.effective_bool("dof", "medium", true));
        assert!(p5.features.effective_bool("motionBlur", "medium", true));
        p5.apply_feature_preset("medium");
        assert_eq!((p5.features.dof, p5.features.motion_blur), (Some(false), Some(false)));
        p5.apply_feature_preset("high");
        assert_eq!((p5.features.dof, p5.features.motion_blur), (Some(true), Some(true)));
        p5.features.toggle("dof", &p5.performance.lighting, false);
        p5.features.toggle("motionBlur", &p5.performance.lighting, false);
        assert_eq!((p5.features.dof, p5.features.motion_blur), (Some(false), Some(false)));
    }

    #[test]
    fn hdr_settings_default_to_auto_and_preserve_explicit_modes() {
        let path = temp_file("hdr");
        write(&path, &json!({ PLAYER_STORAGE_KEY: { "showCompass": false } }));
        let mut s = Settings::load(&path);
        let startup = StartupSnapshot::from_settings(&s, true);
        assert_eq!(s.player.hdr_mode, "auto");
        assert_eq!((s.player.hdr_peak, s.player.hdr_paper_white, s.player.hdr_ui_brightness), (0.0, 1.0, 1.0));
        s.player.hdr_peak = 3.5;
        s.player.hdr_paper_white = 1.2;
        s.player.hdr_ui_brightness = 0.65;
        assert!(!s.needs_restart(&startup, true));
        s.player.hdr_mode = "off".into();
        assert!(s.needs_restart(&startup, true));
        s.save(&path).unwrap();
        assert_eq!(Settings::load(&path).player, s.player);
        assert!(!s.player.show_compass);
        s.reset_defaults();
        assert!(s.player.is_default());
        s.player.hdr_paper_white = 1.25;
        assert!(s.player.is_default_except_hdr() && !s.player.is_default());
        s.player.show_compass = !s.player.show_compass;
        assert!(!s.player.is_default_except_hdr());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn hdr_settings_bound_untrusted_values() {
        let pl = PlayerSettings {
            hdr_mode: "unknown".into(), hdr_peak: 400.0, hdr_paper_white: f64::NAN, hdr_ui_brightness: 0.0,
            ..Default::default()
        }.normalize();
        assert_eq!(pl.hdr_mode, "auto");
        assert_eq!((pl.hdr_peak, pl.hdr_paper_white, pl.hdr_ui_brightness), (16.0, 1.0, 0.5));
        let pl = PlayerSettings {
            hdr_peak: f64::INFINITY, hdr_paper_white: 0.0, hdr_ui_brightness: 2.0,
            ..Default::default()
        }.normalize();
        assert_eq!((pl.hdr_peak, pl.hdr_paper_white, pl.hdr_ui_brightness), (0.0, 0.5, 1.0));
    }

    #[test]
    fn devlogs_setting_defaults_off_and_roundtrips() {
        let path = temp_file("devlogs");
        let legacy = serde_json::json!({
            PLAYER_STORAGE_KEY: { "showMinimap": false }
        });
        write(&path, &legacy);
        let loaded = Settings::load(&path);
        assert!(!loaded.player.devlogs, "legacy settings without devlogs default off");
        assert!(!loaded.player.show_minimap);

        let mut updated = loaded;
        updated.player.devlogs = true;
        updated.save(&path).unwrap();
        let reloaded = Settings::load(&path);
        assert!(reloaded.player.devlogs);
        done(&path);
    }

    #[test]
    fn legacy_smaa_and_fxaa_settings_migrate_cleanly() {
        let path = temp_file("aa-migration");
        // Legacy JS presets (no `lighting`, no `dynamicRes`, `"antialiasing": "smaa"`) stay their tier and map cleanly to TSR.
        for (key, want_aa) in [("high", "tsr"), ("medium", "tsr"), ("low", "tsr")] {
            let mut rec = without_lighting(&preset(key));
            rec["antialiasing"] = json!("smaa");
            rec.as_object_mut().unwrap().remove("dynamicRes");
            write(&path, &json!({ PERFORMANCE_STORAGE_KEY: rec }));
            let loaded = Settings::load(&path);
            assert_eq!(loaded.performance.lighting, key, "{key}");
            assert_eq!(loaded.performance.antialiasing, want_aa, "{key}");
            assert_eq!(loaded.performance.dynamic_res, "off", "{key}");
            assert_eq!(loaded.performance.preset_name(), key, "{key}");
        }
        // Explicit `"lighting": "hyper"` + `"smaa"` migrates to `"tsr"`.
        let mut hyper_smaa = serde_json::to_value(preset("hyper")).unwrap();
        hyper_smaa["antialiasing"] = json!("smaa");
        write(&path, &json!({ PERFORMANCE_STORAGE_KEY: hyper_smaa }));
        assert_eq!(Settings::load(&path).performance.antialiasing, "tsr");

        // Legacy `"fxaa"` always migrates to `"taa"` regardless of tier.
        for tier in LIGHTING_LEVELS {
            let mut fx = serde_json::to_value(preset("high")).unwrap();
            fx["lighting"] = json!(tier);
            fx["antialiasing"] = json!("fxaa");
            write(&path, &json!({ PERFORMANCE_STORAGE_KEY: fx }));
            let loaded = Settings::load(&path);
            assert_eq!(loaded.performance.lighting, *tier);
            assert_eq!(loaded.performance.antialiasing, "taa");
        }

        // Unknown AA and dynamicRes values normalize safely.
        write(&path, &json!({ PERFORMANCE_STORAGE_KEY: { "lighting": "medium", "antialiasing": "msaa16x", "dynamicRes": "999" } }));
        let loaded = Settings::load(&path);
        assert_eq!(loaded.performance.antialiasing, "tsr");
        assert_eq!(loaded.performance.dynamic_res, "off");
        done(&path);
    }

    #[test]
    fn dynamic_res_defaults_off_everywhere_and_round_trips() {
        let path = temp_file("drs-roundtrip");
        assert_eq!(Settings::default().performance.dynamic_res, "off");
        for p in presets() {
            assert_eq!(p.fields.dynamic_res, "off", "preset {} must keep DRS off by default", p.key);
        }
        assert_eq!(option_label("tsr"), "TSR");
        assert_eq!(option_label("taa"), "TAA");
        assert_eq!(option_label("60"), "60 fps");
        assert_eq!(option_label("90"), "90 fps");
        assert_eq!(option_label("100"), "100 fps");
        assert_eq!(option_label("120"), "120 fps");

        let mut s = Settings::default();
        for want in ["60", "90", "100", "120", "off"] {
            s.performance.cycle("dynamicRes");
            assert_eq!(s.performance.dynamic_res, want);
            s.save(&path).unwrap();
            assert_eq!(Settings::load(&path).performance.dynamic_res, want);
        }
        done(&path);
    }

    #[test]
    fn tsr_and_drs_restart_detection_respects_startup_compilation() {
        // Fresh default under medium (`play_defaults = false`): neither TSR nor DRS compiled.
        let mut s = Settings::default();
        assert_eq!(s.effective_antialiasing(false), "taa");
        assert_eq!(s.effective_antialiasing(true), "tsr");
        let med_snap = StartupSnapshot::from_settings(&s, false);
        assert!(!med_snap.tsr_compiled && !med_snap.drs_compiled);
        assert!(!s.needs_restart(&med_snap, false));

        // Toggling AA from TAA -> Off is live even on medium.
        s.performance.antialiasing = "off".into();
        assert!(!s.needs_restart(&med_snap, false));
        // Enabling TSR when started without TSR compiled requires restart.
        s.performance.antialiasing = "tsr".into();
        assert!(s.needs_restart(&med_snap, false));
        s.performance.antialiasing = "taa".into();
        assert!(!s.needs_restart(&med_snap, false));

        // Enabling Dynamic Resolution when started without DRS compiled requires restart.
        s.performance.dynamic_res = "60".into();
        assert!(s.needs_restart(&med_snap, false));
        s.performance.dynamic_res = "off".into();
        assert!(!s.needs_restart(&med_snap, false));

        // Started under `--play` (`play_defaults = true`): TSR and DRS are both pre-compiled,
        // so switching AA modes OR toggling Dynamic Resolution on/off works live without restart.
        let mut play_s = Settings::default();
        let play_snap = StartupSnapshot::from_settings(&play_s, true);
        assert!(play_snap.tsr_compiled && play_snap.drs_compiled && play_snap.ssaa_compiled);
        play_s.features.preset = Some("custom".into());
        for mode in ANTIALIAS_LEVELS {
            play_s.performance.antialiasing = (*mode).into();
            assert!(!play_s.needs_restart(&play_snap, true), "mode {mode} should be live when TSR compiled");
        }
        for level in DYNAMIC_RES_LEVELS {
            play_s.performance.dynamic_res = (*level).into();
            assert!(!play_s.needs_restart(&play_snap, true), "DRS {level} should be live in --play");
        }

        // Started with DRS compiled: switching target FPS or turning DRS off is live.
        let mut drs_s = Settings::default();
        drs_s.performance.dynamic_res = "60".into();
        let drs_snap = StartupSnapshot::from_settings(&drs_s, false);
        assert!(drs_snap.drs_compiled);
        for level in DYNAMIC_RES_LEVELS {
            drs_s.performance.dynamic_res = (*level).into();
            assert!(!drs_s.needs_restart(&drs_snap, false), "DRS {level} should be live when compiled");
        }
    }

    #[test]
    fn cmaa2_and_ssaa_render_scale_normalize_roundtrip_and_restart_rules() {
        assert_eq!(ANTIALIAS_LEVELS, &["metalfx", "tsr", "taa", "cmaa2", "off"]);
        assert_eq!(ANTIALIAS_LEVELS_NO_METALFX, &["tsr", "taa", "cmaa2", "off"]);
        assert_eq!(option_label("metalfx"), "MetalFX");
        assert_eq!(option_label("cmaa2"), "CMAA2");

        // Presets stay unchanged: 100%, 100%, 85%, 65%.
        let scales: Vec<(&str, f64)> = presets().iter().map(|p| (p.key, p.fields.resolution_scale)).collect();
        assert_eq!(scales, vec![("hyper", 1.0), ("high", 1.0), ("medium", 0.85), ("low", 0.65)]);

        // Round-trip CMAA2 and SSAA render scales up to 2.0, clamping out-of-range values to 0.5..=2.0.
        let path = temp_file("cmaa2-ssaa");
        let mut s = Settings::default();
        s.performance.antialiasing = "cmaa2".into();
        s.performance.resolution_scale = 1.5;
        s.save(&path).unwrap();
        let loaded = Settings::load(&path);
        assert_eq!(loaded.performance.antialiasing, "cmaa2");
        assert!((loaded.performance.resolution_scale - 1.5).abs() < 1e-9);

        write(&path, &json!({ PERFORMANCE_STORAGE_KEY: { "lighting": "medium", "antialiasing": "cmaa2", "resolutionScale": 2.75 } }));
        let clamped_hi = Settings::load(&path);
        assert_eq!(clamped_hi.performance.antialiasing, "cmaa2");
        assert!((clamped_hi.performance.resolution_scale - 2.0).abs() < 1e-9);

        write(&path, &json!({ PERFORMANCE_STORAGE_KEY: { "lighting": "medium", "antialiasing": "cmaa2", "resolutionScale": 0.25 } }));
        let clamped_lo = Settings::load(&path);
        assert!((clamped_lo.performance.resolution_scale - 0.5).abs() < 1e-9);
        done(&path);

        // Restart rules:
        // - Switching to CMAA2 NEVER requires restart (even when started on medium).
        // - Dragging Render Scale > 1.0 requires restart on medium, but is live on high/hyper/--play/cmaa2/ssaa startups.
        let mut med = Settings::default();
        let med_snap = StartupSnapshot::from_settings(&med, false);
        assert!(!med_snap.ssaa_compiled);
        med.performance.antialiasing = "cmaa2".into();
        assert!(!med.needs_restart(&med_snap, false), "CMAA2 must never require restart");
        med.performance.resolution_scale = 1.5;
        assert!(med.needs_restart(&med_snap, false), "SSAA > 1.0 needs restart when started on medium");
        med.performance.resolution_scale = 1.0;
        assert!(!med.needs_restart(&med_snap, false));

        // Started on play_defaults, high, hyper, cmaa2, or resolution_scale > 1.0 -> ssaa_compiled = true.
        let mut play = Settings::default();
        let play_snap = StartupSnapshot::from_settings(&play, true);
        assert!(play_snap.ssaa_compiled);
        play.performance.resolution_scale = 2.0;
        assert!(!play.needs_restart(&play_snap, true));

        let mut cmaa_start = Settings::default();
        cmaa_start.performance.antialiasing = "cmaa2".into();
        let cmaa_snap = StartupSnapshot::from_settings(&cmaa_start, false);
        assert!(cmaa_snap.ssaa_compiled);
        cmaa_start.performance.resolution_scale = 1.5;
        assert!(!cmaa_start.needs_restart(&cmaa_snap, false));

        let mut ssaa_start = Settings::default();
        ssaa_start.performance.resolution_scale = 1.5;
        let ssaa_snap = StartupSnapshot::from_settings(&ssaa_start, false);
        assert!(ssaa_snap.ssaa_compiled);
        ssaa_start.performance.resolution_scale = 2.0;
        assert!(!ssaa_start.needs_restart(&ssaa_snap, false));
    }

    #[test]
    fn metalfx_antialiasing_roundtrip_fallback_and_restart_rules() {
        let path = temp_file("metalfx");
        let mut s = Settings::default();
        s.performance.antialiasing = "metalfx".into();
        s.save(&path).unwrap();
        let loaded = Settings::load(&path);
        assert_eq!(loaded.performance.antialiasing, "metalfx");
        done(&path);

        // On unsupported hardware, `effective_antialiasing_for` maps `"metalfx"` cleanly to `"tsr"`.
        assert_eq!(loaded.effective_antialiasing_for(false, true), "metalfx");
        assert_eq!(loaded.effective_antialiasing_for(false, false), "tsr");

        // Started on `medium` without MetalFX/TSR compiled -> switching to MetalFX requires restart.
        let mut med = Settings::default();
        let mut med_snap = StartupSnapshot::from_settings(&med, false);
        med_snap.metalfx_supported = true;
        assert!(!med_snap.metalfx_compiled && !med_snap.tsr_compiled);
        med.performance.antialiasing = "metalfx".into();
        assert!(med.needs_restart(&med_snap, false));

        // Started on `--play` (`play_defaults = true`): MetalFX/TSR/TAA/CMAA2/Off all switch live!
        let mut play = Settings::default();
        let mut play_snap = StartupSnapshot::from_settings(&play, true);
        play_snap.metalfx_supported = true;
        assert!(play_snap.metalfx_compiled && play_snap.tsr_compiled);
        play.features.preset = Some("custom".into());
        for mode in ANTIALIAS_LEVELS {
            play.performance.antialiasing = (*mode).into();
            assert!(!play.needs_restart(&play_snap, true), "mode {mode} must be live");
        }

        // Started with `--metalfx` on `medium`: MetalFX/TAA/CMAA2/Off live, TSR needs restart.
        let mut mfx = Settings::default();
        mfx.performance.antialiasing = "metalfx".into();
        let mut mfx_snap = StartupSnapshot::from_settings(&mfx, false);
        mfx_snap.metalfx_supported = true;
        assert!(mfx_snap.metalfx_compiled && !mfx_snap.tsr_compiled && mfx_snap.drs_compiled && mfx_snap.ssaa_compiled);
        assert!(!mfx.needs_restart(&mfx_snap, false));
        mfx.performance.antialiasing = "tsr".into();
        assert!(mfx.needs_restart(&mfx_snap, false));
    }
}
