//! The underground subway stations (Embarcadero first): their plan from
//! OpenStreetMap's indoor mapping (`data/sf-subway.json`, built by
//! scripts/world-data/build-sf-subway.py from the pinned extract, ODbL; see
//! its NOTICE) and the cited dimensions the station build reads
//! (`data/sf-subway-dimensions.json`: BART Facilities Standards R3.0, BART
//! System Facts, the 2010 ADA Standards, SFMTA; every value names its source,
//! and an INFERRED one its reasoning).
//!
//! Positions are the city file's local metres, unscaled (x east, z south);
//! the build applies `groundscale`. Depths below the street are derived, not
//! typed in: each level's rise is the median mapped escalator run between it
//! and the level above, at `escalatorSlopeDeg`. The BART platform's derived
//! depth is held to the published 54 ft by a test.

use anyhow::{Context, Result, anyhow, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const PLAN_JSON: &str = include_str!("../data/sf-subway.json");
pub const DIMENSIONS_JSON: &str = include_str!("../data/sf-subway-dimensions.json");
pub const PLAN_VERSION: &str = "sf-subway-v1";
pub const DIMENSIONS_VERSION: &str = "sf-subway-dimensions-v1";

/// A mapped way: an outline (`closed`) or a line, on one level or spanning several.
#[derive(Deserialize, Clone, Debug)]
pub struct Shape {
    pub osm: u64,
    pub levels: Vec<f64>,
    pub closed: bool,
    pub pts: Vec<f64>,
    #[serde(default)]
    pub kind: String,
    #[serde(default, rename = "ref")]
    pub reference: String,
    #[serde(default)]
    pub incline: String,
    #[serde(default)]
    pub conveying: String,
}

impl Shape {
    pub fn points(&self) -> Vec<[f64; 2]> {
        self.pts.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
    }

    /// The length of the line (an outline: its perimeter less the closing edge), m.
    pub fn length(&self) -> f64 {
        self.points().windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum()
    }

    /// Spans `lower` to `upper` exactly (the two levels a stair or escalator joins).
    pub fn joins(&self, lower: f64, upper: f64) -> bool {
        self.levels.len() == 2 && self.levels[0] == lower && self.levels[1] == upper
    }
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct Level {
    pub floors: Vec<Shape>,
    pub walls: Vec<Shape>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Entrance {
    pub osm: u64,
    #[serde(rename = "ref")]
    pub reference: String,
    pub x: f64,
    pub z: f64,
    pub levels: Vec<f64>,
    #[serde(default)]
    pub wheelchair: String,
    #[serde(default)]
    pub elevator: bool,
    #[serde(default)]
    pub escalator: bool,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Track {
    pub osm: u64,
    pub railway: String,
    pub tunnel: bool,
    #[serde(default)]
    pub level: Option<Vec<f64>>,
    #[serde(default)]
    pub layer: i64,
    pub line: Vec<f64>,
}

impl Track {
    pub fn points(&self) -> Vec<[f64; 2]> {
        self.line.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Station {
    pub name: String,
    pub osm: u64,
    pub outline: Vec<f64>,
    #[serde(rename = "outlineLevels")]
    pub outline_levels: Vec<f64>,
    /// Keyed by the OSM level ("-1", "-2", "-3").
    pub levels: BTreeMap<String, Level>,
    pub platforms: Vec<Shape>,
    pub connectors: Vec<Shape>,
    pub faregates: Vec<Shape>,
    pub paths: Vec<Shape>,
    pub entrances: Vec<Entrance>,
    pub tracks: Vec<Track>,
}

impl Station {
    pub fn outline_points(&self) -> Vec<[f64; 2]> {
        self.outline.chunks_exact(2).map(|c| [c[0], c[1]]).collect()
    }

    pub fn level(&self, level: i32) -> Option<&Level> {
        self.levels.get(&level.to_string())
    }

    pub fn platforms_on(&self, level: i32) -> impl Iterator<Item = &Shape> {
        self.platforms.iter().filter(move |p| p.levels.contains(&(level as f64)))
    }

    /// The rail that serves a level's platforms: BART on its deepest level, Muni Metro light rail above.
    pub fn railway_of(&self, level: i32) -> &'static str {
        let deepest = self.outline_levels.iter().cloned().fold(f64::INFINITY, f64::min);
        if level as f64 == deepest { "subway" } else { "light_rail" }
    }

    /// Each level's floor below the street, metres (real, unscaled), from the
    /// mapped escalator runs at `escalator_slope_deg`: the rise from level
    /// n + 1 to level n is the median horizontal run of the escalators that join
    /// them, times tan(slope).
    pub fn level_depths(&self, escalator_slope_deg: f64) -> Result<BTreeMap<i32, f64>> {
        let slope = escalator_slope_deg.to_radians().tan();
        let mut levels: Vec<i32> = self.outline_levels.iter().map(|l| *l as i32).collect();
        levels.sort_unstable_by(|a, b| b.cmp(a)); // -1, -2, -3
        let mut out = BTreeMap::new();
        let mut depth = 0.0;
        let mut upper = 0;
        for lower in levels {
            let mut runs: Vec<f64> = self
                .connectors
                .iter()
                .filter(|c| c.kind == "escalator" && !c.closed && c.joins(lower as f64, upper as f64))
                .map(Shape::length)
                .collect();
            ensure!(!runs.is_empty(), "{}: no mapped escalator joins level {upper} to level {lower}", self.name);
            runs.sort_by(f64::total_cmp);
            depth += runs[runs.len() / 2] * slope;
            out.insert(lower, depth);
            upper = lower;
        }
        Ok(out)
    }
}

#[derive(Deserialize)]
struct Plan {
    version: String,
    stations: Vec<Station>,
}

/// A cited value: its number and where it comes from.
#[derive(Deserialize, Clone, Debug)]
pub struct Cited {
    pub value: f64,
    pub source: String,
}

#[derive(Deserialize)]
pub struct Dimensions {
    version: String,
    pub sources: BTreeMap<String, serde_json::Value>,
    pub values: BTreeMap<String, Cited>,
}

impl Dimensions {
    /// A cited value by name; an error names the missing key.
    pub fn get(&self, key: &str) -> Result<f64> {
        self.values.get(key).map(|c| c.value).ok_or_else(|| anyhow!("data/sf-subway-dimensions.json has no value {key}"))
    }
}

/// The stations of `data/sf-subway.json`.
pub fn stations() -> Result<&'static [Station]> {
    static S: OnceLock<Result<Vec<Station>, String>> = OnceLock::new();
    let r = S.get_or_init(|| {
        let p: Plan = serde_json::from_str(PLAN_JSON).map_err(|e| format!("parsing data/sf-subway.json: {e}"))?;
        if p.version != PLAN_VERSION {
            return Err(format!("data/sf-subway.json: version {} is not {PLAN_VERSION}", p.version));
        }
        Ok(p.stations)
    });
    r.as_deref().map_err(|e| anyhow!("{e}"))
}

pub fn station(name: &str) -> Result<&'static Station> {
    stations()?.iter().find(|s| s.name == name).with_context(|| format!("data/sf-subway.json has no station {name}"))
}

/// The cited dimensions of `data/sf-subway-dimensions.json`; every value's source is one listed there or INFERRED.
pub fn dimensions() -> Result<&'static Dimensions> {
    static D: OnceLock<Result<Dimensions, String>> = OnceLock::new();
    let r = D.get_or_init(|| {
        let d: Dimensions = serde_json::from_str(DIMENSIONS_JSON).map_err(|e| format!("parsing data/sf-subway-dimensions.json: {e}"))?;
        if d.version != DIMENSIONS_VERSION {
            return Err(format!("data/sf-subway-dimensions.json: version {} is not {DIMENSIONS_VERSION}", d.version));
        }
        if let Some((k, c)) = d.values.iter().find(|(_, c)| c.source != "INFERRED" && !d.sources.contains_key(&c.source)) {
            return Err(format!("data/sf-subway-dimensions.json: {k} cites unknown source {}", c.source));
        }
        Ok(d)
    });
    r.as_ref().map_err(|e| anyhow!("{e}"))
}
